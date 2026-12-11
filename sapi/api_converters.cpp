/*
 *  api_converters.cpp
 *
 *  This file is part of NEST GPU.
 *
 *  Copyright (C) 2021 The NEST Initiative
 *
 *  NEST GPU is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  NEST GPU is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "api_converters.h"
#include "enum_store.h"
#include "timer_manager.h"

/**
 * @file api_converters.cpp
 * @brief Definitions of the converters declared in `api_converters.h`, the
 * parameter-name table and the ABI layout table.
 *
 * The converters that are not templates and not simple one-liners live here;
 * their contracts are documented at their declarations. This file also holds
 * the two tables the C API builds on every call and Python reads once and
 * caches: the registry names (`generate_param_name_pair_array`) and the ABI
 * layout of every boundary type (`generate_abi_layout_pair_array`, built by
 * `describe_layout` overloads from `SAPI_ABI_FIELD` entries).
 *
 * @ingroup capi
 */

namespace sapi {
/**
 * @brief Entries of the ABI layout table, before they are copied to C arrays.
 *
 * Each entry is a path and its numbers. The path is a type name, then
 * `.<field index>` per structure field and `*` per pointer level. The numbers
 * are the `ABI_KIND`, `sizeof` and `alignof`, followed by the `offsetof` of
 * each field for a structure.
 */
typedef std::vector<std::pair<std::string, std::vector<std::size_t>>>
    AbiLayoutEntries;

std::vector<std::string>
nested_charray_to_string_vector(const NestedCharArray &cstrings) {
  if (cstrings.size_ < 1)
    return {};
  if (cstrings.array_ == nullptr)
    throw std::invalid_argument("Corrupted NestedCharArray");
  std::vector<std::string> strs(cstrings.size_);
  std::ranges::transform(array_view(cstrings), strs.begin(), charray_to_string);
  return strs;
}

void copy_to_nested_charray_from_string_vector(
    NestedCharArray &cstrings, const std::vector<std::string> &strings,
    GC &gc) {
  cstrings.resize(strings.size(), gc);
  std::size_t idx = 0;
  for (const auto &str : strings)
    copy_to_charray_from_string(cstrings.array_[idx++], str, gc);
}

void make_view_from_indexed_node_coords(NodesViewStruct &ncs,
                                        const IndexedNodeCoordinates &inc) {
  ncs.dimensions_ = inc.dimensions_;
  ncs.node_count_ = inc.indexes_.size();
  const auto total_coords = inc.coordinates_.size();

  if ((0 < ncs.node_count_) != (0 < ncs.dimensions_) ||
      (total_coords != ncs.dimensions_ * ncs.node_count_))
    throw std::runtime_error("Invalid indexed node coordinates");

  if (0 < ncs.node_count_) {
    ncs.indexes_ = inc.indexes_.data();
    ncs.coordinates_ = inc.coordinates_.data();
  } else {
    ncs.indexes_ = nullptr;
    ncs.coordinates_ = nullptr;
  }
}

void make_view_from_positions(PositionViewStruct &pvs, const dim_t dimensions,
                              const std::vector<space_t> &coordinates) {
  if (dimensions < 2 || 3 < dimensions || coordinates.size() % dimensions != 0)
    throw std::invalid_argument("Invalid coordinates");

  pvs.dimensions_ = dimensions;
  if (!coordinates.empty()) {
    pvs.coord_count_ = coordinates.size();
    pvs.coordinates_ = coordinates.data();
  }
}

void make_view_from_grid_vertex_map(GridViewStruct &cgrid_vertices,
                                    const GridVertexMap &grid_vertices) {
  cgrid_vertices.dimensions_ = grid_vertices.dimensions_;
  cgrid_vertices.num_tiles_ = grid_vertices.num_tiles_;
  cgrid_vertices.leaves_per_tile_ = grid_vertices.leaves_per_tile_;
  cgrid_vertices.vertices_per_tile_ = grid_vertices.vertices_per_tile_;
  cgrid_vertices.vertices_per_leaf_ = grid_vertices.vertices_per_leaf_;

  const auto total_tile_size = cgrid_vertices.num_tiles_ *
                               cgrid_vertices.vertices_per_tile_ *
                               cgrid_vertices.dimensions_;
  const auto total_leaf_size =
      cgrid_vertices.num_tiles_ * cgrid_vertices.leaves_per_tile_ *
      grid_vertices.vertices_per_leaf_ * cgrid_vertices.dimensions_;

  if (total_leaf_size < total_tile_size ||
      grid_vertices.tile_indexes_.size() != cgrid_vertices.num_tiles_ ||
      grid_vertices.tile_vertices_.size() != total_tile_size ||
      grid_vertices.leaf_vertices_.size() != total_leaf_size)
    throw std::runtime_error("Invalid grid vertex map");

  if (0 < total_tile_size) {
    cgrid_vertices.tile_indexes_ = grid_vertices.tile_indexes_.data();
    cgrid_vertices.tile_vertices_ = grid_vertices.tile_vertices_.data();
    cgrid_vertices.leaf_vertices_ = grid_vertices.leaf_vertices_.data();
  } else {
    cgrid_vertices.tile_indexes_ = nullptr;
    cgrid_vertices.tile_vertices_ = nullptr;
    cgrid_vertices.leaf_vertices_ = nullptr;
  }
}

void make_view_from_conn_info_map(
    ConnectionViewPairArray &cvpa,
    const std::unordered_map<vp_t, RankConnectionInfo> &ci_map, GC &gc) {
  cvpa.resize(ci_map.size(), gc);

  std::size_t rix = 0;
  for (const auto &[rank, rci] : ci_map) {
    const auto rcv = &cvpa.array_[rix++];
    rcv->first_ = rank;

    auto &cvs = rcv->second_;
    cvs.num_partitions_ = rci.partitioned_connections_.size();
    cvs.partition_sizes_ = gc.make_collected<std::size_t>(cvs.num_partitions_);
    cvs.sources_ = gc.make_collected<const conn_index_t *>(cvs.num_partitions_);
    cvs.targets_ = gc.make_collected<const conn_index_t *>(cvs.num_partitions_);
    cvs.weights_ = gc.make_collected<const conn_param_t *>(cvs.num_partitions_);
    cvs.delays_ = gc.make_collected<const conn_param_t *>(cvs.num_partitions_);

    std::size_t cix = 0;
    for (const auto &cv : rci.partitioned_connections_) {
      if (cv.sizes_ < 1)
        throw std::runtime_error("Invalid connection vector");

      cvs.partition_sizes_[cix] = cv.sizes_;
      cvs.sources_[cix] = cv.connection_sources_.data();
      cvs.targets_[cix] = cv.connection_targets_.data();
      cvs.weights_[cix] = cv.connection_weights_.data();
      cvs.delays_[cix] = cv.connection_delays_.data();
      ++cix;
    }
  }
}

void make_view_from_connection_counts(ConnectionCountsViewStruct &cc_view,
                                      const ConnectionCounts &cc) {
  if (cc.incoming_ranks_ != cc.source_ranks_.size() ||
      cc.incoming_ranks_ != cc.incoming_counts_.size() ||
      cc.outgoing_ranks_ != cc.target_ranks_.size() ||
      cc.outgoing_ranks_ != cc.outgoing_counts_.size())
    throw std::invalid_argument("Invalid connection counts map");

  if (0 < cc.incoming_ranks_) {
    cc_view.incoming_ranks_ = cc.incoming_ranks_;
    cc_view.source_ranks_ = cc.source_ranks_.data();
    cc_view.incoming_counts_ = cc.incoming_counts_.data();
  }

  if (0 < cc.outgoing_ranks_) {
    cc_view.outgoing_ranks_ = cc.outgoing_ranks_;
    cc_view.target_ranks_ = cc.target_ranks_.data();
    cc_view.outgoing_counts_ = cc.outgoing_counts_.data();
  }
}

void copy_to_tns_pair_array_from_dist_tns_map(
    TiledNodeSequencePairArray &cdtns,
    const DistributedTiledNodeSequenceMap &dtns, GC &gc) {
  cdtns.resize(dtns.size(), gc);

  std::size_t rix = 0;
  for (const auto &[rank, tiled_node_sequence] : dtns) {
    const auto rank_tm_pp = &cdtns.array_[rix++];
    rank_tm_pp->first_ = rank;
    rank_tm_pp->second_.resize(tiled_node_sequence.size(), gc);

    std::size_t tix = 0;
    for (const auto &[tile_index, node_sequence] : tiled_node_sequence) {
      const auto tile_ns_pp = &rank_tm_pp->second_.array_[tix++];
      tile_ns_pp->first_ = tile_index;
      tile_ns_pp->second_.first_ = node_sequence.first;
      tile_ns_pp->second_.second_ = node_sequence.second;
    }
  }
}

void copy_to_timer_data_pair_array_from_timer_data_map(
    RecordedTimesArrayPair &ctimes, const RecordedTimes &times, GC &gc) {
  ctimes.first_.resize(times.rank_times_.size(), gc);

  std::size_t tix = 0;
  for (const auto &[name, time] : times.rank_times_) {
    const auto timer_data_pp = &ctimes.first_.array_[tix++];
    copy_to_charray_from_string(timer_data_pp->first_, name, gc);
    timer_data_pp->second_ = time;
  }

  ctimes.second_.resize(times.thread_times_.size(), gc);

  tix = 0;
  for (const auto &[name, thread_times] : times.thread_times_) {
    const auto thread_arr_pp = &ctimes.second_.array_[tix++];
    copy_to_charray_from_string(thread_arr_pp->first_, name, gc);
    copy_to_array_from_collection(thread_arr_pp->second_, thread_times, gc);
  }
}

namespace {
/** @brief One registry of the parameter-name table: its key and its names. */
struct ParamNamesEntry {
  /** Key of the registry. */
  const char *key_;
  /** Names the registry accepts. */
  std::span<const char *const> names_;
};

/**
 * @brief Names of the random engines of the configured RNG width.
 *
 * @return `RNG_NAMES_32BIT` when `rng_bits_t` is 32 bits wide, otherwise
 * `RNG_NAMES_64BIT`
 */
constexpr std::span<const char *const> rng_names() {
  if constexpr (std::is_same_v<rng_bits_t, uint32_t>)
    return RNG_NAMES_32BIT;
  else
    return RNG_NAMES_64BIT;
}

/** @brief Registries exported by `generate_param_name_pair_array`. */
constexpr std::array PARAM_NAMES_TABLE{
    ParamNamesEntry{"tile_shapes", TILE_SHAPE_NAMES},
    ParamNamesEntry{"mask_shapes", MASK_SHAPE_NAMES},
    ParamNamesEntry{"distribution_modes", DISTRIBUTION_MODE_NAMES},
    ParamNamesEntry{"connection_rules", CONNECTION_RULE_NAMES},
    ParamNamesEntry{"unary_functions", UNARY_FUNCTION_NAMES},
    ParamNamesEntry{"displacement_functions", DISPLACEMENT_FUNCTION_NAMES},
    ParamNamesEntry{"random_generators", rng_names()},
};

/**
 * @brief Writes a registry's key and names into a pair of C arrays.
 *
 * @param[out] pair key and names to fill
 * @param entry registry to copy
 * @param[in,out] gc collector that owns the new arrays
 */
void fill_names(PairT<CharArray, NestedCharArray> &pair,
                const ParamNamesEntry &entry, GC &gc) {
  copy_to_charray_from_string(pair.first_, entry.key_, gc);
  pair.second_.resize(entry.names_.size(), gc);

  for (std::size_t i = 0; i < entry.names_.size(); ++i)
    copy_to_charray_from_string(pair.second_.array_[i], entry.names_[i], gc);
}
} // namespace

ParameterNamesPairArray *generate_param_name_pair_array(GC &gc) {
  const auto pnpa = gc.make_collected<ParameterNamesPairArray>();
  pnpa->resize(PARAM_NAMES_TABLE.size(), gc);

  for (std::size_t i = 0; i < PARAM_NAMES_TABLE.size(); ++i)
    fill_names(pnpa->array_[i], PARAM_NAMES_TABLE[i], gc);
  return pnpa;
}

namespace {
/**
 * @def SAPI_ABI_FIELD
 * @brief Describes one field of a boundary structure by its offset and type.
 *
 * The layout of every type that crosses the C boundary is described down to
 * its scalars, so `ll_sapi.py` can compare each of its ctypes mirrors (sizes,
 * alignments, field offsets, integer signedness) with what the compiler
 * chose. `offsetof` needs the field name as text, which no function can take,
 * so a macro pastes the name into both `offsetof(S, f)` and the member pointer
 * `&S::f`, whose type carries the field type for `describe_structure` to
 * deduce. `offsetof` also requires standard-layout structures.
 *
 * @param S structure type
 * @param f field name
 */
#define SAPI_ABI_FIELD(S, f)                                                   \
  std::pair { offsetof(S, f), &S::f }

template <typename T>
  requires std::is_arithmetic_v<T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<T>);
template <typename T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<T *>);
template <typename L, typename R>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<PairT<L, R>>);
template <typename T0, typename T1, typename T2>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<TripletT<T0, T1, T2>>);
template <typename T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ArrayT<T>>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<NodesViewStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<PositionViewStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ConnectionViewStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ConnectionCountsViewStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<GridViewStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<GPStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<MPStruct>);
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<CPStruct>);

/**
 * @brief The `ABI_KIND` of an arithmetic type.
 *
 * @tparam T arithmetic type
 * @return `BOOLEAN` for `bool`, `CHARACTER` for `char`, `FLOATING_POINT` for
 * floating-point types, otherwise `SIGNED_INTEGER` or `UNSIGNED_INTEGER`
 */
template <typename T> constexpr ABI_KIND scalar_kind() {
  if constexpr (std::is_same_v<T, bool>)
    return ABI_KIND::BOOLEAN;
  else if constexpr (std::is_same_v<T, char>)
    return ABI_KIND::CHARACTER;
  else if constexpr (std::is_floating_point_v<T>)
    return ABI_KIND::FLOATING_POINT;
  else if constexpr (std::is_signed_v<T>)
    return ABI_KIND::SIGNED_INTEGER;
  else
    return ABI_KIND::UNSIGNED_INTEGER;
}

/**
 * @brief Adds the entry of a scalar: its `ABI_KIND`, `sizeof` and `alignof`.
 *
 * Overload of `describe_layout` for arithmetic types.
 *
 * @tparam T arithmetic type
 * @param[in,out] entries table to extend
 * @param path path of the entry
 */
template <typename T>
  requires std::is_arithmetic_v<T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<T>) {
  entries.emplace_back(path,
                       std::vector<std::size_t>{std::size_t(scalar_kind<T>()),
                                                sizeof(T), alignof(T)});
}

/**
 * @brief Adds the entry of a pointer, then the entries of its pointee.
 *
 * Overload of `describe_layout` for pointers. The pointee's path is `path`
 * followed by `*`, and its type has `const` and `volatile` removed.
 *
 * @tparam T pointee type
 * @param[in,out] entries table to extend
 * @param path path of the pointer
 */
template <typename T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<T *>) {
  entries.emplace_back(path,
                       std::vector<std::size_t>{std::size_t(ABI_KIND::POINTER),
                                                sizeof(T *), alignof(T *)});
  describe_layout(entries, path + "*",
                  std::type_identity<std::remove_cv_t<T>>{});
}

/**
 * @brief Adds the entry of a structure, then the entries of its fields.
 *
 * The structure entry (`ABI_KIND::STRUCTURE`, `sizeof`, `alignof` and the
 * field offsets) comes first, then each field in declaration order under the
 * path `<path>.<field index>`. The fields are given as `SAPI_ABI_FIELD`
 * entries. Listing every field of the structure in declaration order is a
 * convention kept by hand; `describe_structure` does not check it.
 *
 * @tparam S structure type, which must have standard layout
 * @tparam Fs field types, deduced from the member pointers
 * @param[in,out] entries table to extend
 * @param path path of the structure
 * @param fields offset and member pointer of each field
 */
template <typename S, typename... Fs>
void describe_structure(AbiLayoutEntries &entries, const std::string &path,
                        const std::pair<std::size_t, Fs S::*> &...fields) {
  static_assert(std::is_standard_layout_v<S>);
  // fields.first... expands the offsets into the entry, and the comma fold
  // describes each field type left to right, so index++ numbers the paths in
  // declaration order
  entries.emplace_back(
      path, std::vector<std::size_t>{std::size_t(ABI_KIND::STRUCTURE),
                                     sizeof(S), alignof(S), fields.first...});
  std::size_t index = 0;
  (describe_layout(entries, path + "." + std::to_string(index++),
                   std::type_identity<Fs>{}),
   ...);
}

/**
 * @brief Adds the entries of a `PairT` and its two fields.
 *
 * Overload of `describe_layout`.
 *
 * @tparam L type of the first field
 * @tparam R type of the second field
 * @param[in,out] entries table to extend
 * @param path path of the pair
 */
template <typename L, typename R>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<PairT<L, R>>) {
  // A macro argument cannot hold the comma of the template arguments
  typedef PairT<L, R> S;
  describe_structure<S>(entries, path, SAPI_ABI_FIELD(S, first_),
                        SAPI_ABI_FIELD(S, second_));
}

/**
 * @brief Adds the entries of a `TripletT` and its three fields.
 *
 * Overload of `describe_layout`.
 *
 * @tparam T0 type of the first field
 * @tparam T1 type of the second field
 * @tparam T2 type of the third field
 * @param[in,out] entries table to extend
 * @param path path of the triplet
 */
template <typename T0, typename T1, typename T2>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<TripletT<T0, T1, T2>>) {
  typedef TripletT<T0, T1, T2> S;
  describe_structure<S>(entries, path, SAPI_ABI_FIELD(S, first_),
                        SAPI_ABI_FIELD(S, second_), SAPI_ABI_FIELD(S, third_));
}

/**
 * @brief Adds the entries of an `ArrayT` and its size and pointer fields.
 *
 * Overload of `describe_layout`.
 *
 * @tparam T element type
 * @param[in,out] entries table to extend
 * @param path path of the array
 */
template <typename T>
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ArrayT<T>>) {
  describe_structure<ArrayT<T>>(entries, path, SAPI_ABI_FIELD(ArrayT<T>, size_),
                                SAPI_ABI_FIELD(ArrayT<T>, array_));
}

/**
 * @brief Adds the entries of `NodesViewStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<NodesViewStruct>) {
  describe_structure<NodesViewStruct>(
      entries, path, SAPI_ABI_FIELD(NodesViewStruct, dimensions_),
      SAPI_ABI_FIELD(NodesViewStruct, node_count_),
      SAPI_ABI_FIELD(NodesViewStruct, indexes_),
      SAPI_ABI_FIELD(NodesViewStruct, coordinates_));
}

/**
 * @brief Adds the entries of `PositionViewStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<PositionViewStruct>) {
  describe_structure<PositionViewStruct>(
      entries, path, SAPI_ABI_FIELD(PositionViewStruct, dimensions_),
      SAPI_ABI_FIELD(PositionViewStruct, coord_count_),
      SAPI_ABI_FIELD(PositionViewStruct, coordinates_));
}

/**
 * @brief Adds the entries of `ConnectionViewStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ConnectionViewStruct>) {
  describe_structure<ConnectionViewStruct>(
      entries, path, SAPI_ABI_FIELD(ConnectionViewStruct, num_partitions_),
      SAPI_ABI_FIELD(ConnectionViewStruct, partition_sizes_),
      SAPI_ABI_FIELD(ConnectionViewStruct, sources_),
      SAPI_ABI_FIELD(ConnectionViewStruct, targets_),
      SAPI_ABI_FIELD(ConnectionViewStruct, weights_),
      SAPI_ABI_FIELD(ConnectionViewStruct, delays_));
}

/**
 * @brief Adds the entries of `ConnectionCountsViewStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<ConnectionCountsViewStruct>) {
  describe_structure<ConnectionCountsViewStruct>(
      entries, path,
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, incoming_ranks_),
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, outgoing_ranks_),
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, source_ranks_),
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, incoming_counts_),
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, target_ranks_),
      SAPI_ABI_FIELD(ConnectionCountsViewStruct, outgoing_counts_));
}

/**
 * @brief Adds the entries of `GridViewStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<GridViewStruct>) {
  describe_structure<GridViewStruct>(
      entries, path, SAPI_ABI_FIELD(GridViewStruct, dimensions_),
      SAPI_ABI_FIELD(GridViewStruct, num_tiles_),
      SAPI_ABI_FIELD(GridViewStruct, leaves_per_tile_),
      SAPI_ABI_FIELD(GridViewStruct, vertices_per_tile_),
      SAPI_ABI_FIELD(GridViewStruct, vertices_per_leaf_),
      SAPI_ABI_FIELD(GridViewStruct, tile_indexes_),
      SAPI_ABI_FIELD(GridViewStruct, tile_vertices_),
      SAPI_ABI_FIELD(GridViewStruct, leaf_vertices_));
}

/**
 * @brief Adds the entries of `GPStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<GPStruct>) {
  describe_structure<GPStruct>(
      entries, path, SAPI_ABI_FIELD(GPStruct, grid_origin_),
      SAPI_ABI_FIELD(GPStruct, grid_dimensions_),
      SAPI_ABI_FIELD(GPStruct, tile_type_),
      SAPI_ABI_FIELD(GPStruct, tile_side_lengths_),
      SAPI_ABI_FIELD(GPStruct, tile_angular_offsets_),
      SAPI_ABI_FIELD(GPStruct, compute_splits_),
      SAPI_ABI_FIELD(GPStruct, num_splits_),
      SAPI_ABI_FIELD(GPStruct, expected_total_nodes_),
      SAPI_ABI_FIELD(GPStruct, expected_nodes_per_leaf_));
}

/**
 * @brief Adds the entries of `MPStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<MPStruct>) {
  describe_structure<MPStruct>(entries, path,
                               SAPI_ABI_FIELD(MPStruct, mask_blueprint_name_),
                               SAPI_ABI_FIELD(MPStruct, mask_blueprint_params_),
                               SAPI_ABI_FIELD(MPStruct, mask_blueprint_offset_),
                               SAPI_ABI_FIELD(MPStruct, source_mask_name_),
                               SAPI_ABI_FIELD(MPStruct, source_mask_origin_),
                               SAPI_ABI_FIELD(MPStruct, source_mask_params_),
                               SAPI_ABI_FIELD(MPStruct, source_mask_offset_),
                               SAPI_ABI_FIELD(MPStruct, target_mask_name_),
                               SAPI_ABI_FIELD(MPStruct, target_mask_origin_),
                               SAPI_ABI_FIELD(MPStruct, target_mask_params_),
                               SAPI_ABI_FIELD(MPStruct, target_mask_offset_));
}

/**
 * @brief Adds the entries of `CPStruct` and its fields.
 *
 * Overload of `describe_layout`.
 *
 * @param[in,out] entries table to extend
 * @param path path of the structure
 */
void describe_layout(AbiLayoutEntries &entries, const std::string &path,
                     std::type_identity<CPStruct>) {
  describe_structure<CPStruct>(
      entries, path, SAPI_ABI_FIELD(CPStruct, edge_wrap_),
      SAPI_ABI_FIELD(CPStruct, only_neighborhood_),
      SAPI_ABI_FIELD(CPStruct, allow_multiplicity_),
      SAPI_ABI_FIELD(CPStruct, allow_self_connections_),
      SAPI_ABI_FIELD(CPStruct, partition_connections_),
      SAPI_ABI_FIELD(CPStruct, connection_counts_),
      SAPI_ABI_FIELD(CPStruct, rule_),
      SAPI_ABI_FIELD(CPStruct, weight_df_name_),
      SAPI_ABI_FIELD(CPStruct, weight_df_params_),
      SAPI_ABI_FIELD(CPStruct, weight_ufs_names_),
      SAPI_ABI_FIELD(CPStruct, weight_ufs_params_),
      SAPI_ABI_FIELD(CPStruct, delay_df_name_),
      SAPI_ABI_FIELD(CPStruct, delay_df_params_),
      SAPI_ABI_FIELD(CPStruct, delay_ufs_names_),
      SAPI_ABI_FIELD(CPStruct, delay_ufs_params_),
      SAPI_ABI_FIELD(CPStruct, prob_df_name_),
      SAPI_ABI_FIELD(CPStruct, prob_df_params_),
      SAPI_ABI_FIELD(CPStruct, prob_ufs_names_),
      SAPI_ABI_FIELD(CPStruct, prob_ufs_params_));
}

#undef SAPI_ABI_FIELD

/**
 * @brief Adds the entries of a boundary type under its name.
 *
 * @tparam T type to describe
 * @param[in,out] entries table to extend
 * @param name type name used as the path of the entry
 */
template <typename T>
void add_layout(AbiLayoutEntries &entries, const char *const name) {
  describe_layout(entries, name, std::type_identity<T>{});
}
} // namespace

AbiLayoutPairArray *generate_abi_layout_pair_array(GC &gc) {
  AbiLayoutEntries entries;

  // The sapi_config.h types used at the boundary
  add_layout<vp_t>(entries, "vp_t");
  add_layout<nodeidx_t>(entries, "nodeidx_t");
  add_layout<largenodeidx_t>(entries, "largenodeidx_t");
  add_layout<tileidx_t>(entries, "tileidx_t");
  add_layout<split_t>(entries, "split_t");
  add_layout<dim_t>(entries, "dim_t");
  add_layout<count_t>(entries, "count_t");
  add_layout<space_t>(entries, "space_t");
  add_layout<conn_index_t>(entries, "conn_index_t");
  add_layout<conn_param_t>(entries, "conn_param_t");
  add_layout<rng_seed_t>(entries, "rng_seed_t");
  add_layout<std::size_t>(entries, "size_t");
  // Plain C types of the entry point arguments (distribution modes, ports)
  add_layout<uint8_t>(entries, "uint8_t");
  add_layout<int>(entries, "int");

  // Every structure passed by value or pointer
  add_layout<NodesViewStruct>(entries, "NodesViewStruct");
  add_layout<PositionViewStruct>(entries, "PositionViewStruct");
  add_layout<ConnectionViewStruct>(entries, "ConnectionViewStruct");
  add_layout<ConnectionCountsViewStruct>(entries, "ConnectionCountsViewStruct");
  add_layout<GridViewStruct>(entries, "GridViewStruct");
  add_layout<OptionalIndex>(entries, "OptionalIndex");
  add_layout<SpatialNodeSequence>(entries, "SpatialNodeSequence");
  add_layout<NodeGenerationResult>(entries, "NodeGenerationResult");
  add_layout<NodeInsertionResult>(entries, "NodeInsertionResult");
  add_layout<CharArray>(entries, "CharArray");
  add_layout<SpaceTArray>(entries, "SpaceTArray");
  add_layout<TileIdxArray>(entries, "TileIdxArray");
  add_layout<SizeTArray>(entries, "SizeTArray");
  add_layout<NestedCharArray>(entries, "NestedCharArray");
  add_layout<NestedSpaceTArray>(entries, "NestedSpaceTArray");
  add_layout<NestedTileIdxArray>(entries, "NestedTileIdxArray");
  add_layout<TiledNodeSequencePairArray>(entries, "TiledNodeSequencePairArray");
  add_layout<RankTimerDataPairArray>(entries, "RankTimerDataPairArray");
  add_layout<ThreadTimerDataPairArray>(entries, "ThreadTimerDataPairArray");
  add_layout<RecordedTimesArrayPair>(entries, "RecordedTimesArrayPair");
  add_layout<ConnectionViewPairArray>(entries, "ConnectionViewPairArray");
  add_layout<RemoteConnectionViewPair>(entries, "RemoteConnectionViewPair");
  add_layout<ParameterNamesPairArray>(entries, "ParameterNamesPairArray");
  add_layout<AbiLayoutPairArray>(entries, "AbiLayoutPairArray");
  add_layout<GPStruct>(entries, "GPStruct");
  add_layout<MPStruct>(entries, "MPStruct");
  add_layout<CPStruct>(entries, "CPStruct");

  const auto alpa = gc.make_collected<AbiLayoutPairArray>();
  alpa->resize(entries.size(), gc);
  for (std::size_t i = 0; i < entries.size(); ++i) {
    copy_to_charray_from_string(alpa->array_[i].first_, entries[i].first, gc);
    copy_to_array_from_collection(alpa->array_[i].second_, entries[i].second,
                                  gc);
  }
  return alpa;
}

GridParameters gpstruct_to_grid_params(const GPStruct &gps) {
  GridParameters gp;

  gp.grid_origin_ = array_to_vector(gps.grid_origin_);
  gp.grid_dimensions_ = array_to_vector(gps.grid_dimensions_);
  gp.tile_type_ = charray_to_string(gps.tile_type_);
  gp.tile_side_lengths_ = array_to_vector(gps.tile_side_lengths_);
  gp.tile_angular_offsets_ = array_to_vector(gps.tile_angular_offsets_);
  gp.compute_splits_ = gps.compute_splits_;
  gp.num_splits_ = gps.num_splits_;
  gp.expected_total_nodes_ = gps.expected_total_nodes_;
  gp.expected_nodes_per_leaf_ = gps.expected_nodes_per_leaf_;

  return gp;
}

MaskParameters mpstruct_to_mask_params(const MPStruct &mps) {
  MaskParameters mp;

  mp.mask_blueprint_name_ = charray_to_string(mps.mask_blueprint_name_);
  mp.mask_blueprint_params_ = array_to_vector(mps.mask_blueprint_params_);
  mp.mask_blueprint_offset_ = array_to_vector(mps.mask_blueprint_offset_);
  mp.source_mask_name_ = charray_to_string(mps.source_mask_name_);
  mp.source_mask_origin_ = array_to_vector(mps.source_mask_origin_);
  mp.source_mask_params_ = array_to_vector(mps.source_mask_params_);
  mp.source_mask_offset_ = array_to_vector(mps.source_mask_offset_);
  mp.target_mask_name_ = charray_to_string(mps.target_mask_name_);
  mp.target_mask_origin_ = array_to_vector(mps.target_mask_origin_);
  mp.target_mask_params_ = array_to_vector(mps.target_mask_params_);
  mp.target_mask_offset_ = array_to_vector(mps.target_mask_offset_);

  return mp;
}

ConnectionParameters cpstruct_to_conn_params(const CPStruct &cps) {
  ConnectionParameters cp;

  cp.edge_wrap_ = cps.edge_wrap_;
  cp.only_neighborhood_ = cps.only_neighborhood_;
  cp.allow_multiplicity_ = cps.allow_multiplicity_;
  cp.allow_self_connections_ = cps.allow_self_connections_;
  cp.partition_connections_ = cps.partition_connections_;
  cp.connection_counts_ = cps.connection_counts_;

  cp.rule_ = charray_to_string(cps.rule_);

  cp.weight_df_name_ = charray_to_string(cps.weight_df_name_);
  cp.weight_df_params_ = array_to_vector(cps.weight_df_params_);
  cp.weight_ufs_names_ = nested_charray_to_string_vector(cps.weight_ufs_names_);
  cp.weight_ufs_params_ = nested_array_to_nested_vector(cps.weight_ufs_params_);

  cp.delay_df_name_ = charray_to_string(cps.delay_df_name_);
  cp.delay_df_params_ = array_to_vector(cps.delay_df_params_);
  cp.delay_ufs_names_ = nested_charray_to_string_vector(cps.delay_ufs_names_);
  cp.delay_ufs_params_ = nested_array_to_nested_vector(cps.delay_ufs_params_);

  cp.prob_df_name_ = charray_to_string(cps.prob_df_name_);
  cp.prob_df_params_ = array_to_vector(cps.prob_df_params_);
  cp.prob_ufs_names_ = nested_charray_to_string_vector(cps.prob_ufs_names_);
  cp.prob_ufs_params_ = nested_array_to_nested_vector(cps.prob_ufs_params_);

  return cp;
}
} // namespace sapi
