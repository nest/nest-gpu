/*
 *  api_converters.h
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

#ifndef SAPI_CONVERTERS_H
#define SAPI_CONVERTERS_H

/**
 * @file api_converters.h
 * @brief Converters between the plain C structures of the C boundary
 * (`api_containers.h`) and the C++ containers of SAPI.
 *
 * Three kinds of converters, all in `namespace sapi`:
 * - **Input converters** (`charray_to_string`, `array_to_vector`,
 *   `array_to_set`, `nested_charray_to_string_vector`,
 *   `nested_array_to_nested_vector`, `nested_array_to_set_vector`,
 *   `gpstruct_to_grid_params`, `mpstruct_to_mask_params`,
 *   `cpstruct_to_conn_params`) copy what the caller owns into C++ containers.
 *   They validate the arrays they read and throw `std::invalid_argument` for a
 *   null pointer behind a nonzero size, a string without its terminator or a
 *   set with a repeated value, so corrupted input never reaches the pipeline.
 * - **Copies** (`string_to_charray`, `collection_to_array`,
 *   `nested_collection_to_nested_array`, `dist_tns_map_to_tns_pair_array`,
 *   `recorded_times_to_array_pair`, `generate_param_name_pair_array`,
 *   `generate_abi_layout_pair_array`) allocate their arrays in a garbage
 *   collector `GC` (`garbage_collector.h`) and copy the data into them. The
 *   result stays valid until that collector is released (`CAPI` uses its
 *   result collector, which `CAPI::free_gc` releases).
 * - **Views** (`make_view_from_indexed_node_coords`,
 *   `make_view_from_positions`, `make_view_from_distributed_connection_info`,
 *   `make_view_from_connection_counts`, `make_view_from_grid_vertex_map`) copy
 *   nothing of the bulk data: the view structure points into the storage of the
 *   C++ container it was made from, which the caller must keep alive as long as
 *   the view is used (the group `capi` gives the lifetimes `CAPI` provides).
 *   Only the pointer tables a view needs (the per-partition pointers of a
 *   connection view) and the view structures themselves are allocated in a
 *   collector. The layouts of the exported coordinates (per dimension for
 *   `NodesViewStruct`, per point for `PositionViewStruct`, whose
 *   `coord_count_` counts values, not points) are described with the
 *   structures in `api_containers.h`.
 *
 * The ABI layout table (`generate_abi_layout_pair_array`) describes the layout
 * of every type that crosses the boundary, so `pythonlib/ll_sapi.py` can
 * compare its ctypes mirrors against what the compiler chose.
 *
 * Converters throw `std::invalid_argument` for a corrupted C array, an invalid
 * dimension count or position list, and connection counts whose rank arrays do
 * not match their counts. Only the views of node coordinates, connections and
 * grid vertices throw `std::runtime_error`, for a library container whose
 * contents are inconsistent. The copies validate nothing and throw nothing on
 * their own account.
 *
 * @ingroup capi
 */

#include <algorithm>
#include <concepts>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "api_containers.h"
#include "connection_containers.h"
#include "node_containers.h"
#include "spatial_containers.h"

namespace sapi {
/**
 * @brief Arithmetic scalar type: any type for which `std::is_arithmetic_v`
 * holds (integers, floating-point types, `bool` and `char` among them), the
 * element types the C boundary exchanges.
 */
template <typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

/**
 * @brief Type with a `value_type` that is `Arithmetic`.
 *
 * Only `value_type` is required: the other requirements a collection has to
 * meet in the functions that take one (`size()`, iteration) are not part of
 * the concept.
 */
template <typename C>
concept ArithmeticCollection = Arithmetic<typename C::value_type>;

/**
 * @brief Type with a `value_type` that is an `ArithmeticCollection`.
 *
 * Like `ArithmeticCollection`, it checks only `value_type`.
 */
template <typename C>
concept NestedArithmeticCollection =
    ArithmeticCollection<typename C::value_type>;

// Forward definition to link with timer_manager.h
struct RecordedTimes;

/**
 * @brief Read-only view of the elements of a C array.
 *
 * Copies nothing: the span points at `carray.array_`.
 *
 * @tparam T element type
 * @param carray array to view
 * @return span over `carray.size_` elements starting at `carray.array_`
 * @pre `carray.array_` is not null when `carray.size_` is not 0.
 */
template <typename T>
inline std::span<const T> array_view(const ArrayT<T> &carray) {
  return {carray.array_, carray.size_};
}

/**
 * @brief Copies a C string array into a `std::string`.
 *
 * A `CharArray` holds the terminating `'\0'` in its last element, so a string
 * of `n` characters has size `n + 1`. An array of size 0 gives the empty
 * string.
 *
 * @param cstr array to read
 * @return the characters up to the terminator
 * @throws std::invalid_argument if the array has a nonzero size and a null
 * pointer or does not end with `'\0'`.
 * @see copy_to_charray_from_string
 */
inline std::string charray_to_string(const CharArray &cstr) {
  if (cstr.size_ < 1)
    return "";
  if (cstr.array_ == nullptr || cstr.array_[cstr.size_ - 1] != '\0')
    throw std::invalid_argument("Corrupted CharArray");
  return std::string(cstr.array_);
}

/**
 * @brief Writes a `std::string` into a C string array allocated in a
 * collector.
 *
 * Gives `cstr` the size `str.size() + 1` and a new array from `gc`, then
 * copies the characters and the terminating `'\0'`. An array `cstr` held
 * before stays in the collector until it is released.
 *
 * @param[out] cstr array to fill
 * @param str string to copy
 * @param[in,out] gc collector that owns the new array
 * @see charray_to_string
 */
inline void copy_to_charray_from_string(CharArray &cstr, const std::string &str,
                                        GC &gc) {
  const auto str_size = str.size();
  cstr.resize(str_size + 1, gc);
  if (str_size > 0)
    str.copy(cstr.array_, str_size);
  cstr.array_[str_size] = '\0';
}

/**
 * @brief Copies a `std::string` into a new C string array.
 *
 * Both the `CharArray` and its characters are allocated in `gc`.
 *
 * @param str string to copy
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 * @see copy_to_charray_from_string
 */
inline CharArray *string_to_charray(const std::string &str, GC &gc) {
  auto ca_ptr = gc.make_collected<CharArray>();
  copy_to_charray_from_string(*ca_ptr, str, gc);
  return ca_ptr;
}

/**
 * @brief Copies an array of C strings into a vector of strings.
 *
 * @param cstrings array to read
 * @return one string per element, in order
 * @throws std::invalid_argument if the array has a nonzero size and a null
 * pointer, or if an element is corrupted (see `charray_to_string`).
 */
std::vector<std::string>
nested_charray_to_string_vector(const NestedCharArray &cstrings);

/**
 * @brief Writes a vector of strings into an array of C strings allocated in a
 * collector.
 *
 * @param[out] cstrings array to fill, resized to `strings.size()`
 * @param strings strings to copy, in order
 * @param[in,out] gc collector that owns the new arrays
 * @see copy_to_charray_from_string
 */
void copy_to_nested_charray_from_string_vector(
    NestedCharArray &cstrings, const std::vector<std::string> &strings, GC &gc);

/**
 * @brief Copies a vector of strings into a new array of C strings.
 *
 * @param strings strings to copy, in order
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 * @see copy_to_nested_charray_from_string_vector
 */
inline NestedCharArray *
string_vector_to_nested_charray(const std::vector<std::string> &strings,
                                GC &gc) {
  auto cstrings = gc.make_collected<NestedCharArray>();
  copy_to_nested_charray_from_string_vector(*cstrings, strings, gc);
  return cstrings;
}

/**
 * @brief Copies a C array of scalars into a vector.
 *
 * @tparam T element type
 * @param carray array to read
 * @return the elements in order; empty for an array of size 0
 * @throws std::invalid_argument if the array has a nonzero size and a null
 * pointer.
 */
template <Arithmetic T>
inline std::vector<T> array_to_vector(const ArrayT<T> &carray) {
  if (carray.size_ < 1)
    return {};
  if (carray.array_ == nullptr)
    throw std::invalid_argument("Corrupted ArrayT");
  const auto view = array_view(carray);
  return std::vector<T>(view.begin(), view.end());
}

/**
 * @brief Copies a C array of arrays of scalars into a vector of vectors.
 *
 * @tparam T element type
 * @param nested_carray array to read
 * @return one vector per inner array, in order; empty for an array of size 0
 * @throws std::invalid_argument if the outer or an inner array has a nonzero
 * size and a null pointer.
 * @see array_to_vector
 */
template <Arithmetic T>
inline std::vector<std::vector<T>>
nested_array_to_nested_vector(const ArrayT<ArrayT<T>> &nested_carray) {
  if (nested_carray.size_ < 1)
    return {};
  if (nested_carray.array_ == nullptr)
    throw std::invalid_argument("Corrupted NestedTarray");
  std::vector<std::vector<T>> nvec(nested_carray.size_);
  std::ranges::transform(array_view(nested_carray), nvec.begin(),
                         array_to_vector<T>);
  return nvec;
}

/**
 * @brief Copies a C array of scalars into a set.
 *
 * @tparam T element type
 * @param carray array to read
 * @return the elements as a set; empty for an array of size 0
 * @throws std::invalid_argument if the array has a nonzero size and a null
 * pointer, or if it holds a value twice.
 */
template <Arithmetic T>
inline std::set<T> array_to_set(const ArrayT<T> &carray) {
  if (carray.size_ < 1)
    return {};
  if (carray.array_ == nullptr)
    throw std::invalid_argument("Corrupted ArrayT");
  const auto view = array_view(carray);
  std::set<T> set(view.begin(), view.end());
  if (set.size() != carray.size_)
    throw std::invalid_argument("Corrupted set from ArrayT");
  return set;
}

/**
 * @brief Copies a C array of arrays of scalars into a vector of sets.
 *
 * @tparam T element type
 * @param nested_carray array to read
 * @return one set per inner array, in order; empty for an array of size 0
 * @throws std::invalid_argument if the outer or an inner array has a nonzero
 * size and a null pointer, or if an inner array holds a value twice.
 * @see array_to_set
 */
template <Arithmetic T>
inline std::vector<std::set<T>>
nested_array_to_set_vector(const ArrayT<ArrayT<T>> &nested_carray) {
  if (nested_carray.size_ < 1)
    return {};
  if (nested_carray.array_ == nullptr)
    throw std::invalid_argument("Corrupted NestedTarray");
  std::vector<std::set<T>> setvec(nested_carray.size_);
  std::ranges::transform(array_view(nested_carray), setvec.begin(),
                         array_to_set<T>);
  return setvec;
}

/**
 * @brief Writes a collection of scalars into a C array allocated in a
 * collector.
 *
 * Gives `carray` the size of the collection and a new array from `gc` (a null
 * pointer for an empty collection), and copies the elements in iteration
 * order.
 *
 * @tparam CollectionT container of arithmetic values with `size()`
 * @param[out] carray array to fill
 * @param collection values to copy
 * @param[in,out] gc collector that owns the new array
 */
template <ArithmeticCollection CollectionT>
void copy_to_array_from_collection(
    ArrayT<typename CollectionT::value_type> &carray,
    const CollectionT &collection, GC &gc) {
  carray.resize(collection.size(), gc);
  std::size_t t_idx = 0;
  for (const auto &t : collection)
    carray.array_[t_idx++] = t;
}

/**
 * @brief Copies a collection of scalars into a new C array.
 *
 * Both the `ArrayT` and its elements are allocated in `gc`.
 *
 * @tparam CollectionT container of arithmetic values with `size()`
 * @param collection values to copy
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 * @see copy_to_array_from_collection
 */
template <ArithmeticCollection CollectionT>
inline ArrayT<typename CollectionT::value_type> *
collection_to_array(const CollectionT &collection, GC &gc) {
  auto ta_ptr = gc.make_collected<ArrayT<typename CollectionT::value_type>>();
  copy_to_array_from_collection(*ta_ptr, collection, gc);
  return ta_ptr;
}

/**
 * @brief Writes a collection of collections of scalars into a C array of
 * arrays allocated in a collector.
 *
 * @tparam NestedCollectionT container of containers of arithmetic values
 * @param[out] nested_carray array to fill, resized to the outer size
 * @param nested_collection values to copy
 * @param[in,out] gc collector that owns the new arrays
 * @see copy_to_array_from_collection
 */
template <NestedArithmeticCollection NestedCollectionT>
void copy_to_nested_array_from_nested_collection(
    ArrayT<ArrayT<typename NestedCollectionT::value_type::value_type>>
        &nested_carray,
    const NestedCollectionT &nested_collection, GC &gc) {
  nested_carray.resize(nested_collection.size(), gc);
  std::size_t ta_idx = 0;
  for (const auto &collection : nested_collection)
    copy_to_array_from_collection(nested_carray.array_[ta_idx++], collection,
                                  gc);
}

/**
 * @brief Copies a collection of collections of scalars into a new C array of
 * arrays.
 *
 * @tparam NestedCollectionT container of containers of arithmetic values
 * @param nested_collection values to copy
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 * @see copy_to_nested_array_from_nested_collection
 */
template <NestedArithmeticCollection NestedCollectionT>
inline ArrayT<ArrayT<typename NestedCollectionT::value_type::value_type>> *
nested_collection_to_nested_array(const NestedCollectionT &nested_collection,
                                  GC &gc) {
  auto nta_ptr = gc.make_collected<
      ArrayT<ArrayT<typename NestedCollectionT::value_type::value_type>>>();
  copy_to_nested_array_from_nested_collection(*nta_ptr, nested_collection, gc);
  return nta_ptr;
}

/**
 * @brief Fills a view of the indexes and positions of a set of nodes.
 *
 * The view points into `inc`, which must outlive it: node indexes in
 * `indexes_` and positions in `coordinates_`, stored per dimension (every x,
 * then every y, then every z), so the coordinate of axis `a` of node `i` is
 * `coordinates_[i + a * node_count_]`. Without nodes both pointers are null.
 *
 * @param[out] nvs view to fill
 * @param inc node indexes and coordinates to view
 * @throws std::runtime_error if `inc` is inconsistent: nodes without
 * dimensions or dimensions without nodes, or a coordinate count other than
 * `dimensions_ * node_count_`.
 */
void make_view_from_indexed_node_coords(NodesViewStruct &nvs,
                                        const IndexedNodeCoordinates &inc);

/**
 * @brief Allocates a view of the indexes and positions of a set of nodes in a
 * collector.
 *
 * @param inc node indexes and coordinates to view, which must outlive the
 * view
 * @param[in,out] gc collector that owns the view structure
 * @return the new view structure, valid until the collector is released; the
 * data it points to must outlive its use (see the file description)
 * @throws std::runtime_error as the overload that fills a view.
 * @see make_view_from_indexed_node_coords(NodesViewStruct &, const
 * IndexedNodeCoordinates &)
 */
inline NodesViewStruct *
make_view_from_indexed_node_coords(const IndexedNodeCoordinates &inc, GC &gc) {
  const auto nvs = gc.make_collected<NodesViewStruct>();
  make_view_from_indexed_node_coords(*nvs, inc);
  return nvs;
}

/**
 * @brief Fills a view of a list of positions.
 *
 * The view points into `coordinates`, which must outlive it. The positions are
 * stored per point (x, y(, z) of each position in turn), and `coord_count_`
 * counts values, not points. An empty list leaves the count and the pointer of
 * the view unchanged: the caller passes a fresh structure, whose count is 0
 * and pointer null.
 *
 * @param[out] pvs view to fill
 * @param dimensions number of coordinates of each position, 2 or 3
 * @param coordinates values to view
 * @throws std::invalid_argument if `dimensions` is not 2 or 3 or the number of
 * values is not a multiple of `dimensions`.
 */
void make_view_from_positions(PositionViewStruct &pvs, const dim_t dimensions,
                              const std::vector<space_t> &coordinates);

/**
 * @brief Allocates a view of a list of positions in a collector.
 *
 * @param dimensions number of coordinates of each position, 2 or 3
 * @param coordinates values to view, which must outlive the view
 * @param[in,out] gc collector that owns the view structure
 * @return the new view structure, valid until the collector is released; the
 * data it points to must outlive its use (see the file description)
 * @throws std::invalid_argument as the overload that fills a view.
 * @see make_view_from_positions(PositionViewStruct &, const dim_t, const
 * std::vector<space_t> &)
 */
inline PositionViewStruct *
make_view_from_positions(const dim_t dimensions,
                         const std::vector<space_t> &coordinates, GC &gc) {
  const auto pvs = gc.make_collected<PositionViewStruct>();
  make_view_from_positions(*pvs, dimensions, coordinates);
  return pvs;
}

/**
 * @brief Fills a view of the connections exchanged with each partner rank.
 *
 * Gives `cvpa` one entry per partner rank, in the unspecified order of the
 * map. Each entry holds the rank and a view of its connections with one
 * partition per element of `partitioned_connections_`: the number of
 * partitions, and tables with the size and the source, target, weight and
 * delay arrays of each partition. The tables are allocated in `gc`; the arrays
 * they point at are those of `ci_map`, which must outlive the view (the
 * manager's connection map keeps them until the connection call is cleared).
 *
 * @param[out] cvpa pairs of partner rank and connection view to fill
 * @param ci_map connections by partner rank
 * @param[in,out] gc collector that owns the entries and the pointer tables
 * @throws std::runtime_error if a partition holds no connection.
 */
void make_view_from_conn_info_map(
    ConnectionViewPairArray &cvpa,
    const std::unordered_map<vp_t, RankConnectionInfo> &ci_map, GC &gc);

/**
 * @brief Allocates the views of the incoming and outgoing connections of a
 * connection call.
 *
 * The first element of the result views `dci.incoming_connections_`, the
 * second `dci.outgoing_connections_`.
 *
 * @param dci connections of the call, which must outlive the views
 * @param[in,out] gc collector that owns the result and the pointer tables
 * @return the new pair, valid until the collector is released; the connection
 * arrays stay valid until `CAPI::clear_spatial_connections` or a reset
 * @throws std::runtime_error as `make_view_from_conn_info_map`.
 */
inline RemoteConnectionViewPair *
make_view_from_distributed_connection_info(const DistributedConnectionInfo &dci,
                                           GC &gc) {
  const auto rcvp = gc.make_collected<RemoteConnectionViewPair>();
  make_view_from_conn_info_map(rcvp->first_, dci.incoming_connections_, gc);
  make_view_from_conn_info_map(rcvp->second_, dci.outgoing_connections_, gc);
  return rcvp;
}

/**
 * @brief Fills a view of the connection counts with each partner rank.
 *
 * The view points into `cc`, which must outlive it. A direction without
 * partner ranks leaves its fields unchanged: the caller passes a fresh
 * structure, whose counts are 0 and pointers null.
 *
 * @param[out] cc_view view to fill
 * @param cc counts to view
 * @throws std::invalid_argument if the rank arrays of `cc` do not have the
 * sizes `incoming_ranks_` and `outgoing_ranks_`.
 */
void make_view_from_connection_counts(ConnectionCountsViewStruct &cc_view,
                                      const ConnectionCounts &cc);

/**
 * @brief Allocates a view of the connection counts in a collector.
 *
 * @param cc counts to view, which must outlive the view
 * @param[in,out] gc collector that owns the view structure
 * @return the new view structure, valid until the collector is released; the
 * data it points to must outlive its use (see the file description)
 * @throws std::invalid_argument as the overload that fills a view.
 * @see make_view_from_connection_counts(ConnectionCountsViewStruct &, const
 * ConnectionCounts &)
 */
inline ConnectionCountsViewStruct *
make_view_from_connection_counts(const ConnectionCounts &cc, GC &gc) {
  const auto cc_view = gc.make_collected<ConnectionCountsViewStruct>();
  make_view_from_connection_counts(*cc_view, cc);
  return cc_view;
}

/**
 * @brief Fills a view of the vertices of the tiles of the local rank and of
 * their leaves.
 *
 * The view points into `grid_vertices`, which must outlive it. The vertices
 * of each tile (and of each leaf of each tile) are consecutive, with all
 * coordinates of a vertex adjacent. The three pointers are null when
 * `num_tiles_ * vertices_per_tile_ * dimensions_` is 0.
 *
 * @param[out] cgrid_vertices view to fill
 * @param grid_vertices vertices to view
 * @throws std::runtime_error if the sizes of the arrays of `grid_vertices` do
 * not match its counts, or there are fewer leaf than tile values.
 */
void make_view_from_grid_vertex_map(GridViewStruct &cgrid_vertices,
                                    const GridVertexMap &grid_vertices);

/**
 * @brief Allocates a view of the grid vertices in a collector.
 *
 * @param grid_vertices vertices to view, which must outlive the view
 * @param[in,out] gc collector that owns the view structure
 * @return the new view structure, valid until the collector is released; the
 * data it points to must outlive its use (see the file description)
 * @throws std::runtime_error as the overload that fills a view.
 * @see make_view_from_grid_vertex_map(GridViewStruct &, const GridVertexMap &)
 */
inline GridViewStruct *
make_view_from_grid_vertex_map(const GridVertexMap &grid_vertices, GC &gc) {
  auto cgrid_vertices = gc.make_collected<GridViewStruct>();
  make_view_from_grid_vertex_map(*cgrid_vertices, grid_vertices);
  return cgrid_vertices;
}

/**
 * @brief Writes the node sequences of a population into a C array of pairs
 * allocated in a collector.
 *
 * Copies the data: one entry per rank, in the unspecified order of the map,
 * holding the rank and an array of pairs of tile index and node sequence (the
 * first node index and the number of nodes) in the order of the tile map.
 *
 * @param[out] cdtns array to fill
 * @param dtns node sequences by rank and tile
 * @param[in,out] gc collector that owns the new arrays
 */
void copy_to_tns_pair_array_from_dist_tns_map(
    TiledNodeSequencePairArray &cdtns,
    const DistributedTiledNodeSequenceMap &dtns, GC &gc);

/**
 * @brief Copies the node sequences of a population into a new C array.
 *
 * @param dtns node sequences by rank and tile
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 * @see copy_to_tns_pair_array_from_dist_tns_map
 */
inline TiledNodeSequencePairArray *
dist_tns_map_to_tns_pair_array(const DistributedTiledNodeSequenceMap &dtns,
                               GC &gc) {
  auto cdtns = gc.make_collected<TiledNodeSequencePairArray>();
  copy_to_tns_pair_array_from_dist_tns_map(*cdtns, dtns, gc);
  return cdtns;
}

/**
 * @brief Writes the recorded timer data into a pair of C arrays allocated in a
 * collector.
 *
 * Copies the data: the first array holds the name and the time of each rank
 * timer, the second the name and the times of each thread timer, in the
 * unspecified order of the maps.
 *
 * @param[out] ctimes pair of arrays to fill
 * @param times the `RecordedTimes` to read, whose `rank_times_` and
 * `thread_times_` maps are copied (not the times of one thread timer)
 * @param[in,out] gc collector that owns the new arrays
 */
void copy_to_timer_data_pair_array_from_timer_data_map(
    RecordedTimesArrayPair &ctimes, const RecordedTimes &times, GC &gc);

/**
 * @brief Copies the recorded timer data into a new pair of C arrays.
 *
 * @param times recorded times
 * @param[in,out] gc collector that owns the result
 * @return the new pair, valid until the collector is released
 * @see copy_to_timer_data_pair_array_from_timer_data_map
 */
inline RecordedTimesArrayPair *
recorded_times_to_array_pair(const RecordedTimes &times, GC &gc) {
  auto ctimes = gc.make_collected<RecordedTimesArrayPair>();
  copy_to_timer_data_pair_array_from_timer_data_map(*ctimes, times, gc);
  return ctimes;
}

/**
 * @brief Copies the registry names the C API accepts into a new C array.
 *
 * One entry per registry, each holding its key and the names it accepts:
 * `tile_shapes`, `mask_shapes`, `distribution_modes`, `connection_rules`,
 * `unary_functions`, `displacement_functions` and `random_generators` (the
 * engines of the configured RNG width). Python caches this table as its
 * registry of accepted names.
 *
 * @param[in,out] gc collector that owns the result
 * @return the new array, valid until the collector is released
 */
ParameterNamesPairArray *generate_param_name_pair_array(GC &gc);

/**
 * @brief Describes the memory layout of every type crossing the C boundary.
 *
 * Copies a table with one entry per path. The first element of an entry is a
 * path: a type name (`NodesViewStruct`, `vp_t`, ...), then `.<n>` for field
 * `n` of a structure (counted from 0 in declaration order) and `*` for each
 * pointer level, e.g. `NodesViewStruct.3*` for the pointee of the fourth
 * field. The second is an array of `size_t` values: the `ABI_KIND` (kind
 * of scalar, pointer or structure), `sizeof` and `alignof`, and for
 * a structure the `offsetof` of each field. The table covers the typedefs of
 * `sapi_config.h` used at the boundary, a few plain C types, and every
 * structure passed by value or pointer, down to the scalars.
 * `ll_sapi.check_abi_layout` compares it with its ctypes mirrors at the first
 * spatial call, so a change on one side only fails with the names of the
 * mismatched types instead of misreading memory. A new boundary structure
 * adds its entries here.
 *
 * @param[in,out] gc collector that owns the result
 * @return the new table, valid until the collector is released
 */
AbiLayoutPairArray *generate_abi_layout_pair_array(GC &gc);

/**
 * @brief Copies the grid parameters of the C boundary into C++ containers.
 *
 * @param gps grid parameters to read
 * @return the parameters as a `GridParameters`
 * @throws std::invalid_argument if an array of `gps` is corrupted (see
 * `array_to_vector` and `charray_to_string`).
 */
GridParameters gpstruct_to_grid_params(const GPStruct &gps);

/**
 * @brief Copies the mask parameters of the C boundary into C++ containers.
 *
 * @param mps mask parameters to read
 * @return the parameters as a `MaskParameters`
 * @throws std::invalid_argument if an array of `mps` is corrupted (see
 * `array_to_vector` and `charray_to_string`).
 */
MaskParameters mpstruct_to_mask_params(const MPStruct &mps);

/**
 * @brief Copies the connection parameters of the C boundary into C++
 * containers.
 *
 * @param cps connection parameters to read
 * @return the parameters as a `ConnectionParameters`
 * @throws std::invalid_argument if an array of `cps` is corrupted (see
 * `array_to_vector`, `nested_array_to_nested_vector` and
 * `nested_charray_to_string_vector`).
 */
ConnectionParameters cpstruct_to_conn_params(const CPStruct &cps);
} // namespace sapi

#endif
