/*
 *  c_api.cpp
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

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "api_converters.h"
#include "c_api.h"
#include "enum_store.h"
#include "grid_centering.h"
#include "spatial_manager.h"

/**
 * @file c_api.cpp
 * @brief Definitions of `CAPI`: the configuration, the guarded forwarding to
 * the spatial manager and the conversions to the C structures.
 *
 * Holds the ABI layer only. It sees the declarations of `SpatialManager`
 * (`spatial_manager.h`) and the converters of `api_converters.h`; the spatial
 * infrastructure, including the connection loops, is compiled in
 * `spatial_manager.cpp`. Each entry point converts its C arguments, calls the
 * manager and wraps the result in a structure kept by a garbage collector
 * (distribution modes are converted here, by the file-local
 * `get_distribution_mode`);
 * the exceptions of the converters and the manager propagate to the C layer
 * (see the group `capi`). The members are documented in `c_api.h`.
 *
 * @ingroup capi
 */

namespace sapi {
namespace {
/**
 * @brief Converts a distribution mode given as an integer to
 * `DISTRIBUTION_MODE`.
 *
 * Valid values are those of the enumerators `FREE`, `SQUEEZED` and
 * `BALANCED`. The conversion is the validation of the mode: the C API runs
 * it before the manager sees the mode, before any parallel region and on data
 * every rank holds.
 *
 * @tparam I integral type of the mode
 * @param mode mode as an integer, such as the one passed through the C API
 * @return the mode
 * @throws std::invalid_argument if `mode` is no valid mode
 * @ingroup capi
 */
template <typename I>
  requires std::integral<std::remove_cvref_t<I>>
constexpr DISTRIBUTION_MODE get_distribution_mode(const I mode) {
  switch (mode) {
  case static_cast<uint8_t>(DISTRIBUTION_MODE::FREE):
    return DISTRIBUTION_MODE::FREE;
  case static_cast<uint8_t>(DISTRIBUTION_MODE::SQUEEZED):
    return DISTRIBUTION_MODE::SQUEEZED;
  case static_cast<uint8_t>(DISTRIBUTION_MODE::BALANCED):
    return DISTRIBUTION_MODE::BALANCED;
  default:
    throw std::invalid_argument("Invalid distribution mode");
  }
}
} // namespace

CAPI::CAPI(CAPI &&) noexcept = default;
CAPI::~CAPI() noexcept = default;
CAPI &CAPI::operator=(CAPI &&) noexcept = default;

/**
 * @brief Whether OpenMP still has to be initialized: cleared by the first
 * `CAPI` constructed in the process.
 */
static bool INIT_OMP_ONCE = true;

CAPI::CAPI() {
  if (INIT_OMP_ONCE) {
    init_omp(1);
    INIT_OMP_ONCE = false;
  }
}

ParameterNamesPairArray *CAPI::get_parameter_names() {
  return generate_param_name_pair_array(gc_);
}

AbiLayoutPairArray *CAPI::get_abi_layout() {
  return generate_abi_layout_pair_array(gc_);
}

SpaceTArray *CAPI::centered_grid_origin(const GPStruct &grid_parameters) {
  const auto params = gpstruct_to_grid_params(grid_parameters);
  switch (params.grid_dimensions_.size()) {
  case 2:
    return collection_to_array(sapi::centered_grid_origin<Coord2D>(params),
                               gc_);

  case 3:
    return collection_to_array(sapi::centered_grid_origin<Coord3D>(params),
                               gc_);

  default:
    throw std::invalid_argument("Invalid grid dimensions");
  }
}

void CAPI::reset() {
  gc_.free_gc();
  view_gc_.free_gc();
  spatial_manager_.reset();
  seed_ = DEFAULT_BASE_SEED_;
  rng_type_ = DEFAULT_RNG_TYPE_;
}

void CAPI::free_gc() { gc_.free_gc(); }

void CAPI::free_view_gc() { view_gc_.free_gc(); }

vp_t CAPI::get_rank() const { return local_rank_; }

void CAPI::set_rank(const vp_t rank) {
  if (spatial_manager_ != nullptr)
    throw std::runtime_error("API is already initialized");
  if (rank < 0)
    throw std::runtime_error("Invalid MPI rank");

  local_rank_ = rank;
}

vp_t CAPI::get_num_processes() const { return num_processes_; }

void CAPI::set_num_processes(const vp_t num_processes) {
  if (spatial_manager_ != nullptr)
    throw std::runtime_error("API is already initialized");
  if (num_processes < 1)
    throw std::runtime_error("Invalid MPI num processes");

  num_processes_ = num_processes;
}

vp_t CAPI::get_num_threads() const { return get_max_omp_threads(); }

void CAPI::set_num_threads(const vp_t num_threads) {
  // Checked before OpenMP changes, so a refusal leaves the per-thread data
  // sized for the current team
  if (spatial_manager_ != nullptr && spatial_manager_->rng_used())
    throw std::runtime_error(
        "Cannot change the number of threads after random numbers were drawn");

  set_max_omp_threads(num_threads);
  if (spatial_manager_ != nullptr)
    spatial_manager_->update_num_threads();
}

rng_seed_t CAPI::get_rng_seed() const { return seed_; }

void CAPI::set_rng_seed(const rng_seed_t seed) {
  // Stored only once the manager accepted it
  if (spatial_manager_ != nullptr)
    spatial_manager_->set_rng_seed(seed);
  seed_ = seed;
}

CharArray *CAPI::get_rng_type() { return string_to_charray(rng_type_, gc_); }

void CAPI::set_rng_type(const CharArray &rng_type) {
  // Stored only once the manager accepted it
  auto name = charray_to_string(rng_type);
  if (spatial_manager_ != nullptr)
    spatial_manager_->set_rng_type(name);
  rng_type_ = std::move(name);
}

void CAPI::generate_tile_grid(const NestedTileIdxArray &rank_tiles_ownership,
                              const GPStruct &grid_parameters) {
  if (spatial_manager_ != nullptr)
    throw std::runtime_error(
        "Cannot initialize spatial grid more than once without resetting api");

  // The manager checks the dimension count itself; only a count dim_t cannot
  // hold is rejected here, before it would be narrowed
  if (std::cmp_less(std::numeric_limits<dim_t>::max(),
                    grid_parameters.grid_dimensions_.size_))
    throw std::invalid_argument("Invalid grid dimensions");

  // Configured and initialized locally, so a failure at any point leaves the
  // api without a manager and the original exception propagates unchanged.
  auto manager = std::make_unique<SpatialManager>(
      static_cast<dim_t>(grid_parameters.grid_dimensions_.size_), local_rank_,
      num_processes_);

  if (seed_ != DEFAULT_BASE_SEED_)
    manager->set_rng_seed(seed_);

  if (rng_type_ != DEFAULT_RNG_TYPE_)
    manager->set_rng_type(rng_type_);

  manager->initialize_tile_grid(
      nested_array_to_set_vector(rank_tiles_ownership),
      gpstruct_to_grid_params(grid_parameters));

  spatial_manager_ = std::move(manager);
}

SpatialManager &CAPI::_manager() const {
  if (spatial_manager_ == nullptr)
    throw std::runtime_error("Spatial grid not initialized yet");
  return *spatial_manager_;
}

void CAPI::validate_distribution_modes(
    const uint8_t grid_distribution_mode,
    const uint8_t tile_distribution_mode) const {
  get_distribution_mode(grid_distribution_mode);
  get_distribution_mode(tile_distribution_mode);
}

NodeCountVector CAPI::generate_nodes_in_grid(const largenodeidx_t num_nodes,
                                             const TileIdxArray &target_tiles,
                                             const uint8_t distribution_mode) {
  auto &manager = _manager();

  std::optional<std::set<tileidx_t>> set;
  if (target_tiles.size_ > 0)
    set.emplace(array_to_set(target_tiles));

  return manager.distribute_nodes_in_grid(
      num_nodes, set, get_distribution_mode(distribution_mode));
}

std::size_t CAPI::generate_nodes_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank,
    const uint8_t distribution_mode) {
  return _manager().generate_nodes_in_tiles(
      node_sequences_per_rank, get_distribution_mode(distribution_mode));
}

std::pair<NodeCountVector, CoordinatesViewStruct *>
CAPI::insert_positions_in_grid(const CoordinatesViewStruct &positions) {
  auto &manager = _manager();

  // No positions (an empty population) may come without a pointer
  if (positions.coordinates_ == nullptr && positions.count_ != 0)
    throw std::invalid_argument("Invalid positions to insert");
  // The value count must not wrap around; the manager limits the count further
  if (0 < positions.dimensions_ &&
      std::numeric_limits<std::size_t>::max() / positions.dimensions_ <
          positions.count_)
    throw std::invalid_argument("Too many positions to insert");

  auto [node_counts_per_rank, leftovers] = manager.insert_positions_in_grid(
      positions.dimensions_,
      std::span<const space_t>(positions.coordinates_,
                               positions.count_ * positions.dimensions_));

  auto uptr = std::make_unique<CoordinatesVector>(std::move(leftovers));
  // The data is collected only once its view is built, as in
  // view_node_positions
  const auto view = make_view_from_coordinates_vector(*uptr, gc_);
  gc_.collect(std::move(uptr));

  return std::make_pair(std::move(node_counts_per_rank), view);
}

std::size_t CAPI::insert_positions_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank) {
  return _manager().insert_positions_in_tiles(node_sequences_per_rank);
}

bool CAPI::discard_pending_node_generation() {
  return _manager().discard_pending_node_generation();
}

bool CAPI::discard_pending_node_insertion() {
  return _manager().discard_pending_node_insertion();
}

std::pair<std::size_t, const DistributedConnectionInfo *>
CAPI::compute_spatial_connections(const std::size_t source_index,
                                  const std::size_t target_index,
                                  const MPStruct &mask_parameters,
                                  const CPStruct &connection_parameters) {
  return _manager().compute_spatial_connections(
      source_index, target_index, mpstruct_to_mask_params(mask_parameters),
      cpstruct_to_conn_params(connection_parameters));
}

CoordinatesViewStruct *
CAPI::view_node_positions(const OptionalIndex &index,
                          const MPStruct &mask_parameters, const bool as_view) {
  auto &manager = _manager();

  std::optional<std::size_t> opt_idx;
  if (index.first_)
    opt_idx.emplace(index.second_);

  auto uptr = std::make_unique<CoordinatesVector>(
      manager.get_nodes(opt_idx, mpstruct_to_mask_params(mask_parameters)));
  // The data is collected only once its view is built, so a failed view
  // leaves only its empty view structure behind, not the data
  auto &collector = as_view ? view_gc_ : gc_;
  const auto view = make_view_from_coordinates_vector(*uptr, collector);
  collector.collect(std::move(uptr));

  return view;
}

RemoteConnectionsViewPair *
CAPI::view_spatial_connections(const std::size_t index, const bool as_view) {
  return make_view_from_distributed_connection_info(
      _manager().get_connection_map(index), as_view ? view_gc_ : gc_);
}

ConnectionCountsViewStruct *
CAPI::view_connection_counts(const std::size_t index, const bool as_view) {
  auto uptr = std::make_unique<ConnectionCounts>(
      _manager().get_connection_counts(index));
  // The data is collected only once its view is built, so a failed view
  // leaves only its empty view structure behind, not the data
  auto &collector = as_view ? view_gc_ : gc_;
  const auto view = make_view_from_connection_counts(*uptr, collector);
  collector.collect(std::move(uptr));

  return view;
}

GridViewStruct *CAPI::view_grid_vertices(const bool as_view) {
  auto uptr = std::make_unique<GridVertexMap>(_manager().get_grid_vertices());
  // The data is collected only once its view is built, so a failed view
  // leaves only its empty view structure behind, not the data
  auto &collector = as_view ? view_gc_ : gc_;
  const auto view = make_view_from_grid_vertex_map(*uptr, collector);
  collector.collect(std::move(uptr));

  return view;
}

TiledNodeSequencePairArray *
CAPI::get_distributed_node_sequences(const std::size_t index) {
  return dist_tns_map_to_tns_pair_array(
      _manager().get_distributed_node_sequence(index), gc_);
}

RecordedTimesArrayPair *CAPI::get_timer_data() {
  return recorded_times_to_array_pair(_manager().get_timer_data(), gc_);
}

void CAPI::clear_spatial_connections(const std::size_t index) {
  _manager().clear_connection_map(index);
}
} // namespace sapi
