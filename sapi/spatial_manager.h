/*
 *  spatial_manager.h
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

#ifndef SPATIAL_MANAGER_H
#define SPATIAL_MANAGER_H

#include <cstddef>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "connection_containers.h"
#include "enum_store.h"
#include "grid_neighborhood.h"
#include "node_containers.h"
#include "random_manager.h"
#include "spatial_containers.h"
#include "timer_manager.h"

namespace sapi {
// The members of the manager that do not depend on the grid's dimensions
struct SpatialManagerState {
  SpatialManagerState() = default;
  SpatialManagerState(const vp_t local_rank, const vp_t num_processes);

  TimerManager timer_manager_;
  RandomManager random_manager_;
  bool rng_used_ = false;
  GridNeighborhood grid_neighborhood_;
  std::deque<DistributedTiledNodeSequenceMap>
      cached_distributed_tiled_node_sequences_;
  std::deque<DistributedConnectionInfo> cached_connection_maps_;
  // Node indexes of the populations of this grid (a reset starts a new
  // manager), to reject reused ones
  RankNodeIntervals used_node_intervals_;
  TimerRegister *rank_timer_registry_ = nullptr;

  void initialize_managers();

  void throw_if_rng_used(const char *const operation) const;
};

// The members that depend on the dimensions (tile grid, node collections,
// registries, mask and connection arrays). DimensionState<CoordT> is defined
// in spatial_manager.cpp only, so the spatial infrastructure is compiled
// there and nowhere else (GCC's inlining limits are per translation unit).
struct BaseDimensionState;

class SpatialManager {
public:
  // dimensions: 2 or 3 (std::invalid_argument otherwise); the rank and the
  // number of processes come from MPI unless given
  explicit SpatialManager(const std::size_t dimensions);
  SpatialManager(const std::size_t dimensions, const vp_t local_rank,
                 const vp_t num_processes);
  SpatialManager(const SpatialManager &) = delete;
  SpatialManager(SpatialManager &&) = delete;
  ~SpatialManager() noexcept;

  SpatialManager &operator=(const SpatialManager &) = delete;
  SpatialManager &operator=(SpatialManager &&) = delete;

  void set_rng_seed(const rng_seed_t seed);

  void set_rng_type(const std::string &name);

  // True once random numbers were drawn; from then on the operations that
  // reset the RNG streams (seed, type, thread count) are refused. Code that
  // configures OpenMP checks this before changing the thread count.
  bool rng_used() const noexcept;

  const DistributedTiledNodeSequenceMap &
  get_distributed_node_sequence(const std::size_t index) const;

  const DistributedConnectionInfo &
  get_connection_map(const std::size_t index) const;

  ConnectionCounts get_connection_counts(const std::size_t index);

  RecordedTimes get_timer_data() const;

  void clear_connection_map(const std::size_t index);

  bool is_initialized() const;

  void update_num_threads();

  void
  initialize_tile_grid(std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
                       const GridParameters &grid_parameters);

  NodeCountVector distribute_nodes_in_grid(
      const largenodeidx_t num_nodes,
      const std::optional<std::set<tileidx_t>> &target_tiles,
      const uint8_t distribution_mode);

  std::pair<NodeCountVector, std::vector<space_t>>
  insert_positions_in_grid(const dim_t dimensions,
                           const std::span<const space_t> &coordinates);

  std::size_t
  generate_nodes_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank,
                          const uint8_t distribution_mode);

  std::size_t
  insert_positions_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank);

  std::pair<std::size_t, const DistributedConnectionInfo *>
  compute_spatial_connections(
      const std::size_t source_index, const std::size_t target_index,
      const MaskParameters &mask_parameters,
      const ConnectionParameters &connection_parameters);

  IndexedNodeCoordinates get_nodes(const std::optional<std::size_t> &index,
                                   const MaskParameters &mask_parameters);

  GridVertexMap get_grid_vertices();

protected:
  dim_t dimensions_;
  SpatialManagerState state_;
  std::unique_ptr<BaseDimensionState> dimension_state_;

  // Calls function with the dimension state cast to its type
  template <typename FunctionT> decltype(auto) _dispatch(FunctionT &&function);
  template <typename FunctionT>
  decltype(auto) _dispatch(FunctionT &&function) const;
};
} // namespace sapi

#endif
