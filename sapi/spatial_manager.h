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

/**
 * @defgroup manager Spatial manager
 * @brief The manager that runs the pipeline of a spatial layer: the tile grid,
 * its populations, the connection calls and their results.
 *
 * One `SpatialManager` holds one layer, in 2D or in 3D, chosen by its
 * `dimensions` argument (2 or 3, otherwise it throws); the C API
 * (`CAPI::generate_tile_grid`) builds it for the dimension of the grid it is
 * given, and a reset of the API destroys it with all it holds. The calls
 * follow the pipeline:
 * - `initialize_tile_grid` generates the tile grid, assigns the tiles to their
 *   owning ranks and splits them; the calls that create or read nodes,
 *   connections and vertices need it first and throw `std::runtime_error`
 *   ("Spatial grid not initialized") before it, while the random settings,
 *   the timers and the cached results can be used without it;
 * - a population of nodes is created in two steps, naming the action of each:
 *   distributing the node counts over the grid
 *   (`distribute_nodes_in_grid`) and then generating the nodes in the tiles
 *   (`generate_nodes_in_tiles`), or inserting given positions in the grid
 *   (`insert_positions_in_grid`) and then inserting them in the tiles
 *   (`insert_positions_in_tiles`). Every first step is completed by exactly
 *   one second step, which returns the index of the population;
 * - `compute_spatial_connections` connects two populations by index with the
 *   masks and the rule of the call, and returns the index of the connection
 *   map and a pointer to it;
 * - `get_nodes` and `get_grid_vertices` export the nodes and the tile
 *   vertices of the local rank.
 *
 * The manager keeps what the calls produce, so that the caller refers to it by
 * index: the node sequences of each population
 * (`get_distributed_node_sequence`) and the connection map of each connection
 * call (`get_connection_map`, `get_connection_counts`,
 * `clear_connection_map`).
 *
 * Manager functionality dependent on user input is guarded behind a validation
 * step: in the first function that has enough context to check them (tile
 * indexes where the number of tiles and the ownership are known, split counts
 * where the tile shape is known), before any random number is drawn and before
 * any OpenMP region opens, from data every rank holds, so that all ranks throw
 * the same exception. Inside regions only asserts remain: no `throw`, `try` or
 * `catch`, because an exception that escapes a structured block ends the
 * program. The calls that draw random numbers set `rng_used` only once their
 * validation passed, so a rejected call leaves the random settings open; from
 * then on the operations that reset the random streams (the seed, the type and
 * the number of threads) are refused.
 *
 * Results are reproducible for the same number of MPI processes and threads
 * per process, as the pipeline draws from streams seeded per rank and thread;
 * only the multiset of connections is reproducible, not their order.
 */

/**
 * @file spatial_manager.h
 * @brief Declaration of `SpatialManager`, the object that runs the pipeline
 * of a spatial layer, and `SpatialManagerState`, its dimension-independent
 * members.
 *
 * `SpatialManager` is the interface of the group `manager` and the object the
 * C API (`c_api.h`) holds. Its members that do not depend on the number of
 * dimensions are in `SpatialManagerState`; the members that do (the tile grid,
 * the node collections, the creator registries, the mask and connection
 * generator arrays) are in a `DimensionState<CoordT>` that only
 * `spatial_manager.cpp` defines, reached through the `BaseDimensionState`
 * interface, so the spatial infrastructure is compiled there and nowhere else.
 * The terms of the pipeline (tiles, populations, masks, driver and pool nodes)
 * are defined in `tile_geometry.h`, `node_containers.h`, `mask.h` and
 * `spatial_communication.h`.
 *
 * @ingroup manager
 */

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
/**
 * @brief The members of the manager that do not depend on the dimensions of
 * the grid: the timers and random streams, the tile ownership, and what the
 * calls cache.
 *
 * The dimension-dependent members are in the `DimensionState<CoordT>` that
 * `spatial_manager.cpp` defines. The pipeline steps there take both. The
 * struct holds no tile grid or node coordinates: it holds the results the
 * caller refers to by index (node sequences, connection maps), the record of
 * used node indexes and the guard of the random settings.
 *
 * @ingroup manager
 */
struct SpatialManagerState {
  /**
   * @brief Builds the state with the rank and the number of processes of MPI.
   *
   * The random manager and the grid neighborhood query MPI when it is
   * available and take rank 0 of 1 process otherwise. Call
   * `initialize_managers` before the first use.
   */
  SpatialManagerState() = default;

  /**
   * @brief Builds the state for the given local rank and number of processes.
   *
   * Call `initialize_managers` before the first use.
   *
   * @param local_rank rank of the local process
   * @param num_processes number of processes
   * @throws std::invalid_argument if `local_rank` is negative or not below
   * `num_processes`.
   */
  SpatialManagerState(const vp_t local_rank, const vp_t num_processes);

  /** @cond */
  // Owns its managers and caches, which are never copied
  SpatialManagerState(const SpatialManagerState &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  SpatialManagerState(SpatialManagerState &&) noexcept = default;

  /** Destroys the state. */
  ~SpatialManagerState() noexcept = default;

  /** @cond */
  // See the copy constructor
  SpatialManagerState &operator=(const SpatialManagerState &) = delete;
  // The random manager has const members and cannot be move-assigned
  SpatialManagerState &operator=(SpatialManagerState &&) = delete;
  /** @endcond */

  /** Timers of the manager, per rank and per thread. */
  TimerManager timer_manager_;
  /** Random streams of the manager (seeded per rank and thread). */
  RandomManager random_manager_;
  /**
   * Whether random numbers were drawn, which refuses the operations that
   * reset the streams (see `throw_if_rng_used`). The steps that draw (the
   * distribution of node counts, which draws nothing for a population without
   * nodes but still sets it, the generation of nodes, the insertion of placed
   * positions and the connection calls) set it after their arguments were
   * validated. An insertion that places no position leaves it unset.
   */
  bool rng_used_ = false;
  /** Tile ownership of every rank and the rank neighborhoods it implies. */
  GridNeighborhood grid_neighborhood_;
  /**
   * Node sequences of the populations, by rank and tile, in creation order:
   * the index of a population is its position. A deque, so references stay
   * valid when a population is added.
   */
  std::deque<DistributedTiledNodeSequenceMap>
      cached_distributed_tiled_node_sequences_;
  /**
   * Connection maps of the connection calls, in call order: the index of a
   * call is its position. A deque, so the pointers handed out stay valid when
   * a call is added; a cleared map keeps its position.
   */
  std::deque<DistributedConnectionInfo> cached_connection_maps_;
  /**
   * Node index intervals of the populations of this grid, by rank, to reject
   * a population that reuses indexes of an earlier one (a reset starts a new
   * manager and with it an empty record).
   *
   * Each leaf keeps the coordinates of all populations of the grid together
   * and finds a population again by the index range of its node sequence, so
   * a reused index would silently merge two populations in views and
   * connections. `claim_node_sequences` checks and records the intervals.
   */
  RankNodeIntervals used_node_intervals_;
  /** Timer registry of the local rank, owned by `timer_manager_`. */
  TimerRegister *rank_timer_registry_ = nullptr;

  /**
   * @brief Initializes the timers and the random streams for the current
   * number of threads, and fetches the timer registry of the local rank.
   *
   * The timers start anew, and the random streams, including the counters of
   * the rank-paired seeds, are seeded again from the current seed and type.
   */
  void initialize_managers();

  /**
   * @brief Refuses an operation that would reset the random streams once
   * random numbers were drawn.
   *
   * Such operations may be called freely before any random number is drawn.
   *
   * @param operation what was attempted, in the words of the message ("set the
   * RNG seed")
   * @throws std::runtime_error ("Cannot <operation> after random numbers were
   * drawn") if `rng_used_` is set.
   */
  void throw_if_rng_used(const char *const operation) const;
};

// The members that depend on the dimensions (tile grid, node collections,
// registries, mask and connection arrays). DimensionState<CoordT> is defined
// in spatial_manager.cpp only, so the spatial infrastructure is compiled
// there and nowhere else.
struct BaseDimensionState;

/**
 * @brief Runs the pipeline of a spatial layer, in 2D or in 3D: the tile grid,
 * its populations of nodes and the connection calls, and keeps their results.
 *
 * The group description lists the calls in pipeline order. The constructor
 * selects the dimension: a `DimensionState<Coord2D>` or a
 * `DimensionState<Coord3D>` is built behind `BaseDimensionState`, and every
 * call forwards to the matching instantiation of the pipeline step
 * (`_dispatch`). The class is neither copyable nor movable.
 *
 * Threading premise: MPI and OpenMP are configured outside the manager. The
 * constructor takes the local rank and the number of processes, and the
 * manager queries the current OpenMP thread count when it builds its
 * per-thread data. Whoever changes the thread count checks `rng_used` first
 * and calls `update_num_threads` afterwards (`CAPI::set_num_threads` does
 * both); the thread count must not change once random numbers were drawn.
 *
 * References and pointers to the cached results stay valid until the manager
 * is destroyed; only `clear_connection_map` empties a connection map.
 *
 * @ingroup manager
 */
class SpatialManager {
public:
  /**
   * @brief Builds a manager of 2D or 3D grids; the rank and the number of
   * processes come from MPI (rank 0 of 1 without MPI).
   *
   * @param dimensions number of dimensions of the grid, 2 or 3
   * @throws std::invalid_argument ("Invalid grid dimensions") if `dimensions`
   * is neither 2 nor 3.
   */
  explicit SpatialManager(const dim_t dimensions);

  /**
   * @brief Builds a manager of 2D or 3D grids for the given rank and number of
   * processes.
   *
   * @param dimensions number of dimensions of the grid, 2 or 3
   * @param local_rank rank of the local process
   * @param num_processes number of processes
   * @throws std::invalid_argument ("Invalid grid dimensions") if `dimensions`
   * is neither 2 nor 3.
   * @throws std::invalid_argument ("Invalid rank R for N processes") if
   * `local_rank` is negative or not below `num_processes`.
   */
  SpatialManager(const dim_t dimensions, const vp_t local_rank,
                 const vp_t num_processes);

  /** @cond */
  // The cached results are handed out by pointer and reference and the C API
  // holds the manager by address: it is neither copied nor moved
  SpatialManager(const SpatialManager &) = delete;
  SpatialManager(SpatialManager &&) = delete;
  /** @endcond */

  /** @brief Destroys the manager and the state of its dimension. */
  ~SpatialManager() noexcept;

  /** @cond */
  // See the copy constructor
  SpatialManager &operator=(const SpatialManager &) = delete;
  SpatialManager &operator=(SpatialManager &&) = delete;
  /** @endcond */

  /**
   * @brief Sets the seed of the random streams and reseeds them.
   *
   * @param seed base seed of every stream
   * @throws std::runtime_error if random numbers were drawn (`rng_used`).
   * @see SpatialManagerState::throw_if_rng_used
   */
  void set_rng_seed(const rng_seed_t seed);

  /**
   * @brief Sets the type of the random number generator of the streams and
   * reseeds them.
   *
   * @param name registered name of the generator
   * @throws std::runtime_error if random numbers were drawn (`rng_used`).
   * @throws std::invalid_argument if the name is not registered (the random
   * manager checks it).
   * @see SpatialManagerState::throw_if_rng_used
   */
  void set_rng_type(const std::string &name);

  /**
   * @brief Whether random numbers were drawn.
   *
   * Code that configures OpenMP checks this before changing the thread count.
   *
   * @return the guard of the random settings, see `throw_if_rng_used`
   */
  bool rng_used() const noexcept;

  /**
   * @brief Node sequences of a population, by rank and tile.
   *
   * @param index index of the population, as returned by the second step of
   * its creation
   * @return the sequences of every rank, valid until the manager is destroyed
   * @throws std::out_of_range if no such population exists.
   */
  const DistributedTiledNodeSequenceMap &
  get_distributed_node_sequence(const std::size_t index) const;

  /**
   * @brief Connections of a connection call, by partner rank.
   *
   * @param index index of the connection call, as returned by
   * `compute_spatial_connections`
   * @return the connection map, valid until the manager is destroyed; empty
   * after `clear_connection_map`
   * @throws std::out_of_range if no such call exists.
   */
  const DistributedConnectionInfo &
  get_connection_map(const std::size_t index) const;

  /**
   * @brief Number of connections of a connection call with each partner rank.
   *
   * @param index index of the connection call
   * @return the partner ranks of the incoming and of the outgoing connections
   * with their counts (`total_generated_connections_`), in the unspecified
   * order of the maps
   * @throws std::out_of_range if no such call exists.
   */
  ConnectionCounts get_connection_counts(const std::size_t index);

  /**
   * @brief Times recorded by the timers of the manager.
   *
   * @return the times of the local rank and of each thread, by timer name
   */
  RecordedTimes get_timer_data() const;

  /**
   * @brief Empties the connection map of a connection call, which releases its
   * connections.
   *
   * The map keeps its index, and the views of it are no longer valid.
   *
   * @param index index of the connection call
   * @throws std::out_of_range if no such call exists.
   */
  void clear_connection_map(const std::size_t index);

  /**
   * @brief Whether `initialize_tile_grid` has completed.
   *
   * @return whether the tile grid exists; a rank that owns no tile also counts
   * as initialized
   */
  bool is_initialized() const;

  /**
   * @brief Resizes the per-thread data to the current OpenMP thread count.
   *
   * Call it after the thread count changed. The per-thread arrays of the
   * dimension state are prepared again, and the timers and the random streams
   * are initialized again (`SpatialManagerState::initialize_managers`): the
   * recorded times are lost and the streams restart from their seeds.
   *
   * @throws std::runtime_error if random numbers were drawn (`rng_used`), when
   * the thread count must not change.
   */
  void update_num_threads();

  /**
   * @brief Generates the tile grid, assigns its tiles to their owning ranks
   * and splits them.
   *
   * The steps, each timed in the timers of the local rank: the grid functors
   * are built and validated from `grid_parameters` and the number of splits is
   * fixed (`compute_splits_` asks for the minimal splits for the expected
   * nodes), the tiles are generated and given their owners, the tiles of the
   * local rank and their neighbors are split, and the node collection of the
   * local rank is initialized. Every rank generates the whole grid and holds
   * the same ownership. Everything that does not need the grid is checked
   * before it is generated: the grid functors (names, sizes and angles,
   * `std::invalid_argument`), the number of tiles, the number of splits for
   * the tile shape, and the number of leaves a rank can own. The ownership
   * (one set of tile indexes per rank, each index within the grid) is checked
   * once the grid exists, before any ownership is recorded.
   *
   * @param[in,out] rank_tiles_ownership tiles owned by each rank, one set per
   * rank; a tile may have several owners, which share its nodes, and a rank
   * may own none (moved from once the grid is generated)
   * @param grid_parameters origin, tile shape and size, extent and splits of
   * the grid
   * @throws std::runtime_error ("Cannot generate tile grid more than once") if
   * the grid exists.
   * @throws std::invalid_argument if the grid parameters are invalid, the grid
   * has too many tiles, a tile has too many splits for its shape, a rank would
   * own too many leaves to count their nodes, the ownership is not defined
   * for every rank, or it holds a tile index outside the grid.
   */
  void
  initialize_tile_grid(std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
                       const GridParameters &grid_parameters);

  /**
   * @brief First step of generating a population: distributes its nodes over
   * the tiles of the grid and returns how many nodes each rank instantiates.
   *
   * The counts are drawn from the streams that are the same on every rank, so
   * all ranks agree, and the result is queued as the pending data of the
   * second step, `generate_nodes_in_tiles`. Every first step is completed by
   * exactly one second step, also for a population without nodes. Sets
   * `rng_used`, once the arguments passed their validation.
   *
   * @param num_nodes number of nodes of the population
   * @param target_tiles tiles to distribute the nodes over, or no value for
   * all tiles; requires the squeezed or balanced mode
   * @param distribution_mode distribution mode of the grid, a valid mode (the
   * C API converts and checks it)
   * @return the number of nodes to instantiate in each rank, one entry per
   * process
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::invalid_argument if the distribution is rejected
   * (`validate_node_distribution`).
   * @see generate_nodes_in_tiles
   */
  NodeCountVector distribute_nodes_in_grid(
      const largenodeidx_t num_nodes,
      const std::optional<std::set<tileidx_t>> &target_tiles,
      const DISTRIBUTION_MODE distribution_mode);

  /**
   * @brief First step of inserting a population: assigns the given positions
   * to the tiles of the grid and returns how many nodes each rank
   * instantiates.
   *
   * Every rank tests every position against the whole grid, so with the same
   * positions on every rank the counts and the leftovers are identical. A
   * position that lies in no tile is not an error: it is returned as a
   * leftover, in its original order, and the caller decides what to do with it.
   * The placed positions are queued as the pending data of the second step,
   * `insert_positions_in_tiles`, also when none was placed or none was given:
   * every first step is completed by exactly one second step. A caller that
   * abandons the protocol, as the NEST GPU wrapper does when every position
   * lies outside the grid, consumes the pending entry with
   * `insert_positions_in_tiles` and an empty map first (the wrapper then
   * rejects an insertion that places no position, also an empty one, with
   * "Failed to insert any provided node position"). Sets `rng_used` only when a
   * position was placed, since random numbers are drawn only to share the
   * positions of a tile among its owners.
   *
   * @param dimensions number of coordinates per position, which has to be the
   * dimension of the grid
   * @param coordinates the positions, stored per dimension (every x, then
   * every y, then every z)
   * @return the number of nodes to instantiate in each rank (one entry per
   * process), and the leftover positions, per dimension and without node
   * indexes
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::invalid_argument ("Invalid positions to insert") if
   * `dimensions` differs from the grid's or the number of values is not a
   * multiple of it, or if there are too many positions for the node counts.
   * @see insert_positions_in_tiles
   */
  std::pair<NodeCountVector, CoordinatesVector>
  insert_positions_in_grid(const dim_t dimensions,
                           const std::span<const space_t> &coordinates);

  /**
   * @brief Second step of generating a population: places the instantiated
   * nodes in the tiles and generates their positions.
   *
   * Consumes the newest pending entry of `distribute_nodes_in_grid`, matches
   * the node sequences against its counts, records their node indexes as used
   * (node indexes are unique per rank across the populations of the grid),
   * caches the sequences as the next population and generates the positions
   * of the nodes of the local rank's leaves in OpenMP tasks. Sets `rng_used`
   * on every rank, also on ranks without tiles, so that the guarded operations
   * are refused consistently.
   *
   * @param node_sequences_per_rank node sequence instantiated in each rank
   * @param distribution_mode distribution mode within a tile, a valid mode
   * (the C API converts and checks it)
   * @return the index of the population
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::invalid_argument if no first step is pending ("Incorrect node
   * generation data cache"), a sequence does not match the counts
   * (`consolidate_node_sequences_per_tile_per_rank`) or reuses node indexes of
   * an earlier population (`claim_node_sequences`).
   * @see distribute_nodes_in_grid
   */
  std::size_t
  generate_nodes_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank,
                          const DISTRIBUTION_MODE distribution_mode);

  /**
   * @brief Second step of inserting a population: places the instantiated
   * nodes with their given positions in the tiles.
   *
   * Consumes the newest pending entry of `insert_positions_in_grid`, matches
   * the node sequences against its counts, records their node indexes as used
   * (node indexes are unique per rank across the populations of the grid),
   * caches the sequences as the next population and stores the positions in
   * the leaves of the local rank's tiles. An empty map completes an insertion
   * that placed nothing and yields an empty population that can be viewed and
   * connected.
   *
   * @param node_sequences_per_rank node sequence instantiated in each rank
   * @return the index of the population
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::invalid_argument if no first step is pending ("Incorrect node
   * insertion data cache"), a sequence does not match the counts
   * (`consolidate_node_sequences_per_tile_per_rank`) or reuses node indexes of
   * an earlier population (`claim_node_sequences`).
   * @see insert_positions_in_grid
   */
  std::size_t
  insert_positions_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank);

  /**
   * @brief Drops the newest pending entry of the first step of generating a
   * population, for a caller that abandons the procedure.
   *
   * A caller that cannot complete `distribute_nodes_in_grid` with
   * `generate_nodes_in_tiles` (for example because creating its nodes failed)
   * drops the entry instead, so the next population starts from a clean
   * queue. A second step that throws leaves its entry, which this drops.
   *
   * @return whether an entry was pending (and dropped)
   */
  bool discard_pending_node_generation();

  /**
   * @brief Drops the newest pending entry of the first step of inserting a
   * population, for a caller that abandons the procedure.
   *
   * The counterpart of `discard_pending_node_generation` for
   * `insert_positions_in_grid` and `insert_positions_in_tiles`.
   *
   * @return whether an entry was pending (and dropped)
   */
  bool discard_pending_node_insertion();

  /**
   * @brief Connects the nodes of a source population to those of a target
   * population with the masks, rule and functors of the call.
   *
   * Builds the masks and the connection generator of the call from the
   * parameters (the creators are looked up by name), validates the edge-wrap
   * request against the grid, and computes the connections of the local rank
   * with every partner rank, exchanging the nodes the pairs need
   * (`compute_distributed_spatial_connections`). The result is cached as the
   * next connection map; the per-call masks and generators are released when
   * the call succeeds. Sets `rng_used` once the call succeeded.
   *
   * With edge wrap the layer is a torus and each pair is considered once, with
   * the minimal displacement among its images that lie in the mask: a pair
   * gets at most one connection draw, and the weight, the delay and the
   * probability use that shortest displacement. The check of the blueprint
   * against the period of the grid is described at
   * `impl::compute_spatial_connections` in `spatial_manager.cpp`.
   *
   * @param source_index index of the source population
   * @param target_index index of the target population
   * @param mask_parameters blueprint, source and target masks
   * @param connection_parameters rule, degrees, weight, delay and probability
   * functors, and the edge-wrap and neighborhood flags
   * @return the index of the connection map and a pointer to it, valid until
   * the manager is destroyed
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::out_of_range if a population does not exist.
   * @throws std::invalid_argument if the masks, the rule or the functors are
   * invalid, edge wrap is requested on a grid that cannot wrap or for a
   * blueprint that reaches too far for the period of the grid, or the
   * connection call is rejected before it starts
   * (`compute_distributed_spatial_connections`).
   */
  std::pair<std::size_t, const DistributedConnectionInfo *>
  compute_spatial_connections(
      const std::size_t source_index, const std::size_t target_index,
      const MaskParameters &mask_parameters,
      const ConnectionParameters &connection_parameters);

  /**
   * @brief Exports the nodes of the local rank that lie in the source mask,
   * optionally of one population.
   *
   * @param index index of the population, or no value for all nodes the local
   * rank holds
   * @param mask_parameters masks; the source mask selects the nodes (all nodes
   * without one), the blueprint and target mask are built but not used
   * @return the node indexes and positions, with only the dimension count
   * set when none qualifies
   * @throws std::runtime_error if the grid is not initialized.
   * @throws std::out_of_range if the population does not exist.
   * @throws std::invalid_argument if the masks are invalid.
   */
  CoordinatesVector get_nodes(const std::optional<std::size_t> &index,
                              const MaskParameters &mask_parameters);

  /**
   * @brief Exports the vertices of the tiles the local rank owns and of their
   * leaves.
   *
   * @return the vertices, with only the dimensions set when the local rank
   * owns no tile
   * @throws std::runtime_error if the grid is not initialized, or if the
   * export is inconsistent with the grid.
   */
  GridVertexMap get_grid_vertices();

protected:
  dim_t dimensions_; /**< Number of dimensions of the grid, 2 or 3. */
  /** The members that do not depend on the dimensions. */
  SpatialManagerState state_;
  /**
   * The members that depend on the dimensions: a `DimensionState<Coord2D>`
   * for 2 dimensions, a `DimensionState<Coord3D>` for 3.
   */
  std::unique_ptr<BaseDimensionState> dimension_state_;

  /**
   * @brief Calls `function` with the dimension state cast to its type.
   *
   * @tparam FunctionT callable that takes a `DimensionState<Coord2D> &` or a
   * `DimensionState<Coord3D> &` (a generic lambda; const references in the
   * const overload); its result is the result of the call
   * @param function the callable
   * @return what `function` returns
   * @pre `dimensions_` is 2 or 3, which the constructor ensured (asserted).
   */
  template <typename FunctionT> decltype(auto) _dispatch(FunctionT &&function);

  /** @copydoc _dispatch(FunctionT &&) */
  template <typename FunctionT>
  decltype(auto) _dispatch(FunctionT &&function) const;
};
} // namespace sapi

#endif
