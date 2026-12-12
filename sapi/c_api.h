/*
 *  c_api.h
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

#ifndef C_API_H
#define C_API_H

/**
 * @defgroup capi C API boundary
 * @brief The CAPI object that the C layer of NEST GPU drives, the plain
 * structures that cross the C boundary and their converters, and the garbage
 * collectors that own what is handed out.
 *
 * `CAPI` (`c_api.h`) owns the local rank, process, thread and RNG
 * configuration, the spatial manager and two garbage collectors, and forwards
 * every request to the manager. `nestgpu/nestgpu_C.cpp` holds a single `CAPI`
 * and wraps each call in the error macros of `propagate_error.h`, so no
 * exception crosses the boundary: `CAPI` throws (`std::runtime_error`,
 * `std::invalid_argument`, and those of the manager), the macros catch, store
 * the message and code in the error state of the simulator and make the call
 * return a null pointer, false, a pair or triplet result with `first_` false
 * or an `OptionalIndex` with `first_` unset, or, when the simulator is set to
 * exit on exceptions, end the process. `pythonlib/` calls the flat C functions
 * through ctypes.
 *
 * The structures of `api_containers.h` are standard-layout and mirrored field
 * by field by ctypes `Structure`s in `pythonlib/ll_sapi.py`. Their names,
 * sizes, alignments and field offsets are listed in the ABI layout table
 * (`CAPI::get_abi_layout`, built from the `SAPI_ABI_FIELD` entries of
 * `api_converters.cpp`), which `ll_sapi.check_abi_layout` compares with the
 * mirrors at the first spatial call. A change to a structure updates its
 * entries, its mirror and the converter test of the mirrors. The converters of
 * `api_converters.h` turn the input structures (`GPStruct`, `MPStruct`,
 * `CPStruct`) into the manager's parameter structures and the manager's
 * results into output structures.
 *
 * Results cross the boundary as structures whose arrays point into memory the
 * library owns. Apart from the connections, their content is always a copy of
 * the manager's data made for the call (`CAPI::get_*` and `CAPI::view_*`
 * alike). What differs is the caller's stated intention, which picks the
 * collector that keeps that copy:
 * - The collector `gc_` is a temporary cache for transfers at the boundary:
 *   it holds what the caller is about to copy, so the copy can happen after
 *   the call returns. The results of `CAPI::get_*`, and those of
 *   `CAPI::view_*` called with `as_view` false (the caller copies them in
 *   Python), go there. `CAPI::free_gc` is expected once the caller is done
 *   copying; the promise is not binding, and a caller that never calls it
 *   only leaves unused memory in the collector until the next `free_gc` or
 *   `CAPI::reset`.
 * - The collector `view_gc_` is the library's promise that the data it hands
 *   out keeps existing, owned by the library, until it is deleted on
 *   purpose. The content of `CAPI::view_*` called with `as_view` true (the
 *   caller keeps views, not copies) goes there with the returned structure,
 *   and no `free_gc` affects either, so the caller need not call `free_gc`
 *   after a view.
 *   No `CAPI::free_view_gc` is expected; it clears this cache when the caller
 *   wants to (as does `CAPI::reset`), after which those views must not be
 *   read.
 * - The connections (`CAPI::view_spatial_connections`) are not copied: their
 *   arrays point into the manager's own results, which stay valid until
 *   `CAPI::clear_spatial_connections` or `CAPI::reset`, whatever either
 *   collector does. Only the returned structure and its pointer tables go to
 *   the collector `as_view` picks.
 *
 * With the two collectors, copies and views can be taken in any order, and
 * the temporary cache of the copies can be emptied without voiding the views.
 * The structure returned by a call (its counts and pointers, built by the
 * converters) is kept by the same collector as the data it points to.
 *
 * Populations are created in two steps, each step named by its action:
 * distributing the node counts over the grid then generating the nodes in the
 * tiles, or inserting the positions in the grid then in the tiles (see the
 * group `nodes`). The first step queues pending data and every first step must
 * be completed by exactly one second step, or dropped by a caller that
 * abandons the procedure (`CAPI::discard_pending_node_generation`,
 * `CAPI::discard_pending_node_insertion`).
 */

/**
 * @file c_api.h
 * @brief The CAPI object: the boundary between the C layer and the spatial
 * manager.
 *
 * Declares `CAPI`, which `nestgpu/nestgpu_C.cpp` holds as one static object
 * and which `pythonlib/` reaches through the flat C functions. It sees only the
 * declaration of `SpatialManager` (`spatial_manager.h`); the spatial
 * infrastructure is compiled in `spatial_manager.cpp`. The structures it
 * exchanges are in `api_containers.h` and their converters in
 * `api_converters.h`.
 *
 * @ingroup capi
 */

#include <memory>
#include <string>

#include "api_containers.h"
#include "connection_containers.h"
#include "node_containers.h"

namespace sapi {
// Declared only: c_api.cpp sees the manager's declarations, not the spatial
// infrastructure compiled in spatial_manager.cpp
class SpatialManager;

/**
 * @brief The boundary object between the C layer and the spatial manager:
 * configuration of the local rank, processes, threads and RNG, the manager,
 * and the garbage collectors of everything handed out.
 *
 * `nestgpu/nestgpu_C.cpp` holds one static `CAPI`. The configuration setters
 * can be called before the grid exists; `generate_tile_grid` then builds the
 * `SpatialManager` from the stored values, and every entry point that needs
 * the grid (generating or inserting populations, computing connections, views,
 * node sequences, timers, clearing connections) throws
 * `std::runtime_error("Spatial grid not initialized yet")` until it did.
 * `reset` destroys the manager and starts over.
 *
 * Results are handed out as pointers to structures of `api_containers.h`:
 * copies from `get_*` and views from `view_*`, kept by the collector the
 * call's intention picks (see the group `capi` for the contract). `free_gc`
 * releases the temporary cache `gc_` at once, and the caller must not read a
 * pointer into it afterwards. The class
 * throws, and the C layer catches (see the group).
 *
 * The class is movable and not copyable (it owns the manager and the
 * collectors). Its constructor, move operations and destructor are defined in
 * `c_api.cpp`, where `SpatialManager` is complete (`spatial_manager_` is a
 * `std::unique_ptr` to it).
 *
 * @ingroup capi
 */
struct CAPI {
  /**
   * @brief Creates an object with the default configuration.
   *
   * The first object created in the process initializes OpenMP with a team of
   * one thread (`init_omp`), so the thread count stays 1 until
   * `set_num_threads` is called. The rank is 0, the process count 1, and the
   * seed and RNG type the defaults of `sapi_config.h`.
   *
   * @throws std::runtime_error if called inside an OpenMP parallel region
   * (only for the first object in the process, and only with OpenMP)
   */
  CAPI();

  /** @cond */
  // Owns the manager and the collectors: moved, never copied
  CAPI(const CAPI &) = delete;
  /** @endcond */

  /** Move constructor; takes the configuration, collectors and manager. */
  CAPI(CAPI &&) noexcept;

  /** Destroys the manager and releases the collectors. */
  ~CAPI() noexcept;

  /** @cond */
  // See the copy constructor
  CAPI &operator=(const CAPI &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the configuration, collectors and manager.
   *
   * @return this object
   */
  CAPI &operator=(CAPI &&) noexcept;

  /**
   * @brief Copy of the names that the registries accept, by registry.
   *
   * The registries are the tile shapes, mask shapes, distribution modes,
   * connection rules, unary functions, displacement functions and random
   * number generators. Python reads the table once and caches it, so it is
   * built per call and released with the other copies by `free_gc`.
   *
   * @return pairs of the registry key and its names, in `gc_`
   */
  ParameterNamesPairArray *get_parameter_names();

  /**
   * @brief Copy of the ABI layout table of the structures that cross the C
   * boundary.
   *
   * For every type listed in `generate_abi_layout_pair_array` (the
   * `sapi_config.h` typedefs and each structure of `api_containers.h`, with
   * everything they contain) the table gives the `ABI_KIND`, the size, the
   * alignment and, for a structure, the offset of each field, under a path
   * made of the type name, `.<field index>` per field and `*` per pointer
   * level. `ll_sapi.check_abi_layout` compares it with the ctypes mirrors.
   * Python reads it once and caches it, so it is built per call and released
   * with the other copies by `free_gc`.
   *
   * @return pairs of the path and its entry, in `gc_`
   */
  AbiLayoutPairArray *get_abi_layout();

  /**
   * @brief Copy of the grid origin that centers a grid of any tile shape on 0.
   *
   * Builds no manager: it needs only the grid parameters, of which the origin
   * is ignored (`centered_grid_origin` in `grid_centering.h`).
   *
   * @param grid_parameters dimensions, tile shape, side lengths and angles of
   * the grid
   * @return the origin, one value per dimension, in `gc_`
   * @throws std::invalid_argument if the grid has neither 2 nor 3 dimensions
   * ("Invalid grid dimensions"), or for invalid grid parameters
   */
  SpaceTArray *centered_grid_origin(const GPStruct &grid_parameters);

  /**
   * @brief Releases everything and destroys the manager, so a new grid can be
   * generated.
   *
   * Frees both collectors (every pointer handed out is invalid afterwards,
   * connection views and node-sequence data included) and restores the
   * default seed and RNG type. Destroying the manager also drops the queued
   * first-step entries of the two-step population procedures. The rank, the
   * process count, the thread count (so the OpenMP thread count) and the
   * initialization state of OpenMP are kept.
   */
  void reset();

  /**
   * @brief Releases the temporary transfer cache `gc_`: the copies and the
   * structures returned with them.
   *
   * Expected once the caller is done copying (a non-binding promise; see the
   * group `capi`). Views made with `as_view` (collector `view_gc_`) and the
   * connection data of the manager stay valid.
   */
  void free_gc();

  /**
   * @brief Clears the view collector `view_gc_` on purpose.
   *
   * These are the node positions, connection counts and grid vertices that
   * `view_node_positions`, `view_connection_counts` and `view_grid_vertices`
   * keep for `as_view`, and the structures every `view_*` call with `as_view`
   * returned, which the library otherwise keeps until `reset`. No call is
   * expected (see the group `capi`); after it, those views must not be read.
   */
  void free_view_gc();

  /**
   * @brief Rank of the local process.
   *
   * @return the rank; 0 until `set_rank`
   */
  vp_t get_rank() const;

  /**
   * @brief Sets the rank of the local process, before the grid exists.
   *
   * @param rank MPI rank, not negative
   * @throws std::runtime_error if the manager exists ("API is already
   * initialized") or the rank is negative
   */
  void set_rank(const vp_t rank);

  /**
   * @brief Number of MPI processes.
   *
   * @return the process count; 1 until `set_num_processes`
   */
  vp_t get_num_processes() const;

  /**
   * @brief Sets the number of MPI processes, before the grid exists.
   *
   * @param num_processes number of processes, at least 1
   * @throws std::runtime_error if the manager exists ("API is already
   * initialized") or the count is below 1
   */
  void set_num_processes(const vp_t num_processes);

  /**
   * @brief Current maximum number of OpenMP threads.
   *
   * @return the thread count; 1 without OpenMP
   */
  vp_t get_num_threads() const;

  /**
   * @brief Sets the number of OpenMP threads and resizes the per-thread data
   * of the manager.
   *
   * Without a manager only OpenMP changes. With one, the thread count must not
   * change once random numbers were drawn (`SpatialManager::rng_used`), since
   * the RNG streams are seeded per thread: the check comes before OpenMP is
   * changed, so a refusal leaves the per-thread data sized for the current
   * team. Results are reproducible only for the same number of threads.
   *
   * @param num_threads number of threads, from 1 to 2^30 (checked only with
   * OpenMP)
   * @throws std::runtime_error if random numbers were drawn, or if called in a
   * parallel region
   * @throws std::invalid_argument if `num_threads` is out of range
   * @see SpatialManager::update_num_threads
   */
  void set_num_threads(const vp_t num_threads);

  /**
   * @brief Stored RNG base seed.
   *
   * @return the seed; the default until `set_rng_seed`
   */
  rng_seed_t get_rng_seed() const;

  /**
   * @brief Sets the RNG base seed.
   *
   * Without a manager the seed is stored and `generate_tile_grid` applies it
   * to the manager it builds. With one, the manager takes it, which resets its
   * RNG streams, so it is refused once random numbers were drawn. The stored
   * seed changes only when the manager accepted it.
   *
   * @param seed base seed
   * @throws std::runtime_error if random numbers were drawn
   * @see SpatialManager::set_rng_seed
   */
  void set_rng_seed(const rng_seed_t seed);

  /**
   * @brief Copy of the stored RNG type name.
   *
   * @return the null-terminated name, in `gc_`; the default until
   * `set_rng_type`
   */
  CharArray *get_rng_type();

  /**
   * @brief Sets the RNG type by its registered name.
   *
   * Stored and applied like the seed (`set_rng_seed`): the stored type changes
   * only when the manager accepted it, and an existing manager refuses it once
   * random numbers were drawn.
   *
   * @param rng_type null-terminated name, one of the `random_generators` of
   * `get_parameter_names`
   * @throws std::invalid_argument if the array is corrupted, or the manager
   * rejects an unregistered name (without a manager the name is checked by
   * `generate_tile_grid`)
   * @throws std::runtime_error if random numbers were drawn
   * @see SpatialManager::set_rng_type
   */
  void set_rng_type(const CharArray &rng_type);

  /**
   * @brief Builds the manager and its tile grid, once.
   *
   * The manager is built for the dimension given by the size of
   * `grid_parameters.grid_dimensions_` (2 or 3), the local rank and the
   * process count, receives a stored non-default seed and RNG type and
   * generates the grid. Everything happens on a local object, so a failure at
   * any point leaves the object without a manager and the original exception
   * propagates unchanged.
   *
   * @param rank_tiles_ownership for each rank, the set of the tile indexes it
   * owns (a tile can have several owners)
   * @param grid_parameters grid, tile and split parameters
   * @throws std::runtime_error if a grid already exists ("Cannot initialize
   * spatial grid more than once without resetting api")
   * @throws std::invalid_argument for invalid inputs (checked by the manager
   * where it uses them), for a rank that is not below the process count, or
   * for a corrupted input array
   */
  void generate_tile_grid(const NestedTileIdxArray &rank_tiles_ownership,
                          const GPStruct &grid_parameters);

  /**
   * @brief Checks the distribution modes of both steps of generating a
   * population.
   *
   * Called before the first step, so a caller that creates nodes between the
   * steps creates none for a call the second step would reject. Needs no
   * grid; the steps themselves still convert their modes.
   *
   * @param grid_distribution_mode `DISTRIBUTION_MODE` of the grid level (the
   * first step) as an integer
   * @param tile_distribution_mode `DISTRIBUTION_MODE` of the tile level (the
   * second step) as an integer
   * @throws std::invalid_argument ("Invalid distribution mode") if either is
   * no valid mode
   * @see generate_nodes_in_grid
   * @see generate_nodes_in_tiles
   */
  void validate_distribution_modes(const uint8_t grid_distribution_mode,
                                   const uint8_t tile_distribution_mode) const;

  /**
   * @brief First step of generating a population: distributes its node
   * counts over the grid.
   *
   * Draws how many nodes each rank holds and in which tiles, and queues the
   * pending data. The caller instantiates the nodes and then calls
   * `generate_nodes_in_tiles`: every call of this function is completed by
   * exactly one such call.
   *
   * @param num_nodes number of nodes of the whole population
   * @param target_tiles tiles that may hold nodes; empty for every tile (a
   * given set needs the squeezed or balanced mode)
   * @param distribution_mode `DISTRIBUTION_MODE` of the grid level as an
   * integer
   * @return the number of nodes of each rank, indexed by rank
   * @throws std::runtime_error if no grid exists
   * @throws std::invalid_argument for an invalid mode or tile set
   * @see SpatialManager::distribute_nodes_in_grid
   */
  NodeCountVector generate_nodes_in_grid(const largenodeidx_t num_nodes,
                                         const TileIdxArray &target_tiles,
                                         const uint8_t distribution_mode);

  /**
   * @brief Second step of generating a population: generates the nodes in the
   * tiles.
   *
   * Consumes the newest queued entry of `generate_nodes_in_grid`, places the
   * nodes of the local rank's sequence in the leaves of its tiles and
   * generates their positions. Node indexes are unique per rank across the
   * populations of a grid.
   *
   * @param node_sequences_per_rank the node sequence instantiated on each
   * rank that holds nodes
   * @param distribution_mode `DISTRIBUTION_MODE` of the tile level as an
   * integer
   * @return the index of the population, for later calls
   * @throws std::runtime_error if no grid exists
   * @throws std::invalid_argument for an invalid mode or sequences, or when no
   * first step is pending
   * @see SpatialManager::generate_nodes_in_tiles
   */
  std::size_t
  generate_nodes_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank,
                          const uint8_t distribution_mode);

  /**
   * @brief First step of inserting given positions: assigns them to tiles.
   *
   * Counts the positions per rank, queues the pending data and returns the
   * positions that lie outside the grid. The caller instantiates the nodes
   * and then calls `insert_positions_in_tiles`: every call of this function
   * is completed by exactly one such call, also when no position was placed
   * (a caller that abandons the insertion drops the entry with
   * `discard_pending_node_insertion`, or completes it with an empty
   * `RankNodeSequenceMap`). A position outside the grid is not an error here;
   * it is returned as a leftover. The leftover coordinates are kept by `gc_`
   * with the view structure, so `free_gc` releases both.
   *
   * @param positions the positions, per dimension (every x, then every y,
   * ...); `coordinates_` may be null only for no position, and `indexes_` is
   * ignored
   * @return the number of nodes of each rank, indexed by rank, and a view in
   * `gc_` of the leftover positions, per dimension and without node indexes
   * @throws std::runtime_error if no grid exists
   * @throws std::invalid_argument for a null pointer with a nonzero count, a
   * dimension that is not the grid's, or more positions than the manager
   * accepts
   * @see SpatialManager::insert_positions_in_grid
   */
  std::pair<NodeCountVector, CoordinatesViewStruct *>
  insert_positions_in_grid(const CoordinatesViewStruct &positions);

  /**
   * @brief Second step of inserting positions: inserts them in the tiles.
   *
   * Consumes the newest queued entry of `insert_positions_in_grid`.
   *
   * @param node_sequences_per_rank the node sequence instantiated on each
   * rank that holds nodes; empty to consume an entry that places no node
   * @return the index of the population, for later calls
   * @throws std::runtime_error if no grid exists
   * @throws std::invalid_argument for invalid sequences, or when no first step
   * is pending
   * @see SpatialManager::insert_positions_in_tiles
   */
  std::size_t
  insert_positions_in_tiles(const RankNodeSequenceMap &node_sequences_per_rank);

  /**
   * @brief Drops the newest pending first-step entry of generating a
   * population, for a caller that abandons the procedure.
   *
   * @return whether an entry was pending (and dropped)
   * @throws std::runtime_error if no grid exists
   * @see SpatialManager::discard_pending_node_generation
   */
  bool discard_pending_node_generation();

  /**
   * @brief Drops the newest pending first-step entry of inserting a
   * population, for a caller that abandons the procedure.
   *
   * @return whether an entry was pending (and dropped)
   * @throws std::runtime_error if no grid exists
   * @see SpatialManager::discard_pending_node_insertion
   */
  bool discard_pending_node_insertion();

  /**
   * @brief Computes the connections between two populations.
   *
   * Converts the parameter structures and runs the connection pipeline on the
   * manager. The connections stay in the manager, cached under the returned
   * index, until `clear_spatial_connections` or `reset`.
   *
   * @param source_index index of the source population
   * @param target_index index of the target population
   * @param mask_parameters blueprint, source and target masks (the blueprint
   * is required)
   * @param connection_parameters flags, rule and functors
   * @return the index of the connection call and a pointer to its connections,
   * owned by the manager and valid until `clear_spatial_connections` or
   * `reset`
   * @throws std::runtime_error if no grid exists
   * @throws std::out_of_range for an unknown population index
   * @throws std::invalid_argument for invalid parameters
   * @see SpatialManager::compute_spatial_connections
   */
  std::pair<std::size_t, const DistributedConnectionInfo *>
  compute_spatial_connections(const std::size_t source_index,
                              const std::size_t target_index,
                              const MPStruct &mask_parameters,
                              const CPStruct &connection_parameters);

  /**
   * @brief View of the indexes and positions of the local rank's nodes,
   * restricted by the source mask when one is set.
   *
   * The positions are a copy of the manager's data, kept by `view_gc_` with
   * `as_view` true (the caller keeps views into it) and by `gc_` otherwise
   * (the caller copies it before `free_gc`); see the group `capi`. The
   * coordinates are stored per dimension (every x, then every y, ...), and
   * `dimensions_` is set also without nodes.
   *
   * @param index population to export; unset for all populations
   * @param mask_parameters masks, of which the source mask selects the nodes
   * @param as_view whether the data goes to the view collector
   * @return the view structure, in the collector `as_view` picks
   * @throws std::runtime_error if no grid exists, or for inconsistent node
   * coordinates
   * @throws std::out_of_range for an unknown population index
   * @throws std::invalid_argument for invalid masks
   * @see SpatialManager::get_nodes
   */
  CoordinatesViewStruct *view_node_positions(const OptionalIndex &index,
                                             const MPStruct &mask_parameters,
                                             const bool as_view = true);

  /**
   * @brief View of the connections of a connection call, by partner rank.
   *
   * Zero-copy: the connection arrays belong to the manager and stay valid
   * until `clear_spatial_connections` or `reset`, whatever `free_gc` or
   * `free_view_gc` did. The view structures and the pointer tables of each
   * partition are kept by `view_gc_` with `as_view` true and by `gc_`
   * otherwise (the caller copies the connections before `free_gc`).
   *
   * @param index index returned by `compute_spatial_connections`
   * @param as_view whether the view structures go to the view collector
   * @return the incoming and the outgoing connections of the local rank, in
   * the collector `as_view` picks
   * @throws std::runtime_error if no grid exists, or if a partition holds no
   * connection
   * @throws std::out_of_range for an unknown index
   */
  RemoteConnectionViewPair *view_spatial_connections(const std::size_t index,
                                                     const bool as_view = true);

  /**
   * @brief View of the number of connections of a connection call with each
   * partner rank.
   *
   * The data is kept like that of `view_node_positions` (see `as_view`).
   *
   * @param index index returned by `compute_spatial_connections`
   * @param as_view whether the data goes to the view collector
   * @return the view structure, in the collector `as_view` picks
   * @throws std::runtime_error if no grid exists
   * @throws std::out_of_range for an unknown index
   * @throws std::invalid_argument for inconsistent counts
   * @see SpatialManager::get_connection_counts
   */
  ConnectionCountsViewStruct *view_connection_counts(const std::size_t index,
                                                     const bool as_view = true);

  /**
   * @brief View of the vertices of the tiles and leaves the local rank owns.
   *
   * The data is kept like that of `view_node_positions` (see `as_view`).
   *
   * @param as_view whether the data goes to the view collector
   * @return the view structure, in the collector `as_view` picks
   * @throws std::runtime_error if no grid exists, or for an inconsistent
   * export
   * @see SpatialManager::get_grid_vertices
   */
  GridViewStruct *view_grid_vertices(const bool as_view = true);

  /**
   * @brief Copy of the node sequences of a population, by rank and tile.
   *
   * @param index index of the population
   * @return for each rank with nodes, for each tile with nodes, the first node
   * index and the node count of its share, in `gc_`
   * @throws std::runtime_error if no grid exists
   * @throws std::out_of_range for an unknown index
   */
  TiledNodeSequencePairArray *
  get_distributed_node_sequences(const std::size_t index);

  /**
   * @brief Copy of the recorded times of the pipeline steps.
   *
   * @return the times per timer name for the local rank and for each thread, in
   * `gc_`
   * @throws std::runtime_error if no grid exists
   */
  RecordedTimesArrayPair *get_timer_data();

  /**
   * @brief Releases the cached connections of a connection call.
   *
   * Views of them (`view_spatial_connections`) are invalid afterwards, and the
   * pointer returned by `compute_spatial_connections` then points to an empty
   * map. The index stays taken: later calls get new indexes.
   *
   * @param index index returned by `compute_spatial_connections`
   * @throws std::runtime_error if no grid exists
   * @throws std::out_of_range for an unknown index
   */
  void clear_spatial_connections(const std::size_t index);

protected:
  /** Rank of the local process. */
  vp_t local_rank_ = 0;
  /** Number of MPI processes. */
  vp_t num_processes_ = 1;
  /** Stored RNG base seed. */
  rng_seed_t seed_ = DEFAULT_BASE_SEED_;
  /** Stored RNG type name. */
  std::string rng_type_ = DEFAULT_RNG_TYPE_;

  /** Temporary transfer cache: copies and the structures returned with them. */
  GC gc_;
  /** Views made with `as_view` (data and structures), until cleared. */
  GC view_gc_;
  /** The manager; null until `generate_tile_grid` and after `reset`. */
  std::unique_ptr<SpatialManager> spatial_manager_;

  /**
   * @brief The manager.
   *
   * @return the manager
   * @throws std::runtime_error if the grid is not generated yet ("Spatial grid
   * not initialized yet")
   */
  SpatialManager &_manager() const;
};
} // namespace sapi

#endif
