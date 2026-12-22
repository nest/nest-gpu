/*
 *  spatial_manager.cpp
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

#include <array>
#include <cassert>
#include <forward_list>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "cg_creators.h"
#include "connection_rules.h"
#include "coordinate_geometry.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "mask2d_geometry.h"
#include "mask_collection.h"
#include "mask_creators.h"
#include "nf_creators.h"
#include "node_containers_init.h"
#include "node_creation.h"
#include "node_insertion.h"
#include "node_slicing.h"
#include "payload_preparation.h"
#include "sapi_forward_declarations.h"
#include "spatial_communication.h"
#include "spatial_containers.h"
#include "spatial_manager.h"

/**
 * @file spatial_manager.cpp
 * @brief The pipeline of the spatial manager: the dimension-dependent state
 * and the steps behind the members of `SpatialManager`.
 *
 * This is the one translation unit that compiles the spatial infrastructure
 * (grids, nodes, masks, the connection loops of `spatial_communication.h`), so
 * that GCC's inlining, which is decided per unit, sees the per-pair loops
 * together with their helpers. `DimensionState<CoordT>` holds what depends on
 * the dimension, and the function templates of the namespace `impl` are the
 * steps: each takes the common state of the manager (`SpatialManagerState`),
 * the state of its dimension, and the arguments of the manager member it
 * implements. A `SpatialManager` member forwards to its step through
 * `SpatialManager::_dispatch`, which casts the state to its type, so the steps
 * for 2D and for 3D are instantiated from the same code.
 *
 * Each step first checks what it can from data every rank holds, in the
 * function that has the context for it, and only then draws random numbers or
 * opens an OpenMP region (in the callees): no step throws inside a region, and
 * all ranks reject the same input alike. The steps time their phases in the
 * timer registry of the local rank. The creation of a population is two steps,
 * named by what they do: distributing the node counts over the grid then
 * generating the nodes in the tiles, or inserting the positions in the grid
 * then in the tiles; each first step queues its result in the dimension state
 * and the second step consumes the newest entry.
 *
 * Whether random numbers were drawn (`SpatialManagerState::rng_used_`) is
 * tracked here, by the steps, and not by the `RandomManager` that hands out
 * the engines. The operations it refuses (changing the seed, the engine or
 * the thread count) must be refused on every rank or on none, or the streams
 * that every rank shares would diverge. A rank can take part in a step that
 * draws without drawing itself, for example a rank without tiles when the
 * nodes are generated, so a flag set by the engines would differ between
 * ranks. The steps set it on every rank once their arguments were validated.
 *
 * @ingroup manager
 */

namespace sapi {
/**
 * @brief The interface of the dimension state that `SpatialManager` holds,
 * which hides the type of its coordinates.
 *
 * `SpatialManager` owns a pointer to it, and `SpatialManager::_dispatch` casts
 * it to the `DimensionState<CoordT>` its dimension selects.
 *
 * @ingroup manager
 */
struct BaseDimensionState {
  /** @brief Creates the interface. */
  BaseDimensionState() noexcept = default;

  /** @cond */
  // Polymorphic base: a copy or a move through it would slice
  BaseDimensionState(const BaseDimensionState &) = delete;
  BaseDimensionState(BaseDimensionState &&) = delete;
  /** @endcond */

  /** @brief Destroys the state through the interface. */
  virtual ~BaseDimensionState() noexcept = default;

  /** @cond */
  // See the constructors
  BaseDimensionState &operator=(const BaseDimensionState &) = delete;
  BaseDimensionState &operator=(BaseDimensionState &&) = delete;
  /** @endcond */
};

namespace {
/**
 * @brief The members of the manager that depend on the dimension: the tile
 * grid and its node collection, the creator registries, the per-thread grid,
 * mask and connection generator objects, and the pending data of the
 * population steps.
 *
 * Defined in this file only (see the file description). The registries are
 * filled by the constructor, with the creators of `CoordT`. The three
 * `TAArray`s hold one copy of their object per thread, built by the step that
 * needs them (`TAArray::clone`) and released when the step succeeds (a later
 * call clones them anew).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 *
 * @ingroup manager
 */
template <Coordinate CoordT> struct DimensionState final : BaseDimensionState {
  /**
   * @brief Fills the creator registries (masks, functors, connection
   * generators and grid functors).
   */
  DimensionState() {
    initialize_mk_registry(mk_registry_);
    initialize_uf_registry(uf_registry_);
    initialize_df_registry(df_registry_);
    initialize_cg_registry(cg_registry_);
    initialize_gsc_registry(gsc_registry_);
    initialize_soc_registry(soc_registry_);
    initialize_ctc_registry(ctc_registry_);
  }

  /** @cond */
  // The state is held through its base by the manager, which is neither
  // copied nor moved, so the state is neither (the base forbids both)
  DimensionState(const DimensionState &) = delete;
  DimensionState(DimensionState &&) = delete;
  /** @endcond */

  /** @brief Destroys the state. */
  ~DimensionState() noexcept override = default;

  /** @cond */
  // See the constructors
  DimensionState &operator=(const DimensionState &) = delete;
  DimensionState &operator=(DimensionState &&) = delete;
  /** @endcond */

  /**
   * @brief Prepares the per-thread arrays (grid functors, masks and
   * connection generators) for the current number of threads
   * (`TAArray::prepare`).
   */
  void prepare_thread_arrays() {
    gc_array_.prepare();
    mc_array_.prepare();
    cg_array_.prepare();
  }

  /** The tile grid, with its tiles split on the ranks that need them. */
  TileGrid<CoordT> tile_grid_;
  /**
   * The nodes of the grid by tile: one entry per tile, none on a rank that
   * owns no tile. Only the tiles the local rank owns hold leaves.
   */
  GridNodeCollection<CoordT> grid_collection_;
  /** Whether the grid was initialized (`impl::initialize_tile_grid`). */
  bool initialized_ = false;
  /** Creators of the unary functors of the numeric functors. */
  CreatorRegistry<UnaryFunctor> uf_registry_;
  /** Creators of the mask shapes. */
  CreatorRegistry<Mask<CoordT>> mk_registry_;
  /** Creators of the displacement functors of the numeric functors. */
  CreatorRegistry<DisplacementFunctor> df_registry_;
  /** Creators of the connection rules. */
  CreatorRegistry<ConnectionGenerator> cg_registry_;
  /** Creators of the root tile of a grid position (cached tile creators). */
  CreatorRegistry<CachedTileCreator<CoordT>> ctc_registry_;
  /** Creators of the neighbor shift tables of the grid. */
  CreatorRegistry<GridTargetPositionShifts<CoordT>> gsc_registry_;
  /** Creators of the shifted origins of the tiles of the grid. */
  CreatorRegistry<ShiftedOriginCreator<CoordT>> soc_registry_;
  /**
   * Grid functors, one copy per thread while the grid is generated (cleared
   * at the end of `impl::initialize_tile_grid`).
   */
  TAArray<GFCollection<CoordT>> gc_array_;
  /**
   * Periods and staggers of the grid, for the edge-wrap check of blueprints
   * (`Mask::within_wrap`).
   */
  WrapGeometry<CoordT> wrap_geometry_;
  /**
   * Masks of the running call, one copy per thread (cleared at the end of the
   * call).
   */
  TAArray<MaskCollection<CoordT>> mc_array_;
  /**
   * Connection generator of the running call, one copy per thread (cleared at
   * the end of the call).
   */
  TAArray<ConnectionGenerator> cg_array_;
  /**
   * Node counts per tile of the populations whose nodes were distributed over
   * the grid and not yet generated in the tiles: the first step queues, the
   * second consumes the newest entry.
   */
  std::forward_list<RankTileIdxNodeCountPairs> temp_node_generation_data_;
  /**
   * Node counts per tile and positions per tile of the insertions whose
   * positions were assigned in the grid, also when none was placed, and not yet
   * inserted in the tiles: the first step queues, the second consumes the
   * newest entry.
   */
  std::forward_list<std::pair<RankTileIdxNodeCountPairs, TiledCoordMap<CoordT>>>
      temp_node_insertion_data_;
};

namespace impl {
/**
 * @brief Whether the tile grid was initialized.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param state the state of the dimension
 * @return `state.initialized_`; a rank that owns no tile also counts as
 * initialized
 * @pre An initialized grid is split, has its owners set, and its grid node
 * collection is empty exactly when the local rank owns no tile (asserted).
 *
 * @see SpatialManager::is_initialized
 * @ingroup manager
 */
template <Coordinate CoordT>
bool is_initialized(const SpatialManagerState &manager,
                    const DimensionState<CoordT> &state) {
  // A rank without tiles has an empty grid collection, so emptiness cannot
  // tell whether the grid was initialized
  assert(!state.initialized_ ||
         (state.tile_grid_.has_split_ &&
          manager.grid_neighborhood_.has_owners_ &&
          state.grid_collection_.empty() ==
              manager.grid_neighborhood_.locally_owned_tiles_->empty()));
  return state.initialized_;
}

/**
 * @brief Refuses a step that needs the tile grid before it exists.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param state the state of the dimension
 * @throws std::runtime_error ("Spatial grid not initialized") if the grid was
 * not initialized.
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
void throw_if_not_initialized(const SpatialManagerState &manager,
                              const DimensionState<CoordT> &state) {
  if (!is_initialized(manager, state))
    throw std::runtime_error("Spatial grid not initialized");
}

/**
 * @brief Builds and validates the grid functors of a grid, fixes its number
 * of splits and keeps the functors for the generation of the grid.
 *
 * The first part of `initialize_tile_grid`, timed as `grid_param_time`. Every
 * check is done here, on data every rank holds (the grid parameters and the
 * ownership, which is the same on every rank), so that all ranks throw the
 * same exception, and before the one OpenMP region of the function (the
 * copies of the functors for the threads, `TAArray::clone`), so that nothing
 * is thrown inside it. The checks, in order:
 * - the grid functor collection is built (`construct_gf_collection`), which
 *   validates the origin, the dimensions, the tile type and its side lengths
 *   and angular offsets, and the names;
 * - the number of tiles has to fit `tileidx_t`;
 * - the number of splits, the given one or, with `compute_splits_`, the
 *   smallest that holds the expected number of nodes per leaf
 *   (`compute_minimal_splits`), has to be within what the tile shape allows;
 * - a rank must not own more tiles than `nodeidx_t` can count leaves for,
 *   since node creation counts the leaves of all tiles a rank owns in that
 *   type. The tile indexes themselves are checked where the number of tiles
 *   and the ownership meet, in `GridNeighborhood::set_tile_ownership`.
 *
 * Then the periods of the grid are stored in `wrap_geometry_` and the
 * functors are cloned into `gc_array_`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param[in,out] state the state of the dimension; `wrap_geometry_` and
 * `gc_array_` are set
 * @param rank_tiles_ownership tiles owned by each rank
 * @param grid_parameters parameters of the grid
 * @return the number of splits of the tiles
 * @throws std::invalid_argument if the grid parameters are invalid ("Too many
 * tiles in the grid"), the splits exceed the shape's maximum ("Too many splits
 * for the tile shape, at most N"), or a rank owns too many leaves ("Too many
 * leaves on one rank: ...").
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
split_t initialize_grid_parameters(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    const std::vector<std::set<tileidx_t>> &rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  ScopedTimer gpt(manager.rank_timer_registry_, "grid_param_time");

  const auto gc = construct_gf_collection<CoordT>(
      grid_parameters.grid_origin_, grid_parameters.grid_dimensions_,
      grid_parameters.tile_type_, grid_parameters.tile_side_lengths_,
      grid_parameters.tile_angular_offsets_, state.gsc_registry_,
      state.soc_registry_, state.ctc_registry_);

  // Number of tiles, in a wider type than tileidx_t (the dimensions are
  // positive, see construct_gf_collection)
  int64_t num_tiles = 1;
  for (const auto dimension : gc.grid_dimensions_) {
    num_tiles *= dimension;
    if (std::numeric_limits<tileidx_t>::max() < num_tiles)
      throw std::invalid_argument("Too many tiles in the grid");
  }

  const auto num_splits =
      grid_parameters.compute_splits_
          ? compute_minimal_splits<CoordT>(
                grid_parameters.expected_total_nodes_,
                std::accumulate(gc.grid_dimensions_.cbegin(),
                                gc.grid_dimensions_.cend(), 1,
                                std::multiplies<tileidx_t>{}),
                grid_parameters.expected_nodes_per_leaf_, gc.ctc_.shape_)
          : grid_parameters.num_splits_;

  if (max_splits<CoordT>(gc.ctc_.shape_) < num_splits)
    throw std::invalid_argument(
        "Too many splits for the tile shape, at most " +
        std::to_string(max_splits<CoordT>(gc.ctc_.shape_)));

  // Node creation counts the leaves of all tiles a rank owns in nodeidx_t;
  // every rank holds the same ownership, so all ranks throw alike
  const auto leaves_per_tile =
      compute_leaves_count<CoordT>(num_splits, gc.ctc_.shape_);
  for (const auto &owned_tiles : rank_tiles_ownership)
    if (std::cmp_less(std::numeric_limits<nodeidx_t>::max() / leaves_per_tile,
                      owned_tiles.size()))
      throw std::invalid_argument(
          "Too many leaves on one rank: " + std::to_string(owned_tiles.size()) +
          " tiles of " + std::to_string(leaves_per_tile) + " leaves");

  state.wrap_geometry_ = gc.wrap_geometry();
  state.gc_array_.clone(gc);

  return num_splits;
}

/**
 * @brief Generates the tile grid, assigns its tiles to the owning ranks,
 * splits them and initializes the node collection.
 *
 * Step of `SpatialManager::initialize_tile_grid`. After
 * `initialize_grid_parameters` (all argument checks that precede the grid),
 * the phases, each timed in the local rank's registry:
 * - `grid_generation_time`: `generate_tile_grid` creates every tile of the
 *   grid, on every rank (an OpenMP region of its own);
 * - `grid_ownership_time`: `GridNeighborhood::set_tile_ownership` takes the
 *   ownership, checks it against the grid (the number of ranks, the tile
 *   indexes) before it records anything, and computes the rank
 *   neighborhoods;
 * - `grid_splitting_time`: `split_tiles_in_grid` splits the tiles of the local
 *   rank and their neighbors into `num_splits` levels;
 * - `grid_node_collections_time`: `initialize_local_grid_node_collection`
 *   makes room for the nodes of the leaves of the local rank's tiles, after
 *   which the grid counts as initialized;
 * - `cleanup_time`: the grid functors are released (`gc_array_`).
 *
 * The OpenMP regions are inside the called functions; nothing here throws in
 * a region.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager; the
 * tile ownership is set
 * @param[in,out] state the state of the dimension; the grid, its node
 * collection and `wrap_geometry_` are set
 * @param[in,out] rank_tiles_ownership tiles owned by each rank (moved into the
 * grid neighborhood)
 * @param grid_parameters parameters of the grid
 * @throws std::runtime_error ("Cannot generate tile grid more than once") if
 * the grid is initialized.
 * @throws std::invalid_argument as `initialize_grid_parameters` and
 * `GridNeighborhood::set_tile_ownership` ("Ownership has to be defined for all
 * ranks", "Invalid tile index ... in tile ownership").
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
void initialize_tile_grid(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  if (is_initialized(manager, state))
    throw std::runtime_error("Cannot generate tile grid more than once");

  const auto num_splits = initialize_grid_parameters(
      manager, state, rank_tiles_ownership, grid_parameters);

  ScopedTimer ggt(manager.rank_timer_registry_, "grid_generation_time");

  state.tile_grid_ = generate_tile_grid(state.gc_array_);

  ggt.stop();

  ScopedTimer got(manager.rank_timer_registry_, "grid_ownership_time");

  manager.grid_neighborhood_.set_tile_ownership(std::move(rank_tiles_ownership),
                                                state.tile_grid_);

  got.stop();

  ScopedTimer gst(manager.rank_timer_registry_, "grid_splitting_time");

  split_tiles_in_grid(state.tile_grid_,
                      *manager.grid_neighborhood_.locally_owned_tiles_,
                      num_splits);

  gst.stop();

  ScopedTimer gnt(manager.rank_timer_registry_, "grid_node_collections_time");

  initialize_local_grid_node_collection(
      state.grid_collection_, *manager.grid_neighborhood_.locally_owned_tiles_,
      state.tile_grid_);
  state.initialized_ = true;

  gnt.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.gc_array_.clear();
}

/**
 * @brief First step of generating a population: distributes its nodes over
 * the grid and queues the counts for the second step.
 *
 * Step of `SpatialManager::distribute_nodes_in_grid`, timed as
 * `node_distribution_time`. `distribute_node_counts_in_grid` validates the
 * arguments where they are used (`validate_node_distribution`, from data every
 * rank holds, before a random number is drawn), draws the node count of each
 * tile (with no node nothing is drawn, but the flag below is still set) and
 * aggregates it by rank. Only after it succeeded is `rng_used_` set,
 * so a rejected call leaves the random settings open. The counts per tile and
 * rank are pushed to the front of `temp_node_generation_data_`, where the
 * second step, `generate_nodes_in_tiles`, takes the newest entry. Every first
 * step is completed by exactly one second step, also for a population without
 * nodes: the queued entry is a promise that a second step follows, not a
 * record of what happened.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager;
 * `rng_used_` is set
 * @param[in,out] state the state of the dimension; an entry is queued in
 * `temp_node_generation_data_`
 * @param num_nodes number of nodes of the population
 * @param target_tiles tiles to distribute the nodes over, or no value for all
 * tiles (the squeezed or balanced mode is required)
 * @param distribution_mode distribution mode over the grid, already validated
 * by the C API
 * @return the number of nodes each rank instantiates
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::invalid_argument as `validate_node_distribution`.
 *
 * @see generate_nodes_in_tiles
 * @ingroup manager
 */
template <Coordinate CoordT>
NodeCountVector
distribute_nodes_in_grid(SpatialManagerState &manager,
                         DimensionState<CoordT> &state,
                         const largenodeidx_t num_nodes,
                         const std::optional<std::set<tileidx_t>> &target_tiles,
                         const DISTRIBUTION_MODE distribution_mode) {
  throw_if_not_initialized(manager, state);

  ScopedTimer ndt(manager.rank_timer_registry_, "node_distribution_time");

  // The arguments are checked where they are used, before any random number
  // is drawn, so the flag is set only once the call succeeded
  auto [node_counts_per_rank, tiled_node_counts_per_rank] =
      distribute_node_counts_in_grid(
          num_nodes, target_tiles, state.tile_grid_, manager.grid_neighborhood_,
          manager.random_manager_, distribution_mode);
  manager.rng_used_ = true;

  state.temp_node_generation_data_.emplace_front(
      std::move(tiled_node_counts_per_rank));

  return node_counts_per_rank;
}

/**
 * @brief First step of inserting a population: assigns the given positions to
 * the tiles of the grid and queues them for the second step.
 *
 * Step of `SpatialManager::insert_positions_in_grid`, timed as
 * `node_insertion_time`. The arguments are checked first, before the
 * positions are copied or any random number is drawn: the dimension has to be
 * the grid's, the values a multiple of it, and the number of positions below
 * the `nodeidx_t` maximum, so that the node counts per rank, tile and leaf
 * stay in range. `insert_node_positions_in_grid` assigns every position it can
 * to its tile and leaves the others in the list.
 *
 * A position outside the grid is no error: the positions that were not placed
 * are returned, per dimension and in their original order, beside the node
 * counts per rank. Every rank tests every position against the whole grid, so
 * with the same positions on every rank the counts and the leftovers are
 * identical, and so is the caller's decision on them. The NEST GPU wrapper
 * throws "Failed to insert any provided node position" when the leftovers are
 * as many as the positions given (also for none), before it creates a node; it
 * first completes the protocol with `insert_positions_in_tiles` and no sequence
 * (the next population's index is then one higher).
 *
 * The entry for the second step is queued also when no position was placed or
 * none was given: the entry is a promise that a second step follows, and
 * `insert_positions_in_tiles` with no sequence turns it into an empty
 * population that can be viewed and connected. Queuing only after a placement
 * would make the second step's availability depend on the outcome (it would
 * consume an older entry, or fail with "Incorrect node insertion data cache").
 * By contrast `rng_used_` records a fact and is set only when a position was
 * placed: random numbers are drawn only to share the positions of a tile among
 * its owners.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager;
 * `rng_used_` is set when a position was placed
 * @param[in,out] state the state of the dimension; an entry is queued in
 * `temp_node_insertion_data_`
 * @param dimensions number of coordinates per position, which has to be
 * `CoordT::D`
 * @param coordinates the positions, stored per dimension (every x, then every
 * y(, then every z))
 * @return the number of nodes each rank instantiates, and the positions that
 * lie in no tile, per dimension and without node indexes
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::invalid_argument ("Invalid positions to insert") if
 * `dimensions` is not `CoordT::D` or the number of values is not a multiple of
 * it, and ("Too many positions to insert, fewer than N allowed") if the
 * positions are too many.
 *
 * @see insert_positions_in_tiles
 * @ingroup manager
 */
template <Coordinate CoordT>
std::pair<NodeCountVector, CoordinatesVector>
insert_positions_in_grid(SpatialManagerState &manager,
                         DimensionState<CoordT> &state, const dim_t dimensions,
                         const std::span<const space_t> &coordinates) {
  throw_if_not_initialized(manager, state);

  if (dimensions != CoordT::D || coordinates.size() % CoordT::D != 0)
    throw std::invalid_argument("Invalid positions to insert");
  // Node counts per rank, tile and leaf stay below the nodeidx_t maximum
  if (!std::cmp_less(coordinates.size() / CoordT::D,
                     std::numeric_limits<nodeidx_t>::max()))
    throw std::invalid_argument(
        "Too many positions to insert, fewer than " +
        std::to_string(std::numeric_limits<nodeidx_t>::max()) + " allowed");

  ScopedTimer nit(manager.rank_timer_registry_, "node_insertion_time");

  // Grown point by point: the coordinates have default member initializers,
  // so sizing the deque first, or emplacing a default point and setting its
  // axes one by one, would zero every point before writing it (measured 2-44%
  // slower). Instead the axes of one point are gathered from their rows into
  // a small array, and the complete point is built from it and moved into
  // the deque, so each point is written once.
  const auto num_positions = coordinates.size() / CoordT::D;
  std::deque<CoordT> coords;
  std::array<space_t, CoordT::D> point;
  for (std::size_t index = 0; index < num_positions; ++index) {
    for (dim_t axis = 0; axis < CoordT::D; ++axis)
      point[axis] = coordinates[index + axis * num_positions];
    coords.emplace_back(CoordT::copy_from_vec(point.begin()));
  }

  auto [node_counts_per_rank, tiled_node_counts_per_rank, tiled_coord_map] =
      insert_node_positions_in_grid(coords, state.tile_grid_,
                                    manager.grid_neighborhood_,
                                    manager.random_manager_);
  // The positions are the same on every rank, and so is the decision
  if (coords.size() < num_positions)
    manager.rng_used_ = true;

  state.temp_node_insertion_data_.emplace_front(
      std::move(tiled_node_counts_per_rank), std::move(tiled_coord_map));

  const auto num_leftovers = coords.size();
  CoordinatesVector leftovers;
  leftovers.dimensions_ = CoordT::D;
  leftovers.coordinates_.resize(num_leftovers * CoordT::D);
  std::size_t leftover_index = 0;
  for (const auto &coord : coords) {
    for (dim_t axis = 0; axis < CoordT::D; ++axis)
      leftovers.coordinates_[leftover_index + axis * num_leftovers] =
          coord.component(axis);
    ++leftover_index;
  }

  return std::make_pair(std::move(node_counts_per_rank), std::move(leftovers));
}

/**
 * @brief Second step of generating a population: records the node sequences
 * as the next population and generates the nodes in the tiles.
 *
 * Step of `SpatialManager::generate_nodes_in_tiles`. The phases:
 * - `node_consolidation_time`: the newest entry of
 *   `temp_node_generation_data_` is taken
 *   (`consolidate_node_sequences_per_tile_per_rank` matches the sequences with
 *   its counts and hands them out tile by tile), `claim_node_sequences`
 *   rejects node indexes that an earlier population of the grid already uses
 *   on a rank (node indexes are unique per rank across the populations of a
 *   grid, since a leaf finds a population again by the index range of its
 *   sequence) and records the new intervals in `used_node_intervals_`, the
 *   sequences are cached as the next population, and the entry is consumed.
 *   Both checks use sequences every rank holds, so all ranks throw alike and
 *   before anything is generated;
 * - `node_generation_time`: `rng_used_` is set, on every rank including those
 *   without tiles, so the guarded operations are refused consistently, and if
 *   the local rank has nodes `distribute_node_counts_in_tiles` splits them
 *   over the leaves and generates their positions (an OpenMP region of its
 *   own).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager; the
 * sequences are cached and their intervals recorded
 * @param[in,out] state the state of the dimension; the node collection is
 * filled and the newest queued entry consumed
 * @param node_sequences_per_rank node sequence instantiated in each rank
 * @param distribution_mode distribution mode within a tile, already validated
 * by the C API
 * @return the index of the population
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::invalid_argument ("Incorrect node generation data cache") if no
 * first step is pending, and as `consolidate_node_sequences_per_tile_per_rank`
 * and `claim_node_sequences`.
 *
 * @see distribute_nodes_in_grid
 * @ingroup manager
 */
template <Coordinate CoordT>
std::size_t
generate_nodes_in_tiles(SpatialManagerState &manager,
                        DimensionState<CoordT> &state,
                        const RankNodeSequenceMap &node_sequences_per_rank,
                        const DISTRIBUTION_MODE distribution_mode) {
  throw_if_not_initialized(manager, state);

  if (state.temp_node_generation_data_.empty())
    throw std::invalid_argument("Incorrect node generation data cache");

  ScopedTimer nct(manager.rank_timer_registry_, "node_consolidation_time");

  auto dist_tns = consolidate_node_sequences_per_tile_per_rank(
      node_sequences_per_rank, state.temp_node_generation_data_.front());
  claim_node_sequences(node_sequences_per_rank, manager.used_node_intervals_);

  const auto index = manager.cached_distributed_tiled_node_sequences_.size();
  const auto &ref =
      manager.cached_distributed_tiled_node_sequences_.emplace_back(
          std::move(dist_tns));

  nct.stop();

  ScopedTimer ngt(manager.rank_timer_registry_, "node_generation_time");

  manager.rng_used_ = true;
  if (const auto local_tns_it =
          ref.find(manager.grid_neighborhood_.local_rank_);
      local_tns_it != ref.end()) {
    distribute_node_counts_in_tiles(state.grid_collection_,
                                    local_tns_it->second, state.tile_grid_,
                                    manager.random_manager_, distribution_mode);
  }

  // Consumed last, as in insert_positions_in_tiles: a step that throws leaves
  // its entry for the caller to drop
  state.temp_node_generation_data_.pop_front();

  return index;
}

/**
 * @brief Second step of inserting a population: records the node sequences as
 * the next population and stores the positions in the tiles.
 *
 * Step of `SpatialManager::insert_positions_in_tiles`. The phases are those of
 * `generate_nodes_in_tiles`, from the newest entry of
 * `temp_node_insertion_data_`, with the same checks and the same record of the
 * node indexes (`node_consolidation_time`), then `node_insertion_time`:
 * `insert_node_positions_in_tiles` stores the positions of the local rank's
 * tiles in the leaves (an OpenMP region of its own). It sets no `rng_used_`:
 * the first step decided that. The sequences matched the counts, so a rank
 * without a sequence has no inserted coordinates (asserted).
 *
 * With no sequences at all (the second step of an insertion that placed no
 * position) the entry is consumed and an empty population is cached; it can be
 * viewed and connected, and no node sequence of a rank refers to it.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager; the
 * sequences are cached and their intervals recorded
 * @param[in,out] state the state of the dimension; the node collection is
 * filled and the newest queued entry consumed
 * @param node_sequences_per_rank node sequence instantiated in each rank
 * @return the index of the population
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::invalid_argument ("Incorrect node insertion data cache") if no
 * first step is pending, and as `consolidate_node_sequences_per_tile_per_rank`
 * and `claim_node_sequences`.
 *
 * @see insert_positions_in_grid
 * @ingroup manager
 */
template <Coordinate CoordT>
std::size_t
insert_positions_in_tiles(SpatialManagerState &manager,
                          DimensionState<CoordT> &state,
                          const RankNodeSequenceMap &node_sequences_per_rank) {
  throw_if_not_initialized(manager, state);

  if (state.temp_node_insertion_data_.empty())
    throw std::invalid_argument("Incorrect node insertion data cache");

  ScopedTimer nct(manager.rank_timer_registry_, "node_consolidation_time");

  auto dist_tns = consolidate_node_sequences_per_tile_per_rank(
      node_sequences_per_rank, state.temp_node_insertion_data_.front().first);
  claim_node_sequences(node_sequences_per_rank, manager.used_node_intervals_);

  const auto index = manager.cached_distributed_tiled_node_sequences_.size();
  const auto &ref =
      manager.cached_distributed_tiled_node_sequences_.emplace_back(
          std::move(dist_tns));

  nct.stop();

  ScopedTimer ngt(manager.rank_timer_registry_, "node_insertion_time");

  if (const auto local_tns_it =
          ref.find(manager.grid_neighborhood_.local_rank_);
      local_tns_it != ref.end())
    insert_node_positions_in_tiles(
        state.temp_node_insertion_data_.front().second, state.grid_collection_,
        local_tns_it->second, state.tile_grid_);
  else
    assert(state.temp_node_insertion_data_.front().second.empty());

  state.temp_node_insertion_data_.pop_front();

  return index;
}

/**
 * @brief Drops the newest pending entry of the given first-step queue.
 *
 * Step of `SpatialManager::discard_pending_node_generation` and
 * `SpatialManager::discard_pending_node_insertion`.
 *
 * @tparam QueueT type of the queue, a `std::forward_list` of first-step
 *         entries
 * @param[in,out] queue the pending entries, newest first
 * @return whether an entry was pending (and dropped)
 *
 * @ingroup manager
 */
template <typename QueueT> bool discard_pending_entry(QueueT &queue) {
  if (queue.empty())
    return false;
  queue.pop_front();
  return true;
}

/**
 * @brief Builds the masks of a call and clones them for the threads.
 *
 * Timed as `mask_param_time`. The blueprint, source and target masks are
 * created by name from the registry of the shapes (`create_mask_collection`,
 * which throws for an unknown name or invalid parameters, before the clone's
 * OpenMP region). Each mask is then scaled to the positions it is applied to
 * (`scale_mask_to_positions`): a blueprint with its position scale, a source
 * or target mask with a scale of 0. One copy of the collection per thread is
 * stored in `mc_array_`. The caller releases `mc_array_` when the call is
 * done.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param[in,out] state the state of the dimension; `mc_array_` is set
 * @param mask_parameters blueprint, source and target masks
 * @param blueprint_position_scale the blueprint's position scale (see
 *        `Mask::position_scale_`); unused without a blueprint
 * @throws std::invalid_argument as `create_mask_collection`.
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
void initialize_mask_parameters(SpatialManagerState &manager,
                                DimensionState<CoordT> &state,
                                const MaskParameters &mask_parameters,
                                const space_t blueprint_position_scale) {
  ScopedTimer mpt(manager.rank_timer_registry_, "mask_param_time");

  auto mask_collection = create_mask_collection<CoordT>(
      mask_parameters.mask_blueprint_name_,
      mask_parameters.mask_blueprint_params_,
      mask_parameters.mask_blueprint_offset_, mask_parameters.source_mask_name_,
      mask_parameters.source_mask_origin_, mask_parameters.source_mask_params_,
      mask_parameters.source_mask_offset_, mask_parameters.target_mask_name_,
      mask_parameters.target_mask_origin_, mask_parameters.target_mask_params_,
      mask_parameters.target_mask_offset_, state.mk_registry_);
  if (mask_collection.has_blueprint())
    scale_mask_to_positions(mask_collection.blueprint_,
                            blueprint_position_scale);
  if (mask_collection.has_source_mask())
    scale_mask_to_positions(mask_collection.source_mask_, 0.);
  if (mask_collection.has_target_mask())
    scale_mask_to_positions(mask_collection.target_mask_, 0.);

  state.mc_array_.clone(mask_collection);
}

/**
 * @brief Builds the connection generator of a call and clones it for the
 * threads.
 *
 * Timed as `conn_param_time`. The rule is created by name from the registry,
 * its flags and degree are set, and the weight, delay and probability
 * functors are built from their names and parameters
 * (`construct_numeric_functor`). Everything is checked before the clone's
 * OpenMP region: the functors only read axes the grid has
 * (`validate_displacement_dimensions`) and the rule's parameters are
 * consistent (`ConnectionGenerator::check_parameters`). The copies are stored
 * in `cg_array_`, which the caller releases when the call is done.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param[in,out] state the state of the dimension; `cg_array_` is set
 * @param connection_parameters rule, flags, degree and functors of the call
 * @throws std::invalid_argument if the rule or a function is not registered,
 * a functor needs more dimensions than the grid has ("displacement_z and
 * distance_z need a 3D grid"), or the parameters are inconsistent ("Invalid
 * connection parameters").
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
void initialize_connection_parameters(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    const ConnectionParameters &connection_parameters) {
  ScopedTimer cpt(manager.rank_timer_registry_, "conn_param_time");

  auto cg =
      state.cg_registry_.get_creator(connection_parameters.rule_)->create();
  cg.connection_counts_ = connection_parameters.connection_counts_;
  cg.partition_connections_ = connection_parameters.partition_connections_;
  cg.allow_self_connections_ = connection_parameters.allow_self_connections_;
  cg.allow_multiplicity_ = connection_parameters.allow_multiplicity_;

  cg.numeric_functors_.weight_functor_ = construct_numeric_functor(
      connection_parameters.weight_df_name_,
      connection_parameters.weight_df_params_, state.df_registry_,
      connection_parameters.weight_ufs_names_,
      connection_parameters.weight_ufs_params_, state.uf_registry_);

  cg.numeric_functors_.delay_functor_ = construct_numeric_functor(
      connection_parameters.delay_df_name_,
      connection_parameters.delay_df_params_, state.df_registry_,
      connection_parameters.delay_ufs_names_,
      connection_parameters.delay_ufs_params_, state.uf_registry_);

  cg.numeric_functors_.probability_functor_ = construct_numeric_functor(
      connection_parameters.prob_df_name_,
      connection_parameters.prob_df_params_, state.df_registry_,
      connection_parameters.prob_ufs_names_,
      connection_parameters.prob_ufs_params_, state.uf_registry_);

  validate_displacement_dimensions<CoordT>(cg.numeric_functors_);

  if (!cg.check_parameters())
    throw std::invalid_argument("Invalid connection parameters");

  state.cg_array_.clone(cg);
}

/**
 * @brief Connects two populations and caches the connections.
 *
 * Step of `SpatialManager::compute_spatial_connections`. Before anything is
 * computed or drawn, the checks all use data every rank holds, so that all
 * ranks throw alike, and no exception is thrown inside an OpenMP region (the
 * clones of the masks and of the generator are the only regions before the
 * edge-wrap checks, and everything they need was checked before them). In
 * order: the grid is checked to be initialized; the populations are looked up
 * with `at`, which throws for an unknown index; the masks
 * (`initialize_mask_parameters`) and then the connection generator
 * (`initialize_connection_parameters`) are built and validated before their
 * clone regions; the edge wrap request is validated, as below. The connections
 * are then computed (`spatial_conn_time`,
 * `compute_distributed_spatial_connections`, which validates the rest of its
 * arguments before its first region) and cached as the next connection map;
 * `rng_used_` is set once that succeeded, so a rejected call leaves the random
 * settings open. Finally, the masks and the generators are released
 * (`cleanup_time`) when the step succeeds.
 *
 * With edge wrap the layer is a torus, and each pool tile (defined in
 * `spatial_communication.h`) is tested with its images shifted by -1, 0 or +1
 * periods along every axis. No image tiles are stored: each tile position keeps
 * the displacements of its images and the blueprint is shifted by the opposite
 * displacement. The request is rejected outright on single-tile triangle and
 * hexagon grids and on prism grids with such a single-tile face, because their
 * one-tile shift changes the parity, so the images are no translations by a
 * period (`WrapGeometry::wraps_`). A blueprint is accepted when no pair's
 * closest in-mask image needs a shift of two periods (`Mask::within_wrap`, with
 * the periods and staggers of `wrap_geometry_`); the source and target masks
 * select nodes at their own positions, not through images, so they need no
 * check.
 *
 * A pair is considered once, with the minimal displacement among its images
 * that lie in the mask, so edge wrap keeps only the closest image of each pair.
 * Between half a period and one period, one pool node (defined in
 * `spatial_communication.h`) can lie in the mask through two images: the pair
 * still gets at most one connection draw (one multiplicity draw for the Poisson
 * rules), and the weight, the delay and the probability use that shortest
 * displacement. A centered circle may therefore exceed the period, up to two
 * periods. Check NEST's rule for periodic masks before comparing results.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] manager the dimension-independent state of the manager; the
 * connection map is cached and `rng_used_` set
 * @param[in,out] state the state of the dimension; the masks and the
 * generators are set during the call and released when it succeeds
 * @param source_index index of the source population
 * @param target_index index of the target population
 * @param mask_parameters blueprint, source and target masks
 * @param connection_parameters rule, flags, degree and functors
 * @return the index of the connection map and a pointer to it, valid until
 * the manager is destroyed
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::out_of_range if a population does not exist.
 * @throws std::invalid_argument as `initialize_mask_parameters` and
 * `initialize_connection_parameters`; ("Edge wrap is not available on
 * single-tile triangle and hexagon grids") if edge wrap is requested on a grid
 * that cannot wrap; ("Mask blueprint reaches too far for the edge-wrap period
 * of the grid") if the blueprint cannot be served by the images; and as
 * `validate_spatial_connections`.
 *
 * @ingroup manager
 */
template <Coordinate CoordT>
std::pair<std::size_t, const DistributedConnectionInfo *>
compute_spatial_connections(SpatialManagerState &manager,
                            DimensionState<CoordT> &state,
                            const std::size_t source_index,
                            const std::size_t target_index,
                            const MaskParameters &mask_parameters,
                            const ConnectionParameters &connection_parameters) {
  throw_if_not_initialized(manager, state);

  // Unknown population indexes fail before any creator is built
  const auto &dist_tns_source =
      manager.cached_distributed_tiled_node_sequences_.at(source_index);
  const auto &dist_tns_target =
      manager.cached_distributed_tiled_node_sequences_.at(target_index);

  // A blueprint's node test subtracts two positions of the grid and, with
  // edge wrap, the displacement of an image
  const space_t position_scale =
      2 * state.tile_grid_.bounding_box_.max_coord_norm() +
      (connection_parameters.edge_wrap_
           ? state.wrap_geometry_.max_image_displacement()
           : 0.);

  initialize_mask_parameters(manager, state, mask_parameters, position_scale);
  initialize_connection_parameters(manager, state, connection_parameters);

  // A blueprint whose closest image of some pair could be two periods away
  // would silently lose or misplace that pair, so it is rejected here
  if (connection_parameters.edge_wrap_ && !state.wrap_geometry_.wraps_)
    throw std::invalid_argument("Edge wrap is not available on single-tile "
                                "triangle and hexagon grids");
  const auto mask_collection = state.mc_array_.get_local_thread_item();
  if (connection_parameters.edge_wrap_ && mask_collection->has_blueprint() &&
      !mask_collection->blueprint_.within_wrap(state.wrap_geometry_))
    throw std::invalid_argument(
        "Mask blueprint reaches too far for the edge-wrap period of the grid");

  ScopedTimer sct(manager.rank_timer_registry_, "spatial_conn_time");

  // The remaining arguments are checked where they are used, before any
  // random number is drawn, so the flag is set only once the call succeeded
  const auto index = manager.cached_connection_maps_.size();
  const auto connection_map = &manager.cached_connection_maps_.emplace_back(
      compute_distributed_spatial_connections(
          dist_tns_source, dist_tns_target, state.tile_grid_,
          manager.grid_neighborhood_, state.grid_collection_, state.mc_array_,
          state.cg_array_, manager.random_manager_, manager.timer_manager_,
          connection_parameters.edge_wrap_,
          connection_parameters.only_neighborhood_));
  manager.rng_used_ = true;

  sct.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.mc_array_.clear();
  state.cg_array_.clear();

  return std::make_pair(index, connection_map);
}

/**
 * @brief Exports the nodes of the local rank that lie in the source mask,
 * optionally of one population.
 *
 * Step of `SpatialManager::get_nodes`. The masks are built
 * (`initialize_mask_parameters`), the nodes sliced (`spatial_slicing_time`,
 * `slice_tiled_node_maps`, whose leaf tasks run in an OpenMP region of their
 * own) and copied into flat arrays (`slice_conversion_time`), in the order of
 * the leaf queues of the slice. The coordinates are stored per dimension:
 * every x, then every y (then every z). The masks are released when the call
 * succeeds (`cleanup_time`). With no node only the dimension count is set.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param[in,out] state the state of the dimension; the masks are set during
 * the call and released when it succeeds
 * @param index index of the population, or no value for every node the local
 * rank holds
 * @param mask_parameters masks; the source mask selects the nodes
 * @return the node indexes and coordinates
 * @throws std::runtime_error if the grid is not initialized.
 * @throws std::out_of_range if the population does not exist.
 * @throws std::invalid_argument as `initialize_mask_parameters`.
 *
 * @see CoordinatesVector
 * @ingroup manager
 */
template <Coordinate CoordT>
CoordinatesVector get_nodes(SpatialManagerState &manager,
                            DimensionState<CoordT> &state,
                            const std::optional<std::size_t> &index,
                            const MaskParameters &mask_parameters) {
  throw_if_not_initialized(manager, state);

  const auto *const dist_tns =
      index.has_value()
          ? &manager.cached_distributed_tiled_node_sequences_.at(index.value())
          : nullptr;

  initialize_mask_parameters(manager, state, mask_parameters, 0.);

  ScopedTimer sst(manager.rank_timer_registry_, "spatial_slicing_time");

  const auto slice = slice_tiled_node_maps(
      dist_tns, state.tile_grid_, manager.grid_neighborhood_,
      state.grid_collection_, state.mc_array_);

  sst.stop();

  ScopedTimer sct(manager.rank_timer_registry_, "slice_conversion_time");

  CoordinatesVector res;
  res.dimensions_ = CoordT::D;

  std::size_t total_size = 0;
  for (const auto &leaf_nodes : slice)
    total_size += leaf_nodes.size();

  if (0 < total_size) {
    res.indexes_.resize(total_size);
    res.coordinates_.resize(CoordT::D * total_size);

    std::size_t index = 0;
    for (const auto &leaf_nodes : slice) {
      for (const auto &coord_view : leaf_nodes) {
        res.indexes_[index] = coord_view->first;
        // Component-major layout: all x, then all y (then all z)
        for (dim_t axis = 0; axis < CoordT::D; ++axis)
          res.coordinates_[index + axis * total_size] =
              coord_view->second.component(axis);
        ++index;
      }
    }
  }

  sct.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.mc_array_.clear();

  return res;
}

/**
 * @brief Exports the vertices of the tiles the local rank owns and of their
 * leaves.
 *
 * Step of `SpatialManager::get_grid_vertices`, timed as `grid_vertex_time`.
 * The tiles come in ascending tile index, and the counts of vertices per tile
 * and per leaf are those of the first owned tile, which the other tiles share
 * (one shape per grid); each tile and leaf is checked against them before it
 * is written. The vertices are copied point by point (see `GridVertexMap` for
 * why). On an unsplit grid every tile is its own only leaf, and the leaf
 * vertices are not copied a second time (`leaves_are_tiles_`). With no owned
 * tile only `dimensions_` is set.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param manager the dimension-independent state of the manager
 * @param state the state of the dimension
 * @return the vertices, see `GridVertexMap`
 * @throws std::runtime_error if the grid is not initialized, if a tile has
 * vertices and its leaves none or the reverse ("Error computing vertex
 * vectors during grid vertices export"), if a tile or leaf has other counts
 * than the first ("Non-uniform tiles in grid vertices export"), or if the
 * export did not fill its arrays ("Error exporting owned tile indexes", "...
 * tile vertices", "... leaf vertices").
 *
 * @see GridVertexMap
 * @ingroup manager
 */
template <Coordinate CoordT>
GridVertexMap get_grid_vertices(SpatialManagerState &manager,
                                DimensionState<CoordT> &state) {
  throw_if_not_initialized(manager, state);

  ScopedTimer gvt(manager.rank_timer_registry_, "grid_vertex_time");

  GridVertexMap grid_vertices;
  grid_vertices.dimensions_ = CoordT::D;

  const auto &locally_owned_tiles =
      *manager.grid_neighborhood_.locally_owned_tiles_;
  if (!locally_owned_tiles.empty()) {
    const auto pos_begin = state.tile_grid_.positions_.cbegin();
    const auto owned_pos = pos_begin + *locally_owned_tiles.cbegin();
    grid_vertices.num_tiles_ = locally_owned_tiles.size();
    grid_vertices.leaves_per_tile_ = owned_pos->tile_.leaf_tiles_.size();
    grid_vertices.vertices_per_tile_ = owned_pos->tile_.vertices_.size();
    grid_vertices.vertices_per_leaf_ =
        (*owned_pos->tile_.leaf_tiles_.cbegin())->vertices_.size();

    const auto total_tile_size = grid_vertices.num_tiles_ *
                                 grid_vertices.vertices_per_tile_ *
                                 grid_vertices.dimensions_;
    const auto total_leaf_size =
        grid_vertices.num_tiles_ * grid_vertices.leaves_per_tile_ *
        grid_vertices.vertices_per_leaf_ * grid_vertices.dimensions_;

    if ((0 < total_leaf_size) != (0 < total_tile_size))
      throw std::runtime_error(
          "Error computing vertex vectors during grid vertices export");

    if (0 < total_tile_size) {
      // An unsplit tile is its own only leaf, and so is every tile of the grid
      grid_vertices.leaves_are_tiles_ =
          owned_pos->tile_.leaf_tiles_.front() == &owned_pos->tile_;
      grid_vertices.tile_indexes_.resize(grid_vertices.num_tiles_);
      grid_vertices.tile_vertices_.resize(total_tile_size);
      if (!grid_vertices.leaves_are_tiles_)
        grid_vertices.leaf_vertices_.resize(total_leaf_size);

      auto ti_it = grid_vertices.tile_indexes_.begin();
      auto tv_it = grid_vertices.tile_vertices_.begin();
      auto lv_it = grid_vertices.leaf_vertices_.begin();
      for (const auto &owned_tile : locally_owned_tiles) {
        const auto &tile = (pos_begin + owned_tile)->tile_;
        if (tile.vertices_.size() != grid_vertices.vertices_per_tile_ ||
            tile.leaf_tiles_.size() != grid_vertices.leaves_per_tile_ ||
            (tile.leaf_tiles_.front() == &tile) !=
                grid_vertices.leaves_are_tiles_)
          throw std::runtime_error("Non-uniform tiles in grid vertices export");
        (*ti_it++) = owned_tile;

        for (const auto &vertex : tile.vertices_)
          vertex.copy_to_vec(tv_it);

        if (grid_vertices.leaves_are_tiles_)
          continue;
        for (const auto &leaf_ptr : tile.leaf_tiles_) {
          if (leaf_ptr->vertices_.size() != grid_vertices.vertices_per_leaf_)
            throw std::runtime_error(
                "Non-uniform tiles in grid vertices export");
          for (const auto &vertex : leaf_ptr->vertices_)
            vertex.copy_to_vec(lv_it);
        }
      }

      if (ti_it != grid_vertices.tile_indexes_.end())
        throw std::runtime_error("Error exporting owned tile indexes");

      if (tv_it != grid_vertices.tile_vertices_.end())
        throw std::runtime_error("Error exporting owned tile vertices");

      if (lv_it != grid_vertices.leaf_vertices_.end())
        throw std::runtime_error("Error exporting owned leaf vertices");
    }
  }

  return grid_vertices;
}

} // namespace impl

/**
 * @brief Checks the number of dimensions of a grid.
 *
 * This is the validation of the dimension dispatch: the later dispatches only
 * assert it.
 *
 * @param dimensions number of dimensions
 * @return `dimensions`
 * @throws std::invalid_argument ("Invalid grid dimensions") if it is neither
 * 2 nor 3.
 *
 * @ingroup manager
 */
dim_t validated_dimensions(const dim_t dimensions) {
  if (dimensions != 2 && dimensions != 3)
    throw std::invalid_argument("Invalid grid dimensions");
  return dimensions;
}

/**
 * @brief Builds the dimension state of a grid.
 *
 * @param dimensions number of dimensions, 2 or 3
 * @return a `DimensionState<Coord2D>` for 2, a `DimensionState<Coord3D>` for 3
 * @pre `dimensions` was validated by `validated_dimensions` (asserted).
 *
 * @ingroup manager
 */
std::unique_ptr<BaseDimensionState>
make_dimension_state(const dim_t dimensions) {
  assert(dimensions == 2 || dimensions == 3);
  if (dimensions == 2)
    return std::make_unique<DimensionState<Coord2D>>();
  return std::make_unique<DimensionState<Coord3D>>();
}
} // namespace

SpatialManagerState::SpatialManagerState(const vp_t local_rank,
                                         const vp_t num_processes)
    : random_manager_(local_rank, num_processes),
      grid_neighborhood_(local_rank, num_processes) {}

void SpatialManagerState::initialize_managers() {
  timer_manager_.initialize();
  random_manager_.initialize();
  rank_timer_registry_ = timer_manager_.get_rank_registry();
}

void SpatialManagerState::throw_if_rng_used(const char *const operation) const {
  if (rng_used_)
    throw std::runtime_error(std::string("Cannot ") + operation +
                             " after random numbers were drawn");
}

SpatialManager::SpatialManager(const dim_t dimensions)
    : dimensions_(validated_dimensions(dimensions)),
      dimension_state_(make_dimension_state(dimensions_)) {
  state_.initialize_managers();
}

SpatialManager::SpatialManager(const dim_t dimensions, const vp_t local_rank,
                               const vp_t num_processes)
    : dimensions_(validated_dimensions(dimensions)),
      state_(local_rank, num_processes),
      dimension_state_(make_dimension_state(dimensions_)) {
  state_.initialize_managers();
}

SpatialManager::~SpatialManager() noexcept = default;

template <typename FunctionT>
decltype(auto) SpatialManager::_dispatch(FunctionT &&function) {
  assert(dimensions_ == 2 || dimensions_ == 3);
  if (dimensions_ == 2)
    return function(dynamic_cast<DimensionState<Coord2D> &>(*dimension_state_));
  return function(dynamic_cast<DimensionState<Coord3D> &>(*dimension_state_));
}

template <typename FunctionT>
decltype(auto) SpatialManager::_dispatch(FunctionT &&function) const {
  assert(dimensions_ == 2 || dimensions_ == 3);
  if (dimensions_ == 2)
    return function(
        dynamic_cast<const DimensionState<Coord2D> &>(*dimension_state_));
  return function(
      dynamic_cast<const DimensionState<Coord3D> &>(*dimension_state_));
}

void SpatialManager::set_rng_seed(const rng_seed_t seed) {
  state_.throw_if_rng_used("set the RNG seed");
  state_.random_manager_.set_rng_seed(seed);
}

void SpatialManager::set_rng_type(const std::string &name) {
  state_.throw_if_rng_used("set the RNG type");
  state_.random_manager_.set_rng_type(name);
}

bool SpatialManager::rng_used() const noexcept { return state_.rng_used_; }

const DistributedTiledNodeSequenceMap &
SpatialManager::get_distributed_node_sequence(const std::size_t index) const {
  return state_.cached_distributed_tiled_node_sequences_.at(index);
}

const DistributedConnectionInfo &
SpatialManager::get_connection_map(const std::size_t index) const {
  return state_.cached_connection_maps_.at(index);
}

RecordedTimes SpatialManager::get_timer_data() const {
  return state_.timer_manager_.get_times();
}

void SpatialManager::clear_connection_map(const std::size_t index) {
  state_.cached_connection_maps_.at(index).clear();
}

ConnectionCounts
SpatialManager::get_connection_counts(const std::size_t index) {
  const auto &dci = state_.cached_connection_maps_.at(index);

  ConnectionCounts cc;
  cc.incoming_ranks_ = dci.incoming_connections_.size();
  cc.outgoing_ranks_ = dci.outgoing_connections_.size();

  cc.source_ranks_.resize(cc.incoming_ranks_);
  cc.incoming_counts_.resize(cc.incoming_ranks_);
  cc.target_ranks_.resize(cc.outgoing_ranks_);
  cc.outgoing_counts_.resize(cc.outgoing_ranks_);

  auto sr_it = cc.source_ranks_.begin();
  auto ic_it = cc.incoming_counts_.begin();
  for (const auto &rci : dci.incoming_connections_) {
    (*sr_it++) = rci.first;
    (*ic_it++) = rci.second.total_generated_connections_;
  }
  assert(sr_it == cc.source_ranks_.end() && ic_it == cc.incoming_counts_.end());

  auto tr_it = cc.target_ranks_.begin();
  auto oc_it = cc.outgoing_counts_.begin();
  for (const auto &rci : dci.outgoing_connections_) {
    (*tr_it++) = rci.first;
    (*oc_it++) = rci.second.total_generated_connections_;
  }
  assert(tr_it == cc.target_ranks_.end() && oc_it == cc.outgoing_counts_.end());

  return cc;
}
bool SpatialManager::is_initialized() const {
  return _dispatch(
      [&](const auto &state) { return impl::is_initialized(state_, state); });
}

void SpatialManager::update_num_threads() {
  state_.throw_if_rng_used("update the number of threads");
  _dispatch([](auto &state) { state.prepare_thread_arrays(); });
  state_.initialize_managers();
}

void SpatialManager::initialize_tile_grid(
    std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  _dispatch([&](auto &state) {
    impl::initialize_tile_grid(state_, state, std::move(rank_tiles_ownership),
                               grid_parameters);
  });
}

NodeCountVector SpatialManager::distribute_nodes_in_grid(
    const largenodeidx_t num_nodes,
    const std::optional<std::set<tileidx_t>> &target_tiles,
    const DISTRIBUTION_MODE distribution_mode) {
  return _dispatch([&](auto &state) {
    return impl::distribute_nodes_in_grid(state_, state, num_nodes,
                                          target_tiles, distribution_mode);
  });
}

std::pair<NodeCountVector, CoordinatesVector>
SpatialManager::insert_positions_in_grid(
    const dim_t dimensions, const std::span<const space_t> &coordinates) {
  return _dispatch([&](auto &state) {
    return impl::insert_positions_in_grid(state_, state, dimensions,
                                          coordinates);
  });
}

std::size_t SpatialManager::generate_nodes_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank,
    const DISTRIBUTION_MODE distribution_mode) {
  return _dispatch([&](auto &state) {
    return impl::generate_nodes_in_tiles(state_, state, node_sequences_per_rank,
                                         distribution_mode);
  });
}

std::size_t SpatialManager::insert_positions_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank) {
  return _dispatch([&](auto &state) {
    return impl::insert_positions_in_tiles(state_, state,
                                           node_sequences_per_rank);
  });
}

bool SpatialManager::discard_pending_node_generation() {
  return _dispatch([](auto &state) {
    return impl::discard_pending_entry(state.temp_node_generation_data_);
  });
}

bool SpatialManager::discard_pending_node_insertion() {
  return _dispatch([](auto &state) {
    return impl::discard_pending_entry(state.temp_node_insertion_data_);
  });
}

std::pair<std::size_t, const DistributedConnectionInfo *>
SpatialManager::compute_spatial_connections(
    const std::size_t source_index, const std::size_t target_index,
    const MaskParameters &mask_parameters,
    const ConnectionParameters &connection_parameters) {
  return _dispatch([&](auto &state) {
    return impl::compute_spatial_connections(state_, state, source_index,
                                             target_index, mask_parameters,
                                             connection_parameters);
  });
}

CoordinatesVector
SpatialManager::get_nodes(const std::optional<std::size_t> &index,
                          const MaskParameters &mask_parameters) {
  return _dispatch([&](auto &state) {
    return impl::get_nodes(state_, state, index, mask_parameters);
  });
}

GridVertexMap SpatialManager::get_grid_vertices() {
  return _dispatch(
      [&](auto &state) { return impl::get_grid_vertices(state_, state); });
}
} // namespace sapi
