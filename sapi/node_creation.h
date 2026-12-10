/*
 *  node_creation.h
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

#ifndef NODE_CREATION_H
#define NODE_CREATION_H

/**
 * @defgroup nodes Nodes
 * @brief Node generation and insertion into tiles, distribution modes, node
 * sequences and intervals, and slicing nodes onto leaves.
 *
 * A population of nodes is created in two steps, whether its positions are
 * generated or inserted:
 * - The first step (`distribute_nodes_in_grid` or `insert_positions_in_grid`
 *   of the manager, built on `distribute_node_counts_in_grid` and
 *   `insert_node_positions_in_grid`) decides how many nodes each rank holds
 *   and in which of its tiles, returns the node counts per rank and queues the
 *   pending data.
 * - The caller then instantiates the nodes and passes each rank's node
 *   sequence to the second step (`generate_nodes_in_tiles` or
 *   `insert_positions_in_tiles`, built on `distribute_node_counts_in_tiles`
 *   and `insert_node_positions_in_tiles`), which consumes the newest queued
 *   entry, places the nodes in the leaves of the tiles and returns the index
 *   of the population.
 *
 * Every first step is completed by exactly one second step, also when it
 * yields no node: the queued entry is a promise that a second step follows,
 * not a record of what happened. A caller that abandons the protocol consumes
 * the pending entry first with an empty second step.
 *
 * Node indexes are unique per rank across the populations of a grid, since the
 * nodes of a leaf are found again by the index range of their sequence
 * (`claim_node_sequences` rejects reuse). Results are reproducible for the
 * same number of MPI processes and threads per process, not across different
 * counts, because the node counts are drawn in batches per thread and the
 * leaf streams are specific to the rank. The terms node index, node sequence
 * and population are defined in `node_containers.h`.
 */

/**
 * @file node_creation.h
 * @brief Distribution of the nodes of a population over ranks, tiles and
 * leaves, and generation of their positions.
 *
 * Holds the steps of generating a population (see the group `nodes` for the
 * two-step protocol):
 * - the first step, `distribute_node_counts_in_grid`, which draws the node
 *   count of every tile and aggregates it by owning rank, after
 *   `validate_node_distribution` checked its arguments; the aggregation is
 *   done by `aggregate_node_counts_by_rank` and the helpers below it;
 * - the second step, `distribute_node_counts_in_tiles`, which splits the node
 *   sequence of each local tile over its leaves and generates the positions
 *   of each leaf in OpenMP tasks (`LeafCreationJob`, `generate_leaf_jobs`,
 *   `spawn_leaf_job_chunk`);
 * - `get_distribution_mode`, which turns the mode given as an integer into
 *   `DISTRIBUTION_MODE`.
 *
 * The insertion of given positions is in `node_insertion.h`; the drawing of
 * counts is in `node_distribution.h`.
 *
 * @ingroup nodes
 */

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "dispatch.h"
#include "grid_neighborhood.h"
#include "node_containers.h"
#include "node_distribution.h"
#include "sapi_forward_declarations.h"
#include "task_helpers.h"
#include "tile.h"

namespace sapi {
/**
 * @brief One leaf's share of a tile's node sequence: the generation of its
 * nodes.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT> struct LeafCreationJob {
  /** Sequences of the leaf, one per population; receives the new one. */
  IndexedCoordCollection<CoordT> *leaf_nodes_;
  const Tile<CoordT> *leaf_; /**< Leaf tile the positions are drawn in. */
  nodeidx_t first_index_;    /**< Index of the first node of the share. */
  nodeidx_t node_count_;     /**< Number of nodes of the share, positive. */
  tileidx_t tile_index_;     /**< Index of the tile holding the leaf. */
};

/**
 * @brief Converts a distribution mode given as an integer to
 * `DISTRIBUTION_MODE`.
 *
 * Valid values are those of the enumerators `FREE`, `SQUEEZED` and
 * `BALANCED`. The conversion is the validation of the mode: it runs before any
 * parallel region, on data every rank holds.
 *
 * @tparam I integral type of the mode
 * @param mode mode as an integer, such as the one passed through the C API
 * @return the mode
 * @throws std::invalid_argument if `mode` is no valid mode
 * @ingroup nodes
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

/**
 * @brief Splits the node count of one tile among the ranks that own the tile
 * and adds the shares to the per-rank aggregates.
 *
 * Each owning rank gets its share of `node_count_in_tile`, drawn with the
 * random streams that are the same on every rank, so all ranks agree. A tile
 * without nodes is skipped, and so is an owner with a zero share. The shares
 * are added to `node_counts_per_rank` and appended, with the tile index, to the
 * queue of the owner in `tiled_node_counts_per_rank`.
 *
 * @tparam balanced whether the shares are balanced (equal, plus one for a
 * random subset of the owners that takes the remainder) or drawn uniformly per
 * node
 * @param[in,out] node_counts_per_rank node count of each rank
 * @param[in,out] tiled_node_counts_per_rank queue of (tile index, node count)
 * pairs of each rank
 * @param tile_index index of the tile
 * @param node_count_in_tile number of nodes of the tile, not negative
 * @param grid_neighborhood tile ownership
 * @param rng_manager random streams
 * @pre The tile has an owner (asserted; `validate_node_distribution`
 * checks it for the tiles of a distribution).
 * @see aggregate_tiled_node_count_by_rank (overload for the insertion of
 * positions in `node_insertion.h`)
 * @ingroup nodes
 */
template <bool balanced>
void aggregate_tiled_node_count_by_rank(
    NodeCountVector &node_counts_per_rank,
    RankTileIdxNodeCountPairs &tiled_node_counts_per_rank,
    const tileidx_t tile_index, const nodeidx_t node_count_in_tile,
    const GridNeighborhood &grid_neighborhood,
    const RandomManager &rng_manager) {
  assert(0 <= node_count_in_tile);

  if (node_count_in_tile == 0)
    return;

  const auto tile_owners =
      grid_neighborhood.tile_ranks_ownership_map_.cbegin() + tile_index;
  assert(tile_owners != grid_neighborhood.tile_ranks_ownership_map_.end());
  // Target tiles are checked for owners in distribute_node_counts_in_grid
  assert(!tile_owners->empty());

  const auto node_counts_per_owning_rank =
      uniform_distribute_node_counts<nodeidx_t, balanced, true>(
          node_count_in_tile, static_cast<tileidx_t>(tile_owners->size()),
          rng_manager);
  assert(node_counts_per_owning_rank.size() == tile_owners->size());

  auto nc_it = node_counts_per_owning_rank.cbegin();
  for (const auto &owner_rank : *tile_owners) {
    const auto count = *nc_it++;
    if (count == 0)
      continue;
    assert(0 <= owner_rank);
    const auto rank_idx = static_cast<std::size_t>(owner_rank);
    node_counts_per_rank[rank_idx] += count;
    tiled_node_counts_per_rank[rank_idx].emplace_back(tile_index, count);
  }
}

/**
 * @brief Aggregates the node counts of the given tiles by owning rank.
 *
 * Applies `aggregate_tiled_node_count_by_rank` to each tile in the order of
 * `tile_indexes`.
 *
 * @tparam balanced whether the shares among the owners of a tile are balanced
 * @tparam R input range of tile indexes
 * @param tile_indexes tile indexes, ascending so that the balanced draws keep
 * their order
 * @param node_counts_per_tile one count per element of `tile_indexes`, in its
 * order
 * @param[in,out] node_counts_per_rank node count of each rank
 * @param[in,out] tiled_node_counts_per_rank queue of (tile index, node count)
 * pairs of each rank
 * @param grid_neighborhood tile ownership
 * @param rng_manager random streams
 * @pre `node_counts_per_tile` has one count per tile index (asserted).
 * @ingroup nodes
 */
template <bool balanced, std::ranges::input_range R>
  requires std::convertible_to<std::ranges::range_value_t<R>, tileidx_t>
void aggregate_tile_node_counts(
    R &&tile_indexes, const NodeCountVector &node_counts_per_tile,
    NodeCountVector &node_counts_per_rank,
    RankTileIdxNodeCountPairs &tiled_node_counts_per_rank,
    const GridNeighborhood &grid_neighborhood,
    const RandomManager &rng_manager) {
  auto nc_it = node_counts_per_tile.cbegin();
  for (const tileidx_t tile_index : tile_indexes) {
    assert(nc_it != node_counts_per_tile.cend());
    aggregate_tiled_node_count_by_rank<balanced>(
        node_counts_per_rank, tiled_node_counts_per_rank, tile_index, *nc_it++,
        grid_neighborhood, rng_manager);
  }
  assert(nc_it == node_counts_per_tile.cend());
}

/**
 * @brief Aggregates the node counts of the tiles by owning rank, over the tiles
 * of `tile_set` if given and over all tiles otherwise.
 *
 * @tparam balanced whether the shares among the owners of a tile are balanced
 * @param tile_set target tiles, ascending by tile index, or no value for all
 * tiles
 * @param num_tiles number of tiles of the grid
 * @param node_counts_per_tile one count per target tile, or per tile of the
 * grid without a set, in ascending tile order
 * @param[in,out] node_counts_per_rank node count of each rank
 * @param[in,out] tiled_node_counts_per_rank queue of (tile index, node count)
 * pairs of each rank
 * @param grid_neighborhood tile ownership
 * @param rng_manager random streams
 * @see aggregate_tile_node_counts
 * @ingroup nodes
 */
template <bool balanced>
void aggregate_node_counts_by_rank(
    const std::optional<std::set<tileidx_t>> &tile_set,
    const tileidx_t num_tiles, const NodeCountVector &node_counts_per_tile,
    NodeCountVector &node_counts_per_rank,
    RankTileIdxNodeCountPairs &tiled_node_counts_per_rank,
    const GridNeighborhood &grid_neighborhood,
    const RandomManager &rng_manager) {
  if (tile_set.has_value())
    aggregate_tile_node_counts<balanced>(
        *tile_set, node_counts_per_tile, node_counts_per_rank,
        tiled_node_counts_per_rank, grid_neighborhood, rng_manager);
  else
    aggregate_tile_node_counts<balanced>(
        std::views::iota(tileidx_t{0}, num_tiles), node_counts_per_tile,
        node_counts_per_rank, tiled_node_counts_per_rank, grid_neighborhood,
        rng_manager);
}

/**
 * @brief Checks the arguments of `distribute_node_counts_in_grid` without
 * drawing random numbers.
 *
 * The arguments are validated here, where the grid and its ownership are known
 * (the tile indexes, for example, need `num_tiles_` and the ownership). Only
 * data every rank holds is used, so all ranks throw the same exception, and
 * the check runs before any random number is drawn or any parallel region is
 * opened. It covers the grid-level mode; the mode within a tile is separate.
 *
 * The rules:
 * - the number of nodes is not negative and at most the maximum of
 *   `largenodeidx_t`;
 * - target tiles (`tile_set`) require the squeezed or balanced mode: the free
 *   mode draws a grid position per node over the dimensions of the grid, so it
 *   cannot be restricted to a subset of tiles, while the other two draw over
 *   the bins of the set;
 * - the target tiles are a non-empty set of tile indexes of the grid;
 * - every target tile, or every tile of the grid without a set, is owned by
 *   some rank;
 * - a large distribution (more nodes than the maximum of `nodeidx_t`) is
 *   balanced, over all tiles of a grid in which each rank owns one tile and
 *   each tile has one owner (a bijection), and `ceil(num_nodes / num_tiles_)`,
 *   the largest count a tile gets, does not exceed the maximum of
 *   `nodeidx_t`.
 *
 * @tparam I integral type of the number of nodes
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param num_nodes number of nodes of the population
 * @param tile_set target tiles, or no value for all tiles
 * @param tile_grid tile grid
 * @param grid_neighborhood tile ownership
 * @param mode distribution mode over the grid
 * @throws std::invalid_argument if a rule above is violated
 * @ingroup nodes
 */
template <typename I, Coordinate CoordT>
  requires std::integral<std::remove_cvref_t<I>>
void validate_node_distribution(
    const I num_nodes, const std::optional<std::set<tileidx_t>> &tile_set,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood, const DISTRIBUTION_MODE mode) {
  const auto large_distribution =
      std::numeric_limits<nodeidx_t>::max() < num_nodes;

  if (num_nodes < 0)
    throw std::invalid_argument("Cannot distribute a negative number of nodes");
  if (std::numeric_limits<largenodeidx_t>::max() < num_nodes)
    throw std::invalid_argument(
        "Cannot distribute more than " +
        std::to_string(std::numeric_limits<largenodeidx_t>::max()) + " nodes");
  if (large_distribution && tile_set.has_value())
    throw std::invalid_argument("Distribution of a large number of nodes can "
                                "only be done over all tiles");
  if (large_distribution && !grid_neighborhood.rank_tile_bijection_)
    throw std::invalid_argument("Distribution of a large number of nodes can "
                                "only be done over a bijected grid");
  if (large_distribution && mode != DISTRIBUTION_MODE::BALANCED)
    throw std::invalid_argument(
        "Distribution of a large number of nodes can only be done using "
        "balanced distribution mode");
  if (tile_set.has_value() && mode == DISTRIBUTION_MODE::FREE)
    throw std::invalid_argument("Tile specific distribution of nodes cannot be "
                                "done using free distribution mode");

  if (tile_set.has_value() && (tile_set->empty() || *tile_set->cbegin() < 0 ||
                               tile_grid.num_tiles_ <= *tile_set->crbegin()))
    throw std::invalid_argument("Target tiles must be a non-empty set of "
                                "tile indexes of the grid");

  // Nodes can only be placed in tiles that some rank owns
  if (tile_set.has_value()
          ? !std::ranges::all_of(*tile_set,
                                 [&grid_neighborhood](const tileidx_t tile) {
                                   return grid_neighborhood.tile_has_owner(
                                       tile);
                                 })
          : !grid_neighborhood.all_tiles_owned())
    throw std::invalid_argument(
        "Nodes can only be distributed over tiles owned by some rank");

  // A balanced distribution gives each tile at most ceil(nodes / tiles)
  if (large_distribution &&
      std::cmp_less(std::numeric_limits<nodeidx_t>::max(),
                    num_nodes / tile_grid.num_tiles_ +
                        (num_nodes % tile_grid.num_tiles_ != 0)))
    throw std::invalid_argument(
        "Distribution of a large number of nodes needs more tiles: at most " +
        std::to_string(std::numeric_limits<nodeidx_t>::max()) +
        " nodes per tile");
}

/**
 * @brief First step of generating a population: distributes its nodes over
 * the tiles of the grid and aggregates the counts by owning rank.
 *
 * Validates the arguments (`validate_node_distribution`), draws the node count
 * of every target tile according to `mode` with the random streams that are
 * the same on every rank, so all ranks compute the same result, and shares a
 * tile that several ranks own among its owners. With no node, nothing is drawn
 * and the queues stay empty.
 *
 * In the squeezed and balanced modes the counts are drawn over the target
 * tiles (all tiles without a set), in the free mode over the grid positions.
 * If each rank owns one tile and each tile has one owner and there is no set,
 * the count of a tile is the count of its owner, also when it is 0.
 * Otherwise the aggregation skips tiles and owners with a zero count, and the
 * pairs of a rank are in ascending tile order.
 *
 * The second step is `distribute_node_counts_in_tiles`, once the caller has
 * instantiated the nodes; every first step is completed by exactly one second
 * step (see the group `nodes`).
 *
 * @tparam I integral type of the number of nodes
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param num_nodes number of nodes of the population
 * @param tile_set target tiles, or no value for all tiles; requires the
 * squeezed or balanced mode
 * @param tile_grid tile grid, split
 * @param grid_neighborhood tile ownership, with owners set
 * @param rng_manager random streams
 * @param mode distribution mode over the grid
 * @return a pair of vectors with one entry per MPI process: the number of
 * nodes to instantiate in each rank, and for each rank the queue of
 * (tile index, node count) pairs of the tiles it owns that hold nodes
 * (with nodes, in a bijected grid without a set, its tile also with
 * count 0; empty for a population without nodes)
 * @throws std::invalid_argument as `validate_node_distribution`
 * @pre The grid is split, the owners are set and the random manager is
 * initialized (asserted); `mode` is valid (asserted; `get_distribution_mode`
 * validates it).
 * @ingroup nodes
 */
template <typename I, Coordinate CoordT>
  requires std::integral<std::remove_cvref_t<I>>
std::pair<NodeCountVector, RankTileIdxNodeCountPairs>
distribute_node_counts_in_grid(
    const I num_nodes, const std::optional<std::set<tileidx_t>> &tile_set,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood, const RandomManager &rng_manager,
    const DISTRIBUTION_MODE mode) {
  assert(tile_grid.has_split_ && grid_neighborhood.has_owners_ &&
         rng_manager.is_initialized());

  validate_node_distribution(num_nodes, tile_set, tile_grid, grid_neighborhood,
                             mode);

  const auto large_distribution =
      std::numeric_limits<nodeidx_t>::max() < num_nodes;

  assert(0 < grid_neighborhood.num_processes_);
  const auto num_ranks =
      static_cast<std::size_t>(grid_neighborhood.num_processes_);
  NodeCountVector node_counts_per_rank(num_ranks, 0);
  RankTileIdxNodeCountPairs tiled_node_counts_per_rank(num_ranks);

  if (num_nodes == 0)
    return std::make_pair(std::move(node_counts_per_rank),
                          std::move(tiled_node_counts_per_rank));

#pragma omp parallel default(none)                                             \
    shared(tile_set, tile_grid, grid_neighborhood, rng_manager,                \
               node_counts_per_rank, tiled_node_counts_per_rank)               \
    firstprivate(num_nodes, large_distribution, mode)
#pragma omp master
#pragma omp taskgroup
  {
    NodeCountVector node_counts_per_tile;

    switch (mode) {
    case DISTRIBUTION_MODE::FREE: {
      assert(!large_distribution);
      node_counts_per_tile =
          uniform_distribute_node_counts<nodeidx_t, GridPosition<CoordT>, true>(
              static_cast<nodeidx_t>(num_nodes), tile_grid.num_tiles_,
              tile_grid.dimensions_, rng_manager);

      break;
    }

    case DISTRIBUTION_MODE::SQUEEZED: {
      assert(!large_distribution);
      node_counts_per_tile =
          uniform_distribute_node_counts<nodeidx_t, false, true>(
              static_cast<nodeidx_t>(num_nodes),
              tile_set.has_value() ? static_cast<tileidx_t>(tile_set->size())
                                   : tile_grid.num_tiles_,
              rng_manager);

      break;
    }

    case DISTRIBUTION_MODE::BALANCED: {
      if (large_distribution)
        node_counts_per_tile =
            uniform_distribute_node_counts<largenodeidx_t, true, true>(
                num_nodes, tile_grid.num_tiles_, rng_manager);
      else
        node_counts_per_tile =
            uniform_distribute_node_counts<nodeidx_t, true, true>(
                static_cast<nodeidx_t>(num_nodes),
                tile_set.has_value() ? static_cast<tileidx_t>(tile_set->size())
                                     : tile_grid.num_tiles_,
                rng_manager);

      break;
    }

    default:
      assert(false && "Invalid distribution mode");
      break;
    }

    assert(tile_set.has_value()
               ? node_counts_per_tile.size() == tile_set->size()
               : std::cmp_equal(node_counts_per_tile.size(),
                                tile_grid.num_tiles_));

    if (grid_neighborhood.rank_tile_bijection_ && !tile_set.has_value()) {
      for (vp_t rank = 0; rank < grid_neighborhood.num_processes_; ++rank) {
        const auto rank_idx = static_cast<std::size_t>(rank);
        const auto owned_tile =
            *grid_neighborhood.rank_tiles_ownership_map_[rank_idx].cbegin();
        assert(0 <= owned_tile);
        const auto tile_counts =
            node_counts_per_tile[static_cast<std::size_t>(owned_tile)];
        node_counts_per_rank[rank_idx] = tile_counts;
        tiled_node_counts_per_rank[rank_idx].emplace_front(owned_tile,
                                                           tile_counts);
      }
    } else {
      dispatch_bools(
          [&]<bool balanced>() {
            aggregate_node_counts_by_rank<balanced>(
                tile_set, tile_grid.num_tiles_, node_counts_per_tile,
                node_counts_per_rank, tiled_node_counts_per_rank,
                grid_neighborhood, rng_manager);
          },
          mode == DISTRIBUTION_MODE::BALANCED);
    }
  }

  return std::make_pair(std::move(node_counts_per_rank),
                        std::move(tiled_node_counts_per_rank));
}

/**
 * @brief Generates the nodes of the given jobs.
 *
 * Every job reseeds the RNG of the thread from the tile and leaf indexes (and
 * the rank-paired seed of the random manager), draws the positions in the leaf
 * and appends them as a new sequence to the leaf's collection. The output does
 * not depend on how the jobs are grouped into tasks.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param jobs jobs to run; their leaves and collections are distinct from
 * those of the jobs of other concurrent calls
 * @param rng_manager random streams
 * @see LeafCreationJob
 * @ingroup nodes
 */
template <Coordinate CoordT>
void generate_leaf_jobs(const std::span<const LeafCreationJob<CoordT>> &jobs,
                        const RandomManager &rng_manager) {
  for (const auto &job : jobs) {
    assert(0 <= job.tile_index_ && 0 <= job.leaf_->index_);
    job.leaf_nodes_->emplace_back(job.leaf_->generate_coords_in_tile(
        job.first_index_, job.node_count_,
        *rng_manager.reseed_rank_paired_rng(
            static_cast<rng_seed_t>(job.tile_index_),
            static_cast<rng_seed_t>(job.leaf_->index_))));
  }
}

/**
 * @brief Generates the jobs from `first_job` to the end of `jobs` in a new
 * OpenMP task.
 *
 * The task works on a view of the jobs, so `jobs` must not reallocate while it
 * runs.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param jobs jobs of the tiles
 * @param first_job index of the first job of the chunk
 * @param rng_manager random streams
 * @pre `first_job` is a valid index of `jobs` (asserted).
 * @see generate_leaf_jobs
 * @ingroup nodes
 */
template <Coordinate CoordT>
inline void
spawn_leaf_job_chunk(const std::vector<LeafCreationJob<CoordT>> &jobs,
                     const nodeidx_t first_job,
                     const RandomManager &rng_manager) {
  assert(0 <= first_job && std::cmp_less(first_job, jobs.size()));
  const std::span<const LeafCreationJob<CoordT>> chunk(
      jobs.data() + first_job,
      jobs.size() - static_cast<std::size_t>(first_job));
#pragma omp task default(none) shared(rng_manager) firstprivate(chunk)
  generate_leaf_jobs(chunk, rng_manager);
}

/**
 * @brief Distributes the node sequence of each local tile over its leaves and
 * generates the positions, for one distribution mode.
 *
 * Each tile of `node_seq_per_tile` gives its leaves their node counts, drawn
 * from the thread-specific and rank-specific random streams; the node indexes
 * of the tile's sequence are then assigned to the leaves in leaf order. The
 * leaves with nodes become jobs (`LeafCreationJob`), grouped into chunk tasks
 * of similar node count, since one task per leaf costs more than the
 * generation itself when leaves hold few nodes. Each chunk is spawned as soon
 * as it is complete, so the generation overlaps with the node count
 * distribution of the following tiles.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam use_branches whether each node draws one child per split level, with
 * the fan-out of that level, which together name its leaf (free
 * mode); otherwise the counts are drawn over the leaves directly
 * @tparam balanced whether the counts of the leaves are balanced; used when
 * `use_branches` is `false`
 * @param[in,out] grid_node_col nodes of the grid; the new sequences are
 * appended to the collections of the leaves
 * @param node_seq_per_tile node sequence of each local tile, non-empty
 * @param tile_grid tile grid, split
 * @param rng_manager random streams
 * @pre Every sequence starts at a non-negative index and is not empty, and the
 * leaf collections of its tile exist (asserted). The tiles have the shape of
 * the grid, so they share the split fan-outs.
 * @note No exception is thrown here, as it runs in a parallel region.
 * @ingroup nodes
 */
template <Coordinate CoordT, bool use_branches, bool balanced>
void distribute_node_counts_in_tiles(
    GridNodeCollection<CoordT> &grid_node_col,
    const TileIdxNodeSequenceMap &node_seq_per_tile,
    const TileGrid<CoordT> &tile_grid, const RandomManager &rng_manager) {
  // Every tile of a grid has the grid's shape, so the split radices are the
  // same for all tiles.
  std::vector<split_t> possible_branches;
  if constexpr (use_branches)
    if (!node_seq_per_tile.empty())
      possible_branches =
          tile_grid
              .positions_[static_cast<std::size_t>(
                  node_seq_per_tile.cbegin()->first)]
              .tile_.get_possible_sub_tile_branches(tile_grid.splits_);

#pragma omp parallel default(none)                                             \
    shared(node_seq_per_tile, grid_node_col, tile_grid, rng_manager,           \
               possible_branches)
#pragma omp master
  {
    // One job per non-empty leaf; jobs is reserved for every leaf, so it
    // never reallocates while running chunks read their jobs.
    nodeidx_t total_nodes = 0;
    nodeidx_t total_leaves = 0;
    for (const auto &[tile_index, node_sequence] : node_seq_per_tile) {
      const auto tile_leaves = (grid_node_col.cbegin() + tile_index)->size();
      assert(node_sequence.second <=
                 std::numeric_limits<nodeidx_t>::max() - total_nodes &&
             std::cmp_less_equal(tile_leaves,
                                 std::numeric_limits<nodeidx_t>::max() -
                                     total_leaves));
      total_nodes += node_sequence.second;
      total_leaves += static_cast<nodeidx_t>(tile_leaves);
    }
    const auto target = chunk_target(total_nodes, get_num_chunks());

    std::vector<LeafCreationJob<CoordT>> jobs;
    jobs.reserve(static_cast<std::size_t>(total_leaves));
    nodeidx_t chunk_first = 0;
    nodeidx_t chunk_nodes = 0;

#pragma omp taskgroup
    {
      for (const auto &[tile_index, node_sequence] : node_seq_per_tile) {
        assert(0 <= node_sequence.first && 0 < node_sequence.second);

        const auto tile_nc_it = grid_node_col.begin() + tile_index;
        const auto tile_pos_it = tile_grid.positions_.cbegin() + tile_index;
        assert(tile_nc_it != grid_node_col.end() && !tile_nc_it->empty() &&
               tile_pos_it != tile_grid.positions_.cend() &&
               tile_nc_it->size() == tile_pos_it->tile_.leaf_tiles_.size());
        assert(!use_branches ||
               possible_branches ==
                   tile_pos_it->tile_.get_possible_sub_tile_branches(
                       tile_grid.splits_));

        NodeCountVector node_count_per_sub_tile;

        if constexpr (use_branches) {
          node_count_per_sub_tile =
              uniform_distribute_node_counts<nodeidx_t, std::vector<split_t>,
                                             false>(
                  node_sequence.second,
                  static_cast<tileidx_t>(tile_nc_it->size()), possible_branches,
                  rng_manager);
        } else {
          node_count_per_sub_tile =
              uniform_distribute_node_counts<nodeidx_t, balanced, false>(
                  node_sequence.second,
                  static_cast<tileidx_t>(tile_nc_it->size()), rng_manager);
        }

        assert(node_count_per_sub_tile.size() == tile_nc_it->size());

        auto st_nc_it = tile_nc_it->begin();
        nodeidx_t st_node_index = node_sequence.first;
        auto leaf_it = tile_pos_it->tile_.leaf_tiles_.cbegin();
        for (const auto &node_count : node_count_per_sub_tile) {
          if (0 < node_count) {
            jobs.emplace_back(&*st_nc_it, *leaf_it, st_node_index, node_count,
                              tile_index);
            st_node_index += node_count;

            chunk_nodes += node_count;
            if (target <= chunk_nodes) {
              spawn_leaf_job_chunk(jobs, chunk_first, rng_manager);
              chunk_first = static_cast<nodeidx_t>(jobs.size());
              chunk_nodes = 0;
            }
          }

          ++leaf_it;
          ++st_nc_it;
        }
        assert((st_node_index - node_sequence.first) == node_sequence.second);
      }

      if (std::cmp_less(chunk_first, jobs.size()))
        spawn_leaf_job_chunk(jobs, chunk_first, rng_manager);
    }
  }
}

/**
 * @brief Second step of generating a population: places the instantiated
 * nodes in the leaves of the local tiles and generates their positions.
 *
 * Distributes the node sequence of each local tile over its leaves according
 * to `mode` (see `DISTRIBUTION_MODE`, at the tile level) and generates the
 * positions, as `distribute_node_counts_in_tiles` of the mode. Afterwards the
 * rank-paired seed of the local rank is advanced, so the streams of the next
 * population differ.
 *
 * The first step is `distribute_node_counts_in_grid`; every first step is
 * completed by exactly one second step (see the group `nodes`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] grid_node_col nodes of the grid, not empty; the new sequences
 * are appended to the collections of the leaves
 * @param node_seq_per_tile node sequence of each local tile
 * @param tile_grid tile grid, split
 * @param rng_manager random streams, initialized
 * @param mode distribution mode within a tile
 * @throws std::invalid_argument if `node_seq_per_tile` is empty
 * @pre The grid is split, `grid_node_col` is not empty and the random manager
 * is initialized (asserted); `mode` is valid (asserted;
 * `get_distribution_mode` validates it).
 * @ingroup nodes
 */
template <Coordinate CoordT>
void distribute_node_counts_in_tiles(
    GridNodeCollection<CoordT> &grid_node_col,
    const TileIdxNodeSequenceMap &node_seq_per_tile,
    const TileGrid<CoordT> &tile_grid, const RandomManager &rng_manager,
    const DISTRIBUTION_MODE mode) {
  assert(tile_grid.has_split_ && !grid_node_col.empty() &&
         rng_manager.is_initialized());

  if (node_seq_per_tile.empty())
    throw std::invalid_argument(
        "Cannot generate nodes with empty node sequences");

  switch (mode) {
  case DISTRIBUTION_MODE::FREE: {
    distribute_node_counts_in_tiles<CoordT, true, false>(
        grid_node_col, node_seq_per_tile, tile_grid, rng_manager);

    break;
  }

  case DISTRIBUTION_MODE::SQUEEZED: {
    distribute_node_counts_in_tiles<CoordT, false, false>(
        grid_node_col, node_seq_per_tile, tile_grid, rng_manager);

    break;
  }

  case DISTRIBUTION_MODE::BALANCED: {
    distribute_node_counts_in_tiles<CoordT, false, true>(
        grid_node_col, node_seq_per_tile, tile_grid, rng_manager);

    break;
  }

  default:
    assert(false && "Invalid distribution mode");
    break;
  }

  rng_manager.update_rank_paired_seed(
      static_cast<vp_t>(rng_manager.local_rank_));
}
} // namespace sapi

#endif
