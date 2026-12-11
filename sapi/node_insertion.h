/*
 *  node_insertion.h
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

#ifndef NODE_INSERTION_H
#define NODE_INSERTION_H

/**
 * @file node_insertion.h
 * @brief Insertion of given node positions into the tiles and leaves of the
 * grid.
 *
 * The insertion counterpart of `node_creation.h`, in the two-step protocol of
 * the group `nodes`: every first step is completed by exactly one second step,
 * also when it places no position.
 * - The first step, `insert_node_positions_in_grid`, assigns each position to
 *   the tile that contains it (`recursive_bounds_test`, through the tree of
 *   bounding boxes of the grid), shares the positions of a tile among its
 *   owning ranks and returns the node counts per rank and the positions of the
 *   local tiles (`aggregate_tiled_node_count_by_rank`,
 *   `aggregate_local_node_positions`). Positions that lie in no tile owned by
 *   some rank are never an error here: they are left in the input as
 *   leftovers, which the caller handles.
 * - The second step, `insert_node_positions_in_tiles`, takes the node
 *   sequences the caller instantiated, and stores the positions of each local
 *   tile in its leaves (`recursive_sub_tile_test`,
 *   `insert_node_positions_in_leafs`), numbering the nodes along the sequence.
 *
 * The node terms are defined in `node_containers.h`.
 *
 * @ingroup nodes
 */

#include <cassert>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "grid_neighborhood.h"
#include "node_containers.h"
#include "node_distribution.h"
#include "sapi_forward_declarations.h"
#include "tile.h"

namespace sapi {
/**
 * @brief Finds the tile that contains a position, by descending the tree of
 * bounding boxes, and records the position for that tile.
 *
 * A position outside the box is rejected. Inside an inner box the inner boxes
 * are tried in order until one inserts the position. In a leaf box, which
 * belongs to one tile, the position is appended to the coordinates of that
 * tile if the tile has an owner and contains the position.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position
 * @param[in,out] tile_coord_map positions by tile index; receives `coord`
 * @param bounding_box box to descend, usually the root box of the grid
 * @param tile_grid tile grid
 * @param grid_neighborhood tile ownership
 * @return whether the position was inserted; `false` if it lies in no tile
 * that some rank owns
 * @pre The tile index of a leaf box is a tile of the grid (asserted).
 * @ingroup nodes
 */
template <Coordinate CoordT>
bool recursive_bounds_test(const CoordT &coord,
                           TiledCoordMap<CoordT> &tile_coord_map,
                           const BoundingBox<CoordT> &bounding_box,
                           const TileGrid<CoordT> &tile_grid,
                           const GridNeighborhood &grid_neighborhood) {
  if (!bounding_box.coord_in_box(coord))
    return false;

  bool inserted = false;
  if (bounding_box.inner_boxes_.empty()) {
    assert(0 <= bounding_box.tile_index_ &&
           bounding_box.tile_index_ < tile_grid.num_tiles_);
    if (grid_neighborhood.tile_has_owner(bounding_box.tile_index_) &&
        tile_grid.positions_[static_cast<std::size_t>(bounding_box.tile_index_)]
            .tile_.coord_in_tile(coord)) {
      tile_coord_map[bounding_box.tile_index_].emplace_back(coord);
      inserted = true;
    }
  } else {
    for (const auto &bb : bounding_box.inner_boxes_) {
      inserted |= recursive_bounds_test(coord, tile_coord_map, bb, tile_grid,
                                        grid_neighborhood);
      if (inserted)
        break;
    }
  }

  return inserted;
}

/**
 * @brief Moves the share of the local rank out of the positions of a tile.
 *
 * Stores the `copy_count` positions of `coords` that follow the first
 * `skip_count` ones as the positions of the tile in `tiled_coord_map`, and
 * empties `coords`. A share that is all of `coords` is swapped in without
 * copying. It is called once per tile and only for tiles of the local rank.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] coords positions of the tile; empty on return
 * @param[in,out] tiled_coord_map positions of the local tiles; receives the
 * share under `tile_index`
 * @param tile_index index of the tile
 * @param copy_count number of positions of the share, positive
 * @param skip_count number of positions of `coords` that precede the share
 * @pre `0 < copy_count`, `0 <= skip_count` and the share lies within `coords`
 * (asserted).
 * @ingroup nodes
 */
template <Coordinate CoordT>
inline void aggregate_local_node_positions(
    std::deque<CoordT> &coords, TiledCoordMap<CoordT> &tiled_coord_map,
    const tileidx_t tile_index, const nodeidx_t copy_count,
    const nodeidx_t skip_count) {
  assert(0 < copy_count && 0 <= skip_count &&
         std::cmp_less_equal(skip_count + copy_count, coords.size()));

  if (0 == skip_count && std::cmp_equal(copy_count, coords.size())) {
    tiled_coord_map[tile_index].swap(coords);
    return;
  }

  const auto copy_begin = coords.cbegin() + skip_count;
  tiled_coord_map[tile_index].assign(copy_begin, copy_begin + copy_count);
  coords.clear();
}

/**
 * @brief Shares the inserted positions of each tile among the ranks that own
 * the tile, and keeps those of the local rank.
 *
 * The positions of a tile are divided among its owners in ascending rank
 * order, in consecutive runs, with balanced counts drawn with the random
 * streams that are the same on every rank. Each rank sees the same positions,
 * so all ranks agree on the division. The counts are added to
 * `node_counts_per_rank` and, with the tile index, appended to the queue of the
 * owner in `tiled_node_counts_per_rank`; an owner with a zero count is
 * skipped. The run of the local rank is moved to `local_tiled_coord_map`, and
 * the positions of each tile of `global_tiled_coord_map` are emptied.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] global_tiled_coord_map positions of all tiles that have any;
 * emptied
 * @param[in,out] local_tiled_coord_map receives the positions of the local
 * rank by tile index
 * @param[in,out] node_counts_per_rank node count of each rank, one entry per
 * MPI process
 * @param[in,out] tiled_node_counts_per_rank queue of (tile index, node count)
 * pairs of each rank, one entry per MPI process
 * @param grid_neighborhood tile ownership
 * @param rng_manager random streams
 * @pre Every tile of `global_tiled_coord_map` has positions and an owner
 * (asserted).
 * @see aggregate_tiled_node_count_by_rank (overload for the generation of
 * nodes in `node_creation.h`)
 * @ingroup nodes
 */
template <Coordinate CoordT>
void aggregate_tiled_node_count_by_rank(
    TiledCoordMap<CoordT> &global_tiled_coord_map,
    TiledCoordMap<CoordT> &local_tiled_coord_map,
    NodeCountVector &node_counts_per_rank,
    RankTileIdxNodeCountPairs &tiled_node_counts_per_rank,
    const GridNeighborhood &grid_neighborhood,
    const RandomManager &rng_manager) {
  assert(std::cmp_equal(node_counts_per_rank.size(),
                        grid_neighborhood.num_processes_) &&
         std::cmp_equal(tiled_node_counts_per_rank.size(),
                        grid_neighborhood.num_processes_));

  if (global_tiled_coord_map.empty())
    return;

  for (auto &[tile_index, coords] : global_tiled_coord_map) {
    assert(!coords.empty() &&
           coords.size() < std::numeric_limits<nodeidx_t>::max());

    const auto tile_owners =
        grid_neighborhood.tile_ranks_ownership_map_.cbegin() + tile_index;
    assert(tile_owners != grid_neighborhood.tile_ranks_ownership_map_.end() &&
           !tile_owners->empty() &&
           tile_owners->size() < std::numeric_limits<tileidx_t>::max());

    const auto node_counts_per_owning_rank =
        uniform_distribute_node_counts<nodeidx_t, true, true>(
            static_cast<nodeidx_t>(coords.size()),
            static_cast<tileidx_t>(tile_owners->size()), rng_manager);

    nodeidx_t coord_skip = 0;
    auto nc_it = node_counts_per_owning_rank.cbegin();
    for (const auto &owner_rank : *tile_owners) {
      const auto count = *nc_it++;
      if (count == 0)
        continue;
      assert(0 <= owner_rank);
      const auto rank_idx = static_cast<std::size_t>(owner_rank);
      node_counts_per_rank[rank_idx] += count;
      tiled_node_counts_per_rank[rank_idx].emplace_back(tile_index, count);

      if (owner_rank != grid_neighborhood.local_rank_)
        coord_skip += count;
      else
        // As tile_owners is a set
        // this is guaranteed to happen only once per tile
        aggregate_local_node_positions(coords, local_tiled_coord_map,
                                       tile_index, count, coord_skip);
    }

    coords.clear();
  }
}

/**
 * @brief First step of inserting a population: assigns the given positions to
 * their tiles and shares them among the owning ranks.
 *
 * Every rank tests every position against the whole grid, so with the same
 * positions on every rank the node counts and the leftovers are identical on
 * all ranks. A position that lies in no tile owned by some rank is not an
 * error: it stays in `coords`, in its original order, as a leftover, and the
 * caller decides what to do with it. The positions that were placed are
 * removed from `coords`. With no position, the counts are zero and the queues
 * are empty.
 *
 * The second step is `insert_node_positions_in_tiles`, once the caller has
 * instantiated the nodes; every first step is completed by exactly one second
 * step, also when no position was placed or none was given (see the group
 * `nodes`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] coords positions to insert; the leftovers on return
 * @param tile_grid tile grid, split
 * @param grid_neighborhood tile ownership, with owners set
 * @param rng_manager random streams, initialized
 * @return a tuple of the number of nodes to instantiate in each rank (one
 * entry per MPI process), the queue of (tile index, node count) pairs
 * of the tiles of each rank, and the positions of the local rank,
 * grouped by the locally owned tiles that hold any
 * @pre The grid is split, the owners are set and the random manager is
 * initialized (asserted).
 * @see aggregate_tiled_node_count_by_rank
 * @ingroup nodes
 */
template <Coordinate CoordT>
std::tuple<NodeCountVector,           // rank node counts
           RankTileIdxNodeCountPairs, // rank tiled node counts
           TiledCoordMap<CoordT>      // sorted coords by locally owned tiles
           >
insert_node_positions_in_grid(std::deque<CoordT> &coords,
                              const TileGrid<CoordT> &tile_grid,
                              const GridNeighborhood &grid_neighborhood,
                              const RandomManager &rng_manager) {
  assert(tile_grid.has_split_ && grid_neighborhood.has_owners_ &&
         rng_manager.is_initialized());

  std::deque<CoordT> leftovers;
  assert(0 < grid_neighborhood.num_processes_);
  const auto num_ranks =
      static_cast<std::size_t>(grid_neighborhood.num_processes_);
  NodeCountVector node_counts_per_rank(num_ranks, 0);
  RankTileIdxNodeCountPairs tiled_node_counts_per_rank(num_ranks);
  TiledCoordMap<CoordT> local_tiled_coords;

  if (coords.empty())
    return std::make_tuple(std::move(node_counts_per_rank),
                           std::move(tiled_node_counts_per_rank),
                           std::move(local_tiled_coords));

  TiledCoordMap<CoordT> global_tiled_coords;
  while (!coords.empty()) {
    if (!recursive_bounds_test(coords.front(), global_tiled_coords,
                               tile_grid.bounding_box_, tile_grid,
                               grid_neighborhood)) {
      leftovers.emplace_back(coords.front());
    }
    coords.pop_front();
  }

  aggregate_tiled_node_count_by_rank(
      global_tiled_coords, local_tiled_coords, node_counts_per_rank,
      tiled_node_counts_per_rank, grid_neighborhood, rng_manager);

  coords.swap(leftovers);

  return std::make_tuple(std::move(node_counts_per_rank),
                         std::move(tiled_node_counts_per_rank),
                         std::move(local_tiled_coords));
}

/**
 * @brief Finds the leaf of a tile that contains a position, by descending the
 * sub-tiles, and records the position for that leaf.
 *
 * Descends into the first sub-tile that contains the position. If none does
 * (for example, through rounding at an edge shared by two sub-tiles), it
 * descends into the sub-tile nearest to the position (the squared distance to
 * its surface; the first one on a tie). At a tile without sub-tiles, a leaf,
 * the position is appended under the index of the leaf.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position
 * @param[in,out] sub_tile_coord_map positions by leaf index; receives `coord`
 * @param tile tile to descend, which contains `coord`
 * @pre `tile` contains `coord`: the check of a root tile is done by
 * `recursive_bounds_test`, that of a sub-tile by the previous recursion step.
 * @ingroup nodes
 */
template <Coordinate CoordT>
void recursive_sub_tile_test(const CoordT &coord,
                             TiledCoordMap<CoordT> &sub_tile_coord_map,
                             const Tile<CoordT> &tile) {
  if (tile.sub_tiles_.empty()) {
    sub_tile_coord_map[tile.index_].emplace_back(coord);
  } else {
    const Tile<CoordT> *sub_tile = nullptr;
    for (const auto &st : tile.sub_tiles_) {
      if (st.coord_in_tile(coord)) {
        sub_tile = &st;
        break;
      }
    }

    if (sub_tile != nullptr)
      recursive_sub_tile_test(coord, sub_tile_coord_map, *sub_tile);
    else {
      space_t min_distance = std::numeric_limits<space_t>::max();
      for (const auto &st : tile.sub_tiles_) {
        const auto distance =
            distance2(coord, st.project_point_to_surface(coord));

        if (std::isless(distance, min_distance)) {
          min_distance = distance;
          sub_tile = &st;
        }
      }

      assert(sub_tile != nullptr);
      recursive_sub_tile_test(coord, sub_tile_coord_map, *sub_tile);
    }
  }
}

/**
 * @brief Stores the positions of a tile in its leaves and numbers the nodes.
 *
 * Assigns each position to its leaf (`recursive_sub_tile_test`). The nodes are
 * then numbered along the node sequence of the tile, from its first index: the
 * positions of one leaf are consecutive and form one new sequence, appended to
 * the collection of the leaf (one sequence per population); the leaves
 * follow each other in the iteration order of the map of leaf indexes, not by
 * leaf index. The positions of `coords` are consumed.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] coords positions of the tile, not empty; empty on return
 * @param[in,out] leaf_node_col leaf collections of the tile, indexed by leaf
 * index
 * @param tile_position position of the tile in the grid, holding its root tile
 * @param node_sequence node sequence of the tile, as long as `coords`
 * @pre `coords` is not empty and `node_sequence` has the length of `coords`
 * (asserted).
 * @ingroup nodes
 */
template <Coordinate CoordT>
void insert_node_positions_in_leafs(std::deque<CoordT> &coords,
                                    LeafNodeCollection<CoordT> &leaf_node_col,
                                    const TilePosition<CoordT> &tile_position,
                                    const NodeSequence &node_sequence) {
  assert(!coords.empty());

  TiledCoordMap<CoordT> sub_tile_coord_map;
  for (const auto &coord : coords)
    recursive_sub_tile_test(coord, sub_tile_coord_map, tile_position.tile_);

  coords.clear();
  assert(!sub_tile_coord_map.empty());

  nodeidx_t st_node_index = node_sequence.first;
  for (auto &[st_index, st_coords] : sub_tile_coord_map) {
    assert(!st_coords.empty() &&
           st_coords.size() < std::numeric_limits<nodeidx_t>::max());

    const auto indexed_coord_col = leaf_node_col.begin() + st_index;
    assert(indexed_coord_col != leaf_node_col.end());

    auto &coord_vec = indexed_coord_col->emplace_back();
    coord_vec.reserve(st_coords.size());

    for (const auto &coord : st_coords)
      coord_vec.emplace_back(st_node_index++, coord);
    st_coords.clear();
  }
  assert((st_node_index - node_sequence.first) == node_sequence.second);
}

/**
 * @brief Second step of inserting a population: stores the positions of each
 * local tile in its leaves.
 *
 * Each tile reads and empties only its own positions, fills only its own leaf
 * collections and takes its node indexes from its own node sequence, so the
 * tiles are independent OpenMP tasks. Afterwards `tiled_coord_map` is cleared.
 * The first step is `insert_node_positions_in_grid`; the manager does not call
 * this function for a rank without a node sequence, which then holds no
 * positions (see the group `nodes`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tiled_coord_map positions of the local tiles, as returned by
 * the first step; cleared
 * @param[in,out] grid_node_col nodes of the grid, not empty; receives the new
 * sequences in the collections of the leaves
 * @param node_seq_per_tile node sequence of each local tile; its length
 * equals the number of positions of the tile
 * @param tile_grid tile grid, split
 * @throws std::invalid_argument if `node_seq_per_tile` is empty or its size
 * differs from that of `tiled_coord_map`
 * @pre The tiles of the sequences are those of `tiled_coord_map`, and the
 * lengths match (asserted).
 * @ingroup nodes
 */
template <Coordinate CoordT>
void insert_node_positions_in_tiles(
    TiledCoordMap<CoordT> &tiled_coord_map,
    GridNodeCollection<CoordT> &grid_node_col,
    const TileIdxNodeSequenceMap &node_seq_per_tile,
    const TileGrid<CoordT> &tile_grid) {
  assert(tile_grid.has_split_ && !grid_node_col.empty());

  if (node_seq_per_tile.empty())
    throw std::invalid_argument(
        "Cannot generate nodes with empty node sequences");
  if (node_seq_per_tile.size() != tiled_coord_map.size())
    throw std::invalid_argument(
        "Tiled node sequence mismatch with tiled coord map");

#pragma omp parallel default(none)                                             \
    shared(tiled_coord_map, grid_node_col, node_seq_per_tile, tile_grid)
#pragma omp master
#pragma omp taskgroup
  for (const auto &[tile_index, node_sequence] : node_seq_per_tile) {
    const auto tcm_it = tiled_coord_map.find(tile_index);
    const auto tnc_it = grid_node_col.begin() + tile_index;
    assert(tcm_it != tiled_coord_map.end() && tnc_it != grid_node_col.end() &&
           0 <= node_sequence.first && 0 < node_sequence.second &&
           std::cmp_equal(tcm_it->second.size(), node_sequence.second));

#pragma omp task default(none) shared(tile_grid)                               \
    firstprivate(tcm_it, tnc_it, tile_index, node_sequence)
    insert_node_positions_in_leafs(
        tcm_it->second, *tnc_it,
        tile_grid.positions_[static_cast<std::size_t>(tile_index)],
        node_sequence);
  }

  tiled_coord_map.clear();
}
} // namespace sapi

#endif
