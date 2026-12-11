/*
 *  node_containers_init.h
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

#ifndef NODE_CONTAINERS_INIT_H
#define NODE_CONTAINERS_INIT_H

/**
 * @file node_containers_init.h
 * @brief Splitting of the grid tiles and sizing of the grid's node
 * collection, the first steps before nodes are placed.
 *
 * `split_tiles_in_grid` splits the tiles the local rank owns or neighbors into
 * leaves, and `initialize_local_grid_node_collection` then makes room for the
 * nodes of the owned tiles. The node terms (leaf collection, grid node
 * collection) are defined in `node_containers.h`; the terms split level,
 * leaf and leaf index in `tile_geometry.h`.
 *
 * @ingroup nodes
 */

#include <cassert>
#include <cstddef>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include "enum_store.h"
#include "node_containers.h"
#include "sapi_forward_declarations.h"
#include "tile.h"
#include "tile_grid.h"

namespace sapi {
/**
 * @brief Splits a tile in an OpenMP task.
 *
 * The task is spawned in the enclosing parallel region and has to finish
 * before the tile is used: the caller waits for it with a taskgroup (outside a
 * parallel region the split runs at once).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tile tile to split; each tile must be split by one task only
 * @param num_splits number of split levels
 * @param generate_total_leaves_vector whether the tile fills its flat list of
 * leaves (see `Tile::split`)
 * @see Tile::split
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
inline void wrapped_split_tile(Tile<CoordT> &tile, const split_t num_splits,
                               const bool generate_total_leaves_vector) {
#pragma omp task default(none) shared(tile)                                    \
    firstprivate(num_splits, generate_total_leaves_vector)
  tile.split(num_splits, generate_total_leaves_vector);
}

/**
 * @brief Splits the tile of a grid position in an OpenMP task.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] position grid position whose tile is split
 * @param num_splits number of split levels
 * @param generate_total_leaves_vector whether the tile fills its flat list of
 * leaves
 * @see wrapped_split_tile
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
void wrapped_split_position(TilePosition<CoordT> &position,
                            const split_t num_splits,
                            const bool generate_total_leaves_vector) {
  wrapped_split_tile(position.tile_, num_splits, generate_total_leaves_vector);
}

/**
 * @brief Splits the tiles of the grid that the local rank needs.
 *
 * The local rank splits the tiles it owns, with the flat list of leaves that
 * holds their nodes, and the tiles in the wrapped neighborhood of an owned
 * tile (`TilePosition::wrapped_tile_neighborhood_`) without that list, since
 * mask queries need their sub-tile trees. The other tiles are not split. Each
 * position gets its role (`SPLIT_ROLE`) before any task is spawned, so a tile
 * that neighbors several owned tiles is split by exactly one task; the tasks
 * run in parallel and have finished when the function returns. It then sets
 * `has_split_` and `splits_` of the grid.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tile_grid grid whose tiles are split
 * @param locally_owned_tiles indexes of the tiles the local rank owns, in
 * range for the grid (checked when the ownership was set)
 * @param num_splits number of split levels, the same for every tile
 * @pre The grid has positions and is not split yet (asserted).
 * @see initialize_local_grid_node_collection
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
void split_tiles_in_grid(TileGrid<CoordT> &tile_grid,
                         const std::set<tileidx_t> &locally_owned_tiles,
                         const split_t num_splits) {
  static_assert(std::is_unsigned_v<split_t>);
  assert(!tile_grid.positions_.empty() && !tile_grid.has_split_);

  // Assign every position its role before spawning tasks (see SPLIT_ROLE).
  std::vector<SPLIT_ROLE> split_roles(tile_grid.positions_.size(),
                                      SPLIT_ROLE::NONE);
  for (const auto &owned_tile : locally_owned_tiles) {
    assert(0 <= owned_tile);
    split_roles.at(static_cast<std::size_t>(owned_tile)) = SPLIT_ROLE::OWNED;
  }
  for (const auto &owned_tile : locally_owned_tiles)
    for (const auto &neighbor_index :
         tile_grid.positions_.at(static_cast<std::size_t>(owned_tile))
             .wrapped_tile_neighborhood_) {
      assert(0 <= neighbor_index);
      auto &role = split_roles.at(static_cast<std::size_t>(neighbor_index));
      if (role == SPLIT_ROLE::NONE)
        role = SPLIT_ROLE::NEIGHBOR;
    }

#pragma omp parallel default(none) shared(tile_grid, split_roles)              \
    firstprivate(num_splits)
#pragma omp master
#pragma omp taskgroup
  for (std::size_t index = 0; index < split_roles.size(); ++index)
    if (split_roles[index] != SPLIT_ROLE::NONE)
      wrapped_split_position(tile_grid.positions_[index], num_splits,
                             split_roles[index] == SPLIT_ROLE::OWNED);

  tile_grid.has_split_ = true;
  tile_grid.splits_ = num_splits;
}

/**
 * @brief Sizes the node collection of the grid for the tiles the local rank
 * owns.
 *
 * The collection gets one entry per tile of the grid, and the entry of each
 * owned tile gets one slot per leaf, the leaf count of the first owned tile
 * (every tile of a grid has the grid's shape and split level, so the leaf
 * count is the same). The entries of the tiles not owned stay empty. A rank
 * without owned tiles leaves the collection empty.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] grid_collection empty collection to size
 * @param locally_owned_tiles indexes of the tiles the local rank owns, in
 * range for the grid (checked when the ownership was set)
 * @param tile_grid grid whose tiles are split
 * @pre `grid_collection` is empty and the grid is split (asserted), and the
 * first owned tile has leaves (asserted; the other owned tiles are assumed to
 * have the same count).
 * @see split_tiles_in_grid
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
void initialize_local_grid_node_collection(
    GridNodeCollection<CoordT> &grid_collection,
    const std::set<tileidx_t> &locally_owned_tiles,
    const TileGrid<CoordT> &tile_grid) {
  assert(grid_collection.empty() && tile_grid.has_split_);

  if (locally_owned_tiles.empty())
    return;

  // Owned tile indices were checked when the ownership was set
  assert(0 <= *locally_owned_tiles.cbegin() &&
         std::cmp_less(*locally_owned_tiles.cbegin(),
                       tile_grid.positions_.size()));
  const auto num_leaves =
      tile_grid
          .positions_[static_cast<std::size_t>(*locally_owned_tiles.cbegin())]
          .tile_.leaf_tiles_.size();
  assert(0 < num_leaves);

  assert(0 <= tile_grid.num_tiles_);
  grid_collection.resize(static_cast<std::size_t>(tile_grid.num_tiles_));
  const auto gc_it = grid_collection.begin();
  for (const auto &tile_pos : locally_owned_tiles)
    (gc_it + tile_pos)->resize(num_leaves);
}
} // namespace sapi

#endif
