/*
 *  grid_neighborhood.h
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

#ifndef GRID_NEIGHBORHOOD_H
#define GRID_NEIGHBORHOOD_H

/**
 * @file grid_neighborhood.h
 * @brief Which ranks own which tiles of a grid, and which ranks neighbor.
 *
 * Holds `GridNeighborhood`. A tile may be owned by several ranks, and a rank
 * may own several tiles. The neighborhood of a rank is the set of ranks that
 * own a tile next to one of the tiles of the rank (`TilePosition` of
 * `tile_grid.h` holds the neighbor tiles, with and without edge wrap). The
 * mask-based steps (`mask_tile_processing.h`) can restrict the data exchange
 * to the neighbors, and node creation, insertion and slicing
 * (`node_creation.h`, `node_insertion.h`, `node_slicing.h`) use the ownership
 * queries. Every rank builds the same object from the same ownership map.
 *
 * Ownership is stored in ordered sets (`std::set`), so the owners of a tile
 * and the tiles of a rank are always visited in ascending order. When several
 * ranks own the same tile, the procedures that generate or insert nodes
 * split its nodes among the owners in that order (`node_creation.h`,
 * `node_insertion.h`), which keeps the result reproducible.
 *
 * @ingroup grids
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "numerics.h"
#include "sapi_forward_declarations.h"
#include "tile_grid.h"
#include "vp_interface.h"

namespace sapi {

/**
 * @brief Tile ownership of all ranks and the rank neighborhoods it implies.
 *
 * Constructed for the local rank, it stays empty until `set_tile_ownership`
 * stores the ownership. The queries assert that the ownership was set. The
 * object is move-constructible only; the copy operations and the move
 * assignment are deleted.
 *
 * @ingroup grids
 */
struct GridNeighborhood {
  /** Iterator to the set of tiles owned by one rank. */
  using TileSet = std::vector<std::set<tileidx_t>>::const_iterator;
  /** Iterator to the direct and the wrapped neighbor ranks of one rank. */
  using RankSet =
      std::vector<std::pair<std::set<vp_t>, std::set<vp_t>>>::const_iterator;

  /**
   * Whether every rank owns exactly one tile and every tile has exactly one
   * owner. Node distribution relies on it: a distribution of a large number
   * of nodes requires it, and with it the owned tile of each rank is its only
   * element. False until `set_tile_ownership` is called.
   */
  bool rank_tile_bijection_ = false;
  bool has_owners_ = false;  /**< Whether `set_tile_ownership` was called. */
  const vp_t local_rank_;    /**< Rank of the local process. */
  const vp_t num_processes_; /**< Number of ranks in the world. */

  /**
   * Iterator to the set of tiles that the local rank owns, in
   * `rank_tiles_ownership_map_`. Valid only once the ownership is set.
   */
  TileSet locally_owned_tiles_;
  /**
   * Iterator to the neighbors of the local rank in `rank_neighbors_map_`.
   * Valid only once the ownership is set.
   */
  RankSet local_rank_neighbors_;
  /**
   * Owning ranks of each tile, in ascending order (see the file description).
   * One entry per tile of the grid, indexed by tile index; the set of a tile
   * that no rank owns is empty.
   */
  std::vector<std::set<vp_t>> tile_ranks_ownership_map_;
  /**
   * Owned tiles of each rank. One entry per rank of the world, indexed by
   * rank.
   */
  std::vector<std::set<tileidx_t>> rank_tiles_ownership_map_;
  /**
   * Neighbor ranks of each rank. One entry per rank of the world, indexed by
   * rank, derived from the neighborhoods of its tiles: `first` holds the ranks
   * that own a direct neighbor tile of one of its tiles, `second` those that
   * own a neighbor tile with edge wrap.
   */
  std::vector<std::pair<std::set<vp_t>, std::set<vp_t>>> rank_neighbors_map_;

  /**
   * @brief Creates an empty neighborhood for the rank and the number of ranks
   * of the running MPI world.
   *
   * @throws std::invalid_argument as the two-argument constructor does.
   */
  GridNeighborhood()
      : GridNeighborhood(get_mpi_rank(), get_num_mpi_processes()) {}

  /** @cond */
  GridNeighborhood(const GridNeighborhood &) = delete;
  /** @endcond */
  /** Move constructor. */
  GridNeighborhood(GridNeighborhood &&) noexcept = default;
  /** Destroys the neighborhood. */
  ~GridNeighborhood() noexcept = default;

  /**
   * @brief Creates an empty neighborhood for the local rank.
   *
   * The local rank selects the entries of `rank_tiles_ownership_map_` and
   * `rank_neighbors_map_` that `locally_owned_tiles_` and
   * `local_rank_neighbors_` refer to once the ownership is set.
   *
   * @param local_rank rank of the local process
   * @param num_processes number of ranks in the world
   * @throws std::invalid_argument if `local_rank < 0` or
   * `num_processes <= local_rank`.
   */
  GridNeighborhood(const vp_t local_rank, const vp_t num_processes)
      : local_rank_(local_rank), num_processes_(num_processes) {
    check_rank_in_range(local_rank, num_processes);
  }

  /** @cond */
  GridNeighborhood &operator=(const GridNeighborhood &) = delete;
  // The rank members are const, so the object cannot be reassigned.
  GridNeighborhood &operator=(GridNeighborhood &&) = delete;
  /** @endcond */

  /**
   * @brief Stores which tiles each rank owns and derives the neighborhoods.
   *
   * Fills the owners of each tile and, from the direct and the wrapped tile
   * neighborhoods of `tile_grid`, the direct and the wrapped neighbor ranks of
   * each rank: a rank neighbors the owners of every tile in the neighborhood
   * of each tile it owns (a rank can be its own neighbor). It also sets
   * `rank_tile_bijection_` and the iterators of the local rank. A tile that no
   * rank owns contributes no neighbors.
   *
   * The checks run before any state changes, so a rejected ownership leaves
   * the neighborhood as it was. Every rank holds the same ownership, so all
   * ranks throw.
   *
   * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
   * @param[in,out] rank_tiles_ownership_map owned tile indices of each rank,
   * one entry per rank of the world; moved into the object on success
   * @param tile_grid grid whose tiles are owned, with the neighborhoods of its
   * tile positions filled
   * @throws std::invalid_argument if the map does not have one entry per rank,
   * or if a tile index is negative or not below the number of tiles.
   * @pre The ownership was not set before, `tile_grid` has positions, and each
   * position has non-empty direct and wrapped neighborhoods.
   */
  template <Coordinate CoordT>
  void set_tile_ownership(
      std::vector<std::set<tileidx_t>> &&rank_tiles_ownership_map,
      const TileGrid<CoordT> &tile_grid);

  /**
   * @brief Neighbor ranks of the local rank.
   *
   * @param edge_wrap whether to return the neighbors with edge wrap
   * @return the wrapped neighbors if `edge_wrap`, else the direct neighbors
   * @pre The ownership is set.
   */
  const std::set<vp_t> &get_rank_neighborhood(const bool edge_wrap) const;

  /**
   * @brief Whether a rank neighbors the local rank.
   *
   * @param rank rank to look up
   * @param edge_wrap whether to use the neighbors with edge wrap
   * @return whether `rank` is in `get_rank_neighborhood(edge_wrap)`
   * @pre The ownership is set.
   */
  bool in_neighborhood(const vp_t rank, const bool edge_wrap) const;

  /**
   * @brief Whether some rank owns a tile.
   *
   * @param tile_index tile index, a valid index of the grid
   * @return whether at least one rank owns the tile
   * @pre The ownership is set and `tile_index` is in range (asserted).
   */
  bool tile_has_owner(const tileidx_t tile_index) const;

  /**
   * @brief Whether every tile of the grid has an owner.
   *
   * @return whether no tile is without an owning rank
   * @pre The ownership is set.
   */
  bool all_tiles_owned() const;

  /**
   * @brief Describes the ownership and the neighborhoods as text.
   *
   * Lists the owning ranks of each tile, the owned tiles of each rank and the
   * neighbor ranks of each rank with edge wrap (the direct neighbors are not
   * listed). It serves diagnostics and tests.
   *
   * @return the description
   * @pre The ownership is set.
   */
  std::string to_string() const;
};

inline const std::set<vp_t> &
GridNeighborhood::get_rank_neighborhood(const bool edge_wrap) const {
  assert(has_owners_);
  return edge_wrap ? local_rank_neighbors_->second
                   : local_rank_neighbors_->first;
}

inline bool GridNeighborhood::in_neighborhood(const vp_t rank,
                                              const bool edge_wrap) const {
  assert(has_owners_);
  if (edge_wrap)
    return local_rank_neighbors_->second.contains(rank);
  else
    return local_rank_neighbors_->first.contains(rank);
}

inline bool GridNeighborhood::tile_has_owner(const tileidx_t tile_index) const {
  assert(has_owners_ && 0 <= tile_index &&
         std::cmp_less(tile_index, tile_ranks_ownership_map_.size()));
  return !tile_ranks_ownership_map_[static_cast<std::size_t>(tile_index)]
              .empty();
}

inline bool GridNeighborhood::all_tiles_owned() const {
  assert(has_owners_);
  return std::ranges::none_of(
      tile_ranks_ownership_map_,
      [](const auto &owners) { return owners.empty(); });
}

template <Coordinate CoordT>
void GridNeighborhood::set_tile_ownership(
    std::vector<std::set<tileidx_t>> &&rank_tiles_ownership_map,
    const TileGrid<CoordT> &tile_grid) {
  assert(!has_owners_ && !tile_grid.positions_.empty());

  if (!std::cmp_equal(rank_tiles_ownership_map.size(), num_processes_))
    throw std::invalid_argument("Ownership has to be defined for all ranks");
  // Checked before any state changes, so a rejected ownership leaves the
  // neighborhood as it was; every rank holds the same ownership and throws
  for (const auto &tile_set : rank_tiles_ownership_map)
    for (const auto &tile_idx : tile_set)
      if (tile_idx < 0 || tile_grid.num_tiles_ <= tile_idx)
        throw std::invalid_argument("Invalid tile index " +
                                    std::to_string(tile_idx) +
                                    " in tile ownership");

  vp_t curr_rank = 0;
  vp_t injective_ranks = 0;
  assert(0 <= tile_grid.num_tiles_);
  tile_ranks_ownership_map_.resize(
      static_cast<std::size_t>(tile_grid.num_tiles_));
  for (const auto &tile_set : rank_tiles_ownership_map) {
    injective_ranks += tile_set.size() == 1;
    for (const auto &tile_idx : tile_set)
      tile_ranks_ownership_map_[static_cast<std::size_t>(tile_idx)].insert(
          curr_rank);
    ++curr_rank;
  }

  tileidx_t injective_tiles = 0;
  auto tile_pos_it = tile_grid.positions_.cbegin();
  assert(0 <= num_processes_);
  rank_neighbors_map_.resize(static_cast<std::size_t>(num_processes_));
  for (const auto &source_rank_set : tile_ranks_ownership_map_) {
    assert(!tile_pos_it->direct_tile_neighborhood_.empty() &&
           !tile_pos_it->wrapped_tile_neighborhood_.empty());

    injective_tiles += source_rank_set.size() == 1;
    for (const auto &source_rank : source_rank_set) {
      const auto neighborhood_it = rank_neighbors_map_.begin() + source_rank;
      for (const auto &neighbor_index : tile_pos_it->direct_tile_neighborhood_)
        for (const auto &target_rank :
             tile_ranks_ownership_map_[static_cast<std::size_t>(
                 neighbor_index)])
          neighborhood_it->first.insert(target_rank);
      for (const auto &neighbor_index : tile_pos_it->wrapped_tile_neighborhood_)
        for (const auto &target_rank :
             tile_ranks_ownership_map_[static_cast<std::size_t>(
                 neighbor_index)])
          neighborhood_it->second.insert(target_rank);
    }

    ++tile_pos_it;
  }

  rank_tile_bijection_ = injective_ranks == num_processes_ &&
                         injective_tiles == tile_grid.num_tiles_;
  rank_tiles_ownership_map_ = std::move(rank_tiles_ownership_map);
  locally_owned_tiles_ = rank_tiles_ownership_map_.cbegin() + local_rank_;
  local_rank_neighbors_ = rank_neighbors_map_.cbegin() + local_rank_;
  has_owners_ = true;
}
} // namespace sapi

#endif
