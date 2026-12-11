/*
 *  tile_grid.h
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

#ifndef TILE_GRID_H
#define TILE_GRID_H

/**
 * @file tile_grid.h
 * @brief The tile grid and the position data of each of its tiles.
 *
 * Holds `TilePosition`, a root `Tile` with its grid position, neighbors and
 * edge-wrap images, and `TileGrid`, the array of positions with the grid
 * dimensions and the bounding-box tree. A grid is built in `grid_generation.h`
 * and its tiles are split by `split_tiles_in_grid`. The terms root tile, split,
 * leaf and leaf index are defined in `tile_geometry.h`, the driver and pool
 * tiles in `spatial_communication.h`.
 *
 * @ingroup tiles
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "grid_containers.h"
#include "mask.h"
#include "sapi_forward_declarations.h"
#include "vp_interface.h"

namespace sapi {
/**
 * @brief A root tile of the grid with its grid position, its neighbors and its
 * edge-wrap images.
 *
 * Edge-wrap images are stored as displacements, not as tiles. The image of the
 * tile shifted by `k` periods of the grid is a translate of the tile (for the
 * grid shapes whose edge wrap is supported, the even face dimensions that their
 * lattices require make it so), so `image_displacements_` keeps for each image
 * only the displacement from the tile to it, and only `tile_` is split: one
 * tree per position instead of one per image. A query against an image moves
 * the mask blueprint by the opposite displacement instead of the tile: for a
 * position `B0` in the tile, its image position is `B = B0 + k` with the image
 * displacement `k`, and for a driver position `A` the displacement `B - A -
 * anchor` equals `B0 - A - (anchor - k)`. A copy of the blueprint with its
 * anchor and bounding disk origin both moved by `-k`, tested against `tile_`,
 * therefore answers the test of the image. `shifted_blueprints_` holds these
 * copies an ongoing connection call.
 *
 * A position is move-constructible only: the locks forbid assignment. It is
 * built by `generate_tile_position` in `grid_generation.h`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup tiles
 */
template <Coordinate CoordT> struct TilePosition {
  /** Index of the tile along each dimension of the grid. */
  GridPosition<CoordT> position_;

  /**
   * Root tile of the position. It is `mutable` because the tile is split
   * lazily through const positions, under `tile_lock_`.
   */
  mutable Tile<CoordT> tile_;

  /** Lock held while `tile_` is split, which can last a whole tree split. */
  mutable OmpLock tile_lock_;

  /**
   * Displacement from `tile_` to each of its edge-wrap images, so the image is
   * the tile translated by the displacement. Slot 0, the tile itself, is zero.
   * It has `3^D` slots (9 in 2D, 27 in 3D, `max_tile_images`), filled for every
   * position whether or not the grid wraps. No image tile is stored.
   */
  std::vector<CoordT> image_displacements_;

  /**
   * The blueprint of the current connection call moved by `-k` for each
   * edge-wrap image `k` (slot `k`; slot 0, the tile itself, is unused): testing
   * it against `tile_` is testing the blueprint against the image. The first
   * tile pair that needs it builds it under `image_lock_`, every driver reads
   * it on both the source side and the inverted target side (the pool is
   * always the target tile), and it is released with `swap` once the tile
   * overlap of the call is done (it is `mutable` so that this works through
   * const positions), so it is empty when a call starts.
   */
  mutable std::vector<Mask<CoordT>> shifted_blueprints_;

  /**
   * Lock that guards the build of `shifted_blueprints_`. It is separate from
   * `tile_lock_`, which is held for whole lazy tree splits.
   */
  mutable OmpLock image_lock_;

  /**
   * Tile indices of the neighbors without edge wrap. Sorted and free of
   * duplicates (see `sort_neighborhood`), so lookups use a binary search and
   * equal neighborhoods compare equal.
   */
  std::vector<tileidx_t> direct_tile_neighborhood_;

  /**
   * Tile indices of the neighbors with edge wrap: the direct neighbors and
   * those reached across the grid edges. Sorted and free of duplicates (a small
   * grid can reach one tile through several shifts).
   */
  std::vector<tileidx_t> wrapped_tile_neighborhood_;

  /** Creates an empty position. */
  TilePosition() noexcept = default;

  /** @cond */
  TilePosition(const TilePosition &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  TilePosition(TilePosition &&) noexcept = default;

  /** Destroys the position, its tile and its images. */
  ~TilePosition() noexcept = default;

  /** @cond */
  TilePosition &operator=(const TilePosition &) = delete;
  // The locks let only one thread change the tile or the images in a
  // parallel region; an assignment would replace both without them
  TilePosition &operator=(TilePosition &&) = delete;
  /** @endcond */

  /**
   * @brief Neighbor list of the tile, with or without edge wrap.
   *
   * @param edge_wrap whether the grid wraps at its edges
   * @return `wrapped_tile_neighborhood_` if `edge_wrap`, else
   * `direct_tile_neighborhood_`
   */
  const std::vector<tileidx_t> &get_tile_neighborhood(const bool) const;

  /**
   * @brief Whether a tile is a neighbor of this position's tile.
   *
   * @param index tile index to look up
   * @param edge_wrap whether the grid wraps at its edges
   * @return whether `index` is in the selected neighborhood (binary search)
   */
  bool in_neighborhood(const tileidx_t, const bool) const;

  /**
   * @brief Describes the position as text.
   *
   * @return the tile origin followed by the wrapped neighborhood in brackets
   */
  std::string to_string() const;

  /**
   * @brief Whether two positions are equal.
   *
   * Compares the grid position, both neighborhoods, the image displacements
   * and the tiles (`Tile::operator==`).
   *
   * @param tp position to compare with
   * @return whether the positions are equal
   */
  bool operator==(const TilePosition &) const;
};

template <Coordinate CoordT>
inline const std::vector<tileidx_t> &
TilePosition<CoordT>::get_tile_neighborhood(const bool edge_wrap) const {
  return edge_wrap ? wrapped_tile_neighborhood_ : direct_tile_neighborhood_;
}

template <Coordinate CoordT>
inline bool TilePosition<CoordT>::in_neighborhood(const tileidx_t index,
                                                  const bool edge_wrap) const {
  return std::ranges::binary_search(get_tile_neighborhood(edge_wrap), index);
}

template <Coordinate CoordT>
std::string TilePosition<CoordT>::to_string() const {
  std::string res = tile_.c_radius_.origin_.to_string() + ": [ ";
  auto num_neighbors = wrapped_tile_neighborhood_.size();
  for (const auto &neighbor_index : wrapped_tile_neighborhood_)
    res += std::to_string(neighbor_index) + (num_neighbors-- > 1 ? ", " : " ]");

  return res;
}

template <Coordinate CoordT>
inline bool TilePosition<CoordT>::operator==(const TilePosition &tp) const {
  return position_ == tp.position_ &&
         direct_tile_neighborhood_ == tp.direct_tile_neighborhood_ &&
         wrapped_tile_neighborhood_ == tp.wrapped_tile_neighborhood_ &&
         image_displacements_ == tp.image_displacements_ && tile_ == tp.tile_;
}

/**
 * @brief The grid of tiles of a spatial layer.
 *
 * `positions_` holds one `TilePosition` per tile, indexed by tile index. The
 * grid is sized by `prepare`, filled by `generate_tile_grid` and split by
 * `split_tiles_in_grid` (`grid_generation.h`, `node_containers_init.h`). It is
 * move-only.
 *
 * The move assignment is written by hand: a new member must be added to it.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup tiles
 */
template <Coordinate CoordT> struct TileGrid {
  /**
   * Whether the tiles were split by `split_tiles_in_grid`, which splits the
   * tiles of the local rank and their neighbors only.
   */
  bool has_split_ = false;

  /** Number of split levels applied to the tiles; 0 until `has_split_`. */
  split_t splits_ = 0;

  /** Total number of tiles, the product of `dimensions_`. */
  tileidx_t num_tiles_ = 0;

  /** Number of tiles along each dimension. */
  GridPosition<CoordT> dimensions_;

  /** Tree of bounding boxes over the tiles, whose leaves hold tile indices. */
  BoundingBox<CoordT> bounding_box_;

  /** Positions of all tiles, `num_tiles_` of them once prepared. */
  std::vector<TilePosition<CoordT>> positions_;

  /** Creates an empty grid. */
  TileGrid() noexcept = default;

  /** @cond */
  TileGrid(const TileGrid &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  TileGrid(TileGrid &&) noexcept = default;

  /** Destroys the grid and its positions. */
  ~TileGrid() noexcept = default;

  /** @cond */
  TileGrid &operator=(const TileGrid &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another grid and resets it.
   *
   * The containers are moved, which frees the old buffers of this grid at
   * once, and the counters and dimensions of the source are set to 0. Self
   * assignment does nothing.
   *
   * @param tg grid to take the contents from
   * @return this grid
   */
  TileGrid &operator=(TileGrid &&) noexcept;

  /**
   * @brief Sizes the grid for the given dimensions.
   *
   * Sets `dimensions_` and `num_tiles_`, resets `splits_` and `has_split_`,
   * and resizes `positions_` to `num_tiles_` empty positions.
   *
   * @param dimensions number of tiles along each dimension
   * @throws std::invalid_argument if the product of the dimensions is less
   * than 1 ("Invalid grid dimensions"), which validates the grid dimensions
   * every rank holds, so all ranks throw alike
   * @pre `positions_` is empty (asserted).
   */
  void prepare(const GridPosition<CoordT> &);

  /**
   * @brief Describes the grid as text.
   *
   * @return one line per position: its tile index and `TilePosition::to_string`
   */
  std::string to_string() const;

  /**
   * @brief Whether two grids are equal.
   *
   * @param tg grid to compare with
   * @return `false` if the dimensions differ, else whether all positions are
   * equal
   * @pre Grids with equal dimensions have equal tile counts and position
   * counts (asserted).
   */
  bool operator==(const TileGrid &) const;
};

template <Coordinate CoordT>
TileGrid<CoordT> &TileGrid<CoordT>::operator=(TileGrid &&tg) noexcept {
  if (this == &tg)
    return *this;

  has_split_ = tg.has_split_;
  tg.has_split_ = false;

  splits_ = tg.splits_;
  tg.splits_ = 0;

  num_tiles_ = tg.num_tiles_;
  tg.num_tiles_ = 0;

  auto dim_it = dimensions_.begin();
  for (auto &d : tg.dimensions_) {
    (*dim_it++) = d;
    d = 0;
  }

  bounding_box_ = std::move(tg.bounding_box_);

  positions_ = std::move(tg.positions_);

  return *this;
}

template <Coordinate CoordT>
void TileGrid<CoordT>::prepare(const GridPosition<CoordT> &dimensions) {
  assert(positions_.empty());
  num_tiles_ = 1;
  dimensions_ = dimensions;

  for (const auto &d : dimensions_)
    num_tiles_ *= d;
  if (num_tiles_ < 1)
    throw std::invalid_argument("Invalid grid dimensions");

  splits_ = 0;
  has_split_ = false;
  positions_.resize(static_cast<std::size_t>(num_tiles_));
}

template <Coordinate CoordT> std::string TileGrid<CoordT>::to_string() const {
  std::string res = "";
  tileidx_t idx = 0;
  for (const auto &pos : positions_)
    res += std::to_string(idx++) + ": " + pos.to_string() + "\n";

  return res;
}

template <Coordinate CoordT>
inline bool TileGrid<CoordT>::operator==(const TileGrid &tg) const {
  if (dimensions_ != tg.dimensions_)
    return false;

  // if dimensions are equal then
  // total number of tiles and position
  // vector sizes should be equal
  assert(num_tiles_ == tg.num_tiles_ &&
         positions_.size() == tg.positions_.size());

  return positions_ == tg.positions_;
}
} // namespace sapi

#endif
