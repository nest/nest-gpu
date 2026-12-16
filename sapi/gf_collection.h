/*
 *  gf_collection.h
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

#ifndef GF_COLLECTION_H
#define GF_COLLECTION_H

/**
 * @file gf_collection.h
 * @brief `GFCollection`, the three grid functors of a grid with its origin and
 * dimensions, and the origin that centers a grid.
 *
 * Holds `GFCollection`, which `construct_gf_collection` builds by name from
 * the registries of `gf_creators.h`, and `centered_origin`, which computes the
 * grid origin that centers a collection's grid on 0 (used by
 * `centered_grid_origin` in `grid_centering.h`). The terms grid position,
 * parity and tile index are defined in `grid_containers.h`.
 *
 * @ingroup grids
 */

#include <algorithm>
#include <cassert>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "grid_functors.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Everything that defines the tiles of a grid: its origin and
 * dimensions and the three grid functors.
 *
 * The collection places and creates the root tile of every grid position and
 * gives the neighbor tables and the edge-wrap geometry of the grid. It is
 * built by `construct_gf_collection`. The grid generation holds one copy per
 * thread (`TAArray`).
 *
 * Copyable although its members own vectors: `TAArray::clone` copies it once
 * per thread.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct GFCollection {
  /** Origin of the grid, the origin of the tile at position 0. */
  CoordT grid_origin_;

  /** Number of tiles along each dimension, all positive. */
  GridPosition<CoordT> grid_dimensions_;

  /** Neighbor shift tables of the tile shape. */
  GridTargetPositionShifts<CoordT> gps_;

  /** Places the tile origins and gives the edge-wrap periods. */
  ShiftedOriginCreator<CoordT> soc_;

  /** Creates the tiles. */
  CachedTileCreator<CoordT> ctc_;

  /**
   * @brief Tile index of a grid position.
   *
   * @param position position of the tile in the grid
   * @return the tile index (`position_to_index` over `grid_dimensions_`)
   */
  tileidx_t compute_index(const GridPosition<CoordT> &position) const;

  /**
   * @brief Origin of the tile at a grid position.
   *
   * @param position position of the tile in the grid
   * @param parity parity of `position` along each dimension
   * @return the origin of the tile, from `grid_origin_` (see
   * `create_shifted_origin` in `gf_geometry.h`)
   */
  CoordT shift_origin(const GridPosition<CoordT> &position,
                      const GridPositionParity<CoordT> &parity) const;

  /**
   * @brief Creates the root tile at an origin.
   *
   * @param origin origin of the tile
   * @param parity parity of the tile's grid position
   * @return the new root tile (see `create_tile` in `gf_geometry.h`)
   */
  Tile<CoordT> create_tile(const CoordT &origin,
                           const GridPositionParity<CoordT> &parity) const;

  /**
   * @brief Edge-wrap periods and staggers of the grid.
   *
   * @return the geometry of `grid_dimensions_` (see `WrapGeometry`)
   */
  WrapGeometry<CoordT> wrap_geometry() const;
};

/**
 * @brief Builds the grid functor collection of a grid from the shape name.
 *
 * Validates the grid origin and dimensions, then creates the three functors
 * from the registries under the name of the tile shape (which validates the
 * tile parameters once) and checks that the dimensions fit the shape. All
 * inputs are data every rank holds, so all ranks throw alike.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param grid_origin origin of the grid, one finite value per dimension
 * @param grid_dimensions number of tiles along each dimension, all positive
 * @param tile_type tile shape name, one of `TILE_SHAPE_NAMES` of the dimension
 * @param tile_side_lengths side lengths of the tiles
 * @param tile_angular_offsets angles of the grid in degrees
 * @param gpsr registry of the neighbor shift tables
 * @param socr registry of the shifted origin creators
 * @param ctcr registry of the cached tile creators
 * @return the collection
 * @throws std::invalid_argument ("Invalid grid params for GFCollection") if
 * `grid_origin` does not have exactly one value per dimension (`CoordT::D`)
 * or one of its values is not finite, or if `grid_dimensions` does not have
 * exactly one value per dimension or one of them is not positive.
 * @throws std::invalid_argument if `tile_type` is not registered, if the tile
 * parameters are invalid for the shape (see `validate_tile_parameters_2D` and
 * `validate_tile_parameters_3D`) or if the dimensions do not fit the shape
 * (see `check_dimensions` in `gf_geometry.h`).
 * @ingroup grids
 */
template <Coordinate CoordT>
GFCollection<CoordT> construct_gf_collection(
    const std::vector<space_t> &grid_origin,
    const std::vector<tileidx_t> &grid_dimensions, const std::string &tile_type,
    const std::vector<space_t> &tile_side_lengths,
    const std::vector<space_t> &tile_angular_offsets,
    const CreatorRegistry<GridTargetPositionShifts<CoordT>> &gpsr,
    const CreatorRegistry<ShiftedOriginCreator<CoordT>> &socr,
    const CreatorRegistry<CachedTileCreator<CoordT>> &ctcr) {
  if (grid_origin.empty() || !std::cmp_equal(grid_origin.size(), CoordT::D) ||
      !all_finite(grid_origin) ||
      grid_dimensions.size() != grid_origin.size() ||
      !std::ranges::all_of(grid_dimensions, positiveTix))
    throw std::invalid_argument("Invalid grid params for GFCollection");

  GFCollection<CoordT> gfc;

  std::ranges::copy(grid_dimensions, gfc.grid_dimensions_.begin());

  gfc.grid_origin_ = CoordT::copy_from_vec(grid_origin.begin());
  gfc.gps_ = gpsr.get_creator(tile_type)->create();
  gfc.soc_ = socr.get_creator(tile_type)->create(tile_side_lengths,
                                                 tile_angular_offsets);
  gfc.ctc_ = ctcr.get_creator(tile_type)->create(tile_side_lengths,
                                                 tile_angular_offsets);

  if (!gfc.ctc_.check_dimensions(gfc.grid_dimensions_))
    throw std::invalid_argument(
        "Grid dimensions do not fit the tile shape: triangle and triangular "
        "prism grids need an even x, hexagon and hexagonal prism grids an "
        "even y dimension");

  return gfc;
}

template <Coordinate CoordT>
inline tileidx_t
GFCollection<CoordT>::compute_index(const GridPosition<CoordT> &pos) const {
  return position_to_index(pos, grid_dimensions_);
}

template <Coordinate CoordT>
inline CoordT GFCollection<CoordT>::shift_origin(
    const GridPosition<CoordT> &gpos,
    const GridPositionParity<CoordT> &gpa) const {
  return soc_.create_shifted_origin(grid_origin_, gpos, gpa);
}

template <Coordinate CoordT>
inline WrapGeometry<CoordT> GFCollection<CoordT>::wrap_geometry() const {
  return soc_.wrap_geometry(grid_dimensions_);
}

/**
 * @brief Grid origin that centers the grid on 0.
 *
 * Returns the grid origin (the origin of tile 0) that puts the mean of the
 * tile centroids at 0, from a collection built with its origin at 0: minus
 * that mean, with the grid's rotation. Halfway to the far corner's origin (an
 * exact halving) is the mean for every shape of a grid that passed
 * `check_dimensions`:
 * - rectangle, box, hexagon and hexagonal prism tiles are centered on their
 *   origins, which are linear in the grid position, except that odd hexagon
 *   rows are offset by half a column; with an even number of rows the far row
 *   is offset, and half of its offset is the mean offset of the rows;
 * - triangles (and triangular prisms) pair up, positions `2 i` and `2 i + 1`,
 *   into rectangles centered on their shared origin; an even x completes every
 *   pair, and the far corner shares its pair's origin.
 *
 * A triangle face of a single tile (x and y dimension 1; prisms may stack it
 * along z) has no partner: its centroid is its vertex mean, off its origin;
 * that offset is added to the mean before the result is negated. The test
 * looks at the x dimension only: a triangle grid needs an even x unless the
 * face is a single tile (`check_face_dimensions`), so a far corner of x
 * position 0 means x dimension 1 and hence y dimension 1. If that rule is
 * relaxed, the test must also check y.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param gfc collection of the grid, built with its origin at 0
 * @return the grid origin that centers the grid
 * @pre `gfc.grid_origin_` is 0 and the dimensions passed `check_dimensions`
 * (asserted for the origin; the tile shape of the collection is a registered
 * one, asserted).
 * @see centered_grid_origin
 * @ingroup grids
 */
template <Coordinate CoordT>
CoordT centered_origin(const GFCollection<CoordT> &gfc) {
  assert(gfc.grid_origin_ == CoordT{});
  GridPosition<CoordT> far_corner{};
  std::ranges::transform(gfc.grid_dimensions_, far_corner.begin(),
                         [](const tileidx_t d) { return d - 1; });
  GridPositionParity<CoordT> parity{};
  std::ranges::transform(far_corner, parity.begin(), evenTix);
  CoordT center = gfc.shift_origin(far_corner, parity) * space_t(0.5);

  switch (gfc.soc_.shape_) {
  case TILE_SHAPE::RECTANGLE:
  case TILE_SHAPE::BOX:
  case TILE_SHAPE::HEXAGON:
  case TILE_SHAPE::HEXAGONAL_PRISM:
    break;

  case TILE_SHAPE::TRIANGLE:
  case TILE_SHAPE::TRIANGULAR_PRISM:
    if (far_corner[0] == 0) {
      GridPositionParity<CoordT> even{};
      even.fill(true);
      const auto tile = gfc.create_tile(CoordT{}, even);
      center = center + std::accumulate(tile.vertices_.begin(),
                                        tile.vertices_.end(), CoordT{}) /
                            space_t(tile.vertices_.size());
    }
    break;

  default:
    // The tile creators of the collection were built from a registered shape
    assert(false && "Invalid tile shape");
    break;
  }
  return center * space_t(-1);
}

template <Coordinate CoordT>
inline Tile<CoordT>
GFCollection<CoordT>::create_tile(const CoordT &tile_origin,
                                  const GridPositionParity<CoordT> &gpa) const {
  return ctc_.create_tile(tile_origin, gpa);
}
} // namespace sapi

#endif
