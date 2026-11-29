/*
 *  gf2d_geometry.h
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

#ifndef GF2D_GEOMETRY_H
#define GF2D_GEOMETRY_H

#include <cassert>
#include <vector>

#include "coordinate_geometry.h"
#include "grid_functors.h"
#include "tile.h"
#include "tile2d_geometry.h"

namespace sapi {
inline void initialize_soc_2D(ShiftedOriginCreator<Coord2D> &soc,
                              const std::vector<space_t> &side_lengths,
                              const angle_t angular_offset) {
  soc.helper_scalars_.resize(2);
  soc.helper_scalars_[0] = side_lengths[0];
  soc.helper_scalars_[1] =
      1 < side_lengths.size() ? side_lengths[1] : side_lengths[0];

  if (angular_offset != 0)
    soc.helper_vectors_.resize(1, create_angular_offset(angular_offset));
}

inline void initialize_hexagonal_soc(ShiftedOriginCreator<Coord2D> &soc,
                                     const std::vector<space_t> &side_lengths,
                                     const angle_t angular_offset) {
  soc.helper_scalars_.resize(3);
  // With side length a, height h of eq triangle is equal to sqrt( 3 ) * a / 2
  // To reach neighboring hexagon center we need 2 * h
  soc.helper_scalars_[0] = std::sqrt(space_t(3)) * side_lengths[0];
  soc.helper_scalars_[1] = soc.helper_scalars_[0] / 2;
  soc.helper_scalars_[2] = 3 * side_lengths[0] / 2;

  if (angular_offset != 0)
    soc.helper_vectors_.resize(1, create_angular_offset(angular_offset));
}

// Checks the tile parameters once and initializes the shifted origin creator
// of the 2D shape
inline void initialize_shifted_origin_creator_2D(
    ShiftedOriginCreator<Coord2D> &soc,
    const std::vector<space_t> &side_lengths,
    const std::vector<angle_t> &angular_offsets) {
  const angle_t angular_offset =
      validate_tile_parameters_2D(soc.shape_, side_lengths, angular_offsets);

  switch (soc.shape_) {
  case TILE_SHAPE::RECTANGLE:
  case TILE_SHAPE::TRIANGLE:
    initialize_soc_2D(soc, side_lengths, angular_offset);
    break;

  case TILE_SHAPE::HEXAGON:
    initialize_hexagonal_soc(soc, side_lengths, angular_offset);
    break;

  default:
    // validate_tile_parameters_2D rejects other shapes
    assert(false && "Invalid tile shape");
  }
}

inline Coord2D
create_shifted_rectangular_origin(const Coord2D &grid_origin,
                                  const GridPosition<Coord2D> &grid_position,
                                  const ShiftedOriginCreator<Coord2D> &soc) {
  Coord2D disp_vector =
      construct_coord_2D(soc.helper_scalars_[0] * grid_position[0],
                         soc.helper_scalars_[1] * grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return grid_origin +
           rotate_displacement(disp_vector, soc.helper_vectors_[0]);
  else
    return grid_origin + disp_vector;
}

inline Coord2D create_shifted_triangular_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  Coord2D disp_vector = construct_coord_2D(
      soc.helper_scalars_[0] *
          (grid_position[0] - 1 * !grid_position_parity[0]) / 2,
      soc.helper_scalars_[1] * grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return grid_origin +
           rotate_displacement(disp_vector, soc.helper_vectors_[0]);
  else
    return grid_origin + disp_vector;
}

inline Coord2D create_shifted_hexagonal_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  Coord2D disp_vector = construct_coord_2D(
      std::fma(soc.helper_scalars_[0], grid_position[0],
               soc.helper_scalars_[1] * !grid_position_parity[1]),
      soc.helper_scalars_[2] * grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return grid_origin +
           rotate_displacement(disp_vector, soc.helper_vectors_[0]);
  else
    return grid_origin + disp_vector;
}

// Period vectors along the grid axes, turned with the grid like the origins
inline WrapGeometry<Coord2D>
turned_wrap_geometry(const ShiftedOriginCreator<Coord2D> &soc,
                     const space_t period_x, const space_t period_y,
                     const space_t stagger_x, const space_t stagger_y) {
  WrapGeometry<Coord2D> wg{.periods_ = {construct_coord_2D(period_x, 0.),
                                        construct_coord_2D(0., period_y)},
                           .staggers_ = {stagger_x, stagger_y}};
  if (!soc.helper_vectors_.empty())
    for (auto &period : wg.periods_)
      period = rotate_displacement(period, soc.helper_vectors_[0]);
  return wg;
}

// Rectangles tile the grid's rectangle exactly: no stagger
inline WrapGeometry<Coord2D>
rectangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                          const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry(soc, soc.helper_scalars_[0] * grid_dimensions[0],
                              soc.helper_scalars_[1] * grid_dimensions[1], 0.,
                              0.);
}

// Two triangles per rectangle (positions 2 i and 2 i + 1 share its origin):
// the rectangles tile the grid's rectangle exactly, no stagger. The x
// dimension is even (check_dimensions_2D) except on a single-tile
// grid, whose images are no translations by the period (not wrappable).
inline WrapGeometry<Coord2D>
triangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                         const ShiftedOriginCreator<Coord2D> &soc) {
  auto wg =
      turned_wrap_geometry(soc, soc.helper_scalars_[0] * grid_dimensions[0] / 2,
                           soc.helper_scalars_[1] * grid_dimensions[1], 0., 0.);
  wg.wraps_ = evenTix(grid_dimensions[0]);
  return wg;
}

// Hexagons of side a: columns sqrt(3) a apart, odd rows offset by half a
// column, rows 3 a / 2 apart with the hexagons' points reaching a / 2 into the
// neighboring rows. Along x the offset rows extend half a column beyond the
// period, along y the outer points half a side. The y dimension is even
// (check_dimensions_2D) except on a single-tile grid, whose row shift
// flips the row offset (not wrappable).
inline WrapGeometry<Coord2D>
hexagonal_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                        const ShiftedOriginCreator<Coord2D> &soc) {
  auto wg =
      turned_wrap_geometry(soc, soc.helper_scalars_[0] * grid_dimensions[0],
                           soc.helper_scalars_[2] * grid_dimensions[1],
                           soc.helper_scalars_[1], soc.helper_scalars_[2] / 3);
  wg.wraps_ = evenTix(grid_dimensions[1]);
  return wg;
}

inline void initialize_rectangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                       const std::vector<space_t> &side_lengths,
                                       const angle_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset);
}

inline void initialize_triangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                      const std::vector<space_t> &side_lengths,
                                      const angle_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(2);
  ctc.angular_offsets_[0] = angular_offset;
  ctc.angular_offsets_[1] = angular_offset + 180;
}

inline void initialize_hexagonal_ctc(CachedTileCreator<Coord2D> &ctc,
                                     const std::vector<space_t> &side_lengths,
                                     const angle_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset + 30);
}

// Checks the tile parameters once and initializes the cached tile creator of
// the 2D shape
inline void
initialize_cached_tile_creator_2D(CachedTileCreator<Coord2D> &ctc,
                                  const std::vector<space_t> &side_lengths,
                                  const std::vector<angle_t> &angular_offsets) {
  const angle_t angular_offset =
      validate_tile_parameters_2D(ctc.shape_, side_lengths, angular_offsets);

  switch (ctc.shape_) {
  case TILE_SHAPE::RECTANGLE:
    initialize_rectangular_ctc(ctc, side_lengths, angular_offset);
    break;

  case TILE_SHAPE::TRIANGLE:
    initialize_triangular_ctc(ctc, side_lengths, angular_offset);
    break;

  case TILE_SHAPE::HEXAGON:
    initialize_hexagonal_ctc(ctc, side_lengths, angular_offset);
    break;

  default:
    // validate_tile_parameters_2D rejects other shapes
    assert(false && "Invalid tile shape");
  }
}

// Whether a grid of the 2D shape can be built with these dimensions. Any
// angle can: tiles and lattice turn clockwise together, so the grid at an
// angle is the grid at 0 turned rigidly about its origin. Triangle and hexagon
// tiles alternate with the parity of one grid axis (x for triangles, y for
// hexagons), whose dimension must be even except on a single-tile grid.
inline bool check_dimensions_2D(const GridPosition<Coord2D> &grid_dimensions,
                                const TILE_SHAPE shape) {
  const bool single_tile = grid_dimensions[0] + grid_dimensions[1] <= 2;
  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    return true;

  case TILE_SHAPE::TRIANGLE:
    return single_tile || evenTix(grid_dimensions[0]);

  case TILE_SHAPE::HEXAGON:
    return single_tile || evenTix(grid_dimensions[1]);

  default:
    // The cached tile creator was validated when it was initialized
    assert(false && "Invalid tile shape");
    return false;
  }
}

inline Tile<Coord2D> create_rectangle(const Coord2D &tile_origin,
                                      const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::RECTANGLE, tile_origin, ctc.side_lengths_,
                       ctc.angular_offsets_);
}

inline Tile<Coord2D>
create_triangle(const Coord2D &tile_origin,
                const GridPositionParity<Coord2D> &grid_position_parity,
                const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::TRIANGLE, tile_origin, ctc.side_lengths_,
                       {grid_position_parity[0] ? ctc.angular_offsets_[0]
                                                : ctc.angular_offsets_[1]});
}

inline Tile<Coord2D> create_hexagon(const Coord2D &tile_origin,
                                    const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::HEXAGON, tile_origin, ctc.side_lengths_,
                       ctc.angular_offsets_);
}
} // namespace sapi

#endif
