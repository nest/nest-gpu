/*
 *  gf2d_lattice.h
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

#ifndef GF2D_LATTICE_H
#define GF2D_LATTICE_H

#include <cassert>
#include <cmath>
#include <vector>

#include "coordinates.h"
#include "enum_store.h"
#include "numerics.h"
#include "sapi_config.h"

// The face lattice: the lattice of the 2D tiles, which 3D grids stack along z
// under their prisms. The functions below are shared by the 2D and 3D grid
// functors (gf2d_geometry.h, gf3d_geometry.h).
namespace sapi {
// Edge-wrap periods and staggers of a face lattice along its x and y axes,
// before the grid's rotation (see WrapGeometry); wraps is false where the
// images are no translations by the periods
struct FaceWrap {
  space_t period_x;
  space_t period_y;
  space_t stagger_x;
  space_t stagger_y;
  bool wraps;
};

// Origin spacing of the face lattice from the face lengths: rectangles and
// triangles {a, b} (b = a for one length); hexagons of side a {sqrt(3) a,
// sqrt(3) a / 2, 3 a / 2} (the column spacing, half of it for the offset rows,
// the row spacing: the neighboring center is two triangle heights away)
inline std::vector<space_t>
face_lattice_scalars(const TILE_SHAPE face_shape,
                     const std::vector<space_t> &face_lengths) {
  if (face_shape == TILE_SHAPE::HEXAGON) {
    const space_t column = std::sqrt(space_t(3)) * face_lengths[0];
    return {column, column / 2, 3 * face_lengths[0] / 2};
  }
  return {face_lengths[0],
          1 < face_lengths.size() ? face_lengths[1] : face_lengths[0]};
}

// Displacement of face lattice position (x, y) from the grid origin, before
// the grid's rotation
inline Coord2D
rectangular_lattice_displacement(const std::vector<space_t> &scalars,
                                 const tileidx_t x, const tileidx_t y) {
  return construct_coord_2D(scalars[0] * x, scalars[1] * y);
}

// Positions 2 i and 2 i + 1 share the origin of rectangle i
inline Coord2D
triangular_lattice_displacement(const std::vector<space_t> &scalars,
                                const tileidx_t x, const bool even_x,
                                const tileidx_t y) {
  return construct_coord_2D(scalars[0] * (x - 1 * !even_x) / 2, scalars[1] * y);
}

// Odd rows are offset by half a column
inline Coord2D
hexagonal_lattice_displacement(const std::vector<space_t> &scalars,
                               const tileidx_t x, const tileidx_t y,
                               const bool even_y) {
  return construct_coord_2D(std::fma(scalars[0], x, scalars[1] * !even_y),
                            scalars[2] * y);
}

// Rectangles tile the grid's rectangle exactly: no stagger
inline FaceWrap rectangular_face_wrap(const std::vector<space_t> &scalars,
                                      const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx, scalars[1] * ny, 0., 0., true};
}

// Two triangles per rectangle (positions 2 i and 2 i + 1 share its origin):
// the rectangles tile the grid's rectangle exactly, no stagger. The x
// dimension is even (check_face_dimensions) except on a single-tile face,
// whose images are no translations by the period (not wrappable).
inline FaceWrap triangular_face_wrap(const std::vector<space_t> &scalars,
                                     const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx / 2, scalars[1] * ny, 0., 0., evenTix(nx)};
}

// Hexagons of side a: columns sqrt(3) a apart, odd rows offset by half a
// column, rows 3 a / 2 apart with the hexagons' points reaching a / 2 into the
// neighboring rows. Along x the offset rows extend half a column beyond the
// period, along y the outer points half a side. The y dimension is even
// (check_face_dimensions) except on a single-tile face, whose row shift flips
// the row offset (not wrappable).
inline FaceWrap hexagonal_face_wrap(const std::vector<space_t> &scalars,
                                    const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx, scalars[2] * ny, scalars[1], scalars[2] / 3,
          evenTix(ny)};
}

// Whether a face lattice of nx by ny tiles can be built: any angle can (tiles
// and lattice turn clockwise together, so a grid at an angle is the grid at 0
// turned rigidly about its origin). Triangle and hexagon tiles alternate with
// the parity of one face axis (x for triangles, y for hexagons), whose
// dimension must be even except on a single-tile face.
inline bool check_face_dimensions(const tileidx_t nx, const tileidx_t ny,
                                  const TILE_SHAPE face_shape) {
  const bool single_tile = nx + ny <= 2;
  switch (face_shape) {
  case TILE_SHAPE::RECTANGLE:
    return true;

  case TILE_SHAPE::TRIANGLE:
    return single_tile || evenTix(nx);

  case TILE_SHAPE::HEXAGON:
    return single_tile || evenTix(ny);

  default:
    // The cached tile creator was validated when it was initialized
    assert(false && "Invalid tile shape");
    return false;
  }
}

} // namespace sapi

#endif
