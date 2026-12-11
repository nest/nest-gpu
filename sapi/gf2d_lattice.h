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

/**
 * @file gf2d_lattice.h
 * @brief The face lattice: the origin spacing, displacements, edge-wrap
 * periods and dimension rules that the 2D and the 3D grid functors share.
 *
 * The face lattice is the lattice of the 2D tiles of a grid. A 2D grid is one
 * face lattice; a 3D grid stacks it along z under its prisms, one layer per
 * prism height (`gf3d_geometry.h`), so the prisms of every layer sit over the
 * same lattice of their 2D face shape (box over rectangle, triangular prism
 * over triangle, hexagonal prism over hexagon). Everything here is therefore
 * written once for the face and called by `gf2d_geometry.h` and
 * `gf3d_geometry.h`. It is a separate header because `grid_functors.h`
 * includes both grid geometry headers, so sharing these functions through
 * `gf2d_geometry.h` made an include cycle.
 *
 * Terms used in this file:
 * - A grid position `(x, y)` is the pair of integer tile indexes of a tile
 *   along the grid axes; its parity is whether each index is even (`evenTix`).
 * - The face lattice is given before the grid's rotation: displacements are
 *   measured from the grid origin along the unturned grid axes, and the grid
 *   functors turn them with the grid. Tiles and lattice turn clockwise
 *   together (see `rotate_displacement`), so a grid at any angle is the grid
 *   at angle 0 turned rigidly about its origin and no angle needs a rule;
 *   only the dimensions do (see `check_face_dimensions`).
 * - The lattice scalars are the spacings that `face_lattice_scalars` derives
 *   from the face lengths, stored in `ShiftedOriginCreator::helper_scalars_`.
 * - Under edge wrap, the period of an axis is the displacement between a tile
 *   and its image one grid length away, and the stagger is how far the tiles
 *   extend beyond one period along it (see `FaceWrap`, `WrapGeometry`).
 * - Triangles come in two orientations that alternate with the parity of x
 *   (two triangles per rectangle), and hexagon rows alternate with the parity
 *   of y (odd rows are offset by half a column).
 *
 * @ingroup grids
 */

#include <cassert>
#include <cmath>
#include <vector>

#include "coordinates.h"
#include "enum_store.h"
#include "numerics.h"
#include "sapi_config.h"

namespace sapi {
/**
 * @brief Edge-wrap periods and staggers of a face lattice along its x and y
 * axes, before the grid's rotation.
 *
 * Made by the `*_face_wrap` functions and turned with the grid into a
 * `WrapGeometry` by the grid functors.
 *
 * @see WrapGeometry
 * @ingroup grids
 */
struct FaceWrap {
  space_t period_x;  /**< Period along x. */
  space_t period_y;  /**< Period along y. */
  space_t stagger_x; /**< Stagger along x. */
  space_t stagger_y; /**< Stagger along y. */
  /** False where the images are no translations by the periods. */
  bool wraps;
};

/**
 * @brief Origin spacing of the face lattice from the face lengths.
 *
 * Rectangles and triangles give `{x_length, y_length}`: the lengths of the
 * rectangle that holds the tile (`y_length = x_length` for one length).
 * Hexagons of side `side_length` give
 * `{sqrt(3) side_length, sqrt(3) side_length / 2, 3 side_length / 2}`: the
 * column spacing, half of it (the offset of the odd rows), and the row
 * spacing (a neighboring center in the next row is two triangle heights
 * away).
 *
 * @param face_shape 2D shape of the face, `RECTANGLE`, `TRIANGLE` or `HEXAGON`
 * @param face_lengths face lengths: one or two for rectangles and triangles,
 * exactly one (the side) for hexagons, as the 2D tile takes them
 * @return the lattice scalars, 3 for hexagons and 2 otherwise
 * @ingroup grids
 */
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

/**
 * @brief Displacement of face lattice position `(x, y)` of a rectangle grid
 * from the grid origin, before the grid's rotation.
 *
 * @param scalars lattice scalars from `face_lattice_scalars`, at least 2
 * @param x tile index along x
 * @param y tile index along y
 * @return `(scalars[0] x, scalars[1] y)`
 * @ingroup grids
 */
inline Coord2D
rectangular_lattice_displacement(const std::vector<space_t> &scalars,
                                 const tileidx_t x, const tileidx_t y) {
  return construct_coord_2D(scalars[0] * x, scalars[1] * y);
}

/**
 * @brief Displacement of face lattice position `(x, y)` of a triangle grid
 * from the grid origin, before the grid's rotation.
 *
 * Positions `2 i` and `2 i + 1` along x share the origin of rectangle `i`
 * (the two triangles of a rectangle).
 *
 * @param scalars lattice scalars from `face_lattice_scalars`, at least 2
 * @param x tile index along x
 * @param even_x whether `x` is even
 * @param y tile index along y
 * @return `(scalars[0] (x - 1 for odd x) / 2, scalars[1] y)`
 * @ingroup grids
 */
inline Coord2D
triangular_lattice_displacement(const std::vector<space_t> &scalars,
                                const tileidx_t x, const bool even_x,
                                const tileidx_t y) {
  return construct_coord_2D(scalars[0] * (x - 1 * !even_x) / 2, scalars[1] * y);
}

/**
 * @brief Displacement of face lattice position `(x, y)` of a hexagon grid
 * from the grid origin, before the grid's rotation.
 *
 * Odd rows are offset by half a column.
 *
 * @param scalars lattice scalars from `face_lattice_scalars`, at least 3
 * @param x tile index along x
 * @param y tile index along y
 * @param even_y whether `y` is even
 * @return `(scalars[0] x + scalars[1] (1 for odd y), scalars[2] y)`
 * @ingroup grids
 */
inline Coord2D
hexagonal_lattice_displacement(const std::vector<space_t> &scalars,
                               const tileidx_t x, const tileidx_t y,
                               const bool even_y) {
  return construct_coord_2D(std::fma(scalars[0], x, scalars[1] * !even_y),
                            scalars[2] * y);
}

/**
 * @brief Edge-wrap periods of a rectangle face.
 *
 * Rectangles tile the grid's rectangle exactly: no stagger, and the grid
 * always wraps.
 *
 * @param scalars lattice scalars from `face_lattice_scalars`
 * @param nx number of tiles along x
 * @param ny number of tiles along y
 * @return the periods `scalars[0] nx` and `scalars[1] ny`
 * @ingroup grids
 */
inline FaceWrap rectangular_face_wrap(const std::vector<space_t> &scalars,
                                      const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx, scalars[1] * ny, 0., 0., true};
}

/**
 * @brief Edge-wrap periods of a triangle face.
 *
 * Two triangles per rectangle (positions `2 i` and `2 i + 1` share its
 * origin): the rectangles tile the grid's rectangle exactly, no stagger. The
 * x dimension is even (see `check_face_dimensions`) except on a single-tile
 * face, whose images are no translations by the period, so it is not
 * wrappable.
 *
 * @param scalars lattice scalars from `face_lattice_scalars`
 * @param nx number of tiles along x
 * @param ny number of tiles along y
 * @return the periods `scalars[0] nx / 2` and `scalars[1] ny`, no stagger;
 * `wraps` is whether `nx` is even
 * @ingroup grids
 */
inline FaceWrap triangular_face_wrap(const std::vector<space_t> &scalars,
                                     const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx / 2, scalars[1] * ny, 0., 0., evenTix(nx)};
}

/**
 * @brief Edge-wrap periods and staggers of a hexagon face.
 *
 * Hexagons of side `side_length`: columns `sqrt(3) side_length` apart, odd rows
 * offset by half a column, rows `3 side_length / 2` apart with the hexagons'
 * points reaching `side_length / 2` into the neighboring rows. Along x the
 * offset rows extend half a column beyond the period, along y the outer
 * points half a side. The y dimension is even (see `check_face_dimensions`)
 * except on a single-tile face, whose row shift flips the row offset, so it
 * is not wrappable.
 *
 * @param scalars lattice scalars from `face_lattice_scalars`
 * @param nx number of tiles along x
 * @param ny number of tiles along y
 * @return the periods `scalars[0] nx` and `scalars[2] ny`, the staggers
 * `scalars[1]` (half a column) and `scalars[2] / 3` (half a side); `wraps` is
 * whether `ny` is even
 * @ingroup grids
 */
inline FaceWrap hexagonal_face_wrap(const std::vector<space_t> &scalars,
                                    const tileidx_t nx, const tileidx_t ny) {
  return {scalars[0] * nx, scalars[2] * ny, scalars[1], scalars[2] / 3,
          evenTix(ny)};
}

/**
 * @brief Whether a face lattice of `nx` by `ny` tiles can be built.
 *
 * The grid's angles need no rule: a grid at any angle is the grid at angle 0
 * turned rigidly (see the file block), so only the dimensions are checked.
 * Triangle and hexagon tiles alternate with the parity of one face axis (x
 * for triangles, y for hexagons), whose dimension must be even except on a
 * single-tile face (`nx + ny <= 2`). The other axis of the face has no rule. A
 * 3D grid applies these rules to its face dimensions only: the z dimension
 * has no parity, so any number of layers is valid.
 *
 * @param nx number of tiles along x
 * @param ny number of tiles along y
 * @param face_shape 2D shape of the face, `RECTANGLE`, `TRIANGLE` or `HEXAGON`
 * @return whether the dimensions are valid for the shape
 * @pre `face_shape` is one of the three face shapes (validated when the tile
 * creator was initialized; asserted otherwise)
 * @ingroup grids
 */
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
