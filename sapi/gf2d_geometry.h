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

/**
 * @file gf2d_geometry.h
 * @brief The 2D grid functor implementations: shifted origins, wrap geometry
 * and tile creation of the rectangle, triangle and hexagon grids.
 *
 * Part of the dimension-aware layer of the grid functors: the dispatchers of
 * `gf_geometry.h` call the `*_2D` functions here, and the 3D counterparts are
 * in `gf3d_geometry.h`. The face lattice they rely on (spacing,
 * displacements, periods and the terms grid position, parity, stagger) is in
 * `gf2d_lattice.h`.
 *
 * The grid rotation convention is the one of the tiles: a grid at angle
 * `alpha` is turned clockwise by `alpha` about its origin (2D
 * `rotate_displacement`, exact at multiples of 90 degrees), and the tiles
 * take the same angle plus their own offset. A turned grid stores the
 * `(cos, sin)` of the angle in `helper_vectors_[0]` of its
 * `ShiftedOriginCreator`; a grid at angle 0 stores none.
 *
 * @ingroup grids
 */

#include <cassert>
#include <vector>

#include "coordinate_geometry.h"
#include "gf2d_lattice.h"
#include "grid_functors.h"
#include "tile.h"
#include "tile2d_geometry.h"

namespace sapi {
/**
 * @brief Checks the tile parameters once and initializes the shifted origin
 * creator of a 2D shape.
 *
 * Sets `helper_scalars_` to the face lattice scalars (`face_lattice_scalars`)
 * and, unless the angle is 0, `helper_vectors_` to the single `(cos, sin)` of
 * the grid angle (`create_angular_offset`).
 *
 * @param[in,out] soc creator whose `shape_` is set; its helpers are filled
 * @param side_lengths side lengths of the tile shape
 * @param angular_offsets angular offsets in degrees, at most one: the grid
 * angle, turning the grid clockwise
 * @throws std::invalid_argument if the shape, the side lengths or the angular
 * offsets are invalid (`validate_tile_parameters_2D`).
 * @ingroup grids
 */
inline void initialize_shifted_origin_creator_2D(
    ShiftedOriginCreator<Coord2D> &soc,
    const std::vector<space_t> &side_lengths,
    const std::vector<space_t> &angular_offsets) {
  const space_t angular_offset =
      validate_tile_parameters_2D(soc.shape_, side_lengths, angular_offsets);
  soc.helper_scalars_ = face_lattice_scalars(soc.shape_, side_lengths);
  if (angular_offset != 0)
    soc.helper_vectors_.resize(1, create_angular_offset(angular_offset));
}

/**
 * @brief Adds a face lattice displacement, turned with the grid if the grid is
 * turned, to the grid origin.
 *
 * @param grid_origin origin of the grid
 * @param displacement displacement from the grid origin before the rotation
 * @param soc shifted origin creator holding the rotation, if any
 * @return `grid_origin` plus the displacement turned clockwise by the grid
 * angle (not turned when `soc.helper_vectors_` is empty)
 * @ingroup grids
 */
inline Coord2D turned_origin_2D(const Coord2D &grid_origin,
                                const Coord2D &displacement,
                                const ShiftedOriginCreator<Coord2D> &soc) {
  if (!soc.helper_vectors_.empty())
    return grid_origin +
           rotate_displacement(displacement, soc.helper_vectors_[0]);
  else
    return grid_origin + displacement;
}

/**
 * @brief Origin of the rectangle at a grid position.
 *
 * @param grid_origin origin of the grid
 * @param grid_position position `(x, y)` of the tile
 * @param soc shifted origin creator of a rectangle grid
 * @return the turned lattice origin (`rectangular_lattice_displacement`)
 * @see create_shifted_origin_2D
 * @ingroup grids
 */
inline Coord2D
create_shifted_rectangular_origin(const Coord2D &grid_origin,
                                  const GridPosition<Coord2D> &grid_position,
                                  const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_origin_2D(grid_origin,
                          rectangular_lattice_displacement(soc.helper_scalars_,
                                                           grid_position[0],
                                                           grid_position[1]),
                          soc);
}

/**
 * @brief Origin of the triangle at a grid position.
 *
 * @param grid_origin origin of the grid
 * @param grid_position position `(x, y)` of the tile
 * @param grid_position_parity parity of the position; the x parity selects the
 * orientation of the triangle within its rectangle
 * @param soc shifted origin creator of a triangle grid
 * @return the turned lattice origin (`triangular_lattice_displacement`)
 * @see create_shifted_origin_2D
 * @ingroup grids
 */
inline Coord2D create_shifted_triangular_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_origin_2D(grid_origin,
                          triangular_lattice_displacement(
                              soc.helper_scalars_, grid_position[0],
                              grid_position_parity[0], grid_position[1]),
                          soc);
}

/**
 * @brief Origin of the hexagon at a grid position.
 *
 * @param grid_origin origin of the grid
 * @param grid_position position `(x, y)` of the tile
 * @param grid_position_parity parity of the position; the y parity selects the
 * row offset
 * @param soc shifted origin creator of a hexagon grid
 * @return the turned lattice origin (`hexagonal_lattice_displacement`)
 * @see create_shifted_origin_2D
 * @ingroup grids
 */
inline Coord2D create_shifted_hexagonal_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_origin_2D(
      grid_origin,
      hexagonal_lattice_displacement(soc.helper_scalars_, grid_position[0],
                                     grid_position[1], grid_position_parity[1]),
      soc);
}

/**
 * @brief Period vectors along the grid axes, turned with the grid like the
 * origins.
 *
 * @param soc shifted origin creator holding the rotation, if any
 * @param face_wrap periods, staggers and wraps before the rotation
 * @return the wrap geometry: the periods `(period_x, 0)` and `(0, period_y)`
 * turned clockwise by the grid angle, the staggers and `wraps_` of
 * `face_wrap`
 * @ingroup grids
 */
inline WrapGeometry<Coord2D>
turned_wrap_geometry_2D(const ShiftedOriginCreator<Coord2D> &soc,
                        const FaceWrap &face_wrap) {
  WrapGeometry<Coord2D> wg{
      .periods_ = {construct_coord_2D(face_wrap.period_x, 0.),
                   construct_coord_2D(0., face_wrap.period_y)},
      .staggers_ = {face_wrap.stagger_x, face_wrap.stagger_y},
      .wraps_ = face_wrap.wraps};
  if (!soc.helper_vectors_.empty())
    for (auto &period : wg.periods_)
      period = rotate_displacement(period, soc.helper_vectors_[0]);
  return wg;
}

/**
 * @brief The wrap geometry of a rectangle grid: the face lattice's periods,
 * staggers and wraps (`rectangular_face_wrap`), turned with the grid.
 *
 * @param grid_dimensions number of tiles along each axis
 * @param soc shifted origin creator of a rectangle grid
 * @return the wrap geometry
 * @see wrap_geometry_2D
 * @ingroup grids
 */
inline WrapGeometry<Coord2D>
rectangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                          const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(
      soc, rectangular_face_wrap(soc.helper_scalars_, grid_dimensions[0],
                                 grid_dimensions[1]));
}

/**
 * @brief The wrap geometry of a triangle grid: the face lattice's periods,
 * staggers and wraps (`triangular_face_wrap`), turned with the grid.
 *
 * @param grid_dimensions number of tiles along each axis
 * @param soc shifted origin creator of a triangle grid
 * @return the wrap geometry
 * @see wrap_geometry_2D
 * @ingroup grids
 */
inline WrapGeometry<Coord2D>
triangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                         const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(soc, triangular_face_wrap(soc.helper_scalars_,
                                                           grid_dimensions[0],
                                                           grid_dimensions[1]));
}

/**
 * @brief The wrap geometry of a hexagon grid: the face lattice's periods,
 * staggers and wraps (`hexagonal_face_wrap`), turned with the grid.
 *
 * @param grid_dimensions number of tiles along each axis
 * @param soc shifted origin creator of a hexagon grid
 * @return the wrap geometry
 * @see wrap_geometry_2D
 * @ingroup grids
 */
inline WrapGeometry<Coord2D>
hexagonal_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                        const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(soc, hexagonal_face_wrap(soc.helper_scalars_,
                                                          grid_dimensions[0],
                                                          grid_dimensions[1]));
}

/**
 * @brief Initializes the cached tile creator of a rectangle grid.
 *
 * @param[in,out] ctc creator to fill
 * @param side_lengths side lengths of the tile, validated
 * @param angular_offset grid angle in degrees, validated
 * @post `ctc.angular_offsets_` holds one angle, the grid angle.
 * @ingroup grids
 */
inline void initialize_rectangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                       const std::vector<space_t> &side_lengths,
                                       const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset);
}

/**
 * @brief Initializes the cached tile creator of a triangle grid.
 *
 * @param[in,out] ctc creator to fill
 * @param side_lengths side lengths of the tile, validated
 * @param angular_offset grid angle in degrees, validated
 * @post `ctc.angular_offsets_` holds two angles: the grid angle for the
 * triangles at even x and the grid angle plus 180 for their partners at odd x
 * (see `create_triangle`).
 * @ingroup grids
 */
inline void initialize_triangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                      const std::vector<space_t> &side_lengths,
                                      const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(2);
  ctc.angular_offsets_[0] = angular_offset;
  ctc.angular_offsets_[1] = angular_offset + 180;
}

/**
 * @brief Initializes the cached tile creator of a hexagon grid.
 *
 * @param[in,out] ctc creator to fill
 * @param side_lengths side lengths of the tile, validated
 * @param angular_offset grid angle in degrees, validated
 * @post `ctc.angular_offsets_` holds one angle, the grid angle plus 30: the
 * hexagon's own turn that sets its edges vertical, matching the lattice.
 * @ingroup grids
 */
inline void initialize_hexagonal_ctc(CachedTileCreator<Coord2D> &ctc,
                                     const std::vector<space_t> &side_lengths,
                                     const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset + 30);
}

/**
 * @brief Checks the tile parameters once and initializes the cached tile
 * creator of a 2D shape.
 *
 * The switch on the shape forwards to `initialize_rectangular_ctc`,
 * `initialize_triangular_ctc` or `initialize_hexagonal_ctc`.
 *
 * @param[in,out] ctc creator whose `shape_` is set; its side lengths and
 * angular offsets are filled
 * @param side_lengths side lengths of the tile shape
 * @param angular_offsets angular offsets in degrees, at most one: the grid
 * angle
 * @throws std::invalid_argument if the shape, the side lengths or the angular
 * offsets are invalid (`validate_tile_parameters_2D`).
 * @ingroup grids
 */
inline void
initialize_cached_tile_creator_2D(CachedTileCreator<Coord2D> &ctc,
                                  const std::vector<space_t> &side_lengths,
                                  const std::vector<space_t> &angular_offsets) {
  const space_t angular_offset =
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

/**
 * @brief Creates the rectangle tile of a grid position.
 *
 * @param tile_origin origin of the tile
 * @param ctc cached tile creator of a rectangle grid
 * @return the rectangle with the creator's side lengths and angle
 * @see create_tile_2D
 * @ingroup grids
 */
inline Tile<Coord2D> create_rectangle(const Coord2D &tile_origin,
                                      const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::RECTANGLE, tile_origin, ctc.side_lengths_,
                       ctc.angular_offsets_);
}

/**
 * @brief Creates the triangle tile of a grid position.
 *
 * @param tile_origin origin of the tile
 * @param grid_position_parity parity of the position: at even x the triangle
 * takes the first angle of the creator, at odd x the second (turned by 180)
 * @param ctc cached tile creator of a triangle grid
 * @return the triangle with the creator's side lengths
 * @see create_tile_2D
 * @ingroup grids
 */
inline Tile<Coord2D>
create_triangle(const Coord2D &tile_origin,
                const GridPositionParity<Coord2D> &grid_position_parity,
                const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::TRIANGLE, tile_origin, ctc.side_lengths_,
                       {grid_position_parity[0] ? ctc.angular_offsets_[0]
                                                : ctc.angular_offsets_[1]});
}

/**
 * @brief Creates the hexagon tile of a grid position.
 *
 * @param tile_origin origin of the tile
 * @param ctc cached tile creator of a hexagon grid
 * @return the hexagon with the creator's side length and angle
 * @see create_tile_2D
 * @ingroup grids
 */
inline Tile<Coord2D> create_hexagon(const Coord2D &tile_origin,
                                    const CachedTileCreator<Coord2D> &ctc) {
  return Tile<Coord2D>(TILE_SHAPE::HEXAGON, tile_origin, ctc.side_lengths_,
                       ctc.angular_offsets_);
}

/**
 * @brief The wrap geometry of a 2D grid: shape dispatch to
 * `rectangular_wrap_geometry`, `triangular_wrap_geometry` or
 * `hexagonal_wrap_geometry`.
 *
 * @param grid_dimensions number of tiles along each axis
 * @param soc shifted origin creator of the grid
 * @return the periods, staggers and wraps of the grid, turned with it
 * @pre `soc.shape_` is a 2D shape (validated when the creator was
 * initialized; asserted otherwise, returning a default wrap geometry)
 * @ingroup grids
 */
inline WrapGeometry<Coord2D>
wrap_geometry_2D(const GridPosition<Coord2D> &grid_dimensions,
                 const ShiftedOriginCreator<Coord2D> &soc) {
  switch (soc.shape_) {
  case TILE_SHAPE::RECTANGLE:
    return rectangular_wrap_geometry(grid_dimensions, soc);

  case TILE_SHAPE::TRIANGLE:
    return triangular_wrap_geometry(grid_dimensions, soc);

  case TILE_SHAPE::HEXAGON:
    return hexagonal_wrap_geometry(grid_dimensions, soc);

  default:
    assert(false && "Invalid tile shape");
    return {};
  }
}

/**
 * @brief The origin of the tile at a grid position of a 2D grid: shape
 * dispatch to `create_shifted_rectangular_origin`,
 * `create_shifted_triangular_origin` or `create_shifted_hexagonal_origin`.
 *
 * @param grid_origin origin of the grid
 * @param grid_position position `(x, y)` of the tile
 * @param grid_position_parity parity of the position
 * @param soc shifted origin creator of the grid
 * @return the origin of the tile, turned with the grid
 * @pre `soc.shape_` is a 2D shape (validated when the creator was
 * initialized; asserted otherwise, returning `grid_origin`)
 * @ingroup grids
 */
inline Coord2D create_shifted_origin_2D(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  switch (soc.shape_) {
  case TILE_SHAPE::RECTANGLE:
    return create_shifted_rectangular_origin(grid_origin, grid_position, soc);

  case TILE_SHAPE::TRIANGLE:
    return create_shifted_triangular_origin(grid_origin, grid_position,
                                            grid_position_parity, soc);

  case TILE_SHAPE::HEXAGON:
    return create_shifted_hexagonal_origin(grid_origin, grid_position,
                                           grid_position_parity, soc);

  default:
    assert(false && "Invalid tile shape");
    return grid_origin;
  }
}

/**
 * @brief Creates the tile of a grid position of a 2D grid: shape dispatch to
 * `create_rectangle`, `create_triangle` or `create_hexagon`.
 *
 * @param tile_origin origin of the tile
 * @param grid_position_parity parity of the position
 * @param ctc cached tile creator of the grid
 * @return the tile
 * @pre `ctc.shape_` is a 2D shape (validated when the creator was
 * initialized; asserted otherwise, returning a default tile)
 * @ingroup grids
 */
inline Tile<Coord2D>
create_tile_2D(const Coord2D &tile_origin,
               const GridPositionParity<Coord2D> &grid_position_parity,
               const CachedTileCreator<Coord2D> &ctc) {
  switch (ctc.shape_) {
  case TILE_SHAPE::RECTANGLE:
    return create_rectangle(tile_origin, ctc);

  case TILE_SHAPE::TRIANGLE:
    return create_triangle(tile_origin, grid_position_parity, ctc);

  case TILE_SHAPE::HEXAGON:
    return create_hexagon(tile_origin, ctc);

  default:
    assert(false && "Invalid tile shape");
    return Tile<Coord2D>{};
  }
}
} // namespace sapi

#endif
