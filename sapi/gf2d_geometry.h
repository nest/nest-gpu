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
#include "gf2d_lattice.h"
#include "grid_functors.h"
#include "tile.h"
#include "tile2d_geometry.h"

namespace sapi {
// Checks the tile parameters once and initializes the shifted origin creator
// of the 2D shape: the face lattice spacing, and the (cos, sin) of the angle
// unless it is 0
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

// A face lattice displacement turned with the grid (if turned) from the grid
// origin
inline Coord2D turned_origin_2D(const Coord2D &grid_origin,
                                const Coord2D &displacement,
                                const ShiftedOriginCreator<Coord2D> &soc) {
  if (!soc.helper_vectors_.empty())
    return grid_origin +
           rotate_displacement(displacement, soc.helper_vectors_[0]);
  else
    return grid_origin + displacement;
}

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

// Period vectors along the grid axes, turned with the grid like the origins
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

// The face lattice's periods, staggers and wraps (see the *_face_wrap
// functions in gf2d_lattice.h), turned with the grid
inline WrapGeometry<Coord2D>
rectangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                          const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(
      soc, rectangular_face_wrap(soc.helper_scalars_, grid_dimensions[0],
                                 grid_dimensions[1]));
}

inline WrapGeometry<Coord2D>
triangular_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                         const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(soc, triangular_face_wrap(soc.helper_scalars_,
                                                           grid_dimensions[0],
                                                           grid_dimensions[1]));
}

inline WrapGeometry<Coord2D>
hexagonal_wrap_geometry(const GridPosition<Coord2D> &grid_dimensions,
                        const ShiftedOriginCreator<Coord2D> &soc) {
  return turned_wrap_geometry_2D(soc, hexagonal_face_wrap(soc.helper_scalars_,
                                                          grid_dimensions[0],
                                                          grid_dimensions[1]));
}

inline void initialize_rectangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                       const std::vector<space_t> &side_lengths,
                                       const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset);
}

inline void initialize_triangular_ctc(CachedTileCreator<Coord2D> &ctc,
                                      const std::vector<space_t> &side_lengths,
                                      const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(2);
  ctc.angular_offsets_[0] = angular_offset;
  ctc.angular_offsets_[1] = angular_offset + 180;
}

inline void initialize_hexagonal_ctc(CachedTileCreator<Coord2D> &ctc,
                                     const std::vector<space_t> &side_lengths,
                                     const space_t angular_offset) {
  ctc.side_lengths_ = side_lengths;
  ctc.angular_offsets_.resize(1, angular_offset + 30);
}

// Checks the tile parameters once and initializes the cached tile creator of
// the 2D shape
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

// Shape dispatch of the 2D grid functor queries (see gf_geometry.h)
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
