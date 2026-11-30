/*
 *  gf3d_geometry.h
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

#ifndef GF3D_GEOMETRY_H
#define GF3D_GEOMETRY_H

#include <cassert>
#include <vector>

#include "coordinate_geometry.h"
#include "gf2d_lattice.h"
#include "grid_functors.h"
#include "tile.h"
#include "tile3d_geometry.h"

// 3D grids: the face lattice of the prisms' 2D face shape (gf2d_lattice.h),
// layers stacked along z one prism height apart, the whole grid turned by
// R = Rz(alpha) Ry(beta) Rx(gamma) about the grid origin (rotate_displacement,
// clockwise like the 2D grids). Every prism takes the grid's angles with the
// 2D tile's offset about its own axis added to alpha (triangle partners 180,
// hexagons 30): placed with R^T, that turn about the own axis is Rz(offset) R,
// so the grid at any angles is the grid at 0 turned rigidly.
namespace sapi {
// The face lattice spacing followed by the layer height; the rows of R unless
// every angle is 0
inline void initialize_shifted_origin_creator_3D(
    ShiftedOriginCreator<Coord3D> &soc,
    const std::vector<space_t> &side_lengths,
    const std::vector<angle_t> &angular_offsets) {
  const TileAngles3D angles =
      validate_tile_parameters_3D(soc.shape_, side_lengths, angular_offsets);
  const PrismDimensions dims = prism_dimensions(soc.shape_, side_lengths);
  soc.helper_scalars_ =
      face_lattice_scalars(face_shape_3D(soc.shape_), dims.face_lengths);
  soc.helper_scalars_.push_back(dims.height);

  if (angles != TileAngles3D{}) {
    const auto rotation = create_rotation_3D(angles[0], angles[1], angles[2]);
    soc.helper_vectors_.assign(rotation.begin(), rotation.end());
  }
}

// A face lattice displacement in layer z, turned with the grid (if turned)
// from the grid origin
inline Coord3D turned_origin_3D(const Coord3D &grid_origin,
                                const Coord2D &face_displacement,
                                const tileidx_t z,
                                const ShiftedOriginCreator<Coord3D> &soc) {
  const Coord3D displacement =
      construct_coord_3D(face_displacement.x_, face_displacement.y_,
                         soc.helper_scalars_.back() * z);
  if (soc.helper_vectors_.empty())
    return grid_origin + displacement;

  return grid_origin +
         rotate_displacement(displacement,
                             Rotation3D(soc.helper_vectors_.data(), 3));
}

inline Coord3D create_shifted_origin_3D(
    const Coord3D &grid_origin, const GridPosition<Coord3D> &grid_position,
    const GridPositionParity<Coord3D> &grid_position_parity,
    const ShiftedOriginCreator<Coord3D> &soc) {
  const auto &scalars = soc.helper_scalars_;
  switch (soc.shape_) {
  case TILE_SHAPE::BOX:
    return turned_origin_3D(grid_origin,
                            rectangular_lattice_displacement(
                                scalars, grid_position[0], grid_position[1]),
                            grid_position[2], soc);

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return turned_origin_3D(grid_origin,
                            triangular_lattice_displacement(
                                scalars, grid_position[0],
                                grid_position_parity[0], grid_position[1]),
                            grid_position[2], soc);

  case TILE_SHAPE::HEXAGONAL_PRISM:
    return turned_origin_3D(grid_origin,
                            hexagonal_lattice_displacement(
                                scalars, grid_position[0], grid_position[1],
                                grid_position_parity[1]),
                            grid_position[2], soc);

  default:
    assert(false && "Invalid tile shape");
    return grid_origin;
  }
}

// The face lattice's periods and staggers, the z period of the layers (no
// stagger: the prisms fill their layers exactly), all turned with the grid
inline WrapGeometry<Coord3D>
wrap_geometry_3D(const GridPosition<Coord3D> &grid_dimensions,
                 const ShiftedOriginCreator<Coord3D> &soc) {
  const auto &scalars = soc.helper_scalars_;
  FaceWrap face_wrap{};
  switch (soc.shape_) {
  case TILE_SHAPE::BOX:
    face_wrap =
        rectangular_face_wrap(scalars, grid_dimensions[0], grid_dimensions[1]);
    break;

  case TILE_SHAPE::TRIANGULAR_PRISM:
    face_wrap =
        triangular_face_wrap(scalars, grid_dimensions[0], grid_dimensions[1]);
    break;

  case TILE_SHAPE::HEXAGONAL_PRISM:
    face_wrap =
        hexagonal_face_wrap(scalars, grid_dimensions[0], grid_dimensions[1]);
    break;

  default:
    assert(false && "Invalid tile shape");
  }

  WrapGeometry<Coord3D> wg{
      .periods_ = {construct_coord_3D(face_wrap.period_x, 0., 0.),
                   construct_coord_3D(0., face_wrap.period_y, 0.),
                   construct_coord_3D(0., 0.,
                                      scalars.back() * grid_dimensions[2])},
      .staggers_ = {face_wrap.stagger_x, face_wrap.stagger_y, 0.},
      .wraps_ = face_wrap.wraps};
  if (!soc.helper_vectors_.empty()) {
    const Rotation3D rotation(soc.helper_vectors_.data(), 3);
    for (auto &period : wg.periods_)
      period = rotate_displacement(period, rotation);
  }
  return wg;
}

// The side lengths and the prisms' angles: the grid's angles with the 2D
// tile's offset added to alpha (box 0, hexagonal prism 30); the triangular
// prism keeps a second triple for the odd x positions (alpha + 180). The
// angles are reduced modulo 360, so the offsets stay within angle_t.
inline void
initialize_cached_tile_creator_3D(CachedTileCreator<Coord3D> &ctc,
                                  const std::vector<space_t> &side_lengths,
                                  const std::vector<angle_t> &angular_offsets) {
  const TileAngles3D angles =
      validate_tile_parameters_3D(ctc.shape_, side_lengths, angular_offsets);
  ctc.side_lengths_ = side_lengths;

  const angle_t base = ctc.shape_ == TILE_SHAPE::HEXAGONAL_PRISM ? 30 : 0;
  ctc.angular_offsets_ = {static_cast<angle_t>(angles[0] + base), angles[1],
                          angles[2]};
  if (ctc.shape_ == TILE_SHAPE::TRIANGULAR_PRISM)
    ctc.angular_offsets_.insert(
        ctc.angular_offsets_.end(),
        {static_cast<angle_t>(angles[0] + 180), angles[1], angles[2]});
}

// The triangular prism at an odd x position takes the second angle triple
inline Tile<Coord3D>
create_tile_3D(const Coord3D &tile_origin,
               const GridPositionParity<Coord3D> &grid_position_parity,
               const CachedTileCreator<Coord3D> &ctc) {
  const auto first =
      ctc.angular_offsets_.begin() +
      (ctc.shape_ == TILE_SHAPE::TRIANGULAR_PRISM && !grid_position_parity[0]
           ? 3
           : 0);
  return Tile<Coord3D>(ctc.shape_, tile_origin, ctc.side_lengths_,
                       std::vector<angle_t>(first, first + 3));
}
} // namespace sapi

#endif
