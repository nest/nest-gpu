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

/**
 * @file gf3d_geometry.h
 * @brief The 3D grid functor implementations: shifted origins, wrap geometry
 * and tile creation of the box, triangular prism and hexagonal prism grids.
 *
 * Part of the dimension-aware layer of the grid functors: the dispatchers of
 * `gf_geometry.h` call the `*_3D` functions here, and the 2D counterparts are
 * in `gf2d_geometry.h`.
 *
 * A 3D grid stacks the 2D face lattice of the prisms' face shape
 * (`gf2d_lattice.h`: box over rectangle, triangular prism over triangle,
 * hexagonal prism over hexagon) along z: layers are one prism height apart,
 * and the face lattice is the same in every layer. A position's origin is the
 * face displacement of `(x, y)` plus `z` times the height along z. The face
 * lattice's terms (grid position, parity, period, stagger) are defined in
 * `gf2d_lattice.h`; the face dimension rules apply to x and y only, and any
 * number of layers is valid.
 *
 * Rotation: the whole grid is turned by `R = Rz(alpha) Ry(beta) Rx(gamma)`
 * about the grid origin, with up to three real angles in degrees (missing
 * ones 0). `R` is intrinsic z-y'-x''; each angle turns clockwise seen from
 * the positive end of its axis. `rotate_displacement` places a body with
 * `R^T`, so every angle is a clockwise turn about its axis, applied about
 * fixed axes in the order z, y, x (clockwise like the 2D grids; with `alpha`
 * alone it matches the 2D turn). The rows of `R` are stored in
 * `helper_vectors_` of the `ShiftedOriginCreator` only when an angle is
 * nonzero. Every prism takes the
 * grid's angles with the 2D tile's offset about its own axis added to alpha
 * (triangle partners 180, hexagons 30): placed with `R^T`, a turn about the
 * own axis by `Rz(offset)` followed by the placement is the matrix
 * `Rz(offset) R = Rz(alpha + offset) Ry(beta) Rx(gamma)`, so the grid at any
 * angles is the grid at 0 turned rigidly, and no angle needs a rule.
 *
 * @ingroup grids
 */

#include <cassert>
#include <vector>

#include "coordinate_geometry.h"
#include "gf2d_lattice.h"
#include "grid_functors.h"
#include "tile.h"
#include "tile3d_geometry.h"

namespace sapi {
/**
 * @brief Checks the tile parameters once and initializes the shifted origin
 * creator of a 3D shape.
 *
 * Sets `helper_scalars_` to the face lattice scalars (`face_lattice_scalars`
 * of the prism's face shape and face lengths) followed by the layer height,
 * and, unless every angle is 0, `helper_vectors_` to the three rows of `R`
 * (`create_rotation_3D`).
 *
 * @param[in,out] soc creator whose `shape_` is set; its helpers are filled
 * @param side_lengths side lengths of the prism: the face lengths followed by
 * the height (see `validate_tile_parameters_3D`)
 * @param angular_offsets up to three angles in degrees (alpha, beta, gamma),
 * missing ones 0
 * @throws std::invalid_argument if the shape, the side lengths or the angular
 * offsets are invalid (`validate_tile_parameters_3D`).
 * @ingroup grids
 */
inline void initialize_shifted_origin_creator_3D(
    ShiftedOriginCreator<Coord3D> &soc,
    const std::vector<space_t> &side_lengths,
    const std::vector<space_t> &angular_offsets) {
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

/**
 * @brief Adds a face lattice displacement in layer `z`, turned with the grid
 * if the grid is turned, to the grid origin.
 *
 * @param grid_origin origin of the grid
 * @param face_displacement displacement of the face lattice position from the
 * grid origin before the rotation
 * @param z layer index
 * @param soc shifted origin creator holding the layer height (the last
 * scalar) and the rows of `R`, if any
 * @return `grid_origin` plus the displacement `(face_displacement, height z)`
 * placed with `R^T` (not turned when `soc.helper_vectors_` is empty)
 * @ingroup grids
 */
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

/**
 * @brief The origin of the tile at a grid position of a 3D grid.
 *
 * The origin is the face displacement of `(x, y)` (the rectangular,
 * triangular or hexagonal lattice of the prism's face) plus `z` times the
 * height along z, turned about the grid origin by `R`.
 *
 * @param grid_origin origin of the grid
 * @param grid_position position `(x, y, z)` of the tile
 * @param grid_position_parity parity of the position; only x (triangular
 * prisms) and y (hexagonal prisms) are used
 * @param soc shifted origin creator of the grid
 * @return the origin of the tile
 * @pre `soc.shape_` is a 3D shape (validated when the creator was
 * initialized; asserted otherwise, returning `grid_origin`)
 * @ingroup grids
 */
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

/**
 * @brief The wrap geometry of a 3D grid.
 *
 * The x and y periods and staggers are those of the face lattice, so the
 * staggers depend on the face shape: boxes and triangular prisms have none
 * (`rectangular_face_wrap`, `triangular_face_wrap`), while hexagonal prisms
 * extend half a column beyond the x period and half a side beyond the y period
 * (`hexagonal_face_wrap`). The z period is the height times the number of
 * layers, with no stagger: the prisms fill their layers exactly. The periods
 * are turned with the grid, so the three stay mutually orthogonal. `wraps_` is
 * the face's: a single-tile triangle or hexagon face refuses edge wrap at any
 * number of layers.
 *
 * @param grid_dimensions number of tiles along each axis
 * @param soc shifted origin creator of the grid
 * @return the periods, staggers and wraps of the grid
 * @pre `soc.shape_` is a 3D shape (validated when the creator was
 * initialized; asserted otherwise, leaving a zero face wrap that does not
 * wrap)
 * @ingroup grids
 */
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

/**
 * @brief Checks the tile parameters once and initializes the cached tile
 * creator of a 3D shape.
 *
 * Stores the side lengths and the prisms' angles as described at
 * `CachedTileCreator::angular_offsets_`: the grid's angles with the 2D tile's
 * offset added to alpha (box 0, hexagonal prism 30), and for the triangular
 * prism a second triple (alpha + 180, the same beta and gamma) for the odd x
 * positions.
 *
 * @param[in,out] ctc creator whose `shape_` is set; its side lengths and
 * angular offsets (one triple, two for the triangular prism) are filled
 * @param side_lengths side lengths of the prism: the face lengths followed by
 * the height
 * @param angular_offsets up to three angles in degrees (alpha, beta, gamma),
 * missing ones 0
 * @throws std::invalid_argument if the shape, the side lengths or the angular
 * offsets are invalid (`validate_tile_parameters_3D`).
 * @ingroup grids
 */
inline void
initialize_cached_tile_creator_3D(CachedTileCreator<Coord3D> &ctc,
                                  const std::vector<space_t> &side_lengths,
                                  const std::vector<space_t> &angular_offsets) {
  const TileAngles3D angles =
      validate_tile_parameters_3D(ctc.shape_, side_lengths, angular_offsets);
  ctc.side_lengths_ = side_lengths;

  const space_t base = ctc.shape_ == TILE_SHAPE::HEXAGONAL_PRISM ? 30 : 0;
  ctc.angular_offsets_ = {angles[0] + base, angles[1], angles[2]};
  if (ctc.shape_ == TILE_SHAPE::TRIANGULAR_PRISM)
    ctc.angular_offsets_.insert(ctc.angular_offsets_.end(),
                                {angles[0] + 180, angles[1], angles[2]});
}

/**
 * @brief Creates the tile of a grid position of a 3D grid.
 *
 * The triangular prism at an odd x position takes the second angle triple;
 * every other prism takes the first.
 *
 * @param tile_origin origin of the tile
 * @param grid_position_parity parity of the position; only x is used, by the
 * triangular prism
 * @param ctc cached tile creator of the grid
 * @return the prism with the creator's side lengths and angles
 * @ingroup grids
 */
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
                       std::vector<space_t>(first, first + 3));
}
} // namespace sapi

#endif
