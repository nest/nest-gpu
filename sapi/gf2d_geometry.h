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

#include <stdexcept>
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
    throw std::invalid_argument("Invalid tile shape");
  }
}

// Shifted origins: the grid origin plus the lattice displacement of the grid
// position, rotated with the grid. Every multiply-add is an explicit std::fma,
// so no free multiply-add is left for the compiler to contract: the result is
// the same at every inlined call site (grid generation, tests), whatever the
// surrounding code.

// grid_origin + R d with the grid rotation (cos, sin) in helper_vectors_[0]:
// (cos dx + sin dy, cos dy - sin dx), as rotate_displacement
inline Coord2D
place_rotated_displacement(const Coord2D &grid_origin,
                           const Coord2D &displacement,
                           const ShiftedOriginCreator<Coord2D> &soc) {
  return construct_coord_2D(
      std::fma(
          soc.helper_vectors_[0].x_, displacement.x_,
          std::fma(soc.helper_vectors_[0].y_, displacement.y_, grid_origin.x_)),
      std::fma(soc.helper_vectors_[0].x_, displacement.y_,
               std::fma(-soc.helper_vectors_[0].y_, displacement.x_,
                        grid_origin.y_)));
}

inline Coord2D
create_shifted_rectangular_origin(const Coord2D &grid_origin,
                                  const GridPosition<Coord2D> &grid_position,
                                  const ShiftedOriginCreator<Coord2D> &soc) {
  const space_t column = static_cast<space_t>(grid_position[0]);
  const space_t row = static_cast<space_t>(grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return place_rotated_displacement(
        grid_origin,
        construct_coord_2D(soc.helper_scalars_[0] * column,
                           soc.helper_scalars_[1] * row),
        soc);
  return construct_coord_2D(
      std::fma(soc.helper_scalars_[0], column, grid_origin.x_),
      std::fma(soc.helper_scalars_[1], row, grid_origin.y_));
}

// Triangles step by half a side along x: side * (k / 2) equals the
// (side * k) / 2 of the lattice exactly, as k / 2 is a half integer
inline Coord2D create_shifted_triangular_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  const space_t half_column =
      static_cast<space_t>(grid_position[0] - 1 * !grid_position_parity[0]) / 2;
  const space_t row = static_cast<space_t>(grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return place_rotated_displacement(
        grid_origin,
        construct_coord_2D(soc.helper_scalars_[0] * half_column,
                           soc.helper_scalars_[1] * row),
        soc);
  return construct_coord_2D(
      std::fma(soc.helper_scalars_[0], half_column, grid_origin.x_),
      std::fma(soc.helper_scalars_[1], row, grid_origin.y_));
}

inline Coord2D create_shifted_hexagonal_origin(
    const Coord2D &grid_origin, const GridPosition<Coord2D> &grid_position,
    const GridPositionParity<Coord2D> &grid_position_parity,
    const ShiftedOriginCreator<Coord2D> &soc) {
  // Odd rows shift by half a column
  const space_t x = std::fma(soc.helper_scalars_[0], grid_position[0],
                             soc.helper_scalars_[1] * !grid_position_parity[1]);
  const space_t row = static_cast<space_t>(grid_position[1]);
  if (!soc.helper_vectors_.empty())
    return place_rotated_displacement(
        grid_origin, construct_coord_2D(x, soc.helper_scalars_[2] * row), soc);
  return construct_coord_2D(grid_origin.x_ + x, std::fma(soc.helper_scalars_[2],
                                                         row, grid_origin.y_));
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
    throw std::invalid_argument("Invalid tile shape");
  }
}

inline bool
check_rectangular_dimensions(const GridPosition<Coord2D> &grid_dimensions,
                             const CachedTileCreator<Coord2D> &ctc) {
  return (grid_dimensions[0] + grid_dimensions[1] <= 2) ||
         (ctc.angular_offsets_[0] % 45 == 0);
}

inline bool
check_triangular_dimensions(const GridPosition<Coord2D> &grid_dimensions,
                            const CachedTileCreator<Coord2D> &ctc) {
  return (grid_dimensions[0] + grid_dimensions[1] <= 2) ||
         ((ctc.angular_offsets_[1] % 180 == 0) &&
          (grid_dimensions[0] % 2 == 0));
}

inline bool
check_hexagonal_dimensions(const GridPosition<Coord2D> &grid_dimensions,
                           const CachedTileCreator<Coord2D> &ctc) {
  return (grid_dimensions[0] + grid_dimensions[1] <= 2) ||
         ((ctc.angular_offsets_[0] % 30 == 0) && (grid_dimensions[1] % 2 == 0));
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
