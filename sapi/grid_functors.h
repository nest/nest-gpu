/*
 *  grid_functors.h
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

#ifndef GRID_FUNCTORS_H
#define GRID_FUNCTORS_H

/**
 * @file grid_functors.h
 * @brief The three grid functors that place the tiles of a grid, and their
 * constructors.
 *
 * A grid is defined by three functors, built by name from the registries of
 * `gf_creators.h` and held together by `GFCollection` (`gf_collection.h`):
 * - `GridTargetPositionShifts`, the neighbor shift tables of the tile shape;
 * - `ShiftedOriginCreator`, which places the origin of the tile at a grid
 *   position and gives the edge-wrap periods of the grid;
 * - `CachedTileCreator`, which creates the tile at an origin.
 *
 * The functors are dimension-agnostic objects: their member functions forward
 * to the dispatchers of `gf_geometry.h`, which call the dimension-aware
 * implementations in `gf2d_geometry.h` and `gf3d_geometry.h`. The face lattice
 * that 2D grids and the faces of 3D grids share is in `gf2d_lattice.h`, a
 * separate header because this file includes both geometry headers, so
 * sharing it through `gf2d_geometry.h` made an include cycle. The terms grid
 * position, parity, shift and neighbor are defined in `grid_containers.h`.
 *
 * @ingroup grids
 */

#include "gf_geometry.h"
#include "grid_containers.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Neighbor shift tables of a tile shape: the displacements from a grid
 * position to the positions of its neighbors.
 *
 * The complete definition of the neighbors of a position is the union of the
 * position independent shifts and, for each dimension, the shifts of the pair
 * selected by the parity of the position along that dimension (`first` for
 * even, `second` for odd). The tables include the zero shift. Shifts that leave
 * the grid are wrapped by `edge_wrapped_shift` (see `insert_neighbor` in
 * `grid_generation.h`). 3D tables stack the 2D tables of the prism's face
 * shape over the layers `dz` of -1, 0 and 1, and none depends on the z
 * position.
 *
 * Copyable although it owns vectors: it is part of the `GFCollection` that
 * `TAArray::clone` copies once per thread.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct GridTargetPositionShifts {
  /** Shifts that apply to every position. */
  GridShiftVector<CoordT> position_independent_shifts_;

  /**
   * Shifts that depend on the parity of the position, for each dimension of
   * the grid.
   */
  GridDimensionalShifts<CoordT> position_dependent_shifts_;
};

/**
 * @brief Functor that places the origin of the tile at a grid position and
 * gives the edge-wrap periods of the grid.
 *
 * The origin of a tile is its lattice position, in the lattice of its shape
 * (shared by 2D grids and by the faces of 3D grids, `gf2d_lattice.h`; 3D grids
 * stack the layers along z one prism height apart), turned with the grid
 * about the grid origin. Rotations turn clockwise, with the rotation
 * convention of the tiles (`rotate_displacement`), so a grid at any angles is
 * the grid at 0 turned rigidly. It is initialized by
 * `construct_shifted_origin_creator`.
 *
 * Copyable although it owns vectors: it is part of the `GFCollection` that
 * `TAArray::clone` copies once per thread.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct ShiftedOriginCreator {
  /** Tile shape of the grid, `TILE_SHAPE::NULL_TS` until initialized. */
  TILE_SHAPE shape_ = TILE_SHAPE::NULL_TS;

  /**
   * Rotation of the grid: in 2D the (cos, sin) of its angle, in 3D the three
   * rows of its rotation matrix. Empty when the grid is not turned (2D: angle
   * 0; 3D: every angle 0).
   */
  std::vector<CoordT> helper_vectors_;

  /**
   * Origin spacing of the face lattice (see `face_lattice_scalars`); in 3D
   * the layer height follows as the last element.
   */
  std::vector<space_t> helper_scalars_;

  /**
   * @brief Origin of the tile at a grid position.
   *
   * Forwards to the `create_shifted_origin` dispatcher (`gf_geometry.h`),
   * which documents the result.
   *
   * @param grid_origin origin of the grid, the origin of the tile at position 0
   * @param grid_position position of the tile in the grid
   * @param grid_position_parity parity of `grid_position` along each dimension
   * @return the origin of the tile
   */
  CoordT create_shifted_origin(
      const CoordT &grid_origin, const GridPosition<CoordT> &grid_position,
      const GridPositionParity<CoordT> &grid_position_parity) const;

  /**
   * @brief Edge-wrap periods and staggers of a grid of the given dimensions.
   *
   * Forwards to the `wrap_geometry` dispatcher (`gf_geometry.h`).
   *
   * @param grid_dimensions number of tiles along each dimension
   * @return the periods, staggers and wrappability of the grid
   */
  WrapGeometry<CoordT>
  wrap_geometry(const GridPosition<CoordT> &grid_dimensions) const;
};

/**
 * @brief Functor that creates the root tile at a grid position, from the
 * parameters cached when the grid was set up.
 *
 * It holds the side lengths and the angles of the tiles of the grid, so the
 * tile parameters are validated once and every tile is created from them. It
 * is initialized by `construct_cached_tile_creator`.
 *
 * Copyable although it owns vectors: it is part of the `GFCollection` that
 * `TAArray::clone` copies once per thread.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct CachedTileCreator {
  /** Tile shape of the grid, `TILE_SHAPE::NULL_TS` until initialized. */
  TILE_SHAPE shape_ = TILE_SHAPE::NULL_TS;

  /** Side lengths of the tiles, as validated for the shape. */
  std::vector<space_t> side_lengths_;

  /**
   * Angles of the tiles in degrees (the grid's angles with the offset of the
   * shape added). In 2D, one angle: the grid angle (rectangle) or the grid
   * angle plus 30 (hexagon); two for the triangle, the grid angle for even x
   * positions and the grid angle plus 180 for odd ones. In 3D, a triple
   * `{alpha, beta, gamma}` with 30 added to alpha for the hexagonal prism, and
   * for the triangular prism a second triple with alpha plus 180 for odd x
   * positions.
   */
  std::vector<space_t> angular_offsets_;

  /**
   * @brief Whether a grid of the given dimensions fits the tile shape.
   *
   * Forwards to the `check_dimensions` dispatcher (`gf_geometry.h`), which
   * documents the rules.
   *
   * @param grid_dimensions number of tiles along each dimension
   * @return whether the dimensions are valid for the shape
   */
  bool check_dimensions(const GridPosition<CoordT> &grid_dimensions) const;

  /**
   * @brief Creates the tile at an origin.
   *
   * Forwards to the `create_tile` dispatcher (`gf_geometry.h`).
   *
   * @param tile_origin origin of the tile (see `ShiftedOriginCreator`)
   * @param grid_position_parity parity of the tile's grid position, which
   * selects the angles of the triangle tiles that alternate
   * @return the new root tile
   */
  Tile<CoordT>
  create_tile(const CoordT &tile_origin,
              const GridPositionParity<CoordT> &grid_position_parity) const;
};

/**
 * @brief Builds the neighbor shift tables of a tile shape from its two
 * tables.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] position_independent_shifts shifts for every position, moved
 * from
 * @param[in,out] position_dependent_shifts shifts per parity of each
 * dimension, moved from
 * @return the tables
 * @ingroup grids
 */
template <Coordinate CoordT>
inline GridTargetPositionShifts<CoordT> construct_grid_target_position_shifts(
    GridShiftVector<CoordT> &&position_independent_shifts,
    GridDimensionalShifts<CoordT> &&position_dependent_shifts) {
  return {.position_independent_shifts_ =
              std::move(position_independent_shifts),
          .position_dependent_shifts_ = std::move(position_dependent_shifts)};
}

/**
 * @brief Builds and initializes the shifted origin creator of a tile shape.
 *
 * Checks the tile parameters once, through `initialize_soc`
 * (`gf_geometry.h`), and stores the lattice spacing and the rotation of the
 * grid.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param shape tile shape, of the dimension of `CoordT`
 * @param side_lengths side lengths of the tiles
 * @param angular_offsets angles of the grid in degrees
 * @return the initialized creator
 * @throws std::invalid_argument if the tile parameters are invalid for the
 * shape (see `validate_tile_parameters_2D` and `validate_tile_parameters_3D`)
 * @ingroup grids
 */
template <Coordinate CoordT>
inline ShiftedOriginCreator<CoordT>
construct_shifted_origin_creator(const TILE_SHAPE shape,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets) {
  ShiftedOriginCreator<CoordT> soc;
  soc.shape_ = shape;
  sapi::initialize_soc(soc, side_lengths, angular_offsets);
  return soc;
}

template <Coordinate CoordT>
inline CoordT ShiftedOriginCreator<CoordT>::create_shifted_origin(
    const CoordT &grid_origin, const GridPosition<CoordT> &grid_position,
    const GridPositionParity<CoordT> &grid_position_parity) const {
  return sapi::create_shifted_origin(grid_origin, grid_position,
                                     grid_position_parity, *this);
}

template <Coordinate CoordT>
inline WrapGeometry<CoordT> ShiftedOriginCreator<CoordT>::wrap_geometry(
    const GridPosition<CoordT> &grid_dimensions) const {
  return sapi::wrap_geometry(grid_dimensions, *this);
}

/**
 * @brief Builds and initializes the cached tile creator of a tile shape.
 *
 * Checks the tile parameters once, through `initialize_ctc`
 * (`gf_geometry.h`), and stores the side lengths and the tile angles.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param shape tile shape, of the dimension of `CoordT`
 * @param side_lengths side lengths of the tiles
 * @param angular_offsets angles of the grid in degrees
 * @return the initialized creator
 * @throws std::invalid_argument if the tile parameters are invalid for the
 * shape (see `validate_tile_parameters_2D` and `validate_tile_parameters_3D`)
 * @ingroup grids
 */
template <Coordinate CoordT>
inline CachedTileCreator<CoordT>
construct_cached_tile_creator(const TILE_SHAPE shape,
                              const std::vector<space_t> &side_lengths,
                              const std::vector<space_t> &angular_offsets) {
  CachedTileCreator<CoordT> ctc;
  ctc.shape_ = shape;
  sapi::initialize_ctc(ctc, side_lengths, angular_offsets);
  return ctc;
}

template <Coordinate CoordT>
inline bool CachedTileCreator<CoordT>::check_dimensions(
    const GridPosition<CoordT> &grid_dimensions) const {
  return sapi::check_dimensions(grid_dimensions, *this);
}

template <Coordinate CoordT>
inline Tile<CoordT> CachedTileCreator<CoordT>::create_tile(
    const CoordT &tile_origin,
    const GridPositionParity<CoordT> &grid_position_parity) const {
  return sapi::create_tile(tile_origin, grid_position_parity, *this);
}
} // namespace sapi

// Dimension-aware implementations of the gf_geometry.h dispatch. They need the
// complete functor types, so they are included after them.
#include "gf2d_geometry.h"
#include "gf3d_geometry.h"

#endif
