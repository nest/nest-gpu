/*
 *  gf_geometry.h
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

#ifndef GF_GEOMETRY_H
#define GF_GEOMETRY_H

/**
 * @file gf_geometry.h
 * @brief Dimension-agnostic dispatch of the grid functor queries.
 *
 * Each function forwards a query of the grid functors (`grid_functors.h`) to
 * the dimension-aware implementation, by `if constexpr` on the coordinate
 * type: the `*_2D` functions of `gf2d_geometry.h` or the `*_3D` functions of
 * `gf3d_geometry.h`. `grid_functors.h` includes those two files after
 * defining the functor types, so the dependent calls below find them at
 * instantiation. This file is the dimension-agnostic layer of the grid
 * functor code: it holds no dimension-specific logic beyond the dispatch.
 *
 * Both dimensions place tiles in a lattice of the tile shape (the face
 * lattice of `gf2d_lattice.h` for the 2D shapes and for the faces of the 3D
 * prisms) turned with the grid (see `ShiftedOriginCreator`). The terms grid
 * position and parity are defined in `grid_containers.h`.
 *
 * @ingroup grids
 */

#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "coordinates.h"
#include "enum_store.h"
#include "grid_containers.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Initializes a shifted origin creator for its tile shape.
 *
 * Dispatches to `initialize_shifted_origin_creator_2D` or
 * `initialize_shifted_origin_creator_3D`, which check the tile parameters once
 * and store the lattice spacing and the rotation of the grid.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] soc creator with its `shape_` set
 * @param side_lengths side lengths of the tiles
 * @param angular_offsets angles of the grid in degrees
 * @throws std::invalid_argument if the tile parameters are invalid for the
 * shape (see `validate_tile_parameters_2D` and `validate_tile_parameters_3D`)
 * @see construct_shifted_origin_creator
 * @ingroup grids
 */
template <Coordinate CoordT>
inline void initialize_soc(ShiftedOriginCreator<CoordT> &soc,
                           const std::vector<space_t> &side_lengths,
                           const std::vector<space_t> &angular_offsets) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_shifted_origin_creator_2D(soc, side_lengths, angular_offsets);
  } else {
    initialize_shifted_origin_creator_3D(soc, side_lengths, angular_offsets);
  }
}

/**
 * @brief Periods and staggers of the grid under edge wrap.
 *
 * Computed from the grid dimensions and the origin spacing of the shape: the
 * face lattice's periods and staggers, in 3D with a z period of the layer
 * height times the number of layers, all turned with the grid. Dispatches to
 * `wrap_geometry_2D` or `wrap_geometry_3D`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param grid_dimensions number of tiles along each dimension
 * @param soc initialized shifted origin creator of the grid
 * @return the periods, staggers and wrappability of the grid
 * @see WrapGeometry
 * @ingroup grids
 */
template <Coordinate CoordT>
inline WrapGeometry<CoordT>
wrap_geometry(const GridPosition<CoordT> &grid_dimensions,
              const ShiftedOriginCreator<CoordT> &soc) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return wrap_geometry_2D(grid_dimensions, soc);
  } else {
    return wrap_geometry_3D(grid_dimensions, soc);
  }
}

/**
 * @brief Origin of the tile at a grid position.
 *
 * The origin is the lattice displacement of the position from the grid origin
 * (in 3D the face displacement of the first two dimensions plus the layer
 * height times the third index along z), turned clockwise with the grid by its
 * rotation when it has one, and added to `grid_origin`. Dispatches to
 * `create_shifted_origin_2D` or `create_shifted_origin_3D`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param grid_origin origin of the grid
 * @param grid_position position of the tile in the grid
 * @param grid_position_parity parity of `grid_position` along each dimension
 * @param soc initialized shifted origin creator of the grid
 * @return the origin of the tile
 * @pre `grid_position_parity` is the parity of `grid_position`, and `soc` was
 * initialized for the shape.
 * @ingroup grids
 */
template <Coordinate CoordT>
inline CoordT
create_shifted_origin(const CoordT &grid_origin,
                      const GridPosition<CoordT> &grid_position,
                      const GridPositionParity<CoordT> &grid_position_parity,
                      const ShiftedOriginCreator<CoordT> &soc) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return create_shifted_origin_2D(grid_origin, grid_position,
                                    grid_position_parity, soc);
  } else {
    return create_shifted_origin_3D(grid_origin, grid_position,
                                    grid_position_parity, soc);
  }
}

/**
 * @brief Initializes a cached tile creator for its tile shape.
 *
 * Dispatches to `initialize_cached_tile_creator_2D` or
 * `initialize_cached_tile_creator_3D`, which check the tile parameters once
 * and store the side lengths and the tile angles.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] ctc creator with its `shape_` set
 * @param side_lengths side lengths of the tiles
 * @param angular_offsets angles of the grid in degrees
 * @throws std::invalid_argument if the tile parameters are invalid for the
 * shape (see `validate_tile_parameters_2D` and `validate_tile_parameters_3D`)
 * @see construct_cached_tile_creator
 * @ingroup grids
 */
template <Coordinate CoordT>
inline void initialize_ctc(CachedTileCreator<CoordT> &ctc,
                           const std::vector<space_t> &side_lengths,
                           const std::vector<space_t> &angular_offsets) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_cached_tile_creator_2D(ctc, side_lengths, angular_offsets);
  } else {
    initialize_cached_tile_creator_3D(ctc, side_lengths, angular_offsets);
  }
}

/**
 * @brief Whether a grid of the given dimensions fits the tile shape.
 *
 * Any real angles are valid. The rules are those of the face lattice
 * (`check_face_dimensions`, applied to the face shape and, in 3D, to the x and
 * y dimensions only): triangle and triangular prism grids need an even x
 * dimension and hexagon and hexagonal prism grids an even y dimension, except
 * on a single-tile face; rectangle and box grids have no rule.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param grid_dimensions number of tiles along each dimension
 * @param ctc initialized cached tile creator of the grid
 * @return whether the dimensions are valid for the shape
 * @ingroup grids
 */
template <Coordinate CoordT>
inline bool check_dimensions(const GridPosition<CoordT> &grid_dimensions,
                             const CachedTileCreator<CoordT> &ctc) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return check_face_dimensions(grid_dimensions[0], grid_dimensions[1],
                                 ctc.shape_);
  } else {
    return check_face_dimensions(grid_dimensions[0], grid_dimensions[1],
                                 face_shape_3D(ctc.shape_));
  }
}

/**
 * @brief Creates the root tile at an origin.
 *
 * Dispatches to `create_tile_2D` or `create_tile_3D`: the tile of the shape
 * with the cached side lengths and the angles of the grid, where the triangle
 * and the triangular prism take their second angle for odd x positions.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param tile_origin origin of the tile
 * @param grid_position_parity parity of the tile's grid position
 * @param ctc initialized cached tile creator of the grid
 * @return the new root tile
 * @ingroup grids
 */
template <Coordinate CoordT>
inline Tile<CoordT>
create_tile(const CoordT &tile_origin,
            const GridPositionParity<CoordT> &grid_position_parity,
            const CachedTileCreator<CoordT> &ctc) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return create_tile_2D(tile_origin, grid_position_parity, ctc);
  } else {
    return create_tile_3D(tile_origin, grid_position_parity, ctc);
  }
}
} // namespace sapi

#endif
