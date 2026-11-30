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

#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "coordinates.h"
#include "enum_store.h"
#include "grid_containers.h"
#include "sapi_forward_declarations.h"

// Dimension-agnostic dispatch of the grid functor queries; the dimension- and
// shape-aware implementations are in gf2d_geometry.h and gf3d_geometry.h,
// which grid_functors.h includes after defining the functor types, so the
// dependent calls below find them at instantiation.
namespace sapi {
template <Coordinate CoordT>
inline void initialize_soc(ShiftedOriginCreator<CoordT> &soc,
                           const std::vector<space_t> &side_lengths,
                           const std::vector<angle_t> &angular_offsets) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_shifted_origin_creator_2D(soc, side_lengths, angular_offsets);
  } else {
    initialize_shifted_origin_creator_3D(soc, side_lengths, angular_offsets);
  }
}

// Periods and staggers of the grid under edge wrap (WrapGeometry), from the
// grid dimensions and the shape's origin spacing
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

template <Coordinate CoordT>
inline void initialize_ctc(CachedTileCreator<CoordT> &ctc,
                           const std::vector<space_t> &side_lengths,
                           const std::vector<angle_t> &angular_offsets) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_cached_tile_creator_2D(ctc, side_lengths, angular_offsets);
  } else {
    initialize_cached_tile_creator_3D(ctc, side_lengths, angular_offsets);
  }
}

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
