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

#include "gf_geometry.h"
#include "grid_containers.h"
#include "sapi_forward_declarations.h"

namespace sapi {
template <Coordinate CoordT> struct GridTargetPositionShifts {
  // Position independent GridShiftVector and dimension position dependent
  // GridShiftVector for complete displacement definition of position relative
  // grid targets
  GridShiftVector<CoordT> position_independent_shifts_;
  GridDimensionalShifts<CoordT> position_dependent_shifts_;
};

template <Coordinate CoordT> struct ShiftedOriginCreator {
  TILE_SHAPE shape_ = TILE_SHAPE::NULL_TS;
  std::vector<CoordT> helper_vectors_;
  std::vector<space_t> helper_scalars_;

  CoordT create_shifted_origin(
      const CoordT &grid_origin, const GridPosition<CoordT> &grid_position,
      const GridPositionParity<CoordT> &grid_position_parity) const;

  WrapGeometry<CoordT>
  wrap_geometry(const GridPosition<CoordT> &grid_dimensions) const;
};

template <Coordinate CoordT> struct CachedTileCreator {
  TILE_SHAPE shape_ = TILE_SHAPE::NULL_TS;
  std::vector<space_t> side_lengths_;
  std::vector<space_t> angular_offsets_;

  bool check_dimensions(const GridPosition<CoordT> &grid_dimensions) const;

  Tile<CoordT>
  create_tile(const CoordT &tile_origin,
              const GridPositionParity<CoordT> &grid_position_parity) const;
};

template <Coordinate CoordT>
inline GridTargetPositionShifts<CoordT> construct_grid_target_position_shifts(
    GridShiftVector<CoordT> &&position_independent_shifts,
    GridDimensionalShifts<CoordT> &&position_dependent_shifts) {
  return {.position_independent_shifts_ =
              std::move(position_independent_shifts),
          .position_dependent_shifts_ = std::move(position_dependent_shifts)};
}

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
