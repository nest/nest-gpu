/*
 *  gf_collection.h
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

#ifndef GF_COLLECTION_H
#define GF_COLLECTION_H

#include <algorithm>
#include <utility>

#include "grid_functors.h"
#include "sapi_forward_declarations.h"

namespace sapi {
template <Coordinate CoordT> struct GFCollection {
  CoordT grid_origin_;
  GridPosition<CoordT> grid_dimensions_;
  GridTargetPositionShifts<CoordT> gps_;
  ShiftedOriginCreator<CoordT> soc_;
  CachedTileCreator<CoordT> ctc_;

  tileidx_t compute_index(const GridPosition<CoordT> &position) const;

  CoordT shift_origin(const GridPosition<CoordT> &position,
                      const GridPositionParity<CoordT> &parity) const;

  Tile<CoordT> create_tile(const CoordT &origin,
                           const GridPositionParity<CoordT> &parity) const;

  WrapGeometry<CoordT> wrap_geometry() const;
};

template <Coordinate CoordT>
GFCollection<CoordT> construct_gf_collection(
    const std::vector<space_t> &grid_origin,
    const std::vector<tileidx_t> &grid_dimensions, const std::string &tile_type,
    const std::vector<space_t> &tile_side_lengths,
    const std::vector<space_t> &tile_angular_offsets,
    const CreatorRegistry<GridTargetPositionShifts<CoordT>> &gpsr,
    const CreatorRegistry<ShiftedOriginCreator<CoordT>> &socr,
    const CreatorRegistry<CachedTileCreator<CoordT>> &ctcr) {
  if (grid_origin.empty() || !std::cmp_equal(grid_origin.size(), CoordT::D) ||
      !all_finite(grid_origin) ||
      grid_dimensions.size() != grid_origin.size() ||
      !std::ranges::all_of(grid_dimensions, positiveTix))
    throw std::invalid_argument("Invalid grid params for GFCollection");

  GFCollection<CoordT> gfc;

  std::ranges::copy(grid_dimensions, gfc.grid_dimensions_.begin());

  gfc.grid_origin_ = CoordT::copy_from_vec(grid_origin.begin());
  gfc.gps_ = gpsr.get_creator(tile_type)->create();
  gfc.soc_ = socr.get_creator(tile_type)->create(tile_side_lengths,
                                                 tile_angular_offsets);
  gfc.ctc_ = ctcr.get_creator(tile_type)->create(tile_side_lengths,
                                                 tile_angular_offsets);

  if (!gfc.ctc_.check_dimensions(gfc.grid_dimensions_))
    throw std::invalid_argument(
        "Grid dimensions do not fit the tile shape: triangle and triangular "
        "prism grids need an even x, hexagon and hexagonal prism grids an "
        "even y dimension");

  return gfc;
}

template <Coordinate CoordT>
inline tileidx_t
GFCollection<CoordT>::compute_index(const GridPosition<CoordT> &pos) const {
  return position_to_index(pos, grid_dimensions_);
}

template <Coordinate CoordT>
inline CoordT GFCollection<CoordT>::shift_origin(
    const GridPosition<CoordT> &gpos,
    const GridPositionParity<CoordT> &gpa) const {
  return soc_.create_shifted_origin(grid_origin_, gpos, gpa);
}

template <Coordinate CoordT>
inline WrapGeometry<CoordT> GFCollection<CoordT>::wrap_geometry() const {
  return soc_.wrap_geometry(grid_dimensions_);
}

template <Coordinate CoordT>
inline Tile<CoordT>
GFCollection<CoordT>::create_tile(const CoordT &tile_origin,
                                  const GridPositionParity<CoordT> &gpa) const {
  return ctc_.create_tile(tile_origin, gpa);
}
} // namespace sapi

#endif
