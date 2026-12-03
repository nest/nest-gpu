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
#include <cassert>
#include <numeric>
#include <stdexcept>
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

// The grid origin (the origin of tile 0) that centers the grid on 0, from a
// collection built with its origin at 0: minus the mean of the tile
// centroids, with the grid's rotation. Halfway to the far corner's origin
// (an exact halving) is that mean for every shape of a grid that passed
// check_dimensions:
// - rectangle, box, hexagon and hexagonal prism tiles are centered on their
//   origins, which are linear in the grid position, except that odd hexagon
//   rows are offset by half a column; with an even number of rows the far row
//   is offset, and half of its offset is the mean offset of the rows;
// - triangles (and triangular prisms) pair up, positions 2 i and 2 i + 1, into
//   rectangles centered on their shared origin; an even x completes every
//   pair, and the far corner shares its pair's origin.
// A triangle face of a single tile (x and y dimension 1; prisms may stack it
// along z) has no partner: its centroid is its vertex mean, off its origin.
template <Coordinate CoordT>
CoordT centered_origin(const GFCollection<CoordT> &gfc) {
  assert(gfc.grid_origin_ == CoordT{});
  GridPosition<CoordT> far_corner{};
  std::ranges::transform(gfc.grid_dimensions_, far_corner.begin(),
                         [](const tileidx_t d) { return d - 1; });
  GridPositionParity<CoordT> parity{};
  std::ranges::transform(far_corner, parity.begin(), evenTix);
  CoordT center = gfc.shift_origin(far_corner, parity) * space_t(0.5);

  switch (gfc.soc_.shape_) {
  case TILE_SHAPE::RECTANGLE:
  case TILE_SHAPE::BOX:
  case TILE_SHAPE::HEXAGON:
  case TILE_SHAPE::HEXAGONAL_PRISM:
    break;

  case TILE_SHAPE::TRIANGLE:
  case TILE_SHAPE::TRIANGULAR_PRISM:
    if (far_corner[0] == 0) {
      GridPositionParity<CoordT> even{};
      even.fill(true);
      const auto tile = gfc.create_tile(CoordT{}, even);
      center = center + std::accumulate(tile.vertices_.begin(),
                                        tile.vertices_.end(), CoordT{}) /
                            space_t(tile.vertices_.size());
    }
    break;

  default:
    // The tile creators of the collection were built from a registered shape
    assert(false && "Invalid tile shape");
    break;
  }
  return center * space_t(-1);
}

template <Coordinate CoordT>
inline Tile<CoordT>
GFCollection<CoordT>::create_tile(const CoordT &tile_origin,
                                  const GridPositionParity<CoordT> &gpa) const {
  return ctc_.create_tile(tile_origin, gpa);
}
} // namespace sapi

#endif
