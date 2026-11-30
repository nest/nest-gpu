/*
 *  mask2d_geometry.h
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

#ifndef MASK2D_GEOMETRY_H
#define MASK2D_GEOMETRY_H

#include <cassert>
#include <cmath>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"
#include "mask_convex_geometry.h"
#include "sapi_forward_declarations.h"
#include "tile.h"

namespace sapi {
// Shape helpers of 2D masks, defined in mask2d_geometry.cpp; each checks its
// own parameters
void initialize_elliptical_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);

void initialize_parallelogram_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);

void initialize_triangular_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);

void initialize_annular_mask_helpers(Mask<Coord2D> &mask,
                                     const std::vector<space_t> &mask_params);

// The node tests of the convex shapes are generic (mask_convex_geometry.h);
// the annulus's is written out like them.

// Annulus: helper_scalars_[0] holds the squared inner radius; the outer
// circle is the bounding disk, centered on the anchor. Closed ring: within the
// outer radius and not inside the inner one. The inner test is exact (no
// leq_test tolerance); the tile filters only reject with a margin
inline bool displacement_in_annulus(const space_t distance2,
                                    const Mask<Coord2D> &mask) {
  // The size check only for the pairs within the outer radius, like the
  // other node tests after their prefilter
  if (!leq_test<0.>(distance2, mask.bounding_disk_.radius2_))
    return false;
  assert(0 < mask.helper_scalars_.size());
  return !(distance2 < mask.helper_scalars_[0]);
}

template <bool placed = true>
inline OptDisp<Coord2D> coord_in_annular_mask(const Coord2D &a,
                                              const Coord2D &b,
                                              const Mask<Coord2D> &mask) {
  OptDisp<Coord2D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  od.first = displacement_in_annulus(od.second.distance2_, mask);
  return od;
}

inline OptDisp<Coord2D> coord_in_annular_mask(const Coord2D &coord,
                                              const Mask<Coord2D> &mask) {
  return coord_in_annular_mask<false>(coord, coord, mask);
}

// Tile tests per shape, dispatched from mask_geometry.h after the generic fast
// tests of Mask; the convex shapes' tests are in mask_convex_geometry.h.

// Blueprint tile pairs: A' = A + disk center and B lie within the radius of
// each other
inline bool tile_pair_in_circular_blueprint(const Mask<Coord2D> &mask,
                                            const Tile<Coord2D> &a,
                                            const Tile<Coord2D> &b) {
  const space_t reach =
      std::sqrt(mask.bounding_disk_.radius2_) +
      exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_);
  return tiles_within_range_2D(a, b, mask.bounding_disk_.origin_,
                               reach * reach);
}

// Annulus tile tests. The ring is not convex and its anchor (the center) is
// not in it, so it has none of the convex shortcuts. A tile (or, for blueprint
// pairs, the displacement set B - A - anchor) is convex and connected: it
// meets the closed ring iff it is not inside the open inner disk and meets the
// outer disk (it then holds points at distance <= r_out and >= r_in, hence one
// in between). It is inside the inner disk iff its farthest vertex is, so that
// reject is exact; it applies only below r_in - margin, which keeps it sound.
// After it, the outer disk decides through the circle's tests. Those start
// with the anchor (here the center) in the tile, which the perimeter distance
// would miss and which, after the reject, means the tile meets the ring.

// Whether a convex set whose farthest vertex lies farthest_distance2 away from
// the center is inside the inner disk, by more than margin
inline bool inside_annulus_hole(const Mask<Coord2D> &mask,
                                const space_t farthest_distance2,
                                const space_t margin) {
  assert(0 < mask.helper_scalars_.size());
  const space_t reach = std::sqrt(mask.helper_scalars_[0]) - margin;
  return 0. < reach && farthest_distance2 < reach * reach;
}

// FULL only if the tile also misses the open inner disk (by more than the
// margin): its point closest to the center lies at r_in or beyond. With
// r_in = 0 that disk is empty and the annulus is the closed disk, which is
// convex.
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_annular_mask(const Mask<Coord2D> &mask,
                                          const Tile<Coord2D> &tile) {
  assert(0 < mask.helper_scalars_.size());
  if (!(0. < mask.helper_scalars_[0]))
    return OVERLAP_LEVEL::FULL;

  if (tile.coord_in_tile(mask.bounding_disk_.origin_))
    return OVERLAP_LEVEL::PARTIAL;

  const space_t reach =
      std::sqrt(mask.helper_scalars_[0]) +
      exact_filter_margin(mask.bounding_disk_, tile.c_radius_);
  return leq_test(reach * reach, distance2(mask.bounding_disk_.origin_,
                                           tile.project_point_to_surface(
                                               mask.bounding_disk_.origin_)))
             ? OVERLAP_LEVEL::FULL
             : OVERLAP_LEVEL::PARTIAL;
}

inline bool annular_mask_meets_tile(const Mask<Coord2D> &mask,
                                    const Tile<Coord2D> &tile) {
  if (inside_annulus_hole(
          mask, max_distance2(tile.vertices_, mask.bounding_disk_.origin_),
          exact_filter_margin(mask.bounding_disk_, tile.c_radius_)))
    return false;

  return ball_mask_meets_tile(mask, tile);
}

// Blueprint placed at the node coord
inline bool coord_tile_in_annular_blueprint(const Mask<Coord2D> &mask,
                                            const Coord2D &coord,
                                            const Tile<Coord2D> &tile) {
  const Coord2D center = coord + mask.bounding_disk_.origin_;
  if (inside_annulus_hole(
          mask, max_distance2(tile.vertices_, center),
          exact_filter_margin(
              mask.bounding_disk_,
              CircumscribedRadius<Coord2D>{.radius2_ = 0., .origin_ = coord},
              tile.c_radius_)))
    return false;

  return coord_tile_in_ball_blueprint(mask, coord, tile);
}

// Blueprint tile pairs: the displacements B - A - anchor
inline bool tile_pair_in_annular_blueprint(const Mask<Coord2D> &mask,
                                           const Tile<Coord2D> &a,
                                           const Tile<Coord2D> &b) {
  if (inside_annulus_hole(
          mask,
          max_difference_norm2(a.vertices_, b.vertices_,
                               mask.bounding_disk_.origin_),
          exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_)))
    return false;

  return tile_pair_in_circular_blueprint(mask, a, b);
}

} // namespace sapi

#endif
