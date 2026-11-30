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

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "convex_intersection.h"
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

// Node tests, dispatched from coord_in_mask (mask_geometry.h) in the per-pair
// loops of connection_rules.h, which inline them. They are written out
// without shared helper layers, which pushed the dispatch over GCC's inlining
// limit when the loop was a separate function (about 30% slower connection
// generation, measured 2026-11-25); not re-measured since the loops were
// folded into their callers. The one exception, placed_displacement, is a
// single expression chosen at compile time: the per-pair loops compile to the
// same code as with the expression written out (checked 2026-11-28).

// The squared distances compare with floor 0 (leq_test<0.>): only relative
// to the squared mask size, at any length scale. The one-node forms (source
// and target masks, tile vertices) are the pair forms with placed = false: the
// mask stays at its anchor and the source a is unused, so they pass the node
// itself, a reference that constructs nothing. A zero source would cost an
// addition per coordinate (0. + x does not fold, for the sign of zero).

// Displacement of b from point of the mask placed at a (b - (a + point)), or
// from point of the mask left in place (b - point)
template <bool placed>
inline Coord2D placed_displacement(const Coord2D &a, const Coord2D &b,
                                   const Coord2D &point) {
  if constexpr (placed)
    return b - (a + point);
  else
    return b - point;
}

// Centered shapes (circle, ellipse, parallelogram): the bounding disk is
// centered on the anchor, so the disk displacement is the anchor displacement.
// The ellipse stores the (cos, sin) of its rotation and turns clockwise like
// the tiles: inverse_rotate_displacement maps displacements into the frame of
// its axes.
template <bool placed = true>
inline OptDisp<Coord2D> coord_in_circular_mask(const Coord2D &a,
                                               const Coord2D &b,
                                               const Mask<Coord2D> &mask) {
  OptDisp<Coord2D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  od.first = leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_);
  return od;
}

inline OptDisp<Coord2D> coord_in_circular_mask(const Coord2D &coord,
                                               const Mask<Coord2D> &mask) {
  return coord_in_circular_mask<false>(coord, coord, mask);
}

template <bool placed = true>
inline OptDisp<Coord2D> coord_in_elliptical_mask(const Coord2D &a,
                                                 const Coord2D &b,
                                                 const Mask<Coord2D> &mask) {
  OptDisp<Coord2D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_))
    od.first = displacement_in_ellipse(
        1 < mask.helper_vectors_.size()
            ? inverse_rotate_displacement(od.second.displacement_,
                                          mask.helper_vectors_[1])
            : od.second.displacement_,
        mask.helper_vectors_[0]);
  return od;
}

inline OptDisp<Coord2D> coord_in_elliptical_mask(const Coord2D &coord,
                                                 const Mask<Coord2D> &mask) {
  return coord_in_elliptical_mask<false>(coord, coord, mask);
}

template <bool placed = true>
inline OptDisp<Coord2D> coord_in_parallelogram_mask(const Coord2D &a,
                                                    const Coord2D &b,
                                                    const Mask<Coord2D> &mask) {
  OptDisp<Coord2D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_))
    od.first = algebraic_projection_comparison<false>(
        od.second.displacement_ + mask.helper_vectors_[0],
        mask.helper_vectors_[1], mask.helper_vectors_[2],
        mask.helper_scalars_[0], mask.helper_scalars_[1]);

  return od;
}

inline OptDisp<Coord2D> coord_in_parallelogram_mask(const Coord2D &coord,
                                                    const Mask<Coord2D> &mask) {
  return coord_in_parallelogram_mask<false>(coord, coord, mask);
}

// The triangle is defined relative to its anchor vertex while its bounding
// disk is centered on the triangle: the prefilter uses the disk, the exact test
// and the returned displacement use the anchor
template <bool placed = true>
inline OptDisp<Coord2D> coord_in_triangular_mask(const Coord2D &a,
                                                 const Coord2D &b,
                                                 const Mask<Coord2D> &mask) {
  OptDisp<Coord2D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(vector_norm2(placed_displacement<placed>(
                       a, b, mask.bounding_disk_.origin_)),
                   mask.bounding_disk_.radius2_))
    od.first = algebraic_projection_comparison<true>(
        od.second.displacement_, mask.helper_vectors_[0],
        mask.helper_vectors_[1], mask.helper_scalars_[0],
        mask.helper_scalars_[1]);

  return od;
}

inline OptDisp<Coord2D> coord_in_triangular_mask(const Coord2D &coord,
                                                 const Mask<Coord2D> &mask) {
  return coord_in_triangular_mask<false>(coord, coord, mask);
}

// Annulus: helper_scalars_[0] holds the squared inner radius; the outer
// circle is the bounding disk, centered on the anchor. Closed ring: within the
// outer radius and not inside the inner one. The inner test is exact (no
// leq_test tolerance); the tile filters only reject with a margin
inline bool displacement_in_annulus(const space_t distance2,
                                    const Mask<Coord2D> &mask) {
  return leq_test<0.>(distance2, mask.bounding_disk_.radius2_) &&
         !(distance2 < mask.helper_scalars_[0]);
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

// Support point of the ellipse centered at the origin: the axis-aligned
// support (helper_vectors_[0] the squared semi-axes) in the frame of its axes,
// placed back with the rotation (helper_vectors_[1] the (cos, sin) of the
// rotation, when rotated)
inline Coord2D ellipse_support(const Mask<Coord2D> &mask,
                               const Coord2D &direction) {
  const bool rotated = 1 < mask.helper_vectors_.size();
  const Coord2D point = ellipsoid_support(
      mask.helper_vectors_[0],
      rotated ? inverse_rotate_displacement(direction, mask.helper_vectors_[1])
              : direction);
  return rotated ? rotate_displacement(point, mask.helper_vectors_[1]) : point;
}

// Support point of the mask for GJK: its farthest point along direction, in
// the frame of anchor_ (absolute for source/target masks, an offset from the
// driver node for blueprints). Circles and the annulus have exact closed-form
// tile tests and never reach GJK. Vertices relative to the anchor:
// parallelogram the half-diagonals e0 + e1, e1 - e0 (helper_vectors_[0] and
// [3]) and their opposites; triangle 0 (the anchor) and its edge vectors a0,
// a1 (helper_vectors_[0] and [1]).
inline Coord2D mask_support(const Mask<Coord2D> &mask,
                            const Coord2D &direction) {
  switch (mask.shape_) {
  case MASK_SHAPE::ELLIPTICAL:
    return mask.anchor_ + ellipse_support(mask, direction);
  case MASK_SHAPE::PARALLELOGRAM:
    return mask.anchor_ +
           farthest_point(
               std::array<Coord2D, 4>{mask.helper_vectors_[0],
                                      mask.helper_vectors_[3],
                                      mask.helper_vectors_[0].negative(),
                                      mask.helper_vectors_[3].negative()},
               direction);
  case MASK_SHAPE::TRIANGULAR:
    return mask.anchor_ +
           farthest_point(std::array<Coord2D, 3>{Coord2D(),
                                                 mask.helper_vectors_[0],
                                                 mask.helper_vectors_[1]},
                          direction);
  default:
    assert(false && "Invalid mask shape");
    return mask.anchor_;
  }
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
