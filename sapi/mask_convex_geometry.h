/*
 *  mask_convex_geometry.h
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

#ifndef MASK_CONVEX_GEOMETRY_H
#define MASK_CONVEX_GEOMETRY_H

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "convex_intersection.h"
#include "coordinate_geometry.h"
#include "enum_store.h"
#include "numerics.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

// Templates over Mask and Tile, which they only need complete at
// instantiation: no include of mask.h or tile.h, which include this header
// through the per-dimension mask geometry.
// Dimension-agnostic geometry of the convex masks: the balls' initializer, the
// node tests, the support points and the tile tests, shared by the per-shape
// dispatch of both dimensions (mask_geometry.h); the balls' tile tests also
// serve the annulus. A ball equals its bounding disk, so the disk decides it
// exactly; the other convex shapes use the exact intersection (GJK) of their
// support (mask_support) with the tiles. Both are widened by
// exact_filter_margin.
namespace sapi {
// Balls (circle, sphere): one radius; the bounding disk is the ball, centered
// on the anchor. As for every shape, squared sizes within SP_EPSILON of zero
// are degenerate, and the node tests compare relative to the squared size.
template <Coordinate CoordT>
inline void
initialize_ball_mask_helpers(Mask<CoordT> &mask,
                             const std::vector<space_t> &mask_params) {
  const std::string name = MASK_SHAPE_NAMES[uint8_t(mask.shape_)];
  if (mask_params.size() != 1)
    throw std::invalid_argument("Invalid " + name + " mask params vector");

  mask.bounding_disk_.radius2_ = mask_params[0] * mask_params[0];
  if (std::signbit(mask_params[0]) || almost_zero(mask.bounding_disk_.radius2_))
    throw std::invalid_argument("Invalid " + name + " mask param");

  mask.bounding_disk_.origin_ = mask.anchor_;
}

// Node tests, dispatched per dimension from coord_in_mask (mask_geometry.h) in
// the per-pair loops of connection_rules.h, which inline them. They are
// written out without shared helper layers, which pushed the dispatch over
// GCC's inlining limit when the loop was a separate function (about 30% slower
// connection generation, measured 2026-11-25); not re-measured since the loops
// were folded into their callers. The exceptions are single expressions chosen
// at compile time (placed_displacement, ellipsoid_rotation): the per-pair
// loops compile to the same code as with the expression written out (checked
// 2026-11-28 and 2026-11-30). The cell tests check once that the helper
// vectors hold the edges (InplaceVector's operator[] does not check) and call
// the overload of their dimension.

// The squared distances compare with floor 0 (leq_test<0.>): only relative
// to the squared mask size, at any length scale. The one-node forms (source
// and target masks, tile vertices) are the pair forms with placed = false: the
// mask stays at its anchor and the source a is unused, so they pass the node
// itself, a reference that constructs nothing. A zero source would cost an
// addition per coordinate (0. + x does not fold, for the sign of zero).

// Displacement of b from point of the mask placed at a (b - (a + point)), or
// from point of the mask left in place (b - point)
template <bool placed, Coordinate CoordT>
inline CoordT placed_displacement(const CoordT &a, const CoordT &b,
                                  const CoordT &point) {
  if constexpr (placed)
    return b - (a + point);
  else
    return b - point;
}

// Centered shapes (balls, ellipsoids, parallelotopes): the bounding disk is
// centered on the anchor, so the disk displacement is the anchor displacement.
// A ball is its bounding disk.
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &a, const CoordT &b,
                                          const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  od.first = leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_);
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &coord,
                                          const Mask<CoordT> &mask) {
  return coord_in_ball_mask<false>(coord, coord, mask);
}

// Rotation of a turned ellipse or ellipsoid, stored after its squared
// semi-axes (helper_vectors_[0]): the (cos, sin) of the angle in 2D, the rows
// of R in 3D. Ellipses turn clockwise like the tiles: inverse_rotate_
// displacement maps displacements into the frame of the axes.
template <Coordinate CoordT>
inline auto ellipsoid_rotation(const Mask<CoordT> &mask) {
  if constexpr (CoordT::D == 2) {
    assert(1 < mask.helper_vectors_.size());
    return mask.helper_vectors_[1];
  } else {
    assert(3 < mask.helper_vectors_.size());
    return Rotation3D(mask.helper_vectors_.data() + 1, 3);
  }
}

// Ellipses and ellipsoids
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ellipsoid_mask(const CoordT &a, const CoordT &b,
                                               const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_)) {
    assert(0 < mask.helper_vectors_.size());
    od.first = displacement_in_ellipsoid(
        1 < mask.helper_vectors_.size()
            ? inverse_rotate_displacement(od.second.displacement_,
                                          ellipsoid_rotation(mask))
            : od.second.displacement_,
        mask.helper_vectors_[0]);
  }
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ellipsoid_mask(const CoordT &coord,
                                               const Mask<CoordT> &mask) {
  return coord_in_ellipsoid_mask<false>(coord, coord, mask);
}

// Parallelotopes (parallelogram, parallelepiped): the cell spanned from the
// corner anchor_ - helper_vectors_[0] (the sum of the half-edges) by the full
// edges helper_vectors_[1] to [D]
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_parallelotope_mask(const CoordT &a,
                                                   const CoordT &b,
                                                   const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_)) {
    assert(CoordT::D < mask.helper_vectors_.size());
    assert(1 < mask.helper_scalars_.size());
    if constexpr (CoordT::D == 2)
      od.first = algebraic_projection_comparison<false>(
          od.second.displacement_ + mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_scalars_[0], mask.helper_scalars_[1]);
    else
      od.first = algebraic_projection_comparison<false>(
          od.second.displacement_ + mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_vectors_[3], mask.helper_scalars_[0],
          mask.helper_scalars_[1]);
  }
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_parallelotope_mask(const CoordT &coord,
                                                   const Mask<CoordT> &mask) {
  return coord_in_parallelotope_mask<false>(coord, coord, mask);
}

// Simplices (triangle, tetrahedron): defined relative to the anchor vertex by
// the edges helper_vectors_[0] to [D - 1], while the bounding disk is centered
// on the simplex: the prefilter uses the disk, the exact test and the
// returned displacement use the anchor
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_simplex_mask(const CoordT &a, const CoordT &b,
                                             const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  if (leq_test<0.>(vector_norm2(placed_displacement<placed>(
                       a, b, mask.bounding_disk_.origin_)),
                   mask.bounding_disk_.radius2_)) {
    assert(CoordT::D <= mask.helper_vectors_.size());
    assert(1 < mask.helper_scalars_.size());
    if constexpr (CoordT::D == 2)
      od.first = algebraic_projection_comparison<true>(
          od.second.displacement_, mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_scalars_[0],
          mask.helper_scalars_[1]);
    else
      od.first = algebraic_projection_comparison<true>(
          od.second.displacement_, mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_scalars_[0], mask.helper_scalars_[1]);
  }
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_simplex_mask(const CoordT &coord,
                                             const Mask<CoordT> &mask) {
  return coord_in_simplex_mask<false>(coord, coord, mask);
}

// Support point of the ellipse or ellipsoid centered at the origin: the
// axis-aligned support in the frame of its axes, placed back with its
// rotation when turned
template <Coordinate CoordT>
inline CoordT ellipsoid_mask_support(const Mask<CoordT> &mask,
                                     const CoordT &direction) {
  assert(0 < mask.helper_vectors_.size());
  if (mask.helper_vectors_.size() == 1)
    return ellipsoid_support(mask.helper_vectors_[0], direction);
  const auto rotation = ellipsoid_rotation(mask);
  return rotate_displacement(
      ellipsoid_support(mask.helper_vectors_[0],
                        inverse_rotate_displacement(direction, rotation)),
      rotation);
}

// Support point of the parallelotope centered at the origin: the sum of its
// half-edges (half of helper_vectors_[1] to [D]), each turned to the side of
// direction, the corner farthest along it (the first half-edge orientation on
// ties)
template <Coordinate CoordT>
inline CoordT parallelotope_mask_support(const Mask<CoordT> &mask,
                                         const CoordT &direction) {
  CoordT corner;
  assert(CoordT::D < mask.helper_vectors_.size());
  for (std::size_t eix = 1; eix <= CoordT::D; ++eix) {
    const CoordT half_edge = mask.helper_vectors_[eix] * 0.5;
    corner = corner + (std::islessequal(0., vector_dot(half_edge, direction))
                           ? half_edge
                           : half_edge.negative());
  }
  return corner;
}

// Support point of the simplex: its farthest vertex, the end of an edge
// helper_vectors_[0] to [D - 1] or the anchor (0) when no edge end lies
// beyond it (the anchor wins ties, listed first as before)
template <Coordinate CoordT>
inline CoordT simplex_mask_support(const Mask<CoordT> &mask,
                                   const CoordT &direction) {
  assert(CoordT::D <= mask.helper_vectors_.size());
  const CoordT edge_end = farthest_point(
      CellEdges<CoordT>(mask.helper_vectors_.data(), CoordT::D), direction);
  return 0. < vector_dot(edge_end, direction) ? edge_end : CoordT();
}

// Support point of the mask for GJK: its farthest point along direction, in
// the frame of anchor_ (absolute for source/target masks, an offset from the
// driver node for blueprints). Balls and the annulus have exact closed-form
// tile tests and never reach GJK.
template <Coordinate CoordT>
inline CoordT mask_support(const Mask<CoordT> &mask, const CoordT &direction) {
  switch (mask.shape_) {
  case MASK_SHAPE::ELLIPTICAL:
  case MASK_SHAPE::ELLIPSOIDAL:
    return mask.anchor_ + ellipsoid_mask_support(mask, direction);

  case MASK_SHAPE::PARALLELOGRAM:
  case MASK_SHAPE::PARALLELEPIPED:
    return mask.anchor_ + parallelotope_mask_support(mask, direction);

  case MASK_SHAPE::TRIANGULAR:
  case MASK_SHAPE::TETRAHEDRAL:
    return mask.anchor_ + simplex_mask_support(mask, direction);

  default:
    assert(false && "Invalid mask shape");
    return mask.anchor_;
  }
}

// Shared by the convex shapes: a mask holding every vertex of a tile holds
// the tile
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_convex_mask(const Mask<CoordT> &,
                                         const Tile<CoordT> &) {
  return OVERLAP_LEVEL::FULL;
}

// A convex mask contains its anchor, so a tile holding the anchor meets the
// mask (the cheap accept the tests below start with). The annulus does not
// contain its anchor (the center): it reaches this accept through the circle
// tests only after its hole reject, which makes it valid there too.
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const Tile<CoordT> &tile) {
  return tile.coord_in_tile(mask.anchor_);
}

// Blueprint placed at the node coord
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const CoordT &coord,
                           const Tile<CoordT> &tile) {
  return tile.coord_in_tile(coord + mask.anchor_);
}

// Balls (circle, sphere), source/target masks: the tile surface point closest
// to the center lies within the radius, widened by exact_filter_margin
template <Coordinate CoordT>
inline bool ball_mask_meets_tile(const Mask<CoordT> &mask,
                                 const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return mask.bounding_disk_
      .coord_in_radius(
          tile.project_point_to_surface(mask.bounding_disk_.origin_),
          exact_filter_margin(mask.bounding_disk_, tile.c_radius_))
      .first;
}

template <Coordinate CoordT>
inline bool mask_support_meets_tile(const Mask<CoordT> &mask,
                                    const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return convex_sets_intersect(
      [&mask](const CoordT &u) { return mask_support(mask, u); },
      [&tile](const CoordT &u) { return tile.support(u); },
      mask.bounding_disk_.origin_ - tile.c_radius_.origin_,
      exact_filter_margin(mask.bounding_disk_, tile.c_radius_));
}

// Ball blueprint placed at the node coord: the tile point closest to the
// center lies within the radius
template <Coordinate CoordT>
inline bool coord_tile_in_ball_blueprint(const Mask<CoordT> &mask,
                                         const CoordT &coord,
                                         const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, coord, tile))
    return true;

  const CoordT center = coord + mask.bounding_disk_.origin_;
  const space_t reach =
      std::sqrt(mask.bounding_disk_.radius2_) +
      exact_filter_margin(
          mask.bounding_disk_,
          CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
          tile.c_radius_);
  return leq_test(distance2(center, tile.project_point_to_surface(center)),
                  reach * reach);
}

// The disk test is cheaper than the query and exact for a circle, so other
// shapes first reject tiles out of reach of the disk placed at the node
template <Coordinate CoordT>
inline bool coord_tile_in_blueprint_support(const Mask<CoordT> &mask,
                                            const CoordT &coord,
                                            const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, coord, tile))
    return true;

  const CircumscribedRadius<CoordT> disk{
      .radius2_ = mask.bounding_disk_.radius2_,
      .origin_ = coord + mask.bounding_disk_.origin_};
  const space_t margin = exact_filter_margin(
      mask.bounding_disk_,
      CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
      tile.c_radius_);
  if (!disk.overlapping_radi(tile.c_radius_, margin).first)
    return false;

  return convex_sets_intersect(
      [&coord, &mask](const CoordT &u) {
        return coord + mask_support(mask, u);
      },
      [&tile](const CoordT &u) { return tile.support(u); },
      disk.origin_ - tile.c_radius_.origin_, margin);
}

// The blueprint meets the displacements B - A, whose support is
// b.support(u) - a.support(-u)
template <Coordinate CoordT>
inline bool tile_pair_in_blueprint_support(const Mask<CoordT> &mask,
                                           const Tile<CoordT> &a,
                                           const Tile<CoordT> &b) {
  return convex_sets_intersect(
      [&mask](const CoordT &u) { return mask_support(mask, u); },
      [&a, &b](const CoordT &u) {
        return b.support(u) - a.support(u.negative());
      },
      mask.bounding_disk_.origin_ - (b.c_radius_.origin_ - a.c_radius_.origin_),
      exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_));
}

// A ball (circle, sphere) is its bounding disk. Take an image of the pair in
// the disk that is k >= 2 periods away along an axis (period P, grid spanning P
// + stagger): its displacement d projects beyond P - stagger. If the center c
// projects within P / 2 - stagger, then (d - c) projects beyond P / 2, so d -
// period is in the disk too, and it is shorter (d projects beyond P / 2 as
// well). Stepping down reaches a tested image (k = +1), which edge wrap then
// takes as the closest; likewise for k <= -2. Such a centered circle loses no
// pair at any radius; the radius is still capped below two periods, which
// covers the centered circles that the offset rows of hexagon grids push past P
// - stagger. Both limits are lowered by EXACT_FILTER_REL_TOL times the period,
// like the bounding disk's.
template <Coordinate CoordT>
inline bool ball_blueprint_within_wrap(const Mask<CoordT> &blueprint,
                                       const CoordT &period,
                                       const space_t stagger) {
  const space_t length = std::sqrt(vector_norm2(period));
  const space_t margin = EXACT_FILTER_REL_TOL * length;
  return bounding_disk_within_wrap(blueprint, period, stagger) ||
         (std::isless(
              std::fabs(vector_dot(blueprint.bounding_disk_.origin_, period)) /
                  length,
              length / 2 - stagger - margin) &&
          std::isless(std::sqrt(blueprint.bounding_disk_.radius2_),
                      2 * length - margin));
}
} // namespace sapi

#endif
