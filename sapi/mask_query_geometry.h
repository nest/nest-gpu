/*
 *  mask_query_geometry.h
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

#ifndef MASK_QUERY_GEOMETRY_H
#define MASK_QUERY_GEOMETRY_H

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
// instantiation: no include of mask.h or tile.h; mask.h includes this header
// after defining Mask.
// Dimension-agnostic mask queries: the initializers of the balls and shells,
// the node tests, the support points and the tile tests, shared by the
// per-shape dispatch of both dimensions (mask_geometry.h). A ball equals its
// bounding disk, so the disk decides it exactly; a shell is decided by the
// ball tests after an exact reject of the sets inside its hole; the other
// (convex) shapes use the exact intersection (GJK) of their support
// (mask_support) with the tiles. All are widened by exact_filter_margin.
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

  mask.bounding_disk_.set_radius2(mask_params[0] * mask_params[0]);
  if (std::signbit(mask_params[0]) || almost_zero(mask.bounding_disk_.radius2_))
    throw std::invalid_argument("Invalid " + name + " mask param");

  mask.bounding_disk_.origin_ = mask.anchor_;
}

// Shells (annulus, spherical shell): the closed shell r_in <= |p - anchor| <=
// r_out, where r_in may be 0 (a ball). The bounding disk is the outer ball,
// centered on the anchor; helper_scalars_[0] holds r_in^2 and
// helper_scalars_[1] r_in (its square root, like a disk's radius_).
template <Coordinate CoordT>
inline void
initialize_shell_mask_helpers(Mask<CoordT> &mask,
                              const std::vector<space_t> &mask_params) {
  const std::string name = MASK_SHAPE_NAMES[uint8_t(mask.shape_)];
  if (mask_params.size() != 2)
    throw std::invalid_argument("Invalid " + name + " mask params vector");

  const space_t inner_radius = mask_params[0];
  const space_t outer_radius = mask_params[1];
  if (std::signbit(inner_radius) || !(inner_radius < outer_radius) ||
      almost_zero(outer_radius * outer_radius))
    throw std::invalid_argument("Invalid " + name + " mask radii");

  mask.bounding_disk_.set_radius2(outer_radius * outer_radius);
  mask.bounding_disk_.origin_ = mask.anchor_;
  mask.helper_scalars_ = {inner_radius * inner_radius,
                          std::sqrt(inner_radius * inner_radius)};
}

// Node tests, dispatched per dimension from coord_in_mask (mask_geometry.h) in
// the per-pair loops of connection_rules.h, which inline them through
// find_minimal_displacement. That depends on GCC's per-callee and unit-wide
// inlining limits, which sapi_kernel raises (CMakeLists.txt): without them the
// helper layers below pushed the dispatch out of line (about 30% slower
// connection generation, measured 2026-11-25). Check the per-pair functions
// for calls after changing a node test. The cell tests check once that the
// helper vectors hold the edges (InplaceVector's operator[] does not check) and
// call the overload of their dimension.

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
// Returns that displacement of b, flagged whether it lies within the bounding
// disk (the prefilter of the exact shape test).
template <bool placed, Coordinate CoordT>
inline OptDisp<CoordT> anchor_displacement_in_disk(const CoordT &a,
                                                   const CoordT &b,
                                                   const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  od.first = leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_);
  return od;
}

// A ball is its bounding disk
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &a, const CoordT &b,
                                          const Mask<CoordT> &mask) {
  return anchor_displacement_in_disk<placed>(a, b, mask);
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &coord,
                                          const Mask<CoordT> &mask) {
  return coord_in_ball_mask<false>(coord, coord, mask);
}

// Shells: within the outer radius and not inside the inner one. The inner test
// is exact (no leq_test tolerance); the tile filters only reject with a margin
template <Coordinate CoordT>
inline bool displacement_in_shell(const space_t distance2,
                                  const Mask<CoordT> &mask) {
  // The size check only for the pairs within the outer radius, like the
  // other node tests after their prefilter
  if (!leq_test<0.>(distance2, mask.bounding_disk_.radius2_))
    return false;
  assert(0 < mask.helper_scalars_.size());
  return !(distance2 < mask.helper_scalars_[0]);
}

template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_shell_mask(const CoordT &a, const CoordT &b,
                                           const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  od.first = displacement_in_shell(od.second.distance2_, mask);
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_shell_mask(const CoordT &coord,
                                           const Mask<CoordT> &mask) {
  return coord_in_shell_mask<false>(coord, coord, mask);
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
  auto od = anchor_displacement_in_disk<placed>(a, b, mask);
  if (od.first) {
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
  auto od = anchor_displacement_in_disk<placed>(a, b, mask);
  if (od.first) {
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
// driver node for blueprints). Balls and shells have exact closed-form tile
// tests and never reach GJK.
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
    assert(false && "Mask shape has no support function");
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
// mask (the cheap accept the tests below start with). A shell does not contain
// its anchor (the center): it reaches this accept through the ball tests only
// after its hole reject, which makes it valid there too.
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
      mask.bounding_disk_.radius_ +
      exact_filter_margin(
          mask.bounding_disk_,
          CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
          tile.c_radius_);
  return leq_test(distance2(center, tile.project_point_to_surface(center)),
                  reach * reach);
}

// Ball blueprint, tile pairs: A' = A + center and B lie within the radius of
// each other
template <Coordinate CoordT>
inline bool tile_pair_in_ball_blueprint(const Mask<CoordT> &mask,
                                        const Tile<CoordT> &a,
                                        const Tile<CoordT> &b) {
  const space_t reach =
      mask.bounding_disk_.radius_ +
      exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_);
  return tiles_within_range(a, b, mask.bounding_disk_.origin_, reach * reach);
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
      .radius_ = mask.bounding_disk_.radius_,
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

// Shell tile tests. The shell is not convex and its anchor (the center) is not
// in it, so it has none of the convex shortcuts. A tile (or, for blueprint
// pairs, the displacement set B - A - anchor) is convex and connected: it
// meets the closed shell iff it is not inside the open inner ball and meets
// the outer ball (it then holds points at distance <= r_out and >= r_in, hence
// one in between). It is inside the inner ball iff its farthest vertex is, so
// that reject is exact; it applies only below r_in - margin, which keeps it
// sound. After it, the outer ball decides through the ball tests. Those start
// with the anchor (here the center) in the tile, which the surface distance
// would miss and which, after the reject, means the tile meets the shell.

// Whether a convex set is inside the inner ball by more than margin: its
// farthest point from the center, a vertex, lies below r_in - margin (the
// loop over the vertices in farthest_distance2 gives its squared distance).
// Two bounds decide most sets without the loop: point_distance2, the squared
// distance of one vertex (the loop's first term, so the same verdict), keeps
// sets reaching past the hole; farthest_bound, at least the farthest
// distance, rejects sets well inside it.
template <Coordinate CoordT, typename FarthestDistance2>
inline bool inside_shell_hole(const Mask<CoordT> &mask,
                              const space_t point_distance2,
                              const space_t farthest_bound,
                              const FarthestDistance2 &farthest_distance2,
                              const space_t margin) {
  assert(1 < mask.helper_scalars_.size());
  const space_t reach = mask.helper_scalars_[1] - margin;
  if (!(0. < reach) || !(point_distance2 < reach * reach))
    return false;

  return farthest_bound < reach || farthest_distance2() < reach * reach;
}

// A bound on the farthest distance of a tile's points from point: the
// distance of its circumscribed center plus its circumscribed radius
template <Coordinate CoordT>
inline space_t farthest_bound(const Tile<CoordT> &tile, const CoordT &point) {
  return std::sqrt(distance2(tile.c_radius_.origin_, point)) +
         tile.c_radius_.radius_;
}

// FULL only if the tile also misses the open inner ball (by more than the
// margin): its point closest to the center lies at r_in or beyond. With
// r_in = 0 that ball is empty and the shell is the closed ball, which is
// convex.
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_shell_mask(const Mask<CoordT> &mask,
                                        const Tile<CoordT> &tile) {
  assert(1 < mask.helper_scalars_.size());
  if (!(0. < mask.helper_scalars_[0]))
    return OVERLAP_LEVEL::FULL;

  if (tile.coord_in_tile(mask.bounding_disk_.origin_))
    return OVERLAP_LEVEL::PARTIAL;

  const space_t reach =
      mask.helper_scalars_[1] +
      exact_filter_margin(mask.bounding_disk_, tile.c_radius_);
  return leq_test(reach * reach, distance2(mask.bounding_disk_.origin_,
                                           tile.project_point_to_surface(
                                               mask.bounding_disk_.origin_)))
             ? OVERLAP_LEVEL::FULL
             : OVERLAP_LEVEL::PARTIAL;
}

template <Coordinate CoordT>
inline bool shell_mask_meets_tile(const Mask<CoordT> &mask,
                                  const Tile<CoordT> &tile) {
  assert(0 < tile.vertices_.size());
  if (inside_shell_hole(
          mask, distance2(tile.vertices_[0], mask.bounding_disk_.origin_),
          farthest_bound(tile, mask.bounding_disk_.origin_),
          [&] {
            return max_distance2(tile.vertices_, mask.bounding_disk_.origin_);
          },
          exact_filter_margin(mask.bounding_disk_, tile.c_radius_)))
    return false;

  return ball_mask_meets_tile(mask, tile);
}

// Blueprint placed at the node coord
template <Coordinate CoordT>
inline bool coord_tile_in_shell_blueprint(const Mask<CoordT> &mask,
                                          const CoordT &coord,
                                          const Tile<CoordT> &tile) {
  const CoordT center = coord + mask.bounding_disk_.origin_;
  assert(0 < tile.vertices_.size());
  if (inside_shell_hole(
          mask, distance2(tile.vertices_[0], center),
          farthest_bound(tile, center),
          [&] { return max_distance2(tile.vertices_, center); },
          exact_filter_margin(
              mask.bounding_disk_,
              CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
              tile.c_radius_)))
    return false;

  return coord_tile_in_ball_blueprint(mask, coord, tile);
}

// Blueprint tile pairs: the displacements B - A - anchor. Every displacement
// lies within the sum of the two circumscribed radii of the difference of the
// centers.
template <Coordinate CoordT>
inline bool tile_pair_in_shell_blueprint(const Mask<CoordT> &mask,
                                         const Tile<CoordT> &a,
                                         const Tile<CoordT> &b) {
  assert(0 < a.vertices_.size() && 0 < b.vertices_.size());
  if (inside_shell_hole(
          mask,
          distance2(b.vertices_[0],
                    a.vertices_[0] + mask.bounding_disk_.origin_),
          std::sqrt(
              distance2(b.c_radius_.origin_,
                        a.c_radius_.origin_ + mask.bounding_disk_.origin_)) +
              a.c_radius_.radius_ + b.c_radius_.radius_,
          [&] {
            return max_difference_norm2(a.vertices_, b.vertices_,
                                        mask.bounding_disk_.origin_);
          },
          exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_)))
    return false;

  return tile_pair_in_ball_blueprint(mask, a, b);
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
          std::isless(blueprint.bounding_disk_.radius_, 2 * length - margin));
}
} // namespace sapi

#endif
