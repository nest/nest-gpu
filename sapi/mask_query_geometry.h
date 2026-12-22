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

/**
 * @file mask_query_geometry.h
 * @brief Dimension-agnostic mask queries: the initializers of the balls and
 * shells, the node tests, the support points, the tile tests and the edge
 * wrap reach tests of the blueprint, shared by both dimensions.
 *
 * The per-shape dispatch of both dimensions (`mask_geometry.h`) calls these
 * templates, which depend on the dimension only through single expressions
 * (`if constexpr` on `CoordT::D`). The per-dimension files `mask2d_geometry.*`
 * and `mask3d_geometry.*` keep only the initializers whose parameters differ by
 * dimension. The terms (mask, anchor, bounding disk, helper vectors and
 * scalars, source and target mask, blueprint) are defined in `mask.h`. The
 * templates are over `Mask` and `Tile`, which they need complete only at
 * instantiation, so the file includes neither `mask.h` nor `tile.h`;
 * `mask.h` includes this header after defining `Mask`.
 *
 * The shapes, with their parameters and how the helpers hold them:
 * - A ball (circle, sphere) has one radius. Its bounding disk is the ball,
 *   centered on the anchor, and it has no helpers. A blueprint's squared
 *   radius, like the sizes of the other curved blueprints, is widened by the
 *   rounding of positions far from the origin (`scale_mask_to_positions`).
 * - A shell (annulus, spherical shell) is the closed shell
 *   `r_in <= |p - anchor| <= r_out` (`r_in` may be 0, which makes it a ball).
 *   Its bounding disk is the outer ball, centered on the anchor, which lies in
 *   the hole. `helper_scalars_` holds `r_in^2` and `r_in`.
 * - An ellipse or ellipsoid, centered on the anchor, has `helper_vectors_[0]`
 *   with its squared semi-axes. When it is turned, the rotation follows in
 *   `helper_vectors_` (see `ellipsoid_rotation`).
 * - A parallelotope (parallelogram, parallelepiped) is centered on the anchor.
 *   `helper_vectors_[0]` is the sum of its half-edges, the offset of the corner
 *   `anchor_ - helper_vectors_[0]` from which the full edges
 *   `helper_vectors_[1]` to `[D]` span the cell; `helper_scalars_` holds the
 *   determinant and the closing tolerances of that cell
 *   (`cell_determinant`, `cell_tolerances`; a blueprint's tolerances are
 *   rescaled to the positions it is applied to by `scale_mask_to_positions`).
 * - A simplex (triangle, tetrahedron) is defined from its anchor vertex by the
 *   edge vectors `helper_vectors_[0]` to `[D - 1]`, with the determinant and
 *   numerator tolerances of that cell in `helper_scalars_`. Its bounding disk
 *   is the smallest enclosing ball, centered on the simplex, not on the anchor.
 *
 * Squared sizes within `SP_EPSILON` of zero are degenerate for every shape, and
 * the node tests compare relative to the squared size.
 *
 * The node tests, the support points and the tile tests share one structure.
 * The node tests are dispatched per dimension from `coord_in_mask`
 * (`mask_geometry.h`) in the per-pair loops of `connection_rules.h`, which
 * inline them through `find_minimal_displacement`. That depends on the
 * per-callee and unit-wide inlining limits of GCC, which `sapi_kernel` raises
 * in its CMake file: without them the helper layers pushed the dispatch out of
 * line and connection generation was about 30% slower (measured 2026-11-25).
 * After changing a node test, check the per-pair functions for calls. The
 * squared distances compare with `leq_test<0.>` (floor 0), so they are
 * relative to the squared size of the mask at any length scale. The one-node
 * forms (source and target masks, tile vertices) are the pair forms with
 * `placed = false`: the mask stays at its anchor and the source `a` is unused,
 * so they pass the node itself as a reference that constructs nothing. A zero
 * source would cost an addition per coordinate (`0. + x` does not fold at
 * compile time). The cell tests check once that the helper vectors hold the
 * edges (`InplaceVector::operator[]` does not check) and call the overload of
 * their dimension.
 *
 * The tile tests (`*_meets_tile`, `*_in_blueprint`, `tile_pair_in_*`) are the
 * last stage of the tile filters of `Mask` and are exact up to
 * `exact_filter_margin`: a ball equals its bounding disk, so closed-form
 * distance tests decide it exactly; a shell is decided by the ball tests after
 * an exact reject of the sets inside its hole; the other (convex) shapes use
 * the exact intersection query (GJK, `convex_intersection.h`) of their support
 * (`mask_support`) with the tiles. Balls and shells never reach GJK. A convex
 * mask contains its anchor, so a tile holding the anchor meets the mask, the
 * cheap accept that the tests start with (`anchor_in_tile`); the generic
 * tile tests of `mask.h` assume neither convexity nor an anchor in the mask. A
 * test on a tile pair works on the displacement set `B - A`, with `A`
 * the driver tile and `B` the pool tile, which is convex and connected (the
 * driver and pool tiles and nodes are defined in `spatial_communication.h`).
 *
 * The edge wrap reach tests (`bounding_disk_within_wrap` for every shape,
 * `ball_blueprint_within_wrap` for balls) decide whether the -1, 0, +1 period
 * images suffice for a blueprint; `blueprint_within_wrap` (`mask_geometry.h`)
 * dispatches to them per shape.
 *
 * @ingroup masks
 */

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

namespace sapi {
/**
 * @brief Sets the bounding disk of a ball mask (circle, sphere).
 *
 * The parameter is the radius. The bounding disk is the ball itself, centered
 * on the anchor.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] mask ball mask with `shape_` and `anchor_` set; its bounding
 *        disk is set
 * @param mask_params the radius
 * @throws std::invalid_argument ("Invalid <shape> mask params vector") if the
 *         parameter count is not 1, or ("Invalid <shape> mask param") if the
 *         radius is negative or its square is almost zero
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 *
 * @ingroup masks
 */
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

/**
 * @brief Sets the bounding disk and the helper scalars of a shell mask
 * (annulus, spherical shell).
 *
 * The parameters are the inner and the outer radius, `r_in` and `r_out`, of
 * the closed shell `r_in <= |p - anchor| <= r_out`, where `r_in` may be 0 (a
 * ball). The bounding disk is the outer ball, centered on the anchor.
 * `helper_scalars_[0]` holds `r_in^2` and `helper_scalars_[1]` holds `r_in`
 * (the square root of the stored square, like a disk's `radius_`), so the hole
 * reject and the `FULL` conclusion take no square root per call.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] mask shell mask with `shape_` and `anchor_` set; its bounding
 *        disk and helper scalars are set
 * @param mask_params the radii `{r_in, r_out}`
 * @throws std::invalid_argument ("Invalid <shape> mask params vector") if the
 *         parameter count is not 2, or ("Invalid <shape> mask radii") unless
 *         `r_in` is non-negative with the sign bit clear (`-0.0` is
 *         rejected), `r_in < r_out` and `r_out^2` is not almost zero
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 *
 * @ingroup masks
 */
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

/**
 * @brief Displacement of a node from a point of the mask, with the mask placed
 * at a driver node or left in place.
 *
 * @tparam placed `true` for the mask placed at `a`: `b - (a + point)`; `false`
 *         for the mask left in place: `b - point`, with `a` unused
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param point point of the mask, in the frame of the mask
 * @return the displacement
 *
 * @ingroup masks
 */
template <bool placed, Coordinate CoordT>
inline CoordT placed_displacement(const CoordT &a, const CoordT &b,
                                  const CoordT &point) {
  if constexpr (placed)
    return b - (a + point);
  else
    return b - point;
}

/**
 * @brief The anchor displacement of a node, flagged whether it lies within the
 * bounding disk: the prefilter of the exact shape tests of the centered
 * shapes.
 *
 * Centered shapes (balls, ellipsoids, parallelotopes) have the bounding disk
 * centered on the anchor, so the displacement from the disk's center is the
 * displacement from the anchor. The comparison is relative to the squared
 * radius (`leq_test<0.>`).
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused), see `placed_displacement`
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask a mask centered on its anchor
 * @return whether the displacement lies within the bounding disk, and the
 *         displacement from the anchor
 *
 * @ingroup masks
 */
template <bool placed, Coordinate CoordT>
inline OptDisp<CoordT> anchor_displacement_in_disk(const CoordT &a,
                                                   const CoordT &b,
                                                   const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  od.first = leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_);
  return od;
}

/**
 * @brief Node test of a ball mask (circle, sphere): a ball is its bounding
 * disk.
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused)
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask ball mask
 * @return whether the node is in the ball, and its displacement from the
 *         anchor
 * @see anchor_displacement_in_disk
 *
 * @ingroup masks
 */
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &a, const CoordT &b,
                                          const Mask<CoordT> &mask) {
  return anchor_displacement_in_disk<placed>(a, b, mask);
}

/**
 * @brief One-node form of `coord_in_ball_mask`, for a mask left in place.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask ball mask
 * @return whether the node is in the ball, and its displacement from the
 *         anchor
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ball_mask(const CoordT &coord,
                                          const Mask<CoordT> &mask) {
  return coord_in_ball_mask<false>(coord, coord, mask);
}

/**
 * @brief Whether a squared distance from the center lies in a shell: within
 * the outer radius and not inside the inner one.
 *
 * The outer test has the relative tolerance of every node test
 * (`leq_test<0.>` against `r_out^2`). Only the pairs within the outer radius
 * reach the inner test, `!(distance2 < r_in^2)`, with no tolerance: a
 * blueprint's stored `r_in^2` is already narrowed by the rounding of the
 * displacement (`scale_mask_to_positions`), and a source or target mask's
 * displacement rounds within the relative tolerance, so points on either
 * sphere are in the mask. With `r_in = 0` the inner test always passes. The
 * tile filters only reject with a margin, so they do not reject a node that
 * this test accepts, within the conditions stated in the class comment of
 * `Mask` (`mask.h`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param distance2 squared distance of the node from the anchor
 * @param mask shell mask
 * @return whether the node is in the shell
 * @pre `mask.helper_scalars_` is not empty (asserted, after the outer test, as
 *      in the other node tests after their prefilter).
 *
 * @ingroup masks
 */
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

/**
 * @brief Node test of a shell mask (annulus, spherical shell).
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused)
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask shell mask
 * @return whether the node is in the shell, and its displacement from the
 *         anchor (the center)
 * @see displacement_in_shell
 *
 * @ingroup masks
 */
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_shell_mask(const CoordT &a, const CoordT &b,
                                           const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  od.first = displacement_in_shell(od.second.distance2_, mask);
  return od;
}

/**
 * @brief One-node form of `coord_in_shell_mask`, for a mask left in place.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask shell mask
 * @return whether the node is in the shell, and its displacement from the
 *         anchor
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_shell_mask(const CoordT &coord,
                                           const Mask<CoordT> &mask) {
  return coord_in_shell_mask<false>(coord, coord, mask);
}

/**
 * @brief Rotation of a turned ellipse or ellipsoid, stored after its squared
 * semi-axes (`helper_vectors_[0]`).
 *
 * In 2D it is the (cos, sin) of the angle, `helper_vectors_[1]`; in 3D the
 * three rows of `R`, `helper_vectors_[1]` to `[3]`. Ellipses and ellipsoids
 * turn clockwise like the tiles: `inverse_rotate_displacement` maps
 * displacements into the frame of the axes and `rotate_displacement` back.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask turned ellipse or ellipsoid
 * @return the (cos, sin) coordinate in 2D, a `Rotation3D` view of the helper
 *         vectors in 3D
 * @pre `mask.helper_vectors_` holds the rotation: more than 1 vector in 2D,
 *      more than 3 in 3D (asserted).
 *
 * @ingroup masks
 */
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

/**
 * @brief Node test of an ellipse or ellipsoid mask.
 *
 * After the bounding-disk prefilter, the displacement from the anchor is
 * mapped into the frame of the axes (when the ellipse is turned, that is, when
 * `helper_vectors_` holds more than the squared semi-axes) and tested against
 * the squared semi-axes with `displacement_in_ellipsoid`.
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused)
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask ellipse or ellipsoid mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 * @pre `mask.helper_vectors_` is not empty (asserted after the prefilter).
 * @see ellipsoid_rotation
 *
 * @ingroup masks
 */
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

/**
 * @brief One-node form of `coord_in_ellipsoid_mask`, for a mask left in place.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask ellipse or ellipsoid mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_ellipsoid_mask(const CoordT &coord,
                                               const Mask<CoordT> &mask) {
  return coord_in_ellipsoid_mask<false>(coord, coord, mask);
}

/**
 * @brief Node test of a parallelotope mask (parallelogram, parallelepiped).
 *
 * After the bounding-disk prefilter, the exact test is the cell test
 * (`algebraic_projection_comparison`) of the cell spanned from the corner
 * `anchor_ - helper_vectors_[0]` (the sum of the half-edges) by the full edges
 * `helper_vectors_[1]` to `[D]`, with the determinant and numerator tolerances
 * in `helper_scalars_`.
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused)
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask parallelotope mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 * @pre `mask.helper_vectors_` holds more than `D` vectors and
 *      `mask.helper_scalars_` more than `D` (asserted after the prefilter).
 *
 * @ingroup masks
 */
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_parallelotope_mask(const CoordT &a,
                                                   const CoordT &b,
                                                   const Mask<CoordT> &mask) {
  auto od = anchor_displacement_in_disk<placed>(a, b, mask);
  if (od.first) {
    assert(CoordT::D < mask.helper_vectors_.size());
    assert(CoordT::D < mask.helper_scalars_.size());
    if constexpr (CoordT::D == 2)
      od.first = algebraic_projection_comparison<false>(
          od.second.displacement_ + mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_scalars_[0],
          stored_cell_tolerances<CoordT>(mask.helper_scalars_));
    else
      od.first = algebraic_projection_comparison<false>(
          od.second.displacement_ + mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_vectors_[3], mask.helper_scalars_[0],
          stored_cell_tolerances<CoordT>(mask.helper_scalars_));
  }
  return od;
}

/**
 * @brief One-node form of `coord_in_parallelotope_mask`, for a mask left in
 * place.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask parallelotope mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_parallelotope_mask(const CoordT &coord,
                                                   const Mask<CoordT> &mask) {
  return coord_in_parallelotope_mask<false>(coord, coord, mask);
}

/**
 * @brief Node test of a simplex mask (triangle, tetrahedron).
 *
 * The simplex is defined relative to the anchor vertex by the edges
 * `helper_vectors_[0]` to `[D - 1]`, while the bounding disk is centered on the
 * simplex: the prefilter uses the disk, the exact cell test
 * (`algebraic_projection_comparison`, with the determinant and numerator
 * tolerances of `helper_scalars_`) and the returned displacement use the
 * anchor.
 *
 * @tparam placed `true` for the mask placed at `a`, `false` for the mask left
 *         in place (`a` unused)
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask simplex mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 * @pre `mask.helper_vectors_` holds at least `D` vectors and
 *      `mask.helper_scalars_` more than `D` (asserted after the prefilter).
 *
 * @ingroup masks
 */
template <bool placed = true, Coordinate CoordT>
inline OptDisp<CoordT> coord_in_simplex_mask(const CoordT &a, const CoordT &b,
                                             const Mask<CoordT> &mask) {
  OptDisp<CoordT> od(false, construct_displacement(placed_displacement<placed>(
                                a, b, mask.anchor_)));
  if (leq_test<0.>(vector_norm2(placed_displacement<placed>(
                       a, b, mask.bounding_disk_.origin_)),
                   mask.bounding_disk_.radius2_)) {
    assert(CoordT::D <= mask.helper_vectors_.size());
    assert(CoordT::D < mask.helper_scalars_.size());
    if constexpr (CoordT::D == 2)
      od.first = algebraic_projection_comparison<true>(
          od.second.displacement_, mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_scalars_[0],
          stored_cell_tolerances<CoordT>(mask.helper_scalars_));
    else
      od.first = algebraic_projection_comparison<true>(
          od.second.displacement_, mask.helper_vectors_[0],
          mask.helper_vectors_[1], mask.helper_vectors_[2],
          mask.helper_scalars_[0],
          stored_cell_tolerances<CoordT>(mask.helper_scalars_));
  }
  return od;
}

/**
 * @brief One-node form of `coord_in_simplex_mask`, for a mask left in place.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask simplex mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_simplex_mask(const CoordT &coord,
                                             const Mask<CoordT> &mask) {
  return coord_in_simplex_mask<false>(coord, coord, mask);
}

/**
 * @brief Support point of the ellipse or ellipsoid centered at the origin.
 *
 * The axis-aligned support in the frame of its axes (`ellipsoid_support`),
 * placed back with its rotation when the mask is turned.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask ellipse or ellipsoid mask
 * @param direction direction to maximize the dot product along
 * @return the support point, relative to the anchor
 * @pre `mask.helper_vectors_` is not empty (asserted).
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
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

/**
 * @brief Support point of the parallelotope centered at the origin.
 *
 * The sum of its half-edges (half of `helper_vectors_[1]` to `[D]`), each
 * turned to the side of `direction`: the corner farthest along it (the first
 * half-edge orientation on ties).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask parallelotope mask
 * @param direction direction to maximize the dot product along
 * @return the support point, relative to the anchor
 * @pre `mask.helper_vectors_` holds more than `D` vectors (asserted).
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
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

/**
 * @brief Support point of the simplex.
 *
 * Its farthest vertex: the end of an edge `helper_vectors_[0]` to `[D - 1]`,
 * or the anchor (the origin) when no edge end lies beyond it. The anchor wins
 * ties: an edge end is returned only if its dot product with the direction is
 * strictly positive.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask simplex mask
 * @param direction direction to maximize the dot product along
 * @return the support point, relative to the anchor
 * @pre `mask.helper_vectors_` holds at least `D` vectors (asserted).
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline CoordT simplex_mask_support(const Mask<CoordT> &mask,
                                   const CoordT &direction) {
  assert(CoordT::D <= mask.helper_vectors_.size());
  const CoordT edge_end = farthest_point(
      CellEdges<CoordT>(mask.helper_vectors_.data(), CoordT::D), direction);
  return 0. < vector_dot(edge_end, direction) ? edge_end : CoordT();
}

/**
 * @brief Support point of a convex mask for the intersection query: its
 * farthest point along a direction.
 *
 * The support is the anchor plus the support of the shape, so it is in the
 * frame of `anchor_` (absolute for source and target masks, an offset from the
 * driver node for blueprints). Balls and shells have exact closed-form tile
 * tests and never reach the query, so they have no support function.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask ellipse, ellipsoid, parallelotope or simplex mask
 * @param direction direction to maximize the dot product along
 * @return the support point
 * @pre `mask.shape_` is one of those shapes (asserted; any other shape
 *      returns the anchor).
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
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

/**
 * @brief Overlap of a convex mask with a tile whose vertices all lie in it,
 * shared by the convex shapes.
 *
 * A convex mask holding every vertex of a tile holds the tile, so the answer is
 * always `FULL`; the arguments are unused.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @return `FULL`
 * @see overlap_with_all_vertices_in_shell_mask
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_convex_mask(const Mask<CoordT> &,
                                         const Tile<CoordT> &) {
  return OVERLAP_LEVEL::FULL;
}

/**
 * @brief Whether a tile holds the anchor of a source or target mask.
 *
 * A convex mask contains its anchor, so a tile holding the anchor meets the
 * mask: the cheap accept that the tile tests below start with. For the
 * closed-form ball tests it is required for correctness, because the
 * perimeter or surface projection misses a small mask inside a large tile; for
 * the intersection-query shapes it is only a fast path. A shell does not
 * contain its anchor (the center): it reaches this accept through the ball
 * tests only after its hole reject, which makes it valid there too.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask source or target mask
 * @param tile tile to test
 * @return whether `tile` holds `mask.anchor_`
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const Tile<CoordT> &tile) {
  return tile.coord_in_tile(mask.anchor_);
}

/**
 * @brief Whether a tile holds the anchor of a blueprint placed at a driver
 * node.
 *
 * Blueprint overload of `anchor_in_tile`, with the same accept.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask blueprint
 * @param coord position of the driver node
 * @param tile tile to test
 * @return whether `tile` holds `coord + mask.anchor_`
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const CoordT &coord,
                           const Tile<CoordT> &tile) {
  return tile.coord_in_tile(coord + mask.anchor_);
}

/**
 * @brief Whether a ball mask (circle, sphere) meets a tile.
 *
 * Closed form: the tile's surface point closest to the center lies within the
 * radius, widened by `exact_filter_margin`; before that, the anchor accept
 * (`anchor_in_tile`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask ball mask, source or target
 * @param tile tile to test
 * @return whether the mask meets the tile
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool ball_mask_meets_tile(const Mask<CoordT> &mask,
                                 const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return mask.bounding_disk_
      .coord_in_radius(
          tile.project_point_to_surface(mask.bounding_disk_.origin_),
          exact_filter_margin(mask.position_scale_, mask.node_band_,
                              mask.bounding_disk_, tile.c_radius_))
      .first;
}

/**
 * @brief Whether a convex mask other than a ball (ellipse, ellipsoid,
 * parallelotope, simplex) meets a tile.
 *
 * After the anchor accept (`anchor_in_tile`), an exact intersection query
 * (`convex_sets_intersect`) of the mask's support (`mask_support`) with the
 * tile's support, with `exact_filter_margin` as its margin: it reports
 * separated only when its distance bound exceeds the margin, and every
 * uncertain outcome counts as an intersection.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask convex mask, source or target
 * @param tile tile to test
 * @return whether the mask meets the tile
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool mask_support_meets_tile(const Mask<CoordT> &mask,
                                    const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return convex_sets_intersect(
      [&mask](const CoordT &u) { return mask_support(mask, u); },
      [&tile](const CoordT &u) { return tile.support(u); },
      mask.bounding_disk_.origin_ - tile.c_radius_.origin_,
      exact_filter_margin(mask.position_scale_, mask.node_band_,
                          mask.bounding_disk_, tile.c_radius_));
}

/**
 * @brief Whether a ball blueprint (circle, sphere) placed at a driver node
 * meets a tile.
 *
 * Closed form: after the anchor accept (`anchor_in_tile`), the tile's surface
 * point closest to the center lies within the radius, widened by
 * `exact_filter_margin` over the mask's bounding disk, the node and the tile's
 * disk.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask ball blueprint
 * @param coord position of the driver node
 * @param tile tile to test
 * @return whether the blueprint placed at `coord` meets the tile
 *
 * @ingroup masks
 */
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
          mask.position_scale_, mask.node_band_, mask.bounding_disk_,
          CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
          tile.c_radius_);
  return leq_test(distance2(center, tile.project_point_to_surface(center)),
                  reach * reach);
}

/**
 * @brief Whether a ball blueprint (circle, sphere) holds a displacement of a
 * tile pair.
 *
 * The translated driver tile `A' = A + center` and the pool tile `B` lie within
 * the radius of each other (`tiles_within_range`), widened by
 * `exact_filter_margin`. There is no anchor accept. Circle and sphere share
 * the test; `tiles_within_range` measures the distance of the offset point to
 * the Minkowski difference `B - A` in 2D and runs an exact intersection query
 * in 3D.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask ball blueprint
 * @param a driver tile
 * @param b pool tile
 * @return whether the blueprint holds a displacement `q - p` of the tiles
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool tile_pair_in_ball_blueprint(const Mask<CoordT> &mask,
                                        const Tile<CoordT> &a,
                                        const Tile<CoordT> &b) {
  const space_t reach =
      mask.bounding_disk_.radius_ +
      exact_filter_margin(mask.position_scale_, mask.node_band_,
                          mask.bounding_disk_, a.c_radius_, b.c_radius_);
  return tiles_within_range(a, b, mask.bounding_disk_.origin_, reach * reach);
}

/**
 * @brief Whether a convex blueprint other than a ball placed at a driver node
 * meets a tile.
 *
 * After the anchor accept (`anchor_in_tile`), the bounding disk placed at the
 * node is tested against the tile's disk with `exact_filter_margin`: the disk
 * test is cheaper than the query (and is the whole test for a ball), so other
 * shapes first reject the tiles out of its reach. Then an exact intersection
 * query (`convex_sets_intersect`) of the node-placed mask support with the
 * tile support decides.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask convex blueprint
 * @param coord position of the driver node
 * @param tile tile to test
 * @return whether the blueprint placed at `coord` meets the tile
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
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
      mask.position_scale_, mask.node_band_, mask.bounding_disk_,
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

/**
 * @brief Whether a convex blueprint other than a ball holds a displacement of
 * a tile pair.
 *
 * An exact intersection query (`convex_sets_intersect`) of the mask's support
 * with the displacements `B - A` of the tiles, whose support is
 * `b.support(u) - a.support(-u)`, with `exact_filter_margin` as its margin.
 * There is no anchor accept.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask convex blueprint
 * @param a driver tile
 * @param b pool tile
 * @return whether the blueprint holds a displacement of the tiles
 * @see convex_sets_intersect
 *
 * @ingroup masks
 */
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
      exact_filter_margin(mask.position_scale_, mask.node_band_,
                          mask.bounding_disk_, a.c_radius_, b.c_radius_));
}

/**
 * @brief Whether a convex set lies inside the inner ball of a shell by more
 * than a margin: the exact hole reject of the shell tile tests.
 *
 * The shell is not convex and its anchor (the center) is not in it, so it has
 * none of the convex shortcuts. A tile (or, for blueprint pairs, the
 * displacement set `B - A - anchor`) is convex and connected: it meets the
 * closed shell iff it is not inside the open inner ball and meets the outer
 * ball (it then holds points at a distance of at most `r_out` and at least
 * `r_in`, hence one in between). A convex set is inside the inner ball iff its
 * farthest point from the center does, and that point is a vertex, so the
 * reject is exact. It applies only below `reach = r_in - margin`, which keeps
 * it sound: with `r_in <= margin` it never fires. After it, the outer ball
 * decides through the ball tests.
 *
 * The farthest distance is the loop over the vertices that
 * `farthest_distance2` runs (`max_distance2`, or `max_difference_norm2` for
 * tile pairs). Two cheap terms decide most sets without the loop:
 * `point_distance2`, the squared distance of one vertex (the loop's first
 * term, so with the same verdict), keeps the sets that reach past the hole; and
 * `farthest_bound`, at least the farthest distance, rejects the sets well
 * inside it.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam FarthestDistance2 callable returning the squared farthest distance
 *         from the center
 * @param mask shell mask
 * @param point_distance2 squared distance of one vertex of the set from the
 *        center
 * @param farthest_bound upper bound of the farthest distance from the center
 * @param farthest_distance2 callable computing the squared farthest distance
 * @param margin absolute margin, `exact_filter_margin` of the test
 * @return whether the set is inside the inner ball by more than `margin`
 * @pre `mask.helper_scalars_` holds more than 1 scalar (asserted).
 *
 * @ingroup masks
 */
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

/**
 * @brief Upper bound on the farthest distance of a tile's points from a point.
 *
 * The distance of the tile's circumscribed center plus its circumscribed
 * radius.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param tile tile
 * @param point the point
 * @return the bound
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline space_t farthest_bound(const Tile<CoordT> &tile, const CoordT &point) {
  return std::sqrt(distance2(tile.c_radius_.origin_, point)) +
         tile.c_radius_.radius_;
}

/**
 * @brief Overlap of a shell mask with a tile whose vertices all lie in it.
 *
 * Holding every vertex does not mean holding the tile, because the tile can
 * still reach into the hole. The answer is `FULL` only if the tile also misses
 * the open inner ball by more than `exact_filter_margin`: the shell's center is
 * not in the tile, and the tile's point closest to the shell's center is at
 * least `r_in` plus the margin away (compared with `leq_test`). Otherwise it
 * is `PARTIAL`. With `r_in = 0` the hole is empty and the shell is the closed
 * ball, which is convex, so the answer is `FULL`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask shell mask, source or target
 * @param tile tile with every vertex in the mask
 * @return `FULL` or `PARTIAL`
 * @pre `mask.helper_scalars_` holds more than 1 scalar (asserted).
 * @see overlap_with_all_vertices_in_convex_mask
 *
 * @ingroup masks
 */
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
      exact_filter_margin(mask.position_scale_, mask.node_band_,
                          mask.bounding_disk_, tile.c_radius_);
  return leq_test(reach * reach, distance2(mask.bounding_disk_.origin_,
                                           tile.project_point_to_surface(
                                               mask.bounding_disk_.origin_)))
             ? OVERLAP_LEVEL::FULL
             : OVERLAP_LEVEL::PARTIAL;
}

/**
 * @brief Whether a shell mask meets a tile.
 *
 * The hole reject (`inside_shell_hole`, over the tile's vertices) comes first;
 * after it, the ball test (`ball_mask_meets_tile`) decides the outer ball
 * exactly. Its anchor accept, here the center in the tile, is valid only after
 * the reject: a tile that holds the center and is not inside the hole holds
 * points at distance 0 and at least `r_in - margin`, so it holds a point of
 * the shell up to the margin.
 * The accept is required, not just a fast path, because the surface projection
 * measures the distance to the closest perimeter point and misses a small shell
 * inside a large tile.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask shell mask, source or target
 * @param tile tile to test
 * @return whether the mask meets the tile
 * @pre `tile.vertices_` is not empty (asserted).
 *
 * @ingroup masks
 */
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
          exact_filter_margin(mask.position_scale_, mask.node_band_,
                              mask.bounding_disk_, tile.c_radius_)))
    return false;

  return ball_mask_meets_tile(mask, tile);
}

/**
 * @brief Whether a shell blueprint placed at a driver node meets a tile.
 *
 * As `shell_mask_meets_tile`: the hole reject around the center
 * `coord + bounding_disk_.origin_`, then `coord_tile_in_ball_blueprint`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask shell blueprint
 * @param coord position of the driver node
 * @param tile tile to test
 * @return whether the blueprint placed at `coord` meets the tile
 * @pre `tile.vertices_` is not empty (asserted).
 *
 * @ingroup masks
 */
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
              mask.position_scale_, mask.node_band_, mask.bounding_disk_,
              CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
              tile.c_radius_)))
    return false;

  return coord_tile_in_ball_blueprint(mask, coord, tile);
}

/**
 * @brief Whether a shell blueprint holds a displacement of a tile pair.
 *
 * Every displacement `B - A - anchor` lies within
 * `|c_B - c_A - anchor| + r_A + r_B` of the origin, where `c_A` and `c_B` are
 * the circumscribed centers and `r_A` and `r_B` the circumscribed radii of the
 * tiles; this is the `farthest_bound` of the hole reject. The hole reject
 * (`inside_shell_hole`) works over all vertex pairs `b_i - a_j - anchor`
 * (`max_difference_norm2`); then `tile_pair_in_ball_blueprint` decides.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask shell blueprint
 * @param a driver tile
 * @param b pool tile
 * @return whether the blueprint holds a displacement of the tiles
 * @pre Both tiles have vertices (asserted).
 *
 * @ingroup masks
 */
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
          exact_filter_margin(mask.position_scale_, mask.node_band_,
                              mask.bounding_disk_, a.c_radius_, b.c_radius_)))
    return false;

  return tile_pair_in_ball_blueprint(mask, a, b);
}

/**
 * @brief Whether a blueprint's bounding disk reaches too little along an axis
 * for any pair to need an image shifted by two or more periods.
 *
 * Edge wrap tests the images of a pool tile shifted by -1, 0 or +1 periods
 * along each axis (see `grid_containers.h` for the edge wrap terms). Along an
 * axis with period vector `period` (length `P`), over which the grid spans
 * `P + stagger` (`stagger > 0` where rows are offset, as in hexagon grids),
 * driver-to-pool offsets project into `(-(P + stagger), P + stagger)`, so only
 * displacements projecting beyond `P - stagger` can need a shift of two or more
 * periods. A blueprint whose bounding disk projects within
 * `(-(P - stagger), P - stagger)` holds none of them, whatever its shape. The
 * limit is lowered by `EXACT_FILTER_REL_TOL` times the period, so the rounding
 * of the node tests and of the node coordinates cannot accept an image beyond
 * it. That lowering covers the coordinate rounding only while the grid lies
 * within about 2^22 periods of the origin, its distance measured in multiples
 * of its own length along the axis (the rounding of a coordinate grows with
 * its distance from the origin); beyond that it can fall short. The limit is
 * not reached in practice: the blueprint fits within about one period (two
 * for centered balls, `ball_blueprint_within_wrap`), so it would lie millions
 * of its own sizes from the origin, where the node tests' own rounding limits
 * are passed long before. Grids with periods from 1e-3 to
 * 1e-1, placed up to 1e5 periods from the origin, showed no missed or wrong
 * image.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param blueprint blueprint whose `bounding_disk_` is tested
 * @param period period vector of the axis
 * @param stagger extent of the grid beyond one period along the axis
 * @return whether the disk's projection on the axis stays within the limit
 * @see blueprint_within_wrap
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool bounding_disk_within_wrap(const Mask<CoordT> &blueprint,
                                      const CoordT &period,
                                      const space_t stagger) {
  const space_t length = std::sqrt(vector_norm2(period));
  return std::isless(
      std::fabs(vector_dot(blueprint.bounding_disk_.origin_, period)) / length +
          blueprint.bounding_disk_.radius_,
      length * (1 - EXACT_FILTER_REL_TOL) - stagger);
}

/**
 * @brief Whether the -1, 0, +1 period images along an axis hold the closest
 * image of every pair that a ball blueprint (circle, sphere) holds.
 *
 * A ball is its bounding disk, so it passes by the bounding-disk rule
 * (`bounding_disk_within_wrap`), and also by a rule of its own. Take an image
 * of a pair in the disk that is `k >= 2` periods away along an axis (period
 * `P`, grid spanning `P + stagger`): its displacement `d` projects beyond
 * `P - stagger`. If the center `c` projects within `P / 2 - stagger`, then
 * `d - c` projects beyond `P / 2`, so `d - period` is in the disk too, and it
 * is shorter (`d` projects beyond `P / 2` as well). Stepping down reaches a
 * tested image (`k = +1`), which edge wrap then takes as the closest; likewise
 * for `k <= -2`. The argument holds at any radius, so the cap of the radius
 * below two periods is not needed for it; it is kept as a plain guard. A
 * centered ball of radius two periods or more therefore fails both rules (the
 * bounding-disk rule needs a radius below one period), and the connection call
 * rejects it, although no pair would be lost. Both limits are lowered by
 * `EXACT_FILTER_REL_TOL` times the period, like the bounding disk's.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param blueprint ball blueprint
 * @param period period vector of the axis
 * @param stagger extent of the grid beyond one period along the axis
 * @return whether no pair of the blueprint needs an image of two or more
 *         periods along the axis
 * @see blueprint_within_wrap
 *
 * @ingroup masks
 */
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
