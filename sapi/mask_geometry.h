/*
 *  mask_geometry.h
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

#ifndef MASK_GEOMETRY_H
#define MASK_GEOMETRY_H

/**
 * @file mask_geometry.h
 * @brief Dimension-agnostic dispatch of the mask queries to the functions of
 * each mask shape.
 *
 * The functions here only forward: on the dimension (`if constexpr` on
 * `CoordT`) and on the shape (`switch` on `Mask::shape_`) to the function of
 * that shape. They hold no shape-specific logic. The shape functions are in
 * `mask_query_geometry.h` (the node tests, supports and tile tests of the
 * shapes both dimensions share: balls, shells, ellipsoids, parallelotopes and
 * simplices) and in `mask2d_geometry.*` and `mask3d_geometry.*` (the
 * initializers whose parameters differ by dimension). The dispatchers are
 * called by the methods of `Mask` (`mask.h`), which defines the terms used here
 * (mask, anchor, bounding disk, helper vectors and scalars, source and target
 * mask, blueprint; the driver and pool tiles and nodes are defined in
 * `spatial_communication.h`). They cover four kinds of query:
 * - the initializer, `initialize_mask_helpers`;
 * - the node tests, `coord_in_mask`, with the non-convex shapes behind
 *   `coord_in_nonconvex_mask`;
 * - the tile filters, which select the tiles and tile pairs whose node pairs
 *   are tested: `overlap_with_all_vertices_in_mask`, `mask_meets_tile`,
 *   `coord_tile_in_blueprint` and `tile_pair_in_blueprint`;
 * - the edge wrap check, `blueprint_within_wrap`.
 *
 * The shape functions that the dispatchers call (`initialize_*`,
 * `coord_in_*_mask`, the tile tests) are declared in the files that `mask.h`
 * includes after defining `Mask`; the dependent calls find them at
 * instantiation.
 *
 * Every `switch` has a `default`. The mask shapes come from checked registry
 * keys and the parameters are validated before any parallel region (by the
 * initializers), so the `default` of a dispatcher asserts instead of
 * throwing. `Mask` has no member that stands for a shape property (such as
 * convexity): a property is resolved where the shape is known, in a
 * dispatcher's `switch` or in the shape function. The shape cases are grouped
 * by implementation: the shapes that share a function share a `case` group.
 * The point dispatchers `coord_in_mask` are the exception, see there.
 *
 * The tile filters are the one-sided prefilters of `mask.h`, widened by
 * `exact_filter_margin` because they round differently from the node test
 * (perimeter projections, driver translation, circumscribed disks), with errors
 * that grow with the coordinates; the edge wrap checks lower their limit by
 * `EXACT_FILTER_REL_TOL` times the period instead. The margin admits only false
 * positives, which the node test then rejects, so connection results are
 * unchanged. The node test is deliberately not widened: that would change the
 * connectivity itself, and the node tests are inlined into the per-pair loops
 * only through the raised GCC inlining limits of `sapi_kernel`, so extra work
 * in them is costly.
 *
 * @ingroup masks
 */

#include <cassert>
#include <cmath>
#include <type_traits>
#include <vector>

#include "coordinate_geometry.h"
#include "coordinates.h"
#include "enum_store.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Sets the bounding disk and the helper vectors and scalars of a mask
 * from its shape parameters.
 *
 * Forwards to the initializer of the shape: the ball and shell initializers of
 * `mask_query_geometry.h`, which serve both dimensions, or the per-dimension
 * ones of `mask2d_geometry.h` and `mask3d_geometry.h`. Each initializer checks
 * the parameters of its shape; the layouts of the parameters and of the helpers
 * are documented there. The dispatcher itself does not check them.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] mask mask whose `shape_` and `anchor_` are set; its bounding
 *        disk and helpers are set
 * @param mask_params shape parameters, in the layout of the shape
 * @throws std::invalid_argument if the initializer of the shape rejects the
 *         parameters (wrong count or degenerate values)
 * @pre `mask.shape_` is a shape of the dimension of `CoordT` (asserted).
 * @pre Called before the parallel regions, since it can throw.
 * @see initialize_ball_mask_helpers
 * @see initialize_shell_mask_helpers
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline void initialize_mask_helpers(Mask<CoordT> &mask,
                                    const std::vector<space_t> &mask_params) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      initialize_ball_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ELLIPTICAL:
      initialize_elliptical_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::PARALLELOGRAM:
      initialize_parallelogram_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::TRIANGULAR:
      initialize_triangular_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ANNULAR:
      initialize_shell_mask_helpers(mask, mask_params);
      break;

    default:
      assert(false && "Invalid mask shape");
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      initialize_ball_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ELLIPSOIDAL:
      initialize_ellipsoidal_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::PARALLELEPIPED:
      initialize_parallelepiped_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::TETRAHEDRAL:
      initialize_tetrahedral_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::SPHERICAL_SHELL:
      initialize_shell_mask_helpers(mask, mask_params);
      break;

    default:
      assert(false && "Invalid mask shape");
    }
  }
  // The node band of parallelotopes and simplices, which every filter margin
  // adds; every mask is scaled again before the per-pair tests, and only then
  // do curved sizes grow
  scale_mask_to_positions(mask, 0., false);
}

/**
 * @brief Sizes a mask's rounding allowances for the positions it is applied
 * to.
 *
 * The node test of a blueprint tests the difference of two node positions minus
 * the anchor, so its rounding grows with the positions' distance from the
 * origin: cell tolerances sized from the anchor alone drop nodes on the
 * boundary of a small blueprint applied far from the origin. The scale is
 * stored in `position_scale_`, which every filter margin includes
 * (`exact_filter_margin`); parallelotope and simplex blueprints also widen
 * their cell tolerances to the corner norm `position_scale + |anchor|` and set
 * their `node_band_` from it (`cell_acceptance_band`). A source or target mask
 * tests a node's position minus its anchor, with a scale of 0. Curved masks
 * grow by the rounding that the corner norm `S = position_scale + |anchor|`
 * brings: a ball's squared radius, and a shell's outer one, by
 * `edge_product_tolerance` of the radius and `S`, about `32 u (r + S) r`
 * (`u = 2^-53`); a shell's squared inner radius shrinks by as much, to 0 when
 * the hole is smaller than its allowance, which turns the shell into a ball;
 * the squared semi-axes and the bounding disk of an ellipse or ellipsoid
 * stretch by the relative `EDGE_PRODUCT_REL_TOL (a_max + S) / a_min`, since the
 * quadratic form moves by up to `2 / a_min` times the rounding of the
 * displacement and of its rotation into the axes' frame. Their filters read
 * the same stored sizes, so their node band stays 0. A source or target mask
 * needs this too: the difference of a node and its anchor rounds by up to
 * about `u` times their norms, and the squared distance and the rotation round
 * relative to the mask's size and axis ratio, while the inner test of a shell
 * has no tolerance and the relative tolerance of the other tests does not grow
 * with the axis ratio. Mask setup (`initialize_mask_helpers`) runs it with a
 * scale of 0 and `grow_curved` false, which sizes the cell tolerances for the
 * anchor alone, sets the band of every mask and keeps the curved sizes as
 * given. Call it once more on each mask before the per-pair tests
 * (`initialize_mask_parameters`), and not again: the curved sizes grow from
 * the stored ones. The scale holds for the edge-wrap copies of a blueprint
 * (`shift_blueprints`), whose anchor moves by the image displacement that the
 * scale includes.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] mask the mask, with its helpers initialized
 * @param position_scale bound on the norms the node test subtracts besides
 *        the anchor: for a blueprint, twice the norm of the grid's
 *        bounding-box corner farthest from the origin
 *        (`BoundingBox::max_coord_norm`) plus, with edge wrap, the farthest
 *        image displacement (`WrapGeometry::max_image_displacement`); 0 for a
 *        source or target mask
 * @param grow_curved whether curved sizes grow; false only at setup
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline void scale_mask_to_positions(Mask<CoordT> &mask,
                                    const space_t position_scale,
                                    const bool grow_curved = true) {
  mask.position_scale_ = position_scale;

  // (position_scale + |anchor|)^2, exactly |anchor|^2 for a scale of 0
  const space_t anchor_norm2 = vector_norm2(mask.anchor_);
  const space_t corner_norm2 =
      anchor_norm2 +
      position_scale * (position_scale + 2 * std::sqrt(anchor_norm2));

  bool simplex = false;
  std::size_t first_edge = 0;
  switch (mask.shape_) {
  case MASK_SHAPE::PARALLELOGRAM:
  case MASK_SHAPE::PARALLELEPIPED:
    first_edge = 1;
    break;

  case MASK_SHAPE::TRIANGULAR:
  case MASK_SHAPE::TETRAHEDRAL:
    simplex = true;
    break;

  case MASK_SHAPE::CIRCULAR:
  case MASK_SHAPE::SPHERICAL:
  case MASK_SHAPE::ANNULAR:
  case MASK_SHAPE::SPHERICAL_SHELL: {
    if (!grow_curved)
      return;
    // The squared distance moves by about twice the radius times the
    // rounding of the displacement, which grows with the corner norm: the
    // outer sphere grows and the hole shrinks by that much
    const space_t outer_radius2 = mask.bounding_disk_.radius2_;
    mask.bounding_disk_.set_radius2(
        outer_radius2 + edge_product_tolerance(outer_radius2, corner_norm2));
    if (mask.shape_ == MASK_SHAPE::ANNULAR ||
        mask.shape_ == MASK_SHAPE::SPHERICAL_SHELL) {
      assert(1 < mask.helper_scalars_.size());
      const space_t inner_radius2 = mask.helper_scalars_[0];
      mask.helper_scalars_[0] =
          fmax_inline(0., inner_radius2 - edge_product_tolerance(inner_radius2,
                                                                 corner_norm2));
      mask.helper_scalars_[1] = std::sqrt(mask.helper_scalars_[0]);
    }
    return;
  }

  case MASK_SHAPE::ELLIPTICAL:
  case MASK_SHAPE::ELLIPSOIDAL: {
    if (!grow_curved)
      return;
    // The quadratic form moves by up to 2 / (shortest semi-axis) times the
    // rounding of the displacement, which grows with the corner norm and the
    // longest semi-axis (the rotation into the axes' frame): every squared
    // semi-axis and the bounding disk stretch by that relative amount
    assert(0 < mask.helper_vectors_.size());
    CoordT &axes2 = mask.helper_vectors_[0];
    space_t longest2 = 0;
    space_t shortest2 = 0;
    if constexpr (CoordT::D == 2) {
      longest2 = fmax_inline(axes2.x_, axes2.y_);
      shortest2 = fmin_inline(axes2.x_, axes2.y_);
    } else {
      longest2 = fmax_inline(axes2.x_, fmax_inline(axes2.y_, axes2.z_));
      shortest2 = fmin_inline(axes2.x_, fmin_inline(axes2.y_, axes2.z_));
    }
    const space_t stretch =
        1 + EDGE_PRODUCT_REL_TOL *
                (std::sqrt(longest2) + std::sqrt(corner_norm2)) /
                std::sqrt(shortest2);
    axes2 = axes2 * stretch;
    mask.bounding_disk_.set_radius2(mask.bounding_disk_.radius2_ * stretch);
    return;
  }

  default:
    return;
  }

  const CellEdges<CoordT> edges(mask.helper_vectors_.data() + first_edge,
                                CoordT::D);
  assert(CoordT::D < mask.helper_scalars_.size());
  cell_tolerances<CoordT>(edges, corner_norm2,
                          stored_cell_tolerances<CoordT>(mask.helper_scalars_));
  mask.node_band_ =
      simplex
          ? cell_acceptance_band<true, CoordT>(
                edges, stored_cell_tolerances<CoordT>(mask.helper_scalars_))
          : cell_acceptance_band<false, CoordT>(
                edges, stored_cell_tolerances<CoordT>(mask.helper_scalars_));
}

/**
 * @brief Node test of the non-convex shapes (the shells) for a source or
 * target mask.
 *
 * Reached through the `default` case of `coord_in_mask`, whose `switch` keeps
 * one case per convex shape: with a fifth case GCC compiles the dispatch to a
 * jump table instead of a compare chain, which makes the per-pair loops
 * measurably slower. A new non-convex shape therefore becomes a case here, not
 * in `coord_in_mask`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask a non-convex mask, in absolute coordinates
 * @return whether the node is in the mask, and the displacement of the node
 *         from the anchor
 * @pre `mask.shape_` is a shell of the dimension of `CoordT` (asserted; any
 *      other shape returns a default value).
 * @see coord_in_shell_mask
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_nonconvex_mask(const CoordT &coord,
                                               const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::ANNULAR:
      return coord_in_shell_mask(coord, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_in_shell_mask(coord, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  }
}

/**
 * @brief Node test of the non-convex shapes (the shells) for a blueprint
 * placed at a driver node.
 *
 * Pair overload of `coord_in_nonconvex_mask`: the blueprint is placed at the
 * driver node `a`, so `anchor_` is an offset from `a`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask a non-convex blueprint
 * @return whether `b` is in the mask placed at `a`, and the displacement
 *         `b - (a + anchor_)`
 * @pre `mask.shape_` is a shell of the dimension of `CoordT` (asserted; any
 *      other shape returns a default value).
 * @see coord_in_shell_mask
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_nonconvex_mask(const CoordT &a, const CoordT &b,
                                               const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::ANNULAR:
      return coord_in_shell_mask(a, b, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_in_shell_mask(a, b, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  }
}

/**
 * @brief Node test of a source or target mask: whether a node is in the mask.
 *
 * The verdict decides which node pairs are connection candidates (the
 * connection rule then decides which of them connect): the tile filters only
 * select the tiles whose nodes get this test. The mask is in absolute
 * coordinates, so the test is the one-node form (`placed = false`) of the
 * shape's node test. The `switch` names only the four convex shapes of the
 * dimension and forwards the `default` to `coord_in_nonconvex_mask` (the
 * shells): a fifth case makes GCC emit a jump table, which measurably slows
 * the per-pair loops.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord position of the tested node
 * @param mask source or target mask
 * @return whether the node is in the mask, and its displacement from the
 *         anchor (the displacement the weight and delay functors get)
 * @see coord_in_nonconvex_mask
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_mask(const CoordT &coord,
                                     const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_in_ball_mask(coord, mask);

    case MASK_SHAPE::ELLIPTICAL:
      return coord_in_ellipsoid_mask(coord, mask);

    case MASK_SHAPE::PARALLELOGRAM:
      return coord_in_parallelotope_mask(coord, mask);

    case MASK_SHAPE::TRIANGULAR:
      return coord_in_simplex_mask(coord, mask);

    default:
      return coord_in_nonconvex_mask(coord, mask);
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_in_ball_mask(coord, mask);

    case MASK_SHAPE::ELLIPSOIDAL:
      return coord_in_ellipsoid_mask(coord, mask);

    case MASK_SHAPE::PARALLELEPIPED:
      return coord_in_parallelotope_mask(coord, mask);

    case MASK_SHAPE::TETRAHEDRAL:
      return coord_in_simplex_mask(coord, mask);

    default:
      return coord_in_nonconvex_mask(coord, mask);
    }
  }
}

/**
 * @brief Node test of a blueprint placed at a driver node.
 *
 * Pair overload of `coord_in_mask`: the blueprint is placed at the driver node
 * `a`, so `anchor_` is an offset from `a`, and the test is the pair form
 * (`placed = true`) of the shape's node test. It is inlined into the per-pair
 * loops of `connection_rules.h` through `find_minimal_displacement`. The
 * dispatch is structured as in the one-node overload, for the same reason.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a position of the driver node
 * @param b position of the tested node
 * @param mask blueprint
 * @return whether `b` is in the mask placed at `a`, and the displacement
 *         `b - (a + anchor_)`
 * @see coord_in_nonconvex_mask
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_mask(const CoordT &a, const CoordT &b,
                                     const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_in_ball_mask(a, b, mask);

    case MASK_SHAPE::ELLIPTICAL:
      return coord_in_ellipsoid_mask(a, b, mask);

    case MASK_SHAPE::PARALLELOGRAM:
      return coord_in_parallelotope_mask(a, b, mask);

    case MASK_SHAPE::TRIANGULAR:
      return coord_in_simplex_mask(a, b, mask);

    default:
      return coord_in_nonconvex_mask(a, b, mask);
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_in_ball_mask(a, b, mask);

    case MASK_SHAPE::ELLIPSOIDAL:
      return coord_in_ellipsoid_mask(a, b, mask);

    case MASK_SHAPE::PARALLELEPIPED:
      return coord_in_parallelotope_mask(a, b, mask);

    case MASK_SHAPE::TETRAHEDRAL:
      return coord_in_simplex_mask(a, b, mask);

    default:
      return coord_in_nonconvex_mask(a, b, mask);
    }
  }
}

/**
 * @brief Absolute margin by which the tile filters widen their reach.
 *
 * It is `EXACT_FILTER_REL_TOL * sqrt(sum(radius2_ + |origin_|^2))` over the
 * given disks (the mask's bounding disk, the circumscribed disks of tiles, and
 * a node as a disk of radius 0). The rounding of the node tests and of the
 * filters grows with the sizes and the coordinates of all of them, so the
 * margin covers it and stays far below real gaps. No pair that the node test
 * accepts is rejected while the node test's band beyond the mask boundary
 * stays below the margin (see the class comment of `Mask`, `mask.h`). It
 * admits only false positives (about one part in 10^9 of the scale, plus the
 * node band), which the node test then rejects, so connection results do not
 * change.
 *
 * A blueprint's node test also rounds in the positions it subtracts, which
 * can lie far from the tiles and disks of the filter; the mask's
 * `position_scale_` covers them, so the margin keeps up with the wider band of
 * a scaled blueprint (`scale_mask_to_positions`).
 *
 * The mask's `node_band_` is added as it is: around needle masks, masks
 * whose edges meet at a small angle and thin simplices, the node test accepts
 * nodes farther out than the relative margin reaches. The margin exceeds the
 * node test's measured overshoot beyond the mask boundary by a factor of
 * about 7 in 2D and 6 in 3D in the worst case, the sum face of thin
 * simplices; a change to the margin or to the cell tolerances must keep it
 * above that overshoot.
 *
 * @tparam Disks types with `radius2_` and `origin_` members, such as
 *         `CircumscribedRadius`
 * @param position_scale the mask's `position_scale_` (0 for source and target
 *        masks)
 * @param node_band the mask's `node_band_`
 * @param disks the disks involved in the filter
 * @return the absolute margin
 *
 * @ingroup masks
 */
template <typename... Disks>
inline space_t exact_filter_margin(const space_t position_scale,
                                   const space_t node_band,
                                   const Disks &...disks) {
  return EXACT_FILTER_REL_TOL *
             std::sqrt(position_scale * position_scale +
                       ((disks.radius2_ + vector_norm2(disks.origin_)) + ...)) +
         node_band;
}

/**
 * @brief Overlap of a source or target mask with a tile whose vertices all lie
 * in the mask.
 *
 * Whether holding every vertex means holding the tile depends on the shape:
 * convex shapes answer `FULL` (`overlap_with_all_vertices_in_convex_mask`),
 * shells answer through their own test
 * (`overlap_with_all_vertices_in_shell_mask`), because the tile can still reach
 * into the hole.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask source or target mask
 * @param tile tile with every vertex in the mask
 * @return `FULL` or `PARTIAL`
 * @pre Every vertex of `tile` is in `mask`; `mask.shape_` is a shape of the
 *      dimension (asserted; any other shape returns `PARTIAL`).
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_mask(const Mask<CoordT> &mask,
                                  const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return overlap_with_all_vertices_in_convex_mask(mask, tile);

    case MASK_SHAPE::ANNULAR:
      return overlap_with_all_vertices_in_shell_mask(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return OVERLAP_LEVEL::PARTIAL;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return overlap_with_all_vertices_in_convex_mask(mask, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return overlap_with_all_vertices_in_shell_mask(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return OVERLAP_LEVEL::PARTIAL;
    }
  }
}

/**
 * @brief Whether a source or target mask meets a tile, the last stage of
 * `Mask::tile_overlap`.
 *
 * Balls use the closed-form `ball_mask_meets_tile`, shells
 * `shell_mask_meets_tile`, and the other shapes `mask_support_meets_tile`
 * (an exact intersection query of the mask's support with the tile). Each is
 * exact up to `exact_filter_margin`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask source or target mask
 * @param tile tile to test
 * @return whether the mask meets the tile (`true` for a shape that is not
 *         valid for the dimension, after an assert)
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool mask_meets_tile(const Mask<CoordT> &mask,
                            const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return ball_mask_meets_tile(mask, tile);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return mask_support_meets_tile(mask, tile);

    case MASK_SHAPE::ANNULAR:
      return shell_mask_meets_tile(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return ball_mask_meets_tile(mask, tile);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return mask_support_meets_tile(mask, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return shell_mask_meets_tile(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

/**
 * @brief Whether a blueprint placed at a driver node meets a tile.
 *
 * Dispatches like `mask_meets_tile` to the blueprint tests of the shape:
 * `coord_tile_in_ball_blueprint`, `coord_tile_in_blueprint_support` or
 * `coord_tile_in_shell_blueprint`. Each is exact up to `exact_filter_margin`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask blueprint (`anchor_` and `bounding_disk_` are offsets from the
 *        driver node)
 * @param coord position of the driver node
 * @param tile tile to test
 * @return whether the blueprint placed at `coord` meets the tile (`true` for a
 *         shape that is not valid for the dimension, after an assert)
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool coord_tile_in_blueprint(const Mask<CoordT> &mask,
                                    const CoordT &coord,
                                    const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_tile_in_ball_blueprint(mask, coord, tile);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return coord_tile_in_blueprint_support(mask, coord, tile);

    case MASK_SHAPE::ANNULAR:
      return coord_tile_in_shell_blueprint(mask, coord, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_tile_in_ball_blueprint(mask, coord, tile);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return coord_tile_in_blueprint_support(mask, coord, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_tile_in_shell_blueprint(mask, coord, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

/**
 * @brief Whether a blueprint holds a displacement from a point of the driver
 * tile to a point of the pool tile.
 *
 * With the driver tile `a` and the pool tile `b`, a node of `b` can be in the
 * blueprint placed at a node of `a` only if the blueprint, placed at a point
 * `p` of `a`, holds a point `q` of `b`; the set of the displacements `q - p`
 * is `b - a`. Balls call `tile_pair_in_ball_blueprint`
 * (a distance test of the translated tiles), the other convex shapes
 * `tile_pair_in_blueprint_support` (an exact intersection query of the mask's
 * support with the support of `b - a`) and shells
 * `tile_pair_in_shell_blueprint`. Each is exact up to `exact_filter_margin`.
 * The tile pair tests have no anchor accept.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask blueprint
 * @param a driver tile
 * @param b pool tile
 * @return whether the blueprint holds a displacement of the tiles (`true` for
 *         a shape that is not valid for the dimension, after an assert)
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool tile_pair_in_blueprint(const Mask<CoordT> &mask,
                                   const Tile<CoordT> &a,
                                   const Tile<CoordT> &b) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return tile_pair_in_ball_blueprint(mask, a, b);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return tile_pair_in_blueprint_support(mask, a, b);

    case MASK_SHAPE::ANNULAR:
      return tile_pair_in_shell_blueprint(mask, a, b);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return tile_pair_in_ball_blueprint(mask, a, b);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return tile_pair_in_blueprint_support(mask, a, b);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return tile_pair_in_shell_blueprint(mask, a, b);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

/**
 * @brief Whether the -1, 0, +1 period images along an axis hold the closest
 * image of every pair that a blueprint holds.
 *
 * Every shape passes when `bounding_disk_within_wrap` does. A ball (circle or
 * sphere) also passes by the centered-ball rule of `ball_blueprint_within_wrap`
 * with a radius below two periods. A shell uses only the bounding-disk rule:
 * the ball rule argues that the image one period nearer stays in the disk, and
 * for a shell that image can fall into the hole.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param blueprint blueprint to check
 * @param period period vector of the axis
 * @param stagger extent of the grid beyond one period along the axis
 * @return whether no pair of the blueprint needs an image of two or more
 *         periods along the axis
 * @pre `blueprint.shape_` is a shape of the dimension (asserted; any other
 *      shape returns `false`).
 *
 * @ingroup masks
 */
template <Coordinate CoordT>
inline bool blueprint_within_wrap(const Mask<CoordT> &blueprint,
                                  const CoordT &period, const space_t stagger) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (blueprint.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return ball_blueprint_within_wrap(blueprint, period, stagger);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
    case MASK_SHAPE::ANNULAR:
      return bounding_disk_within_wrap(blueprint, period, stagger);

    default:
      assert(false && "Invalid mask shape");
      return false;
    }
  } else {
    switch (blueprint.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return ball_blueprint_within_wrap(blueprint, period, stagger);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
    case MASK_SHAPE::SPHERICAL_SHELL:
      return bounding_disk_within_wrap(blueprint, period, stagger);

    default:
      assert(false && "Invalid mask shape");
      return false;
    }
  }
}
} // namespace sapi

#endif
