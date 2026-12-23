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

/**
 * @file mask2d_geometry.h
 * @brief Initializers of the 2D mask shapes whose parameters differ from their
 * 3D counterparts.
 *
 * Declares the shape initializers of the ellipse, the parallelogram and the
 * triangle. Each one checks its own parameter vector, then fills the
 * `helper_vectors_`, `helper_scalars_` and `bounding_disk_` of the `Mask` that
 * `initialize_mask_helpers` (`mask_geometry.h`) passes it, with `anchor_`
 * already set. The meaning of the helpers is defined only by the initializer
 * of each shape, and the queries that read them are generic (`Mask` in
 * `mask.h`, the node tests in `mask_query_geometry.h`). The circle and the
 * annulus have generic initializers there, since they are the same shape as
 * the 3D ball and shell. A 2D mask stores at most 4 helper vectors and 3
 * helper scalars inline (`MAX_MASK_HELPER_VECTORS`, `MAX_MASK_HELPER_SCALARS`
 * in `sapi_config.h`): the parallelogram needs all 4 vectors (`e0 + e1`,
 * `2 e0`, `2 e1`, `e1 - e0` for its half-edges `e0`, `e1`), the turned ellipse
 * 2 and the triangle 2; the parallelogram and the triangle need all 3 scalars
 * (the cell determinant and the tolerances of its 2 numerators), the annulus
 * 2 (the squared inner radius and the inner radius). The 3D
 * counterparts are in `mask3d_geometry.h`. The terms anchor, bounding disk and
 * helpers are defined in `mask.h`.
 *
 * @ingroup masks
 */

#include <vector>

#include "mask.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Initializes the helpers of an elliptical mask.
 *
 * The parameters are `{semi_axis_x, semi_axis_y[, angle]}`: the semi-axes
 * along x and y, and the optional angle in degrees (any real value, default
 * 0) that turns the ellipse clockwise like the tiles and grids
 * (`rotate_displacement` and `inverse_rotate_displacement` map between the
 * frames). The anchor is the center of the ellipse, which lies in the mask.
 *
 * Sets:
 * - `helper_vectors_`: the squared semi-axes
 *   `(semi_axis_x^2, semi_axis_y^2)`; followed by the
 *   `(cos, sin)` of the angle (`create_angular_offset`) unless the angle is
 *   `almost_zero`;
 * - `bounding_disk_`: centered on the anchor, with the squared radius of the
 *   largest squared semi-axis.
 *
 * @note The size checks (the semi-axes) are absolute: they reject squared
 * sizes within `SP_EPSILON` of zero (`almost_zero`) as degenerate. Above it
 * the node tests compare squared distances relative to the squared mask size
 * only (`leq_test<0.>`), so they hold at any length scale. The other
 * initializers check their sizes the same way.
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::ELLIPTICAL`, whose `anchor_`
 *        is set; its helpers and bounding disk are written
 * @param mask_params the parameters `{semi_axis_x, semi_axis_y[, angle]}`
 * @throws std::invalid_argument if there are fewer than 2 or more than 3
 *         parameters, if an axis is negative (including -0), or if a squared
 *         axis is `almost_zero`
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @ingroup masks
 */
void initialize_elliptical_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);

/**
 * @brief Initializes the helpers of a parallelogram mask.
 *
 * The parameters are `{e0.x, e0.y, e1.x, e1.y}`: the half-edge vectors `e0`
 * and `e1` from the anchor, which is the center. The corners are
 * `anchor +- e0 +- e1`, and the edges from the corner `anchor - (e0 + e1)` are
 * `2 e0` and `2 e1`, like the 3D parallelepiped's half-edges (the triangular
 * parameters are instead the two edge vectors from the anchor vertex).
 *
 * Sets:
 * - `helper_vectors_`: the half-diagonals `e0 + e1` and `e1 - e0` (their ends
 *   and opposites are the corners) stored as `{e0 + e1, 2 e0, 2 e1, e1 - e0}`,
 *   so entries 1 and 2 are the edges of the cell;
 * - `helper_scalars_`: the determinant of the two edges and the closing
 *   tolerances of its numerators (`cell_determinant`, `cell_tolerances` with
 *   `anchor_` as the corner; the cell's own corner
 *   `anchor_ - helper_vectors_[0]` is at a distance from the origin within
 *   `|anchor_|` plus an edge length; a blueprint's tolerances are rescaled by
 *   `scale_mask_to_positions`);
 * - `bounding_disk_`: centered on the anchor, through the farthest corner,
 *   with the squared radius scaled by `1 + 2 * EXACT_FILTER_REL_TOL`. The
 *   farthest corners lie on the disk, so the widening keeps the prefilter of
 *   the node test from rejecting corner nodes that the cell test accepts
 *   despite the rounding of their displacements, as for the triangle.
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::PARALLELOGRAM`, whose
 *        `anchor_` is set; its helpers and bounding disk are written
 * @param mask_params the parameters `{e0.x, e0.y, e1.x, e1.y}`
 * @throws std::invalid_argument if there are not 4 parameters, if both
 *         half-diagonals have an `almost_zero` squared length, or if the cell
 *         is flat (`flat_cell`)
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @ingroup masks
 */
void initialize_parallelogram_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);

/**
 * @brief Initializes the helpers of a triangular mask.
 *
 * The parameters are `{a0.x, a0.y, a1.x, a1.y}`: the edge vectors from the
 * anchor, which is a vertex. The vertices are `anchor`, `anchor + a0` and
 * `anchor + a1`. The anchor lies in the mask (convex shape).
 *
 * Sets:
 * - `helper_vectors_`: `{a0, a1}`;
 * - `helper_scalars_`: the determinant of the two edges and the closing
 *   tolerances of its numerators (`cell_determinant`, `cell_tolerances`;
 *   a blueprint's tolerances are rescaled by `scale_mask_to_positions`);
 * - `bounding_disk_`: the smallest enclosing disk of the triangle, which is
 *   not centered on the anchor, with the squared radius scaled by
 *   `1 + 2 * EXACT_FILTER_REL_TOL`.
 *
 * @note The widened disk covers the rounding of its center, which is formed
 * in the frame of the anchor (absolute for source and target masks), while
 * `|anchor| / radius` stays below roughly 10^6 (a conservative figure). For a
 * triangle placed further from the origin relative to its size, the prefilter
 * could reject a node exactly at a vertex that the exact test accepts. The
 * exact test rounds in the same absolute coordinates, so this is the
 * precision limit of placing very small masks far from the origin, not a
 * regression.
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::TRIANGULAR`, whose `anchor_`
 *        is set; its helpers and bounding disk are written
 * @param mask_params the parameters `{a0.x, a0.y, a1.x, a1.y}`
 * @throws std::invalid_argument if there are not 4 parameters, if the longer
 *         edge vector has an `almost_zero` squared length, or if the cell is
 *         flat (`flat_cell`)
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @ingroup masks
 */
void initialize_triangular_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params);
} // namespace sapi

#endif
