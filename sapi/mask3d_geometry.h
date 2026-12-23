/*
 *  mask3d_geometry.h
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

#ifndef MASK3D_GEOMETRY_H
#define MASK3D_GEOMETRY_H

/**
 * @file mask3d_geometry.h
 * @brief Initializers of the 3D mask shapes whose parameters differ from
 * their 2D counterparts.
 *
 * Declares the shape initializers of the ellipsoid, the parallelepiped and the
 * tetrahedron. Each one checks its own parameter vector, then fills the
 * `helper_vectors_`, `helper_scalars_` and `bounding_disk_` (a sphere in 3D)
 * of the `Mask` that `initialize_mask_helpers` (`mask_geometry.h`) passes it,
 * with `anchor_` already set. The ball and shell initializers and every mask
 * query are generic, in `mask_query_geometry.h`, so the dimension-aware layer
 * keeps only these initializers. A 3D mask stores at most 4 helper vectors and
 * 4 helper scalars inline (`MAX_MASK_HELPER_VECTORS`,
 * `MAX_MASK_HELPER_SCALARS` in `sapi_config.h`): the parallelepiped needs all
 * 4 vectors (`e0 + e1 + e2`, `2 e0`, `2 e1`, `2 e2`) and so does the turned
 * ellipsoid (the squared semi-axes and three rotation rows); the
 * parallelepiped and the tetrahedron need all 4 scalars (the cell determinant
 * and the tolerances of its 3 numerators), the spherical shell 2 (the squared
 * inner radius and the inner radius). The shapes (`MASK_SHAPE`, in
 * `enum_store.h`) are registered only for their own dimension, so a mask name
 * of the other dimension fails the registry lookup with
 * `std::invalid_argument`. The 2D counterparts are in `mask2d_geometry.h`; the
 * terms anchor, bounding disk and helpers are defined in `mask.h`.
 *
 * @ingroup masks
 */

#include <vector>

#include "mask.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Initializes the helpers of an ellipsoidal mask.
 *
 * The parameters are `{semi_axis_x, semi_axis_y, semi_axis_z[, alpha[, beta[,
 * gamma]]]}`: the semi-axes along x, y and z, and the optional angles in
 * degrees (any real values, not reduced; missing angles are 0) that turn the
 * ellipsoid like the tiles and grids (`create_rotation_3D`: intrinsic z-y'-x''
 * angles, clockwise placement). The anchor is the center of the ellipsoid,
 * which lies in the mask.
 *
 * Sets:
 * - `helper_vectors_`: the squared semi-axes
 *   `(semi_axis_x^2, semi_axis_y^2, semi_axis_z^2)`; followed by
 *   the three rows of the rotation matrix `Rz Ry Rx` unless all three angles
 *   are `almost_zero`, in which case no rows are stored;
 * - `bounding_disk_`: the bounding sphere, centered on the anchor, with the
 *   squared radius of the largest squared semi-axis.
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::ELLIPSOIDAL`, whose `anchor_`
 *        is set; its helpers and bounding disk are written
 * @param mask_params the parameters
 *        `{semi_axis_x, semi_axis_y, semi_axis_z[, alpha[, beta[, gamma]]]}`
 * @throws std::invalid_argument if there are fewer than 3 or more than 6
 *         parameters, if a semi-axis is negative (including -0), or if a
 *         squared semi-axis is `almost_zero`
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @see initialize_elliptical_mask_helpers
 * @ingroup masks
 */
void initialize_ellipsoidal_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);

/**
 * @brief Initializes the helpers of a parallelepiped mask.
 *
 * The parameters are the nine values `{e0.x, e0.y, e0.z, e1.x, ..., e2.z}`:
 * the half-edge vectors `e0`, `e1` and `e2` from the anchor, which is the
 * center, like the half-edges of the 2D parallelogram. The corners are
 * `anchor +- e0 +- e1 +- e2`, and the edges from the corner
 * `anchor - (e0 + e1 + e2)` are `2 e0`, `2 e1` and `2 e2`.
 *
 * Sets:
 * - `helper_vectors_`: `{e0 + e1 + e2, 2 e0, 2 e1, 2 e2}`, the corner offset
 *   and then the edges of the cell;
 * - `helper_scalars_`: the determinant of the three edges and the closing
 *   tolerances of its numerators (`cell_determinant`, `cell_tolerances` with
 *   `anchor_` as the corner; the cell's own corner
 *   `anchor_ - helper_vectors_[0]` is at a distance from the origin within
 *   `|anchor_|` plus the sum of the half-edge lengths; a blueprint's
 *   tolerances are rescaled by `scale_mask_to_positions`);
 * - `bounding_disk_`: the bounding sphere, centered on the anchor, through the
 *   farthest corner, with the squared radius scaled by
 *   `1 + 2 * EXACT_FILTER_REL_TOL`, like the parallelogram's disk.
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::PARALLELEPIPED`, whose
 *        `anchor_` is set; its helpers and bounding disk are written
 * @param mask_params the nine parameters
 * @throws std::invalid_argument if there are not 9 parameters or if the cell
 *         is flat (`flat_cell`)
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @see initialize_parallelogram_mask_helpers
 * @ingroup masks
 */
void initialize_parallelepiped_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);

/**
 * @brief Initializes the helpers of a tetrahedral mask.
 *
 * The parameters are the nine values `{a0.x, a0.y, a0.z, a1.x, ..., a2.z}`:
 * the edge vectors `a0`, `a1` and `a2` from the anchor, which is a vertex, like
 * the triangle's. The vertices are `anchor`, `anchor + a0`, `anchor + a1` and
 * `anchor + a2`. The anchor lies in the mask (convex shape).
 *
 * Sets:
 * - `helper_vectors_`: `{a0, a1, a2}`;
 * - `helper_scalars_`: the determinant of the three edges and the closing
 *   tolerances of its numerators (`cell_determinant`, `cell_tolerances` with
 *   `anchor_` as the corner; a blueprint's tolerances are rescaled by
 *   `scale_mask_to_positions`);
 * - `bounding_disk_`: the smallest ball holding `{0, a0, a1, a2}`
 *   (`smallest_enclosing_ball`), centered on the tetrahedron and not on the
 *   anchor, with the squared radius scaled by `1 + 2 * EXACT_FILTER_REL_TOL`
 *   like the triangle's disk.
 *
 * @note The precision limit of the widening is the one of the triangle's disk
 * (see `initialize_triangular_mask_helpers`).
 *
 * @param[in,out] mask mask of shape `MASK_SHAPE::TETRAHEDRAL`, whose `anchor_`
 *        is set; its helpers and bounding disk are written
 * @param mask_params the nine parameters
 * @throws std::invalid_argument if there are not 9 parameters or if the cell
 *         is flat (`flat_cell`)
 * @pre `mask_params` holds finite values (checked by `construct_mask`).
 * @see initialize_mask_helpers
 * @see initialize_triangular_mask_helpers
 * @ingroup masks
 */
void initialize_tetrahedral_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);
} // namespace sapi

#endif
