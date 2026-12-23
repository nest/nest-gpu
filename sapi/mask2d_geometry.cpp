/*
 *  mask2d_geometry.cpp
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

/**
 * @file mask2d_geometry.cpp
 * @brief Definitions of the 2D mask initializers declared in
 * `mask2d_geometry.h`.
 *
 * Besides the initializers, it holds the unit-local helper that sets the
 * bounding disk of a triangle (`set_triangle_bounding_disk`). The contracts of
 * the initializers are documented at their declarations.
 *
 * @ingroup masks
 */

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "coordinate_geometry.h"
#include "mask2d_geometry.h"
#include "numerics.h"

namespace sapi {
// The inline mask storage holds the largest 2D shape: the parallelogram, with
// 4 helper vectors and 3 helper scalars (the triangle stores 3 as well)
static_assert(4 <= MAX_MASK_HELPER_VECTORS<2> &&
              3 <= MAX_MASK_HELPER_SCALARS<2>);

void initialize_elliptical_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() < 2 || 3 < mask_params.size())
    throw std::invalid_argument("Invalid elliptical mask params vector");

  if (std::signbit(mask_params[0]) || std::signbit(mask_params[1]))
    throw std::invalid_argument("Invalid elliptical mask axes");

  Coord2D axes = construct_coord_2D(mask_params[0] * mask_params[0],
                                    mask_params[1] * mask_params[1]);

  if (almost_zero(axes.x_) || almost_zero(axes.y_))
    throw std::invalid_argument("Invalid elliptical mask axes");

  mask.bounding_disk_.set_radius2(fmax_inline(axes.x_, axes.y_));

  const space_t rotation = 2 < mask_params.size() ? mask_params[2] : 0;
  // The ellipse turns clockwise by rotation (degrees, any real value), like
  // the tiles and grids (inverse_rotate_displacement maps into the frame of
  // its axes)
  if (almost_zero(rotation))
    mask.helper_vectors_ = {axes};
  else
    mask.helper_vectors_ = {axes, create_angular_offset(rotation)};

  mask.bounding_disk_.origin_ = mask.anchor_;
}

void initialize_parallelogram_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() != 4)
    throw std::invalid_argument("Invalid parallelogram mask params vector");

  auto it = mask_params.begin();
  const auto e0 = Coord2D::copy_from_vec(it);
  const auto e1 = Coord2D::copy_from_vec(it);

  // Half-diagonals e0 + e1 and e1 - e0: their ends and opposites are the
  // corners
  mask.helper_vectors_ = {e0 + e1, e0 * 2, e1 * 2, e1 - e0};

  mask.bounding_disk_.set_radius2(
      fmax_inline(vector_norm2(mask.helper_vectors_[0]),
                  vector_norm2(mask.helper_vectors_[3])));

  if (almost_zero(mask.bounding_disk_.radius2_))
    throw std::invalid_argument("Invalid parallelogram mask vectors");

  // The cell spanned from the corner anchor_ - helper_vectors_[0]; its
  // distance from the origin is within |anchor_| plus an edge length
  const CellEdges<Coord2D> edges(mask.helper_vectors_.data() + 1, 2);
  mask.helper_scalars_.resize(3);
  mask.helper_scalars_[0] = cell_determinant<Coord2D>(edges);
  cell_tolerances<Coord2D>(
      edges, vector_norm2(mask.anchor_),
      stored_cell_tolerances<Coord2D>(mask.helper_scalars_));

  if (flat_cell(mask.helper_scalars_[0], edges))
    throw std::invalid_argument("Invalid parallelogram mask vectors");

  // The corners lie on the disk: widened like the triangle's, so the
  // prefilter of the node test keeps the corner nodes that the cell test
  // accepts despite the rounding of their displacements
  mask.bounding_disk_.origin_ = mask.anchor_;
  mask.bounding_disk_.set_radius2(mask.bounding_disk_.radius2_ *
                                  (1 + 2 * EXACT_FILTER_REL_TOL));
}

namespace {
/**
 * @brief Sets the bounding disk of a triangular mask to the smallest disk
 * containing the triangle.
 *
 * The disk is the smallest enclosing ball (`smallest_enclosing_ball`) of the
 * vertices `{0, a0, a1}` relative to the anchor vertex, centered at the
 * midpoint of the longest edge when the triangle is obtuse or right and at
 * the circumcenter otherwise. Its center is moved to `anchor_ + center`, so
 * it is not centered on the anchor. The squared radius reaches the farthest
 * vertex and is scaled by `1 + 2 * EXACT_FILTER_REL_TOL`, so that rounding
 * never leaves a vertex outside. The precision limit of the widening is
 * stated at `initialize_triangular_mask_helpers`.
 *
 * @param[in,out] mask triangular mask whose `bounding_disk_` is written
 * @param a0 first edge vector from the anchor vertex
 * @param a1 second edge vector from the anchor vertex
 * @pre The triangle is not flat (checked by the caller). In debug builds the
 * center is asserted to lie in the closed triangle, up to a tolerance that
 * scales with the squared edge lengths and not with the area, since the
 * rounding of the cross products does too (thin slivers are valid masks).
 * @ingroup masks
 */
void set_triangle_bounding_disk(Mask<Coord2D> &mask, const Coord2D &a0,
                                const Coord2D &a1) {
  const std::array<Coord2D, 3> vertices{Coord2D{}, a0, a1};

  const CircumscribedRadius<Coord2D> disk =
      smallest_enclosing_ball<Coord2D>(vertices);

  // The center lies in the closed triangle: on the same side of every edge as
  // the triangle, up to rounding
  [[maybe_unused]] const bool positive = 0. < cross_2D(a0, a1);
  [[maybe_unused]] space_t max_edge2 = 0.;
  for (std::size_t vix = 0; vix < vertices.size(); ++vix)
    max_edge2 = fmax_inline(
        max_edge2,
        vector_norm2(vertices[(vix + 1) % vertices.size()] - vertices[vix]));
  for (std::size_t vix = 0; vix < vertices.size(); ++vix) {
    [[maybe_unused]] const space_t side =
        cross_2D(vertices[(vix + 1) % vertices.size()] - vertices[vix],
                 disk.origin_ - vertices[vix]);
    assert(-EXACT_FILTER_REL_TOL * max_edge2 <= (positive ? side : -side));
  }

  mask.bounding_disk_.origin_ = mask.anchor_ + disk.origin_;
  mask.bounding_disk_.set_radius2(disk.radius2_ *
                                  (1 + 2 * EXACT_FILTER_REL_TOL));
}
} // namespace

void initialize_triangular_mask_helpers(
    Mask<Coord2D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() != 4)
    throw std::invalid_argument("Invalid triangular mask params vector");

  auto it = mask_params.begin();
  auto axial_vector0 = Coord2D::copy_from_vec(it);
  auto axial_vector1 = Coord2D::copy_from_vec(it);

  mask.bounding_disk_.set_radius2(
      fmax_inline(vector_norm2(axial_vector0), vector_norm2(axial_vector1)));

  if (almost_zero(mask.bounding_disk_.radius2_))
    throw std::invalid_argument("Invalid triangular mask vectors");

  mask.helper_vectors_ = {axial_vector0, axial_vector1};

  const CellEdges<Coord2D> edges(mask.helper_vectors_.data(), 2);
  mask.helper_scalars_.resize(3);
  mask.helper_scalars_[0] = cell_determinant<Coord2D>(edges);
  cell_tolerances<Coord2D>(
      edges, vector_norm2(mask.anchor_),
      stored_cell_tolerances<Coord2D>(mask.helper_scalars_));

  if (flat_cell(mask.helper_scalars_[0], edges))
    throw std::invalid_argument("Invalid triangular mask vectors");

  // Bounding disk centered on the triangle {0, a0, a1} (relative to the
  // anchor vertex)
  set_triangle_bounding_disk(mask, axial_vector0, axial_vector1);
}
} // namespace sapi
