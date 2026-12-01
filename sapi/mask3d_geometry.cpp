/*
 *  mask3d_geometry.cpp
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

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "coordinate_geometry.h"
#include "mask3d_geometry.h"
#include "numerics.h"

namespace sapi {
static_assert(4 <= MAX_MASK_HELPER_VECTORS<3> &&
                  2 <= MAX_MASK_HELPER_SCALARS<3>,
              "the 3D masks store up to 4 helper vectors and 2 scalars");

void initialize_ellipsoidal_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() < 3 || 6 < mask_params.size())
    throw std::invalid_argument("Invalid ellipsoidal mask params vector");

  if (std::signbit(mask_params[0]) || std::signbit(mask_params[1]) ||
      std::signbit(mask_params[2]))
    throw std::invalid_argument("Invalid ellipsoidal mask axes");

  const Coord3D axes = construct_coord_3D(mask_params[0] * mask_params[0],
                                          mask_params[1] * mask_params[1],
                                          mask_params[2] * mask_params[2]);

  if (almost_zero(axes.x_) || almost_zero(axes.y_) || almost_zero(axes.z_))
    throw std::invalid_argument("Invalid ellipsoidal mask axes");

  mask.bounding_disk_.set_radius2(
      fmax_inline(axes.x_, fmax_inline(axes.y_, axes.z_)));

  // Turned like the tiles and grids (create_rotation_3D: z-y'-x'' angles in
  // degrees, any real values; missing angles are 0)
  std::array<space_t, 3> angles{};
  for (std::size_t aix = 3; aix < mask_params.size(); ++aix)
    angles[aix - 3] = mask_params[aix];
  if (almost_zero(angles[0]) && almost_zero(angles[1]) &&
      almost_zero(angles[2]))
    mask.helper_vectors_ = {axes};
  else {
    const auto rotation = create_rotation_3D(angles[0], angles[1], angles[2]);
    mask.helper_vectors_ = {axes, rotation[0], rotation[1], rotation[2]};
  }

  mask.bounding_disk_.origin_ = mask.anchor_;
}

// The params are three half-edge vectors e0, e1, e2 from the anchor, the
// center: the corners are anchor +- e0 +- e1 +- e2, and the edges from the
// corner anchor - (e0 + e1 + e2) are 2 e0, 2 e1 and 2 e2
void initialize_parallelepiped_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() != 9)
    throw std::invalid_argument("Invalid parallelepiped mask params vector");

  auto it = mask_params.begin();
  const auto e0 = Coord3D::copy_from_vec(it);
  const auto e1 = Coord3D::copy_from_vec(it);
  const auto e2 = Coord3D::copy_from_vec(it);

  mask.helper_vectors_ = {e0 + e1 + e2, e0 * 2, e1 * 2, e2 * 2};

  const CellEdges<Coord3D> edges(mask.helper_vectors_.data() + 1, 3);
  mask.helper_scalars_ = {cell_determinant<Coord3D>(edges),
                          cell_tolerance<Coord3D>(edges, mask.anchor_)};

  if (flat_cell(mask.helper_scalars_[0], edges))
    throw std::invalid_argument("Invalid parallelepiped mask vectors");

  // Bounding sphere through the farthest corner, widened like the
  // parallelogram's disk
  space_t radius2 = 0;
  for (const space_t s1 : {-1., 1.})
    for (const space_t s2 : {-1., 1.})
      radius2 = fmax_inline(radius2, vector_norm2(e0 + e1 * s1 + e2 * s2));
  mask.bounding_disk_.origin_ = mask.anchor_;
  mask.bounding_disk_.set_radius2(radius2 * (1 + 2 * EXACT_FILTER_REL_TOL));
}

// The params are the three edge vectors a0, a1, a2 from the anchor vertex.
// The bounding sphere is the smallest one holding {0, a0, a1, a2}, centered on
// the tetrahedron, widened like the triangle's disk.
void initialize_tetrahedral_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params) {
  if (mask_params.size() != 9)
    throw std::invalid_argument("Invalid tetrahedral mask params vector");

  auto it = mask_params.begin();
  const auto a0 = Coord3D::copy_from_vec(it);
  const auto a1 = Coord3D::copy_from_vec(it);
  const auto a2 = Coord3D::copy_from_vec(it);

  mask.helper_vectors_ = {a0, a1, a2};

  const CellEdges<Coord3D> edges(mask.helper_vectors_.data(), 3);
  mask.helper_scalars_ = {cell_determinant<Coord3D>(edges),
                          cell_tolerance<Coord3D>(edges, mask.anchor_)};

  if (flat_cell(mask.helper_scalars_[0], edges))
    throw std::invalid_argument("Invalid tetrahedral mask vectors");

  const CircumscribedRadius<Coord3D> ball = smallest_enclosing_ball<Coord3D>(
      std::array<Coord3D, 4>{Coord3D{}, a0, a1, a2});
  mask.bounding_disk_.origin_ = mask.anchor_ + ball.origin_;
  mask.bounding_disk_.set_radius2(ball.radius2_ *
                                  (1 + 2 * EXACT_FILTER_REL_TOL));
}
} // namespace sapi
