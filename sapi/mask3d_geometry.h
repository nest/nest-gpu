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

#include <cmath>
#include <vector>

#include "convex_intersection.h"
#include "coordinate_geometry.h"
#include "mask.h"
#include "mask_convex_geometry.h"
#include "sapi_forward_declarations.h"
#include "tile.h"

// 3D masks: the initializers and the tile tests that the generic convex tests
// of mask_convex_geometry.h do not cover
namespace sapi {
// Initializers: ellipsoid {a, b, c[, alpha[, beta[, gamma]]]} (semi-axes,
// turned like the tiles); parallelepiped {e0, e1, e2} (half-edge vectors like
// the parallelogram's, corners anchor +- e0 +- e1 +- e2); tetrahedron
// {a0, a1, a2} (edge vectors from the anchor vertex, like the triangle's)
void initialize_ellipsoidal_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);

void initialize_parallelepiped_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);

void initialize_tetrahedral_mask_helpers(
    Mask<Coord3D> &mask, const std::vector<space_t> &mask_params);

// Blueprint tile pairs: some displacement of B - A lies within the radius of
// the center, a GJK query of the center against B - A with the radius added to
// the margin (exact up to the margin). The 2D circle measures the polygon
// distance of B - A instead (tiles_within_range_2D).
inline bool tile_pair_in_spherical_blueprint(const Mask<Coord3D> &mask,
                                             const Tile<Coord3D> &a,
                                             const Tile<Coord3D> &b) {
  const Coord3D &center = mask.bounding_disk_.origin_;
  return convex_sets_intersect(
      [&center](const Coord3D &) { return center; },
      [&a, &b](const Coord3D &u) {
        return b.support(u) - a.support(u.negative());
      },
      center - (b.c_radius_.origin_ - a.c_radius_.origin_),
      std::sqrt(mask.bounding_disk_.radius2_) +
          exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_));
}
} // namespace sapi

#endif
