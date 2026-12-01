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

#include <vector>

#include "mask.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

// 3D masks: the initializers of the ellipsoid, the parallelepiped and the
// tetrahedron (the ball and shell initializers and every query are generic, in
// mask_convex_geometry.h)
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
} // namespace sapi

#endif
