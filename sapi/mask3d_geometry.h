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

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

#include "convex_intersection.h"
#include "coordinate_geometry.h"
#include "mask.h"
#include "mask_convex_geometry.h"
#include "sapi_forward_declarations.h"
#include "tile.h"

// 3D masks: the node tests (written out per shape, like the 2D ones, see
// mask2d_geometry.h) and the tile tests that the generic convex tests of
// mask_convex_geometry.h do not cover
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

// Displacement of b from point of the mask placed at a (b - (a + point)), or
// from point of the mask left in place (b - point)
template <bool placed>
inline Coord3D placed_displacement(const Coord3D &a, const Coord3D &b,
                                   const Coord3D &point) {
  if constexpr (placed)
    return b - (a + point);
  else
    return b - point;
}

// The sphere is its bounding disk, centered on the anchor
template <bool placed = true>
inline OptDisp<Coord3D> coord_in_spherical_mask(const Coord3D &a,
                                                const Coord3D &b,
                                                const Mask<Coord3D> &mask) {
  OptDisp<Coord3D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  od.first = leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_);
  return od;
}

inline OptDisp<Coord3D> coord_in_spherical_mask(const Coord3D &coord,
                                                const Mask<Coord3D> &mask) {
  return coord_in_spherical_mask<false>(coord, coord, mask);
}

// Ellipsoid: helper_vectors_[0] holds the squared semi-axes, [1] to [3] the
// rows of its rotation when turned; inverse_rotate_displacement maps
// displacements into the frame of its axes
template <bool placed = true>
inline OptDisp<Coord3D> coord_in_ellipsoidal_mask(const Coord3D &a,
                                                  const Coord3D &b,
                                                  const Mask<Coord3D> &mask) {
  OptDisp<Coord3D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_))
    od.first = displacement_in_ellipsoid(
        1 < mask.helper_vectors_.size()
            ? inverse_rotate_displacement(
                  od.second.displacement_,
                  Rotation3D(mask.helper_vectors_.data() + 1, 3))
            : od.second.displacement_,
        mask.helper_vectors_[0]);
  return od;
}

inline OptDisp<Coord3D> coord_in_ellipsoidal_mask(const Coord3D &coord,
                                                  const Mask<Coord3D> &mask) {
  return coord_in_ellipsoidal_mask<false>(coord, coord, mask);
}

// Parallelepiped: the cell spanned from the corner anchor_ - helper_vectors_[0]
// (helper_vectors_[0] = e0 + e1 + e2) by the full edges 2 e0, 2 e1, 2 e2
template <bool placed = true>
inline OptDisp<Coord3D>
coord_in_parallelepiped_mask(const Coord3D &a, const Coord3D &b,
                             const Mask<Coord3D> &mask) {
  OptDisp<Coord3D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(od.second.distance2_, mask.bounding_disk_.radius2_))
    od.first = algebraic_projection_comparison<false>(
        od.second.displacement_ + mask.helper_vectors_[0],
        mask.helper_vectors_[1], mask.helper_vectors_[2],
        mask.helper_vectors_[3], mask.helper_scalars_[0],
        mask.helper_scalars_[1]);
  return od;
}

inline OptDisp<Coord3D>
coord_in_parallelepiped_mask(const Coord3D &coord, const Mask<Coord3D> &mask) {
  return coord_in_parallelepiped_mask<false>(coord, coord, mask);
}

// Tetrahedron: defined relative to its anchor vertex while its bounding
// sphere is centered on it, like the triangle: the prefilter uses the sphere,
// the exact test and the returned displacement use the anchor
template <bool placed = true>
inline OptDisp<Coord3D> coord_in_tetrahedral_mask(const Coord3D &a,
                                                  const Coord3D &b,
                                                  const Mask<Coord3D> &mask) {
  OptDisp<Coord3D> od(false, construct_displacement(placed_displacement<placed>(
                                 a, b, mask.anchor_)));
  if (leq_test<0.>(vector_norm2(placed_displacement<placed>(
                       a, b, mask.bounding_disk_.origin_)),
                   mask.bounding_disk_.radius2_))
    od.first = algebraic_projection_comparison<true>(
        od.second.displacement_, mask.helper_vectors_[0],
        mask.helper_vectors_[1], mask.helper_vectors_[2],
        mask.helper_scalars_[0], mask.helper_scalars_[1]);
  return od;
}

inline OptDisp<Coord3D> coord_in_tetrahedral_mask(const Coord3D &coord,
                                                  const Mask<Coord3D> &mask) {
  return coord_in_tetrahedral_mask<false>(coord, coord, mask);
}

// Support point of the ellipsoid centered at the origin, in the frame of its
// axes and placed back with its rotation (when turned)
inline Coord3D ellipsoid_mask_support(const Mask<Coord3D> &mask,
                                      const Coord3D &direction) {
  if (mask.helper_vectors_.size() == 1)
    return ellipsoid_support(mask.helper_vectors_[0], direction);
  const Rotation3D rotation(mask.helper_vectors_.data() + 1, 3);
  return rotate_displacement(
      ellipsoid_support(mask.helper_vectors_[0],
                        inverse_rotate_displacement(direction, rotation)),
      rotation);
}

// Support point of the mask for GJK, in the frame of anchor_ (see the 2D
// mask_support). Vertices relative to the anchor: parallelepiped the corners
// -c + {0, 2 e0} + {0, 2 e1} + {0, 2 e2} (c = helper_vectors_[0]);
// tetrahedron 0 (the anchor), a0, a1, a2. The sphere has exact closed-form
// tile tests and never reaches GJK.
inline Coord3D mask_support(const Mask<Coord3D> &mask,
                            const Coord3D &direction) {
  const auto &hv = mask.helper_vectors_;
  switch (mask.shape_) {
  case MASK_SHAPE::ELLIPSOIDAL:
    return mask.anchor_ + ellipsoid_mask_support(mask, direction);

  case MASK_SHAPE::PARALLELEPIPED: {
    const Coord3D corner = hv[0].negative();
    return mask.anchor_ +
           farthest_point(
               std::array<Coord3D, 8>{
                   corner, corner + hv[1], corner + hv[2], corner + hv[3],
                   corner + hv[1] + hv[2], corner + hv[1] + hv[3],
                   corner + hv[2] + hv[3], corner + hv[1] + hv[2] + hv[3]},
               direction);
  }

  case MASK_SHAPE::TETRAHEDRAL:
    return mask.anchor_ +
           farthest_point(
               std::array<Coord3D, 4>{Coord3D(), hv[0], hv[1], hv[2]},
               direction);

  default:
    assert(false && "Invalid mask shape");
    return mask.anchor_;
  }
}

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
