/*
 *  coordinate_geometry.cpp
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
#include <cassert>
#include <limits>

#include "coordinate_geometry.h"

/**
 * @file coordinate_geometry.cpp
 *
 * Out-of-line definitions of `coordinate_geometry.h`.
 *
 * It holds the closest point to the origin of a tetrahedron (the 3D case of
 * the GJK simplex reduction), which is not a template and so leaves the
 * header. Its contract is documented on the declaration.
 *
 * @ingroup geometry
 */

namespace sapi {
Coord3D closest_point_on_tetrahedron_to_origin(Simplex<Coord3D> &simplex) {
  // The simplex is only replaced at the end, after its last use
  // Faces i, j, k and the vertex l opposite to each
  constexpr std::array<std::array<std::size_t, 4>, 4> faces{
      {{0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 3, 1}, {1, 2, 3, 0}}};

  Simplex<Coord3D> feature;
  Coord3D closest;
  space_t closest2 = std::numeric_limits<space_t>::infinity();
  for (const auto &[i, j, k, l] : faces) {
    // Only faces with the origin strictly beyond them (opposite to l) hold
    // the closest point; a flat tetrahedron has none
    const Coord3D normal =
        vector_cross(simplex.points_[j] - simplex.points_[i],
                     simplex.points_[k] - simplex.points_[i]);
    if (!(0 < vector_dot(simplex.points_[i], normal) *
                  vector_dot(simplex.points_[l] - simplex.points_[i], normal)))
      continue;

    Simplex<Coord3D> face;
    face.assign(simplex.points_[i], simplex.points_[j], simplex.points_[k]);
    const Coord3D point = closest_point_on_triangle_to_origin(face);
    const space_t distance2 = vector_norm2(point);
    if (distance2 < closest2) {
      closest2 = distance2;
      closest = point;
      feature = face;
    }
  }

  // Inside (or flat, or not comparable): keep the tetrahedron
  if (feature.size_ == 0)
    return Coord3D();

  simplex = feature;
  return closest;
}
} // namespace sapi
