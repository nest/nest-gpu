/*
 *  convex_intersection.h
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

#ifndef CONVEX_INTERSECTION_H
#define CONVEX_INTERSECTION_H

/**
 * @file convex_intersection.h
 * @brief GJK test of whether two convex sets come within a margin of each
 * other.
 *
 * Holds the `SupportFunction` concept, `difference_support` and
 * `convex_sets_intersect`. A convex set is given only by its support
 * function, which maps a direction to a farthest point of the set along it: a
 * tile's support is its farthest vertex (`Tile::support`) and a mask's support
 * is its anchor plus the shape's farthest point. The mask-versus-tile filters
 * (2D and 3D) use the query for the shapes without a closed-form test
 * (ellipse/ellipsoid, parallelogram/parallelepiped, triangle/tetrahedron) and
 * for blueprint tile pairs; the 3D tile-range test uses it too. Balls and
 * shells never reach it. It builds on the simplex primitives of
 * `coordinate_geometry.h`; simplices and polytopes are defined in
 * `coordinates.h` (see `Simplex`).
 *
 * Terms used by the query and its helpers:
 * - The GJK query (Gilbert, Johnson and Keerthi) decides whether A and B
 *   intersect by looking for the origin in the Minkowski difference
 *   `A - B = {a - b : a in A, b in B}`, which holds the origin iff A and B
 *   share a point. It builds simplices from support points of `A - B`; each
 *   step keeps the smallest sub-simplex (vertex, edge or face) holding the
 *   point of the simplex closest to the origin and adds the support point
 *   along the direction towards the origin, until the simplex holds the origin
 *   or comes within the margin of it, a support point proves a gap, or the
 *   query cannot decide (no progress, or the iteration limit), which it
 *   reports as an intersection.
 * - A simplex holds the origin when the origin lies in its convex hull, in the
 *   interior or on the boundary.
 * - A simplex is degenerate when its vertices are not affinely independent
 *   (duplicate points, three collinear points, four coplanar points): its
 *   hull is flat, a set of lower dimension whose closest point and
 *   containment cannot be decided by the regions of a full simplex. The
 *   primitives never divide by zero on such a simplex: a flat triangle or
 *   tetrahedron counts as holding the origin, and a segment with duplicate
 *   vertices is reduced to one vertex.
 *
 * @ingroup geometry
 */

#include <cassert>
#include <concepts>
#include <type_traits>

#include "coordinate_geometry.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Support function of a convex set: maps a direction to a farthest
 * point of the set along it.
 *
 * A type satisfies the concept if `CoordT` satisfies `Coordinate`, a `const`
 * object of the type is invocable with a `CoordT` direction and the result
 * converts to `CoordT`.
 *
 * @tparam SupportT type of the support function
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @see convex_sets_intersect
 * @ingroup geometry
 */
template <typename SupportT, typename CoordT>
concept SupportFunction =
    Coordinate<CoordT> && std::regular_invocable<const SupportT &, CoordT> &&
    std::convertible_to<std::invoke_result_t<const SupportT &, CoordT>, CoordT>;

/**
 * @brief Support point of the Minkowski difference
 * `A - B = {a - b : a in A, b in B}` along a direction, `s_A(u) - s_B(-u)`.
 *
 * A and B intersect iff A - B holds the origin.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam SupportA type of the support function of A
 * @tparam SupportB type of the support function of B
 * @param support_a support function of A
 * @param support_b support function of B
 * @param direction direction `u` of the query
 * @return a point of A - B farthest along `direction`
 *
 * @see convex_sets_intersect (references)
 * @ingroup geometry
 */
template <Coordinate CoordT, SupportFunction<CoordT> SupportA,
          SupportFunction<CoordT> SupportB>
inline CoordT difference_support(const SupportA &support_a,
                                 const SupportB &support_b,
                                 const CoordT &direction) {
  return support_a(direction) - support_b(direction.negative());
}

/**
 * @brief Tests whether the convex sets A and B come within `margin` of each
 * other, using the boolean form of GJK.
 *
 * The sets are given by their support functions. The query is a boolean GJK
 * query on `S = A - B`, which comes within `margin` of the origin iff the sets
 * come within `margin` of each other; a margin is the same as growing A by a
 * ball of that radius.
 *
 * The hull of the simplex lies in S, so its closest point `v` to the origin
 * bounds the distance from above; the support point `w` of S along `-v`
 * bounds it from below by `(v . w) / |v|`. The query returns false only when
 * that lower bound exceeds `margin`, so every uncertain path reports an
 * intersection (a zero direction, NaN, no progress, `max_iterations` without
 * a decision). A simplex of `D + 1` vertices, which holds the origin up to
 * degeneracy, and an upper bound within `margin` are certain intersections.
 * It is therefore a one-sided filter: "separated" is certain up to
 * rounding, "intersect" may be conservative.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam SupportA type of the support function of A
 * @tparam SupportB type of the support function of B
 * @param support_a support function of A
 * @param support_b support function of B
 * @param direction starting direction, from B towards A, e.g. the difference
 * of interior points of A and B; the first simplex vertex is the support
 * point of S along `-direction`
 * @param margin distance within which the sets count as intersecting
 * @param max_iterations iteration limit, `GJK_MAX_ITERATIONS` by default
 *        (polygons finish in a few iterations; curved shapes can need many
 *        near contact, where reaching the cap reports an intersection)
 * @return false if the sets are certainly farther apart than `margin`, true
 * otherwise
 * @pre `0 <= margin` (asserted, after the zero-direction check)
 *
 * @par References
 * GJK is due to E. G. Gilbert, D. W. Johnson, S. S. Keerthi, A fast procedure
 * for computing the distance between complex objects in three-dimensional
 * space, IEEE Journal on Robotics and Automation 4(2):193-203, 1988,
 * https://doi.org/10.1109/56.2083 (readable, not openly licensed, university
 * copy: https://web.eecs.umich.edu/~grizzle/GilbertFest/Gilbert%2858%29.pdf),
 * which works with the support function of the set difference of the two sets.
 * The support point of the Minkowski difference and the boolean collision query
 * are described in L. Montaut, Q. Le Lidec, V. Petrik, J. Sivic, J. Carpentier,
 * GJK++: Leveraging Acceleration Methods for Faster Collision Detection, IEEE
 * Transactions on Robotics 40:2564-2581, 2024,
 * https://doi.org/10.1109/TRO.2024.3386370 (CC BY-ND 4.0 copy:
 * https://hal.science/hal-04070039); its algorithm 2 stops with "separated"
 * once the lower bound of the distance at a separating direction exceeds a
 * threshold, which is `margin` here. That the Johnson sub-algorithm cannot
 * accurately compute the closest point of a degenerate simplex is restated in
 * M. Montanari, N. Petrinic, E. Barbieri, Improving the GJK Algorithm for
 * Faster and More Reliable Distance Queries Between Convex Objects, ACM
 * Transactions on Graphics 36(3), 2017, https://doi.org/10.1145/3083724,
 * section 3.3 (readable, not openly licensed, repository copy:
 * https://ora.ox.ac.uk/objects/uuid:69c743d9-73de-4aff-8e6f-b4dd7c010907);
 * the query therefore treats a flat simplex conservatively, as holding the
 * origin.
 * @ingroup geometry
 */
template <Coordinate CoordT, SupportFunction<CoordT> SupportA,
          SupportFunction<CoordT> SupportB>
bool convex_sets_intersect(const SupportA &support_a, const SupportB &support_b,
                           const CoordT &direction, const space_t margin,
                           const unsigned max_iterations = GJK_MAX_ITERATIONS) {
  if (!(0 < vector_norm2(direction)))
    return true;

  assert(0 <= margin);
  const space_t margin2 = margin * margin;
  Simplex<CoordT> simplex;
  simplex.push(difference_support(support_a, support_b, direction.negative()));
  CoordT v = simplex.points_[0];
  space_t v2 = vector_norm2(v);

  for (unsigned iteration = 0; iteration < max_iterations; ++iteration) {
    if (!(margin2 < v2))
      return true;

    const CoordT w = difference_support(support_a, support_b, v.negative());
    const space_t vw = vector_dot(v, w);
    if (0 < vw && margin2 * v2 < vw * vw)
      return false;

    simplex.push(w);
    v = closest_point_on_simplex_to_origin(simplex);
    if (simplex.size_ == CoordT::D + 1)
      return true;

    const space_t next2 = vector_norm2(v);
    if (!(next2 < v2))
      return true;
    v2 = next2;
  }
  return true;
}
} // namespace sapi

#endif
