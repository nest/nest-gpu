/*
 *  coordinate_geometry.h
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

#ifndef COORDINATE_GEOMETRY_H
#define COORDINATE_GEOMETRY_H

/**
 * @file coordinate_geometry.h
 *
 * Geometric functions on coordinates, in 2D and 3D.
 *
 * Together with `coordinates.h` this is the library of primitive objects
 * (`Coord2D`, `Coord3D`) and geometric functions for both dimensions, so it
 * holds 2D and 3D implementations side by side by design. The contract:
 * dimension-agnostic code depends on them only through the templated
 * `Coordinate` requirement (`CoordT`, `CoordT::D`, the generic operators and
 * helpers). Only the dimension-specific layer calls a 2D- or 3D-specific
 * primitive, such as `cross_2D`, `rotate_displacement` or
 * `displacement_in_ellipsoid` (2D and 3D overloads).
 *
 * The file holds vector algebra (dot and cross products, norms, projections),
 * rotations (2D by `(cos, sin)`, 3D by `Rotation3D` rows, both turning bodies
 * clockwise), the cell test of parallelotopes and simplices
 * (`algebraic_projection_comparison` with its determinant and tolerances),
 * triangle helpers (sorting, sampling, circumcenters), the smallest enclosing
 * ball, projections on polygons and prisms, and the closest-point primitives
 * of GJK. `coordinate_geometry.cpp` defines the tetrahedron case.
 *
 * Terms used in this file:
 * - The signed area of a triangle (2D) and the signed volume of a
 *   parallelepiped or parallelotope (3D) are the determinants of their edge
 *   vectors: the area or volume with a sign for the orientation, positive when
 *   the vertices run counterclockwise (2D) or the edges form a right-handed
 *   system (3D), negative for the opposite orientation and zero when the
 *   shape is flat.
 * - The shoelace sum is the signed area of a polygon: half the sum of the
 *   cross products of consecutive vertices. Summing the signed areas of the
 *   fan of triangles from the first vertex gives the same value;
 *   `point_in_convex_polygon` sums twice those areas (`orientation`) and uses
 *   only the sign, which is the polygon's orientation.
 * - Holding the origin, degeneracy and the GJK query are defined in
 *   `convex_intersection.h`; simplices and polytopes in `coordinates.h`
 *   (`Simplex`).
 *
 * The `Coordinate` concept is defined in `sapi_forward_declarations.h`
 * (`coordinates.h` static-asserts it for `Coord2D` and `Coord3D`).
 * `mask_query_geometry.h` is the other holder of 2D and 3D logic side by
 * side; its generic queries call the primitive overloads.
 *
 * @ingroup geometry
 */

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <iterator>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "coordinates.h"
#include "numerics.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * Rows of a 3D rotation matrix R, as a view of three `Coord3D`.
 *
 * Such a view refers to the array that `create_rotation_3D` returns, or to rows
 * stored in helper vectors. It does not own the rows: users should keep
 * the data it refers to alive (the result of `create_rotation_3D`,
 * stored longer than the scope of usage of this view).
 *
 * @see create_rotation_3D
 * @see rotate_displacement(const Coord3D &, const Rotation3D)
 */
using Rotation3D = std::span<const Coord3D, 3>;

/**
 * The edge vectors of a cell, as a view of `CoordT::D` consecutive vectors.
 *
 * A cell is the parallelotope (parallelogram, parallelepiped) or simplex
 * (triangle, tetrahedron) spanned by `D` edge vectors from a corner. The span
 * is over consecutive vectors, e.g. of `helper_vectors_`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 */
template <Coordinate CoordT>
using CellEdges = std::span<const CoordT, CoordT::D>;

/**
 * Read-only view of the `D` numerator tolerances of a cell test, numerator
 * `i` being the weight of edge `i` (see `cell_tolerances`), as stored after
 * the determinant in a tile's or mask's helper scalars.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 */
template <Coordinate CoordT>
using CellToleranceView = std::span<const space_t, CoordT::D>;

/**
 * The slots of the numerator tolerances after the determinant in a tile's or
 * mask's helper scalars: writable when the storage is, so the setups fill
 * them with `cell_tolerances` and the cell tests read them.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam Scalars helper-scalar storage (`TileHelperScalars`,
 *         `MaskHelperScalars`), const or not
 * @param helper_scalars the determinant, then the `D` tolerances
 * @return a fixed-size span over the `D` tolerance slots
 * @pre `helper_scalars` holds more than `D` values (callers assert it).
 */
template <Coordinate CoordT, typename Scalars>
inline auto stored_cell_tolerances(Scalars &helper_scalars) {
  return std::span<std::remove_pointer_t<decltype(helper_scalars.data())>,
                   CoordT::D>(helper_scalars.data() + 1, CoordT::D);
}

/**
 * Dot product of two vectors.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coordA first vector
 * @param coordB second vector
 * @return the sum of the component products
 */
template <Coordinate CoordT>
inline space_t vector_dot(const CoordT &coordA, const CoordT &coordB) {
  return (coordA * coordB).sum();
}

/**
 * Terms of the scalar 2D cross product, as a vector.
 *
 * The result is `(a.x * b.y, -(a.y * b.x))`, so its sum is the scalar cross
 * product `a.x * b.y - a.y * b.x`, which `cross_2D` returns; the 3D overload
 * builds its components with `cross_2D`.
 *
 * @param coordA first vector
 * @param coordB second vector
 * @return the two terms of the cross product, not summed
 * @see cross_2D
 */
inline Coord2D vector_cross(const Coord2D &coordA, const Coord2D &coordB) {
  return construct_coord_2D(coordA.x_ * coordB.y_, -(coordA.y_ * coordB.x_));
}

/**
 * Scalar 2D cross product (z component of the 3D cross product).
 *
 * @param coordA first vector
 * @param coordB second vector
 * @return `a.x * b.y - a.y * b.x`
 * @note Uncompensated on purpose. The difference of the two products rounds
 * by a few ulps of the products rather than of the result, so its relative
 * error grows when they nearly cancel (nearly parallel vectors), but no
 * caller depends on that accuracy:
 * - the cell tests (`algebraic_projection_comparison`, from the determinant
 *   of `cell_determinant`) compare against `cell_tolerances`, which are sized
 *   from the input magnitudes (`CELL_TOLERANCE_REL_TOL`), and `flat_cell`
 *   compares the determinant against `EDGE_PRODUCT_REL_TOL` times the product
 *   of the edge lengths, so both cover this error;
 * - `rotate_displacement` uses the value as a component, with an error
 *   relative to the length of the displacement;
 * - the sign tests decide between outcomes that agree where the sign is
 *   uncertain. `point_in_convex_polygon` (the polygon's orientation is the
 *   sign of a non-degenerate polygon's area) misjudges only points on the
 *   boundary, and each caller then gets the same result from the perimeter:
 *   `tiles_within_range_2D` and `prism_distance2` a perimeter distance of
 *   about zero, `project_point_to_prism_surface` the wall at the same height.
 *   On nearly parallel edges, a wrong turn sign in `minkowski_difference_2D`
 *   changes the polygon by at most the rounding of the products in Hausdorff
 *   distance: the largest distance from a point of either polygon to the
 *   nearest point of the other, so no point of the result moves farther than
 *   that rounding (definition: Wikipedia, "Hausdorff distance", section
 *   "Definition", https://en.wikipedia.org/wiki/Hausdorff_distance,
 *   CC BY-SA 4.0);
 * - the orientation checks of triangle masks and split triangles are
 *   assertions (debug builds only): the mask checks allow slack for flat
 *   input, and split triangles are halves of non-degenerate tiles.
 * A compensated (Kahan) form, measured twice, changed no connection,
 * so the plain form is kept.
 */
inline space_t cross_2D(const Coord2D &coordA, const Coord2D &coordB) {
  return vector_cross(coordA, coordB).sum();
}

/**
 * 3D overload of `vector_cross`: the cross product `a x b`.
 *
 * Each component is the `cross_2D` of two coordinate pairs.
 *
 * @param coordA first vector
 * @param coordB second vector
 * @return the vector orthogonal to both, `(a.y b.z - a.z b.y, a.z b.x - a.x
 *         b.z, a.x b.y - a.y b.x)`
 * @note Uncompensated, as `cross_2D`, for the same reasons. Its users compare
 * within tolerances sized from the input magnitudes (`triple_product` in the
 * 3D cell tests), build vectors whose error is relative to their length (the
 * prism frame, `projection_coord`, the GJK triangle normal), are one-sided
 * (the GJK sign tests, which treat flat input as holding the origin), or are
 * guarded by a finite-radius check (`circumscribed_center`, whose coplanar
 * input gives a huge or non-finite center that `smallest_enclosing_ball`
 * rejects).
 * @see cross_2D
 * @see vector_cross(const Coord2D &, const Coord2D &)
 */
inline Coord3D vector_cross(const Coord3D &coordA, const Coord3D &coordB) {
  return construct_coord_3D(cross_2D(construct_coord_2D(coordA.y_, coordB.y_),
                                     construct_coord_2D(coordA.z_, coordB.z_)),
                            -cross_2D(construct_coord_2D(coordA.x_, coordB.x_),
                                      construct_coord_2D(coordA.z_, coordB.z_)),
                            cross_2D(construct_coord_2D(coordA.x_, coordB.x_),
                                     construct_coord_2D(coordA.y_, coordB.y_)));
}

/**
 * Twice the signed area of the triangle `p`, `q`, `r`.
 *
 * @param p first vertex
 * @param q second vertex
 * @param r third vertex
 * @return the value, positive if the vertices are counterclockwise
 */
inline space_t orientation(const Coord2D &p, const Coord2D &q,
                           const Coord2D &r) {
  return cross_2D(q - p, r - p);
}

/**
 * Euclidean norm of a vector.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord the vector
 * @return the length of the vector
 */
template <Coordinate CoordT> inline space_t vector_norm(const CoordT &coord) {
  return std::sqrt(vector_norm2(coord));
}

/**
 * Unit vector in the direction of a vector.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord the vector
 * @return the vector divided by its norm, or the zero vector if it is null
 */
template <Coordinate CoordT>
inline CoordT normalize_vector(const CoordT &coord) {
  return coord.is_null() ? CoordT() : coord / vector_norm(coord);
}

/**
 * Squared Euclidean distance between two points.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coordA first point
 * @param coordB second point
 * @return the squared distance
 */
template <Coordinate CoordT>
inline space_t distance2(const CoordT &coordA, const CoordT &coordB) {
  return vector_norm2(coordA - coordB);
}

/**
 * Euclidean distance between two points.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coordA first point
 * @param coordB second point
 * @return the distance
 */
template <Coordinate CoordT>
inline space_t distance(const CoordT &coordA, const CoordT &coordB) {
  return std::sqrt(distance2(coordA, coordB));
}

/**
 * Midpoint of two points.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coordA first point
 * @param coordB second point
 * @return `(a + b) / 2`
 */
template <Coordinate CoordT>
inline CoordT midpoint(const CoordT &coordA, const CoordT &coordB) {
  return (coordA + coordB) / 2;
}

/**
 * Closest point to A on the line BC or, when clamped, on the segment BC.
 *
 * It is computed as A minus its offset orthogonal to BC (along the normal of
 * BC in 2D, `BC x (BA x BC) / |BC|^2` in 3D), rather than as
 * `B + BC * t` or `BA - BC (BA . BC) / |BC|^2`, which cancels when A is almost
 * on the line, and with no snapping of a coefficient. Near touching the point
 * is much shorter than the vertices, and the offset keeps its direction (it
 * carries the rounding of BC only), which the separating-plane test of GJK
 * needs: this is what lets GJK certify gaps of a few rounding errors.
 *
 * The clamped form tests with dot products: it returns B if A projects before
 * B (the dot product `BA . BC` is not positive) and C if it reaches `|BC|^2`.
 * GJK calls the unclamped form, after its callers
 * (`closest_point_on_segment_to_origin`,
 * `closest_point_on_triangle_to_origin`) have classified the endpoint regions
 * and reduced the simplex; `project_point_to_polygon_perimeter` calls the
 * clamped form.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam clamp `false` for the line BC, `true` for the segment BC
 * @param coordA point to project
 * @param coordB first point of the line or segment
 * @param coordC second point of the line or segment
 * @return the closest point; B if BC has zero length
 * @see convex_sets_intersect
 */
template <Coordinate CoordT, bool clamp>
inline CoordT projection_coord(const CoordT &coordA, const CoordT &coordB,
                               const CoordT &coordC) {
  const CoordT vectorBA = coordA - coordB;
  const CoordT vectorBC = coordC - coordB;
  if constexpr (clamp) {
    const space_t dot_BA_BC = vector_dot(vectorBA, vectorBC);
    // Early returns: the second test is only needed after the first
    if (!(0 < dot_BA_BC))
      return coordB;
    if (!(dot_BA_BC < vector_norm2(vectorBC)))
      return coordC;
  }

  if constexpr (CoordT::D == 2) {
    const CoordT normal = construct_coord_2D(-vectorBC.y_, vectorBC.x_);
    const space_t normal2 = vector_norm2(normal);
    return 0 < normal2
               ? coordA - normal * (vector_dot(vectorBA, normal) / normal2)
               : coordB;
  } else {
    const space_t length2 = vector_norm2(vectorBC);
    return 0 < length2
               ? coordA -
                     vector_cross(vectorBC, vector_cross(vectorBA, vectorBC)) /
                         length2
               : coordB;
  }
}

/**
 * `(cos, sin)` of an angle in degrees.
 *
 * Exact (0 and +-1) for the multiples of 90 degrees, of either sign. Tiles,
 * grids and the ellipse store the `(cos, sin)` of their angle; it turns bodies
 * clockwise through `rotate_displacement`.
 *
 * @param angle angle in degrees, any real value
 * @return `(cos, sin)` of the angle
 * @note The switch is on a computed bit key (bits 0-1 the quarter turn, bit 2
 *       an angle off the axes): its `default` is the general case, not an
 *       error.
 */
inline Coord2D create_angular_offset(const space_t angle) {
  const bool off_axis = std::fmod(angle, 90) != 0;
  // Quarter turns (0 to 3), only used for the multiples of 90 degrees
  const int quarter =
      off_axis ? 0 : (static_cast<int>(std::fmod(angle / 90, 4)) + 4) % 4;

  // Bits 0-1: quarter turn; bit 2: not a multiple of 90 degrees
  switch ((off_axis << 2) + quarter) {
  case 0:
    return construct_coord_2D(1, 0);

  case 1:
    return construct_coord_2D(0, 1);

  case 2:
    return construct_coord_2D(-1, 0);

  case 3:
    return construct_coord_2D(0, -1);

  default: {
    const space_t rad_angle = radians(angle);
    return construct_coord_2D(std::cos(rad_angle), std::sin(rad_angle));
  }
  }
}

/**
 * Rotates a displacement by minus an angle: the placement of a body that
 * turns clockwise by the angle.
 *
 * With `(c, s) = (cos, sin)` of the angle, the result is
 * `(x c + y s, -x s + y c)`.
 *
 * @param displacement the displacement to rotate
 * @param angular_coord `(cos, sin)` of the angle, e.g. from
 *        `create_angular_offset`
 * @return the rotated displacement
 * @see inverse_rotate_displacement(const Coord2D &, const Coord2D &)
 */
inline Coord2D rotate_displacement(const Coord2D &displacement,
                                   const Coord2D &angular_coord) {
  return construct_coord_2D((angular_coord * displacement).sum(),
                            cross_2D(angular_coord, displacement));
}

/**
 * Inverse of the 2D `rotate_displacement`: the rotation by the opposite
 * angle, which maps a displacement into the frame of a body placed with it.
 *
 * @param displacement the displacement to rotate
 * @param angular_coord `(cos, sin)` of the angle
 * @return the rotated displacement
 */
inline Coord2D inverse_rotate_displacement(const Coord2D &displacement,
                                           const Coord2D &angular_coord) {
  return rotate_displacement(
      displacement, construct_coord_2D(angular_coord.x_, -angular_coord.y_));
}

/**
 * Scalar triple product `a·(b×c)`.
 *
 * It is the signed volume of the parallelepiped spanned by `a`, `b`, `c`: the
 * 3x3 determinant with rows `a`, `b`, `c`.
 *
 * @param a first vector
 * @param b second vector
 * @param c third vector
 * @return the signed volume
 */
inline space_t triple_product(const Coord3D &a, const Coord3D &b,
                              const Coord3D &c) {
  return vector_dot(a, vector_cross(b, c));
}

/**
 * Rotation matrix `R = Rz(alpha) Ry(beta) Rx(gamma)`, by rows.
 *
 * The angles are intrinsic z-y'-x'' angles in degrees, any real values.
 * Exact multiples of 90 degrees give exact entries (0 and +-1). A body is
 * placed with `rotate_displacement` (`R^T d`), so each angle turns it
 * clockwise about its axis, seen from the positive end of the axis.
 *
 * @param alpha angle about z, in degrees
 * @param beta angle about y, in degrees
 * @param gamma angle about x, in degrees
 * @return the three rows of `R`; view it as a `Rotation3D`
 * @see Rotation3D
 */
inline std::array<Coord3D, 3> create_rotation_3D(const space_t alpha,
                                                 const space_t beta,
                                                 const space_t gamma) {
  const Coord2D a = create_angular_offset(alpha);
  const Coord2D b = create_angular_offset(beta);
  const Coord2D g = create_angular_offset(gamma);
  // (cos, sin) are (x_, y_)
  return {construct_coord_3D(a.x_ * b.x_, a.x_ * b.y_ * g.y_ - a.y_ * g.x_,
                             a.x_ * b.y_ * g.x_ + a.y_ * g.y_),
          construct_coord_3D(a.y_ * b.x_, a.y_ * b.y_ * g.y_ + a.x_ * g.x_,
                             a.y_ * b.y_ * g.x_ - a.x_ * g.y_),
          construct_coord_3D(-b.y_, b.x_ * g.y_, b.x_ * g.x_)};
}

/**
 * 3D overload of `rotate_displacement`: `R^T d`.
 *
 * `R^T = Rx(-gamma) Ry(-beta) Rz(-alpha)`: each angle is a clockwise turn about
 * its axis, applied about fixed axes in the order z, y, x. For a rotation about
 * z alone the result matches the 2D overload with
 * `create_angular_offset(alpha)` in x and y (up to rounding, exactly for
 * multiples of 90 degrees) and keeps z. Like the 2D tiles and grids, a body
 * placed with it turns clockwise.
 *
 * @param displacement the displacement to rotate
 * @param rotation the rows of `R`, e.g. from `create_rotation_3D`
 * @return the rotated displacement
 * @see rotate_displacement(const Coord2D &, const Coord2D &)
 */
inline Coord3D rotate_displacement(const Coord3D &displacement,
                                   const Rotation3D rotation) {
  return rotation[0] * displacement.x_ + rotation[1] * displacement.y_ +
         rotation[2] * displacement.z_;
}

/**
 * 3D overload of `inverse_rotate_displacement`: `R d`, the inverse of
 * `rotate_displacement`.
 *
 * It maps a displacement into the frame of a body placed with `R^T`, for
 * example into the frame of the axes of an ellipsoid.
 *
 * @param displacement the displacement to rotate
 * @param rotation the rows of `R`, e.g. from `create_rotation_3D`
 * @return the rotated displacement
 */
inline Coord3D inverse_rotate_displacement(const Coord3D &displacement,
                                           const Rotation3D rotation) {
  return construct_coord_3D(vector_dot(rotation[0], displacement),
                            vector_dot(rotation[1], displacement),
                            vector_dot(rotation[2], displacement));
}

/**
 * Whether `BA = s BC + t BD` has `0 <= s, t <= 1`, and `s + t <= 1` for a
 * triangle.
 *
 * Cramer's rule with the precomputed determinant `det_BCD = BC x BD`, without
 * division: the numerators `n_s`, `n_t`, signed like the determinant, are
 * compared with `-tolerance` and `|det| + tolerance` directly, each with its
 * own tolerance (`cell_tolerances`), and their sum for the triangle with the
 * sum of both. The test is closed within these tolerances, so points on the
 * edges are in at every scale and a point on an edge shared by two cells is
 * in both. It is called with a cell's edges (tile and mask helper vectors),
 * `cell_determinant` and `cell_tolerances`.
 *
 * @tparam triangular_comparison `true` for the triangle B, C, D, `false` for
 *         the parallelogram spanned by BC and BD from B
 * @param vectorBA vector from B to the tested point A
 * @param vectorBC first edge vector from B
 * @param vectorBD second edge vector from B
 * @param det_BCD determinant `BC x BD` (see `cell_determinant`)
 * @param tolerances closing tolerances of the numerators of BC and BD (see
 *        `cell_tolerances`)
 * @return whether the point is in the cell
 * @see algebraic_projection_comparison(const Coord3D &, const Coord3D &, const
 * Coord3D &, const Coord3D &, const space_t, const CellToleranceView<Coord3D>)
 */
template <bool triangular_comparison>
inline bool algebraic_projection_comparison(
    const Coord2D &vectorBA, const Coord2D &vectorBC, const Coord2D &vectorBD,
    const space_t det_BCD, const CellToleranceView<Coord2D> tolerances) {
  const space_t sign = std::copysign(1., det_BCD);
  const space_t numerator_s = sign * cross_2D(vectorBA, vectorBD);
  const space_t numerator_t = sign * cross_2D(vectorBC, vectorBA);
  const space_t det = std::fabs(det_BCD);
  return std::islessequal(-tolerances[0], numerator_s) &&
         std::islessequal(-tolerances[1], numerator_t) &&
         (triangular_comparison
              ? std::islessequal(numerator_s + numerator_t,
                                 det + (tolerances[0] + tolerances[1]))
              : std::islessequal(numerator_s, det + tolerances[0]) &&
                    std::islessequal(numerator_t, det + tolerances[1]));
}

/**
 * 3D overload of `algebraic_projection_comparison`, with three numerators
 * from scalar triple products.
 *
 * It tests whether `BA = s BC + t BD + u BE` has `0 <= s, t, u <= 1` (the
 * parallelepiped spanned by BC, BD, BE from B) and, for a tetrahedron,
 * `s + t + u <= 1` (the tetrahedron B, C, D, E), or, for a triangular prism,
 * `s + t <= 1` (the triangle B, C, D moved along BE). Closed within the
 * tolerance of each numerator, and a sum within the sum of its numerators'
 * tolerances, like the 2D overload.
 *
 * @tparam tetrahedral_comparison `true` for the tetrahedron
 * @tparam prism_comparison `true` for the triangular prism
 * @param vectorBA vector from B to the tested point A
 * @param vectorBC first edge vector from B
 * @param vectorBD second edge vector from B
 * @param vectorBE third edge vector from B
 * @param det_BCDE determinant `BC . (BD x BE)` (see `cell_determinant`)
 * @param tolerances closing tolerances of the numerators of BC, BD and BE
 *        (see `cell_tolerances`)
 * @return whether the point is in the cell
 * @note At most one of the two template flags may be set (`static_assert`).
 * @see algebraic_projection_comparison(const Coord2D &, const Coord2D &, const
 * Coord2D &, const space_t, const CellToleranceView<Coord2D>)
 */
template <bool tetrahedral_comparison, bool prism_comparison = false>
inline bool algebraic_projection_comparison(
    const Coord3D &vectorBA, const Coord3D &vectorBC, const Coord3D &vectorBD,
    const Coord3D &vectorBE, const space_t det_BCDE,
    const CellToleranceView<Coord3D> tolerances) {
  static_assert(!(tetrahedral_comparison && prism_comparison),
                "a cell is a tetrahedron or a triangular prism, not both");
  const space_t sign = std::copysign(1., det_BCDE);
  const Coord3D numerators =
      construct_coord_3D(triple_product(vectorBA, vectorBD, vectorBE),
                         triple_product(vectorBC, vectorBA, vectorBE),
                         triple_product(vectorBC, vectorBD, vectorBA)) *
      sign;
  const space_t det = std::fabs(det_BCDE);
  return std::islessequal(-tolerances[0], numerators.x_) &&
         std::islessequal(-tolerances[1], numerators.y_) &&
         std::islessequal(-tolerances[2], numerators.z_) &&
         (tetrahedral_comparison
              ? std::islessequal(
                    numerators.sum(),
                    det + (tolerances[0] + tolerances[1] + tolerances[2]))
          : prism_comparison
              ? std::islessequal(numerators.x_ + numerators.y_,
                                 det + (tolerances[0] + tolerances[1])) &&
                    std::islessequal(numerators.z_, det + tolerances[2])
              : std::islessequal(numerators.x_, det + tolerances[0]) &&
                    std::islessequal(numerators.y_, det + tolerances[1]) &&
                    std::islessequal(numerators.z_, det + tolerances[2]));
}

/**
 * Signed volume of the parallelotope spanned by the edges.
 *
 * It is `cross_2D` in 2D and `triple_product` in 3D.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param edges the `D` edge vectors from the corner
 * @return the determinant of the edges
 */
template <Coordinate CoordT>
inline space_t cell_determinant(const CellEdges<CoordT> edges) {
  if constexpr (CoordT::D == 2)
    return cross_2D(edges[0], edges[1]);
  else
    return triple_product(edges[0], edges[1], edges[2]);
}

/**
 * Whether the cell spanned by the edges is flat.
 *
 * A cell is flat when the sign of its determinant is not reliable: the
 * determinant, relative to the product of the edge lengths (the sine of the
 * angle between the edges in 2D), is within the rounding of their products,
 * `EDGE_PRODUCT_REL_TOL`. Thin cells above this bound are valid: the cell
 * test's boundary does not drift with the angle.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param det determinant of the edges (see `cell_determinant`)
 * @param edges the `D` edge vectors from the corner
 * @return `true` if the cell is flat
 */
template <Coordinate CoordT>
inline bool flat_cell(const space_t det, const CellEdges<CoordT> edges) {
  space_t lengths2 = 1;
  for (const auto &edge : edges)
    lengths2 *= vector_norm2(edge);
  return std::islessequal(det * det, EDGE_PRODUCT_REL_TOL *
                                         EDGE_PRODUCT_REL_TOL * lengths2);
}

/**
 * Tolerances of the numerators of the cell test of the cell spanned by the
 * edges from a corner.
 *
 * Numerator `i` of `algebraic_projection_comparison` (the weight of edge `i`
 * times the determinant) is a product of the displacement from the corner and
 * the other `D - 1` edges: the edge itself in 2D, the cross product of the
 * other two in 3D. Its rounding is a few ulps of the sum of the absolute
 * values of its terms, so its tolerance scales with those lengths, not with
 * the determinant: an absolute or determinant-relative tolerance loses points
 * on the faces of large, small or thin cells. The displacement from the
 * corner is the difference of rounded coordinates, which adds the corner's
 * distance from the origin. Tolerance `i` is therefore
 * `CELL_TOLERANCE_REL_TOL * (L + |corner|) * prod_{j != i} |e_j|`, `L` the
 * longest edge: the same boundary decisions at every scale, a point on a face
 * shared by two cells is in both, and the band beyond each face is the same
 * few ulps of `L + |corner|` whatever the cell's aspect ratio. A sum of
 * numerators (simplex, prism) is compared with the sum of their tolerances.
 *
 * For a simplex (triangle, tetrahedron, triangular prism) `L` is the longest
 * edge from the corner, not the longest edge of the shape. The numerators are
 * products of the displacement `BA` and `D - 1` of the edge vectors from the
 * corner. A point of a triangle or tetrahedron is a combination of those edges
 * with weights in `[0, 1]` summing to at most 1, so the longest edge from the
 * corner bounds `|BA|` for points of the cell (in a triangular prism, where
 * the vertical weight is separate, `|BA|` is at most twice that edge). The
 * edge opposite the corner enters no product, so its length does not scale
 * the rounding.
 *
 * Rounding the displacement and the products moves numerator `i` by at most
 * `3 u |d| P_i` for the 2D cross product and `6 sqrt(2) u |d| P_i` for the 3D
 * triple product (`u = 2^-53`, half an epsilon; `P_i` the product of the
 * other edges' lengths): the triple product's error is a few `u` times its
 * permanent (the sum of the absolute values of its terms, `(7 u + 56 u^2)`
 * times it for the orientation determinant in J. R. Shewchuk, Adaptive
 * precision floating-point arithmetic and fast robust geometric predicates,
 * Discrete & Computational Geometry 18(3), 305-363, 1997, table 3,
 * https://doi.org/10.1007/PL00009321, readable, not openly licensed), and the
 * permanent of three vectors is at most `sqrt(2)` times the product of their
 * lengths. With the rounding of the stored cell itself, a point of the closed
 * cell is accepted if `CELL_TOLERANCE_REL_TOL` is at least about 10 u (2D) or
 * 36 u (3D) for cells whose edges are stored exactly, as those of masks; the
 * values are 32 u and 128 u. Tile cells, whose stored vertices are rounded,
 * need more (see `initialize_tile_helpers`). The numerator errors measured by
 * `cell_tolerance_test` over thin and fair cells are about 0.05 of the
 * tolerance; the test requires less than 0.25.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param edges the `D` edge vectors from the corner
 * @param corner_norm2 squared distance from the origin of the corner the edges
 *        start from, or a bound on it covering several cells or positions
 * @param[out] tolerances receives the tolerance of each numerator, in the
 *        order of the edges (the slots of `stored_cell_tolerances`)
 * @see CELL_TOLERANCE_REL_TOL
 */
template <Coordinate CoordT>
void cell_tolerances(const CellEdges<CoordT> edges, const space_t corner_norm2,
                     const std::span<space_t, CoordT::D> tolerances) {
  std::array<space_t, CoordT::D> lengths;
  space_t max_length = 0;
  for (vertidx_t edge = 0; edge < CoordT::D; ++edge) {
    lengths[edge] = std::sqrt(vector_norm2(edges[edge]));
    max_length = fmax_inline(max_length, lengths[edge]);
  }
  const space_t scale = CELL_TOLERANCE_REL_TOL<CoordT::D> *
                        (max_length + std::sqrt(corner_norm2));
  if constexpr (CoordT::D == 2) {
    tolerances[0] = scale * lengths[1];
    tolerances[1] = scale * lengths[0];
  } else {
    tolerances[0] = scale * (lengths[1] * lengths[2]);
    tolerances[1] = scale * (lengths[0] * lengths[2]);
    tolerances[2] = scale * (lengths[0] * lengths[1]);
  }
}

/**
 * Largest distance from a cell at which the cell test can still accept a
 * point.
 *
 * `algebraic_projection_comparison` accepts a point `B + sum_j w_j e_j` when
 * each weight `w_j` (numerator over determinant) lies within `T_j / |det|`
 * beyond its bounds, `T_j` the numerator's tolerance, and the rounding of the
 * numerators stays within their tolerances too, so every accepted weight lies
 * within `eps_j = 2 T_j / |det|` beyond 0 and 1 (a simplex: beyond 0, and the
 * sum beyond 1 by at most `sum_j eps_j`). Clamping the weights moves the point
 * by at most `sum_j eps_j |e_j|`; for a simplex the clamped sum exceeds 1 by
 * at most `2 sum_j eps_j`, and scaling the weights back to a sum of 1 moves
 * the point by at most that times `max_j |e_j|` more. The bound holds at
 * faces, edges and corners alike, whatever their angles, and is largest for
 * cells whose edges meet at small angles and for thin simplices. The
 * conservative filters keep the nodes the cell test accepts only while their
 * margin covers this band, so masks add it to their margin
 * (`Mask::node_band_`).
 *
 * @tparam simplex `true` for a triangle or tetrahedron, `false` for a
 *         parallelogram or parallelepiped
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param edges the `D` edge vectors from the corner
 * @param tolerances the cell test's numerator tolerances (see
 *        `cell_tolerances`)
 * @return the band, an absolute length
 * @pre The cell is not flat (`flat_cell`), so its determinant is nonzero.
 */
template <bool simplex, Coordinate CoordT>
inline space_t
cell_acceptance_band(const CellEdges<CoordT> edges,
                     const CellToleranceView<CoordT> tolerances) {
  space_t weighted_sum = 0;
  space_t tolerance_sum = 0;
  space_t max_length = 0;
  for (vertidx_t edge = 0; edge < CoordT::D; ++edge) {
    const space_t length = std::sqrt(vector_norm2(edges[edge]));
    weighted_sum += tolerances[edge] * length;
    tolerance_sum += tolerances[edge];
    max_length = fmax_inline(max_length, length);
  }
  if constexpr (simplex)
    weighted_sum += 2 * tolerance_sum * max_length;
  return 2 * weighted_sum / std::fabs(cell_determinant(edges));
}

/**
 * Barycentric weights of a uniform point in a triangle from two uniform
 * draws.
 *
 * Draws with `m0 + m1 > 1` fold back into the triangle (`m -> 1 - m`); the
 * folded draws and the third weight are clamped to `[0, 1]`; all weights are
 * computed without a branch.
 *
 * @param m0 first uniform draw in `[0, 1]`
 * @param m1 second uniform draw in `[0, 1]`
 * @return the weights `(w0, w1, w2)` of the three vertices, summing to 1
 */
inline std::array<space_t, 3> triangle_sample_weights(space_t m0, space_t m1) {
  const bool adjust = std::isless(1., m0 + m1);
  m0 = adjust * fmax_inline(fmin_inline(1., 1. - m0), 0.) + !adjust * m0;
  m1 = adjust * fmax_inline(fmin_inline(1., 1. - m1), 0.) + !adjust * m1;
  return {m0, m1, fmax_inline(fmin_inline(1., 1. - m0 - m1), 0.)};
}

/**
 * Center of the circle through three points, in their plane (any dimension).
 *
 * It is computed from the Gram system of the edges `u = b - a` and
 * `v = c - a`, relative to `a`, so it does not lose precision far from the
 * origin.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a first point
 * @param b second point
 * @param c third point
 * @return the circumcenter; not finite (or huge) for collinear points
 * @see circumscribed_center(const Coord3D &, const Coord3D &, const Coord3D &,
 * const Coord3D &)
 */
template <Coordinate CoordT>
inline CoordT circumscribed_center(const CoordT &a, const CoordT &b,
                                   const CoordT &c) {
  const CoordT u = b - a;
  const CoordT v = c - a;
  const space_t uu = vector_norm2(u);
  const space_t vv = vector_norm2(v);
  const space_t uv = vector_dot(u, v);
  const space_t det2 = 2 * (uu * vv - uv * uv);
  return a + u * (vv * (uu - uv) / det2) + v * (uu * (vv - uv) / det2);
}

/**
 * 3D overload of `circumscribed_center` for four points: the center of the
 * sphere through them.
 *
 * With `u`, `v`, `w` the edges from `a`, it is
 * @code
 * a + (|u|^2 v x w + |v|^2 w x u + |w|^2 u x v) / (2 u . (v x w))
 * @endcode
 *
 * @param a first point
 * @param b second point
 * @param c third point
 * @param d fourth point
 * @return the center of the circumscribed sphere; not finite (or huge) for
 *         coplanar points
 */
inline Coord3D circumscribed_center(const Coord3D &a, const Coord3D &b,
                                    const Coord3D &c, const Coord3D &d) {
  const Coord3D u = b - a;
  const Coord3D v = c - a;
  const Coord3D w = d - a;
  return a + (vector_cross(v, w) * vector_norm2(u) +
              vector_cross(w, u) * vector_norm2(v) +
              vector_cross(u, v) * vector_norm2(w)) /
                 (2 * triple_product(u, v, w));
}

/**
 * Orders the vertices of a triangle as ABC, with AB the base, and returns
 * their indices.
 *
 * AB is the hypotenuse of a right triangle, the base of an isosceles one, and
 * the largest edge otherwise. Edge lengths count as equal within the rounding
 * of edge products (`edge_product_tolerance`).
 *
 * A triangle either starts as a right triangle from a square (an isosceles
 * right triangle) or as an equilateral triangle. When an isosceles right
 * triangle is split, symmetry is preserved and the resulting triangles are
 * isosceles right triangles too. When an equilateral triangle is split, the
 * resulting triangles are two right triangles with no equal lengths. For right
 * triangles with no equal lengths the result is the hypotenuse vertices and
 * the apex vertex, in that order. For an equilateral triangle any combination
 * is fine. For an isosceles triangle (right or not) the result is the base
 * vertices and the apex vertex, in that order.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord_in the three vertices
 * @return the indices of A, B, C within `coord_in`, in that order
 * @pre Every edge has a positive squared length (asserted).
 * @note The loops run over the fixed vertex count 3, so the index and the
 *       bound are `vertidx_t`; a modular neighbor index is converted with
 *       `static_cast<vertidx_t>`.
 */
template <Coordinate CoordT>
std::array<vertidx_t, 3>
sort_triangular_vertices(const std::span<const CoordT, 3> coord_in) {
  vertidx_t A_vix = 0, B_vix = 0, C_vix = 0, equal_lengths = 0;
  space_t largest_length = 0, prev_length = 0, max_coord2 = 0;

  space_t indexed_lengths[3];
  bool almost_equal_lengths[3] = {false};
  for (vertidx_t vix = 0; vix < 3; ++vix) {
    indexed_lengths[vix] = distance2(
        coord_in[static_cast<vertidx_t>((vix + 1) % 3)], coord_in[vix]);
    assert(0 < indexed_lengths[vix]);
    max_coord2 = fmax_inline(max_coord2, vector_norm2(coord_in[vix]));
  }
  const space_t tolerance = edge_product_tolerance(
      fmax_inline(indexed_lengths[0],
                  fmax_inline(indexed_lengths[1], indexed_lengths[2])),
      max_coord2);

  for (vertidx_t vix = 0; vix < 3; ++vix) {
    const vertidx_t vix_next = static_cast<vertidx_t>((vix + 1) % 3);
    if (0 < vix &&
        std::islessequal(std::fabs(prev_length - indexed_lengths[vix]),
                         tolerance)) {
      almost_equal_lengths[vix - 1] = true;
      ++equal_lengths;
    } else if (0 == vix || std::isless(largest_length, indexed_lengths[vix])) {
      A_vix = vix;
      B_vix = vix_next;
      largest_length = indexed_lengths[vix];
    }

    prev_length = indexed_lengths[vix];
  }
  almost_equal_lengths[2] =
      std::islessequal(std::fabs(prev_length - indexed_lengths[0]), tolerance);
  equal_lengths += almost_equal_lengths[2];
  C_vix = static_cast<vertidx_t>((B_vix + 1) % 3);

  // A tolerance comparison is not transitive: lengths 0 ~ 1 and 1 ~ 2 can
  // match while 0 and 2 differ by more than the tolerance, which counts 2.
  // That count is treated as all equal. Every branch returns a cyclic
  // rotation of the vertices, so any labeling still partitions the triangle:
  // only which edge becomes the base can differ.
  const bool all_lengths_equal = equal_lengths == 2;
  equal_lengths += all_lengths_equal;

  if (equal_lengths == 1) {
    // Get end vertex of base edge of isosceles triangle
    for (B_vix = 0; B_vix < 3; ++B_vix)
      if (almost_equal_lengths[B_vix])
        break;

    // AB edge is base of isosceles
    A_vix = static_cast<vertidx_t>((B_vix + 2) % 3);
    // CB edge is one of the two equal sides
    C_vix = static_cast<vertidx_t>((B_vix + 1) % 3);
  }

  return {A_vix, B_vix, C_vix};
}

/**
 * Lowers each component of `min` to the component of `value` where that is
 * smaller.
 *
 * The comparison is `std::isless`, so a NaN component of `value` never
 * replaces a component of `min`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] min running component-wise minimum
 * @param value the point to include
 */
template <Coordinate CoordT>
inline void update_min(CoordT &min, const CoordT &value) {
  min.x_ = std::isless(value.x_, min.x_) ? value.x_ : min.x_;
  min.y_ = std::isless(value.y_, min.y_) ? value.y_ : min.y_;

  if constexpr (std::is_same_v<std::remove_cvref_t<CoordT>, Coord3D>)
    min.z_ = std::isless(value.z_, min.z_) ? value.z_ : min.z_;
}

/**
 * Raises each component of `max` to the component of `value` where that is
 * larger.
 *
 * The comparison is `std::isless`, so a NaN component of `value` never
 * replaces a component of `max`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] max running component-wise maximum
 * @param value the point to include
 */
template <Coordinate CoordT>
inline void update_max(CoordT &max, const CoordT &value) {
  max.x_ = std::isless(max.x_, value.x_) ? value.x_ : max.x_;
  max.y_ = std::isless(max.y_, value.y_) ? value.y_ : max.y_;

  if constexpr (std::is_same_v<std::remove_cvref_t<CoordT>, Coord3D>)
    max.z_ = std::isless(max.z_, value.z_) ? value.z_ : max.z_;
}

/**
 * Initial values for a running minimum and maximum of points.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @return the pair `(min, max)`: every component of `min` is the largest
 *         `space_t` and every component of `max` the lowest, so
 *         `update_min` and `update_max` replace them with the first point
 */
template <Coordinate CoordT> inline std::pair<CoordT, CoordT> minmax_coords() {

  CoordT min, max;
  min.x_ = std::numeric_limits<space_t>::max();
  min.y_ = std::numeric_limits<space_t>::max();
  max.x_ = std::numeric_limits<space_t>::lowest();
  max.y_ = std::numeric_limits<space_t>::lowest();

  if constexpr (std::is_same_v<std::remove_cvref_t<CoordT>, Coord3D>) {
    min.z_ = std::numeric_limits<space_t>::max();
    max.z_ = std::numeric_limits<space_t>::lowest();
  }

  return std::make_pair(min, max);
}

/**
 * Corners of the axis-aligned bounding box of the vertices.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord_vec the vertices
 * @return the pair of the component-wise minimum and maximum
 * @pre At least two vertices (asserted).
 */
template <Coordinate CoordT>
std::pair<CoordT, CoordT>
minmax_vertices(const TileVertices<CoordT> &coord_vec) {
  assert(1 < coord_vec.size());

  auto min_max = minmax_coords<CoordT>();

  for (const auto &coord : coord_vec) {
    update_min(min_max.first, coord);
    update_max(min_max.second, coord);
  }

  return min_max;
}

/**
 * Largest squared distance from a point to a set of points.
 *
 * The point of a convex polytope farthest from a given point is a vertex, so
 * over the vertices of a polytope it is the largest squared distance to the
 * polytope.
 * Tile disks use it over the stored, rounded vertices, so each vertex passes
 * the radius test of `coord_in_tile`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam PointRange range of `CoordT`
 * @param points the points
 * @param point the point to measure from
 * @return the largest squared distance, 0 for an empty range
 */
template <Coordinate CoordT, typename PointRange>
inline space_t max_distance2(const PointRange &points, const CoordT &point) {
  space_t max_d2 = 0.;
  for (const auto &p : points)
    max_d2 = fmax_inline(max_d2, distance2(p, point));
  return max_d2;
}

/**
 * Index of the vector with the largest squared norm.
 *
 * Ties keep the lower index; a NaN norm is never larger, so it is kept only
 * at index 0.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam N number of vectors, fixed at compile time, at least 1 and an index
 *         of `vertidx_t`
 * @param vectors the vectors
 * @return the index in `vectors` of the vector with the largest squared norm
 */
template <Coordinate CoordT, std::size_t N>
inline vertidx_t max_norm2(const std::span<const CoordT, N> vectors) {
  static_assert(N != std::dynamic_extent && 0 < N &&
                N <= std::numeric_limits<vertidx_t>::max());
  vertidx_t max_index = 0;
  space_t max_n2 = vector_norm2(vectors[0]);
  for (vertidx_t index = 1; index < N; ++index) {
    const space_t n2 = vector_norm2(vectors[index]);
    if (std::isgreater(n2, max_n2)) {
      max_n2 = n2;
      max_index = index;
    }
  }
  return max_index;
}

/**
 * Largest squared norm of the differences `b - a - offset`.
 *
 * Over the vertices of two convex polytopes A and B, it is the largest squared
 * norm over the convex set `B - A - offset`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam PointRange range of `CoordT`
 * @param a vertices of the first polytope
 * @param b vertices of the second polytope
 * @param offset displacement subtracted from `b - a`
 * @return the largest squared norm
 */
template <Coordinate CoordT, typename PointRange>
inline space_t max_difference_norm2(const PointRange &a, const PointRange &b,
                                    const CoordT &offset) {
  space_t max_d2 = 0.;
  for (const auto &p : a)
    max_d2 = fmax_inline(max_d2, max_distance2(b, p + offset));
  return max_d2;
}

/**
 * Smallest ball (disk in 2D) enclosing a set of at most `D + 1` points.
 *
 * It is the smallest of the balls through 1 to `D + 1` of the points (each
 * with those points on its boundary) that holds the others within `leq_test`.
 * The smallest enclosing ball is unique and determined by at most `D + 1`
 * boundary points, so trying every subset finds it. For a triangle it is
 * centered at the midpoint of the longest edge when the triangle is obtuse or
 * right, at the circumcenter otherwise: its center always lies on the
 * triangle, unlike the circumcenter of an obtuse one.
 *
 * Subsets are tried by increasing size. A single point holds no other point.
 * The ball on a pair as diameter is the smallest ball holding the pair, so
 * once one holds all points it is the smallest enclosing ball and larger
 * subsets are skipped (obtuse and right triangles need no circumcenter).
 * Degenerate subsets (collinear, coplanar) give no finite center and are
 * skipped; a smaller subset covers them. The candidates are compared relative
 * to the first point: far from the origin, the rounding of absolute
 * coordinates would otherwise exceed the tolerance of `leq_test` and reject
 * every candidate. The radius is then the largest distance to the chosen
 * center, so every point lies in the ball as computed.
 *
 * The ball is minimal only up to the tolerance of `leq_test`: a candidate
 * holds a point that sticks out by less than the absolute floor `SP_EPSILON`
 * in the squared radius (or the relative tolerance), so the returned ball can
 * be slightly larger than the exact one. It always covers the points.
 * With fewer than `D + 1` points the largest subset tried is all `n` of them.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam PointRange range of `CoordT`
 * @param points the points
 * @return the ball: center `origin_`, with `radius2_` and `radius_` set from
 *         the largest distance of the points to it (`max_distance2`)
 * @pre At least one and at most `D + 1` points (asserted).
 * @par References
 * Welzl, Smallest enclosing disks (balls and ellipsoids), LNCS 555:359-370,
 * 1991, https://doi.org/10.1007/BFb0038202, section 3, "Balls" (p. 363): a
 * sphere in d dimensions is determined by d + 1 points, and lemma 1 (i) of
 * section 2, carried over to balls there: the smallest enclosing ball is
 * unique, so a covering ball that is the smallest one of a subset is the
 * answer (readable, not openly licensed, author copy:
 * https://people.inf.ethz.ch/emo/PublFiles/SmallEnclDisk_LNCS555_91.pdf)
 */
template <Coordinate CoordT, typename PointRange>
CircumscribedRadius<CoordT> smallest_enclosing_ball(const PointRange &points) {
  assert(!std::ranges::empty(points));
  const CoordT base = *std::ranges::begin(points);
  std::array<CoordT, CoordT::D + 1> p{};
  std::size_t n = 0;
  for (const auto &point : points) {
    assert(n < p.size() &&
           "smallest_enclosing_ball takes at most D + 1 points");
    p[n++] = point - base;
  }
  assert(0 < n);

  // Subsets by increasing size. A single point holds no other point. The ball
  // on a pair as diameter is the smallest ball holding the pair, so once one
  // holds all points it is the smallest enclosing ball and larger subsets are
  // skipped (obtuse and right triangles need no circumcenter).
  CircumscribedRadius<CoordT> best{
      .radius2_ = std::numeric_limits<space_t>::infinity(), .origin_ = p[0]};
  for (std::size_t size = n == 1 ? 1 : 2;
       size <= n && !(2 < size && std::isfinite(best.radius2_)); ++size)
    for (unsigned subset = 1; subset < (1U << n); ++subset) {
      if (static_cast<std::size_t>(std::popcount(subset)) != size)
        continue;

      std::array<CoordT, CoordT::D + 1> s{};
      std::size_t k = 0;
      for (std::size_t i = 0; i < n; ++i)
        if (subset & (1U << i))
          s[k++] = p[i];

      CoordT center;
      switch (k) {
      case 1:
        center = s[0];
        break;

      case 2:
        center = midpoint(s[0], s[1]);
        break;

      case 3:
        center = circumscribed_center(s[0], s[1], s[2]);
        break;

      case 4:
        if constexpr (CoordT::D == 3)
          center = circumscribed_center(s[0], s[1], s[2], s[3]);
        else
          assert(false && "A 2D ball is circumscribed by at most three points");
        break;

      default:
        assert(false && "A ball is circumscribed by at most D + 1 points");
        break;
      }

      const space_t radius2 = distance2(center, s[0]);
      if (!std::isfinite(radius2) || !std::isless(radius2, best.radius2_))
        continue;

      bool holds_all = true;
      for (std::size_t i = 0; i < n && holds_all; ++i)
        holds_all = leq_test(distance2(center, p[i]), radius2);
      if (holds_all)
        best = {.radius2_ = radius2, .origin_ = center};
    }

  // The search compares radius2_ only; the result gets both radii
  best.origin_ = base + best.origin_;
  best.set_radius2(max_distance2(points, best.origin_));
  return best;
}

/**
 * Closest point to a point on the perimeter of a convex polygon.
 *
 * The vertices are in perimeter order. Every edge is projected (clamped, see
 * `projection_coord`) and the closest result is kept, which is exact for a
 * convex polygon. Each edge is projected from its nearer endpoint (the lower
 * index on ties). The clamped projection returns a vertex exactly when the
 * point projects beyond an edge's end, so a point near a vertex gets that
 * vertex or a closer point of an edge, exact up to rounding.
 *
 * The projection is only meaningful for points outside the polygon. Adjacent
 * grid tiles share at most a perimeter, so a tile center is never inside
 * another tile.
 *
 * @tparam PointRange random-access range of `Coord2D` with `size()` (tile
 *         vertices, test polygons)
 * @param coord the point to project
 * @param vertices the polygon vertices in perimeter order
 * @return the closest point of the perimeter
 * @pre At least three vertices (asserted).
 * @note The loop is bounded by `size()`, so its index is `std::size_t`.
 */
template <typename PointRange>
Coord2D project_point_to_polygon_perimeter(const Coord2D &coord,
                                           const PointRange &vertices) {
  assert(2 < vertices.size());
  Coord2D closest = vertices[0];
  space_t closest_d2 = std::numeric_limits<space_t>::max();
  space_t first_d2 = distance2(coord, vertices[0]);
  for (std::size_t first = 0; first < vertices.size(); ++first) {
    const std::size_t second = (first + 1) % vertices.size();
    const space_t second_d2 = distance2(coord, vertices[second]);
    const bool second_is_base = std::isless(second_d2, first_d2) ||
                                (second_d2 == first_d2 && second < first);
    const Coord2D projected = projection_coord<Coord2D, true>(
        coord, vertices[second_is_base ? second : first],
        vertices[second_is_base ? first : second]);
    const space_t d2 = distance2(coord, projected);
    if (std::isless(d2, closest_d2)) {
      closest_d2 = d2;
      closest = projected;
    }
    first_d2 = second_d2;
  }

  return closest;
}

/**
 * Whether a point lies in a convex polygon, on its edges included.
 *
 * The vertices are in perimeter order of either orientation. A point is
 * inside when it lies on the inner side of every edge; which side is inner
 * depends on the orientation, so the edge tests are taken relative to the sign
 * of the polygon's signed area (shoelace sum from the first vertex). A
 * clockwise polygon then gives the same answer as its counterclockwise
 * reversal, instead of reporting every interior point as outside.
 *
 * @tparam PointRange bidirectional range of `Coord2D`
 * @param point the point to test
 * @param vertices the polygon vertices in perimeter order
 * @return `true` if the point is inside or on an edge
 * @pre The point and the vertices are finite. A NaN coordinate makes every
 * edge test false (`std::isless`), so the point is reported as inside. The
 * callers pass only finite points: tile vertices and mask parameters are
 * checked when they are built, node positions generated in a tile are
 * combinations of its finite vertices, and inserted positions pass the
 * bounding-box test, which rejects non-finite coordinates, before any tile
 * test. Only sums of finite values that overflow (coordinates near 1e308)
 * could still reach it as infinities.
 *
 * @par References
 * P. Bourke, Polygons and meshes: "Determining if a point lies on the
 * interior of a polygon" (1987), solution 3 (2D): a point is inside a convex
 * polygon if it is on the same side of every edge; "Calculating the area and
 * centroid of a polygon" (1988): the sign of the area gives the vertex order.
 * https://paulbourke.net/geometry/polygonmesh/ (readable, not openly
 * licensed)
 */
template <typename PointRange>
bool point_in_convex_polygon(const Coord2D &point, const PointRange &vertices) {
  const auto first = std::begin(vertices);
  space_t area2 = 0;
  for (auto it = std::next(first); std::next(it) != std::end(vertices); ++it)
    area2 += orientation(*first, *it, *std::next(it));
  const space_t sign = std::copysign(1., area2);

  auto prev = std::prev(std::end(vertices));
  for (auto it = first; it != std::end(vertices); prev = it++)
    if (std::isless(sign * orientation(*prev, *it, point), 0))
      return false;
  return true;
}

/**
 * Squared distance from a point to a right prism.
 *
 * The prism is the convex polygon of the face (vertices in perimeter order,
 * either orientation) times the interval `[bottom, top]` along the axis. The
 * point is given in the prism frame: x, y in the face plane, z along the axis.
 * The result is the squared distance to the face polygon plus the squared
 * distance of the axial coordinate to the interval; the first term is 0 for a
 * point whose projection lies in the polygon.
 *
 * @tparam PointRange bidirectional range of `Coord2D`
 * @param point the point in the prism frame
 * @param face_vertices the face polygon vertices in perimeter order
 * @param bottom lower end of the axial interval
 * @param top upper end of the axial interval
 * @return the squared distance, 0 inside the prism
 */
template <typename PointRange>
inline space_t prism_distance2(const Coord3D &point,
                               const PointRange &face_vertices,
                               const space_t bottom, const space_t top) {
  const space_t axial_gap =
      fmax_inline(fmax_inline(bottom - point.z_, point.z_ - top), 0);

  const Coord2D point2d = construct_coord_2D(point.x_, point.y_);
  return point_in_convex_polygon(point2d, face_vertices)
             ? axial_gap * axial_gap
             : distance2(point2d, project_point_to_polygon_perimeter(
                                      point2d, face_vertices)) +
                   axial_gap * axial_gap;
}

/**
 * Support point of the convex hull of a set of points.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam PointRange range of `CoordT`
 * @param points the points
 * @param direction the direction to maximize the dot product along
 * @return the point farthest along `direction` (the first one on ties)
 * @pre `points` is not empty (asserted).
 * @see convex_sets_intersect
 */
template <Coordinate CoordT, typename PointRange>
inline CoordT farthest_point(const PointRange &points,
                             const CoordT &direction) {
  assert(std::begin(points) != std::end(points));
  auto best = std::begin(points);
  space_t best_dot = vector_dot(*best, direction);
  for (auto it = std::next(best); it != std::end(points); ++it) {
    const space_t dot = vector_dot(*it, direction);
    if (best_dot < dot) {
      best_dot = dot;
      best = it;
    }
  }
  return *best;
}

/**
 * Closest point to the origin of the hull of a two-vertex simplex (segment).
 *
 * It reduces the simplex to the vertex whose region holds the point: if the
 * origin projects before the first vertex or beyond the second one, the
 * simplex keeps that single vertex. Otherwise the point is interior to the
 * segment, which is the feature holding it, and the simplex is left as is. A
 * degenerate segment (duplicate vertices) never divides by zero: it is
 * reduced to one vertex.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] simplex the segment, two vertices (`size_` 2)
 * @return the closest point of the segment to the origin
 * @see convex_sets_intersect
 */
template <Coordinate CoordT>
inline CoordT closest_point_on_segment_to_origin(Simplex<CoordT> &simplex) {
  // Every result is taken before assign() overwrites the vertices
  const CoordT ab = simplex.points_[1] - simplex.points_[0];
  // Projection of the origin on the segment line, scaled by |ab|^2
  const space_t t = -vector_dot(simplex.points_[0], ab);
  if (!(0 < t)) {
    simplex.assign(simplex.points_[0]);
    return simplex.points_[0];
  }
  const space_t length2 = vector_norm2(ab);
  if (!(t < length2)) {
    simplex.assign(simplex.points_[1]);
    return simplex.points_[0];
  }
  // Interior: the segment is the feature holding the point, so the simplex
  // keeps both vertices
  return projection_coord<CoordT, false>(CoordT(), simplex.points_[0],
                                         simplex.points_[1]);
}

/**
 * Closest point to the origin of the hull of a three-vertex simplex
 * (triangle).
 *
 * The Voronoi (feature) regions of the triangle are classified with dot
 * products only, so the function holds in any dimension. In a vertex region
 * the simplex is reduced to that vertex, in an edge region to the two edge
 * vertices, and in the face region it is left as is. In 2D the face region
 * holds the origin; in 3D the result is its projection on the plane of the
 * triangle, taken along the plane normal, which keeps its direction near
 * touching (as `projection_coord` does for edges). A degenerate edge (zero
 * length) claims no region, and a degenerate (flat) triangle counts as holding
 * the origin.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] simplex the triangle, three vertices (`size_` 3)
 * @return the closest point of the triangle to the origin
 * @par References
 * The closest point of a triangle to a point is derived in D. Eberly,
 * Distance Between Point and Triangle in 3D, Geometric Tools, 2020, by a
 * region analysis of the triangle's parameter plane (CC BY 4.0):
 * https://www.geometrictools.com/Documentation/DistancePoint3Triangle3.pdf
 * @see convex_sets_intersect
 */
template <Coordinate CoordT>
CoordT closest_point_on_triangle_to_origin(Simplex<CoordT> &simplex) {
  // Every result is taken before assign() overwrites the vertices
  const CoordT ab = simplex.points_[1] - simplex.points_[0];
  const CoordT ac = simplex.points_[2] - simplex.points_[0];

  const space_t d1 = -vector_dot(ab, simplex.points_[0]);
  const space_t d2 = -vector_dot(ac, simplex.points_[0]);
  if (d1 <= 0 && d2 <= 0) {
    simplex.assign(simplex.points_[0]);
    return simplex.points_[0];
  }

  const space_t d3 = -vector_dot(ab, simplex.points_[1]);
  const space_t d4 = -vector_dot(ac, simplex.points_[1]);
  if (0 <= d3 && d4 <= d3) {
    simplex.assign(simplex.points_[1]);
    return simplex.points_[0];
  }

  const space_t vc = d1 * d4 - d3 * d2;
  // Edge regions; a degenerate edge (zero length) claims none
  if (vc <= 0 && 0 <= d1 && d3 <= 0 && 0 < d1 - d3) {
    const CoordT point = projection_coord<CoordT, false>(
        CoordT(), simplex.points_[0], simplex.points_[1]);
    simplex.assign(simplex.points_[0], simplex.points_[1]);
    return point;
  }

  const space_t d5 = -vector_dot(ab, simplex.points_[2]);
  const space_t d6 = -vector_dot(ac, simplex.points_[2]);
  if (0 <= d6 && d5 <= d6) {
    simplex.assign(simplex.points_[2]);
    return simplex.points_[0];
  }

  const space_t vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && 0 <= d2 && d6 <= 0 && 0 < d2 - d6) {
    const CoordT point = projection_coord<CoordT, false>(
        CoordT(), simplex.points_[0], simplex.points_[2]);
    simplex.assign(simplex.points_[0], simplex.points_[2]);
    return point;
  }

  const space_t va = d3 * d6 - d5 * d4;
  const space_t to_c = d4 - d3;
  const space_t from_c = d5 - d6;
  if (va <= 0 && 0 <= to_c && 0 <= from_c && 0 < to_c + from_c) {
    const CoordT point = projection_coord<CoordT, false>(
        CoordT(), simplex.points_[1], simplex.points_[2]);
    simplex.assign(simplex.points_[1], simplex.points_[2]);
    return point;
  }

  // Face region; a degenerate (flat) triangle counts as holding the origin.
  // In 3D the point is taken along the plane normal, which keeps its
  // direction near touching (as projection_coord does for edges).
  const space_t area = va + vb + vc;
  if (!(0 < area))
    return CoordT();
  if constexpr (CoordT::D == 3) {
    const CoordT normal = vector_cross(ab, ac);
    const space_t normal2 = vector_norm2(normal);
    return 0 < normal2
               ? normal * (vector_dot(simplex.points_[0], normal) / normal2)
               : CoordT();
  } else {
    return simplex.points_[0] + ab * (vb / area) + ac * (vc / area);
  }
}

/**
 * Closest point to the origin of the hull of a four-vertex simplex
 * (tetrahedron).
 *
 * Only faces with the origin strictly beyond them (on the side opposite to the
 * fourth vertex) can hold the closest point; the closest of their
 * `closest_point_on_triangle_to_origin` results is returned and the simplex is
 * reduced to that feature. The simplex keeps its four vertices when the
 * tetrahedron holds the origin, also when it is flat or not comparable, and
 * then the result is the origin.
 *
 * @param[in,out] simplex the tetrahedron, four vertices (`size_` 4)
 * @return the closest point of the tetrahedron to the origin
 * @see closest_point_on_triangle_to_origin
 * @see convex_sets_intersect
 */
Coord3D closest_point_on_tetrahedron_to_origin(Simplex<Coord3D> &simplex);

/**
 * Closest point to the origin of the hull of a simplex.
 *
 * It dispatches on the vertex count and reduces the simplex to the vertices of
 * the feature holding the point. The simplex keeps `D + 1` vertices only when
 * its hull holds the origin (or it is degenerate and may hold it).
 * Degenerate features (duplicate or collinear vertices) never divide by zero;
 * they may keep a larger feature than needed.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] simplex the simplex, one to `D + 1` vertices
 * @return the closest point of the hull to the origin
 * @pre The simplex has between 1 and `D + 1` vertices (asserted).
 * @see closest_point_on_segment_to_origin
 * @see closest_point_on_triangle_to_origin
 * @see closest_point_on_tetrahedron_to_origin
 * @see convex_sets_intersect
 */
template <Coordinate CoordT>
inline CoordT closest_point_on_simplex_to_origin(Simplex<CoordT> &simplex) {
  switch (simplex.size_) {
  case 1:
    return simplex.points_[0];
  case 2:
    return closest_point_on_segment_to_origin(simplex);
  case 3:
    return closest_point_on_triangle_to_origin(simplex);
  case 4:
    if constexpr (CoordT::D == 3) {
      return closest_point_on_tetrahedron_to_origin(simplex);
    } else {
      assert(false && "A 2D simplex has at most three vertices");
      return CoordT();
    }
  default:
    assert(false && "A simplex has at most D + 1 vertices");
    return CoordT();
  }
}

/**
 * Support point of an axis-aligned ellipse (ellipsoid in 3D) at the origin.
 *
 * It is `semi_axes2 q / sqrt(sum(semi_axes2 q^2))`, the unit-sphere support
 * under the affine map.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param semi_axes2 squared semi-axes along x, y(, z)
 * @param direction the direction to maximize the dot product along
 * @return the support point; the center (origin) for a zero direction
 * @see convex_sets_intersect
 */
template <Coordinate CoordT>
inline CoordT ellipsoid_support(const CoordT &semi_axes2,
                                const CoordT &direction) {
  const space_t norm = std::sqrt((semi_axes2 * direction * direction).sum());
  if (!(0 < norm))
    return CoordT();
  return semi_axes2 * direction / norm;
}

/**
 * Whether a displacement from the center lies in an axis-aligned ellipse
 * (2D overload; the 3D ellipsoid follows).
 *
 * With `a`, `b` the semi-axes, a displacement `(X, Y)` in the ellipse's frame
 * is in it when `X^2 / a^2 + Y^2 / b^2 <= 1`. A displacement from the center
 * of a rotated ellipse is first mapped into its frame with
 * `inverse_rotate_displacement`. A coordinate within `almost_zero` is treated
 * separately, so only the other axis is tested; the general case is the
 * default of the switch on the zero pattern. Comparisons use `leq_test` with a
 * floor of 0 (relative tolerance only).
 *
 * @param displacement the displacement in the ellipse's frame
 * @param semi_axes squared semi-axes along x and y (`a^2`, `b^2`)
 * @return `true` if the displacement is inside or on the ellipse
 * @see displacement_in_ellipsoid(const Coord3D &, const Coord3D &)
 */
inline bool displacement_in_ellipsoid(const Coord2D &displacement,
                                      const Coord2D &semi_axes) {
  switch ((almost_zero(displacement.x_) << 0) +
          (almost_zero(displacement.y_) << 1)) {
  case 3:
    return true;

  case 1:
    return leq_test<0.>(displacement.y_ * displacement.y_, semi_axes.y_);

  case 2:
    return leq_test<0.>(displacement.x_ * displacement.x_, semi_axes.x_);

  default:
    return leq_test<0.>(semi_axes.y_ * displacement.x_ * displacement.x_ +
                            semi_axes.x_ * displacement.y_ * displacement.y_,
                        semi_axes.product());
  }
}

/**
 * 3D overload of `displacement_in_ellipsoid`: whether a displacement lies in
 * an axis-aligned ellipsoid.
 *
 * The displacement is in the ellipsoid's frame and is in it when
 * `X^2 / a^2 + Y^2 / b^2 + Z^2 / c^2 <= 1`, with the squared semi-axes given.
 * Coordinates within `almost_zero` are treated separately (the switch bits are
 * x, y, z): two of them reduce the test to one axis, one of them to the
 * ellipse of the other two axes, and all three accept. The general case is the
 * default of the switch.
 *
 * @param displacement the displacement in the ellipsoid's frame
 * @param semi_axes squared semi-axes along x, y and z
 * @return `true` if the displacement is inside or on the ellipsoid
 * @see displacement_in_ellipsoid(const Coord2D &, const Coord2D &)
 */
inline bool displacement_in_ellipsoid(const Coord3D &displacement,
                                      const Coord3D &semi_axes) {
  switch ((almost_zero(displacement.x_) << 0) +
          (almost_zero(displacement.y_) << 1) +
          (almost_zero(displacement.z_) << 2)) {
  case 7:
    return true;

  case 1:
    return leq_test<0.>(semi_axes.z_ * displacement.y_ * displacement.y_ +
                            semi_axes.y_ * displacement.z_ * displacement.z_,
                        semi_axes.y_ * semi_axes.z_);

  case 2:
    return leq_test<0.>(semi_axes.z_ * displacement.x_ * displacement.x_ +
                            semi_axes.x_ * displacement.z_ * displacement.z_,
                        semi_axes.x_ * semi_axes.z_);

  case 4:
    return leq_test<0.>(semi_axes.y_ * displacement.x_ * displacement.x_ +
                            semi_axes.x_ * displacement.y_ * displacement.y_,
                        semi_axes.x_ * semi_axes.y_);

  case 3:
    return leq_test<0.>(displacement.z_ * displacement.z_, semi_axes.z_);

  case 5:
    return leq_test<0.>(displacement.y_ * displacement.y_, semi_axes.y_);

  case 6:
    return leq_test<0.>(displacement.x_ * displacement.x_, semi_axes.x_);

  default:
    return leq_test<0.>(
        semi_axes.y_ * semi_axes.z_ * displacement.x_ * displacement.x_ +
            semi_axes.x_ * semi_axes.z_ * displacement.y_ * displacement.y_ +
            semi_axes.x_ * semi_axes.y_ * displacement.z_ * displacement.z_,
        semi_axes.product());
  }
}
} // namespace sapi

#endif
