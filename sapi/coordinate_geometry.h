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

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <iterator>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "coordinates.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
// 3D rotation R by its rows: a view of three Coord3D, such as the array
// create_rotation_3D returns or rows stored in helper vectors. A view: keep the
// array it refers to alive (hold create_rotation_3D's result, not a view of it)
using Rotation3D = std::span<const Coord3D, 3>;

// Cells: the parallelotope (parallelogram, parallelepiped) or simplex
// (triangle, tetrahedron) spanned by D edge vectors from a corner, given as a
// span over D consecutive vectors (e.g. of helper_vectors_)
template <Coordinate CoordT>
using CellEdges = std::span<const CoordT, CoordT::D>;

template <Coordinate CoordT>
inline space_t vector_dot(const CoordT &coordA, const CoordT &coordB) {
  return (coordA * coordB).sum();
}

inline Coord2D vector_cross(const Coord2D &coordA, const Coord2D &coordB) {
  return construct_coord_2D(coordA.x_ * coordB.y_, -(coordA.y_ * coordB.x_));
}

inline Coord3D vector_cross(const Coord3D &coordA, const Coord3D &coordB) {
  return construct_coord_3D(
      vector_cross(construct_coord_2D(coordA.y_, coordB.y_),
                   construct_coord_2D(coordA.z_, coordB.z_))
          .sum(),
      -vector_cross(construct_coord_2D(coordA.x_, coordB.x_),
                    construct_coord_2D(coordA.z_, coordB.z_))
           .sum(),
      vector_cross(construct_coord_2D(coordA.x_, coordB.x_),
                   construct_coord_2D(coordA.y_, coordB.y_))
          .sum());
}

// Scalar 2D cross product (z component of the 3D cross product),
// uncompensated: it rounds by a few ulps of the products, not of the result,
// which the tests using it cover (cell_tolerance in the cell tests, the edge
// order of the Minkowski difference in tiles_within_range_2D). Kahan's
// compensated form keeps the relative error within 2u (Jeannerod, Louvet,
// Muller, Further analysis of Kahan's algorithm for the accurate computation of
// 2x2 determinants, Math. Comp. 82(284):2245-2264, 2013,
// https://doi.org/10.1090/S0025-5718-2013-02679-8), but it changed no
// connection and made triangular masks 2-3% slower, and rotated ellipses too
// through rotate_displacement (measured 2026-11-27).
inline space_t cross_2D(const Coord2D &coordA, const Coord2D &coordB) {
  return vector_cross(coordA, coordB).sum();
}

// Twice the signed area of the triangle p, q, r: positive if counterclockwise
inline space_t orientation(const Coord2D &p, const Coord2D &q,
                           const Coord2D &r) {
  return cross_2D(q - p, r - p);
}

template <Coordinate CoordT> inline space_t vector_norm(const CoordT &coord) {
  return std::sqrt(vector_norm2(coord));
}

template <Coordinate CoordT>
inline CoordT normalize_vector(const CoordT &coord) {
  return coord.is_null() ? CoordT() : coord / vector_norm(coord);
}

template <Coordinate CoordT>
inline space_t distance2(const CoordT &coordA, const CoordT &coordB) {
  return vector_norm2(coordA - coordB);
}

template <Coordinate CoordT>
inline space_t distance(const CoordT &coordA, const CoordT &coordB) {
  return std::sqrt(distance2(coordA, coordB));
}

template <Coordinate CoordT>
inline CoordT midpoint(const CoordT &coordA, const CoordT &coordB) {
  return (coordA + coordB) / 2;
}

// Closest point to A on the line BC or, when clamped, on the segment BC (B
// when A projects before B, C after C). A minus its offset orthogonal to BC:
// along the normal of BC in 2D, BC x (BA x BC) / |BC|^2 in 3D, rather than
// BA - BC (BA . BC) / |BC|^2, which cancels when A is almost on the line. Near
// touching the offset then keeps its direction (it carries the rounding of BC
// only), which GJK's separating-plane test needs. A zero BC gives B.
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

// (cos, sin) of an angle in degrees, exact (0 and +-1) for the multiples of
// 90 degrees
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

inline Coord2D rotate_displacement(const Coord2D &displacement,
                                   const Coord2D &angular_coord) {
  // With X = x * cos @ + y * sin @
  // and  Y = -x * sin @ + y * cos @
  return construct_coord_2D((angular_coord * displacement).sum(),
                            cross_2D(angular_coord, displacement));
}

// Inverse of the 2D rotate_displacement (the rotation by the opposite angle)
inline Coord2D inverse_rotate_displacement(const Coord2D &displacement,
                                           const Coord2D &angular_coord) {
  return rotate_displacement(
      displacement, construct_coord_2D(angular_coord.x_, -angular_coord.y_));
}

// Scalar triple product a . (b x c): the signed volume of the parallelepiped
// spanned by a, b, c (the 3x3 determinant with rows a, b, c)
inline space_t triple_product(const Coord3D &a, const Coord3D &b,
                              const Coord3D &c) {
  return vector_dot(a, vector_cross(b, c));
}

// Rotation R = Rz(alpha) Ry(beta) Rx(gamma), intrinsic z-y'-x'' angles in
// degrees, by rows. Exact multiples of 90 degrees give exact entries (0 and
// +-1).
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

// R^T d, the 3D counterpart of the 2D rotate_displacement: for a rotation
// about z alone it matches the 2D result with create_angular_offset(alpha) in
// x and y (up to rounding, exactly for multiples of 90 degrees) and keeps z.
// Like the 2D tiles and grids, a body placed with it turns clockwise.
inline Coord3D rotate_displacement(const Coord3D &displacement,
                                   const Rotation3D rotation) {
  return rotation[0] * displacement.x_ + rotation[1] * displacement.y_ +
         rotation[2] * displacement.z_;
}

// R d, the inverse of rotate_displacement
inline Coord3D inverse_rotate_displacement(const Coord3D &displacement,
                                           const Rotation3D rotation) {
  return construct_coord_3D(vector_dot(rotation[0], displacement),
                            vector_dot(rotation[1], displacement),
                            vector_dot(rotation[2], displacement));
}

// Whether BA = s BC + t BD has 0 <= s, t <= 1 (and s + t <= 1 for a
// triangle), by Cramer's rule with the precomputed determinant
// det_BCD = BC x BD, without division: the numerators n_s, n_t, signed like
// det, are compared with 0 and |det| directly. Closed within tolerance
// (cell_tolerance), so points on the edges are in at every scale and a point
// on an edge shared by two cells is in both. The 3D overload below takes three
// numerators from scalar triple products. Called with a cell's edges (tile
// and mask helper vectors), cell_determinant and cell_tolerance.
template <bool triangular_comparison>
inline bool algebraic_projection_comparison(const Coord2D &vectorBA,
                                            const Coord2D &vectorBC,
                                            const Coord2D &vectorBD,
                                            const space_t det_BCD,
                                            const space_t tolerance) {
  const space_t sign = std::copysign(1., det_BCD);
  const space_t numerator_s = sign * cross_2D(vectorBA, vectorBD);
  const space_t numerator_t = sign * cross_2D(vectorBC, vectorBA);
  const space_t reach = std::fabs(det_BCD) + tolerance;
  return std::islessequal(-tolerance, numerator_s) &&
         std::islessequal(-tolerance, numerator_t) &&
         (triangular_comparison
              ? std::islessequal(numerator_s + numerator_t, reach)
              : std::islessequal(numerator_s, reach) &&
                    std::islessequal(numerator_t, reach));
}

// Whether BA = s BC + t BD + u BE has 0 <= s, t, u <= 1 (the parallelepiped
// spanned by BC, BD, BE from B) and, for a tetrahedron, s + t + u <= 1 (the
// tetrahedron B, C, D, E), or, for a triangular prism, s + t <= 1 (the
// triangle B, C, D moved along BE). Closed within tolerance, like the 2D
// overload.
template <bool tetrahedral_comparison, bool prism_comparison = false>
inline bool algebraic_projection_comparison(
    const Coord3D &vectorBA, const Coord3D &vectorBC, const Coord3D &vectorBD,
    const Coord3D &vectorBE, const space_t det_BCDE, const space_t tolerance) {
  static_assert(!(tetrahedral_comparison && prism_comparison),
                "a cell is a tetrahedron or a triangular prism, not both");
  const space_t sign = std::copysign(1., det_BCDE);
  const Coord3D numerators =
      construct_coord_3D(triple_product(vectorBA, vectorBD, vectorBE),
                         triple_product(vectorBC, vectorBA, vectorBE),
                         triple_product(vectorBC, vectorBD, vectorBA)) *
      sign;
  const space_t reach = std::fabs(det_BCDE) + tolerance;
  return std::islessequal(-tolerance, numerators.x_) &&
         std::islessequal(-tolerance, numerators.y_) &&
         std::islessequal(-tolerance, numerators.z_) &&
         (tetrahedral_comparison ? std::islessequal(numerators.sum(), reach)
          : prism_comparison
              ? std::islessequal(numerators.x_ + numerators.y_, reach) &&
                    std::islessequal(numerators.z_, reach)
              : std::islessequal(numerators.x_, reach) &&
                    std::islessequal(numerators.y_, reach) &&
                    std::islessequal(numerators.z_, reach));
}

// Signed volume of the parallelotope spanned by the edges: cross_2D in 2D,
// triple_product in 3D
template <Coordinate CoordT>
inline space_t cell_determinant(const CellEdges<CoordT> edges) {
  if constexpr (CoordT::D == 2)
    return cross_2D(edges[0], edges[1]);
  else
    return triple_product(edges[0], edges[1], edges[2]);
}

// Whether the cell spanned by the edges, with determinant det, is flat: the
// sign of det is not reliable (det, relative to the product of the edge
// lengths, the sine of the angle between the edges in 2D, is within the
// rounding of their products, EDGE_PRODUCT_REL_TOL). Thin cells above this
// bound are valid: the cell test's boundary does not drift with the angle.
template <Coordinate CoordT>
inline bool flat_cell(const space_t det, const CellEdges<CoordT> edges) {
  space_t lengths2 = 1;
  for (const auto &edge : edges)
    lengths2 *= vector_norm2(edge);
  return std::islessequal(det * det, EDGE_PRODUCT_REL_TOL *
                                         EDGE_PRODUCT_REL_TOL * lengths2);
}

// Tolerance of the cell test (algebraic_projection_comparison) of the cell
// spanned by the edges from the corner. Its numerators and determinant are
// products of D edge vectors, whose rounding is a few ulps of the sum of the
// absolute values of their terms (Shewchuk, Adaptive precision floating-point
// arithmetic and fast robust geometric predicates, Discrete Comput. Geom.
// 18(3):305-363, 1997, https://doi.org/10.1007/PL00009321), so it scales with
// the edge lengths, not with the determinant: an absolute or det-relative
// tolerance loses points on the faces of large, small or thin cells. The
// displacement from the corner is the difference of rounded coordinates, which
// adds the corner's distance from the origin. Hence a few ulps of
// (L + |corner|) L^(D-1), L the longest edge: the same boundary decisions at
// every scale, and a point on a face shared by two cells is in both. The few
// ulps by which each numerator rounds stay far below it, also when the simplex
// test adds them up.
template <Coordinate CoordT>
space_t cell_tolerance(const CellEdges<CoordT> edges, const CoordT &corner) {
  space_t max_length2 = 0;
  for (const auto &edge : edges)
    max_length2 = fmax_inline(max_length2, vector_norm2(edge));
  const space_t tolerance =
      edge_product_tolerance(max_length2, vector_norm2(corner));
  if constexpr (CoordT::D == 2)
    return tolerance;
  else
    return tolerance * std::sqrt(max_length2);
}

// Barycentric weights (w0, w1, w2) of a uniform point in a triangle from two
// uniform draws m0, m1 in [0, 1]: draws with m0 + m1 > 1 fold back into the
// triangle
inline std::array<space_t, 3> triangle_sample_weights(space_t m0, space_t m1) {
  const bool adjust = std::isless(1., m0 + m1);
  m0 = adjust * fmax_inline(fmin_inline(1., 1. - m0), 0.) + !adjust * m0;
  m1 = adjust * fmax_inline(fmin_inline(1., 1. - m1), 0.) + !adjust * m1;
  return {m0, m1, fmax_inline(fmin_inline(1., 1. - m0 - m1), 0.)};
}

// Center of the circle through a, b, c in their plane (any dimension), from
// the Gram system of the edges u = b - a and v = c - a (relative to a, so it
// does not lose precision far from the origin). Not finite for collinear
// points.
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

// Center of the sphere through a, b, c, d: with u, v, w the edges from a,
//   a + (|u|^2 v x w + |v|^2 w x u + |w|^2 u x v) / (2 u . (v x w)).
// Not finite for coplanar points.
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

// The vertices ABC with AB the base (the hypotenuse of a right triangle, the
// base of an isosceles one, else the largest edge); lengths count as equal
// within the rounding of edge products (edge_product_tolerance)
template <Coordinate CoordT>
std::array<CoordT, 3>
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

  // Due to commutative comparison equal lengths == 2 implies equal lengths == 3
  const bool all_lengths_equal = equal_lengths == 2;
  equal_lengths += all_lengths_equal;

  // A triangle either starts as a right triangle from a square
  // i.e. isosceles right triangle or an equilateral triangle.
  // When spliting an isosceles right triangle, symmetry is preserved
  // and resulting triangles are isosceles right triangles too.
  // When splitting an equilateral triangle resulting triangles
  // are two right triangles with no equal lengths.
  // For right triangles with no equal lengths we return
  // the hypotenuse vertices and apex vertex in that order.
  // For an equilateral triangle any combination is fine.
  // For an isosceles triangle (right or not) we return the base vertices
  // and apex vertex in that order.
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

  return {coord_in[A_vix], coord_in[B_vix], coord_in[C_vix]};
}

template <Coordinate CoordT>
inline void update_min(CoordT &min, const CoordT &value) {
  min.x_ = std::isless(value.x_, min.x_) ? value.x_ : min.x_;
  min.y_ = std::isless(value.y_, min.y_) ? value.y_ : min.y_;

  if constexpr (std::is_same_v<std::remove_cvref_t<CoordT>, Coord3D>)
    min.z_ = std::isless(value.z_, min.z_) ? value.z_ : min.z_;
}

template <Coordinate CoordT>
inline void update_max(CoordT &max, const CoordT &value) {
  max.x_ = std::isless(max.x_, value.x_) ? value.x_ : max.x_;
  max.y_ = std::isless(max.y_, value.y_) ? value.y_ : max.y_;

  if constexpr (std::is_same_v<std::remove_cvref_t<CoordT>, Coord3D>)
    max.z_ = std::isless(max.z_, value.z_) ? value.z_ : max.z_;
}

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

// Largest squared distance from the point to the points. The point of a convex
// polytope farthest from any point is a vertex, so over the vertices it is the
// polytope's.
template <Coordinate CoordT, typename PointRange>
inline space_t max_distance2(const PointRange &points, const CoordT &point) {
  space_t max_d2 = 0.;
  for (const auto &p : points)
    max_d2 = fmax_inline(max_d2, distance2(p, point));
  return max_d2;
}

// Largest squared norm of the differences b - a - offset: over the vertices of
// two convex polytopes A and B, that of the convex set B - A - offset
template <Coordinate CoordT, typename PointRange>
inline space_t max_difference_norm2(const PointRange &a, const PointRange &b,
                                    const CoordT &offset) {
  space_t max_d2 = 0.;
  for (const auto &p : a)
    max_d2 = fmax_inline(max_d2, max_distance2(b, p + offset));
  return max_d2;
}

// Smallest ball (disk in 2D) holding at most D + 1 points: the smallest of the
// balls through 1 to D + 1 of them (each with those points on its boundary)
// that holds the others within leq_test. The smallest enclosing ball is unique
// and determined by at most D + 1 boundary points (Welzl, Smallest enclosing
// disks (balls and ellipsoids), LNCS 555:359-370, 1991,
// https://doi.org/10.1007/BFb0038202), so trying every subset finds it. For a
// triangle it is centered at the midpoint of the longest edge when the
// triangle is obtuse or right, at the circumcenter otherwise: its center
// always lies on the triangle, unlike the circumcenter of an obtuse one.
// Degenerate subsets (collinear, coplanar) give no finite center and are
// skipped; a smaller subset covers them. The candidates are compared relative
// to the first point: far from the origin, the rounding of absolute
// coordinates would otherwise exceed leq_test's tolerance and reject every
// candidate. The radius is the largest distance to the chosen center, so every
// point lies in the ball as computed.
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

// Closest point to coord on the perimeter of a convex polygon, the vertices in
// perimeter order: every edge is projected and the closest result is kept.
// Each edge is projected from its nearer endpoint (the lower index on ties); a
// vertex within almost_zero is returned as is. Any random-access range of
// Coord2D (tile vertices, test polygons).
template <typename PointRange>
Coord2D project_point_to_polygon_perimeter(const Coord2D &coord,
                                           const PointRange &vertices) {
  assert(2 < vertices.size());
  for (const auto &vertex : vertices)
    if (almost_zero(distance2(coord, vertex)))
      return vertex;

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

// Whether a point lies in a convex polygon (on its edges included), the
// vertices in perimeter order of either orientation. A point is inside when it
// lies on the inner side of every edge; which side is inner depends on the
// orientation, so the edge tests are taken relative to the sign of the
// polygon's signed area (shoelace sum from the first vertex). A clockwise
// polygon then gives the same answer as its counterclockwise reversal,
// instead of reporting every interior point as outside.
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

// Squared distance from a point to a right prism, the convex polygon of the
// face (vertices in perimeter order, either orientation) times the interval
// [bottom, top] along the axis, from the point in the prism frame (x, y in the
// face plane, z along the axis): the squared distance to the face polygon plus
// the squared distance of the axial coordinate to the interval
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

// Point of points farthest along direction (the first one on ties): the support
// point of their convex hull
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

// Closest points to the origin of the simplex hull. Each reduces the simplex
// to the vertices of the feature holding that point. Degenerate features
// (duplicate or collinear vertices) never divide by zero; they may keep a
// larger feature than needed.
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
  // Interior: the callers classify the endpoint regions, since GJK reduces
  // the simplex to the feature holding the point
  return projection_coord<CoordT, false>(CoordT(), simplex.points_[0],
                                         simplex.points_[1]);
}

// Voronoi (feature) regions of the triangle with only dot products, so it
// holds in any dimension. In 2D the face region holds the origin; in 3D the
// result is its projection on the plane:
//   C. Ericson, Real-Time Collision Detection, Morgan Kaufmann, 2005,
//   section 5.1.5 "Closest Point on Triangle to Point".
//   https://doi.org/10.1201/b14581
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

// Keeps the full tetrahedron when it holds the origin (also when it is flat),
// otherwise the face feature closest to the origin (Ericson 2005, above,
// section 5.1.6 "Closest Point on Tetrahedron to Point")
Coord3D closest_point_on_tetrahedron_to_origin(Simplex<Coord3D> &simplex);

// Closest point to the origin of the simplex hull, reducing the simplex to
// the vertices of the feature holding it. The simplex keeps D + 1 vertices
// only when its hull holds the origin (or it is degenerate and may hold it).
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

// Support point of the axis-aligned ellipse (ellipsoid in 3D) centered at
// the origin with squared semi-axes semi_axes2, along direction:
// semi_axes2 q / sqrt(sum(semi_axes2 q^2)) (the unit-sphere support under the
// affine map); the center for a zero direction
template <Coordinate CoordT>
inline CoordT ellipsoid_support(const CoordT &semi_axes2,
                                const CoordT &direction) {
  const space_t norm = std::sqrt((semi_axes2 * direction * direction).sum());
  if (!(0 < norm))
    return CoordT();
  return semi_axes2 * direction / norm;
}

// The 2D overload (an ellipse; the 3D ellipsoid follows).
// Given ellipse with h, k center, a semi major, b semi minor, @ rotation
// If x, y point is in ellipse then
// X^2 / a^2 + Y^2 / b^2 <= 1
// With X = ( x - h ) * cos @ + ( y - k ) * sin @
// and  Y = - ( x - h ) * sin @ + ( y - k ) * cos @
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
