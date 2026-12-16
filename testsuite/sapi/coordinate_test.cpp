/*
 *  coordinate_test.cpp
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

// 2D coordinate primitives on the unit square and a few more points: sums,
// differences, scaling, dot product, squared norm and distance, distance,
// midpoint, projection, circumscribed center, the circumscribed radius
// containment test and rotation of displacements. The vertex order of
// sort_triangular_vertices for right, isosceles (right, 120 degree and acute
// apex) and equilateral triangles, in every vertex order, far from the origin
// and in a tilted 3D plane. Serial.

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <span>
#include <string>

#include "coordinate_geometry.h"

using namespace sapi;

namespace {
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "coordinate_test: %s\n", what.c_str());
    std::abort();
  }
}

struct TriangleCase {
  const char *name;
  std::array<Coord2D, 3> vertices;
  // Indices of the base vertices (hypotenuse, isosceles base or largest
  // edge); both -1 for the equilateral triangle, where any edge is a base
  std::array<int, 2> base;
};

// The result is a cyclic rotation A, B, C of the vertices with AB the
// expected base; checked for every order of the input vertices
template <Coordinate CoordT>
void check_sorted(const TriangleCase &c, const std::array<CoordT, 3> &points,
                  const char *where) {
  constexpr std::array<std::array<vertidx_t, 3>, 6> orders{
      {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}}};
  const std::string at = std::string(c.name) + " triangle " + where;
  for (const auto &order : orders) {
    const std::array<CoordT, 3> in{points[order[0]], points[order[1]],
                                   points[order[2]]};
    const auto [a, b, sorted_c] =
        sort_triangular_vertices(std::span<const CoordT, 3>(in));
    require(b == (a + 1) % 3 && sorted_c == (b + 1) % 3,
            "not a cyclic rotation: " + at);
    if (c.base[0] < 0)
      continue;
    const int base_a = order[a], base_b = order[b];
    require((base_a == c.base[0] && base_b == c.base[1]) ||
                (base_a == c.base[1] && base_b == c.base[0]),
            "wrong base: " + at);
  }
}

void test_sort_triangular_vertices() {
  const space_t root3 = std::numbers::sqrt3;
  const std::array<TriangleCase, 7> cases{{
      {"3-4-5 right", {{{0, 0}, {4, 0}, {0, 3}}}, {1, 2}},
      // Half of a split equilateral triangle, as the tiles round it
      {"30-60-90 right", {{{0, 0}, {0.5, 0}, {0.5, root3 / 2}}}, {0, 2}},
      {"isosceles right", {{{0, 0}, {1, 0}, {0, 1}}}, {1, 2}},
      {"isosceles 120 degree",
       {{{-root3 / 2, 0}, {root3 / 2, 0}, {0, 0.5}}},
       {0, 1}},
      // Base shorter than the equal sides: still the base
      {"isosceles acute", {{{-0.2, 0}, {0.2, 0}, {0, 3}}}, {0, 1}},
      {"scalene obtuse", {{{0, 0}, {5, 0}, {1, 1.5}}}, {0, 1}},
      {"equilateral", {{{0, 0}, {1, 0}, {0.5, root3 / 2}}}, {-1, -1}},
  }};
  for (const auto &c : cases) {
    check_sorted(c, c.vertices, "at the origin");

    std::array<Coord2D, 3> far;
    for (vertidx_t v = 0; v < 3; ++v)
      far[v] = c.vertices[v] + construct_coord_2D(1234.5, -987.3);
    check_sorted(c, far, "far from the origin");

    // A tilted plane through (3, -2, 5) spanned by orthonormal u and v
    const Coord3D u = construct_coord_3D(2. / 3, 2. / 3, 1. / 3);
    const Coord3D v = construct_coord_3D(-1. / std::numbers::sqrt2,
                                         1. / std::numbers::sqrt2, 0.);
    std::array<Coord3D, 3> tilted;
    for (vertidx_t k = 0; k < 3; ++k)
      tilted[k] = construct_coord_3D(3., -2., 5.) + u * c.vertices[k].x_ +
                  v * c.vertices[k].y_;
    check_sorted(c, tilted, "in a tilted 3D plane");
  }
}
} // namespace

int main() {
  test_sort_triangular_vertices();

  const Coord2D coordA = construct_coord_2D(0, 0);
  const Coord2D coordB = construct_coord_2D(0, 1);
  const Coord2D coordC = construct_coord_2D(1, 0);
  const Coord2D coordD = construct_coord_2D(1, 1);

  Coord2D test;

  test = coordA - coordD;
  assert(test.x_ == -1 && test.y_ == -1);

  test = coordD + coordD;
  assert(test.x_ == 2 && test.y_ == 2);

  test = coordD * 3;
  assert(test.x_ == 3 && test.y_ == 3);

  assert(vector_dot(coordA, coordA) == vector_dot(coordA, coordB));
  assert(vector_dot(coordA, coordB) == vector_dot(coordA, coordC));
  assert(vector_dot(coordA, coordC) == vector_dot(coordA, coordD));
  assert(vector_dot(coordA, coordD) == vector_dot(coordD, coordA));
  assert(vector_dot(coordD, coordA) == vector_dot(coordB, coordC));
  assert(vector_dot(coordB, coordC) == vector_dot(coordC, coordB));
  assert(vector_dot(coordA, coordA) == 0);

  assert(vector_dot(coordB, coordB) == vector_dot(coordC, coordC));
  assert(vector_dot(coordB, coordB) == vector_dot(coordB, coordD));
  assert(vector_dot(coordB, coordB) == vector_dot(coordD, coordB));
  assert(vector_dot(coordC, coordC) == vector_dot(coordC, coordD));
  assert(vector_dot(coordC, coordC) == vector_dot(coordD, coordC));
  assert(vector_dot(coordB, coordB) == 1);

  assert(vector_dot(coordD, coordD) == 2);

  assert(vector_dot(coordA, coordA) == vector_norm2(coordA));
  assert(vector_dot(coordB, coordB) == vector_norm2(coordB));
  assert(vector_dot(coordD, coordD) == vector_norm2(coordD));

  assert(distance2(coordA, coordA) == 0);
  assert(distance2(coordB, coordB) == 0);
  assert(distance2(coordC, coordC) == 0);
  assert(distance2(coordD, coordD) == 0);

  assert(distance2(coordA, coordB) == 1);
  assert(distance2(coordB, coordA) == 1);
  assert(distance2(coordA, coordC) == 1);
  assert(distance2(coordC, coordA) == 1);
  assert(distance2(coordB, coordD) == 1);
  assert(distance2(coordD, coordB) == 1);
  assert(distance2(coordC, coordD) == 1);
  assert(distance2(coordD, coordC) == 1);

  assert(distance2(coordA, coordD) == distance2(coordB, coordC));
  assert(distance2(coordD, coordA) == distance2(coordC, coordB));
  assert(distance2(coordD, coordA) == distance2(coordB, coordC));
  assert(distance2(coordA, coordD) == 2);

  assert(distance(coordA, coordB) == 1);
  assert(distance(coordA, coordD) == space_t(M_SQRT2));

  assert(coordA == construct_coord_2D(0, 0));
  assert(coordB == construct_coord_2D(0, 1));
  assert(coordC == construct_coord_2D(1, 0));
  assert(coordD == construct_coord_2D(1, 1));

  assert(midpoint(coordA, coordA) == construct_coord_2D(0, 0));
  assert(midpoint(coordB, coordB) == construct_coord_2D(0, 1));
  assert(midpoint(coordC, coordC) == construct_coord_2D(1, 0));
  assert(midpoint(coordD, coordD) == construct_coord_2D(1, 1));

  assert(midpoint(coordA, coordB) == construct_coord_2D(0, 0.5));
  assert(midpoint(coordB, coordA) == construct_coord_2D(0, 0.5));
  assert(midpoint(coordA, coordC) == construct_coord_2D(0.5, 0));
  assert(midpoint(coordA, coordC) == construct_coord_2D(0.5, 0));
  assert(midpoint(coordB, coordC) == construct_coord_2D(0.5, 0.5));
  assert(midpoint(coordC, coordB) == construct_coord_2D(0.5, 0.5));
  assert(midpoint(coordA, coordD) == construct_coord_2D(0.5, 0.5));
  assert(midpoint(coordC, coordB) == construct_coord_2D(0.5, 0.5));
  assert(midpoint(coordB, coordD) == construct_coord_2D(0.5, 1));
  assert(midpoint(coordD, coordB) == construct_coord_2D(0.5, 1));
  assert(midpoint(coordC, coordD) == construct_coord_2D(1, 0.5));
  assert(midpoint(coordD, coordC) == construct_coord_2D(1, 0.5));

  const Coord2D coordE = construct_coord_2D(1, 2);
  const Coord2D coordF = construct_coord_2D(2, 1);
  const Coord2D coordG = construct_coord_2D(2, 2);

  auto assert_true = [](auto boolean) { assert(boolean); };
  assert_true(projection_coord<Coord2D, false>(coordE, coordG, coordF) ==
              coordG);
  assert_true(projection_coord<Coord2D, false>(coordE, coordF, coordG) ==
              coordG);

  assert(circumscribed_center(coordE, coordF, coordG) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordG, coordF, coordE) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordF, coordE, coordG) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordE, coordG, coordF) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordE, coordD, coordF) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordE, coordD, coordG) ==
         construct_coord_2D(1.5, 1.5));
  assert(circumscribed_center(coordF, coordD, coordG) ==
         construct_coord_2D(1.5, 1.5));

  const CircumscribedRadius<Coord2D> c_radius =
      construct_circumscribed_radius<Coord2D>(construct_coord_2D(0, 0), 1);
  const space_t len =
      std::sqrt((1. + SP_RELATIVE_TOLERANCE) / (1. - SP_RELATIVE_TOLERANCE));
  assert(c_radius.coord_in_radius(construct_coord_2D(0.5, 0.5)).first);
  assert(!c_radius.coord_in_radius(construct_coord_2D(1, 1)).first);
  assert(c_radius.coord_in_radius(construct_coord_2D(1, 1), 0.5).first);
  assert(c_radius.coord_in_radius(construct_coord_2D(0, 1)).first);
  assert(c_radius.coord_in_radius(construct_coord_2D(0, len)).first);
  assert(!c_radius
              .coord_in_radius(construct_coord_2D(
                  0, len + std::numeric_limits<space_t>::epsilon()))
              .first);

  const Coord2D angular_offset = create_angular_offset(10);
  const Coord2D point = construct_coord_2D(0, 1);
  // From origin 0,0 displacement Coord is equal to point Coord
  const Coord2D rotated_point = rotate_displacement(point, angular_offset);
  assert(almost_equal(vector_norm2(point), vector_norm2(rotated_point)));

  const Coord2D ref_point = construct_coord_2D(2, 2);
  const Coord2D disp_vector = point - ref_point;
  const Coord2D rotated_t_point =
      rotate_displacement(disp_vector, angular_offset);
  assert(
      almost_equal(vector_norm2(rotated_t_point), distance2(point, ref_point)));

  return 0;
}
