/*
 *  geometry3d_test_helpers.h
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

#ifndef GEOMETRY3D_TEST_HELPERS_H
#define GEOMETRY3D_TEST_HELPERS_H

// Independent description of the 3D prism tiles for the tests, in long double
// and without SAPI geometry code: the documented placement (face lengths and
// height as in validate_tile_parameters_3D, the face around the center, the
// bottom face at -h/2, the body turned with R^T for R = Rz(alpha) Ry(beta)
// Rx(gamma)) and the prism as an intersection of half-spaces.
//   Prism                      shape, center, half extents, rotation
//   make_prism(...)            from the Tile constructor's arguments
//   local(p) / world(q)        tile frame <-> world
//   face()                     face polygon in the tile frame (CCW)
//   vertices_world()           bottom face then top face
//   slack(q)                   min over the facets of the signed distance
//                              (positive inside; inside it is the distance
//                              to the surface)
//   distance_to_solid(q)       exact distance to the solid prism
//   distance_to_surface(q)     exact distance to its surface
// and of the 3D masks, from their documented parameters:
//   mask_membership(shape, params, d)  1 inside, -1 outside, 0 in the band
//   mask_extent(shape, params)         largest distance from the anchor

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

#include "coordinates.h"
#include "enum_store.h"
#include "geometry_oracle.h"

namespace geometry3d_test {
using real = long double;

struct V3 {
  real x = 0, y = 0, z = 0;
};

struct V2 {
  real x = 0, y = 0;
};

inline V3 operator+(const V3 &a, const V3 &b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline V3 operator-(const V3 &a, const V3 &b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline V3 operator*(const V3 &a, const real s) {
  return {a.x * s, a.y * s, a.z * s};
}
inline real dot(const V3 &a, const V3 &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline real norm(const V3 &a) { return std::sqrt(dot(a, a)); }

inline V3 from(const sapi::Coord3D &c) { return {c.x_, c.y_, c.z_}; }
inline sapi::Coord3D to_coord(const V3 &v) {
  return sapi::construct_coord_3D(static_cast<sapi::space_t>(v.x),
                                  static_cast<sapi::space_t>(v.y),
                                  static_cast<sapi::space_t>(v.z));
}

// Rows of R = Rz(alpha) Ry(beta) Rx(gamma), the counterclockwise matrices of
// the angles in degrees
inline std::array<V3, 3> rotation_rows(const real alpha, const real beta,
                                       const real gamma) {
  const real rad = std::numbers::pi_v<real> / 180;
  const real ca = std::cos(alpha * rad), sa = std::sin(alpha * rad);
  const real cb = std::cos(beta * rad), sb = std::sin(beta * rad);
  const real cg = std::cos(gamma * rad), sg = std::sin(gamma * rad);
  const std::array<V3, 3> rz{V3{ca, -sa, 0}, V3{sa, ca, 0}, V3{0, 0, 1}};
  const std::array<V3, 3> ry{V3{cb, 0, sb}, V3{0, 1, 0}, V3{-sb, 0, cb}};
  const std::array<V3, 3> rx{V3{1, 0, 0}, V3{0, cg, -sg}, V3{0, sg, cg}};
  const auto product = [](const std::array<V3, 3> &a,
                          const std::array<V3, 3> &b) {
    std::array<V3, 3> r{};
    for (int i = 0; i < 3; ++i) {
      const V3 column0{b[0].x, b[1].x, b[2].x};
      const V3 column1{b[0].y, b[1].y, b[2].y};
      const V3 column2{b[0].z, b[1].z, b[2].z};
      r[i] = {dot(a[i], column0), dot(a[i], column1), dot(a[i], column2)};
    }
    return r;
  };
  return product(product(rz, ry), rx);
}

struct Prism {
  sapi::TILE_SHAPE shape = sapi::TILE_SHAPE::BOX;
  V3 center;
  real half_width = 0; // hexagon: the side
  real half_depth = 0;
  real half_height = 0;
  std::array<V3, 3> rows{}; // R by rows

  // Tile frame (R (p - center)) and back (center + R^T q)
  V3 local(const V3 &p) const {
    const V3 d = p - center;
    return {dot(rows[0], d), dot(rows[1], d), dot(rows[2], d)};
  }
  V3 world(const V3 &q) const {
    return center + rows[0] * q.x + rows[1] * q.y + rows[2] * q.z;
  }

  std::vector<V2> face() const {
    if (shape == sapi::TILE_SHAPE::HEXAGONAL_PRISM) {
      std::vector<V2> f;
      for (int k = 0; k < 6; ++k) {
        const real a = k * std::numbers::pi_v<real> / 3;
        f.push_back({half_width * std::cos(a), half_width * std::sin(a)});
      }
      return f;
    }
    std::vector<V2> f{{half_width, half_depth},
                      {-half_width, half_depth},
                      {-half_width, -half_depth},
                      {half_width, -half_depth}};
    if (shape == sapi::TILE_SHAPE::TRIANGULAR_PRISM)
      f.pop_back();
    return f;
  }

  std::vector<V3> vertices_world() const {
    std::vector<V3> v;
    for (const real z : {-half_height, half_height})
      for (const auto &p : face())
        v.push_back(world({p.x, p.y, z}));
    return v;
  }

  // Signed distances to the face edges (positive inside) of a CCW polygon
  static real face_slack(const std::vector<V2> &f, const V2 &q) {
    real slack = std::numeric_limits<real>::max();
    for (std::size_t i = 0; i < f.size(); ++i) {
      const V2 &a = f[i];
      const V2 &b = f[(i + 1) % f.size()];
      const real ex = b.x - a.x, ey = b.y - a.y;
      const real len = std::sqrt(ex * ex + ey * ey);
      slack = std::min(slack, (ex * (q.y - a.y) - ey * (q.x - a.x)) / len);
    }
    return slack;
  }

  real slack(const V3 &q) const {
    return std::min(face_slack(face(), {q.x, q.y}),
                    half_height - std::fabs(q.z));
  }

  // Distance from q to the face polygon (0 inside)
  real face_distance(const V2 &q) const {
    const auto f = face();
    if (0 <= face_slack(f, q))
      return 0;
    real best = std::numeric_limits<real>::max();
    for (std::size_t i = 0; i < f.size(); ++i) {
      const V2 &a = f[i];
      const V2 &b = f[(i + 1) % f.size()];
      const real ex = b.x - a.x, ey = b.y - a.y;
      const real t = std::clamp(((q.x - a.x) * ex + (q.y - a.y) * ey) /
                                    (ex * ex + ey * ey),
                                real(0), real(1));
      const real dx = q.x - (a.x + t * ex), dy = q.y - (a.y + t * ey);
      best = std::min(best, std::sqrt(dx * dx + dy * dy));
    }
    return best;
  }

  real distance_to_solid(const V3 &q) const {
    const real dxy = face_distance({q.x, q.y});
    const real dz = std::max(std::fabs(q.z) - half_height, real(0));
    return std::sqrt(dxy * dxy + dz * dz);
  }

  real distance_to_surface(const V3 &q) const {
    const real s = slack(q);
    return 0 < s ? s : distance_to_solid(q);
  }

  // Largest distance from the center to a vertex
  real radius() const {
    const real face_radius =
        shape == sapi::TILE_SHAPE::HEXAGONAL_PRISM
            ? half_width
            : std::sqrt(half_width * half_width + half_depth * half_depth);
    return std::sqrt(face_radius * face_radius + half_height * half_height);
  }
};

// The prism of Tile<Coord3D>(shape, center, side_lengths, angles), read from
// the documented side-length conventions
inline Prism make_prism(const sapi::TILE_SHAPE shape, const V3 &center,
                        const std::vector<real> &sides,
                        const std::vector<real> &angles) {
  Prism p;
  p.shape = shape;
  p.center = center;
  real width = sides[0], depth = sides[0], height = sides.back();
  if (sides.size() == 3)
    depth = sides[1];
  if (shape == sapi::TILE_SHAPE::HEXAGONAL_PRISM) {
    p.half_width = width; // the side
  } else {
    p.half_width = width / 2;
    p.half_depth = depth / 2;
  }
  p.half_height = height / 2;
  std::array<real, 3> a{0, 0, 0};
  for (std::size_t i = 0; i < angles.size(); ++i)
    a[i] = angles[i];
  p.rows = rotation_rows(a[0], a[1], a[2]);
  return p;
}

// Membership of displacement d from the anchor of a 3D mask, in long double:
// 1 inside, -1 outside, 0 within a relative 1e-9 of the boundary
inline int mask_membership(const sapi::MASK_SHAPE shape,
                           const std::vector<sapi::space_t> &params,
                           const V3 &d) {
  constexpr real band = 1e-9;
  std::vector<real> p(params.begin(), params.end());
  const auto classify = [](const real value) {
    return value < 1 - band ? 1 : value > 1 + band ? -1 : 0;
  };
  switch (shape) {
  case sapi::MASK_SHAPE::SPHERICAL:
    geometry_test::require(1 <= p.size(), "sphere parameter count");
    return classify(norm(d) / p[0]);
  case sapi::MASK_SHAPE::SPHERICAL_SHELL: {
    geometry_test::require(2 <= p.size(), "shell parameter count");
    // Inside the outer sphere and outside the inner one (when there is one)
    const real n = norm(d);
    const int outer = classify(n / p[1]);
    const int inner = 0 < p[0] ? -classify(n / p[0]) : 1;
    return outer == 0 || inner == 0 ? 0 : outer == 1 && inner == 1 ? 1 : -1;
  }
  case sapi::MASK_SHAPE::ELLIPSOIDAL: {
    geometry_test::require(3 <= p.size() && p.size() <= 6,
                           "ellipsoid parameter count");
    p.resize(6, 0);
    const auto rows = rotation_rows(p[3], p[4], p[5]);
    real form = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      const real q = dot(rows[k], d) / p[k];
      form += q * q;
    }
    return classify(std::sqrt(form));
  }
  case sapi::MASK_SHAPE::PARALLELEPIPED:
  case sapi::MASK_SHAPE::TETRAHEDRAL: {
    geometry_test::require(p.size() == 9, "cell mask parameter count");
    // Cell coordinates by Cramer's rule: d = c0 v0 + c1 v1 + c2 v2
    const std::array<V3, 3> v{V3{p[0], p[1], p[2]}, V3{p[3], p[4], p[5]},
                              V3{p[6], p[7], p[8]}};
    const auto det = [](const V3 &a, const V3 &b, const V3 &c) {
      return a.x * (b.y * c.z - b.z * c.y) - a.y * (b.x * c.z - b.z * c.x) +
             a.z * (b.x * c.y - b.y * c.x);
    };
    const real total = det(v[0], v[1], v[2]);
    const std::array<real, 3> c{det(d, v[1], v[2]) / total,
                                det(v[0], d, v[2]) / total,
                                det(v[0], v[1], d) / total};
    // Parallelepiped: |c_k| <= 1 (half-edges); tetrahedron: c_k >= 0 and
    // sum <= 1, i.e. every 1 - c_k and the sum at most 1
    if (shape == sapi::MASK_SHAPE::PARALLELEPIPED)
      return classify(
          std::max({std::fabs(c[0]), std::fabs(c[1]), std::fabs(c[2])}));
    return classify(
        std::max({1 - c[0], 1 - c[1], 1 - c[2], c[0] + c[1] + c[2]}));
  }
  default:
    geometry_test::fail("not a 3D mask shape");
  }
}

// Largest distance from the anchor of a 3D mask to its points (an upper
// bound for the parallelepiped and the tetrahedron: the sum of the edges)
inline real mask_extent(const sapi::MASK_SHAPE shape,
                        const std::vector<sapi::space_t> &params) {
  switch (shape) {
  case sapi::MASK_SHAPE::SPHERICAL:
    geometry_test::require(1 <= params.size(), "sphere parameter count");
    return params[0];
  case sapi::MASK_SHAPE::SPHERICAL_SHELL:
    geometry_test::require(2 <= params.size(), "shell parameter count");
    return params[1];
  case sapi::MASK_SHAPE::ELLIPSOIDAL:
    geometry_test::require(3 <= params.size() && params.size() <= 6,
                           "ellipsoid parameter count");
    return std::max({real(params[0]), real(params[1]), real(params[2])});
  case sapi::MASK_SHAPE::PARALLELEPIPED:
  case sapi::MASK_SHAPE::TETRAHEDRAL: {
    geometry_test::require(params.size() == 9, "cell mask parameter count");
    real e = 0;
    for (std::size_t k = 0; k < 9; k += 3)
      e += norm(V3{params[k], params[k + 1], params[k + 2]});
    return e;
  }
  default:
    geometry_test::fail("not a 3D mask shape");
  }
}
} // namespace geometry3d_test

#endif
