/*
 *  geometry3d_oracle.h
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

#ifndef GEOMETRY3D_ORACLE_H
#define GEOMETRY3D_ORACLE_H

// GeometryOracle<Coord3D> for geometry_oracle.h, in long double and without
// SAPI geometry code. Regions are right prisms: tiles of one grid and their
// sub-tiles share the prism axis, so a tile minus the anchor, and a tile
// pair's displacement set B - A - anchor, are prisms over a convex face (the
// 2D Minkowski difference of the faces, an independent convex hull) times an
// axial interval. The distance from the anchor (the origin of the region) to
// the prism is the face distance and the axial gap combined.
//   Shapes: the sphere (radius r about the anchor: the distance to the
//   prism); the spherical shell (r_in <= distance <= r: the prism meets it iff
//   its distance is within r and its farthest point, a vertex, lies at r_in or
//   beyond, as for the 2D annulus); the ellipsoid (the affine map to the unit
//   ball keeps the prism a convex polytope: the distance from the origin to the
//   mapped prism, compared with 1 -+ the margin); the parallelepiped and the
//   tetrahedron (signed separation of two convex polytopes against an absolute
//   margin, as for the 2D polygons).
// Signed separation of convex polytopes: the largest gap between their
// projections over candidate unit axes. Every unit axis gives at most the
// distance (disjoint) or minus the penetration depth (overlapping); face
// normals and edge cross products reach the depth and detect separation
// (SAT), and with the vertex-vertex and vertex-edge directions the largest gap
// is the exact distance (the closest points are a vertex and a face, two
// edges, a vertex and an edge, or two vertices).

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "mask.h"
#include "tile.h"

#include "geometry3d_test_helpers.h"
#include "geometry_oracle.h"

namespace geometry_test {
template <> struct GeometryOracle<sapi::Coord3D> {
  using real = geometry3d_test::real;
  using V3 = geometry3d_test::V3;
  using V2 = geometry3d_test::V2;

  // Orthonormal frame (u, v, n) of a prism tile, n along its height edge
  struct Frame {
    V3 u, v, n;
  };

  // Convex polytope: vertices, edges (vertex pairs) and faces (vertex cycles)
  struct Polytope {
    std::vector<V3> v;
    std::vector<std::array<std::size_t, 2>> e;
    std::vector<std::vector<std::size_t>> f;
  };

  struct Shape {
    sapi::MASK_SHAPE kind = sapi::MASK_SHAPE::NULL_MS;
    real r = 0;               // sphere, outer radius of the shell
    real r_in = 0;            // inner radius of the shell
    V3 axes;                  // ellipsoid semi-axes
    std::array<V3, 3> rows{}; // ellipsoid rotation R (rows), the identity
    Polytope poly;            // parallelepiped, tetrahedron
  };

  // Right prism: face polygon (counterclockwise in (u, v)) times [z0, z1]
  // along n of the frame, in coordinates relative to the anchor
  struct Region {
    std::vector<V2> face;
    real z0 = 0, z1 = 0;
    Frame frame;
  };

  static V3 cross(const V3 &a, const V3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
  }

  static Shape shape(const MaskDef &d) {
    Shape s;
    s.kind = d.shape;
    std::vector<real> p(d.params.begin(), d.params.end());
    switch (d.shape) {
    case sapi::MASK_SHAPE::SPHERICAL:
      s.r = p[0];
      break;
    case sapi::MASK_SHAPE::SPHERICAL_SHELL:
      s.r_in = p[0];
      s.r = p[1];
      break;
    case sapi::MASK_SHAPE::ELLIPSOIDAL:
      s.axes = {p[0], p[1], p[2]};
      p.resize(6, 0);
      s.rows = geometry3d_test::rotation_rows(p[3], p[4], p[5]);
      break;
    case sapi::MASK_SHAPE::PARALLELEPIPED: {
      // Half-edges e0, e1, e2: vertex i is the sum of +-e_k by the bits of i
      const std::array<V3, 3> e{V3{p[0], p[1], p[2]}, V3{p[3], p[4], p[5]},
                                V3{p[6], p[7], p[8]}};
      for (std::size_t i = 0; i < 8; ++i) {
        V3 q;
        for (std::size_t k = 0; k < 3; ++k)
          q = q + e[k] * ((i >> k & 1) ? 1 : -1);
        s.poly.v.push_back(q);
        for (std::size_t k = 0; k < 3; ++k)
          if (!(i >> k & 1))
            s.poly.e.push_back({i, i | std::size_t{1} << k});
      }
      for (std::size_t k = 0; k < 3; ++k) {
        const std::size_t b1 = std::size_t{1} << (k + 1) % 3;
        const std::size_t b2 = std::size_t{1} << (k + 2) % 3;
        for (const std::size_t side : {std::size_t{0}, std::size_t{1} << k})
          s.poly.f.push_back({side, side | b1, side | b1 | b2, side | b2});
      }
      break;
    }
    case sapi::MASK_SHAPE::TETRAHEDRAL:
      s.poly.v = {V3{}, V3{p[0], p[1], p[2]}, V3{p[3], p[4], p[5]},
                  V3{p[6], p[7], p[8]}};
      s.poly.e = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
      s.poly.f = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
      break;
    default:
      require(false, "unknown 3D mask shape");
    }
    return s;
  }

  // Shape of -mask: the centered shapes are symmetric, the tetrahedron flips
  static Shape reflected(const MaskDef &d) {
    MaskDef r = d;
    if (d.shape == sapi::MASK_SHAPE::TETRAHEDRAL)
      for (auto &v : r.params)
        v = -v;
    return shape(r);
  }

  static real extent(const Shape &s) {
    switch (s.kind) {
    case sapi::MASK_SHAPE::SPHERICAL:
    case sapi::MASK_SHAPE::SPHERICAL_SHELL:
      return s.r;
    case sapi::MASK_SHAPE::ELLIPSOIDAL:
      return std::max({s.axes.x, s.axes.y, s.axes.z});
    default: {
      real size = 0;
      for (const auto &q : s.poly.v)
        size = std::max(size, geometry3d_test::norm(q));
      return size;
    }
    }
  }
  static Frame frame(const sapi::Tile<sapi::Coord3D> &t) {
    const std::size_t count = t.vertices_.size() / 2;
    const V3 b0 = geometry3d_test::from(t.vertices_[0]);
    V3 n = geometry3d_test::from(t.vertices_[count]) - b0;
    n = n * (1 / geometry3d_test::norm(n));
    V3 u = geometry3d_test::from(t.vertices_[1]) - b0;
    u = u - n * geometry3d_test::dot(u, n);
    u = u * (1 / geometry3d_test::norm(u));
    const V3 v{n.y * u.z - n.z * u.y, n.z * u.x - n.x * u.z,
               n.x * u.y - n.y * u.x};
    return {u, v, n};
  }

  // Convex hull (counterclockwise, monotone chain) of points
  static std::vector<V2> hull(std::vector<V2> p) {
    std::sort(p.begin(), p.end(), [](const V2 &a, const V2 &b) {
      return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    const auto cross = [](const V2 &o, const V2 &a, const V2 &b) {
      return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    };
    std::vector<V2> h(2 * p.size());
    std::size_t k = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
      while (k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0)
        --k;
      h[k++] = p[i];
    }
    for (std::size_t i = p.size() - 1, t = k + 1; i > 0; --i) {
      while (k >= t && cross(h[k - 2], h[k - 1], p[i - 1]) <= 0)
        --k;
      h[k++] = p[i - 1];
    }
    h.resize(k - 1);
    return h;
  }

  // Face points and axial interval of a tile in a frame, relative to origin
  static void project(const sapi::Tile<sapi::Coord3D> &t, const Frame &f,
                      const V3 &origin, std::vector<V2> &face, real &z0,
                      real &z1) {
    const std::size_t count = t.vertices_.size() / 2;
    z0 = std::numeric_limits<real>::max();
    z1 = -z0;
    face.clear();
    for (std::size_t i = 0; i < t.vertices_.size(); ++i) {
      const V3 p = geometry3d_test::from(t.vertices_[i]) - origin;
      const real z = geometry3d_test::dot(p, f.n);
      z0 = std::min(z0, z);
      z1 = std::max(z1, z);
      if (i < count)
        face.push_back(
            {geometry3d_test::dot(p, f.u), geometry3d_test::dot(p, f.v)});
    }
  }

  static Region tile_region(const sapi::Tile<sapi::Coord3D> &t,
                            const sapi::Coord3D &anchor) {
    Region r;
    r.frame = frame(t);
    project(t, r.frame, geometry3d_test::from(anchor), r.face, r.z0, r.z1);
    r.face = hull(r.face);
    return r;
  }

  // B - A - anchor in A's frame (the tiles share the axis): the hull of the
  // face differences times the difference of the axial intervals
  static Region pair_region(const sapi::Tile<sapi::Coord3D> &a,
                            const sapi::Tile<sapi::Coord3D> &b,
                            const sapi::Coord3D &anchor) {
    const Frame f = frame(a);
    std::vector<V2> fa, fb;
    real a0, a1, b0, b1;
    project(a, f, V3{}, fa, a0, a1);
    project(b, f, geometry3d_test::from(anchor), fb, b0, b1);
    std::vector<V2> diff;
    for (const auto &q : fb)
      for (const auto &p : fa)
        diff.push_back({q.x - p.x, q.y - p.y});
    return {hull(diff), b0 - a1, b1 - a0, f};
  }

  // b - coord - anchor
  static Region point_region(const sapi::Coord3D &coord,
                             const sapi::Tile<sapi::Coord3D> &b,
                             const sapi::Coord3D &anchor) {
    return tile_region(b, coord + anchor);
  }

  // Distance from the origin (the anchor) to the region
  static real distance(const Region &r) {
    const auto &f = r.face;
    bool inside = true;
    real best = std::numeric_limits<real>::max();
    for (std::size_t i = 0; i < f.size(); ++i) {
      const V2 &a = f[i];
      const V2 &b = f[(i + 1) % f.size()];
      const real ex = b.x - a.x, ey = b.y - a.y;
      if (ex * (0 - a.y) - ey * (0 - a.x) < 0)
        inside = false;
      const real t = std::clamp(-(a.x * ex + a.y * ey) / (ex * ex + ey * ey),
                                real(0), real(1));
      const real dx = a.x + t * ex, dy = a.y + t * ey;
      best = std::min(best, std::sqrt(dx * dx + dy * dy));
    }
    const real dxy = inside ? 0 : best;
    const real dz = std::max({r.z0, -r.z1, real(0)});
    return std::sqrt(dxy * dxy + dz * dz);
  }

  // The prism as a polytope: bottom face, then top face
  static Polytope polytope(const Region &r) {
    Polytope p;
    const std::size_t k = r.face.size();
    const Frame &f = r.frame;
    for (const real z : {r.z0, r.z1})
      for (const auto &q : r.face)
        p.v.push_back(f.u * q.x + f.v * q.y + f.n * z);
    std::vector<std::size_t> bottom, top;
    for (std::size_t i = 0; i < k; ++i) {
      const std::size_t j = (i + 1) % k;
      p.e.push_back({i, j});
      p.e.push_back({k + i, k + j});
      p.e.push_back({i, k + i});
      p.f.push_back({i, j, k + j, k + i});
      bottom.push_back(i);
      top.push_back(k + i);
    }
    p.f.push_back(bottom);
    p.f.push_back(top);
    return p;
  }

  // Projection gap of q beyond p along the axis (normalized here); -infinity
  // for a zero axis. Any nonzero axis is valid (see the header comment).
  static real gap(const Polytope &p, const Polytope &q, const V3 &axis) {
    const real length = geometry3d_test::norm(axis);
    if (!(0 < length))
      return -std::numeric_limits<real>::infinity();
    const V3 w = axis * (1 / length);
    real p0 = std::numeric_limits<real>::max(), p1 = -p0, q0 = p0, q1 = -p0;
    for (const auto &x : p.v) {
      p0 = std::min(p0, geometry3d_test::dot(x, w));
      p1 = std::max(p1, geometry3d_test::dot(x, w));
    }
    for (const auto &x : q.v) {
      q0 = std::min(q0, geometry3d_test::dot(x, w));
      q1 = std::max(q1, geometry3d_test::dot(x, w));
    }
    return std::max(q0 - p1, p0 - q1);
  }

  // Newell normal of a face
  static V3 normal(const Polytope &p, const std::vector<std::size_t> &face) {
    V3 n;
    for (std::size_t i = 0; i < face.size(); ++i)
      n = n + cross(p.v[face[i]], p.v[face[(i + 1) % face.size()]]);
    return n;
  }

  // Direction from the closest point of the segment to x
  static V3 from_segment(const V3 &x, const V3 &a, const V3 &b) {
    const V3 e = b - a;
    const real t =
        std::clamp(geometry3d_test::dot(x - a, e) / geometry3d_test::dot(e, e),
                   real(0), real(1));
    return x - (a + e * t);
  }

  // Signed separation of p and q, exact up to rounding; any value above
  // cutoff may stand for a larger one
  static real separation(const Polytope &p, const Polytope &q,
                         const real cutoff) {
    real best = -std::numeric_limits<real>::infinity();
    for (const auto *s : {&p, &q})
      for (const auto &face : s->f)
        if ((best = std::max(best, gap(p, q, normal(*s, face)))) > cutoff)
          return best;
    for (const auto &ep : p.e)
      for (const auto &eq : q.e)
        if ((best = std::max(best, gap(p, q,
                                       cross(p.v[ep[1]] - p.v[ep[0]],
                                             q.v[eq[1]] - q.v[eq[0]])))) >
            cutoff)
          return best;
    if (best <= 0)
      return best;
    for (const auto &x : p.v)
      for (const auto &y : q.v)
        best = std::max(best, gap(p, q, y - x));
    for (const auto &x : p.v)
      for (const auto &eq : q.e)
        best =
            std::max(best, gap(p, q, from_segment(x, q.v[eq[0]], q.v[eq[1]])));
    for (const auto &y : q.v)
      for (const auto &ep : p.e)
        best =
            std::max(best, gap(p, q, from_segment(y, p.v[ep[0]], p.v[ep[1]])));
    return best;
  }

  static OracleVerdict verdict(const Shape &s, const Region &r) {
    switch (s.kind) {
    case sapi::MASK_SHAPE::SPHERICAL: {
      const real d = distance(r);
      return {d < s.r * (1 - ORACLE_MARGIN), d <= s.r * (1 + ORACLE_MARGIN)};
    }
    case sapi::MASK_SHAPE::SPHERICAL_SHELL: {
      // The shell shrunk or grown by an absolute margin on both spheres
      const real delta = ORACLE_MARGIN * s.r;
      real farthest = 0;
      for (const auto &x : polytope(r).v)
        farthest = std::max(farthest, geometry3d_test::norm(x));
      const real nearest = distance(r);
      const real inner_shrunk = s.r_in > 0 ? s.r_in + delta : 0;
      const real inner_grown = s.r_in > 0 ? s.r_in - delta : 0;
      return {inner_shrunk <= s.r - delta && farthest >= inner_shrunk &&
                  nearest <= s.r - delta,
              farthest >= inner_grown && nearest <= s.r + delta};
    }
    case sapi::MASK_SHAPE::ELLIPSOIDAL: {
      // Into the frame of the axes (R d, as inverse_rotate_displacement),
      // scaled to the unit ball
      Polytope unit = polytope(r);
      for (auto &x : unit.v)
        x = {geometry3d_test::dot(s.rows[0], x) / s.axes.x,
             geometry3d_test::dot(s.rows[1], x) / s.axes.y,
             geometry3d_test::dot(s.rows[2], x) / s.axes.z};
      const real d =
          separation(Polytope{{V3{}}, {}, {}}, unit, 1 + ORACLE_MARGIN);
      return {d < 1 - ORACLE_MARGIN, d <= 1 + ORACLE_MARGIN};
    }
    default: {
      const real margin = ORACLE_MARGIN * extent(s);
      const real d = separation(s.poly, polytope(r), margin);
      return {d < -margin, d <= margin};
    }
    }
  }

  // Vertices, edge midpoints, face centers, the center and interior points
  static std::vector<sapi::Coord3D>
  node_samples(const sapi::Tile<sapi::Coord3D> &t) {
    const auto &v = t.vertices_;
    const std::size_t count = v.size() / 2;
    const sapi::Coord3D &c = t.c_radius_.origin_;
    std::vector<sapi::Coord3D> s(v.begin(), v.end());
    s.push_back(c);
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t j = (i + 1) % count;
      s.push_back((v[i] + v[j]) / 2);
      s.push_back((v[count + i] + v[count + j]) / 2);
      s.push_back((v[i] + v[count + i]) / 2);
      for (const sapi::space_t w : {0.25, 0.75})
        s.push_back(c + (v[i] - c) * w + (v[count + j] - c) * (1 - w) * 0.5);
    }
    return s;
  }
};
} // namespace geometry_test

#endif
