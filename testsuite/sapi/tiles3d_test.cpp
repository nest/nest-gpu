/*
 *  tiles3d_test.cpp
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

// 3D prism tiles (box, triangular prism, hexagonal prism) against the
// independent prism of geometry3d_test_helpers.h:
//   test_validation          side-length and angle counts, values, messages;
//                            angles reduced modulo 360
//   test_length_forms        one and two lengths build the full form
//   test_vertices            vertex positions, order (bottom then top face),
//                            circumscribed sphere, under random rotations
//   test_z_rotation_as_2d    alpha alone places the face like the 2D tile
//   test_coord_in_tile       random points against the half-space oracle,
//                            vertices, edge midpoints and face centers in
//   test_sampling            samples inside, uniform (chi-squared over
//                            equal-volume bins), indices in order
//   test_sampling_rotation   the face frame follows the vertices: the same
//                            draws give the same points in the tile frame at
//                            every rotation
//   test_projection          closest surface point against the exact distance
//   test_projection_near_edge  a point near a box edge and corner: exact
//                            distance, not moved to the vertex
//   test_support             the support point is the farthest vertex
//   test_split               leaf counts and indices, partition order,
//                            orientation, spheres, leaves inside the parent,
//                            volumes, coverage, rotation independence
//   test_leaves              leaf counts, branches, max_splits, minimal splits

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "rng_creators.h"
#include "tile.h"
#include "tile_geometry.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry3d_test_helpers.h"
#include "geometry_oracle.h"

using namespace sapi;
using geometry3d_test::make_prism;
using geometry3d_test::Prism;
using geometry3d_test::real;
using geometry3d_test::V3;
using geometry_test::label;
using geometry_test::require;

namespace {
// The library's PCG engine (AnyRNG), seeded
AnyRNG seeded_rng(const rng_seed_t seed) {
  CreatorRegistry<AnyRNG> registry;
  initialize_rng_registry(registry);
  AnyRNG rng =
      registry.get_creator(RNG_NAMES_32BIT[uint8_t(RNG32::PCG)])->create();
  rng.seed({seed});
  return rng;
}

constexpr TILE_SHAPE SHAPES[] = {TILE_SHAPE::BOX, TILE_SHAPE::TRIANGULAR_PRISM,
                                 TILE_SHAPE::HEXAGONAL_PRISM};

struct TileCase {
  TILE_SHAPE shape;
  std::vector<space_t> sides;
  std::vector<space_t> angles;
  Coord3D center;
};

std::string name(const TILE_SHAPE shape) {
  return TILE_SHAPE_NAMES[uint8_t(shape)];
}

// Side-length sets of each shape (D6), at a scale
std::vector<std::vector<space_t>> side_sets(const TILE_SHAPE shape,
                                            const space_t s) {
  switch (shape) {
  case TILE_SHAPE::BOX:
    return {{s}, {s, 2 * s}, {s, 0.5 * s, 1.5 * s}};
  case TILE_SHAPE::TRIANGULAR_PRISM:
    return {{s}, {s, 0.7 * s}, {2 * s, s, 0.4 * s}};
  default:
    return {{s}, {s, 3 * s}};
  }
}

// Random cases: every shape and side set, random angles in [-360, 360] (and
// some multiples of 90), centers up to 100 scales from the origin
std::vector<TileCase> random_cases(std::mt19937 &gen, const int per_set) {
  std::uniform_int_distribution<int> angle(-360, 360);
  std::uniform_int_distribution<int> quarter(-4, 4);
  std::uniform_real_distribution<space_t> offset(-100, 100);
  std::vector<TileCase> cases;
  for (const space_t scale : {1e-3, 1., 1e3})
    for (const auto shape : SHAPES)
      for (const auto &sides : side_sets(shape, scale))
        for (int k = 0; k < per_set; ++k) {
          const bool quarter_turns = k % 4 == 0;
          std::vector<space_t> angles;
          for (int a = 0; a < 3; ++a)
            angles.push_back(static_cast<space_t>(
                quarter_turns ? 90 * quarter(gen) : angle(gen)));
          cases.push_back(
              {shape, sides, angles,
               construct_coord_3D(offset(gen) * scale, offset(gen) * scale,
                                  offset(gen) * scale)});
        }
  return cases;
}

Prism oracle(const TileCase &c) {
  return make_prism(c.shape, geometry3d_test::from(c.center),
                    std::vector<real>(c.sides.begin(), c.sides.end()),
                    std::vector<real>(c.angles.begin(), c.angles.end()));
}

std::string where(const TileCase &c) {
  std::string s = name(c.shape) + " sides";
  for (const auto side : c.sides)
    s += " " + std::to_string(side);
  s += " angles";
  for (const auto a : c.angles)
    s += " " + std::to_string(a);
  return s + " center " + c.center.to_string();
}

// Rounding of coordinates of this magnitude, relative to nothing smaller than
// the tile
real tolerance(const Prism &p) {
  return 1e-12L * (p.radius() + geometry3d_test::norm(p.center));
}

template <typename F> bool throws_with(F f, const std::string &message) {
  try {
    f();
  } catch (const std::invalid_argument &e) {
    return message == e.what();
  }
  return false;
}

void test_validation() {
  const auto check = [](const TILE_SHAPE shape,
                        const std::vector<space_t> &sides,
                        const std::vector<space_t> &angles,
                        const std::string &message) {
    require(
        throws_with([&] { validate_tile_parameters_3D(shape, sides, angles); },
                    message),
        "expected \"" + message + "\" for " + name(shape));
  };
  check(TILE_SHAPE::BOX, {}, {}, "Invalid box length vector");
  check(TILE_SHAPE::BOX, {1, 1, 1, 1}, {}, "Invalid box length vector");
  check(TILE_SHAPE::TRIANGULAR_PRISM, {}, {},
        "Invalid triangular prism length vector");
  check(TILE_SHAPE::TRIANGULAR_PRISM, {1, 1, 1, 1}, {},
        "Invalid triangular prism length vector");
  check(TILE_SHAPE::HEXAGONAL_PRISM, {}, {},
        "Invalid hexagonal prism length vector");
  check(TILE_SHAPE::HEXAGONAL_PRISM, {1, 1, 1}, {},
        "Invalid hexagonal prism length vector");
  check(TILE_SHAPE::BOX, {1, 0, 1}, {}, "Invalid 3D side length");
  check(TILE_SHAPE::HEXAGONAL_PRISM, {1, -1}, {}, "Invalid 3D side length");
  check(TILE_SHAPE::BOX, {1}, {0, 0, 0, 0}, "Invalid offsets for tile 3D");
  check(TILE_SHAPE::RECTANGLE, {1}, {}, "Invalid tile shape");

  const auto angles =
      validate_tile_parameters_3D(TILE_SHAPE::BOX, {1}, {400, -370, 725});
  require(angles[0] == 40 && angles[1] == -10 && angles[2] == 5,
          "angles not reduced modulo 360");
  const auto partial =
      validate_tile_parameters_3D(TILE_SHAPE::HEXAGONAL_PRISM, {1, 2}, {30});
  require(partial[0] == 30 && partial[1] == 0 && partial[2] == 0,
          "missing angles not 0");
}

// One length is every edge, two are the face edges and the height: the short
// forms build the same tile as the full ones
void test_length_forms() {
  const Coord3D center = construct_coord_3D(0.5, -1, 2);
  const std::vector<space_t> angles{17, -40, 95};
  const auto same = [&](const TILE_SHAPE shape,
                        const std::vector<space_t> &short_form,
                        const std::vector<space_t> &full_form) {
    validate_tile_parameters_3D(shape, short_form, angles);
    const Tile<Coord3D> a(shape, center, short_form, angles);
    const Tile<Coord3D> b(shape, center, full_form, angles);
    require(a == b, "length forms differ: " + name(shape));
  };
  same(TILE_SHAPE::BOX, {2}, {2, 2, 2});
  same(TILE_SHAPE::BOX, {2, 3}, {2, 2, 3});
  same(TILE_SHAPE::TRIANGULAR_PRISM, {2}, {2, 2, 2});
  same(TILE_SHAPE::TRIANGULAR_PRISM, {2, 3}, {2, 2, 3});
  same(TILE_SHAPE::HEXAGONAL_PRISM, {2}, {2, 2});
}

void test_vertices(const std::vector<TileCase> &cases) {
  for (const auto &c : cases) {
    const Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
    const Prism p = oracle(c);
    const auto expected = p.vertices_world();
    const real tol = tolerance(p);
    require(tile.vertices_.size() == expected.size(),
            "vertex count: " + where(c));
    for (std::size_t v = 0; v < expected.size(); ++v)
      require(geometry3d_test::norm(geometry3d_test::from(tile.vertices_[v]) -
                                    expected[v]) <= tol,
              "vertex " + std::to_string(v) + ": " + where(c));
    require(tile.c_radius_.origin_ == c.center, "center: " + where(c));
    require(std::fabs(std::sqrt(static_cast<real>(tile.c_radius_.radius2_)) -
                      p.radius()) <= tol,
            "radius: " + where(c));
  }
}

// alpha alone: the bottom face, moved to z = 0, is the 2D tile of the face
void test_z_rotation_as_2d() {
  for (space_t alpha = -360; alpha <= 360; alpha += 15) {
    const std::pair<TILE_SHAPE, std::vector<space_t>> pairs3d[] = {
        {TILE_SHAPE::BOX, {2, 1, 3}},
        {TILE_SHAPE::TRIANGULAR_PRISM, {2, 1, 3}},
        {TILE_SHAPE::HEXAGONAL_PRISM, {2, 3}}};
    const std::pair<TILE_SHAPE, std::vector<space_t>> pairs2d[] = {
        {TILE_SHAPE::RECTANGLE, {2, 1}},
        {TILE_SHAPE::TRIANGLE, {2, 1}},
        {TILE_SHAPE::HEXAGON, {2}}};
    for (int s = 0; s < 3; ++s) {
      const Tile<Coord3D> t3(pairs3d[s].first, construct_coord_3D(1, 2, 3),
                             pairs3d[s].second, {alpha});
      // The 2D hexagon tile turns by its angle like the face of the prism
      const Tile<Coord2D> t2(pairs2d[s].first, construct_coord_2D(1, 2),
                             pairs2d[s].second, {alpha});
      for (std::size_t v = 0; v < t2.vertices_.size(); ++v) {
        const Coord3D &b = t3.vertices_[v];
        const Coord2D &f = t2.vertices_[v];
        require(std::fabs(b.x_ - f.x_) <= 1e-13 &&
                    std::fabs(b.y_ - f.y_) <= 1e-13 &&
                    std::fabs(b.z_ - (3 - 1.5)) <= 1e-13,
                "alpha-only face differs from 2D: " + name(pairs3d[s].first) +
                    " alpha " + std::to_string(alpha));
        // Quarter turns of exact corners stay exact; hexagon vertices round
        // cos and sin of 60 k and of 60 k - alpha differently
        if (std::fmod(alpha, 90.) == 0 &&
            pairs3d[s].first != TILE_SHAPE::HEXAGONAL_PRISM)
          require(b.x_ == f.x_ && b.y_ == f.y_,
                  "quarter turn not exact: " + name(pairs3d[s].first));
      }
    }
  }
}

void test_coord_in_tile(const std::vector<TileCase> &cases, std::mt19937 &gen) {
  std::uniform_real_distribution<real> unit(-1, 1);
  long checked = 0;
  for (const auto &c : cases) {
    const Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
    const Prism p = oracle(c);
    const real tol = tolerance(p);
    const real radius = p.radius();

    for (int k = 0; k < 400; ++k) {
      const V3 q{unit(gen) * radius * 1.2L, unit(gen) * radius * 1.2L,
                 unit(gen) * radius * 1.2L};
      const real slack = p.slack(q);
      if (std::fabs(slack) <= 1e3L * tol)
        continue;
      ++checked;
      require(tile.coord_in_tile(geometry3d_test::to_coord(p.world(q))) ==
                  (0 < slack),
              "coord_in_tile against the oracle: " + where(c));
    }

    // Closed: vertices, edge midpoints of both faces and face centers are in
    const auto &v = tile.vertices_;
    const std::size_t n = v.size() / 2;
    for (const auto &vertex : v)
      require(tile.coord_in_tile(vertex), "vertex not in tile: " + where(c));
    for (std::size_t i = 0; i < n; ++i) {
      require(tile.coord_in_tile((v[i] + v[(i + 1) % n]) / 2),
              "bottom edge midpoint: " + where(c));
      require(tile.coord_in_tile((v[n + i] + v[n + (i + 1) % n]) / 2),
              "top edge midpoint: " + where(c));
      require(tile.coord_in_tile((v[i] + v[n + i]) / 2),
              "height edge midpoint: " + where(c));
    }
  }
  require(1000 < checked, "too few decided points");
}

// Bin of a point in the tile frame: 4 height bins times face bins of equal
// area (box: 4 x 4 cells; triangle: 4 midpoint sub-triangles; hexagon: 6
// sectors)
int bin_of(const Prism &p, const V3 &q) {
  const int z_bin = std::clamp(
      static_cast<int>((q.z + p.half_height) / (2 * p.half_height) * 4), 0, 3);
  int face_bin = 0, face_bins = 1;
  switch (p.shape) {
  case TILE_SHAPE::BOX: {
    const int i = std::clamp(
        static_cast<int>((q.x + p.half_width) / (2 * p.half_width) * 4), 0, 3);
    const int j = std::clamp(
        static_cast<int>((q.y + p.half_depth) / (2 * p.half_depth) * 4), 0, 3);
    face_bin = 4 * i + j;
    face_bins = 16;
    break;
  }
  case TILE_SHAPE::TRIANGULAR_PRISM: {
    // q = V1 + a (V0 - V1) + b (V2 - V1) in the right triangle V0 = (w, d),
    // V1 = (-w, d), V2 = (-w, -d); the midpoint subdivision gives the corner
    // triangles at V1, V0, V2 and the middle one, of equal area
    const real a = (q.x + p.half_width) / (2 * p.half_width);
    const real b = (p.half_depth - q.y) / (2 * p.half_depth);
    face_bin = a + b <= 0.5L ? 0 : 0.5L <= a ? 1 : 0.5L <= b ? 2 : 3;
    face_bins = 4;
    break;
  }
  default: {
    real angle = std::atan2(q.y, q.x);
    if (angle < 0)
      angle += 2 * std::numbers::pi_v<real>;
    face_bin = std::clamp(
        static_cast<int>(angle / (std::numbers::pi_v<real> / 3)), 0, 5);
    face_bins = 6;
  }
  }
  return z_bin * face_bins + face_bin;
}

void test_sampling(std::mt19937 &gen) {
  for (const auto shape : SHAPES)
    for (const auto &sides : side_sets(shape, 1.)) {
      const TileCase c{
          shape, sides, {37, -61, 113}, construct_coord_3D(5, -7, 11)};
      const Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
      const Prism p = oracle(c);
      AnyRNG rng = seeded_rng(static_cast<rng_seed_t>(gen()));
      constexpr nodeidx_t count = 96000;
      const auto coords = tile.generate_coords_in_tile(17, count, rng);
      require(coords.size() == count, "sample count: " + where(c));

      const int bins = shape == TILE_SHAPE::BOX                ? 64
                       : shape == TILE_SHAPE::TRIANGULAR_PRISM ? 16
                                                               : 24;
      std::vector<long> hist(static_cast<std::size_t>(bins), 0);
      for (nodeidx_t k = 0; k < count; ++k) {
        const auto &[index, coord] = coords[static_cast<std::size_t>(k)];
        require(index == 17 + k, "sample index: " + where(c));
        require(tile.coord_in_tile(coord), "sample not in tile: " + where(c));
        const V3 q = p.local(geometry3d_test::from(coord));
        require(-1e-9L <= p.slack(q), "sample outside oracle: " + where(c));
        ++hist[static_cast<std::size_t>(bin_of(p, q))];
      }

      // Chi-squared with bins - 1 degrees of freedom; the bound is far in the
      // tail (p < 1e-6 for up to 63 degrees of freedom)
      const real expected = static_cast<real>(count) / bins;
      real chi2 = 0;
      for (const auto h : hist)
        chi2 += (h - expected) * (h - expected) / expected;
      require(chi2 < 3 * bins + 40,
              "not uniform (chi2 " + std::to_string(static_cast<double>(chi2)) +
                  "): " + where(c));
    }
}

void test_sampling_rotation() {
  for (const auto shape : SHAPES)
    for (const auto &sides : side_sets(shape, 1.)) {
      const TileCase still{shape, sides, {}, construct_coord_3D(3, 1, -2)};
      const Tile<Coord3D> t0(shape, still.center, sides, {});
      const Prism p0 = oracle(still);
      for (const std::vector<space_t> &angles :
           {std::vector<space_t>{90}, {37, -61, 113}, {180, 90, -90}}) {
        const TileCase turned{shape, sides, angles, still.center};
        const Tile<Coord3D> t1(shape, turned.center, sides, angles);
        const Prism p1 = oracle(turned);
        AnyRNG rng0 = seeded_rng(42);
        AnyRNG rng1 = seeded_rng(42);
        const auto c0 = t0.generate_coords_in_tile(0, 500, rng0);
        const auto c1 = t1.generate_coords_in_tile(0, 500, rng1);
        for (std::size_t k = 0; k < c0.size(); ++k) {
          const V3 q0 = p0.local(geometry3d_test::from(c0[k].second));
          const V3 q1 = p1.local(geometry3d_test::from(c1[k].second));
          require(geometry3d_test::norm(q0 - q1) <= 1e-12L,
                  "sample depends on the rotation: " + where(turned));
        }
      }
    }
}

void test_projection(const std::vector<TileCase> &cases, std::mt19937 &gen) {
  std::uniform_real_distribution<real> unit(-1, 1);
  for (const auto &c : cases) {
    const Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
    const Prism p = oracle(c);
    const real tol = 1e3L * tolerance(p);
    const real radius = p.radius();
    for (int k = 0; k < 100; ++k) {
      const V3 q{unit(gen) * radius * 2, unit(gen) * radius * 2,
                 unit(gen) * radius * 2};
      const V3 world = p.world(q);
      const V3 projected = geometry3d_test::from(
          tile.project_point_to_surface(geometry3d_test::to_coord(world)));
      const V3 local = p.local(projected);
      require(std::fabs(p.slack(local)) <= tol,
              "projection not on the surface: " + where(c));
      require(std::fabs(geometry3d_test::norm(projected - world) -
                        p.distance_to_surface(q)) <= tol,
              "projection not the closest surface point: " + where(c));
    }
  }
}

// The center of a ball of radius 1e-4 that reaches up to `depth` past the top
// edge of a box of side 1e-3, 2.1e-8 from the box's corner: the squared
// distance from that center to the box surface is exact up to rounding (the
// projection is not moved to the vertex), which the ball tile filters rely on
void test_projection_near_edge() {
  const double side = 1e-3;
  const double radius = side / 10;
  const double outside = 1e-10;      // beyond the face x = side
  const double from_vertex = 2.1e-8; // along y from the corner (side, side)
  TileVertices<Coord3D> vertices;
  const double xs[4] = {0, side, side, 0};
  const double ys[4] = {0, 0, side, side};
  for (int level = 0; level < 2; ++level)
    for (vertidx_t i = 0; i < 4; ++i)
      vertices.push_back(construct_coord_3D(xs[i], ys[i], level * side));

  for (const double depth : {1e-8, 1e-10, 1e-12, 0.}) {
    // Distance `radius - depth` from the edge x = z = side
    const double distance = radius - depth;
    const double height = std::sqrt(distance * distance - outside * outside);
    const Coord3D point =
        construct_coord_3D(side + outside, side - from_vertex, side + height);
    const Coord3D projected = project_point_to_prism_surface(point, vertices);
    require(std::fabs(distance2(point, projected) - distance * distance) <=
                64 * SP_EPSILON * side * side,
            "projection near a box edge is exact, depth " + label(depth));
  }
}

void test_support(const std::vector<TileCase> &cases, std::mt19937 &gen) {
  std::normal_distribution<real> normal(0, 1);
  for (const auto &c : cases) {
    const Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
    const Prism p = oracle(c);
    const auto vertices = p.vertices_world();
    for (int k = 0; k < 20; ++k) {
      const V3 dir{normal(gen), normal(gen), normal(gen)};
      real best = -std::numeric_limits<real>::max();
      for (const auto &v : vertices)
        best = std::max(best, geometry3d_test::dot(v, dir));
      const V3 s =
          geometry3d_test::from(tile.support(geometry3d_test::to_coord(dir)));
      require(std::fabs(geometry3d_test::dot(s, dir) - best) <=
                  tolerance(p) * 1e2L * geometry3d_test::norm(dir),
              "support not the farthest vertex: " + where(c));
    }
  }
}

// Volume of a prism tile: face area times height, from triple products of
// its bottom edges and height edge
real prism_volume(const Tile<Coord3D> &tile) {
  const auto &v = tile.vertices_;
  const std::size_t n = v.size() / 2;
  const V3 height = geometry3d_test::from(v[n]) - geometry3d_test::from(v[0]);
  real twice_area_volume = 0;
  // Fan of the face from vertex 0 (convex)
  for (std::size_t i = 1; i + 1 < n; ++i) {
    const V3 a = geometry3d_test::from(v[i]) - geometry3d_test::from(v[0]);
    const V3 b = geometry3d_test::from(v[i + 1]) - geometry3d_test::from(v[0]);
    const V3 cross{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                   a.x * b.y - a.y * b.x};
    twice_area_volume += geometry3d_test::dot(cross, height);
  }
  return twice_area_volume / 2;
}

// Leaves reached from the root: index = mixed-radix number of the partitions
void check_indices(const Tile<Coord3D> &tile, const tileidx_t prefix,
                   const std::string &where_) {
  if (tile.sub_tiles_.empty()) {
    require(tile.index_ == prefix, "leaf index: " + where_);
    return;
  }
  const auto branches = static_cast<tileidx_t>(tile.sub_tiles_.size());
  for (tileidx_t p = 0; p < branches; ++p)
    check_indices(tile.sub_tiles_[static_cast<std::size_t>(p)],
                  prefix * branches + p, where_);
}

// Splitting under random rotations: leaf counts and indices, the partition
// order (face part, then lower and upper half), orientation, enclosing
// spheres, leaves inside the parent, volumes adding up and every point of the
// parent in some leaf; the leaves of a turned tile are the turned leaves
void test_split(const std::vector<TileCase> &cases, std::mt19937 &gen) {
  std::uniform_real_distribution<real> unit(-1, 1);
  for (std::size_t k = 0; k < cases.size(); k += 3) {
    const auto &c = cases[k];
    const Prism p = oracle(c);
    const real tol = 1e3L * tolerance(p);
    const TileCase still{c.shape, c.sides, {}, c.center};
    const Prism p0 = oracle(still);
    for (split_t splits = 1; splits <= 3; ++splits) {
      const std::string at = where(c) + " splits " + std::to_string(splits);
      Tile<Coord3D> tile(c.shape, c.center, c.sides, c.angles);
      Tile<Coord3D> tile0(c.shape, c.center, c.sides, {});
      tile.split(splits, true);
      tile0.split(splits, true);

      const auto leaves = compute_leaves_count<Coord3D>(splits, c.shape);
      require(std::cmp_equal(tile.leaf_tiles_.size(), leaves),
              "leaf count: " + at);
      check_indices(tile, 0, at);

      // Lower half before upper half at the first level
      for (std::size_t part = 0; part < tile.sub_tiles_.size(); part += 2)
        require(p.local(geometry3d_test::from(
                            tile.sub_tiles_[part].c_radius_.origin_))
                        .z <
                    p.local(geometry3d_test::from(
                                tile.sub_tiles_[part + 1].c_radius_.origin_))
                        .z,
                "lower half first: " + at);

      real volume = 0;
      for (std::size_t i = 0; i < tile.leaf_tiles_.size(); ++i) {
        const auto *leaf = tile.leaf_tiles_[i];
        require(leaf != nullptr && leaf->index_ == static_cast<tileidx_t>(i),
                "leaf registration: " + at);
        require(leaf->shape_ == (c.shape == TILE_SHAPE::BOX
                                     ? TILE_SHAPE::BOX
                                     : TILE_SHAPE::TRIANGULAR_PRISM),
                "leaf shape: " + at);
        const real leaf_volume = prism_volume(*leaf);
        require(0 < leaf_volume, "leaf orientation: " + at);
        volume += leaf_volume;
        require(leaf->coord_in_tile(leaf->c_radius_.origin_),
                "leaf center outside the leaf: " + at);
        for (const auto &v : leaf->vertices_) {
          require(distance2(v, leaf->c_radius_.origin_) <=
                      leaf->c_radius_.radius2_,
                  "vertex outside the leaf sphere: " + at);
          require(-tol <= p.slack(p.local(geometry3d_test::from(v))),
                  "leaf outside the parent: " + at);
          require(leaf->coord_in_tile(v), "leaf vertex not in leaf: " + at);
        }
        // The turned tile's leaf is the unturned tile's leaf, turned
        const auto *leaf0 = tile0.leaf_tiles_[i];
        for (std::size_t v = 0; v < leaf->vertices_.size(); ++v)
          require(geometry3d_test::norm(
                      p.local(geometry3d_test::from(leaf->vertices_[v])) -
                      p0.local(geometry3d_test::from(leaf0->vertices_[v]))) <=
                      tol,
                  "leaves depend on the rotation: " + at);
      }
      require(std::fabs(volume - prism_volume(tile)) <=
                  1e-9L * prism_volume(tile),
              "leaf volumes: " + at);

      for (int sample = 0; sample < 200; ++sample) {
        const V3 q{unit(gen) * p.radius(), unit(gen) * p.radius(),
                   unit(gen) * p.radius()};
        if (!(tol < p.slack(q)))
          continue;
        const auto coord = geometry3d_test::to_coord(p.world(q));
        bool covered = false;
        for (const auto *leaf : tile.leaf_tiles_)
          covered |= leaf->coord_in_tile(coord);
        require(covered, "point of the tile in no leaf: " + at);
      }
    }
  }
}

void test_leaves() {
  const struct {
    TILE_SHAPE shape;
    tileidx_t first;
    tileidx_t radix;
    split_t max;
  } expected[] = {{TILE_SHAPE::BOX, 8, 8, 10},
                  {TILE_SHAPE::TRIANGULAR_PRISM, 4, 4, 15},
                  {TILE_SHAPE::HEXAGONAL_PRISM, 12, 4, 14}};
  for (const auto &e : expected) {
    require(compute_leaves_count<Coord3D>(0, e.shape) == 1,
            "no split: " + name(e.shape));
    require(get_possible_sub_tile_branches<Coord3D>(0, e.shape).empty(),
            "no branches: " + name(e.shape));
    tileidx_t leaves = e.first;
    for (split_t s = 1; s <= e.max; ++s) {
      const auto branches = get_possible_sub_tile_branches<Coord3D>(s, e.shape);
      require(branches.size() == s && branches[0] == e.first,
              "branches: " + name(e.shape));
      for (std::size_t level = 1; level < branches.size(); ++level)
        require(branches[level] == e.radix, "branch radix: " + name(e.shape));
      if (1 < s)
        leaves *= e.radix;
      require(compute_leaves_count<Coord3D>(s, e.shape) == leaves,
              "leaf count: " + name(e.shape) + " splits " + std::to_string(s));
    }
    require(max_splits<Coord3D>(e.shape) == e.max,
            "max_splits: " + name(e.shape));
  }

  // About 100 nodes per leaf in one tile, away from exact powers
  require(compute_minimal_splits<Coord3D>(6500, 1, 100, TILE_SHAPE::BOX) == 2,
          "minimal splits box");
  require(compute_minimal_splits<Coord3D>(1700, 1, 100,
                                          TILE_SHAPE::TRIANGULAR_PRISM) == 2,
          "minimal splits triangular prism");
  require(compute_minimal_splits<Coord3D>(5000, 1, 100,
                                          TILE_SHAPE::HEXAGONAL_PRISM) == 2,
          "minimal splits hexagonal prism");
  require(compute_minimal_splits<Coord3D>(50, 1, 100, TILE_SHAPE::BOX) == 0,
          "minimal splits below one leaf");
}
} // namespace

int main() {
  std::mt19937 gen(20261129);
  const auto cases = random_cases(gen, 12);

  test_validation();
  test_length_forms();
  test_vertices(cases);
  test_z_rotation_as_2d();
  test_coord_in_tile(cases, gen);
  test_sampling(gen);
  test_sampling_rotation();
  test_projection(cases, gen);
  test_projection_near_edge();
  test_support(cases, gen);
  test_split(cases, gen);
  test_leaves();

  std::printf("tiles3d_test passed (%zu tile cases)\n", cases.size());
  return 0;
}
