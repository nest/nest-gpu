/*
 *  masks3d_test.cpp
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

// 3D masks (sphere, spherical shell, ellipsoid, parallelepiped, tetrahedron):
//   test_registry        the Coord3D registry builds the 3D shapes (anchor,
//                        bounding sphere, helpers); 2D and 3D names fail in
//                        the other dimension's registry
//   test_validation      parameter counts and values (flat cells), messages
//   test_node_tests      coord_in_mask (one node and node pairs) against the
//                        exact membership in long double (distance, quadratic
//                        form, cell coordinates), outside a rounding band
//                        (of both spheres for the shell)
//   test_small_in_tile   masks far smaller than a tile, inside it: the tile
//                        and its leaf holding the anchor overlap
//   test_shell_tiles     tile_overlap of a spherical shell for tiles whose
//                        vertices all lie in it while they cross the hole (not
//                        FULL), inside the hole, holding the center; without
//                        a hole it equals the sphere
//   test_within_wrap     the edge-wrap reach checks (centered sphere, bounding
//                        spheres of the other shapes with offsets; a centered
//                        shell is not exempt like the sphere)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "creator_registry.h"
#include "mask.h"
#include "mask_creators.h"
#include "tile.h"
#include "type_erasure_helpers.h"

#include "geometry3d_test_helpers.h"
#include "geometry_oracle.h"

using namespace sapi;
using geometry3d_test::real;
using geometry3d_test::V3;
using geometry_test::MaskDef;
using geometry_test::require;

namespace {
template <typename F>
void expect_rejected(F f, const std::string &message, const std::string &what) {
  try {
    f();
  } catch (const std::invalid_argument &e) {
    require(std::string(e.what()).starts_with(message),
            what + ": message \"" + e.what() + "\"");
    return;
  }
  require(false, what + ": accepted");
}

void test_registry() {
  CreatorRegistry<Mask<Coord3D>> registry;
  initialize_mk_registry(registry);
  const auto sphere =
      registry.get_creator("spherical")->create({1, 2, 3}, {0.5}, {0.1, 0, -1});
  require(sphere.shape_ == MASK_SHAPE::SPHERICAL &&
              sphere.anchor_ == construct_coord_3D(1.1, 2, 2) &&
              sphere.bounding_disk_.origin_ == sphere.anchor_ &&
              sphere.bounding_disk_.radius2_ == 0.25 &&
              sphere.helper_vectors_.empty() && sphere.helper_scalars_.empty(),
          "spherical mask from the registry");

  const auto shell = registry.get_creator("spherical_shell")
                         ->create({1, 2, 3}, {0.5, 1.5}, {0, 0.25, 0});
  require(
      shell.shape_ == MASK_SHAPE::SPHERICAL_SHELL &&
          shell.anchor_ == construct_coord_3D(1, 2.25, 3) &&
          shell.bounding_disk_.origin_ == shell.anchor_ &&
          shell.bounding_disk_.radius2_ == 2.25 &&
          shell.bounding_disk_.radius_ == 1.5 &&
          shell.helper_vectors_.empty() && shell.helper_scalars_.size() == 2 &&
          shell.helper_scalars_[0] == 0.25 && shell.helper_scalars_[1] == 0.5,
      "spherical_shell mask from the registry");

  const auto ellipsoid =
      registry.get_creator("ellipsoidal")->create({1, 2, 3}, {3, 1, 2}, {});
  require(ellipsoid.shape_ == MASK_SHAPE::ELLIPSOIDAL &&
              ellipsoid.bounding_disk_.origin_ == ellipsoid.anchor_ &&
              ellipsoid.bounding_disk_.radius2_ == 9 &&
              ellipsoid.helper_vectors_.size() == 1 &&
              ellipsoid.helper_vectors_[0] == construct_coord_3D(9, 1, 4),
          "unturned ellipsoidal mask from the registry");
  const auto turned =
      registry.get_creator("ellipsoidal")->create({}, {3, 1, 2, 0, 0, 30}, {});
  const auto rows = create_rotation_3D(0, 0, 30);
  require(turned.helper_vectors_.size() == 4 &&
              turned.helper_vectors_[1] == rows[0] &&
              turned.helper_vectors_[2] == rows[1] &&
              turned.helper_vectors_[3] == rows[2],
          "turned ellipsoid stores its rotation rows");

  const auto box = registry.get_creator("parallelepiped")
                       ->create({1, 0, 0}, {1, 0, 0, 0, 2, 0, 0, 0, 3}, {});
  // The sphere through the corners, widened like the parallelogram's
  require(box.shape_ == MASK_SHAPE::PARALLELEPIPED &&
              box.bounding_disk_.origin_ == box.anchor_ &&
              box.bounding_disk_.radius2_ ==
                  14 * (1 + 2 * EXACT_FILTER_REL_TOL) &&
              box.helper_vectors_.size() == 4 &&
              box.helper_vectors_[0] == construct_coord_3D(1, 2, 3) &&
              box.helper_vectors_[3] == construct_coord_3D(0, 0, 6) &&
              box.helper_scalars_.size() == 2 && box.helper_scalars_[0] == 48,
          "parallelepiped mask from the registry");

  const auto tetrahedron =
      registry.get_creator("tetrahedral")
          ->create({1, 1, 1}, {2, 0, 0, 0, 2, 0, 0, 0, 2}, {});
  // The circumcenter (1, 1, 1) of the corner tetrahedron lies outside it:
  // its smallest sphere is the circumcircle of the far face, centered at
  // (2/3, 2/3, 2/3) from the anchor vertex with radius^2 8/3 (widened)
  require(tetrahedron.shape_ == MASK_SHAPE::TETRAHEDRAL &&
              tetrahedron.anchor_ == construct_coord_3D(1, 1, 1) &&
              std::fabs(tetrahedron.bounding_disk_.radius2_ -
                        8. / 3 * (1 + 2 * EXACT_FILTER_REL_TOL)) < 1e-12 &&
              std::sqrt(distance2(tetrahedron.bounding_disk_.origin_,
                                  construct_coord_3D(5. / 3, 5. / 3, 5. / 3))) <
                  1e-12 &&
              tetrahedron.helper_vectors_.size() == 3 &&
              tetrahedron.helper_scalars_.size() == 2,
          "tetrahedral mask from the registry");

  expect_rejected([&] { registry.get_creator("circular"); },
                  "Unknown name \"circular\"", "2D name in the 3D registry");
  CreatorRegistry<Mask<Coord2D>> registry2d;
  initialize_mk_registry(registry2d);
  expect_rejected([&] { registry2d.get_creator("spherical"); },
                  "Unknown name \"spherical\"", "3D name in the 2D registry");
  expect_rejected([&] { registry.get_creator("annular"); },
                  "Unknown name \"annular\"", "annulus in the 3D registry");
  expect_rejected([&] { registry2d.get_creator("spherical_shell"); },
                  "Unknown name \"spherical_shell\"",
                  "spherical shell in the 2D registry");
}

void test_validation() {
  const auto build = [](const std::vector<space_t> &params) {
    return construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL, {}, params, {});
  };
  expect_rejected([&] { build({}); }, "Invalid spherical mask params vector",
                  "no radius");
  expect_rejected([&] { build({1, 2}); },
                  "Invalid spherical mask params vector", "two radii");
  expect_rejected([&] { build({-1}); }, "Invalid spherical mask param",
                  "negative radius");
  expect_rejected([&] { build({0}); }, "Invalid spherical mask param",
                  "zero radius");
  expect_rejected(
      [&] { construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL, {1, 2}, {1}, {}); },
      "Invalid mask origin vector", "2D origin");

  const auto make = [](const MASK_SHAPE shape,
                       const std::vector<space_t> &params) {
    return [shape, params] { construct_mask<Coord3D>(shape, {}, params, {}); };
  };
  const auto shell = MASK_SHAPE::SPHERICAL_SHELL;
  expect_rejected(make(shell, {1}),
                  "Invalid spherical_shell mask params vector", "one radius");
  expect_rejected(make(shell, {0.5, 1, 2}),
                  "Invalid spherical_shell mask params vector", "three radii");
  expect_rejected(make(shell, {-0.5, 1}), "Invalid spherical_shell mask radii",
                  "negative inner radius");
  expect_rejected(make(shell, {1, 1}), "Invalid spherical_shell mask radii",
                  "inner radius equal to the outer one");
  expect_rejected(make(shell, {2, 1}), "Invalid spherical_shell mask radii",
                  "inner radius beyond the outer one");
  expect_rejected(make(shell, {0, 1e-9}), "Invalid spherical_shell mask radii",
                  "outer radius almost zero");
  make(shell, {0, 1})();

  const auto ell = MASK_SHAPE::ELLIPSOIDAL;
  expect_rejected(make(ell, {1, 2}), "Invalid ellipsoidal mask params vector",
                  "two semi-axes");
  expect_rejected(make(ell, {1, 2, 3, 0, 0, 0, 0}),
                  "Invalid ellipsoidal mask params vector", "four angles");
  expect_rejected(make(ell, {1, -2, 3}), "Invalid ellipsoidal mask axes",
                  "negative semi-axis");
  expect_rejected(make(ell, {1, 2, 0}), "Invalid ellipsoidal mask axes",
                  "zero semi-axis");

  for (const auto &[shape, name] :
       {std::pair{MASK_SHAPE::PARALLELEPIPED, std::string("parallelepiped")},
        std::pair{MASK_SHAPE::TETRAHEDRAL, std::string("tetrahedral")}}) {
    expect_rejected(make(shape, {1, 0, 0, 0, 1, 0}),
                    "Invalid " + name + " mask params vector", "two vectors");
    expect_rejected(make(shape, {1, 0, 0, 0, 1, 0, 0, 0, 1, 1}),
                    "Invalid " + name + " mask params vector", "ten params");
    // Coplanar edges (the third the sum of the others) and a slab far
    // thinner than the rounding of its determinant
    expect_rejected(make(shape, {1, 0, 0, 0, 1, 0, 1, 1, 0}),
                    "Invalid " + name + " mask vectors", name + " coplanar");
    expect_rejected(make(shape, {1, 0, 0, 0, 1, 0, 0.3, 0.2, 1e-17}),
                    "Invalid " + name + " mask vectors", name + " flat");
    expect_rejected(make(shape, {0, 0, 0, 0, 0, 0, 0, 0, 0}),
                    "Invalid " + name + " mask vectors", name + " zero");
    // One null edge next to two fair ones, in each position: the
    // determinant is exactly 0
    for (std::size_t first = 0; first < 9; first += 3) {
      std::vector<space_t> params{1, 0.2, 0, -0.3, 1, 0.1, 0.1, 0.2, 1};
      std::fill_n(params.begin() + static_cast<std::ptrdiff_t>(first), 3, 0.);
      expect_rejected(make(shape, params), "Invalid " + name + " mask vectors",
                      name + " null edge " + std::to_string(first / 3));
    }
    construct_mask<Coord3D>(shape, {}, {1, 0, 0, 0, 1, 0, 0.3, 0.2, 1e-3}, {});
  }
}

// Exact membership of displacement d from the anchor, in long double: 1
// inside, -1 outside, 0 within a relative band of the boundary
int exact_membership(const MaskDef &def, const V3 &d) {
  constexpr real band = 1e-9;
  std::vector<real> p(def.params.begin(), def.params.end());
  const auto classify = [](const real value) {
    return value < 1 - band ? 1 : value > 1 + band ? -1 : 0;
  };
  switch (def.shape) {
  case MASK_SHAPE::SPHERICAL:
    return classify(geometry3d_test::norm(d) / p[0]);
  case MASK_SHAPE::SPHERICAL_SHELL: {
    // Inside the outer sphere and outside the inner one (when there is one)
    const real n = geometry3d_test::norm(d);
    const int outer = classify(n / p[1]);
    const int inner = 0 < p[0] ? -classify(n / p[0]) : 1;
    return outer == 0 || inner == 0 ? 0 : outer == 1 && inner == 1 ? 1 : -1;
  }
  case MASK_SHAPE::ELLIPSOIDAL: {
    p.resize(6, 0);
    const auto rows = geometry3d_test::rotation_rows(p[3], p[4], p[5]);
    real form = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      const real q = geometry3d_test::dot(rows[k], d) / p[k];
      form += q * q;
    }
    return classify(std::sqrt(form));
  }
  default: {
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
    real reach;
    if (def.shape == MASK_SHAPE::PARALLELEPIPED)
      reach = std::max({std::fabs(c[0]), std::fabs(c[1]), std::fabs(c[2])});
    else
      reach = std::max({1 - c[0], 1 - c[1], 1 - c[2], c[0] + c[1] + c[2]});
    return classify(reach);
  }
  }
}

// Masks of size s, as in exact_geometry3d_test
std::vector<MaskDef> mask_defs(const space_t s) {
  return {{MASK_SHAPE::SPHERICAL, {s}},
          {MASK_SHAPE::SPHERICAL_SHELL, {0.45 * s, s}},
          {MASK_SHAPE::SPHERICAL_SHELL, {0, 0.7 * s}},
          {MASK_SHAPE::ELLIPSOIDAL, {s, 0.6 * s, 0.35 * s}},
          {MASK_SHAPE::ELLIPSOIDAL, {s, 0.5 * s, 0.8 * s, 25, -40, 70}},
          {MASK_SHAPE::PARALLELEPIPED,
           {0.6 * s, 0.1 * s, 0, -0.2 * s, 0.5 * s, 0.1 * s, 0.1 * s, -0.1 * s,
            0.4 * s}},
          {MASK_SHAPE::TETRAHEDRAL,
           {s, 0.1 * s, 0, 0.2 * s, 0.9 * s, -0.1 * s, -0.1 * s, 0.3 * s,
            0.8 * s}}};
}

void test_node_tests(std::mt19937 &gen) {
  std::uniform_real_distribution<space_t> unit(-1, 1);
  for (const space_t size : {1e-3, 0.5, 7.})
    for (const auto &def : mask_defs(size)) {
      const std::string name = MASK_SHAPE_NAMES[uint8_t(def.shape)];
      const Coord3D anchor = construct_coord_3D(0.3, -1.2, 2.5);
      const auto mask = construct_mask<Coord3D>(
          def.shape, {anchor.x_, anchor.y_, anchor.z_}, def.params, {});
      const auto blueprint =
          construct_mask<Coord3D>(def.shape, {}, def.params, {0.1, 0, -0.2});
      // Displacements from the anchor in a cube around the bounding sphere
      const Coord3D center = mask.bounding_disk_.origin_ - mask.anchor_;
      const space_t reach = 1.3 * std::sqrt(mask.bounding_disk_.radius2_);
      int inside = 0;
      for (int k = 0; k < 4000; ++k) {
        const Coord3D d =
            center +
            construct_coord_3D(unit(gen), unit(gen), unit(gen)) * reach;
        const int m = exact_membership(def, geometry3d_test::from(d));
        inside += m == 1;
        if (m != 0) {
          require(mask.coord_in_mask(anchor + d).first == (m == 1),
                  name + " one-node test");
          const Coord3D a = construct_coord_3D(unit(gen), unit(gen), unit(gen));
          require(blueprint.coord_in_mask(a, a + blueprint.anchor_ + d).first ==
                      (m == 1),
                  name + " node-pair test");
        }
      }
      require(40 < inside && inside < 3960,
              name + " degenerate node test: " + std::to_string(inside));
    }
}

void test_small_in_tile() {
  for (const auto shape : {TILE_SHAPE::BOX, TILE_SHAPE::TRIANGULAR_PRISM,
                           TILE_SHAPE::HEXAGONAL_PRISM}) {
    Tile<Coord3D> tile(shape, construct_coord_3D(1, 2, 3), {2, 2},
                       {20, -30, 40});
    tile.split(2, true);
    const Coord3D anchor = tile.leaf_tiles_[3]->c_radius_.origin_;
    for (const auto &def : mask_defs(1e-3)) {
      const std::string name = MASK_SHAPE_NAMES[uint8_t(def.shape)];
      const auto mask = construct_mask<Coord3D>(
          def.shape, {anchor.x_, anchor.y_, anchor.z_}, def.params, {});
      require(mask.tile_overlap(tile) == OVERLAP_LEVEL::PARTIAL,
              "small " + name + " mask inside a tile");
      const auto leaves = mask.get_overlapping_leaf_sub_tiles(tile);
      require(std::find(leaves.begin(), leaves.end(), tile.leaf_tiles_[3]) !=
                  leaves.end(),
              "leaf holding a small " + name + " mask");
      require(mask.overlap_with_tile_surface(tile),
              "anchor in tile accept of the " + name + " surface test");
    }
  }
}

Tile<Coord3D> cube(const space_t x, const space_t y, const space_t z,
                   const space_t side) {
  return Tile<Coord3D>(TILE_SHAPE::BOX, construct_coord_3D(x, y, z), {side},
                       {});
}

void test_shell_tiles() {
  // Hole at the origin, shell 0.5 <= r <= 1.6
  const auto shell =
      construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL_SHELL, {}, {0.5, 1.6}, {});
  // Vertices between 0.69 and 1.33 away, but the face center (0.4, 0, 0)
  // lies in the hole: not FULL
  require(shell.tile_overlap(cube(0.8, 0, 0, 0.8)) == OVERLAP_LEVEL::PARTIAL,
          "shell: cube crossing the hole with every vertex in the shell");
  require(shell.tile_overlap(cube(1.1, 0, 0, 0.4)) == OVERLAP_LEVEL::FULL,
          "shell: cube wholly in the shell");
  require(shell.tile_overlap(cube(0, 0, 0, 4)) == OVERLAP_LEVEL::PARTIAL,
          "shell: cube holding the center and the shell");
  require(shell.tile_overlap(cube(1.6, 0, 0, 1)) == OVERLAP_LEVEL::PARTIAL,
          "shell: cube straddling the outer sphere");
  require(shell.tile_overlap(cube(0.1, 0.05, 0, 0.2)) == OVERLAP_LEVEL::NONE,
          "shell: cube inside the hole");
  require(shell.tile_overlap(cube(3, 0, 0, 1)) == OVERLAP_LEVEL::NONE,
          "shell: cube beyond the outer sphere");

  // Without a hole the shell is the sphere of its outer radius. Tile is
  // move-only, so no initializer list
  std::vector<Tile<Coord3D>> tiles;
  for (const auto &[x, y, z, side] :
       {std::array<space_t, 4>{0, 0, 0, 1},
        std::array<space_t, 4>{1.1, 1.5, 0, 1},
        std::array<space_t, 4>{1, 0.5, 0.3, 2},
        std::array<space_t, 4>{3, 0, 0, 1},
        std::array<space_t, 4>{-0.8, 0.4, 0, 0.3}})
    tiles.emplace_back(cube(x, y, z, side));
  for (const space_t r : {0.35, 1., 1.5})
    for (const auto &c : {std::array<space_t, 3>{0, 0, 0},
                          std::array<space_t, 3>{0.5, -0.3, 0.2}}) {
      const std::vector<space_t> origin(c.begin(), c.end());
      const auto ball = construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL_SHELL,
                                                origin, {0, r}, {});
      const auto sphere =
          construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL, origin, {r}, {});
      for (const auto &tile : tiles)
        require(ball.tile_overlap(tile) == sphere.tile_overlap(tile),
                "shell without a hole against the sphere");
    }
}

void test_within_wrap() {
  WrapGeometry<Coord3D> wg{.periods_ = {construct_coord_3D(4, 0, 0),
                                        construct_coord_3D(0, 3, 0),
                                        construct_coord_3D(0, 0, 5)},
                           .staggers_ = {0, 0, 0}};
  const auto sphere = [](const space_t r) {
    return construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL, {}, {r}, {});
  };
  require(sphere(1).within_wrap(wg), "small centered sphere wraps");
  // A centered ball is accepted up to two periods (ball_blueprint_within_wrap)
  require(sphere(5.5).within_wrap(wg), "centered sphere below two periods");
  require(!sphere(6.5).within_wrap(wg), "sphere beyond two periods");
  // A centered shell is not exempt: its bounding sphere within one period
  // (the y period 3 is the shortest)
  const auto shell = [](const space_t r_in, const space_t r_out) {
    return construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL_SHELL, {},
                                   {r_in, r_out}, {});
  };
  require(shell(0.5, 1.4).within_wrap(wg), "shell within a period");
  require(!shell(1, 3.1).within_wrap(wg), "centered shell beyond a period");

  // The other shapes: their bounding sphere, offset included, within one
  // period minus the rounding margin (the y period 3 is the shortest)
  const auto build = [](const MASK_SHAPE shape,
                        const std::vector<space_t> &params,
                        const std::vector<space_t> &offset) {
    return construct_mask<Coord3D>(shape, {}, params, offset);
  };
  require(build(MASK_SHAPE::ELLIPSOIDAL, {2.9, 0.5, 0.5}, {}).within_wrap(wg),
          "ellipsoid within a period");
  require(!build(MASK_SHAPE::ELLIPSOIDAL, {3.1, 0.5, 0.5}, {}).within_wrap(wg),
          "ellipsoid beyond a period");
  const std::vector<space_t> unit_edges{1, 0, 0, 0, 1, 0, 0, 0, 1};
  require(build(MASK_SHAPE::PARALLELEPIPED, unit_edges, {}).within_wrap(wg),
          "parallelepiped within a period");
  require(!build(MASK_SHAPE::PARALLELEPIPED, {2, 0, 0, 0, 2, 0, 0, 0, 2}, {})
               .within_wrap(wg),
          "parallelepiped beyond a period");
  // Bounding sphere center 0.5 and radius sqrt(0.75) along y from the anchor
  require(build(MASK_SHAPE::TETRAHEDRAL, unit_edges, {}).within_wrap(wg),
          "tetrahedron within a period");
  require(
      !build(MASK_SHAPE::TETRAHEDRAL, unit_edges, {0, 2, 0}).within_wrap(wg),
      "offset tetrahedron beyond a period");
}
} // namespace

int main() {
  std::mt19937 gen(31);
  test_registry();
  test_validation();
  test_node_tests(gen);
  test_small_in_tile();
  test_shell_tiles();
  test_within_wrap();
  std::printf("masks3d_test passed\n");
  return 0;
}
