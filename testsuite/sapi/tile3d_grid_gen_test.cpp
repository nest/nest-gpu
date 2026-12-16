/*
 *  tile3d_grid_gen_test.cpp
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

// 3D grids of prism tiles against an independent lattice (the 2D face lattice
// formulas, layers one height apart, turned by R = Rz Ry Rx built in long
// double, geometry3d_test_helpers.h):
//   test_lattice      indices, tile centers, every tile the oracle prism with
//                     the grid's angles plus the face offset (triangle
//                     partners 180, hexagons 30)
//   test_tessellation touching tiles are direct neighbors (both ways), an
//                     interior tile of a 3x3x3 box grid has 26 neighbors, no
//                     two tiles overlap (interior samples of one tile are in
//                     no other)
//   test_wrap         turned periods and staggers, wraps_ by the face parity,
//                     27 images per tile: translations by period sums, with
//                     those sums as displacements
//   test_rigid        the grid at any angles is the grid at 0 turned about the
//                     origin (tiles, images, neighborhoods, periods)
//   test_bounding     every tile's vertices in its leaf box, each tile once
//   test_dimensions   triangular prism grids even in x, hexagonal prism grids
//                     even in y (single-tile faces excepted), any z; message
//   test_odd_prisms   each odd triangular prism tile is its even partner
//                     reflected through their shared origin, at any angles
//   test_centered     centered_grid_origin puts the mean of the tile centroids
//                     at 0 for every shape, dimensions 1 to 7, random sides
//                     and angles

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "gf_creators.h"
#include "grid_centering.h"
#include "grid_generation.h"
#include "rng_creators.h"
#include "thread_aligned_array.h"
#include "tile.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry3d_test_helpers.h"
#include "geometry_oracle.h"

using namespace sapi;
using geometry3d_test::make_prism;
using geometry3d_test::real;
using geometry3d_test::V3;
using geometry_test::require;

namespace {
struct Registries {
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
};

struct GridCase {
  TILE_SHAPE shape;
  std::vector<space_t> sides;
  std::array<tileidx_t, 3> dims;
};

struct Built {
  GFCollection<Coord3D> gfc;
  TileGrid<Coord3D> grid;
};

const std::vector<space_t> GRID_ORIGIN{0.4, -1.3, 2.2};

const std::vector<GridCase> CASES{
    {TILE_SHAPE::BOX, {1}, {3, 3, 3}},
    {TILE_SHAPE::BOX, {1, 0.5, 0.8}, {3, 2, 4}},
    {TILE_SHAPE::TRIANGULAR_PRISM, {1, 0.6, 0.8}, {4, 3, 2}},
    {TILE_SHAPE::TRIANGULAR_PRISM, {0.5}, {2, 2, 3}},
    {TILE_SHAPE::TRIANGULAR_PRISM, {1, 2}, {1, 1, 3}},
    {TILE_SHAPE::HEXAGONAL_PRISM, {1, 0.8}, {3, 4, 2}},
    {TILE_SHAPE::HEXAGONAL_PRISM, {0.5}, {2, 2, 3}},
    {TILE_SHAPE::HEXAGONAL_PRISM, {1, 2}, {1, 1, 2}}};

const std::vector<std::vector<space_t>> ANGLES{{},
                                               {90},
                                               {37, -61, 113},
                                               {180, 90, -90},
                                               {0, 23, 0},
                                               {0, 0, -41},
                                               {271, 333, 7},
                                               {-200, 145, 60},
                                               {37.5, -12.25, 101.75}};

std::string name(const TILE_SHAPE shape) {
  return TILE_SHAPE_NAMES[uint8_t(shape)];
}

std::string where(const GridCase &c, const std::vector<space_t> &angles) {
  std::string s = name(c.shape) + " " + std::to_string(c.dims[0]) + "x" +
                  std::to_string(c.dims[1]) + "x" + std::to_string(c.dims[2]) +
                  " angles";
  for (const auto a : angles)
    s += " " + std::to_string(a);
  return s;
}

Built build(TAArray<GFCollection<Coord3D>> &gc_array, const Registries &reg,
            const GridCase &c, const std::vector<space_t> &angles) {
  Built b{construct_gf_collection<Coord3D>(
              GRID_ORIGIN, {c.dims[0], c.dims[1], c.dims[2]}, name(c.shape),
              c.sides, angles, reg.gscr, reg.socr, reg.ctcr),
          {}};
  gc_array.clone(b.gfc);
  b.grid = generate_tile_grid(gc_array);
  for (auto &position : b.grid.positions_)
    generate_grid_images(position, gc_array.get_local_thread_item());
  return b;
}

// Face lengths and height of the side lengths (one: every edge; two: the face
// edges and the height; three: both face edges and the height)
struct Lengths {
  real a, b, h;
};
Lengths lengths(const GridCase &c) {
  const auto &s = c.sides;
  if (s.size() == 1)
    return {s[0], s[0], s[0]};
  if (s.size() == 2)
    return {s[0], s[0], s[1]};
  return {s[0], s[1], s[2]};
}

// The lattice point of position (i, j, k) before the rotation
V3 lattice_point(const GridCase &c, const tileidx_t i, const tileidx_t j,
                 const tileidx_t k) {
  const Lengths l = lengths(c);
  const real z = l.h * k;
  switch (c.shape) {
  case TILE_SHAPE::BOX:
    return {l.a * i, l.b * j, z};
  case TILE_SHAPE::TRIANGULAR_PRISM:
    return {l.a * (i / 2), l.b * j, z};
  default: {
    const real column = std::sqrt(real(3)) * l.a;
    return {column * i + (j % 2 ? column / 2 : 0), real(1.5) * l.a * j, z};
  }
  }
}

V3 origin() { return {GRID_ORIGIN[0], GRID_ORIGIN[1], GRID_ORIGIN[2]}; }

std::array<real, 3> angle_triple(const std::vector<space_t> &angles) {
  std::array<real, 3> a{0, 0, 0};
  for (std::size_t i = 0; i < angles.size(); ++i)
    a[i] = angles[i];
  return a;
}

// R^T d for the long double R of the angles
V3 turn(const std::array<V3, 3> &rows, const V3 &d) {
  return rows[0] * d.x + rows[1] * d.y + rows[2] * d.z;
}

real scale(const GridCase &c) {
  const Lengths l = lengths(c);
  return 1e-12L * (10 + 4 * std::max({l.a, l.b, l.h}) *
                            std::max({c.dims[0], c.dims[1], c.dims[2]}));
}

real max_dev(const TileVertices<Coord3D> &a, const std::vector<V3> &b) {
  real d = 0;
  for (std::size_t v = 0; v < a.size(); ++v)
    d = std::max(d, geometry3d_test::norm(geometry3d_test::from(a[v]) - b[v]));
  return d;
}

void test_lattice(const Built &b, const GridCase &c,
                  const std::vector<space_t> &angles) {
  const std::string at = where(c, angles);
  const auto a = angle_triple(angles);
  const auto rows = geometry3d_test::rotation_rows(a[0], a[1], a[2]);
  require(std::cmp_equal(b.grid.positions_.size(),
                         c.dims[0] * c.dims[1] * c.dims[2]),
          "tile count: " + at);
  for (std::size_t t = 0; t < b.grid.positions_.size(); ++t) {
    const auto &pos = b.grid.positions_[t];
    const auto [i, j, k] = pos.position_;
    require(b.gfc.compute_index(pos.position_) == static_cast<tileidx_t>(t),
            "index: " + at);
    const V3 center = origin() + turn(rows, lattice_point(c, i, j, k));
    require(geometry3d_test::norm(
                geometry3d_test::from(pos.tile_.c_radius_.origin_) - center) <=
                scale(c),
            "tile center: " + at);

    real base = 0;
    if (c.shape == TILE_SHAPE::HEXAGONAL_PRISM)
      base = 30;
    if (c.shape == TILE_SHAPE::TRIANGULAR_PRISM && i % 2)
      base = 180;
    const auto prism = make_prism(
        c.shape, center, std::vector<real>(c.sides.begin(), c.sides.end()),
        {a[0] + base, a[1], a[2]});
    require(pos.tile_.shape_ == c.shape &&
                max_dev(pos.tile_.vertices_, prism.vertices_world()) <=
                    scale(c),
            "tile not the oracle prism: " + at);
  }
}

bool touching(const Tile<Coord3D> &a, const Tile<Coord3D> &b, const real tol) {
  for (const auto &u : a.vertices_)
    for (const auto &v : b.vertices_)
      if (std::sqrt(static_cast<real>(distance2(u, v))) <= tol)
        return true;
  return false;
}

AnyRNG seeded_rng(const rng_seed_t seed) {
  CreatorRegistry<AnyRNG> registry;
  initialize_rng_registry(registry);
  AnyRNG rng =
      registry.get_creator(RNG_NAMES_32BIT[uint8_t(RNG32::PCG)])->create();
  rng.seed({seed});
  return rng;
}

void test_tessellation(const Built &b, const GridCase &c,
                       const std::vector<space_t> &angles) {
  const std::string at = where(c, angles);
  const auto &positions = b.grid.positions_;
  for (std::size_t s = 0; s < positions.size(); ++s)
    for (std::size_t t = 0; t < positions.size(); ++t) {
      if (s == t)
        continue;
      if (touching(positions[s].tile_, positions[t].tile_, scale(c)))
        require(positions[s].in_neighborhood(static_cast<tileidx_t>(t), false),
                "touching tiles not neighbors: " + at);
      require(
          positions[s].in_neighborhood(static_cast<tileidx_t>(t), false) ==
              positions[t].in_neighborhood(static_cast<tileidx_t>(s), false),
          "neighborhood not symmetric: " + at);
    }

  if (c.shape == TILE_SHAPE::BOX && c.dims == std::array<tileidx_t, 3>{3, 3, 3})
    require(b.grid.positions_[13].direct_tile_neighborhood_.size() == 27,
            "interior box neighborhood: " + at);

  // Interior samples of each tile (pulled 2% towards its center) lie in no
  // other tile
  AnyRNG rng = seeded_rng(7);
  for (std::size_t s = 0; s < positions.size(); ++s) {
    const auto &tile = positions[s].tile_;
    for (const auto &[index, coord] :
         tile.generate_coords_in_tile(0, 20, rng)) {
      const Coord3D inner =
          tile.c_radius_.origin_ + (coord - tile.c_radius_.origin_) * 0.98;
      require(tile.coord_in_tile(inner), "sample outside its tile: " + at);
      for (std::size_t t = 0; t < positions.size(); ++t)
        require(t == s || !positions[t].tile_.coord_in_tile(inner),
                "tiles overlap: " + at);
    }
  }
}

void test_wrap(const Built &b, const GridCase &c,
               const std::vector<space_t> &angles) {
  const std::string at = where(c, angles);
  const auto a = angle_triple(angles);
  const auto rows = geometry3d_test::rotation_rows(a[0], a[1], a[2]);
  const Lengths l = lengths(c);
  const auto [nx, ny, nz] = c.dims;
  real px = l.a * nx, py = l.b * ny, sx = 0, sy = 0;
  bool wraps = true;
  if (c.shape == TILE_SHAPE::TRIANGULAR_PRISM) {
    px = l.a * nx / 2;
    wraps = nx % 2 == 0;
  } else if (c.shape == TILE_SHAPE::HEXAGONAL_PRISM) {
    px = std::sqrt(real(3)) * l.a * nx;
    py = real(1.5) * l.a * ny;
    sx = std::sqrt(real(3)) * l.a / 2;
    sy = l.a / 2;
    wraps = ny % 2 == 0;
  }
  const std::array<V3, 3> periods{turn(rows, {px, 0, 0}),
                                  turn(rows, {0, py, 0}),
                                  turn(rows, {0, 0, l.h * nz})};
  const auto wg = b.gfc.wrap_geometry();
  require(wg.wraps_ == wraps, "wraps_: " + at);
  for (int d = 0; d < 3; ++d)
    require(geometry3d_test::norm(geometry3d_test::from(wg.periods_[d]) -
                                  periods[d]) <= scale(c),
            "period: " + at);
  require(std::fabs(wg.staggers_[0] - sx) <= scale(c) &&
              std::fabs(wg.staggers_[1] - sy) <= scale(c) &&
              wg.staggers_[2] == 0,
          "staggers: " + at);
  if (!wraps)
    return;

  for (const auto &pos : b.grid.positions_) {
    require(pos.image_displacements_.size() == 27 &&
                pos.image_displacements_[0].is_null(),
            "image count: " + at);
    std::set<std::array<int, 3>> seen;
    // Slot 0 is the tile itself
    for (std::size_t k = 1; k < pos.image_displacements_.size(); ++k) {
      const V3 d = geometry3d_test::from(pos.image_displacements_[k]);
      // The displacement is a sum of periods with factors in {-1, 0, 1}
      std::array<int, 3> factors{};
      bool found = false;
      for (int u = -1; u <= 1 && !found; ++u)
        for (int v = -1; v <= 1 && !found; ++v)
          for (int w = -1; w <= 1 && !found; ++w)
            if (geometry3d_test::norm(d - (periods[0] * u + periods[1] * v +
                                           periods[2] * w)) <= scale(c)) {
              found = true;
              factors = {u, v, w};
              seen.insert(factors);
            }
      require(found, "image displacement not a period sum: " + at);
      // The grid stores no image tile: the tile the grid functors build at
      // the shifted lattice position must be this tile moved by d
      GridPosition<Coord3D> shifted = pos.position_;
      GridPositionParity<Coord3D> parity;
      for (std::size_t a = 0; a < 3; ++a) {
        shifted[a] += factors[a] * b.gfc.grid_dimensions_[a];
        parity[a] = evenTix(shifted[a]);
      }
      const auto image =
          b.gfc.create_tile(b.gfc.shift_origin(shifted, parity), parity);
      std::vector<V3> moved;
      for (const auto &v : pos.tile_.vertices_)
        moved.push_back(geometry3d_test::from(v) + d);
      require(max_dev(image.vertices_, moved) <= scale(c),
              "image not the moved tile: " + at);
    }
    require(seen.size() == 26, "image shifts: " + at);
  }
}

void test_rigid(const Built &b, const Built &still, const GridCase &c,
                const std::vector<space_t> &angles) {
  const std::string at = where(c, angles);
  const auto r = validate_tile_parameters_3D(c.shape, c.sides, angles);
  const auto rotation = create_rotation_3D(r[0], r[1], r[2]);
  auto origin_it = GRID_ORIGIN.begin();
  const Coord3D o = Coord3D::copy_from_vec(origin_it);
  const auto turned = [&](const Coord3D &p) {
    return o + rotate_displacement(p - o, rotation);
  };
  for (std::size_t t = 0; t < b.grid.positions_.size(); ++t) {
    const auto &pos = b.grid.positions_[t];
    const auto &ref = still.grid.positions_[t];
    require(pos.direct_tile_neighborhood_ == ref.direct_tile_neighborhood_ &&
                pos.wrapped_tile_neighborhood_ ==
                    ref.wrapped_tile_neighborhood_,
            "neighborhoods differ: " + at);
    for (std::size_t v = 0; v < pos.tile_.vertices_.size(); ++v)
      require(std::sqrt(distance2(pos.tile_.vertices_[v],
                                  turned(ref.tile_.vertices_[v]))) <= scale(c),
              "tile not turned rigidly: " + at);
    for (std::size_t k = 0; k < pos.image_displacements_.size(); ++k)
      require(
          std::sqrt(distance2(pos.image_displacements_[k],
                              rotate_displacement(ref.image_displacements_[k],
                                                  rotation))) <= scale(c),
          "image displacement not turned: " + at);
  }
}

void check_boxes(const BoundingBox<Coord3D> &box, const TileGrid<Coord3D> &tg,
                 std::set<tileidx_t> &seen, const std::string &at) {
  require((box.tile_index_ < 0) != box.inner_boxes_.empty(),
          "box structure: " + at);
  if (box.inner_boxes_.empty()) {
    require(seen.insert(box.tile_index_).second, "tile boxed twice: " + at);
    for (const auto &v :
         tg.positions_[static_cast<std::size_t>(box.tile_index_)]
             .tile_.vertices_)
      require(box.coord_in_box(v), "vertex outside its box: " + at);
    return;
  }
  for (const auto &inner : box.inner_boxes_) {
    require(box.coord_in_box(inner.minmax_bounds_.first) &&
                box.coord_in_box(inner.minmax_bounds_.second),
            "inner box outside: " + at);
    check_boxes(inner, tg, seen, at);
  }
}

void test_bounding(const Built &b, const GridCase &c,
                   const std::vector<space_t> &angles) {
  std::set<tileidx_t> seen;
  check_boxes(b.grid.bounding_box_, b.grid, seen, where(c, angles));
  require(std::cmp_equal(seen.size(), b.grid.positions_.size()),
          "tiles missing from the boxes: " + where(c, angles));
}

bool accepted(const Registries &reg, const TILE_SHAPE shape,
              const std::vector<tileidx_t> &dims, std::string &message) {
  try {
    static_cast<void>(construct_gf_collection<Coord3D>(
        GRID_ORIGIN, dims, name(shape), {1, 1}, {10, 20, 30}, reg.gscr,
        reg.socr, reg.ctcr));
    return true;
  } catch (const std::invalid_argument &e) {
    message = e.what();
    return false;
  }
}

void test_dimensions(const Registries &reg) {
  std::string message;
  require(accepted(reg, TILE_SHAPE::BOX, {3, 5, 7}, message), "odd box");
  require(!accepted(reg, TILE_SHAPE::TRIANGULAR_PRISM, {3, 2, 2}, message),
          "odd-width triangular prism grid");
  require(message ==
              "Grid dimensions do not fit the tile shape: triangle and "
              "triangular prism grids need an even x, hexagon and hexagonal "
              "prism grids an even y dimension",
          "dimension message");
  require(accepted(reg, TILE_SHAPE::TRIANGULAR_PRISM, {2, 3, 5}, message),
          "even-width triangular prism grid");
  require(!accepted(reg, TILE_SHAPE::HEXAGONAL_PRISM, {2, 3, 2}, message),
          "odd-height hexagonal prism grid");
  require(accepted(reg, TILE_SHAPE::HEXAGONAL_PRISM, {3, 2, 5}, message),
          "even-height hexagonal prism grid");
  require(accepted(reg, TILE_SHAPE::TRIANGULAR_PRISM, {1, 1, 4}, message) &&
              accepted(reg, TILE_SHAPE::HEXAGONAL_PRISM, {1, 1, 3}, message),
          "single-tile faces");
  require(!accepted(reg, TILE_SHAPE::RECTANGLE, {2, 2, 2}, message),
          "2D shape in a 3D grid");
}
// The odd triangular prism of a pair is the even one turned by 180 degrees
// about the prism's own z axis before the grid's rotation, and the prism is
// symmetric in z, so it is the even prism reflected through their shared
// origin, also when the grid is tilted (second and third angles nonzero)
void test_odd_prisms(const Built &b, const GridCase &c,
                     const std::vector<space_t> &angles) {
  if (c.shape != TILE_SHAPE::TRIANGULAR_PRISM || c.dims[0] < 2)
    return;
  const std::string at = where(c, angles);
  for (const auto &pos : b.grid.positions_) {
    if (pos.position_[0] % 2)
      continue;
    auto partner_position = pos.position_;
    ++partner_position[0];
    const auto &partner = b.grid
                              .positions_[static_cast<std::size_t>(
                                  b.gfc.compute_index(partner_position))]
                              .tile_;
    const V3 shared = geometry3d_test::from(pos.tile_.c_radius_.origin_);
    require(geometry3d_test::norm(
                geometry3d_test::from(partner.c_radius_.origin_) - shared) <=
                scale(c),
            "odd prism off its partner's origin: " + at);
    for (const auto &vertex : pos.tile_.vertices_) {
      const V3 reflected = shared * 2 - geometry3d_test::from(vertex);
      real nearest = std::numeric_limits<real>::infinity();
      for (const auto &odd : partner.vertices_)
        nearest =
            std::min(nearest, geometry3d_test::norm(geometry3d_test::from(odd) -
                                                    reflected));
      require(nearest <= scale(c),
              "odd prism not the reflected even prism: " + at);
    }
  }
}

// Mean of the tile centroids (vertex means) of a grid built at the centered
// origin, against the grid's extent
void test_centered(const Registries &reg) {
  std::mt19937 gen(20261216);
  std::uniform_real_distribution<space_t> side(0.2, 3.);
  std::uniform_real_distribution<space_t> angle(-360., 360.);
  const std::array<std::pair<TILE_SHAPE, std::size_t>, 3> shapes{
      {{TILE_SHAPE::BOX, 3},
       {TILE_SHAPE::TRIANGULAR_PRISM, 3},
       {TILE_SHAPE::HEXAGONAL_PRISM, 2}}};
  long grids = 0;
  for (const auto &[shape, max_sides] : shapes)
    for (tileidx_t nx = 1; nx <= 7; ++nx)
      for (tileidx_t ny = 1; ny <= 7; ++ny)
        for (tileidx_t nz = 1; nz <= 7; ++nz) {
          const bool single_face = nx == 1 && ny == 1;
          if (!single_face &&
              ((shape == TILE_SHAPE::TRIANGULAR_PRISM && nx % 2) ||
               (shape == TILE_SHAPE::HEXAGONAL_PRISM && ny % 2)))
            continue;
          GridParameters parameters;
          parameters.grid_dimensions_ = {nx, ny, nz};
          parameters.tile_type_ = name(shape);
          const std::size_t count = 1 + gen() % max_sides;
          for (std::size_t k = 0; k < count; ++k)
            parameters.tile_side_lengths_.push_back(side(gen));
          parameters.tile_angular_offsets_ = {angle(gen), angle(gen),
                                              angle(gen)};
          const auto origin = centered_grid_origin<Coord3D>(parameters);
          const auto gfc = construct_gf_collection<Coord3D>(
              origin, parameters.grid_dimensions_, parameters.tile_type_,
              parameters.tile_side_lengths_, parameters.tile_angular_offsets_,
              reg.gscr, reg.socr, reg.ctcr);

          V3 sum{0, 0, 0};
          real extent = 0;
          for (tileidx_t i = 0; i < nx; ++i)
            for (tileidx_t j = 0; j < ny; ++j)
              for (tileidx_t k = 0; k < nz; ++k) {
                const GridPosition<Coord3D> position{i, j, k};
                const GridPositionParity<Coord3D> parity{evenTix(i), evenTix(j),
                                                         evenTix(k)};
                const auto tile =
                    gfc.create_tile(gfc.shift_origin(position, parity), parity);
                V3 centroid{0, 0, 0};
                for (const auto &vertex : tile.vertices_) {
                  centroid = centroid + geometry3d_test::from(vertex);
                  extent = std::max(extent, geometry3d_test::norm(
                                                geometry3d_test::from(vertex)));
                }
                sum = sum + centroid * (real(1) / tile.vertices_.size());
              }
          const real mean_norm =
              geometry3d_test::norm(sum) / real(nx * ny * nz);
          char text[160];
          std::snprintf(text, sizeof text,
                        "centered %s grid %ldx%ldx%ld: centroid mean %Lg "
                        "from 0, extent %Lg",
                        name(shape).c_str(), long(nx), long(ny), long(nz),
                        mean_norm, extent);
          require(mean_norm <= 1e-14L * (1 + extent), text);
          ++grids;
        }
  require(grids > 500, "too few centered grids checked");
}

} // namespace

int main() {
  init_omp();
  TAArray<GFCollection<Coord3D>> gc_array;
  Registries reg;
  initialize_gsc_registry(reg.gscr);
  initialize_soc_registry(reg.socr);
  initialize_ctc_registry(reg.ctcr);

  test_dimensions(reg);
  test_centered(reg);
  for (const auto &c : CASES) {
    const Built still = build(gc_array, reg, c, {});
    for (const auto &angles : ANGLES) {
      const Built b = build(gc_array, reg, c, angles);
      test_lattice(b, c, angles);
      test_tessellation(b, c, angles);
      test_wrap(b, c, angles);
      test_rigid(b, still, c, angles);
      test_bounding(b, c, angles);
      test_odd_prisms(b, c, angles);
    }
  }
  std::printf("tile3d_grid_gen_test passed\n");
  return 0;
}
