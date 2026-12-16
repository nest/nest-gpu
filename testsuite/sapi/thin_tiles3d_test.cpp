/*
 *  thin_tiles3d_test.cpp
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

// Very thin 3D tiles (aspect 1e3 and 1e4: a thin height, or for the box and
// the triangular prism a thin depth that makes the triangle a sliver), turned
// and away from the origin. An independent oracle (lattice and prism
// definition in long double) gives the exact tile vertices; nodes are those
// vertices, points on the edges and points on the faces, rounded once. Every
// node must be inserted by the grid lookup into a tile that contains it, and
// each stored vertex must match the oracle. For a sample of nodes, the tile
// filters must keep the tile and the leaf that hold the node for ball and
// parallelepiped masks (needles included) whose node test accepts it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "gf_creators.h"
#include "grid_generation.h"
#include "grid_neighborhood.h"
#include "mask.h"
#include "node_containers_init.h"
#include "node_insertion.h"
#include "tile.h"

using namespace sapi;

namespace {

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "thin_tiles3d_test: %s\n", what.c_str());
    std::abort();
  }
}

using LD = long double;
using V = std::array<LD, 3>;
using Mat = std::array<V, 3>;

V operator+(const V &a, const V &b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
V operator-(const V &a, const V &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
V operator*(const V &a, const LD s) { return {a[0] * s, a[1] * s, a[2] * s}; }
LD dot(const V &a, const V &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
LD norm(const V &a) { return std::sqrt(dot(a, a)); }

V to_v(const Coord3D &c) { return {c.x_, c.y_, c.z_}; }
Coord3D to_c(const V &v) {
  return construct_coord_3D(static_cast<space_t>(v[0]),
                            static_cast<space_t>(v[1]),
                            static_cast<space_t>(v[2]));
}

// Rows of R = Rz(alpha) Ry(beta) Rx(gamma), angles in degrees
Mat rotation_rows(const LD alpha, const LD beta, const LD gamma) {
  const LD rad = std::numbers::pi_v<LD> / 180;
  const LD ca = std::cos(alpha * rad), sa = std::sin(alpha * rad);
  const LD cb = std::cos(beta * rad), sb = std::sin(beta * rad);
  const LD cg = std::cos(gamma * rad), sg = std::sin(gamma * rad);
  const Mat rz{V{ca, -sa, 0}, V{sa, ca, 0}, V{0, 0, 1}};
  const Mat ry{V{cb, 0, sb}, V{0, 1, 0}, V{-sb, 0, cb}};
  const Mat rx{V{1, 0, 0}, V{0, cg, -sg}, V{0, sg, cg}};
  const auto product = [](const Mat &a, const Mat &b) {
    Mat r{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    return r;
  };
  return product(product(rz, ry), rx);
}

// R^T d
V turn(const Mat &rows, const V &d) {
  return rows[0] * d[0] + rows[1] * d[1] + rows[2] * d[2];
}

struct Prism {
  TILE_SHAPE shape = TILE_SHAPE::BOX;
  V center{0, 0, 0};
  LD hw = 0, hd = 0, hh = 0; // hexagon: hw is the side
  Mat rows{};

  std::vector<std::array<LD, 2>> face() const {
    if (shape == TILE_SHAPE::HEXAGONAL_PRISM) {
      std::vector<std::array<LD, 2>> f;
      for (int k = 0; k < 6; ++k) {
        const LD a = k * std::numbers::pi_v<LD> / 3;
        f.push_back({hw * std::cos(a), hw * std::sin(a)});
      }
      return f;
    }
    std::vector<std::array<LD, 2>> f{
        {hw, hd}, {-hw, hd}, {-hw, -hd}, {hw, -hd}};
    if (shape == TILE_SHAPE::TRIANGULAR_PRISM)
      f.pop_back();
    return f;
  }

  V world(const V &q) const { return center + turn(rows, q); }

  V local(const V &p) const {
    const V d = p - center;
    return {dot(rows[0], d), dot(rows[1], d), dot(rows[2], d)};
  }

  std::vector<V> vertices() const {
    std::vector<V> v;
    for (const LD z : {-hh, hh})
      for (const auto &p : face())
        v.push_back(world({p[0], p[1], z}));
    return v;
  }

  // Signed distance to the nearest facet, positive inside
  LD slack(const V &p) const {
    const V q = local(p);
    const auto f = face();
    LD s = hh - std::fabs(q[2]);
    for (std::size_t i = 0; i < f.size(); ++i) {
      const auto &a = f[i];
      const auto &b = f[(i + 1) % f.size()];
      const LD ex = b[0] - a[0], ey = b[1] - a[1];
      s = std::min(s, (ex * (q[1] - a[1]) - ey * (q[0] - a[0])) /
                          std::sqrt(ex * ex + ey * ey));
    }
    return s;
  }

  LD radius() const {
    LD r = 0;
    for (const auto &v : vertices())
      r = std::max(r, norm(v - center));
    return r;
  }
};

struct Case {
  TILE_SHAPE shape;
  std::vector<space_t> sides;
  std::vector<tileidx_t> dims;
  std::string label;
  space_t aspect;
};

struct Lengths {
  LD a, b, h;
};
Lengths lengths(const Case &c) {
  const auto &s = c.sides;
  if (s.size() == 1)
    return {s[0], s[0], s[0]};
  if (s.size() == 2)
    return {s[0], s[0], s[1]};
  return {s[0], s[1], s[2]};
}

V lattice_point(const Case &c, const tileidx_t i, const tileidx_t j,
                const tileidx_t k) {
  const Lengths l = lengths(c);
  const LD z = l.h * k;
  switch (c.shape) {
  case TILE_SHAPE::BOX:
    return {l.a * i, l.b * j, z};
  case TILE_SHAPE::TRIANGULAR_PRISM:
    return {l.a * (i / 2), l.b * j, z};
  default: {
    const LD column = std::sqrt(LD(3)) * l.a;
    return {column * i + (j % 2 ? column / 2 : 0), LD(1.5) * l.a * j, z};
  }
  }
}

Prism oracle_prism(const Case &c, const V &origin,
                   const std::vector<space_t> &angles, const tileidx_t i,
                   const tileidx_t j, const tileidx_t k) {
  std::array<LD, 3> a{0, 0, 0};
  for (std::size_t n = 0; n < angles.size(); ++n)
    a[n] = angles[n];
  LD base = 0;
  if (c.shape == TILE_SHAPE::HEXAGONAL_PRISM)
    base = 30;
  if (c.shape == TILE_SHAPE::TRIANGULAR_PRISM && i % 2)
    base = 180;
  const Mat grid_rows = rotation_rows(a[0], a[1], a[2]);
  Prism p;
  p.shape = c.shape;
  p.center = origin + turn(grid_rows, lattice_point(c, i, j, k));
  LD width = c.sides[0], depth = c.sides[0], height = c.sides.back();
  if (c.sides.size() == 3)
    depth = c.sides[1];
  if (c.shape == TILE_SHAPE::HEXAGONAL_PRISM) {
    p.hw = width;
  } else {
    p.hw = width / 2;
    p.hd = depth / 2;
  }
  p.hh = height / 2;
  p.rows = rotation_rows(a[0] + base, a[1], a[2]);
  return p;
}

struct Regs {
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
  Regs() {
    initialize_gsc_registry(gscr);
    initialize_soc_registry(socr);
    initialize_ctc_registry(ctcr);
  }
};

std::mt19937_64 rng(20261215);
// Accepted (node, mask) pairs per mask kind, so the filter checks cannot all
// be skipped
std::map<std::string, long> filter_checks;

LD uniform() { return std::uniform_real_distribution<double>(0., 1.)(rng); }

V random_unit() {
  std::normal_distribution<double> g(0., 1.);
  V v{g(rng), g(rng), g(rng)};
  return v * (1 / norm(v));
}

// Center of a mask of the kind that puts `node` inside or on its boundary
std::vector<std::pair<std::string, Mask<Coord3D>>>
build_masks(const V &node, const space_t aspect) {
  std::vector<std::pair<std::string, Mask<Coord3D>>> masks;
  const auto add = [&](const char *name, const MASK_SHAPE shape,
                       const std::vector<space_t> &params, const V &center) {
    const Coord3D c = to_c(center);
    masks.emplace_back(
        name, construct_mask<Coord3D>(shape, {c.x_, c.y_, c.z_}, params, {}));
  };

  const LD r = 0.3L;
  add("ball_in", MASK_SHAPE::SPHERICAL, {static_cast<space_t>(r)},
      node - random_unit() * (LD(0.5) * r));
  const LD thin = LD(1.5) / aspect;
  add("ball_bd", MASK_SHAPE::SPHERICAL, {static_cast<space_t>(thin)},
      node - random_unit() * thin);

  const auto par = [&](const char *name, const std::array<V, 3> &e,
                       const bool boundary) {
    V coef{0, 0, 0};
    if (boundary) {
      const int k = int(uniform() * 3) % 3;
      for (int a = 0; a < 3; ++a)
        coef[a] = 2 * uniform() - 1;
      coef[k] = uniform() < 0.5 ? -1 : 1;
    } else {
      for (int a = 0; a < 3; ++a)
        coef[a] = uniform() - 0.5L;
    }
    const V offset = e[0] * coef[0] + e[1] * coef[1] + e[2] * coef[2];
    std::vector<space_t> params;
    for (const auto &v : e)
      for (int a = 0; a < 3; ++a)
        params.push_back(static_cast<space_t>(v[a]));
    add(name, MASK_SHAPE::PARALLELEPIPED, params, node - offset);
  };
  const std::array<V, 3> skew{V{r, 0, 0}, V{LD(0.3) * r, r, 0},
                              V{LD(0.1) * r, LD(0.2) * r, r}};
  par("par_in", skew, false);
  par("par_bd", skew, true);

  std::array<V, 3> needle{V{0, 0, 0}, V{0, 0, 0}, V{0, 0, 0}};
  const int long_axis = int(uniform() * 3) % 3;
  for (int a = 0; a < 3; ++a)
    needle[a][a] = a == long_axis ? r : r / aspect;
  par("needle_bd", needle, true);
  return masks;
}

void run_case(TAArray<GFCollection<Coord3D>> &gc_array, const Regs &reg,
              const Case &c, const std::vector<space_t> &angles,
              const std::vector<space_t> &origin_vec) {
  const auto gfc = construct_gf_collection<Coord3D>(
      origin_vec, c.dims, TILE_SHAPE_NAMES[uint8_t(c.shape)], c.sides, angles,
      reg.gscr, reg.socr, reg.ctcr);
  gc_array.clone(gfc);
  auto grid = generate_tile_grid(gc_array);
  const std::size_t num_tiles = grid.positions_.size();
  const std::string where = c.label + " aspect " + std::to_string(c.aspect) +
                            " origin (" + std::to_string(origin_vec[0]) +
                            ", ...) angles " + std::to_string(angles.size());

  GridNeighborhood neighborhood(0, 1);
  std::set<tileidx_t> all;
  for (std::size_t t = 0; t < num_tiles; ++t)
    all.insert(static_cast<tileidx_t>(t));
  std::vector<std::set<tileidx_t>> owned(1, all);
  neighborhood.set_tile_ownership(std::move(owned), grid);

  const V origin{origin_vec[0], origin_vec[1], origin_vec[2]};
  std::vector<Prism> prisms;
  std::vector<std::vector<V>> vertices;
  const LD mismatch_tolerance = 1e-11L * (1 + norm(origin));
  for (std::size_t t = 0; t < num_tiles; ++t) {
    const auto [i, j, k] = grid.positions_[t].position_;
    prisms.push_back(oracle_prism(c, origin, angles, i, j, k));
    vertices.push_back(prisms.back().vertices());
    for (const auto &exact : vertices.back()) {
      LD nearest = 1e30L;
      for (const auto &stored : grid.positions_[t].tile_.vertices_)
        nearest = std::min(nearest, norm(to_v(stored) - exact));
      require(nearest <= mismatch_tolerance,
              where + ": a stored vertex differs from the oracle");
    }
  }

  // Nodes: vertices, points at 1/3, 1/2, 2/3 of every edge, and the centroid
  // and four random points of every face
  struct Node {
    V position;
    std::size_t tile;
    bool on_edge;
  };
  std::vector<Node> nodes;
  for (std::size_t t = 0; t < num_tiles; ++t) {
    const auto &tv = vertices[t];
    const int n = int(tv.size()) / 2;
    for (const auto &v : tv)
      nodes.push_back({v, t, false});
    for (int k = 0; k < n; ++k)
      for (const auto &[a, b] :
           {std::pair{k, (k + 1) % n}, std::pair{n + k, n + (k + 1) % n},
            std::pair{k, n + k}})
        for (const LD s : {1.0L / 3, 0.5L, 2.0L / 3})
          nodes.push_back({tv[a] + (tv[b] - tv[a]) * s, t, true});
    std::vector<std::vector<int>> faces{{}, {}};
    for (int k = 0; k < n; ++k) {
      faces[0].push_back(k);
      faces[1].push_back(n + k);
      faces.push_back({k, (k + 1) % n, n + (k + 1) % n, n + k});
    }
    for (const auto &f : faces) {
      V centroid{0, 0, 0};
      for (const int idx : f)
        centroid = centroid + tv[idx] * (1.0L / f.size());
      nodes.push_back({centroid, t, false});
      for (int rep = 0; rep < 4; ++rep) {
        const int m = 1 + int(uniform() * (f.size() - 2)) % int(f.size() - 2);
        LD s = uniform(), u = uniform();
        if (1 < s + u) {
          s = 1 - s;
          u = 1 - u;
        }
        const V &p0 = tv[f[0]];
        nodes.push_back(
            {p0 + (tv[f[m]] - p0) * s + (tv[f[m + 1]] - p0) * u, t, false});
      }
    }
  }

  std::vector<bool> split_done(num_tiles, false);
  int filter_count = 0;
  const std::size_t stride = std::max<std::size_t>(1, nodes.size() / 60);
  for (std::size_t ni = 0; ni < nodes.size(); ++ni) {
    const Node &node = nodes[ni];
    const Coord3D p = to_c(node.position);
    require(grid.positions_[node.tile].tile_.coord_in_tile(p),
            where + ": a tile rejects a node on its own boundary");

    TiledCoordMap<Coord3D> placed;
    require(recursive_bounds_test(p, placed, grid.bounding_box_, grid,
                                  neighborhood),
            where + ": a node on a tile boundary is left over");
    const tileidx_t holder = placed.begin()->first;
    require(-1e-13L <= prisms[holder].slack(node.position),
            where + ": a node is placed in a tile that does not contain it");

    // Tile filter chain for a sample of the vertex and face nodes
    if (ni % stride != 0 || 60 <= filter_count || node.on_edge)
      continue;
    ++filter_count;
    auto &tile = grid.positions_[holder].tile_;
    if (!split_done[holder]) {
      tile.split(2, true);
      split_done[holder] = true;
    }
    TiledCoordMap<Coord3D> leaf_map;
    recursive_sub_tile_test(p, leaf_map, tile);
    const Tile<Coord3D> *leaf = tile.leaf_tiles_[leaf_map.begin()->first];
    for (const auto &[name, mask] : build_masks(node.position, c.aspect)) {
      if (!mask.coord_in_mask(p).first)
        continue;
      ++filter_checks[name];
      require(mask.tile_overlap(tile) != OVERLAP_LEVEL::NONE ||
                  mask.overlap_with_tile_surface(tile),
              where + ", mask " + name +
                  ": the filters drop the tile holding an accepted node");
      const auto leaves = mask.get_overlapping_leaf_sub_tiles(tile);
      require(std::find(leaves.begin(), leaves.end(), leaf) != leaves.end(),
              where + ", mask " + name +
                  ": the filters drop the leaf holding an accepted node");
    }
  }
}

} // namespace

int main() {
  init_omp(4);
  TAArray<GFCollection<Coord3D>> gc_array;
  const Regs reg;

  const std::vector<std::vector<space_t>> angle_sets{
      {}, {37., -61., 113.}, {0., 23., 0.}, {271., 333., 7.}};
  const std::vector<std::vector<space_t>> origins{
      {0.4, -1.3, 2.2}, {100.4, -130.3, 20.2}, {1000.4, 1300.3, -2000.2}};

  for (const space_t aspect : {1e3, 1e4}) {
    const space_t thin = 1 / aspect;
    const std::vector<Case> cases{
        {TILE_SHAPE::BOX, {1, 1, thin}, {3, 3, 3}, "box thin-height", aspect},
        {TILE_SHAPE::BOX, {1, thin, 1}, {3, 3, 3}, "box thin-depth", aspect},
        {TILE_SHAPE::TRIANGULAR_PRISM,
         {1, 1, thin},
         {4, 3, 3},
         "triangular prism thin-height",
         aspect},
        {TILE_SHAPE::TRIANGULAR_PRISM,
         {1, thin, 1},
         {4, 3, 3},
         "triangular prism thin-depth",
         aspect},
        {TILE_SHAPE::HEXAGONAL_PRISM,
         {1, thin},
         {3, 4, 3},
         "hexagonal prism thin-height",
         aspect}};
    for (const auto &c : cases)
      for (const auto &angles : angle_sets)
        for (const auto &origin : origins)
          run_case(gc_array, reg, c, angles, origin);
  }
  for (const char *name :
       {"ball_in", "ball_bd", "par_in", "par_bd", "needle_bd"})
    require(0 < filter_checks[name],
            std::string("no node accepted by any ") + name + " mask");
  return 0;
}
