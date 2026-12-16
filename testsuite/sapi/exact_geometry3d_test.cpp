/*
 *  exact_geometry3d_test.cpp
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

// The 3D mask/tile filters against the exact oracle of geometry3d_oracle.h,
// with the dimension-agnostic drivers of geometry_oracle.h, on 3D grids of
// every prism shape (turned and split):
//   source/target masks  tile_overlap over every tile tree (soundness,
//                        monotonicity, the reported leaves) and node samples
//   blueprints           tiles_within_mask_range over the sub-tile pairs of
//                        tile pairs, overlap_with_tile_surface from node
//                        samples, node-pair soundness
// Every shape's filters are exact, so their tightness is enforced: the
// sphere's in closed form and by GJK of the center against B - A with the
// radius in the margin, the spherical shell's by the sphere's after the
// farthest-vertex reject of its hole, the ellipsoid's, parallelepiped's and
// tetrahedron's by GJK of their support functions. The masks range from inside
// a single leaf (the anchor-in-tile accept) to several tiles.
// Thin masks: needle parallelepipeds (end and side faces), parallelepipeds
// and tetrahedra whose edges meet at a small angle, and tetrahedra with a
// thin face opposite the corner, as source masks and as blueprints near and
// off the origin. The node test accepts nodes up to its band beyond such a
// face, which exceeds the relative margin; the farthest node it accepts must
// keep its tile (tile_overlap) or tile pair (overlap_with_tile_surface,
// tiles_within_mask_range), which the mask's node band in the margin ensures.

#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "bounding_box.h"
#include "creator_registry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "mask.h"
#include "thread_aligned_array.h"
#include "tile.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry3d_oracle.h"

using namespace sapi;
using geometry_test::FilterTally;
using geometry_test::MaskDef;
using Oracle = geometry_test::GeometryOracle<Coord3D>;

namespace {
struct GridCase {
  TILE_SHAPE shape;
  std::vector<space_t> sides;
  std::vector<tileidx_t> dims;
  std::vector<space_t> angles;
};

const std::vector<GridCase> GRIDS{
    {TILE_SHAPE::BOX, {1, 0.7, 0.5}, {2, 2, 2}, {}},
    {TILE_SHAPE::BOX, {1}, {2, 2, 2}, {37.5, -20, 65}},
    {TILE_SHAPE::TRIANGULAR_PRISM, {1, 0.8, 0.6}, {2, 2, 2}, {15, 30, -45}},
    {TILE_SHAPE::HEXAGONAL_PRISM, {0.6, 0.9}, {2, 2, 2}, {0, 90, 33}}};

const std::vector<space_t> SIZES{1e-3, 0.08, 0.35, 0.9, 2.2};

// Masks of size s: sphere, spherical shells (with a hole and without),
// ellipsoids (unturned and turned about every axis), a slanted parallelepiped
// and a tetrahedron (anchor vertex, not centered)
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

struct Tallies {
  FilterTally source, pairs, points;
};

Tallies &tallies(std::map<MASK_SHAPE, Tallies> &all, const MASK_SHAPE shape) {
  const std::string name = MASK_SHAPE_NAMES[uint8_t(shape)];
  return all
      .try_emplace(shape, Tallies{{name + " tile_overlap", true},
                                  {name + " tiles_within_mask_range", true},
                                  {name + " overlap_with_tile_surface", true}})
      .first->second;
}

TileGrid<Coord3D> build(TAArray<GFCollection<Coord3D>> &gc_array,
                        const GridCase &g, const split_t splits) {
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  gc_array.clone(construct_gf_collection<Coord3D>(
      {0.3, -0.2, 0.1}, g.dims, TILE_SHAPE_NAMES[uint8_t(g.shape)], g.sides,
      g.angles, gscr, socr, ctcr));
  auto tg = generate_tile_grid(gc_array);
  for (auto &p : tg.positions_)
    p.tile_.split(splits, true);
  return tg;
}

std::string where(const GridCase &g, const MaskDef &def,
                  const std::string &what) {
  return std::string(TILE_SHAPE_NAMES[uint8_t(g.shape)]) + " " +
         MASK_SHAPE_NAMES[uint8_t(def.shape)] + " size " +
         std::to_string(def.params[0]) + " " + what;
}

void test_source_target(const TileGrid<Coord3D> &tg, const GridCase &g,
                        std::mt19937 &gen, std::map<MASK_SHAPE, Tallies> &all) {
  std::uniform_real_distribution<space_t> unit(0, 1);
  for (const space_t size : SIZES)
    for (const auto &def : mask_defs(size))
      for (int k = 0; k < 6; ++k) {
        // Anchors at leaf points (inside a tile for small masks) and random
        // points of the grid's box
        const auto &root =
            tg.positions_[static_cast<std::size_t>(k % tg.positions_.size())]
                .tile_;
        const auto samples = Oracle::node_samples(*root.leaf_tiles_[0]);
        const Coord3D anchor =
            k % 2 ? samples[static_cast<std::size_t>(k) % samples.size()]
                  : construct_coord_3D(4 * unit(gen) - 1.5, 4 * unit(gen) - 1.5,
                                       4 * unit(gen) - 1.5);
        std::vector<space_t> origin{anchor.x_, anchor.y_, anchor.z_};
        const auto mask =
            construct_mask<Coord3D>(def.shape, origin, def.params, {});
        const auto shape = Oracle::shape(def);
        for (const auto &pos : tg.positions_) {
          geometry_test::check_tile_hierarchy(mask, shape, pos.tile_,
                                              tallies(all, def.shape).source,
                                              where(g, def, "source"));
          for (const auto *leaf : pos.tile_.leaf_tiles_)
            geometry_test::check_tile_nodes(mask, *leaf,
                                            Oracle::node_samples(*leaf),
                                            where(g, def, "source nodes"));
        }
      }
}

void test_blueprints(const TileGrid<Coord3D> &tg, const GridCase &g,
                     std::map<MASK_SHAPE, Tallies> &all) {
  const std::vector<std::vector<space_t>> offsets{{}, {0.2, -0.15, 0.3}};
  for (const space_t size : SIZES)
    for (const auto &def : mask_defs(size))
      for (const auto &offset : offsets) {
        auto &pairs = tallies(all, def.shape).pairs;
        auto &points = tallies(all, def.shape).points;
        const auto blueprint =
            construct_mask<Coord3D>(def.shape, {}, def.params, offset);
        const auto shape = Oracle::shape(def);
        for (std::size_t s = 0; s < tg.positions_.size(); s += 3)
          for (std::size_t t = 0; t < tg.positions_.size(); t += 2) {
            const auto &a = tg.positions_[s].tile_;
            const auto &b = tg.positions_[t].tile_;
            geometry_test::check_pair_hierarchy(blueprint, shape, a, b, true,
                                                pairs, where(g, def, "pair"));
            const auto *la = a.leaf_tiles_[0];
            const auto *lb = b.leaf_tiles_[b.leaf_tiles_.size() / 2];
            const auto sa = Oracle::node_samples(*la);
            const auto sb = Oracle::node_samples(*lb);
            geometry_test::check_pair_nodes(blueprint, *la, *lb, sa, sb,
                                            where(g, def, "pair nodes"));
            for (const auto &coord : sa)
              for (const auto *leaf : b.leaf_tiles_)
                geometry_test::check_point(blueprint, shape, coord, *leaf,
                                           points, where(g, def, "point"));
          }
      }
}
// One face, edge or corner of a thin mask: a point on it relative to the
// anchor and the outward direction in which nodes are probed
struct ThinFace {
  const char *name;
  double thinness; // thickness, sine or height that makes the mask thin
  MASK_SHAPE shape;
  std::vector<space_t> params;
  Coord3D point;
  Coord3D normal;
};

// Farthest d in [0, 1e-2] with accepted(d), by a geometric scan and bisection
// (acceptance is monotone along the normal beyond the face)
template <typename Accepted>
space_t farthest_accepted(const Accepted &accepted) {
  space_t last = 0;
  for (space_t d = 1e-16; d <= 1e-2; d *= 1.25)
    if (accepted(d))
      last = d;
  space_t lo = last, hi = last == 0 ? 1e-16 : last * 1.25;
  for (int it = 0; it < 200; ++it) {
    const space_t mid = 0.5 * (lo + hi);
    if (mid == lo || mid == hi)
      break;
    (accepted(mid) ? lo : hi) = mid;
  }
  return lo;
}

std::vector<ThinFace> thin_faces() {
  const auto c3 = [](const double x, const double y, const double z) {
    return construct_coord_3D(x, y, z);
  };
  std::vector<ThinFace> faces;
  for (const double l : {1e-3, 1e-4, 1e-5, 1e-6}) {
    const std::vector<space_t> needle{1, 0, 0, 0, l, 0, 0, 0, l};
    faces.push_back({"needle end face", l, MASK_SHAPE::PARALLELEPIPED, needle,
                     c3(1, 0, 0), c3(1, 0, 0)});
    faces.push_back({"needle side face", l, MASK_SHAPE::PARALLELEPIPED, needle,
                     c3(0, l, 0), c3(0, 1, 0)});
  }
  // Edges in the xy-plane meeting at the angle theta; the third edge leans
  for (const double sine : {1e-5, 1e-6, 1e-7, 1e-8}) {
    const double phi = 0.37, theta = std::asin(sine);
    const Coord3D e0 = c3(std::cos(phi), std::sin(phi), 0);
    const Coord3D e1 =
        c3(0.8 * std::cos(phi + theta), 0.8 * std::sin(phi + theta), 0);
    const Coord3D e2 = c3(0.3, 0.2, 1);
    const std::vector<space_t> edges{e0.x_, e0.y_, e0.z_, e1.x_, e1.y_,
                                     e1.z_, e2.x_, e2.y_, e2.z_};
    faces.push_back({"sliver parallelepiped top face", sine,
                     MASK_SHAPE::PARALLELEPIPED, edges, e2, c3(0, 0, 1)});
    faces.push_back({"sliver tetrahedron bottom face", sine,
                     MASK_SHAPE::TETRAHEDRAL, edges, (e0 + e1) * (1. / 3),
                     c3(0, 0, -1)});
    // An acute edge parallel to e2 (for the parallelepiped through -(e0 + e1)
    // from the center, for the tetrahedron from its anchor to e2),
    // probed from its midpoint along the bisector of the two faces meeting
    // there, away from the cell
    const double bisector = std::sqrt(vector_norm2(e0 + e1));
    faces.push_back({"sliver parallelepiped acute edge", sine,
                     MASK_SHAPE::PARALLELEPIPED, edges, (e0 + e1) * -1.,
                     (e0 + e1) * (-1. / bisector)});
    faces.push_back({"sliver tetrahedron acute edge", sine,
                     MASK_SHAPE::TETRAHEDRAL, edges, e2 * 0.5,
                     (e0 + e1) * (-1. / bisector)});
  }
  // Corners where two equally thin side faces meet: thin plates, probed
  // along the diagonal between the two faces' normals
  for (const double t : {1e-6, 1e-7}) {
    const double diagonal = std::sqrt(0.5);
    faces.push_back({"plate corner",
                     t,
                     MASK_SHAPE::PARALLELEPIPED,
                     {1, 0, 0, 0, 1, 0, 0, 0, t},
                     c3(1, 1, 0),
                     c3(diagonal, diagonal, 0)});
  }
  // Apex at the anchor, the opposite face a small triangle in the plane x = 1
  for (const double h : {1e-3, 1e-4})
    faces.push_back({"tetrahedron opposite face",
                     h,
                     MASK_SHAPE::TETRAHEDRAL,
                     {1, 0, 0, 1, h, 0, 1, 0, h},
                     c3(1, h / 3, h / 3),
                     c3(1, 0, 0)});
  return faces;
}

// Center of a box tile of side `side` with `node` at its corner (edge, face)
// nearest the mask, on the side of `normal`
Coord3D tile_center_beyond(const Coord3D &node, const Coord3D &normal,
                           const double side) {
  const auto offset = [side](const space_t component) {
    return component > 0 ? side / 2 : component < 0 ? -side / 2 : 0.;
  };
  return node + construct_coord_3D(offset(normal.x_), offset(normal.y_),
                                   offset(normal.z_));
}

void check_thin_mask_filters() {
  constexpr double SIDE = 1e-3;
  char text[160];
  for (const ThinFace &face : thin_faces())
    for (const double x : {0., 10.}) {
      const Coord3D frame = construct_coord_3D(x, 0, 0);
      std::snprintf(text, sizeof text, "%s, thinness %g, at x = %g", face.name,
                    face.thinness, x);

      // Source mask placed at the frame
      const auto source = construct_mask<Coord3D>(
          face.shape, {x, 0, 0}, std::vector<space_t>(face.params), {});
      const Coord3D on_face = frame + face.point;
      const space_t d_source = farthest_accepted([&](const space_t d) {
        return source.coord_in_mask(on_face + face.normal * d).first;
      });
      const Coord3D node = on_face + face.normal * d_source;
      const Tile<Coord3D> tile(TILE_SHAPE::BOX,
                               tile_center_beyond(node, face.normal, SIDE),
                               {SIDE}, {});
      geometry_test::require(source.tile_overlap(tile) != OVERLAP_LEVEL::NONE,
                             std::string("tile of a source mask node "
                                         "filtered out: ") +
                                 text);

      // Blueprint placed at a driver node at the frame
      const auto blueprint = construct_mask<Coord3D>(
          face.shape, {}, std::vector<space_t>(face.params), {});
      const space_t d_blueprint = farthest_accepted([&](const space_t d) {
        return blueprint.coord_in_mask(frame, on_face + face.normal * d).first;
      });
      const Coord3D pair_node = on_face + face.normal * d_blueprint;
      const Tile<Coord3D> b_tile(
          TILE_SHAPE::BOX, tile_center_beyond(pair_node, face.normal, SIDE),
          {SIDE}, {});
      const Tile<Coord3D> a_tile(
          TILE_SHAPE::BOX, tile_center_beyond(frame, face.normal * -1., SIDE),
          {SIDE}, {});
      geometry_test::require(blueprint.overlap_with_tile_surface(frame, b_tile),
                             std::string("tile of a blueprint node filtered "
                                         "out: ") +
                                 text);
      geometry_test::require(blueprint.tiles_within_mask_range(a_tile, b_tile),
                             std::string("tile pair of a blueprint node "
                                         "filtered out: ") +
                                 text);
    }
}

} // namespace

int main() {
  init_omp();
  TAArray<GFCollection<Coord3D>> gc_array;
  std::mt19937 gen(20261130);
  std::map<MASK_SHAPE, Tallies> all;

  for (const auto &g : GRIDS) {
    const auto tg = build(gc_array, g, 2);
    test_source_target(tg, g, gen, all);
    test_blueprints(tg, g, all);
  }

  for (const auto &[shape, t] : all) {
    for (const auto *tally : {&t.source, &t.pairs, &t.points})
      tally->report();
    geometry_test::require(
        t.source.robust > 0 && t.pairs.robust > 0 && t.points.robust > 0 &&
            t.source.cases > t.source.robust && t.pairs.cases > t.pairs.robust,
        std::string("degenerate test: no overlaps or no gaps for ") +
            MASK_SHAPE_NAMES[uint8_t(shape)]);
  }
  check_thin_mask_filters();
  std::printf("exact_geometry3d_test passed\n");
  return 0;
}
