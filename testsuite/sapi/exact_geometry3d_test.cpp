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
  std::printf("exact_geometry3d_test passed\n");
  return 0;
}
