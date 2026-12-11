/*
 *  shifted_blueprint_test.cpp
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

// Edge-wrap images as a shifted blueprint: testing a blueprint against a
// driver tile A and the image B = B0 + k of a pool tile equals testing the
// blueprint moved by -k (anchor_ and bounding_disk_.origin_) against A and
// the unshifted B0, since B - A - anchor = B0 - A - (anchor - k). The images
// are built as the grid builds them (the grid functors' tile at the shifted
// lattice position, k = its origin minus the pool tile's), so they are not
// bit-exact translates of B0. Over the sub-tile trees of 2D and 3D grids of
// every tile shape and every blueprint shape: Mask::tiles_within_mask_range
// on (A, image) and on (A, B0) with the shifted blueprint
//   - accept every pair the oracle (on the image) says robustly overlaps,
//   - agree except within the oracle's tolerance band around contact.

#include <cstddef>
#include <cstdint>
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
#include "vp_interface.h"

#include "geometry2d_oracle.h"
#include "geometry3d_oracle.h"

using namespace sapi;
using geometry_test::MaskDef;
using geometry_test::require;

namespace {
struct Tally {
  long pairs = 0, accepted = 0, robust = 0, band_disagreements = 0;

  void add(const bool accepted_pair, const bool robust_pair,
           const bool disagreement) {
    ++pairs;
    accepted += accepted_pair;
    robust += robust_pair;
    band_disagreements += disagreement;
  }
};

// Per grid shape and per mask shape, so that no shape passes untested
std::map<std::string, Tally> tallies;

// Lockstep walk of the driver tree and the two forms of the pool tree (the
// image and the unshifted pool tile have the same topology); like the
// library's recursion it descends into the sub-tile pairs either form accepts
template <Coordinate CoordT>
void walk(const Mask<CoordT> &blueprint, const Mask<CoordT> &shifted,
          const typename geometry_test::GeometryOracle<CoordT>::Shape &shape,
          const Tile<CoordT> &a, const Tile<CoordT> &image,
          const Tile<CoordT> &base, Tally &grid_tally, Tally &mask_tally,
          const std::string &where) {
  using Oracle = geometry_test::GeometryOracle<CoordT>;
  const bool on_image = blueprint.tiles_within_mask_range(a, image);
  const bool on_base = shifted.tiles_within_mask_range(a, base);
  const auto v = geometry_test::oracle_verdict<CoordT>(
      shape, Oracle::pair_region(a, image, blueprint.anchor_));
  const bool disagreement = on_image != on_base;
  grid_tally.add(on_base, v.robust, disagreement);
  mask_tally.add(on_base, v.robust, disagreement);
  // Messages built only on failure: the walk visits millions of pairs
  if (v.robust && !on_base)
    require(false,
            "the shifted blueprint rejects an overlapping pair: " + where);
  if (disagreement && !(v.possible && !v.robust))
    require(false,
            "image and shifted blueprint disagree outside the band: " + where);
  if (!on_image && !on_base)
    return;
  if (image.sub_tiles_.size() != base.sub_tiles_.size())
    require(false, "image and pool tree differ: " + where);
  for (const auto &sa : a.sub_tiles_)
    for (std::size_t s = 0; s < base.sub_tiles_.size(); ++s)
      walk(blueprint, shifted, shape, sa, image.sub_tiles_[s],
           base.sub_tiles_[s], grid_tally, mask_tally, where);
}

template <Coordinate CoordT> struct GridDef {
  std::string shape;
  std::vector<tileidx_t> dims;
  std::vector<space_t> sides;
  std::vector<space_t> angles;
  split_t splits;
};

template <Coordinate CoordT>
void check_grid(const GridDef<CoordT> &g, const std::vector<MaskDef> &defs,
                std::mt19937 &gen) {
  using Oracle = geometry_test::GeometryOracle<CoordT>;
  CreatorRegistry<GridTargetPositionShifts<CoordT>> gscr;
  CreatorRegistry<ShiftedOriginCreator<CoordT>> socr;
  CreatorRegistry<CachedTileCreator<CoordT>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  TAArray<GFCollection<CoordT>> gc_array;
  const std::vector<space_t> origin(CoordT::D, 0.3);
  gc_array.clone(construct_gf_collection<CoordT>(
      origin, g.dims, g.shape, g.sides, g.angles, gscr, socr, ctcr));
  const auto &gfc = *gc_array.get_local_thread_item();
  auto grid = generate_tile_grid(gc_array);
  for (auto &pos : grid.positions_)
    pos.tile_.split(g.splits, false);

  std::uniform_real_distribution<space_t> unit(-1, 1);
  for (const auto *driver : {&grid.positions_.front(), &grid.positions_.back()})
    for (const auto &pool : grid.positions_)
      for (int combo = 0; combo < (CoordT::D == 2 ? 9 : 27); ++combo) {
        // The image at the shifted lattice position, as the grid builds it.
        // The grids keep the dimensions edge wrap requires (an even x for
        // triangles, an even y for hexagons, check_face_dimensions), so a
        // shift by a grid dimension keeps the tile's parity-dependent
        // orientation and lattice offset: the image is the pool tile
        // translated by k, up to rounding
        GridPosition<CoordT> shifted = pool.position_;
        int rest = combo;
        bool unshifted = true;
        for (std::size_t d = 0; d < CoordT::D; ++d, rest /= 3) {
          const tileidx_t s = rest % 3 - 1;
          unshifted &= s == 0;
          shifted[d] += s * g.dims[d];
        }
        if (unshifted)
          continue;
        GridPositionParity<CoordT> parity;
        for (std::size_t d = 0; d < CoordT::D; ++d)
          parity[d] = evenTix(shifted[d]);
        const CoordT image_origin = gfc.shift_origin(shifted, parity);
        auto image = gfc.create_tile(image_origin, parity);
        image.split(g.splits, false);
        const CoordT k = image_origin - pool.tile_.c_radius_.origin_;

        const CoordT towards =
            image.c_radius_.origin_ - driver->tile_.c_radius_.origin_;
        for (const auto &def : defs) {
          const auto shape = Oracle::shape(def);
          std::vector<space_t> jitter_values(CoordT::D);
          for (auto &j : jitter_values)
            j = unit(gen) * 0.5;
          auto jitter_it = jitter_values.cbegin();
          const CoordT jitter = CoordT::copy_from_vec(jitter_it);
          for (const CoordT &offset : {towards, towards + jitter}) {
            std::vector<space_t> off(CoordT::D);
            auto off_it = off.begin();
            offset.copy_to_vec(off_it);
            const auto blueprint =
                construct_mask<CoordT>(def.shape, {}, def.params, off);
            Mask<CoordT> moved = blueprint;
            moved.anchor_ = blueprint.anchor_ - k;
            moved.bounding_disk_.origin_ = blueprint.bounding_disk_.origin_ - k;
            walk(blueprint, moved, shape, driver->tile_, image, pool.tile_,
                 tallies[g.shape],
                 tallies[MASK_SHAPE_NAMES[uint8_t(def.shape)]],
                 g.shape + " " + MASK_SHAPE_NAMES[uint8_t(def.shape)] +
                     " image " + std::to_string(combo));
          }
        }
      }
}

void report() {
  for (const auto &[what, t] : tallies) {
    std::printf("%-18s pairs %8ld accepted %8ld robust %8ld "
                "band disagreements %ld\n",
                what.c_str(), t.pairs, t.accepted, t.robust,
                t.band_disagreements);
    require(0 < t.robust && t.accepted < t.pairs,
            what + ": degenerate test, no overlaps or no gaps");
  }
}
} // namespace

int main() {
  init_omp();
  std::mt19937 gen(20261201);

  const std::vector<MaskDef> defs2d{
      {MASK_SHAPE::CIRCULAR, {0.8}},
      {MASK_SHAPE::ELLIPTICAL, {1.4, 0.3, 30.}},
      {MASK_SHAPE::PARALLELOGRAM, {0.65, -0.3, 0.35, 0.5}},
      {MASK_SHAPE::TRIANGULAR, {1.5, 0.1, -0.4, 0.3}},
      {MASK_SHAPE::ANNULAR, {0.4, 1.1}}};
  for (const auto &g :
       std::vector<GridDef<Coord2D>>{{"rectangle", {4, 3}, {1.}, {20.}, 2},
                                     {"triangle", {4, 4}, {1.}, {0.}, 3},
                                     {"hexagon", {3, 4}, {0.6}, {10.}, 2}})
    check_grid(g, defs2d, gen);

  const std::vector<MaskDef> defs3d{
      {MASK_SHAPE::SPHERICAL, {0.6}},
      {MASK_SHAPE::SPHERICAL_SHELL, {0.3, 0.8}},
      {MASK_SHAPE::ELLIPSOIDAL, {0.9, 0.4, 0.3, 25, -40, 70}},
      {MASK_SHAPE::PARALLELEPIPED,
       {0.4, 0.1, 0, -0.1, 0.35, 0.05, 0.05, -0.05, 0.3}},
      {MASK_SHAPE::TETRAHEDRAL, {0.8, 0.1, 0, 0.1, 0.7, -0.1, -0.1, 0.2, 0.6}}};
  for (const auto &g : std::vector<GridDef<Coord3D>>{
           {"box", {2, 2, 2}, {1., 0.7, 0.5}, {37.5, -20, 65}, 1},
           {"triangular_prism", {2, 2, 2}, {1, 0.8, 0.6}, {15, 30, -45}, 1},
           {"hexagonal_prism", {2, 2, 2}, {0.6, 0.9}, {0, 90, 33}, 1}})
    check_grid(g, defs3d, gen);
  report();

  std::printf("shifted_blueprint_test passed\n");
  return 0;
}
