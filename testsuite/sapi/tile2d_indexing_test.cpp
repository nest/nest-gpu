/*
 *  tile2d_indexing_test.cpp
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

// Splits a single rectangle, triangle or hexagon tile 0 to 5 times and checks
// that every leaf tile exists and its index equals its position in the leaf
// list.

#include "coordinate_geometry.h"
#include "vp_interface.h"

#include "bounding_box.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "random_manager.h"
#include "tile.h"

using namespace sapi;

namespace {

constexpr const auto *const rectangle_str = "rectangle";
constexpr const auto *const triangle_str = "triangle";
constexpr const auto *const hexagon_str = "hexagon";

} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);
  init_omp();

  RandomManager rman;
  rman.set_rng_seed(12345u);
  TAArray<GFCollection<Coord2D>> gc_array;
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;

  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);

  for (const auto &tile_type : {rectangle_str, triangle_str, hexagon_str}) {
    for (const auto &splits : {0, 1, 2, 3, 4, 5}) {
      const auto gc = construct_gf_collection<Coord2D>(
          {0., 0.}, {1, 1}, tile_type, {1.}, {0}, gscr, socr, ctcr);
      gc_array.clone(gc);
      auto tg = generate_tile_grid(gc_array);
      const auto tile_pos = tg.positions_.begin();
      tile_pos->tile_.split(splits, true);
      assert(!tile_pos->tile_.leaf_tiles_.empty());
      for (std::size_t idx = 0; idx < tile_pos->tile_.leaf_tiles_.size(); ++idx)
        assert(tile_pos->tile_.leaf_tiles_[idx] != nullptr &&
               tile_pos->tile_.leaf_tiles_[idx]->index_ ==
                   static_cast<tileidx_t>(idx));
    }
  }

  finalize_mpi();
  return 0;
}
