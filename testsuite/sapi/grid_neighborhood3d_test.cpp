/*
 *  grid_neighborhood3d_test.cpp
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

// Ownership and splitting on 3D grids, as grid_neighborhood_test does in 2D:
// a 1 x 1 x n stack of each prism shape with one tile per rank (n processes).
// Owned tiles are split with leaves, tiles in the wrapped neighborhood of an
// owned tile are split without leaves, the others not at all; the neighbor
// ranks of every rank cover the owners of its tiles' neighbors.

#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "grid_neighborhood.h"
#include "node_containers_init.h"
#include "thread_aligned_array.h"
#include "tile.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry_oracle.h"

using namespace sapi;
using geometry_test::require;

namespace {
void splitting_test(
    TAArray<GFCollection<Coord3D>> &gc_array,
    const CreatorRegistry<GridTargetPositionShifts<Coord3D>> &gscr,
    const CreatorRegistry<ShiftedOriginCreator<Coord3D>> &socr,
    const CreatorRegistry<CachedTileCreator<Coord3D>> &ctcr,
    const TILE_SHAPE shape, const tileidx_t num_processes,
    const vp_t local_rank) {
  const std::string at = TILE_SHAPE_NAMES[uint8_t(shape)];
  GridNeighborhood gnb;
  const auto gc = construct_gf_collection<Coord3D>(
      {0., 0., 0.}, {1, 1, num_processes}, at, {1., 0.5}, {20, -35, 50}, gscr,
      socr, ctcr);
  gc_array.clone(gc);
  TileGrid<Coord3D> tg = generate_tile_grid(gc_array);

  require(!gnb.has_owners_ && num_processes == gnb.num_processes_ &&
              local_rank == gnb.local_rank_,
          "neighborhood before ownership: " + at);

  std::vector<std::set<tileidx_t>> ownership(
      static_cast<std::size_t>(num_processes));
  for (tileidx_t rank = 0; rank < num_processes; ++rank)
    ownership[static_cast<std::size_t>(rank)] = {rank};
  gnb.set_tile_ownership(std::move(ownership), tg);
  require(gnb.has_owners_ && gnb.rank_tile_bijection_,
          "ownership bijection: " + at);

  // A rank is no neighbor of itself: checked with several processes
  for (tileidx_t rank = 0; 1 < num_processes && rank < num_processes; ++rank) {
    const auto &tiles = gnb.rank_tiles_ownership_map_[rank];
    require(tiles.size() == 1, "one tile per rank: " + at);
    for (const auto tile_idx : tiles)
      for (const auto neighbor :
           tg.positions_[static_cast<std::size_t>(tile_idx)]
               .wrapped_tile_neighborhood_)
        for (const auto owner : gnb.tile_ranks_ownership_map_[neighbor])
          require(gnb.rank_neighbors_map_[rank].second.contains(owner),
                  "neighbor rank missing: " + at);
  }

  split_tiles_in_grid(tg, *gnb.locally_owned_tiles_, 1);
  require(tg.has_split_, "grid split: " + at);

  for (tileidx_t tile_idx = 0; tile_idx < num_processes; ++tile_idx) {
    const auto &tile = tg.positions_[static_cast<std::size_t>(tile_idx)].tile_;
    if (gnb.tile_ranks_ownership_map_[tile_idx].contains(local_rank)) {
      require(!tile.sub_tiles_.empty() && !tile.leaf_tiles_.empty(),
              "owned tile not split with leaves: " + at);
      continue;
    }
    bool in_neighborhood = false;
    for (const auto owned : *gnb.locally_owned_tiles_)
      in_neighborhood |=
          tg.positions_[static_cast<std::size_t>(owned)].in_neighborhood(
              tile_idx, true);
    require(tile.sub_tiles_.empty() != in_neighborhood &&
                tile.leaf_tiles_.empty(),
            "neighbor tile splitting: " + at);
  }
}
} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);
  init_omp();
  const vp_t local_rank = get_mpi_rank();
  const tileidx_t num_processes =
      static_cast<tileidx_t>(get_num_mpi_processes());

  TAArray<GFCollection<Coord3D>> gc_array;
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);

  for (const auto shape : {TILE_SHAPE::BOX, TILE_SHAPE::TRIANGULAR_PRISM,
                           TILE_SHAPE::HEXAGONAL_PRISM})
    splitting_test(gc_array, gscr, socr, ctcr, shape, num_processes,
                   local_rank);

  if (local_rank == 0)
    std::printf("grid_neighborhood3d_test passed\n");
  finalize_mpi();
  return 0;
}
