/*
 *  tile_disk_cover_test.cpp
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

// Every tile vertex passes the radius test that coord_in_tile starts with
// (coord_in_radius of the tile's circumscribed disk): roots and split trees of
// every 2D and 3D tile shape, small tiles far from the origin and turned
// (where the rounding of the vertices is large relative to the disk). A disk
// derived from a side length or from the parent's disk can miss a vertex by
// a few ulps; the radius test that coord_in_tile starts with then rejects
// points on that corner, and root tiles have no fallback, so positions
// inserted on such corners were left over. Also inserts the root corners of
// such 2D grids through sapi::CAPI and requires none to be left over.

#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "api_converters.h"
#include "c_api.h"
#include "tile.h"
#include "vp_interface.h"

#include "geometry_oracle.h"

using namespace sapi;
using geometry_test::require;

namespace {
long checked = 0;

template <Coordinate CoordT>
void check_tree(const Tile<CoordT> &tile, const std::string &what) {
  ++checked;
  for (const auto &v : tile.vertices_)
    require(tile.c_radius_.coord_in_radius(v).first,
            what + ": a vertex fails the radius test of its own tile");
  for (const auto &sub : tile.sub_tiles_)
    check_tree(sub, what);
}

void test_disks(std::mt19937 &gen) {
  std::uniform_real_distribution<double> unit(0, 1);
  for (int k = 0; k < 120; ++k) {
    const double size = std::pow(10., -3 + 6 * unit(gen));
    const double far = k % 4 == 0 ? 0 : std::pow(10., 4 * unit(gen)) * size;
    const auto at = [&] { return (2 * unit(gen) - 1) * far; };
    const auto side = [&] { return size * (0.5 + unit(gen)); };
    const space_t angle = 360 * unit(gen);
    const std::vector<space_t> angles3{angle, 360 * unit(gen), 360 * unit(gen)};
    const std::string where = " (size " + std::to_string(size) + ", distance " +
                              std::to_string(far) + ")";
    {
      Tile<Coord2D> t(TILE_SHAPE::RECTANGLE, construct_coord_2D(at(), at()),
                      {side(), side()}, {angle});
      t.split(5, true);
      check_tree(t, "rectangle" + where);
    }
    {
      Tile<Coord2D> t(TILE_SHAPE::TRIANGLE, construct_coord_2D(at(), at()),
                      {side()}, {angle});
      t.split(8, true);
      check_tree(t, "triangle" + where);
    }
    {
      Tile<Coord2D> t(TILE_SHAPE::HEXAGON, construct_coord_2D(at(), at()),
                      {side()}, {angle});
      t.split(4, true);
      check_tree(t, "hexagon" + where);
    }
    {
      Tile<Coord3D> t(TILE_SHAPE::BOX, construct_coord_3D(at(), at(), at()),
                      {side(), side(), side()}, angles3);
      t.split(2, true);
      check_tree(t, "box" + where);
    }
    {
      Tile<Coord3D> t(TILE_SHAPE::TRIANGULAR_PRISM,
                      construct_coord_3D(at(), at(), at()), {side(), side()},
                      angles3);
      t.split(3, true);
      check_tree(t, "triangular prism" + where);
    }
    {
      Tile<Coord3D> t(TILE_SHAPE::HEXAGONAL_PRISM,
                      construct_coord_3D(at(), at(), at()), {side(), side()},
                      angles3);
      t.split(2, true);
      check_tree(t, "hexagonal prism" + where);
    }
  }
}

// The root corners of a 6 x 6 grid of small turned tiles far from the origin,
// inserted as positions: every one lies in some tile
void test_root_corner_insertion() {
  GC gc;
  CAPI capi;
  capi.set_rank(0);
  capi.set_num_processes(1);
  capi.set_num_threads(1);
  for (const std::string shape : {"rectangle", "triangle", "hexagon"})
    for (const space_t origin : {0., 1000., 123456.7})
      for (const space_t angle : {0., 30., 77.3}) {
        capi.reset();
        gc.free_gc();
        std::vector<std::set<tileidx_t>> owned(1);
        for (tileidx_t t = 0; t < 36; ++t)
          owned[0].insert(t);
        GPStruct gps;
        copy_to_array_from_collection(gps.grid_origin_,
                                      std::vector<space_t>{origin, origin}, gc);
        copy_to_array_from_collection(gps.grid_dimensions_,
                                      std::vector<tileidx_t>{6, 6}, gc);
        copy_to_charray_from_string(gps.tile_type_, shape, gc);
        copy_to_array_from_collection(gps.tile_side_lengths_,
                                      std::vector<space_t>{0.013}, gc);
        copy_to_array_from_collection(gps.tile_angular_offsets_,
                                      std::vector<space_t>{angle}, gc);
        gps.compute_splits_ = false;
        gps.num_splits_ = 0;
        capi.generate_tile_grid(*nested_collection_to_nested_array(owned, gc),
                                gps);

        const auto *gv = capi.view_grid_vertices();
        std::set<std::pair<space_t, space_t>> corners;
        for (std::size_t i = 0; i < gv->num_tiles_ * gv->vertices_per_tile_;
             ++i)
          corners.emplace(gv->tile_vertices_[2 * i],
                          gv->tile_vertices_[2 * i + 1]);
        // Per dimension: every x, then every y
        std::vector<space_t> xy(2 * corners.size());
        std::size_t corner = 0;
        for (const auto &[x, y] : corners) {
          xy[corner] = x;
          xy[corners.size() + corner++] = y;
        }
        CoordinatesViewStruct positions;
        positions.dimensions_ = 2;
        positions.count_ = corners.size();
        positions.coordinates_ = xy.data();
        const auto [counts, left] = capi.insert_positions_in_grid(positions);
        (void)counts;
        require(left->count_ == 0, shape + " grid at " +
                                       std::to_string(origin) + ", angle " +
                                       std::to_string(angle) + ": " +
                                       std::to_string(left->count_) +
                                       " root-corner positions left over");
      }
  capi.reset();
}
} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);
  std::mt19937 gen(20261201);
  test_disks(gen);
  test_root_corner_insertion();
  std::printf("tile_disk_cover_test passed (%ld tiles)\n", checked);
  finalize_mpi();
  return 0;
}
