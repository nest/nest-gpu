/*
 *  stored_radius_test.cpp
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

// The stored radius of every circumscribed disk is the square root of its
// stored square, bit for bit (the filters add radii where they used to take
// the root): every tile of split trees of each 2D and 3D tile shape, the
// tiles of a grid with its edge-wrap images, and every mask shape (source
// masks and blueprints, the shells' inner radius too).

#include <cmath>
#include <cstdio>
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

#include "geometry_oracle.h"

using namespace sapi;
using geometry_test::require;

namespace {
long checked = 0;

template <Coordinate CoordT>
void check_disk(const CircumscribedRadius<CoordT> &disk,
                const std::string &what) {
  ++checked;
  require(disk.radius_ == std::sqrt(disk.radius2_),
          what + ": radius_ is not sqrt(radius2_)");
}

template <Coordinate CoordT>
void check_tree(const Tile<CoordT> &tile, const std::string &what) {
  check_disk(tile.c_radius_, what);
  for (const auto &sub : tile.sub_tiles_)
    check_tree(sub, what);
}

void test_tiles() {
  const std::vector<std::pair<TILE_SHAPE, std::vector<space_t>>> shapes2d{
      {TILE_SHAPE::RECTANGLE, {1.3, 0.7}},
      {TILE_SHAPE::TRIANGLE, {0.9}},
      {TILE_SHAPE::HEXAGON, {0.6}}};
  for (const auto &[shape, sides] : shapes2d) {
    Tile<Coord2D> tile(shape, construct_coord_2D(0.3, -1.1), sides, {37.5});
    tile.split(4, true);
    check_tree(tile, std::string(TILE_SHAPE_NAMES[uint8_t(shape)]) + " tree");
  }
  const std::vector<std::pair<TILE_SHAPE, std::vector<space_t>>> shapes3d{
      {TILE_SHAPE::BOX, {1, 0.7, 0.5}},
      {TILE_SHAPE::TRIANGULAR_PRISM, {1, 0.8, 0.6}},
      {TILE_SHAPE::HEXAGONAL_PRISM, {0.6, 0.9}}};
  for (const auto &[shape, sides] : shapes3d) {
    Tile<Coord3D> tile(shape, construct_coord_3D(0.3, -1.1, 2.2), sides,
                       {20, -10, 35});
    tile.split(3, true);
    check_tree(tile, std::string(TILE_SHAPE_NAMES[uint8_t(shape)]) + " tree");
  }
}

// A 3D grid with its edge-wrap images, every tree split
void test_grid_images() {
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  TAArray<GFCollection<Coord3D>> gc_array;
  gc_array.clone(construct_gf_collection<Coord3D>(
      {0.3, -0.2, 0.1}, {2, 2, 2}, "hexagonal_prism", {0.6, 0.9}, {0, 90, 33},
      gscr, socr, ctcr));
  auto tg = generate_tile_grid(gc_array);
  for (auto &p : tg.positions_) {
    p.tile_.split(2, true);
    check_tree(p.tile_, "grid tile");
    for (auto &image : p.tile_images_) {
      image.split(2, false);
      check_tree(image, "grid image");
    }
  }
}

template <Coordinate CoordT>
void check_mask(const MASK_SHAPE shape, const std::vector<space_t> &params) {
  const std::string name = MASK_SHAPE_NAMES[uint8_t(shape)];
  const std::vector<space_t> origin(CoordT::D, 0.7);
  const std::vector<space_t> offset(CoordT::D, -0.2);
  for (const auto &mask : {construct_mask<CoordT>(shape, origin, params, {}),
                           construct_mask<CoordT>(shape, {}, params, offset)}) {
    check_disk(mask.bounding_disk_, name + " bounding disk");
    if (shape == MASK_SHAPE::ANNULAR || shape == MASK_SHAPE::SPHERICAL_SHELL)
      require(mask.helper_scalars_.size() == 2 &&
                  mask.helper_scalars_[1] == std::sqrt(mask.helper_scalars_[0]),
              name + ": the inner radius is not sqrt of its square");
  }
}

void test_masks() {
  check_mask<Coord2D>(MASK_SHAPE::CIRCULAR, {0.7});
  check_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, {0.9, 0.3, 25});
  check_mask<Coord2D>(MASK_SHAPE::PARALLELOGRAM, {0.6, 0.1, -0.2, 0.5});
  check_mask<Coord2D>(MASK_SHAPE::TRIANGULAR, {0.8, 0.1, 0.2, 0.7});
  check_mask<Coord2D>(MASK_SHAPE::ANNULAR, {0.3, 0.9});
  check_mask<Coord2D>(MASK_SHAPE::ANNULAR, {0, 0.9});
  check_mask<Coord3D>(MASK_SHAPE::SPHERICAL, {0.7});
  check_mask<Coord3D>(MASK_SHAPE::SPHERICAL_SHELL, {0.3, 0.9});
  check_mask<Coord3D>(MASK_SHAPE::SPHERICAL_SHELL, {0, 0.9});
  check_mask<Coord3D>(MASK_SHAPE::ELLIPSOIDAL, {0.9, 0.5, 0.3, 25, -40, 70});
  check_mask<Coord3D>(MASK_SHAPE::PARALLELEPIPED,
                      {0.6, 0.1, 0, -0.2, 0.5, 0.1, 0.1, -0.1, 0.4});
  check_mask<Coord3D>(MASK_SHAPE::TETRAHEDRAL,
                      {0.8, 0.1, 0, 0.2, 0.9, -0.1, -0.1, 0.3, 0.8});
}
} // namespace

int main() {
  init_omp();
  test_tiles();
  test_grid_images();
  test_masks();
  std::printf("stored_radius_test passed (%ld disks)\n", checked);
  return 0;
}
