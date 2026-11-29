/*
 *  finite_parameters_test.cpp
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

// Parameter checks reject NaN and infinite values, which pass the size
// comparisons (a NaN side is neither almost zero nor negative): 2D and 3D tile
// side lengths, the grid origin, the mask origin, offset and parameters of
// every 2D shape.

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "bounding_box.h"
#include "creator_registry.h"
#include "enum_store.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "mask.h"
#include "mask_creators.h"
#include "tile.h"
#include "tile2d_geometry.h"
#include "tile3d_geometry.h"
#include "vp_interface.h"

#include "geometry_oracle.h"

using namespace sapi;
using geometry_test::require;

namespace {
constexpr space_t NAN_VALUE = std::numeric_limits<space_t>::quiet_NaN();
constexpr space_t INF_VALUE = std::numeric_limits<space_t>::infinity();
constexpr space_t NON_FINITE[] = {NAN_VALUE, INF_VALUE, -INF_VALUE};

template <typename F>
void expect_rejected(F f, const std::string &message, const std::string &what) {
  try {
    f();
  } catch (const std::invalid_argument &e) {
    require(message == e.what(), what + ": message \"" + e.what() + "\"");
    return;
  }
  require(false, what + ": accepted");
}

void test_tile_sides() {
  for (const space_t bad : NON_FINITE) {
    expect_rejected(
        [&] {
          validate_tile_parameters_2D(TILE_SHAPE::RECTANGLE, {1, bad}, {});
        },
        "Invalid 2D side length", "rectangle side");
    expect_rejected(
        [&] { validate_tile_parameters_2D(TILE_SHAPE::TRIANGLE, {bad}, {}); },
        "Invalid 2D side length", "triangle side");
    expect_rejected(
        [&] { validate_tile_parameters_2D(TILE_SHAPE::HEXAGON, {bad}, {}); },
        "Invalid hexagon side length", "hexagon side");
    for (const auto shape : {TILE_SHAPE::BOX, TILE_SHAPE::TRIANGULAR_PRISM,
                             TILE_SHAPE::HEXAGONAL_PRISM})
      expect_rejected([&] { validate_tile_parameters_3D(shape, {1, bad}, {}); },
                      "Invalid 3D side length", "3D side");
  }
}

void test_grid_origin() {
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  for (const space_t bad : NON_FINITE)
    expect_rejected(
        [&] {
          construct_gf_collection<Coord2D>({0, bad}, {2, 2}, "rectangle", {1},
                                           {0}, gscr, socr, ctcr);
        },
        "Invalid grid params for GFCollection", "grid origin");
}

void test_mask_parameters() {
  const std::pair<MASK_SHAPE, std::vector<space_t>> shapes[] = {
      {MASK_SHAPE::CIRCULAR, {1}},
      {MASK_SHAPE::ELLIPTICAL, {2, 1, 30}},
      {MASK_SHAPE::PARALLELOGRAM, {1, 0, 0, 1}},
      {MASK_SHAPE::TRIANGULAR, {1, 0, 0, 1}},
      {MASK_SHAPE::ANNULAR, {0.5, 1}}};
  for (const space_t bad : NON_FINITE)
    for (const auto &[shape, params] : shapes) {
      const std::string name = MASK_SHAPE_NAMES[uint8_t(shape)];
      // The valid parameters build the mask
      static_cast<void>(construct_mask<Coord2D>(shape, {}, params, {}));
      expect_rejected(
          [&] { construct_mask<Coord2D>(shape, {bad, 0}, params, {}); },
          "Invalid mask origin vector", name + " origin");
      expect_rejected(
          [&] { construct_mask<Coord2D>(shape, {}, params, {0, bad}); },
          "Invalid mask offset vector", name + " offset");
      for (std::size_t p = 0; p < params.size(); ++p) {
        auto bad_params = params;
        bad_params[p] = bad;
        expect_rejected(
            [&] { construct_mask<Coord2D>(shape, {}, bad_params, {}); },
            "Invalid mask params vector",
            name + " parameter " + std::to_string(p));
      }
    }
}

} // namespace

int main() {
  test_tile_sides();
  test_grid_origin();
  test_mask_parameters();
  std::printf("finite_parameters_test passed\n");
  return 0;
}
