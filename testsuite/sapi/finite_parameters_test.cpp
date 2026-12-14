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
// side lengths and angles, the grid origin, the mask origin, offset and
// parameters of
// every 2D shape; inserted positions with such coordinates are in no bounding
// box (returned as leftovers). Also the 32-bit Mersenne Twister in the RNG
// registry: registered, the std::mt19937 sequence (seeded like every SAPI
// engine), reproducible and usable for node sampling.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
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
#include "rng_creators.h"
#include "tile.h"
#include "tile2d_geometry.h"
#include "tile3d_geometry.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry_oracle.h"
#include "randutils.hpp"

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

// Angles are real degrees: NaN and infinite ones are rejected
void test_angles() {
  for (const space_t bad : NON_FINITE) {
    expect_rejected(
        [&] { validate_tile_parameters_2D(TILE_SHAPE::RECTANGLE, {1}, {bad}); },
        "Invalid offsets for tile 2D", "2D angle");
    expect_rejected(
        [&] {
          validate_tile_parameters_3D(TILE_SHAPE::BOX, {1}, {0., bad, 0.});
        },
        "Invalid offsets for tile 3D", "3D angle");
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
      {MASK_SHAPE::PARALLELOGRAM, {0.5, -0.5, 0.5, 0.5}},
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

// Inserted positions are located through the bounding boxes: a NaN or
// infinite coordinate is in no box, so it is returned as a leftover
void test_bounding_box() {
  const BoundingBox<Coord2D> box(
      {construct_coord_2D(0.5, -2), construct_coord_2D(2, -0.5)}, 0);
  require(box.coord_in_box(construct_coord_2D(1, -1)), "inner point rejected");
  require(box.coord_in_box(construct_coord_2D(0.5, -0.5)),
          "corner point rejected");
  for (const space_t bad : NON_FINITE) {
    require(!box.coord_in_box(construct_coord_2D(bad, -1)), "x accepted");
    require(!box.coord_in_box(construct_coord_2D(1, bad)), "y accepted");
    require(!box.coord_in_box(construct_coord_2D(bad, bad)), "x, y accepted");
  }
}

AnyRNG_T<uint32_t> mersenne_twister(const rng_seed_t seed) {
  CreatorRegistry<AnyRNG_T<uint32_t>> registry;
  initialize_rng_registry(registry);
  auto rng =
      registry.get_creator(RNG_NAMES_32BIT[uint8_t(RNG32::MT)])->create();
  rng.seed({seed});
  return rng;
}

void test_mersenne_twister_32() {
  require(std::string(RNG_NAMES_32BIT[uint8_t(RNG32::MT)]) ==
              "mersenne_twister",
          "32-bit Mersenne Twister name");

  // The std::mt19937 output, seeded like every SAPI engine (RNGModel::seed)
  auto rng = mersenne_twister(7);
  std::independent_bits_engine<std::mt19937, 32, std::uint32_t> reference;
  randutils::auto_seed_256 seq({rng_seed_t(7)});
  reference.seed(seq);
  for (int k = 0; k < 1000; ++k)
    require(rng() == reference(), "not the mt19937 sequence");

  auto again = mersenne_twister(7);
  auto other = mersenne_twister(8);
  auto first = mersenne_twister(7);
  bool differs = false;
  for (int k = 0; k < 100; ++k) {
    const auto value = first();
    require(again() == value, "not reproducible");
    differs |= other() != value;
  }
  require(differs, "different seeds give the same sequence");

  // Node sampling draws from it like from the default engine
  AnyRNG sampler = mersenne_twister(11);
  const Tile<Coord2D> tile(TILE_SHAPE::HEXAGON, construct_coord_2D(1, 2), {1},
                           {0});
  for (const auto &[index, coord] :
       tile.generate_coords_in_tile(0, 200, sampler))
    require(tile.coord_in_tile(coord), "sample outside the tile");
}
} // namespace

int main() {
  test_tile_sides();
  test_angles();
  test_grid_origin();
  test_mask_parameters();
  test_bounding_box();
  test_mersenne_twister_32();
  std::printf("finite_parameters_test passed\n");
  return 0;
}
