/*
 *  grid_rotation_test.cpp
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

// Rotated 2D grids. Tiles and lattice turn clockwise together, so the grid at
// any integer angle is the grid at 0 turned rigidly about the grid origin:
// checked for every angle in [0, 360) and every tile shape, on the tiles, the
// edge-wrap images and their displacements, the neighborhoods and the wrap
// geometry. Angles beyond a full turn give the grid of the angle reduced
// modulo 360 bit for bit, also where the partner angles of triangle (+180)
// and hexagon (+30) tiles would leave angle_t. The dimension rules stay:
// triangle grids need an even width and hexagon grids an even height, except
// single-tile grids, at any angle.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "thread_aligned_array.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry_oracle.h"

using namespace sapi;
using geometry_test::require;

namespace {
struct GridCase {
  std::string shape;
  std::vector<space_t> sides;
  tileidx_t width, height;
};

struct Registries {
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;
};

const std::vector<space_t> GRID_ORIGIN{0.37, -1.21};

// Triangle grids need an even width, hexagon grids an even height
const std::vector<GridCase> CASES{
    {"rectangle", {1}, 3, 4},    {"rectangle", {2, 1}, 5, 3},
    {"rectangle", {0.01}, 7, 7}, {"triangle", {1}, 4, 3},
    {"triangle", {2, 1}, 6, 5},  {"triangle", {1000}, 10, 9},
    {"hexagon", {1}, 3, 4},      {"hexagon", {0.01}, 5, 6},
    {"hexagon", {1000}, 7, 10}};

struct BuiltGrid {
  GFCollection<Coord2D> gfc;
  TileGrid<Coord2D> grid;
};

BuiltGrid build_grid(TAArray<GFCollection<Coord2D>> &gc_array,
                     const Registries &reg, const GridCase &c,
                     const angle_t angle) {
  BuiltGrid built{construct_gf_collection<Coord2D>(
                      GRID_ORIGIN, {c.width, c.height}, c.shape, c.sides,
                      {angle}, reg.gscr, reg.socr, reg.ctcr),
                  {}};
  gc_array.clone(built.gfc);
  built.grid = generate_tile_grid(gc_array);
  for (auto &position : built.grid.positions_)
    generate_grid_images(position, gc_array.get_local_thread_item());
  return built;
}

// Largest distance between the tile and the reference tile turned about o
space_t turned_deviation(const Tile<Coord2D> &tile,
                         const Tile<Coord2D> &reference, const Coord2D &o,
                         const Coord2D &rotation) {
  require(tile.vertices_.size() == reference.vertices_.size(),
          "vertex counts differ");
  space_t deviation2 = distance2(
      tile.c_radius_.origin_,
      o + rotate_displacement(reference.c_radius_.origin_ - o, rotation));
  for (std::size_t k = 0; k < tile.vertices_.size(); ++k)
    deviation2 = std::max(
        deviation2, distance2(tile.vertices_[k],
                              o + rotate_displacement(
                                      reference.vertices_[k] - o, rotation)));
  return std::sqrt(deviation2);
}

void test_rigid_rotation(TAArray<GFCollection<Coord2D>> &gc_array,
                         const Registries &reg, const GridCase &c) {
  const Coord2D o = construct_coord_2D(GRID_ORIGIN[0], GRID_ORIGIN[1]);
  const auto reference = build_grid(gc_array, reg, c, 0);
  const auto reference_wrap = reference.gfc.wrap_geometry();
  // Rounding scales with the coordinates: the origin and the grid's extent
  const space_t extent =
      std::sqrt(vector_norm2(o)) +
      2 * c.sides.back() * static_cast<space_t>(std::max(c.width, c.height));
  const space_t tolerance =
      64 * std::numeric_limits<space_t>::epsilon() * extent;

  for (angle_t angle = 0; angle < 360; ++angle) {
    const std::string where = c.shape + " " + std::to_string(c.width) + "x" +
                              std::to_string(c.height) + " side " +
                              std::to_string(c.sides[0]) + " at " +
                              std::to_string(angle);
    const auto turned = build_grid(gc_array, reg, c, angle);
    const Coord2D rotation = create_angular_offset(angle);

    const auto wrap = turned.gfc.wrap_geometry();
    require(wrap.wraps_ == reference_wrap.wraps_, "wraps differ: " + where);
    for (dim_t axis = 0; axis < 2; ++axis) {
      require(distance2(wrap.periods_[axis],
                        rotate_displacement(reference_wrap.periods_[axis],
                                            rotation)) <= tolerance * tolerance,
              "period not turned: " + where);
      require(wrap.staggers_[axis] == reference_wrap.staggers_[axis],
              "staggers differ: " + where);
    }

    for (std::size_t i = 0; i < turned.grid.positions_.size(); ++i) {
      const auto &position = turned.grid.positions_[i];
      const auto &reference_position = reference.grid.positions_[i];
      require(position.direct_tile_neighborhood_ ==
                      reference_position.direct_tile_neighborhood_ &&
                  position.wrapped_tile_neighborhood_ ==
                      reference_position.wrapped_tile_neighborhood_,
              "neighborhoods differ: " + where);
      require(turned_deviation(position.tile_, reference_position.tile_, o,
                               rotation) <= tolerance,
              "tile not turned rigidly: " + where);

      for (std::size_t k = 0; k < position.tile_images_.size(); ++k) {
        require(distance2(position.image_displacements_[k],
                          rotate_displacement(
                              reference_position.image_displacements_[k],
                              rotation)) <= tolerance * tolerance,
                "image displacement not turned: " + where);
        require(turned_deviation(position.tile_images_[k],
                                 reference_position.tile_images_[k], o,
                                 rotation) <= tolerance,
                "image not turned rigidly: " + where);
      }
    }
  }
}

bool same_tile(const Tile<Coord2D> &a, const Tile<Coord2D> &b) {
  return a.c_radius_.origin_ == b.c_radius_.origin_ &&
         std::ranges::equal(a.vertices_, b.vertices_);
}

// Angles beyond a full turn, up to the limits of angle_t: the multiples of
// 360 next to them are exact for every shape, so the partner angles must not
// wrap around
void test_large_angles(TAArray<GFCollection<Coord2D>> &gc_array,
                       const Registries &reg, const GridCase &c) {
  constexpr angle_t max_angle = std::numeric_limits<angle_t>::max();
  constexpr angle_t min_angle = std::numeric_limits<angle_t>::min();
  for (const angle_t angle :
       {angle_t(360), angle_t(-360), angle_t(397), angle_t(-397),
        angle_t(32760), angle_t(-32760), max_angle, min_angle}) {
    const auto reduced = static_cast<angle_t>(angle % 360);
    const auto turned = build_grid(gc_array, reg, c, angle);
    const auto reference = build_grid(gc_array, reg, c, reduced);
    const std::string where = c.shape + " at " + std::to_string(angle) +
                              " vs " + std::to_string(reduced);
    for (std::size_t i = 0; i < turned.grid.positions_.size(); ++i) {
      const auto &position = turned.grid.positions_[i];
      const auto &reference_position = reference.grid.positions_[i];
      require(same_tile(position.tile_, reference_position.tile_),
              "tile differs: " + where);
      for (std::size_t k = 0; k < position.tile_images_.size(); ++k)
        require(same_tile(position.tile_images_[k],
                          reference_position.tile_images_[k]),
                "image differs: " + where);
    }
  }
}
// Whether the grid functors accept the dimensions at the angle
bool accepted(const Registries &reg, const std::string &shape,
              const tileidx_t width, const tileidx_t height,
              const angle_t angle) {
  try {
    static_cast<void>(construct_gf_collection<Coord2D>(
        GRID_ORIGIN, {width, height}, shape, {1}, {angle}, reg.gscr, reg.socr,
        reg.ctcr));
    return true;
  } catch (const std::invalid_argument &) {
    return false;
  }
}

void test_dimension_rules(const Registries &reg) {
  for (const angle_t angle : {angle_t(0), angle_t(37), angle_t(180)}) {
    const std::string at = " at " + std::to_string(angle);
    require(accepted(reg, "rectangle", 3, 5, angle), "odd rectangle" + at);
    require(!accepted(reg, "triangle", 3, 2, angle), "odd-width triangle" + at);
    require(accepted(reg, "triangle", 2, 3, angle), "even-width triangle" + at);
    require(!accepted(reg, "hexagon", 2, 3, angle), "odd-height hexagon" + at);
    require(accepted(reg, "hexagon", 3, 2, angle), "even-height hexagon" + at);
    require(accepted(reg, "triangle", 1, 1, angle), "single triangle" + at);
    require(accepted(reg, "hexagon", 1, 1, angle), "single hexagon" + at);
  }
}
} // namespace

int main() {
  init_omp();
  TAArray<GFCollection<Coord2D>> gc_array;
  Registries reg;
  initialize_gsc_registry(reg.gscr);
  initialize_soc_registry(reg.socr);
  initialize_ctc_registry(reg.ctcr);

  for (const auto &c : CASES) {
    test_rigid_rotation(gc_array, reg, c);
    test_large_angles(gc_array, reg, c);
  }
  test_dimension_rules(reg);
  return 0;
}
