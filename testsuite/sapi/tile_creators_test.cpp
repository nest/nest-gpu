/*
 *  tile_creators_test.cpp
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

// Builds cached tile creators for rectangle, triangle and hexagon tiles with
// one or two side lengths, creates a tile from each at both parities and
// prints it. Prints only: it asserts nothing.

#include <cstdio>

#include "coordinate_geometry.h"

#include "gf2d_geometry.h"
#include "tile.h"

using namespace sapi;

int main() {
  std::vector<CachedTileCreator<Coord2D>> ctc_vec(7);
  ctc_vec[0] =
      construct_cached_tile_creator<Coord2D>(TILE_SHAPE::RECTANGLE, {1}, {0});
  ctc_vec[1] =
      construct_cached_tile_creator<Coord2D>(TILE_SHAPE::TRIANGLE, {1}, {0});
  ctc_vec[2] = construct_cached_tile_creator<Coord2D>(TILE_SHAPE::RECTANGLE,
                                                      {1, 2}, {0});
  ctc_vec[3] =
      construct_cached_tile_creator<Coord2D>(TILE_SHAPE::TRIANGLE, {1, 2}, {0});
  ctc_vec[4] = construct_cached_tile_creator<Coord2D>(TILE_SHAPE::RECTANGLE,
                                                      {2, 1}, {0});
  ctc_vec[5] =
      construct_cached_tile_creator<Coord2D>(TILE_SHAPE::TRIANGLE, {2, 1}, {0});
  ctc_vec[6] =
      construct_cached_tile_creator<Coord2D>(TILE_SHAPE::HEXAGON, {1}, {0});
  GridPositionParity<Coord2D> pos_status = {false, false};
  for (const auto &ctc : ctc_vec)
    for (const auto &not_mirrored : {true, false}) {
      pos_status[0] = not_mirrored;
      auto tile = ctc.create_tile(Coord2D(), pos_status);
      printf("\nMirrored %i : tile: %s\n", not_mirrored,
             tile.to_string().c_str());
    }
  return 0;
}
