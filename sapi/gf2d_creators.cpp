/*
 *  gf2d_creators.cpp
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

#include "creator_registry.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "type_erasure_helpers.h"

/**
 * @file gf2d_creators.cpp
 * @brief The 2D grid functor creators: the neighbor shift tables of each 2D
 * tile shape and the 2D registries.
 *
 * A neighbor shift table (`GridTargetPositionShifts`) lists the grid shifts
 * from a tile to the tiles that can be its neighbors. The shifts independent
 * of the position are always applied; `position_dependent_shifts_` holds, for
 * each axis, a pair of shift lists: the first is applied when the tile's
 * index along that axis is even, the second when it is odd. The registries
 * are filled by shape name (`TILE_SHAPE_NAMES`). The 3D counterparts are in
 * `gf3d_creators.cpp`.
 *
 * @ingroup grids
 */

namespace sapi {
/**
 * @brief Creator of the neighbor shift table of rectangle grids.
 *
 * The table holds the 3 by 3 block of shifts around the tile (itself
 * included) and no position-dependent shifts.
 *
 * @ingroup grids
 */
struct RectangleGSCreator final
    : public StateLessCreator<GridTargetPositionShifts<Coord2D>> {
  /** @return The shift table of rectangle grids. */
  GridTargetPositionShifts<Coord2D> create() const override {
    return construct_grid_target_position_shifts<Coord2D>(
        GridShiftVector<Coord2D>{{-1, 1},
                                 {0, 1},
                                 {1, 1},
                                 {-1, 0},
                                 {0, 0},
                                 {1, 0},
                                 {-1, -1},
                                 {0, -1},
                                 {1, -1}},
        GridDimensionalShifts<Coord2D>{});
  }
};

/**
 * @brief Creator of the neighbor shift table of triangle grids.
 *
 * Position-independent shifts: the 11 shifts listed in the table (itself
 * included). Position-dependent shifts along x: two more, which differ with
 * the parity of the tile's x index because the triangles alternate in
 * orientation.
 *
 * @ingroup grids
 */
struct TriangleGSCreator final
    : public StateLessCreator<GridTargetPositionShifts<Coord2D>> {
  /** @return The shift table of triangle grids. */
  GridTargetPositionShifts<Coord2D> create() const override {
    return construct_grid_target_position_shifts<Coord2D>(
        GridShiftVector<Coord2D>{// down, up, left, right
                                 {0, -1},
                                 {0, 1},
                                 {-1, 0},
                                 {1, 0},
                                 // 2 * left, 2 * right, up + right, down + left
                                 {-2, 0},
                                 {2, 0},
                                 {1, 1},
                                 {-1, -1},
                                 // up + 2 * right, down + 2 * left, self
                                 {2, 1},
                                 {-2, -1},
                                 {0, 0}},
        GridDimensionalShifts<Coord2D>{
            GridShiftVectorPair<Coord2D>{
                GridShiftVector<Coord2D>{
                    // if x pos is even, up + left, up +  3 * right
                    {-1, 1},
                    {3, 1},
                },
                GridShiftVector<Coord2D>{
                    // if x pos is odd, down + right, down + 3 * left
                    {1, -1},
                    {-3, -1}}},
            GridShiftVectorPair<Coord2D>{}});
  }
};

/**
 * @brief Creator of the neighbor shift table of hexagon grids.
 *
 * Position-independent shifts: down, up, left, right and itself.
 * Position-dependent shifts along y: two diagonal neighbors, on the left for
 * even y and on the right for odd y, because odd rows are offset by half a
 * column.
 *
 * @ingroup grids
 */
struct HexagonGSCreator final
    : public StateLessCreator<GridTargetPositionShifts<Coord2D>> {
  /** @return The shift table of hexagon grids. */
  GridTargetPositionShifts<Coord2D> create() const override {
    return construct_grid_target_position_shifts<Coord2D>(
        GridShiftVector<Coord2D>{// down, up, left, right, self
                                 {0, -1},
                                 {0, 1},
                                 {-1, 0},
                                 {1, 0},
                                 {0, 0}},
        GridDimensionalShifts<Coord2D>{
            GridShiftVectorPair<Coord2D>{},
            GridShiftVectorPair<Coord2D>{
                GridShiftVector<Coord2D>{
                    // if y pos is even, up + left, down + left
                    {-1, 1},
                    {-1, -1}},
                GridShiftVector<Coord2D>{
                    // if y pos is odd, up + right, down + right
                    {1, 1},
                    {1, -1}}}});
  }
};

void initialize_gsc_registry(
    CreatorRegistry<GridTargetPositionShifts<Coord2D>> &gscr) {
  gscr.register_creator<RectangleGSCreator>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::RECTANGLE)]);
  gscr.register_creator<TriangleGSCreator>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGLE)]);
  gscr.register_creator<HexagonGSCreator>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGON)]);
}

void initialize_soc_registry(
    CreatorRegistry<ShiftedOriginCreator<Coord2D>> &socr) {
  socr.register_creator<SOCCreator<Coord2D, TILE_SHAPE::RECTANGLE>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::RECTANGLE)]);
  socr.register_creator<SOCCreator<Coord2D, TILE_SHAPE::TRIANGLE>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGLE)]);
  socr.register_creator<SOCCreator<Coord2D, TILE_SHAPE::HEXAGON>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGON)]);
}

void initialize_ctc_registry(
    CreatorRegistry<CachedTileCreator<Coord2D>> &ctcr) {
  ctcr.register_creator<CTCCreator<Coord2D, TILE_SHAPE::RECTANGLE>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::RECTANGLE)]);
  ctcr.register_creator<CTCCreator<Coord2D, TILE_SHAPE::TRIANGLE>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGLE)]);
  ctcr.register_creator<CTCCreator<Coord2D, TILE_SHAPE::HEXAGON>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGON)]);
}
} // namespace sapi
