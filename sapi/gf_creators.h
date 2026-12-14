/*
 *  gf_creators.h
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

#ifndef GF_CREATORS_H
#define GF_CREATORS_H

/**
 * @file gf_creators.h
 * @brief Creators that build the grid functors by tile shape name, and the
 * registries that hold them.
 *
 * `SOCCreator` and `CTCCreator` create the shifted origin creator and the
 * cached tile creator of any shape; the creators of the neighbor shift tables
 * are per shape and dimension and live in `gf2d_creators.cpp` and
 * `gf3d_creators.cpp`, which also define the `initialize_*_registry`
 * functions declared here. A registry maps each shape name of the dimension
 * (`TILE_SHAPE_NAMES`) to its creator, and `construct_gf_collection`
 * (`gf_collection.h`) looks the creators up by that name.
 *
 * @ingroup grids
 */

#include <vector>

#include "coordinates.h"
#include "creator_registry.h"
#include "grid_functors.h"
#include "sapi_forward_declarations.h"
#include "type_erasure_helpers.h"

namespace sapi {
/**
 * @brief Creator of the shifted origin creator of one tile shape.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam shape tile shape of the dimension of `CoordT`
 * @ingroup grids
 */
template <Coordinate CoordT, TILE_SHAPE shape>
struct SOCCreator final
    : public StateLessCreator<ShiftedOriginCreator<CoordT>> {
  /**
   * @brief Creates the shifted origin creator of `shape`.
   *
   * @param side_lengths side lengths of the tiles
   * @param angular_offsets angles of the grid in degrees
   * @return the initialized creator (`construct_shifted_origin_creator`)
   * @throws std::invalid_argument if the tile parameters are invalid for the
   * shape
   */
  ShiftedOriginCreator<CoordT>
  create(const std::vector<space_t> &side_lengths,
         const std::vector<space_t> &angular_offsets) const override {
    return construct_shifted_origin_creator<CoordT>(shape, side_lengths,
                                                    angular_offsets);
  }
};

/**
 * @brief Creator of the cached tile creator of one tile shape.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam shape tile shape of the dimension of `CoordT`
 * @ingroup grids
 */
template <Coordinate CoordT, TILE_SHAPE shape>
struct CTCCreator final : public StateLessCreator<CachedTileCreator<CoordT>> {
  /**
   * @brief Creates the cached tile creator of `shape`.
   *
   * @param side_lengths side lengths of the tiles
   * @param angular_offsets angles of the grid in degrees
   * @return the initialized creator (`construct_cached_tile_creator`)
   * @throws std::invalid_argument if the tile parameters are invalid for the
   * shape
   */
  CachedTileCreator<CoordT>
  create(const std::vector<space_t> &side_lengths,
         const std::vector<space_t> &angular_offsets) const override {
    return construct_cached_tile_creator<CoordT>(shape, side_lengths,
                                                 angular_offsets);
  }
};

/**
 * @brief Registers the neighbor shift table creators of the 2D tile shapes.
 *
 * Registers the rectangle, triangle and hexagon tables under their names in
 * `TILE_SHAPE_NAMES`; defined in `gf2d_creators.cpp`.
 *
 * @param[in,out] gscr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_gsc_registry(
    CreatorRegistry<GridTargetPositionShifts<Coord2D>> &gscr);

/**
 * @brief Registers the neighbor shift table creators of the 3D tile shapes.
 *
 * Registers the box, triangular prism and hexagonal prism tables under their
 * names in `TILE_SHAPE_NAMES`; defined in `gf3d_creators.cpp`. Each is the
 * table of the prism's face shape stacked over the layers -1, 0 and 1.
 *
 * @param[in,out] gscr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_gsc_registry(
    CreatorRegistry<GridTargetPositionShifts<Coord3D>> &gscr);

/**
 * @brief Registers the shifted origin creators of the 2D tile shapes.
 *
 * Registers `SOCCreator` for the rectangle, triangle and hexagon under their
 * names in `TILE_SHAPE_NAMES`; defined in `gf2d_creators.cpp`.
 *
 * @param[in,out] socr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_soc_registry(
    CreatorRegistry<ShiftedOriginCreator<Coord2D>> &socr);

/**
 * @brief Registers the shifted origin creators of the 3D tile shapes.
 *
 * Registers `SOCCreator` for the box, triangular prism and hexagonal prism
 * under their names in `TILE_SHAPE_NAMES`; defined in `gf3d_creators.cpp`.
 *
 * @param[in,out] socr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_soc_registry(
    CreatorRegistry<ShiftedOriginCreator<Coord3D>> &socr);

/**
 * @brief Registers the cached tile creators of the 2D tile shapes.
 *
 * Registers `CTCCreator` for the rectangle, triangle and hexagon under their
 * names in `TILE_SHAPE_NAMES`; defined in `gf2d_creators.cpp`.
 *
 * @param[in,out] ctcr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_ctc_registry(CreatorRegistry<CachedTileCreator<Coord2D>> &ctcr);

/**
 * @brief Registers the cached tile creators of the 3D tile shapes.
 *
 * Registers `CTCCreator` for the box, triangular prism and hexagonal prism
 * under their names in `TILE_SHAPE_NAMES`; defined in `gf3d_creators.cpp`.
 *
 * @param[in,out] ctcr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup grids
 */
void initialize_ctc_registry(CreatorRegistry<CachedTileCreator<Coord3D>> &ctcr);
} // namespace sapi

#endif
