/*
 *  grid_centering.h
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

#ifndef GRID_CENTERING_H
#define GRID_CENTERING_H

/**
 * @file grid_centering.h
 * @brief The grid origin that centers a grid on 0, from the grid parameters.
 *
 * Holds `centered_grid_origin`, which builds a grid functor collection of its
 * own from the grid parameters and asks `centered_origin`
 * (`gf_collection.h`) for the origin. It is used by the CAPI before any grid
 * exists.
 *
 * @ingroup grids
 */

#include <vector>

#include "gf_collection.h"
#include "gf_creators.h"
#include "spatial_containers.h"

namespace sapi {
/**
 * @brief Grid origin that centers a grid of any tile shape on 0.
 *
 * The centered grid has the mean of its tile centroids at 0 (see
 * `centered_origin`). The origin in `grid_parameters` is ignored. The
 * collection is built with registries of the function's own, since it runs
 * before any grid exists.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param grid_parameters dimensions, tile shape name, side lengths and angles
 * of the grid
 * @return the grid origin, one value per dimension
 * @throws std::invalid_argument for invalid grid parameters (see
 * `construct_gf_collection`)
 * @ingroup grids
 */
template <Coordinate CoordT>
std::vector<space_t>
centered_grid_origin(const GridParameters &grid_parameters) {
  CreatorRegistry<GridTargetPositionShifts<CoordT>> gsc_registry;
  CreatorRegistry<ShiftedOriginCreator<CoordT>> soc_registry;
  CreatorRegistry<CachedTileCreator<CoordT>> ctc_registry;
  initialize_gsc_registry(gsc_registry);
  initialize_soc_registry(soc_registry);
  initialize_ctc_registry(ctc_registry);

  const auto gfc = construct_gf_collection<CoordT>(
      std::vector<space_t>(CoordT::D, 0.), grid_parameters.grid_dimensions_,
      grid_parameters.tile_type_, grid_parameters.tile_side_lengths_,
      grid_parameters.tile_angular_offsets_, gsc_registry, soc_registry,
      ctc_registry);

  std::vector<space_t> origin(CoordT::D);
  centered_origin(gfc).copy_to_vec(origin.begin());
  return origin;
}

} // namespace sapi

#endif
