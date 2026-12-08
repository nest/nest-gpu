/*
 *  mask_creators.h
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

#ifndef MASK_CREATORS_H
#define MASK_CREATORS_H

/**
 * @file mask_creators.h
 * @brief The registries that hold the mask creators by shape name.
 *
 * A registry maps each mask shape name of its dimension (`MASK_SHAPE_NAMES`)
 * to a creator that builds a `Mask` of that shape from its origin, parameters
 * and offset (`construct_mask`). `create_mask_collection` (`mask_collection.h`)
 * looks the creators up by name; a name of the other dimension is not
 * registered and fails the lookup. The registry mechanism is
 * `CreatorRegistry` (`creator_registry.h`). The functions are defined in
 * `mask_creators.cpp`. The terms of masks are defined in `mask.h`.
 *
 * @ingroup masks
 */

#include "coordinates.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Registers the creators of the 2D mask shapes.
 *
 * Registers the circle, ellipse, parallelogram, triangle and annulus under
 * their names in `MASK_SHAPE_NAMES`.
 *
 * @param[in,out] mkr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup masks
 */
void initialize_mk_registry(CreatorRegistry<Mask<Coord2D>> &mkr);

/**
 * @brief Registers the creators of the 3D mask shapes.
 *
 * Registers the ball, ellipsoid, parallelepiped, tetrahedron and spherical
 * shell under their names in `MASK_SHAPE_NAMES`.
 *
 * @param[in,out] mkr registry to fill
 * @throws std::invalid_argument if a name is already registered
 * @ingroup masks
 */
void initialize_mk_registry(CreatorRegistry<Mask<Coord3D>> &mkr);
} // namespace sapi

#endif
