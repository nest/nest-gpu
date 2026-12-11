/*
 *  mask_creators.cpp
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

#include "mask_creators.h"
#include "creator_registry.h"
#include "mask2d_geometry.h"
#include "mask3d_geometry.h"
#include "type_erasure_helpers.h"

/**
 * @file mask_creators.cpp
 * @brief The mask creator of one shape and the registries of the 2D and 3D
 * mask shapes.
 *
 * `MaskCreator` is one class for every shape, parameterized by the shape, and
 * the `initialize_mk_registry` functions declared in `mask_creators.h` register
 * it once per shape of the dimension under the shape's name. The terms of masks
 * are defined in `mask.h`.
 *
 * @ingroup masks
 */

namespace sapi {
/**
 * @brief Creator of the masks of one shape.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam shape mask shape of the dimension of `CoordT`
 * @ingroup masks
 */
template <Coordinate CoordT, MASK_SHAPE shape>
struct MaskCreator final : public StateLessCreator<Mask<CoordT>> {
  /**
   * @brief Creates a mask of `shape`.
   *
   * @param origin origin of the mask, empty for a blueprint
   * @param params shape parameters
   * @param offset offset of the anchor from the origin
   * @return the mask (`construct_mask`)
   * @throws std::invalid_argument if the origin, parameters or offset are
   * invalid for the shape
   */
  Mask<CoordT> create(const std::vector<space_t> &origin,
                      const std::vector<space_t> &params,
                      const std::vector<space_t> &offset) const override {
    return construct_mask<CoordT>(shape, origin, params, offset);
  }
};

void initialize_mk_registry(CreatorRegistry<Mask<Coord2D>> &mkr) {
  mkr.register_creator<MaskCreator<Coord2D, MASK_SHAPE::CIRCULAR>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::CIRCULAR)]);
  mkr.register_creator<MaskCreator<Coord2D, MASK_SHAPE::ELLIPTICAL>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::ELLIPTICAL)]);
  mkr.register_creator<MaskCreator<Coord2D, MASK_SHAPE::PARALLELOGRAM>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::PARALLELOGRAM)]);
  mkr.register_creator<MaskCreator<Coord2D, MASK_SHAPE::TRIANGULAR>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::TRIANGULAR)]);
  mkr.register_creator<MaskCreator<Coord2D, MASK_SHAPE::ANNULAR>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::ANNULAR)]);
}

void initialize_mk_registry(CreatorRegistry<Mask<Coord3D>> &mkr) {
  mkr.register_creator<MaskCreator<Coord3D, MASK_SHAPE::SPHERICAL>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::SPHERICAL)]);
  mkr.register_creator<MaskCreator<Coord3D, MASK_SHAPE::ELLIPSOIDAL>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::ELLIPSOIDAL)]);
  mkr.register_creator<MaskCreator<Coord3D, MASK_SHAPE::PARALLELEPIPED>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::PARALLELEPIPED)]);
  mkr.register_creator<MaskCreator<Coord3D, MASK_SHAPE::TETRAHEDRAL>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::TETRAHEDRAL)]);
  mkr.register_creator<MaskCreator<Coord3D, MASK_SHAPE::SPHERICAL_SHELL>>(
      MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::SPHERICAL_SHELL)]);
}
} // namespace sapi
