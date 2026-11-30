/*
 *  gf3d_creators.cpp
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

#include <array>
#include <cstdint>
#include <utility>

#include "creator_registry.h"
#include "enum_store.h"
#include "gf_creators.h"
#include "tile3d_geometry.h"
#include "type_erasure_helpers.h"

// 3D grid functor creators: the neighbor shift tables of the prism lattices
// and the 3D registries
namespace sapi {
namespace {
// Every shift of the face lattice, in the same layer and in the layers above
// and below: a prism's neighbors are its face neighbors' prisms in the three
// layers around it
GridShiftVector<Coord3D>
stacked_shifts(const GridShiftVector<Coord2D> &face_shifts) {
  GridShiftVector<Coord3D> layers;
  for (const shift_t dz : std::array<shift_t, 3>{-1, 0, 1})
    for (const auto &shift : face_shifts)
      layers.push_back({shift[0], shift[1], dz});
  return layers;
}

// The position-dependent shifts of the face axes are stacked likewise; none
// depend on the z position
GridTargetPositionShifts<Coord3D>
prism_target_position_shifts(const GridTargetPositionShifts<Coord2D> &face) {
  GridDimensionalShifts<Coord3D> dependent;
  for (std::size_t axis = 0; axis < 2; ++axis)
    dependent[axis] = {
        stacked_shifts(face.position_dependent_shifts_[axis].first),
        stacked_shifts(face.position_dependent_shifts_[axis].second)};
  return construct_grid_target_position_shifts<Coord3D>(
      stacked_shifts(face.position_independent_shifts_), std::move(dependent));
}

template <TILE_SHAPE shape>
struct PrismGSCreator final
    : public StateLessCreator<GridTargetPositionShifts<Coord3D>> {
  GridTargetPositionShifts<Coord3D> create() const override {
    CreatorRegistry<GridTargetPositionShifts<Coord2D>> face_registry;
    initialize_gsc_registry(face_registry);
    return prism_target_position_shifts(
        face_registry
            .get_creator(TILE_SHAPE_NAMES[uint8_t(face_shape_3D(shape))])
            ->create());
  }
};
} // namespace

void initialize_gsc_registry(
    CreatorRegistry<GridTargetPositionShifts<Coord3D>> &gscr) {
  gscr.register_creator<PrismGSCreator<TILE_SHAPE::BOX>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::BOX)]);
  gscr.register_creator<PrismGSCreator<TILE_SHAPE::TRIANGULAR_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGULAR_PRISM)]);
  gscr.register_creator<PrismGSCreator<TILE_SHAPE::HEXAGONAL_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGONAL_PRISM)]);
}

void initialize_soc_registry(
    CreatorRegistry<ShiftedOriginCreator<Coord3D>> &socr) {
  socr.register_creator<SOCCreator<Coord3D, TILE_SHAPE::BOX>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::BOX)]);
  socr.register_creator<SOCCreator<Coord3D, TILE_SHAPE::TRIANGULAR_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGULAR_PRISM)]);
  socr.register_creator<SOCCreator<Coord3D, TILE_SHAPE::HEXAGONAL_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGONAL_PRISM)]);
}

void initialize_ctc_registry(
    CreatorRegistry<CachedTileCreator<Coord3D>> &ctcr) {
  ctcr.register_creator<CTCCreator<Coord3D, TILE_SHAPE::BOX>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::BOX)]);
  ctcr.register_creator<CTCCreator<Coord3D, TILE_SHAPE::TRIANGULAR_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::TRIANGULAR_PRISM)]);
  ctcr.register_creator<CTCCreator<Coord3D, TILE_SHAPE::HEXAGONAL_PRISM>>(
      TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::HEXAGONAL_PRISM)]);
}
} // namespace sapi
