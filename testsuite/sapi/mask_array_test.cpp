/*
 *  mask_array_test.cpp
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

// A MaskCollection cloned into a thread-aligned array reaches every OpenMP
// thread reporting only its blueprint, only its source mask or only its target
// mask as present. Serial.

#include "coordinate_geometry.h"
#include "vp_interface.h"

#include "mask2d_geometry.h"
#include "mask_collection.h"
#include "thread_aligned_array.h"
#include "tile.h"
#include "type_erasure_helpers.h"

using namespace sapi;

int main() {
  init_omp();

  Mask<Coord2D> cb =
      construct_mask<Coord2D>(MASK_SHAPE::CIRCULAR, {}, {1.0}, {});
  MaskCollection<Coord2D> mc;
  mc.blueprint_ = cb;
  TAArray<MaskCollection<Coord2D>> mc_array;
  mc_array.clone(mc);

  assert(mc_array.is_initialized() && mc.has_blueprint() &&
         !mc.has_source_mask() && !mc.has_target_mask());

#pragma omp parallel default(shared)
  {
    const auto mc = mc_array.get_local_thread_item();
    assert(mc->has_blueprint() && !mc->has_source_mask() &&
           !mc->has_target_mask());
  }

  mc = MaskCollection<Coord2D>();
  mc.source_mask_ = cb;
  mc_array.clone(mc);

  assert(mc_array.is_initialized() && !mc.has_blueprint() &&
         mc.has_source_mask() && !mc.has_target_mask());

#pragma omp parallel default(shared)
  {
    const auto mc = mc_array.get_local_thread_item();
    assert(!mc->has_blueprint() && mc->has_source_mask() &&
           !mc->has_target_mask());
  }

  mc = MaskCollection<Coord2D>();
  mc.target_mask_ = cb;
  mc_array.clone(mc);

  assert(mc_array.is_initialized() && !mc.has_blueprint() &&
         !mc.has_source_mask() && mc.has_target_mask());

#pragma omp parallel default(shared)
  {
    const auto mc = mc_array.get_local_thread_item();
    assert(!mc->has_blueprint() && !mc->has_source_mask() &&
           mc->has_target_mask());
  }

  return 0;
}
