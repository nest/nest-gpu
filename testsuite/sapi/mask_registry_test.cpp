/*
 *  mask_registry_test.cpp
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

// The mask registry creates circular, parallelogram, elliptical, triangular
// and annular masks by name, with the expected shape, anchor, bounding disk
// and helper scalars and vectors. Serial.

#include <algorithm>
#include <array>

#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "type_erasure_helpers.h"

#include "mask2d_geometry.h"
#include "mask_creators.h"
#include "tile.h"

using namespace sapi;

int main() {
  CreatorRegistry<Mask<Coord2D>> mkr;
  initialize_mk_registry(mkr);

  auto m = mkr.get_creator("circular")->create({}, {0.5}, {});
  assert(m.shape_ == MASK_SHAPE::CIRCULAR &&
         almost_equal(m.bounding_disk_.radius2_, 0.25) && m.anchor_.is_null() &&
         m.helper_scalars_.empty() && m.helper_vectors_.empty());

  m = mkr.get_creator("parallelogram")->create({1, 2}, {1, 0, 0, 1}, {});
  // The disk through the corners, widened like the triangle's
  assert(m.shape_ == MASK_SHAPE::PARALLELOGRAM &&
         almost_equal(m.bounding_disk_.radius2_,
                      2 * (1 + 2 * EXACT_FILTER_REL_TOL)) &&
         m.anchor_ == construct_coord_2D(1, 2) &&
         m.bounding_disk_.origin_ == construct_coord_2D(1, 2) &&
         m.helper_scalars_.size() == 3 &&
         almost_equal(m.helper_scalars_.at(0), 4) &&
         m.helper_vectors_.size() == 4 &&
         m.helper_vectors_.at(3) == construct_coord_2D(-1, 1));
  // The cell tolerances, from the corner anchor - a0 along a0 - a1, a0 + a1
  std::array<space_t, 2> tolerances;
  cell_tolerances<Coord2D>(CellEdges<Coord2D>(m.helper_vectors_.data() + 1, 2),
                           vector_norm2(m.anchor_), tolerances);
  assert(std::ranges::equal(stored_cell_tolerances<Coord2D>(m.helper_scalars_),
                            tolerances));

  // The ellipse stores the (cos, sin) of its rotation
  m = mkr.get_creator("elliptical")->create({}, {1, 0.5, 90}, {});
  assert(m.shape_ == MASK_SHAPE::ELLIPTICAL &&
         almost_equal(m.bounding_disk_.radius2_, 1) && m.anchor_.is_null() &&
         m.helper_scalars_.empty() && m.helper_vectors_.size() == 2 &&
         m.helper_vectors_.at(0) == construct_coord_2D(1, 0.25) &&
         m.helper_vectors_.at(1) == construct_coord_2D(0, 1));

  m = mkr.get_creator("triangular")->create({}, {1, 1, -1, 1}, {10, 1});
  // Smallest enclosing disk of the right triangle {0, (1,1), (-1,1)} anchored
  // at the offset (10, 1): centered on the hypotenuse midpoint, radius^2 1
  // widened by 2 EXACT_FILTER_REL_TOL
  assert(m.shape_ == MASK_SHAPE::TRIANGULAR &&
         leq_test(1, m.bounding_disk_.radius2_) &&
         m.bounding_disk_.radius2_ <= 1 + 2 * EXACT_FILTER_REL_TOL &&
         m.anchor_ == construct_coord_2D(10, 1) &&
         m.bounding_disk_.origin_ == construct_coord_2D(10, 2) &&
         m.helper_scalars_.size() == 3 &&
         almost_equal(m.helper_scalars_.at(0), 2) &&
         m.helper_vectors_.size() == 2);
  cell_tolerances<Coord2D>(CellEdges<Coord2D>(m.helper_vectors_.data(), 2),
                           vector_norm2(m.anchor_), tolerances);
  assert(std::ranges::equal(stored_cell_tolerances<Coord2D>(m.helper_scalars_),
                            tolerances));

  m = mkr.get_creator("annular")->create({1, 2}, {0.5, 2}, {});
  assert(m.shape_ == MASK_SHAPE::ANNULAR &&
         almost_equal(m.bounding_disk_.radius2_, 4) &&
         almost_equal(m.bounding_disk_.radius_, 2) &&
         m.anchor_ == construct_coord_2D(1, 2) &&
         m.bounding_disk_.origin_ == construct_coord_2D(1, 2) &&
         m.helper_scalars_.size() == 2 &&
         almost_equal(m.helper_scalars_.at(0), 0.25) &&
         almost_equal(m.helper_scalars_.at(1), 0.5) &&
         m.helper_vectors_.empty());

  return 0;
}
