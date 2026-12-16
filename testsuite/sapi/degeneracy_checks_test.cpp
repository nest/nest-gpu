/*
 *  degeneracy_checks_test.cpp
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

// Scale-aware degeneracy checks. The enclosing disk of a triangle tile
// (smallest_enclosing_ball) holds its vertices at every size and distance from
// the origin, also for near-right and nearly isosceles triangles. Parallelogram
// and triangular masks are judged flat by the sine of the angle between their
// edges, not by the size of their determinant.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"

using namespace sapi;

namespace {
constexpr double SCALES[] = {1e-9, 1e-7, 1e-5, 1e-3, 1., 1e3};
constexpr double OFFSETS[] = {0., 1e2, 1e4};

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "degeneracy_checks_test: %s\n", what.c_str());
    std::abort();
  }
}

std::string at(const double scale, const double offset) {
  char text[64];
  std::snprintf(text, sizeof text, " (scale %g, offset %g)", scale, offset);
  return text;
}

// The disk holds every vertex, up to the margin of the tile filters (which
// grows with the distance from the origin: the coordinates cannot resolve a
// triangle far smaller than their ulp)
void check_disk_holds_triangle(const std::vector<Coord2D> &triangle,
                               const std::string &where) {
  const auto disk = smallest_enclosing_ball<Coord2D>(triangle);
  const double reach =
      std::sqrt(disk.radius2_) + exact_filter_margin(0., 0., disk);
  for (const auto &vertex : triangle)
    require(distance2(vertex, disk.origin_) <= reach * reach,
            "vertex outside the circumscribed disk: " + where);
}

// Triangles with apex angle 89.5 degrees (acute, not right), nearly isosceles
// ones (legs 0.1% apart), and the exact right isosceles and equilateral
// triangles of the tile trees. At offset 0 the small scales test the scale
// awareness; far from the origin the margin exceeds the smallest triangles,
// which then only guard against regressions.
void test_circumscribed_disks() {
  const double acute = 89.5 * 3.141592653589793 / 180.;
  for (const double scale : SCALES)
    for (const double offset : OFFSETS) {
      const Coord2D o = construct_coord_2D(offset, 0.5 * offset);
      const Coord2D apex = o + construct_coord_2D(0., scale);

      // Apex angle `acute` between the legs to the base vertices
      check_disk_holds_triangle(
          {o + construct_coord_2D(-scale * std::sin(acute / 2), 0.),
           o + construct_coord_2D(scale * std::sin(acute / 2), 0.),
           o + construct_coord_2D(0., scale * std::cos(acute / 2))},
          "near-right acute triangle" + at(scale, offset));
      check_disk_holds_triangle(
          {o, o + construct_coord_2D(scale, 0.),
           o + construct_coord_2D(scale * std::cos(acute),
                                  scale * std::sin(acute))},
          "near-right acute corner" + at(scale, offset));

      check_disk_holds_triangle(
          {o + construct_coord_2D(-scale, 0.),
           o + construct_coord_2D(1.001 * scale, 0.), apex},
          "nearly isosceles triangle" + at(scale, offset));
      check_disk_holds_triangle({o, o + construct_coord_2D(scale, 0.),
                                 o + construct_coord_2D(0., scale)},
                                "right isosceles triangle" + at(scale, offset));
      check_disk_holds_triangle(
          {o, o + construct_coord_2D(scale, 0.),
           o + construct_coord_2D(0.5 * scale, 0.8660254037844386 * scale)},
          "equilateral triangle" + at(scale, offset));
    }
}

bool constructs(const MASK_SHAPE shape, const std::vector<double> &params) {
  try {
    construct_mask<Coord2D>(shape, {1., 2.}, params, {});
    return true;
  } catch (const std::invalid_argument &) {
    return false;
  }
}

// Mask params whose cell edges have length `scale` and the angle `angle`
// between them: the triangle's edges are its vectors, the parallelogram's
// edges are twice its half-edges
std::vector<double> cell_params(const MASK_SHAPE shape, const double scale,
                                const double angle) {
  const double e0x = scale, e0y = 0.;
  const double e1x = scale * std::cos(angle), e1y = scale * std::sin(angle);
  if (shape == MASK_SHAPE::TRIANGULAR)
    return {e0x, e0y, e1x, e1y};
  return {e0x / 2, e0y / 2, e1x / 2, e1y / 2};
}

// Flat cells (the sign of the determinant within rounding) are rejected at
// every scale; thin and fair cells, down to slivers just above that bound, are
// accepted at every scale the absolute size check admits (squared size above
// SP_EPSILON)
void test_flat_masks() {
  for (const MASK_SHAPE shape :
       {MASK_SHAPE::PARALLELOGRAM, MASK_SHAPE::TRIANGULAR}) {
    const std::string name =
        shape == MASK_SHAPE::TRIANGULAR ? "triangle" : "parallelogram";
    for (const double scale : SCALES) {
      const std::string where = name + at(scale, 0.);
      require(!constructs(
                  shape, cell_params(shape, scale, 0.1 * EDGE_PRODUCT_REL_TOL)),
              "flat mask accepted: " + where);
      require(!constructs(shape, cell_params(shape, scale, 0.)),
              "degenerate mask accepted: " + where);
      if (1e-7 <= scale) {
        require(constructs(shape, cell_params(shape, scale, 1.)),
                "fair mask rejected: " + where);
        // A null edge next to that fair one, at sizes the size check
        // admits: rejected by its determinant, exactly 0
        for (std::size_t first = 0; first < 4; first += 2) {
          auto params = cell_params(shape, scale, 1.);
          params[first] = params[first + 1] = 0.;
          require(!constructs(shape, params),
                  "mask with a null edge accepted: " + where);
        }
        require(constructs(shape, cell_params(shape, scale, 1e-4)),
                "thin mask rejected: " + where);
        require(constructs(shape, cell_params(shape, scale, 1e-12)),
                "sliver mask rejected: " + where);
        require(constructs(shape,
                           cell_params(shape, scale, 3 * EDGE_PRODUCT_REL_TOL)),
                "mask just above the sine bound rejected: " + where);
      }
    }
  }
}
} // namespace

int main() {
  test_circumscribed_disks();
  test_flat_masks();
  return 0;
}
