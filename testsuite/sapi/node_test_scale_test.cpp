/*
 *  node_test_scale_test.cpp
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

// The node tests of every 2D mask shape are independent of the length scale:
// at every mask size, a point on the boundary moved inward by a relative 1e-12
// is in, and one moved outward by a relative 1e-9 is out, through the one-node
// (source/target mask) and the pair (blueprint) forms. An absolute tolerance
// floor on the squared distances accepted the outer points of small circles,
// ellipses and annuli. Far from the origin, the corner nodes of parallelogram
// and triangular masks pass the bounding-disk prefilter, which the rounding of
// their displacements would otherwise push out of a disk through the corners.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"

using namespace sapi;

namespace {
constexpr double SCALES[] = {1e-7, 1e-5, 1e-3, 1e-1, 1., 1e3};
constexpr double INWARD = 1e-12;
constexpr double OUTWARD = 1e-9;

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "node_test_scale_test: %s\n", what.c_str());
    std::abort();
  }
}

std::string at(const char *what, const char *shape, const double scale,
               const bool centered) {
  char text[128];
  std::snprintf(text, sizeof text, "%s: %s mask, scale %g, anchor %s", what,
                shape, scale, centered ? "at the origin" : "off the origin");
  return text;
}

// Seen from the anchor, boundary * (1 - INWARD) is inside the boundary and
// boundary * (1 + OUTWARD) outside, through both node test forms; the mask
// holds the inside point for an outer boundary, the outside one for an inner
void check_boundary(const Mask<Coord2D> &mask, const Coord2D &boundary,
                    const bool boundary_is_outer, const char *shape,
                    const double scale) {
  const bool centered = mask.anchor_.x_ == 0 && mask.anchor_.y_ == 0;
  // Pair form: the source node a, the target node b = a + anchor + displacement
  const Coord2D source = construct_coord_2D(5 * scale, -7 * scale);
  for (const double step : {-INWARD, OUTWARD}) {
    const Coord2D point = boundary * (1 + step);
    const bool in = (step < 0) == boundary_is_outer;
    const char *what = in ? "point inside the boundary rejected"
                          : "point outside the boundary accepted";
    require(mask.coord_in_mask(mask.anchor_ + point).first == in,
            at(what, shape, scale, centered));
    require(mask.coord_in_mask(source, source + mask.anchor_ + point).first ==
                in,
            at(what, shape, scale, centered));
  }
}

void check_scale(const double s, const std::vector<space_t> &origin) {
  const auto circle =
      construct_mask<Coord2D>(MASK_SHAPE::CIRCULAR, origin, {s}, {});
  check_boundary(circle, construct_coord_2D(0.6 * s, 0.8 * s), true, "circular",
                 s);

  const auto ellipse =
      construct_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, origin, {2 * s, s}, {});
  for (const double t : {0.3, 1.1, 2.5})
    check_boundary(ellipse,
                   construct_coord_2D(2 * s * std::cos(t), s * std::sin(t)),
                   true, "elliptical", s);

  const auto annulus =
      construct_mask<Coord2D>(MASK_SHAPE::ANNULAR, origin, {0.5 * s, s}, {});
  check_boundary(annulus, construct_coord_2D(0.6 * s, 0.8 * s), true,
                 "annular (outer edge)", s);
  check_boundary(annulus, construct_coord_2D(0.3 * s, 0.4 * s), false,
                 "annular (inner edge)", s);

  // Half-edges e0, e1: the edge midpoint e0 seen from the center lies on the
  // boundary
  const auto parallelogram =
      construct_mask<Coord2D>(MASK_SHAPE::PARALLELOGRAM, origin,
                              {0.35 * s, -0.15 * s, 0.65 * s, 0.35 * s}, {});
  check_boundary(parallelogram, construct_coord_2D(0.35 * s, -0.15 * s), true,
                 "parallelogram", s);

  // Edge vectors u, v from the anchor vertex: (u + v) / 2 lies on the
  // opposite edge
  const auto triangle = construct_mask<Coord2D>(
      MASK_SHAPE::TRIANGULAR, origin, {s, 0.1 * s, 0.2 * s, 0.9 * s}, {});
  check_boundary(
      triangle,
      construct_coord_2D(0.5 * (s + 0.2 * s), 0.5 * (0.1 * s + 0.9 * s)), true,
      "triangular", s);
}

// Corners seen from the anchor: the parallelogram's are +- e0 +- e1 for its
// half-edges, the triangle's the anchor vertex and the edge vectors.
// Nodes on them are in the mask, with the anchor and the source node 1e5 mask
// sizes from the origin
void check_far_corners(const double s) {
  const std::vector<space_t> origin = {1e5 * s, -0.7e5 * s};
  const Coord2D source = construct_coord_2D(-0.4e5 * s, 0.9e5 * s);
  const Coord2D e0 = construct_coord_2D(0.35 * s, -0.15 * s);
  const Coord2D e1 = construct_coord_2D(0.65 * s, 0.35 * s);
  const auto parallelogram = construct_mask<Coord2D>(
      MASK_SHAPE::PARALLELOGRAM, origin, {e0.x_, e0.y_, e1.x_, e1.y_}, {});
  for (const Coord2D &corner : {e0 + e1, e1 - e0, (e0 + e1) * -1., e0 - e1}) {
    require(parallelogram.coord_in_mask(parallelogram.anchor_ + corner).first,
            at("corner node rejected", "parallelogram", s, false));
    require(parallelogram
                .coord_in_mask(source, source + parallelogram.anchor_ + corner)
                .first,
            at("corner node rejected", "parallelogram", s, false));
  }

  const Coord2D u = construct_coord_2D(s, 0.1 * s);
  const Coord2D v = construct_coord_2D(0.2 * s, 0.9 * s);
  const auto triangle = construct_mask<Coord2D>(MASK_SHAPE::TRIANGULAR, origin,
                                                {u.x_, u.y_, v.x_, v.y_}, {});
  for (const Coord2D &corner : {Coord2D(), u, v}) {
    require(triangle.coord_in_mask(triangle.anchor_ + corner).first,
            at("corner node rejected", "triangular", s, false));
    require(triangle.coord_in_mask(source, source + triangle.anchor_ + corner)
                .first,
            at("corner node rejected", "triangular", s, false));
  }
}
} // namespace

int main() {
  for (const double s : SCALES) {
    check_scale(s, {});
    check_scale(s, {3 * s, -2 * s});
    check_far_corners(s);
  }
  return 0;
}
