/*
 *  blueprint_headroom_test.cpp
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

// Headroom of the blueprint filter margin over the node test's overshoot.
// Thin parallelogram and triangle blueprints (aspect 1e4 to 1e7; the short
// face, the sum face of a triangle and its short leg) accept nodes a little
// beyond the exact face. Tiles of radius R/5 and R/4 (R the mask's bounding
// radius) touch the farthest accepted node, at the driver placements that
// make the margins smallest. The point and pair filters must keep the tiles,
// and their margins must stay at least HEADROOM times the overshoot: the
// measured headroom is at least 12, so a change of the margin or of the cell
// tolerances that eats most of it fails here before it loses connections.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"
#include "tile.h"

using namespace sapi;

namespace {
constexpr double HEADROOM = 10.;

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "blueprint_headroom_test: %s\n", what.c_str());
    std::abort();
  }
}

// Farthest distance in (0, 1e-2] that the predicate accepts: geometric scan,
// then bisection
template <typename F> double farthest_accepted(F accepted) {
  double last = 0;
  for (double d = 1e-16; d <= 1e-2; d *= 1.25)
    if (accepted(d))
      last = d;
  double low = last, high = last == 0 ? 1e-16 : last * 1.25;
  for (int step = 0; step < 200; ++step) {
    const double mid = 0.5 * (low + high);
    if (mid == low || mid == high)
      break;
    (accepted(mid) ? low : high) = mid;
  }
  return low;
}

struct ThinCase {
  const char *name;
  MASK_SHAPE shape;
  std::vector<space_t> unit_params; // with the short edge l = 1
  double face_x;    // x of the tested face relative to the anchor
  double direction; // +1 or -1: outward along x
};

void check_blueprint_headroom() {
  // par: half-edges (1, 0), (0, l), face x = 1; tri: edges (1, 0), (1, l),
  // sum face x = 1; trir: edges (1, 0), (0, l), short leg x = 0
  const ThinCase cases[] = {
      {"parallelogram", MASK_SHAPE::PARALLELOGRAM, {1., 0., 0., 1.}, 1., 1.},
      {"triangle (sum face)", MASK_SHAPE::TRIANGULAR, {1., 0., 1., 1.}, 1., 1.},
      {"triangle (short leg)",
       MASK_SHAPE::TRIANGULAR,
       {1., 0., 0., 1.},
       0.,
       -1.}};
  double min_ratio = 1e300;
  for (const ThinCase &c : cases)
    for (const double aspect : {1e4, 1e5, 1e6, 1e7}) {
      const double l = 1. / aspect;
      std::vector<space_t> params = c.unit_params;
      params[3] *= l;
      // The offset puts the bounding disk's center at (R/5, 0)
      const auto unshifted = construct_mask<Coord2D>(c.shape, {}, params, {});
      const double R = unshifted.bounding_disk_.radius_;
      const double anchor_x = R / 5 - unshifted.bounding_disk_.origin_.x_;
      const auto mask =
          construct_mask<Coord2D>(c.shape, {}, params, {anchor_x, 0.});
      const double ray_y = c.shape == MASK_SHAPE::PARALLELOGRAM ? 0. : l / 2;
      for (const double tile_fraction : {0.2, 0.25}) {
        const double side = std::sqrt(2.) * tile_fraction * R;
        // The driver at x = shift; the node beyond the face along the ray
        const auto check = [&](const double shift) {
          const Coord2D driver = construct_coord_2D(shift, 0.);
          const auto node_at = [&](const double d) {
            return construct_coord_2D(
                shift + anchor_x + c.face_x + c.direction * d, ray_y);
          };
          const double accepted = farthest_accepted([&](const double d) {
            return mask.coord_in_mask(driver, node_at(d)).first;
          });
          const Coord2D node = node_at(accepted);
          const long double overshoot =
              (static_cast<long double>(node.x_) - shift - anchor_x) *
                  c.direction -
              c.direction * c.face_x;
          // Tile b holds the node on its near face, tile a the driver on its
          // far face
          const Tile<Coord2D> b(
              TILE_SHAPE::RECTANGLE,
              construct_coord_2D(node.x_ + c.direction * side / 2, ray_y),
              {side}, {});
          const Tile<Coord2D> a(
              TILE_SHAPE::RECTANGLE,
              construct_coord_2D(shift - c.direction * side / 2, 0.), {side},
              {});
          char text[200];
          std::snprintf(text, sizeof text,
                        "%s blueprint, aspect %g, tiles of radius %g R, "
                        "driver at %g",
                        c.name, aspect, tile_fraction, shift);
          require(mask.overlap_with_tile_surface(driver, b),
                  std::string("point filter loses the farthest node: ") + text);
          require(mask.tiles_within_mask_range(a, b),
                  std::string("pair filter loses the farthest node: ") + text);
          // A node beyond the face is always accepted (the cell tolerance
          // is positive); without one the ratio check would test nothing
          require(0 < overshoot,
                  std::string("no node accepted beyond the face: ") + text);
          // The margins of the two blueprint filters (mask.h)
          const CircumscribedRadius<Coord2D> driver_disk{.radius2_ = 0.,
                                                         .origin_ = driver};
          const double point_margin = exact_filter_margin(
              mask.position_scale_, mask.node_band_, mask.bounding_disk_,
              driver_disk, b.c_radius_);
          const double pair_margin = exact_filter_margin(
              mask.position_scale_, mask.node_band_, mask.bounding_disk_,
              a.c_radius_, b.c_radius_);
          const double ratio = std::min(point_margin, pair_margin) /
                               static_cast<double>(overshoot);
          min_ratio = std::min(min_ratio, ratio);
          require(HEADROOM <= ratio, "margin below " +
                                         std::to_string(HEADROOM) +
                                         " times the overshoot (" +
                                         std::to_string(ratio) + "): " + text);
        };
        // Placements: driver at the origin, and the shifts along x that
        // minimize the summed squared center norms of the two filters
        const double node_x = anchor_x + c.face_x;
        const double a_center = -c.direction * side / 2;
        const double b_center = node_x + c.direction * side / 2;
        const double origin2 = vector_norm2(mask.bounding_disk_.origin_);
        double pair_shift = 0, point_shift = 0, best_pair = 1e300,
               best_point = 1e300;
        for (double shift = -4; shift <= 4; shift += 1e-3) {
          const double pair = origin2 + shift * shift +
                              (shift + a_center) * (shift + a_center) +
                              (shift + b_center) * (shift + b_center);
          const double point =
              origin2 + shift * shift + (shift + b_center) * (shift + b_center);
          if (pair < best_pair) {
            best_pair = pair;
            pair_shift = shift;
          }
          if (point < best_point) {
            best_point = point;
            point_shift = shift;
          }
        }
        for (const double shift : {0., pair_shift, point_shift})
          check(shift);
      }
    }
  std::printf("blueprint_headroom_test: headroom at least %g\n", min_ratio);
}

} // namespace

int main() {
  check_blueprint_headroom();
  return 0;
}
