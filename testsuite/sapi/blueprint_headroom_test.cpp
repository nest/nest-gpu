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

// Headroom of the filter margin over the node test's overshoot, in 2D and
// 3D. Thin parallelotope and simplex masks (aspect 1e2 to 1e7, ten per decade:
// the worst case lies between decades) accept nodes a little beyond a face:
// the end face of a parallelotope, the sum face of a simplex and its short
// face at the corner. A square or cube tile of side sqrt(2) 1e-3 R or
// sqrt(2) R/5 (R the mask's bounding radius) holds the farthest accepted node
// on its near face, at the placements that make the margins smallest. As a
// blueprint, the point and pair filters must keep the tile; as a source mask,
// the tile overlap and leaf filters. Their margins must stay at least
// HEADROOM times the overshoot. The measured minimum is about 7 (2D) and 6
// (3D), at the sum face of thin simplices; the margin without the node band
// leaves little more than 1 there, so a change to the node band, the margin
// or the cell tolerances fails here before it loses connections.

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
constexpr double HEADROOM = 5.;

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

template <Coordinate CoordT>
CoordT point(const double x, const double y, const double z) {
  if constexpr (CoordT::D == 2)
    return construct_coord_2D(x, y);
  else
    return construct_coord_3D(x, y, z);
}

struct ThinCase {
  const char *name;
  MASK_SHAPE shape;
  std::vector<space_t> unit_params; // with the short edges l = 1
  double face_x;    // x of the tested face relative to the anchor
  double direction; // +1 or -1: outward along x
  double ray;       // y (and z) of the ray normal to the face, in units of l
};

// The tested face is normal to x in every case. 2D: parallelogram half-edges
// (1, 0), (0, l), end face x = 1; triangle edges (1, 0), (1, l), sum face
// x = 1; triangle edges (1, 0), (0, l), short leg x = 0. 3D: the same with
// half-edges or edges (1, 0, 0), (0, l, 0), (0, 0, l), and (1, 0, 0),
// (1, l, 0), (1, 0, l) for the sum face
template <Coordinate CoordT> std::vector<ThinCase> thin_cases() {
  if constexpr (CoordT::D == 2)
    return {{"parallelogram",
             MASK_SHAPE::PARALLELOGRAM,
             {1., 0., 0., 1.},
             1.,
             1.,
             0.},
            {"triangle (sum face)",
             MASK_SHAPE::TRIANGULAR,
             {1., 0., 1., 1.},
             1.,
             1.,
             0.5},
            {"triangle (short leg)",
             MASK_SHAPE::TRIANGULAR,
             {1., 0., 0., 1.},
             0.,
             -1.,
             0.5}};
  else
    return {{"parallelepiped",
             MASK_SHAPE::PARALLELEPIPED,
             {1., 0., 0., 0., 1., 0., 0., 0., 1.},
             1.,
             1.,
             0.},
            {"tetrahedron (sum face)",
             MASK_SHAPE::TETRAHEDRAL,
             {1., 0., 0., 1., 1., 0., 1., 0., 1.},
             1.,
             1.,
             1. / 3},
            {"tetrahedron (short face)",
             MASK_SHAPE::TETRAHEDRAL,
             {1., 0., 0., 0., 1., 0., 0., 0., 1.},
             0.,
             -1.,
             1. / 3}};
}

template <Coordinate CoordT> double check_headroom() {
  constexpr int D = CoordT::D;
  constexpr TILE_SHAPE shape = D == 2 ? TILE_SHAPE::RECTANGLE : TILE_SHAPE::BOX;
  double min_ratio = 1e300;
  long checks = 0;
  for (const ThinCase &c : thin_cases<CoordT>())
    for (int step = 0; step <= 50; ++step) {
      const double aspect = std::pow(10., 2 + step / 10.);
      const double l = 1. / aspect;
      std::vector<space_t> params = c.unit_params;
      // The short edges: y of the second vector, z of the third
      params[D + 1] *= l;
      if constexpr (D == 3)
        params[8] *= l;
      const double ray = c.ray * l;
      // The offset puts the bounding disk's center at x = R/5
      const auto unshifted = construct_mask<CoordT>(c.shape, {}, params, {});
      const double R = unshifted.bounding_disk_.radius_;
      const double anchor_x = R / 5 - unshifted.bounding_disk_.origin_.x_;
      const double origin_x = R / 5; // the disk center from the anchor's x
      const std::vector<space_t> offset(D, 0.);
      std::vector<space_t> blueprint_offset = offset;
      blueprint_offset[0] = anchor_x;
      const auto blueprint =
          construct_mask<CoordT>(c.shape, {}, params, blueprint_offset);
      for (const double tile_fraction : {1e-3, 0.2}) {
        const double side = std::sqrt(2.) * tile_fraction * R;
        const double node_x = anchor_x + c.face_x;
        const double a_center = -c.direction * side / 2;
        const double b_center = node_x + c.direction * side / 2;
        char text[200];
        // The driver (blueprint) or the mask's origin (source mask) at
        // x = shift; the node beyond the face along the ray. Tile b holds the
        // node on its near face, tile a the driver on its far face
        const auto check = [&](const bool source, const double shift) {
          std::snprintf(text, sizeof text,
                        "%dD %s %s, aspect %g, tiles of radius %g R, "
                        "placed at %g",
                        D, c.name, source ? "source mask" : "blueprint", aspect,
                        tile_fraction, shift);
          const CoordT driver = point<CoordT>(shift, 0., 0.);
          std::vector<space_t> origin = offset;
          origin[0] = shift;
          const auto mask =
              source ? construct_mask<CoordT>(c.shape, origin, params,
                                              blueprint_offset)
                     : blueprint;
          const auto node_at = [&](const double d) {
            return point<CoordT>(shift + node_x + c.direction * d, ray, ray);
          };
          const double accepted = farthest_accepted([&](const double d) {
            return source ? mask.coord_in_mask(node_at(d)).first
                          : mask.coord_in_mask(driver, node_at(d)).first;
          });
          const CoordT node = node_at(accepted);
          // The exact face, in long double: the anchor of a source mask is
          // stored, a blueprint's is the driver plus the offset
          const long double face =
              (source ? static_cast<long double>(mask.anchor_.x_)
                      : static_cast<long double>(shift) + anchor_x) +
              c.face_x;
          const long double overshoot = (node.x_ - face) * c.direction;
          // A node beyond the face is always accepted (the cell tolerance
          // is positive); without one the ratio check would test nothing
          require(0 < overshoot,
                  std::string("no node accepted beyond the face: ") + text);
          const CoordT b_center_point =
              point<CoordT>(node.x_ + c.direction * side / 2, ray, ray);
          const Tile<CoordT> b(shape, b_center_point, {side}, {});
          double margin;
          if (source) {
            require(mask.tile_overlap(b) != OVERLAP_LEVEL::NONE ||
                        mask.overlap_with_tile_surface(b),
                    std::string("tile filter loses the farthest node: ") +
                        text);
            Tile<CoordT> split(shape, b_center_point, {side}, {});
            split.split(2, true);
            const auto leaves = mask.get_overlapping_leaf_sub_tiles(split);
            long holders = 0;
            for (const auto *leaf : split.leaf_tiles_)
              if (leaf->coord_in_tile(node)) {
                ++holders;
                require(std::find(leaves.begin(), leaves.end(), leaf) !=
                            leaves.end(),
                        std::string("leaf filter loses the farthest node: ") +
                            text);
              }
            require(0 < holders,
                    std::string("no leaf holds the node: ") + text);
            // The margin of the tile filters of source masks (mask.h)
            margin = exact_filter_margin(mask.position_scale_, mask.node_band_,
                                         mask.bounding_disk_, b.c_radius_);
          } else {
            const Tile<CoordT> a(
                shape, point<CoordT>(shift - c.direction * side / 2, 0., 0.),
                {side}, {});
            require(mask.overlap_with_tile_surface(driver, b),
                    std::string("point filter loses the farthest node: ") +
                        text);
            require(mask.tiles_within_mask_range(a, b),
                    std::string("pair filter loses the farthest node: ") +
                        text);
            // The margins of the two blueprint filters (mask.h)
            const CircumscribedRadius<CoordT> driver_disk{.radius2_ = 0.,
                                                          .origin_ = driver};
            margin = std::min(
                exact_filter_margin(mask.position_scale_, mask.node_band_,
                                    mask.bounding_disk_, driver_disk,
                                    b.c_radius_),
                exact_filter_margin(mask.position_scale_, mask.node_band_,
                                    mask.bounding_disk_, a.c_radius_,
                                    b.c_radius_));
          }
          const double ratio = margin / static_cast<double>(overshoot);
          min_ratio = std::min(min_ratio, ratio);
          ++checks;
          require(HEADROOM <= ratio, "margin below " +
                                         std::to_string(HEADROOM) +
                                         " times the overshoot (" +
                                         std::to_string(ratio) + "): " + text);
        };
        // Placements: the origin, and the shifts along x that minimize the
        // summed squared x of the disk centers in each margin. A blueprint's
        // disk center is an offset, fixed; a source mask's moves with it
        for (const double shift :
             {0., -(a_center + b_center) / 2, -b_center / 2})
          check(false, shift);
        for (const double shift : {0., -(origin_x + b_center) / 2})
          check(true, shift);
      }
    }
  require(0 < checks, "no case measured");
  std::printf("blueprint_headroom_test: %dD headroom at least %g\n", D,
              min_ratio);
  return min_ratio;
}

} // namespace

int main() {
  check_headroom<Coord2D>();
  check_headroom<Coord3D>();
  return 0;
}
