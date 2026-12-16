/*
 *  triangle_tile_disk_test.cpp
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

// Enclosing disks of triangle tiles. Splitting non-square rectangles and
// hexagon sectors yields obtuse triangles at every other level; their disk
// must be the smallest enclosing one, centered on the tile (at the midpoint of
// the longest edge), not the circumcircle, whose center lies outside the tile.
// Checked for every triangle of hexagon trees and of 1x1, 2x1, 3x1, 10x1 and
// 1x3 triangle roots, near and far from the origin. Every tile of every tree
// (rectangle trees too, under rotations) is counterclockwise, and
// point_in_convex_polygon (and the perimeter distance composed with it) gives
// the same answers for a tile and its clockwise reversal.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bounding_box.h"
#include "coordinate_geometry.h"
#include "mask_geometry.h"
#include "tile.h"

using namespace sapi;

namespace {
// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "triangle_tile_disk_test: %s\n", what.c_str());
    std::abort();
  }
}

double cross(const Coord2D &u, const Coord2D &v) {
  return u.x_ * v.y_ - u.y_ * v.x_;
}

double norm2(const Coord2D &u) { return u.x_ * u.x_ + u.y_ * u.y_; }

struct Counts {
  std::size_t triangles = 0, obtuse = 0;
};

// Independent of the library's predicates: the center lies on the closed
// triangle when it is on the inner side of every edge, up to the rounding of
// the cross products (edge length times the coordinate magnitude)
void check_triangle(const Tile<Coord2D> &tile, const std::string &where,
                    Counts &counts) {
  const auto &v = tile.vertices_;
  const auto &disk = tile.c_radius_;
  require(v.size() == 3, "triangle without 3 vertices: " + where);
  ++counts.triangles;

  double longest2 = 0., sum2 = 0., magnitude = 0.;
  for (std::size_t i = 0; i < 3; ++i) {
    const double edge2 = norm2(v[(i + 1) % 3] - v[i]);
    longest2 = std::max(longest2, edge2);
    sum2 += edge2;
    magnitude = std::max(magnitude, std::sqrt(norm2(v[i])));
  }
  const double longest = std::sqrt(longest2);

  // Up to the margin of the tile filters: the closed-form disks of hexagon
  // sectors hold their rounded vertices only within a few ulps
  const double reach =
      std::sqrt(disk.radius2_) + exact_filter_margin(0., 0., disk);
  for (const auto &vertex : v)
    require(norm2(vertex - disk.origin_) <= reach * reach,
            "vertex outside the tile disk: " + where);

  const double orientation = cross(v[1] - v[0], v[2] - v[0]);
  const double tolerance = 64 * DBL_EPSILON * (longest + magnitude) * longest;
  for (std::size_t i = 0; i < 3; ++i) {
    const double side = cross(v[(i + 1) % 3] - v[i], disk.origin_ - v[i]) *
                        (orientation < 0 ? -1. : 1.);
    require(-tolerance <= side, "disk center outside the tile: " + where);
  }
  require(tile.coord_in_tile(disk.origin_),
          "coord_in_tile rejects the disk center: " + where);

  // Minimal: an obtuse triangle's disk has the longest edge as diameter; any
  // other is at most its circumcircle (radius2 = |a|^2 |b|^2 |c|^2 / (4 A2^2),
  // A2 twice the area), both up to the rounding of the vertices
  if (longest2 > (sum2 - longest2) * (1. + 1e-9)) {
    ++counts.obtuse;
    require(std::fabs(disk.radius2_ - longest2 / 4) <= tolerance,
            "obtuse tile disk is not the minimal one: " + where);
  } else {
    const double circumradius2 = norm2(v[1] - v[0]) * norm2(v[2] - v[1]) *
                                 norm2(v[0] - v[2]) /
                                 (4 * orientation * orientation);
    require(disk.radius2_ <= circumradius2 + tolerance,
            "tile disk wider than the circumcircle: " + where);
  }
}

// Counterclockwise (positive shoelace area), and the polygon distance does not
// depend on the orientation: 0 at the disk center (on the tile), the same
// positive value outside for the vertices and their reversal
void check_orientation(const Tile<Coord2D> &tile, const std::string &where) {
  const auto &v = tile.vertices_;
  double area2 = 0.;
  for (std::size_t i = 1; i + 1 < v.size(); ++i)
    area2 += cross(v[i] - v[0], v[i + 1] - v[0]);
  require(0. < area2, "tile not counterclockwise: " + where);

  const std::vector<Coord2D> reversed(v.rbegin(), v.rend());
  const Coord2D outside =
      tile.c_radius_.origin_ +
      construct_coord_2D(3 * std::sqrt(tile.c_radius_.radius2_), 0.);
  // Rounding scale: the coordinate magnitude plus the tile size
  const double scale = 64 * DBL_EPSILON *
                       (std::sqrt(norm2(tile.c_radius_.origin_)) +
                        std::sqrt(tile.c_radius_.radius2_));
  // The distance as SAPI's callers compose it: 0 inside, else the perimeter
  const auto distance2_to = [](const Coord2D &point, const auto &polygon) {
    return point_in_convex_polygon(point, polygon)
               ? 0.
               : distance2(point,
                           project_point_to_polygon_perimeter(point, polygon));
  };
  for (const auto &point : {tile.c_radius_.origin_, outside})
    require(std::fabs(distance2_to(point, v) - distance2_to(point, reversed)) <=
                scale * 16 * std::sqrt(tile.c_radius_.radius2_),
            "polygon distance depends on the orientation: " + where);
  // The disk center may lie on an edge (obtuse tiles), where rounding decides;
  // the vertex centroid is strictly inside and the far point strictly outside
  Coord2D centroid = construct_coord_2D(0., 0.);
  for (const auto &vertex : v)
    centroid = centroid + vertex / static_cast<double>(v.size());
  require(point_in_convex_polygon(centroid, v) &&
              point_in_convex_polygon(centroid, reversed),
          "centroid outside the polygon: " + where);
  require(!point_in_convex_polygon(outside, v) &&
              !point_in_convex_polygon(outside, reversed),
          "far point inside the polygon: " + where);
  require(distance2_to(tile.c_radius_.origin_, reversed) <= scale * scale,
          "disk center outside the clockwise polygon: " + where);
}

void visit(const Tile<Coord2D> &tile, const std::string &where,
           Counts &counts) {
  check_orientation(tile, where);
  if (tile.shape_ == TILE_SHAPE::TRIANGLE)
    check_triangle(tile, where, counts);
  for (const auto &sub_tile : tile.sub_tiles_)
    visit(sub_tile, where, counts);
}

void check_tree(const std::string &label, const TILE_SHAPE shape,
                const std::vector<space_t> &sides, const split_t splits,
                const bool expect_obtuse) {
  for (const double offset : {0., 1e4})
    for (const space_t angle : {space_t(0), space_t(35), space_t(135)}) {
      Tile<Coord2D> root(shape, construct_coord_2D(offset, 0.5 * offset), sides,
                         {angle});
      root.split(splits, false);

      char where[112];
      std::snprintf(where, sizeof where, "%s tree, offset %g, angle %d",
                    label.c_str(), offset, int(angle));
      Counts counts;
      visit(root, where, counts);
      require(expect_obtuse == (0 < counts.obtuse),
              std::string("unexpected obtuse tile count: ") + where);
      require((shape == TILE_SHAPE::RECTANGLE) == (counts.triangles == 0),
              std::string("unexpected triangle count: ") + where);
    }
}
} // namespace

int main() {
  check_tree("hexagon", TILE_SHAPE::HEXAGON, {1.}, 7, true);
  check_tree("2x1 rectangle", TILE_SHAPE::RECTANGLE, {2., 1.}, 5, false);
  check_tree("1x1 triangle", TILE_SHAPE::TRIANGLE, {1.}, 8, false);
  check_tree("2x1 triangle", TILE_SHAPE::TRIANGLE, {2., 1.}, 8, true);
  check_tree("3x1 triangle", TILE_SHAPE::TRIANGLE, {3., 1.}, 8, true);
  check_tree("10x1 triangle", TILE_SHAPE::TRIANGLE, {10., 1.}, 8, true);
  check_tree("1x3 triangle", TILE_SHAPE::TRIANGLE, {1., 3.}, 8, true);
  return 0;
}
