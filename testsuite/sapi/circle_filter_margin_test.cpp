/*
 *  circle_filter_margin_test.cpp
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

// Circle tile filters far from the origin. A node exactly on the boundary of
// a circular or annular mask (outer circle) sits on an edge or at a vertex of
// a tile, at origin offsets R up to 1e6 and mask radii from 0.01 to 1. The
// node test and the tile filters round the coordinates differently, so the
// filters widen their reach by exact_filter_margin. Whenever the node test
// accepts the node, every tile filter must accept the tile (source mask,
// blueprint at the driver node) or the tile pair (blueprint).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include "coordinate_geometry.h"
#include "mask.h"
#include "tile.h"

using namespace sapi;

namespace {
constexpr int CASES = 4000;
constexpr double TWO_PI = 6.283185307179586;
constexpr double TILE_SIDE = 1.;
constexpr double DRIVER_TILE_SIDE = 0.05;

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "circle_filter_margin_test: %s\n", what.c_str());
    std::abort();
  }
}

// Accepted boundary nodes per filter path, to check that the sweep reaches
// the boundary at all
struct Accepted {
  long source_edge = 0;
  long source_vertex = 0;
  long blueprint_point = 0;
  long blueprint_pair = 0;
};

Mask<Coord2D> make_mask(const MASK_SHAPE shape, const Coord2D &anchor,
                        const double r) {
  if (shape == MASK_SHAPE::ANNULAR)
    return construct_mask<Coord2D>(shape, {anchor.x_, anchor.y_}, {0.5 * r, r},
                                   {});
  return construct_mask<Coord2D>(shape, {anchor.x_, anchor.y_}, {r}, {});
}

Coord2D unit_direction(const Coord2D &from, const Coord2D &to) {
  const Coord2D d = to - from;
  return d * (1. / std::sqrt(vector_norm2(d)));
}

// One sweep cell: CASES random square tiles (rotated 30 degrees) at distance
// R from the origin
void check_cell(const MASK_SHAPE shape, const double R, const double r,
                std::mt19937_64 &rng) {
  std::uniform_real_distribution<double> unit(0., 1.);
  const std::string where =
      std::string(shape == MASK_SHAPE::ANNULAR ? "annulus" : "circle") +
      " R=" + std::to_string(R) + " r=" + std::to_string(r);
  const auto blueprint = make_mask(shape, construct_coord_2D(0., 0.), r);
  Accepted accepted;
  const Tile<Coord2D> unit_driver(TILE_SHAPE::RECTANGLE,
                                  construct_coord_2D(0., 0.),
                                  {DRIVER_TILE_SIDE}, {0});

  for (int i = 0; i < CASES; ++i) {
    const double theta = TWO_PI * unit(rng);
    const Tile<Coord2D> pool(
        TILE_SHAPE::RECTANGLE,
        construct_coord_2D(R * std::cos(theta) + unit(rng) - 0.5,
                           R * std::sin(theta) + unit(rng) - 0.5),
        {TILE_SIDE}, {30});
    const auto &v = pool.vertices_;
    const Coord2D middle = (v[0] + v[1] + v[2] + v[3]) * 0.25;

    // Node on an edge, mask center r outside it along the edge normal
    const std::size_t e = static_cast<std::size_t>(unit(rng) * 4.) % 4;
    const Coord2D &p = v[e];
    const Coord2D &q = v[(e + 1) % 4];
    const Coord2D node = p + (q - p) * (0.05 + 0.9 * unit(rng));
    const Coord2D center = node + unit_direction(middle, (p + q) * 0.5) * r;

    const auto source = make_mask(shape, center, r);
    if (source.coord_in_mask(node).first) {
      ++accepted.source_edge;
      require(source.overlap_with_tile_surface(pool),
              where + ": surface stage rejects a tile with an edge node");
      require(source.tile_overlap(pool) != OVERLAP_LEVEL::NONE,
              where + ": tile_overlap rejects a tile with an edge node");
    }

    // Blueprint driven from the mask center, pool node on the edge
    if (blueprint.coord_in_mask(center, node).first) {
      ++accepted.blueprint_point;
      require(blueprint.overlap_with_tile_surface(center, pool),
              where + ": blueprint rejects the tile of an edge node");
    }

    // Tile pair: the driver node is the vertex of a small driver tile
    // nearest to the pool tile
    const Coord2D toward = unit_direction(center, node);
    std::size_t k = 0;
    for (std::size_t j = 1; j < 4; ++j)
      if (vector_dot(unit_driver.vertices_[j], toward) >
          vector_dot(unit_driver.vertices_[k], toward))
        k = j;
    const Tile<Coord2D> driver(TILE_SHAPE::RECTANGLE,
                               center - unit_driver.vertices_[k],
                               {DRIVER_TILE_SIDE}, {0});
    if (blueprint.coord_in_mask(driver.vertices_[k], node).first) {
      ++accepted.blueprint_pair;
      require(blueprint.tiles_within_mask_range(driver, pool),
              where + ": blueprint rejects a tile pair with a node pair");
    }

    // Node at a vertex, mask center r beyond it on the ray from the tile
    // middle: the first-stage disk reject decides
    const Coord2D vertex_center = p + unit_direction(middle, p) * r;
    const auto vertex_source = make_mask(shape, vertex_center, r);
    if (vertex_source.coord_in_mask(p).first) {
      ++accepted.source_vertex;
      require(vertex_source.tile_overlap(pool) != OVERLAP_LEVEL::NONE,
              where + ": tile_overlap rejects a tile with a vertex node");
    }
    if (blueprint.coord_in_mask(vertex_center, p).first)
      require(blueprint.overlap_with_tile_surface(vertex_center, pool),
              where + ": blueprint rejects the tile of a vertex node");
  }

  // Nodes exactly on the boundary are accepted about half of the time (more
  // near the origin, where the rounding is small): the sweep must reach them
  constexpr long minimum = CASES / 20;
  require(minimum < accepted.source_edge && minimum < accepted.source_vertex &&
              minimum < accepted.blueprint_point &&
              minimum < accepted.blueprint_pair,
          where + ": too few boundary nodes accepted, the sweep misses the "
                  "boundary");
}
} // namespace

int main() {
  std::mt19937_64 rng(12345);
  for (const MASK_SHAPE shape : {MASK_SHAPE::CIRCULAR, MASK_SHAPE::ANNULAR})
    for (const double R : {0., 1e2, 1e4, 1e6})
      for (const double r : {0.01, 0.1, 1.})
        check_cell(shape, R, r, rng);
  return 0;
}
