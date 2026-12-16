/*
 *  cell_tolerance_test.cpp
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

// Scale-aware cell tests (algebraic_projection_comparison with
// cell_tolerance). At every scale, cell shape and distance from the origin:
// points on the faces of parallelograms, triangles, parallelepipeds and
// tetrahedra are in, points clearly outside are out; points on the edges of
// rectangle, triangle and hexagon tiles are in their tile (closed tiles, so a
// node on a shared edge is never rejected by both); the shared tolerance of
// the hexagon cells covers every cell's corner; a parallelogram or
// triangular mask holding every vertex of a tile holds the tile's points.

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"
#include "tile.h"

using namespace sapi;

namespace {
constexpr double SCALES[] = {1e-7, 1e-5, 1e-3, 1., 1e3};
constexpr double OFFSETS[] = {0., 1., 1e2, 1e4, 1e6};
// Thin cells: the second edge is this much shorter and nearly parallel
constexpr double THIN = 2e-3;
// Points outside by this much, relative to the cell size plus its distance
// from the origin, are clear of the tolerance band
constexpr double OUTSIDE = 1e-8;
constexpr int SAMPLES = 200;

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "cell_tolerance_test: %s\n", what.c_str());
    std::abort();
  }
}

std::string at(const char *what, const double scale, const double offset) {
  char text[96];
  std::snprintf(text, sizeof text, "%s (scale %g, offset %g)", what, scale,
                offset);
  return text;
}

double unit_draw(std::mt19937_64 &rng) {
  return std::uniform_real_distribution<double>(0., 1.)(rng);
}

// Edges of a fair or a thin 2D cell of size `scale`
std::array<Coord2D, 2> cell_edges_2D(const double scale, const bool thin) {
  if (thin)
    return {construct_coord_2D(scale, 0.3 * scale * THIN),
            construct_coord_2D(scale * THIN, scale * THIN * 0.9)};
  return {construct_coord_2D(scale, 0.2 * scale),
          construct_coord_2D(-0.3 * scale, 0.9 * scale)};
}

// 2D cells: corner far from the origin, points on the faces from absolute
// coordinates (as node positions are), the test gets their displacement
void test_cells_2D(std::mt19937_64 &rng) {
  for (const bool thin : {false, true})
    for (const double scale : SCALES)
      for (const double offset : OFFSETS) {
        const Coord2D corner = construct_coord_2D(0.6 * offset, -0.8 * offset);
        const auto edges = cell_edges_2D(scale, thin);
        const CellEdges<Coord2D> cell(edges);
        const space_t det = cell_determinant<Coord2D>(cell);
        const space_t tol = cell_tolerance<Coord2D>(cell, vector_norm2(corner));
        const double outside = OUTSIDE * (scale + offset);

        for (int i = 0; i < SAMPLES; ++i) {
          const double s = unit_draw(rng);
          // Faces of the parallelogram: s or t at 0 or 1; of the triangle:
          // the two legs and the hypotenuse s + t = 1
          const Coord2D on_faces[] = {
              corner + edges[0] * s, corner + edges[1] * s,
              corner + edges[0] + edges[1] * s,
              corner + edges[1] + edges[0] * s,
              corner + edges[0] * s + edges[1] * (1. - s)};
          for (int f = 0; f < 4; ++f)
            require(
                algebraic_projection_comparison<false>(
                    on_faces[f] - corner, edges[0], edges[1], det, tol),
                at("point on a parallelogram face rejected", scale, offset));
          for (const int f : {0, 1, 4})
            require(algebraic_projection_comparison<true>(
                        on_faces[f] - corner, edges[0], edges[1], det, tol),
                    at("point on a triangle face rejected", scale, offset));

          // Pushed out across the leg along edges[0] (away from edges[1])
          // and beyond the far side of the parallelogram
          const Coord2D normal0 =
              construct_coord_2D(edges[0].y_, -edges[0].x_) *
              (std::copysign(1., det) / std::sqrt(vector_norm2(edges[0])));
          const Coord2D out_low = on_faces[0] + normal0 * outside;
          const Coord2D out_high = on_faces[3] - normal0 * outside;
          require(!algebraic_projection_comparison<false>(
                      out_low - corner, edges[0], edges[1], det, tol) &&
                      !algebraic_projection_comparison<true>(
                          out_low - corner, edges[0], edges[1], det, tol) &&
                      !algebraic_projection_comparison<false>(
                          out_high - corner, edges[0], edges[1], det, tol),
                  at("point outside a 2D cell accepted", scale, offset));
        }
      }
}

// 3D cells, as in 2D
void test_cells_3D(std::mt19937_64 &rng) {
  for (const bool thin : {false, true})
    for (const double scale : SCALES)
      for (const double offset : OFFSETS) {
        const Coord3D corner =
            construct_coord_3D(0.6 * offset, -0.48 * offset, 0.64 * offset);
        const double short_edge = thin ? THIN : 1.;
        const std::array<Coord3D, 3> edges{
            construct_coord_3D(scale, 0.2 * scale, -0.1 * scale),
            construct_coord_3D(-0.3 * scale, 0.9 * scale, 0.2 * scale) *
                short_edge,
            construct_coord_3D(0.1 * scale, -0.2 * scale, 0.8 * scale)};
        const CellEdges<Coord3D> cell(edges);
        const space_t det = cell_determinant<Coord3D>(cell);
        const space_t tol = cell_tolerance<Coord3D>(cell, vector_norm2(corner));
        const double outside = OUTSIDE * (scale + offset);
        const Coord3D normal0 =
            vector_cross(edges[1], edges[2]) *
            (std::copysign(1., det) /
             std::sqrt(vector_norm2(vector_cross(edges[1], edges[2]))));

        for (int i = 0; i < SAMPLES; ++i) {
          const double s = unit_draw(rng), t = unit_draw(rng);
          // On the face s = 0 (both cells), s = 1 (parallelepiped) and
          // s + t + u = 1 (tetrahedron)
          const Coord3D face0 =
              corner + edges[1] * s * (1. - t) + edges[2] * t * (1. - s);
          const Coord3D face1 = corner + edges[0] + edges[1] * s + edges[2] * t;
          const Coord3D slanted = corner + edges[0] * (s * (1. - t)) +
                                  edges[1] * ((1. - s) * (1. - t)) +
                                  edges[2] * t;
          require(
              algebraic_projection_comparison<false>(
                  face0 - corner, edges[0], edges[1], edges[2], det, tol) &&
                  algebraic_projection_comparison<true>(
                      face0 - corner, edges[0], edges[1], edges[2], det, tol) &&
                  algebraic_projection_comparison<false>(
                      face1 - corner, edges[0], edges[1], edges[2], det, tol) &&
                  algebraic_projection_comparison<true>(
                      slanted - corner, edges[0], edges[1], edges[2], det, tol),
              at("point on a 3D cell face rejected", scale, offset));

          const Coord3D out_low = face0 - normal0 * outside;
          const Coord3D out_high = face1 + normal0 * outside;
          require(
              !algebraic_projection_comparison<false>(
                  out_low - corner, edges[0], edges[1], edges[2], det, tol) &&
                  !algebraic_projection_comparison<true>(out_low - corner,
                                                         edges[0], edges[1],
                                                         edges[2], det, tol) &&
                  !algebraic_projection_comparison<false>(out_high - corner,
                                                          edges[0], edges[1],
                                                          edges[2], det, tol),
              at("point outside a 3D cell accepted", scale, offset));
        }
      }
}

// Points on every edge of a tile are in the tile
void test_closed_tiles(std::mt19937_64 &rng) {
  for (const TILE_SHAPE shape :
       {TILE_SHAPE::RECTANGLE, TILE_SHAPE::TRIANGLE, TILE_SHAPE::HEXAGON})
    for (const double scale : SCALES)
      for (const double offset : OFFSETS) {
        const Tile<Coord2D> tile(shape,
                                 construct_coord_2D(0.6 * offset, 0.8 * offset),
                                 {scale}, {space_t(17)});
        const auto &v = tile.vertices_;
        for (std::size_t e = 0; e < v.size(); ++e)
          for (int i = 0; i < SAMPLES / 4; ++i) {
            const Coord2D &p = v[e];
            const Coord2D &q = v[(e + 1) % v.size()];
            require(tile.coord_in_tile(p + (q - p) * unit_draw(rng)),
                    at("point on a tile edge rejected", scale, offset));
          }
      }
}

// The three cells of a hexagon (and of a hexagonal prism) share one
// tolerance, which must cover each cell's own corner: with a vertex at the
// origin the cells have corners at different distances from it. Points on
// the segments between any two vertices (edges, diagonals, cell seams) are in
// the tile.
void test_hexagon_corner(std::mt19937_64 &rng) {
  for (const double scale : SCALES)
    for (std::size_t pivot = 0; pivot < 6; ++pivot) {
      const space_t angle = 360 * unit_draw(rng);
      const Tile<Coord2D> placed(TILE_SHAPE::HEXAGON, construct_coord_2D(0, 0),
                                 {scale}, {angle});
      const Tile<Coord2D> hexagon(
          TILE_SHAPE::HEXAGON,
          construct_coord_2D(0, 0) - placed.vertices_[pivot], {scale}, {angle});
      const Tile<Coord3D> placed3(TILE_SHAPE::HEXAGONAL_PRISM,
                                  construct_coord_3D(0, 0, 0), {scale, scale},
                                  {angle, 0, 0});
      const Tile<Coord3D> prism(TILE_SHAPE::HEXAGONAL_PRISM,
                                construct_coord_3D(0, 0, 0) -
                                    placed3.vertices_[pivot],
                                {scale, scale}, {angle, 0, 0});

      for (std::size_t cell = 0; cell < 3; ++cell) {
        const std::array<Coord2D, 2> edges{
            hexagon.helper_vectors_[2 * cell],
            hexagon.helper_vectors_[2 * cell + 1]};
        // The cells' edges agree only up to rounding: a relative slack far
        // below the factor (up to about 2) by which one corner can miss
        require(cell_tolerance<Coord2D>(
                    edges, vector_norm2(hexagon.vertices_[cell])) <=
                    hexagon.helper_scalars_[1] * (1 + 1e-9),
                at("hexagon tolerance misses a cell corner", scale, 0));
        const std::array<Coord3D, 3> edges3{prism.helper_vectors_[2 * cell],
                                            prism.helper_vectors_[2 * cell + 1],
                                            prism.helper_vectors_[6]};
        require(cell_tolerance<Coord3D>(edges3,
                                        vector_norm2(prism.vertices_[cell])) <=
                    prism.helper_scalars_[1] * (1 + 1e-9),
                at("hexagonal prism tolerance misses a cell corner", scale, 0));
      }

      for (std::size_t i = 0; i < 6; ++i)
        for (std::size_t j = i + 1; j < 6; ++j)
          for (int k = 0; k < SAMPLES / 20; ++k) {
            const double t = unit_draw(rng);
            require(hexagon.coord_in_tile(
                        hexagon.vertices_[i] +
                        (hexagon.vertices_[j] - hexagon.vertices_[i]) * t),
                    at("point between hexagon vertices rejected", scale, 0));
            require(
                prism.coord_in_tile(
                    prism.vertices_[i] +
                    (prism.vertices_[j] - prism.vertices_[i]) * t +
                    (prism.vertices_[6] - prism.vertices_[0]) * unit_draw(rng)),
                at("point between prism vertices rejected", scale, 0));
          }
    }
}

// Masks holding every vertex of a small tile (FULL by vertices) hold the
// points of the tile, also when the tile grazes the mask boundary
void test_full_by_vertices(std::mt19937_64 &rng) {
  for (const MASK_SHAPE shape :
       {MASK_SHAPE::PARALLELOGRAM, MASK_SHAPE::TRIANGULAR})
    for (const double scale : SCALES)
      for (const double offset : OFFSETS) {
        // Tiles need a squared side above SP_EPSILON (tile validation)
        if (scale < 1e-5)
          continue;
        const Coord2D anchor = construct_coord_2D(0.8 * offset, 0.6 * offset);
        // Cell edges e (turned clockwise by a whole number of degrees, which
        // tiles can match) and f; the parallelogram's half-edges are e / 2
        // and f / 2, its corner anchor - (e + f) / 2
        constexpr space_t degrees = 30;
        const Coord2D rotation = create_angular_offset(degrees);
        const Coord2D e =
            rotate_displacement(construct_coord_2D(scale, 0.), rotation);
        const Coord2D f = rotate_displacement(
            construct_coord_2D(0.2 * scale, 0.7 * scale), rotation);
        const bool triangle = shape == MASK_SHAPE::TRIANGULAR;
        const Coord2D a0 = triangle ? e : e * 0.5;
        const Coord2D a1 = triangle ? f : f * 0.5;
        const auto mask = construct_mask<Coord2D>(
            shape, {anchor.x_, anchor.y_}, {a0.x_, a0.y_, a1.x_, a1.y_}, {});
        const Coord2D corner = triangle ? anchor : anchor - (a0 + a1);
        const Coord2D inward =
            construct_coord_2D(-e.y_, e.x_) *
            (std::copysign(1., cross_2D(e, f)) / std::sqrt(vector_norm2(e)));
        const double side = 0.05 * scale;
        int full = 0;
        for (int i = 0; i < SAMPLES; ++i) {
          // A tile with one side on the mask edge, inside the mask
          const Tile<Coord2D> tile(TILE_SHAPE::RECTANGLE,
                                   corner + e * (0.2 + 0.5 * unit_draw(rng)) +
                                       inward * (0.5 * side),
                                   {side}, {degrees});
          if (mask.tile_overlap(tile) != OVERLAP_LEVEL::FULL)
            continue;
          ++full;
          const auto &v = tile.vertices_;
          for (int j = 0; j < 8; ++j) {
            const Coord2D p = v[0] + (v[1] - v[0]) * unit_draw(rng) +
                              (v[3] - v[0]) * unit_draw(rng);
            require(mask.coord_in_mask(p).first,
                    at("FULL tile point outside the mask", scale, offset));
          }
        }
        require(0 < full, at("no FULL tile on the mask edge", scale, offset));
      }
}
} // namespace

int main() {
  std::mt19937_64 rng(4242);
  test_cells_2D(rng);
  test_cells_3D(rng);
  test_closed_tiles(rng);
  test_hexagon_corner(rng);
  test_full_by_vertices(rng);
  return 0;
}
