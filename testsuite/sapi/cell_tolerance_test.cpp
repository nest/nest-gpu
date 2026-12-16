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
// cell_tolerances). At every scale, cell shape and distance from the origin:
// points on the faces of parallelograms, triangles, parallelepipeds and
// tetrahedra are in, points clearly outside are out; points on the edges of
// rectangle, triangle and hexagon tiles are in their tile (closed tiles, so a
// node on a shared edge is never rejected by both); the shared tolerance of
// the hexagon cells covers every cell's corner; a parallelogram or
// triangular mask holding every vertex of a tile holds the tile's points;
// every numerator rounds well within its own tolerance (ratchet); a point
// just beyond a needle's end face is out.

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

// Quadruple precision for the reference numerators
using Quad = __float128;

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
        std::array<space_t, 2> tol;
        cell_tolerances<Coord2D>(cell, vector_norm2(corner), tol);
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
        std::array<space_t, 3> tol;
        cell_tolerances<Coord3D>(cell, vector_norm2(corner), tol);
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
    for (vertidx_t pivot = 0; pivot < 6; ++pivot) {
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

      for (vertidx_t cell = 0; cell < 3; ++cell) {
        const std::array<Coord2D, 2> edges{
            hexagon.helper_vectors_[2u * cell],
            hexagon.helper_vectors_[2u * cell + 1]};
        // The cells' edges agree only up to rounding: a relative slack far
        // below the factor (up to about 2) by which one corner can miss
        std::array<space_t, 2> tolerances2;
        cell_tolerances<Coord2D>(edges, vector_norm2(hexagon.vertices_[cell]),
                                 tolerances2);
        for (vertidx_t k = 0; k < 2; ++k)
          require(tolerances2[k] <= hexagon.helper_scalars_[k + 1] * (1 + 1e-9),
                  at("hexagon tolerance misses a cell corner", scale, 0));
        const std::array<Coord3D, 3> edges3{
            prism.helper_vectors_[2u * cell],
            prism.helper_vectors_[2u * cell + 1], prism.helper_vectors_[6]};
        std::array<space_t, 3> tolerances3;
        cell_tolerances<Coord3D>(edges3, vector_norm2(prism.vertices_[cell]),
                                 tolerances3);
        for (vertidx_t k = 0; k < 3; ++k)
          require(
              tolerances3[k] <= prism.helper_scalars_[k + 1] * (1 + 1e-9),
              at("hexagonal prism tolerance misses a cell corner", scale, 0));
      }

      for (vertidx_t i = 0; i < 6; ++i)
        for (vertidx_t j = i + 1; j < 6; ++j)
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

// Rounding of each numerator of the cell test against its own tolerance. The
// numerators are recomputed as algebraic_projection_comparison computes them
// (displacement from rounded absolute positions, cross_2D / triple_product)
// and compared with a quadruple-precision reference from the same positions.
// Fair, thin, needle and sliver cells at every scale and offset, and the
// three cells of hexagon tiles with their shared tolerances. The worst ratio
// error / tolerance is printed and must stay below MAX_NUMERATOR_ERROR: a
// ratchet on the margin of the tolerances over the rounding.
constexpr double MAX_NUMERATOR_ERROR = 0.25;

Quad quad_cross(const Quad &ax, const Quad &ay, const Quad &bx,
                const Quad &by) {
  return ax * by - ay * bx;
}

struct NumeratorRatchet {
  double worst = 0;

  // Error over tolerance of one numerator (or sum) of a cell
  void add(const double computed, const Quad &exact, const double tolerance,
           const char *what, const double scale, const double offset) {
    const double error = static_cast<double>(
        computed > exact ? Quad(computed) - exact : exact - Quad(computed));
    const double ratio = error / tolerance;
    worst = std::fmax(worst, ratio);
    require(ratio <= MAX_NUMERATOR_ERROR, at(what, scale, offset) +
                                              ", error / tolerance " +
                                              std::to_string(ratio));
  }

  // The 2D numerators of a point at `point` in the cell `corner`, `edges`
  void check_2D(const Coord2D &point, const Coord2D &corner,
                const std::array<Coord2D, 2> &edges,
                const CellToleranceView<Coord2D> tolerances, const char *what,
                const double scale, const double offset) {
    const Coord2D ba = point - corner;
    const double n0 = cross_2D(ba, edges[1]);
    const double n1 = cross_2D(edges[0], ba);
    const Quad bax = Quad(point.x_) - corner.x_;
    const Quad bay = Quad(point.y_) - corner.y_;
    const Quad e0 = quad_cross(bax, bay, edges[1].x_, edges[1].y_);
    const Quad e1 = quad_cross(edges[0].x_, edges[0].y_, bax, bay);
    add(n0, e0, tolerances[0], what, scale, offset);
    add(n1, e1, tolerances[1], what, scale, offset);
    add(n0 + n1, e0 + e1, tolerances[0] + tolerances[1], what, scale, offset);
  }

  void check_3D(const Coord3D &point, const Coord3D &corner,
                const std::array<Coord3D, 3> &edges,
                const CellToleranceView<Coord3D> tolerances, const char *what,
                const double scale, const double offset) {
    const Coord3D ba = point - corner;
    const double n[3] = {triple_product(ba, edges[1], edges[2]),
                         triple_product(edges[0], ba, edges[2]),
                         triple_product(edges[0], edges[1], ba)};
    const Quad q[3] = {Quad(point.x_) - corner.x_, Quad(point.y_) - corner.y_,
                       Quad(point.z_) - corner.z_};
    // Rows: the displacement replaces edge `i` in the determinant
    Quad exact[3];
    for (vertidx_t i = 0; i < 3; ++i) {
      Quad m[3][3];
      for (vertidx_t j = 0; j < 3; ++j) {
        const Coord3D &e = edges[j];
        m[j][0] = j == i ? q[0] : Quad(e.x_);
        m[j][1] = j == i ? q[1] : Quad(e.y_);
        m[j][2] = j == i ? q[2] : Quad(e.z_);
      }
      exact[i] = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                 m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                 m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }
    for (vertidx_t i = 0; i < 3; ++i)
      add(n[i], exact[i], tolerances[i], what, scale, offset);
    add(n[0] + n[1] + n[2], exact[0] + exact[1] + exact[2],
        tolerances[0] + tolerances[1] + tolerances[2], what, scale, offset);
    add(n[0] + n[1], exact[0] + exact[1], tolerances[0] + tolerances[1], what,
        scale, offset);
  }
};

double near_cell_weight(std::mt19937_64 &rng) {
  return std::uniform_real_distribution<double>(-0.01, 1.01)(rng);
}

void test_numerator_rounding(std::mt19937_64 &rng) {
  NumeratorRatchet ratchet;
  for (const double scale : SCALES)
    for (const double offset : OFFSETS) {
      // 2D: fair, thin, needle (aspect 1e4) and sliver (sine 1e-6) cells
      const Coord2D corner2 = construct_coord_2D(0.6 * offset, -0.8 * offset);
      const std::array<Coord2D, 2> cells2[] = {
          cell_edges_2D(scale, false),
          cell_edges_2D(scale, true),
          {construct_coord_2D(scale, 0.), construct_coord_2D(0., scale * 1e-4)},
          {construct_coord_2D(scale, 0.),
           construct_coord_2D(0.8 * scale, 0.8 * scale * 1e-6)}};
      for (const auto &edges : cells2) {
        std::array<space_t, 2> tolerances;
        cell_tolerances<Coord2D>(CellEdges<Coord2D>(edges),
                                 vector_norm2(corner2), tolerances);
        for (int i = 0; i < SAMPLES; ++i) {
          const Coord2D point = corner2 + edges[0] * near_cell_weight(rng) +
                                edges[1] * near_cell_weight(rng);
          ratchet.check_2D(point, corner2, edges, tolerances,
                           "2D numerator rounds beyond its tolerance", scale,
                           offset);
        }
      }

      // 3D: fair, needle (aspect 1e4), plate and sliver (sine 1e-6) cells
      const Coord3D corner3 =
          construct_coord_3D(0.6 * offset, -0.48 * offset, 0.64 * offset);
      const Coord3D lean = construct_coord_3D(0.1, -0.2, 0.8) * scale;
      const std::array<Coord3D, 3> cells3[] = {
          {construct_coord_3D(scale, 0.2 * scale, -0.1 * scale),
           construct_coord_3D(-0.3 * scale, 0.9 * scale, 0.2 * scale), lean},
          {construct_coord_3D(scale, 0., 0.),
           construct_coord_3D(0., scale * 1e-4, 0.),
           construct_coord_3D(0., 0., scale * 1e-4)},
          {construct_coord_3D(scale, 0., 0.), construct_coord_3D(0., scale, 0.),
           construct_coord_3D(0., 0., scale * 1e-4)},
          {construct_coord_3D(scale, 0., 0.),
           construct_coord_3D(0.8 * scale, 0.8 * scale * 1e-6, 0.), lean}};
      for (const auto &edges : cells3) {
        std::array<space_t, 3> tolerances;
        cell_tolerances<Coord3D>(CellEdges<Coord3D>(edges),
                                 vector_norm2(corner3), tolerances);
        for (int i = 0; i < SAMPLES; ++i) {
          const Coord3D point = corner3 + edges[0] * near_cell_weight(rng) +
                                edges[1] * near_cell_weight(rng) +
                                edges[2] * near_cell_weight(rng);
          ratchet.check_3D(point, corner3, edges, tolerances,
                           "3D numerator rounds beyond its tolerance", scale,
                           offset);
        }
      }

      // Hexagon tiles: every cell against the shared tolerances
      const Tile<Coord2D> hexagon(TILE_SHAPE::HEXAGON, corner2, {scale}, {17});
      const Tile<Coord3D> prism(TILE_SHAPE::HEXAGONAL_PRISM, corner3,
                                {scale, scale}, {17, 0, 0});
      for (vertidx_t cell = 0; cell < 3; ++cell) {
        const std::array<Coord2D, 2> edges2{
            hexagon.helper_vectors_[2u * cell],
            hexagon.helper_vectors_[2u * cell + 1]};
        const std::array<Coord3D, 3> edges3{
            prism.helper_vectors_[2u * cell],
            prism.helper_vectors_[2u * cell + 1], prism.helper_vectors_[6]};
        for (int i = 0; i < SAMPLES; ++i) {
          ratchet.check_2D(
              hexagon.vertices_[cell] + edges2[0] * near_cell_weight(rng) +
                  edges2[1] * near_cell_weight(rng),
              hexagon.vertices_[cell], edges2,
              stored_cell_tolerances<Coord2D>(hexagon.helper_scalars_),
              "hexagon cell numerator rounds beyond the shared "
              "tolerance",
              scale, offset);
          ratchet.check_3D(
              prism.vertices_[cell] + edges3[0] * near_cell_weight(rng) +
                  edges3[1] * near_cell_weight(rng) +
                  edges3[2] * near_cell_weight(rng),
              prism.vertices_[cell], edges3,
              stored_cell_tolerances<Coord3D>(prism.helper_scalars_),
              "hexagonal prism cell numerator rounds beyond the "
              "shared tolerance",
              scale, offset);
        }
      }
    }
  std::fprintf(stderr,
               "cell_tolerance_test: worst numerator error / tolerance %.3g "
               "(limit %g)\n",
               ratchet.worst, MAX_NUMERATOR_ERROR);
}

// Needles: the band beyond the short end faces is as narrow as beyond any
// face of a fair cell (each numerator has its own tolerance), so a point on
// an end face is in and a point OUTSIDE beyond it is out, at aspect ratios
// 1e4 and 1e6 and every scale and offset
void test_needle_end_faces() {
  for (const double aspect : {1e4, 1e6})
    for (const double scale : SCALES)
      for (const double offset : OFFSETS) {
        const double outside = OUTSIDE * (scale + offset);
        const double thickness = scale / aspect;

        const Coord2D corner2 = construct_coord_2D(0.6 * offset, -0.8 * offset);
        const std::array<Coord2D, 2> edges2{construct_coord_2D(scale, 0.),
                                            construct_coord_2D(0., thickness)};
        const CellEdges<Coord2D> cell2(edges2);
        const space_t det2 = cell_determinant<Coord2D>(cell2);
        std::array<space_t, 2> tol2;
        cell_tolerances<Coord2D>(cell2, vector_norm2(corner2), tol2);
        const Coord2D end2 = corner2 + edges2[0] + edges2[1] * 0.5;
        require(algebraic_projection_comparison<false>(
                    end2 - corner2, edges2[0], edges2[1], det2, tol2),
                at("point on a 2D needle's end face rejected", scale, offset));
        require(
            !algebraic_projection_comparison<false>(
                end2 + construct_coord_2D(outside, 0.) - corner2, edges2[0],
                edges2[1], det2, tol2),
            at("point beyond a 2D needle's end face accepted", scale, offset));

        const Coord3D corner3 =
            construct_coord_3D(0.6 * offset, -0.48 * offset, 0.64 * offset);
        const std::array<Coord3D, 3> edges3{
            construct_coord_3D(scale, 0., 0.),
            construct_coord_3D(0., thickness, 0.),
            construct_coord_3D(0., 0., thickness)};
        const CellEdges<Coord3D> cell3(edges3);
        const space_t det3 = cell_determinant<Coord3D>(cell3);
        std::array<space_t, 3> tol3;
        cell_tolerances<Coord3D>(cell3, vector_norm2(corner3), tol3);
        const Coord3D end3 =
            corner3 + edges3[0] + (edges3[1] + edges3[2]) * 0.5;
        require(algebraic_projection_comparison<false>(end3 - corner3,
                                                       edges3[0], edges3[1],
                                                       edges3[2], det3, tol3),
                at("point on a 3D needle's end face rejected", scale, offset));
        require(
            !algebraic_projection_comparison<false>(
                end3 + construct_coord_3D(outside, 0., 0.) - corner3, edges3[0],
                edges3[1], edges3[2], det3, tol3),
            at("point beyond a 3D needle's end face accepted", scale, offset));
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
  test_numerator_rounding(rng);
  test_needle_end_faces();
  return 0;
}
