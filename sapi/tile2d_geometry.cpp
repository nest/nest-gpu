/*
 *  tile2d_geometry.cpp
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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "coordinate_geometry.h"
#include "tile.h"
#include "tile2d_geometry.h"
#include "type_erasure_helpers.h"

namespace sapi {
// Vertices of the Minkowski difference of two 2D tiles
using MinkowskiVertices2D = InplaceVector<Coord2D, 2 * MAX_TILE_VERTICES<2>>;

// The inline tile storage holds the largest 2D shape: the hexagon, with 6
// vertices, 6 helper vectors (3 cells of 2 edges) and 2 helper scalars
static_assert(6 <= MAX_TILE_VERTICES<2> && 6 <= MAX_TILE_HELPER_VECTORS<2> &&
              2 <= MAX_TILE_HELPER_SCALARS<2>);

space_t
validate_tile_parameters_2D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<space_t> &angular_offsets) {
  if (1 < angular_offsets.size() || !all_finite(angular_offsets))
    throw std::invalid_argument("Invalid offsets for tile 2D");
  const auto lengths = side_lengths.size();

  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    if (lengths < 1 || 2 < lengths)
      throw std::invalid_argument("Invalid rectangle length vector");
    break;

  case TILE_SHAPE::TRIANGLE:
    if (lengths < 1 || 2 < lengths)
      throw std::invalid_argument("Invalid triangle length vector");
    break;

  case TILE_SHAPE::HEXAGON:
    if (lengths != 1)
      throw std::invalid_argument("Invalid hexagon length vector");
    break;

  default:
    throw std::invalid_argument("Invalid tile shape");
  }

  for (const auto side : side_lengths)
    if (!std::isfinite(side) || almost_zero(side * side) || std::signbit(side))
      throw std::invalid_argument(shape == TILE_SHAPE::HEXAGON
                                      ? "Invalid hexagon side length"
                                      : "Invalid 2D side length");

  // Circumscribed radius of a rectangle or triangle: half its diagonal
  if (shape != TILE_SHAPE::HEXAGON) {
    const auto half_width = side_lengths[0] / 2;
    const auto half_height = 1 < lengths ? side_lengths[1] / 2 : half_width;
    if (almost_zero(half_width * half_width + half_height * half_height))
      throw std::invalid_argument("Invalid 2D radius");
  }

  // Reduced to (-360, 360) (fmod is exact): large angles keep their rotation
  return angular_offsets.empty() ? 0. : std::fmod(angular_offsets[0], 360.);
}

void initialize_vertices_2D(TileVertices<Coord2D> &vertices,
                            CircumscribedRadius<Coord2D> &c_radius,
                            const std::vector<space_t> &side_lengths,
                            const space_t angular_offset,
                            const bool triangular_vertices) {
  assert(vertices.empty());
  // Side values and radius are checked in validate_tile_parameters_2D
  for ([[maybe_unused]] const auto &side : side_lengths)
    assert(!almost_zero(side * side) && !std::signbit(side));

  const auto half_width = side_lengths[0] / 2;
  const auto half_height =
      1 < side_lengths.size() ? side_lengths[1] / 2 : half_width;

  const vertidx_t total_vertices = triangular_vertices ? 3 : 4;
  vertices.reserve(total_vertices);

  // Corners turned clockwise by angular_offset (exact for multiples of 90
  // degrees, the identity for 0)
  const auto rotation = create_angular_offset(angular_offset);
  for (vertidx_t vert = 0; vert < total_vertices; ++vert) {
    const bool sign_width = vert == 1 || vert == 2;
    const bool sign_height = 1 < vert;

    vertices.emplace_back(
        c_radius.origin_ +
        rotate_displacement(
            construct_coord_2D(sign_width ? -half_width : half_width,
                               sign_height ? -half_height : half_height),
            rotation));
  }

  // Over every rounded vertex, so each lies in the disk (and passes the
  // radius test of coord_in_tile), as for every tile
  c_radius.set_radius2(max_distance2(vertices, c_radius.origin_));
  assert(0 < c_radius.radius2_);
}

void initialize_hexagon_vertices(TileVertices<Coord2D> &vertices,
                                 CircumscribedRadius<Coord2D> &c_radius,
                                 const space_t side_length,
                                 const space_t angular_offset) {
  assert(vertices.empty());
  // Checked in validate_tile_parameters_2D
  assert(!std::signbit(side_length) && !almost_zero(side_length * side_length));

  // Vertex k at 60 k degrees, turned clockwise by angular_offset like the
  // other tiles and the grids (rotate_displacement)
  vertices.reserve(6);
  for (int angle_ix = 0; angle_ix < 6; ++angle_ix)
    vertices.emplace_back(
        c_radius.origin_ +
        (create_angular_offset(angle_ix * 60 - angular_offset) * side_length));

  // Over the rounded vertices rather than the side length, so each lies in
  // the disk (the rounding can put one beyond side_length)
  c_radius.set_radius2(max_distance2(vertices, c_radius.origin_));
}

// Triangles and rectangles are tested as the cell spanned at vertex 1 by the
// edges to vertices 0 and 2. A rectangle's vertex 3 is implied (vertex 0 +
// vertex 2 - vertex 1): the point test never reads it, and the stored vertex
// 3, which support() and the projections use, differs from it only by
// rounding, far below the filter margins.
void initialize_helpers_2D(TileHelperVectors<Coord2D> &helper_vectors,
                           TileHelperScalars<Coord2D> &helper_scalars,
                           const TileVertices<Coord2D> &vertices) {
  assert((vertices.size() == 3 || vertices.size() == 4) &&
         helper_vectors.empty() && helper_scalars.empty());

  helper_vectors.resize(2);
  helper_vectors[0] = vertices[0] - vertices[1];
  helper_vectors[1] = vertices[2] - vertices[1];

  const CellEdges<Coord2D> edges(helper_vectors.data(), 2);
  helper_scalars = {cell_determinant<Coord2D>(edges),
                    cell_tolerance<Coord2D>(edges, vertices[1])};

  assert(helper_scalars[0] != 0);
}

void initialize_hexagon_helpers(TileHelperVectors<Coord2D> &helper_vectors,
                                TileHelperScalars<Coord2D> &helper_scalars,
                                const TileVertices<Coord2D> &vertices) {
  assert(vertices.size() == 6 && helper_vectors.empty() &&
         helper_scalars.empty());

  // Hexagon tiles are regular (built from one side length): the hexagon is
  // tested as three cells spanned by opposite edges, which share their
  // determinant and tolerance, the tile radius is the side, and the sector
  // disks of split_hexagon have radius^2 = side^2 / 3. An irregular hexagon
  // would need its own cells and disks.
  helper_vectors.reserve(6);
  for (vertidx_t vix = 0; vix < 3; ++vix) {
    helper_vectors.emplace_back(vertices[static_cast<std::size_t>(vix + 1)] -
                                vertices[vix]);
    helper_vectors.emplace_back(
        vertices[static_cast<std::size_t>((vix + 4) % 6)] - vertices[vix]);
  }

  // The three cells share the determinant and, up to their corner's offset
  // (covered by the edge length), the tolerance
  const CellEdges<Coord2D> edges(helper_vectors.data(), 2);
  helper_scalars = {cell_determinant<Coord2D>(edges),
                    cell_tolerance<Coord2D>(edges, vertices[0])};

  assert(helper_scalars[0] != 0);
}

// Leaf indices are the mixed-radix number of the partitions taken from the
// root, most significant first, with each split's fan-out as its radix (see
// get_possible_sub_tile_branches). prefix carries the digits above this split.
void split_rectangle(std::vector<Tile<Coord2D>> &sub_tiles,
                     std::vector<const Tile<Coord2D> *> &leaf_tiles,
                     const TileVertices<Coord2D> &vertices,
                     const CircumscribedRadius<Coord2D> &c_radius,
                     const tileidx_t prefix, const split_t splits,
                     const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector);

  constexpr split_t branches = split_t(TILE_SPLITS::RECTANGLE_SPLITS);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;
  assert(4 <= vertices.size());

  Coord2D midpoints[4];
  for (vertidx_t vix = 0; vix < 4; ++vix)
    midpoints[vix] = midpoint(
        vertices[vix], vertices[static_cast<std::size_t>((vix + 1) % 4)]);

  // Each quarter's disk over its rounded vertices: a quarter of the parent's
  // squared radius can miss a vertex by a few ulps, which the tolerant radius
  // test of coord_in_tile does not cover for tiles far from the origin
  for (split_t partition = 0; partition < branches; ++partition) {
    const TileVertices<Coord2D> quarter{vertices[partition],
                                        midpoints[partition], c_radius.origin_,
                                        midpoints[(partition + 3) % 4]};
    CircumscribedRadius<Coord2D> disk{
        .origin_ = midpoint(c_radius.origin_, vertices[partition])};
    disk.set_radius2(max_distance2(quarter, disk.origin_));
    sub_tiles.emplace_back(TILE_SHAPE::RECTANGLE, std::move(disk), quarter);
  }

#pragma omp taskloop num_tasks(strict : 4)                                     \
    mergeable final(rem_splits < 3) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_rectangle(sub_tile.sub_tiles_, leaf_tiles, sub_tile.vertices_,
                      sub_tile.c_radius_, child_prefix, rem_splits,
                      generate_total_leaves_vector);
  }
}

void split_triangle(std::vector<Tile<Coord2D>> &sub_tiles,
                    std::vector<const Tile<Coord2D> *> &leaf_tiles,
                    const TileVertices<Coord2D> &vertices,
                    const tileidx_t prefix, const split_t splits,
                    const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector);

  assert(3 <= vertices.size());

  // The two halves are built explicitly below.
  constexpr split_t branches = split_t(TILE_SPLITS::TRIANGLE_SPLITS);
  static_assert(branches == 2);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;

  // AB is the split edge: the hypotenuse of a right triangle, the base of an
  // isosceles one (shorter than the legs when the apex angle is below 60
  // degrees), any edge of an equilateral one. The tile trees stay in a closed
  // family: the right triangle of angle alpha from a rectangle and its two
  // isosceles halves, and the equilateral, 30-60-90 and 120-degree isosceles
  // triangles of hexagon trees.
  const auto sorted_coords =
      sort_triangular_vertices(std::span<const Coord2D, 3>(vertices.data(), 3));

  // D, the midpoint of AB, is a vertex of both halves, which have equal
  // areas. ABC is a cyclic rotation of the tile's vertices, so it keeps their
  // orientation, and so do its halves A, D, C and D, B, C. Both are listed
  // from C, as C, A, D and C, D, B: every half keeps its parent's orientation,
  // and since root triangles and hexagon sectors are counterclockwise, every
  // triangle tile is counterclockwise. (Listing both as C, D, A and C, D, B
  // would alternate the orientation at every split.)
  const Coord2D coordD(midpoint(sorted_coords[0], sorted_coords[1]));

  // Each half gets its smallest enclosing disk, whose center lies on the
  // half (halves of non-square rectangles and of hexagon sectors are obtuse
  // at every other level, and their circumcenters lie outside them)
  const TileVertices<Coord2D> left = {sorted_coords[2], sorted_coords[0],
                                      coordD};
  sub_tiles.emplace_back(TILE_SHAPE::TRIANGLE,
                         smallest_enclosing_ball<Coord2D>(left), left);

  const TileVertices<Coord2D> right = {sorted_coords[2], coordD,
                                       sorted_coords[1]};
  sub_tiles.emplace_back(TILE_SHAPE::TRIANGLE,
                         smallest_enclosing_ball<Coord2D>(right), right);
  // Both halves keep the parent's orientation
  assert((0 < orientation(sub_tiles[0].vertices_[0], sub_tiles[0].vertices_[1],
                          sub_tiles[0].vertices_[2])) ==
             (0 < orientation(vertices[0], vertices[1], vertices[2])) &&
         (0 < orientation(sub_tiles[1].vertices_[0], sub_tiles[1].vertices_[1],
                          sub_tiles[1].vertices_[2])) ==
             (0 < orientation(vertices[0], vertices[1], vertices[2])));

#pragma omp taskloop num_tasks(strict : 2)                                     \
    mergeable final(rem_splits < 5) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_triangle(sub_tile.sub_tiles_, leaf_tiles, sub_tile.vertices_,
                     child_prefix, rem_splits, generate_total_leaves_vector);
  }
}

void split_hexagon(std::vector<Tile<Coord2D>> &sub_tiles,
                   std::vector<const Tile<Coord2D> *> &leaf_tiles,
                   const TileVertices<Coord2D> &vertices,
                   const CircumscribedRadius<Coord2D> &c_radius,
                   const tileidx_t prefix, const split_t splits,
                   const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector);

  constexpr split_t branches = split_t(TILE_SPLITS::HEXAGON_SPLITS);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;
  assert(6 <= vertices.size());

  for (split_t partition = 0; partition < branches; ++partition) {
    const split_t next_partition = static_cast<split_t>((partition + 1) % 6);

    // The sector's disk over its rounded vertices, like every tile's
    const TileVertices<Coord2D> sector{c_radius.origin_, vertices[partition],
                                       vertices[next_partition]};
    CircumscribedRadius<Coord2D> disk{
        .origin_ = (c_radius.origin_ / 3) +
                   ((vertices[partition] + vertices[next_partition]) / 3)};
    disk.set_radius2(max_distance2(sector, disk.origin_));
    sub_tiles.emplace_back(TILE_SHAPE::TRIANGLE, std::move(disk), sector);
  }

#pragma omp taskloop num_tasks(strict : 3)                                     \
    mergeable final(rem_splits < 4) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_triangle(sub_tile.sub_tiles_, leaf_tiles, sub_tile.vertices_,
                     child_prefix, rem_splits, generate_total_leaves_vector);
  }
}

bool coord_in_rectangle(const Coord2D &coord,
                        const CircumscribedRadius<Coord2D> &c_radius,
                        const TileVertices<Coord2D> &vertices,
                        const TileHelperVectors<Coord2D> &helper_vectors,
                        const TileHelperScalars<Coord2D> &helper_scalars) {
  if (!c_radius.coord_in_radius(coord).first)
    return false;

  // The cell spanned by the edges from vertex 1
  assert(2 <= helper_vectors.size());
  assert(1 < vertices.size());
  assert(2 <= helper_scalars.size());
  return algebraic_projection_comparison<false>(
      coord - vertices[1], helper_vectors[0], helper_vectors[1],
      helper_scalars[0], helper_scalars[1]);
}

bool coord_in_triangle(const Coord2D &coord,
                       const CircumscribedRadius<Coord2D> &c_radius,
                       const TileVertices<Coord2D> &vertices,
                       const TileHelperVectors<Coord2D> &helper_vectors,
                       const TileHelperScalars<Coord2D> &helper_scalars) {
  if (!c_radius.coord_in_radius(coord).first)
    return false;

  // The simplex spanned by the edges from vertex 1
  assert(2 <= helper_vectors.size());
  assert(1 < vertices.size());
  assert(2 <= helper_scalars.size());
  return algebraic_projection_comparison<true>(
      coord - vertices[1], helper_vectors[0], helper_vectors[1],
      helper_scalars[0], helper_scalars[1]);
}

bool coord_in_hexagon(const Coord2D &coord,
                      const CircumscribedRadius<Coord2D> &c_radius,
                      const TileVertices<Coord2D> &vertices,
                      const TileHelperVectors<Coord2D> &helper_vectors,
                      const TileHelperScalars<Coord2D> &helper_scalars) {
  if (!c_radius.coord_in_radius(coord).first)
    return false;

  // Parallelogram based comparison using rotating rectangles
  assert(6 <= helper_vectors.size());
  assert(3 <= vertices.size());
  assert(2 <= helper_scalars.size());
  bool res = false;
  vertidx_t rel_vix;
  for (vertidx_t vix = 0; vix < 3; ++vix) {
    rel_vix = 2 * vix;
    res = algebraic_projection_comparison<false>(
        coord - vertices[vix], helper_vectors[rel_vix],
        helper_vectors[rel_vix + 1u], helper_scalars[0], helper_scalars[1]);
    if (res)
      break;
  }

  return res;
}

std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_rectangle(const nodeidx_t first_index,
                             const nodeidx_t coord_count, AnyRNG &rng,
                             const TileVertices<Coord2D> &vertices,
                             const TileHelperVectors<Coord2D> &helper_vectors) {
  assert(0 <= first_index && 0 < coord_count);
  assert(1 < vertices.size() && 1 < helper_vectors.size());
  std::vector<std::pair<nodeidx_t, Coord2D>> vec;
  vec.reserve(static_cast<std::size_t>(coord_count));

  space_t m0, m1;
  std::uniform_real_distribution<space_t> dist(0., 1.);
  for (nodeidx_t idx = 0; idx < coord_count; ++idx) {
    m0 = static_cast<space_t>(dist(rng));
    m1 = static_cast<space_t>(dist(rng));
    vec.emplace_back(
        first_index + idx,
        construct_coord_2D(vertices[1].x_ + helper_vectors[0].x_ * m0 +
                               helper_vectors[1].x_ * m1,
                           vertices[1].y_ + helper_vectors[0].y_ * m0 +
                               helper_vectors[1].y_ * m1));
  }

  return vec;
}

std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_triangle(const nodeidx_t first_index,
                            const nodeidx_t coord_count, AnyRNG &rng,
                            const TileVertices<Coord2D> &vertices) {
  assert(0 <= first_index && 0 < coord_count);
  assert(3 <= vertices.size());
  std::vector<std::pair<nodeidx_t, Coord2D>> vec;
  vec.reserve(static_cast<std::size_t>(coord_count));

  space_t m0, m1, m2;
  std::uniform_real_distribution<space_t> dist(0., 1.);
  for (nodeidx_t idx = 0; idx < coord_count; ++idx) {
    m0 = static_cast<space_t>(dist(rng));
    m1 = static_cast<space_t>(dist(rng));
    const auto weights = triangle_sample_weights(m0, m1);
    m0 = weights[0];
    m1 = weights[1];
    m2 = weights[2];
    vec.emplace_back(
        first_index + idx,
        construct_coord_2D(
            vertices[0].x_ * m0 + vertices[1].x_ * m1 + vertices[2].x_ * m2,
            vertices[0].y_ * m0 + vertices[1].y_ * m1 + vertices[2].y_ * m2));
  }

  return vec;
}

std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_hexagon(const nodeidx_t first_index,
                           const nodeidx_t coord_count, AnyRNG &rng,
                           const TileVertices<Coord2D> &vertices,
                           const CircumscribedRadius<Coord2D> &c_radius) {
  assert(0 <= first_index && 0 < coord_count);
  assert(6 <= vertices.size());
  std::vector<std::pair<nodeidx_t, Coord2D>> vec;
  vec.reserve(static_cast<std::size_t>(coord_count));

  vertidx_t hex_idx;
  space_t m0, m1, m2;
  std::uniform_real_distribution<space_t> space_dist(0., 1.);
  std::uniform_int_distribution<uniform_int_type_t<vertidx_t>> partition_dist(
      0, 5);
  for (nodeidx_t idx = 0; idx < coord_count; ++idx) {
    m0 = static_cast<space_t>(space_dist(rng));
    m1 = static_cast<space_t>(space_dist(rng));
    const auto weights = triangle_sample_weights(m0, m1);
    m0 = weights[0];
    m1 = weights[1];
    m2 = weights[2];
    hex_idx = static_cast<vertidx_t>(partition_dist(rng));
    vec.emplace_back(
        first_index + idx,
        construct_coord_2D(
            c_radius.origin_.x_ * m0 + vertices[hex_idx].x_ * m1 +
                vertices[static_cast<std::size_t>((hex_idx + 1) % 6)].x_ * m2,
            c_radius.origin_.y_ * m0 + vertices[hex_idx].y_ * m1 +
                vertices[static_cast<std::size_t>((hex_idx + 1) % 6)].y_ * m2));
  }

  return vec;
}

void initialize_tile_vertices_2D(TileVertices<Coord2D> &vertices,
                                 CircumscribedRadius<Coord2D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets,
                                 const TILE_SHAPE shape) {
  // Runs per tile inside grid generation tasks: the parameters were checked
  // once by initialize_ctc (validate_tile_parameters_2D) before the region
  assert(angular_offsets.size() < 2);
  const space_t angular_offset =
      angular_offsets.empty() ? space_t(0) : angular_offsets[0];

  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    initialize_vertices_2D(vertices, c_radius, side_lengths, angular_offset,
                           false // triangular vertices
    );
    break;

  case TILE_SHAPE::TRIANGLE:
    initialize_vertices_2D(vertices, c_radius, side_lengths, angular_offset,
                           true // triangular vertices
    );
    break;

  case TILE_SHAPE::HEXAGON:
    initialize_hexagon_vertices(vertices, c_radius, side_lengths[0],
                                angular_offset);
    break;

  default:
    assert(false && "Invalid tile shape");
  }
}

tileidx_t compute_leaves_count_2D(const split_t splits,
                                  const TILE_SHAPE shape) {
  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    return static_cast<tileidx_t>(
        std::pow(uint8_t(TILE_SPLITS::RECTANGLE_SPLITS), splits));

  case TILE_SHAPE::TRIANGLE:
    return static_cast<tileidx_t>(
        std::pow(uint8_t(TILE_SPLITS::TRIANGLE_SPLITS), splits));

  case TILE_SHAPE::HEXAGON:
    return static_cast<tileidx_t>(
        splits > 0
            ? uint8_t(TILE_SPLITS::HEXAGON_SPLITS) *
                  std::pow(uint8_t(TILE_SPLITS::TRIANGLE_SPLITS), splits - 1)
            : 1);

  default:
    assert(false && "Invalid tile shape");
    return 1;
  }
}

std::vector<split_t> get_possible_sub_tile_branches_2D(const split_t splits,
                                                       const TILE_SHAPE shape) {
  if (splits == 0)
    return {};

  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    return std::vector<split_t>(splits, split_t(TILE_SPLITS::RECTANGLE_SPLITS));

  case TILE_SHAPE::TRIANGLE:
    return std::vector<split_t>(splits, split_t(TILE_SPLITS::TRIANGLE_SPLITS));

  case TILE_SHAPE::HEXAGON: {
    std::vector<split_t> split_vec(splits,
                                   split_t(TILE_SPLITS::TRIANGLE_SPLITS));
    split_vec[0] = split_t(TILE_SPLITS::HEXAGON_SPLITS);
    return split_vec;
  }

  default:
    assert(false && "Invalid tile shape");
    return {};
  }
}

split_t compute_minimal_splits_2D(const double expected_total_nodes,
                                  const double total_tiles,
                                  const double expected_nodes_per_leaf,
                                  const TILE_SHAPE shape) {
  switch (shape) {
  case TILE_SHAPE::RECTANGLE:
    return split_t(
        std::max(std::floor(std::log(expected_total_nodes /
                                     (expected_nodes_per_leaf * total_tiles)) /
                            std::log(4.)),
                 0.));

  case TILE_SHAPE::TRIANGLE:
    return split_t(
        std::max(std::floor(std::log(expected_total_nodes /
                                     (expected_nodes_per_leaf * total_tiles)) /
                            std::log(2.)),
                 0.));

  case TILE_SHAPE::HEXAGON:
    return split_t(std::max(
        std::floor(std::log(expected_total_nodes /
                            (6. * expected_nodes_per_leaf * total_tiles)) /
                       std::log(2.) +
                   1.),
        0.));

  default:
    assert(false && "Invalid tile shape");
    return 0;
  }
}

namespace {
// Index of the lowest vertex, the leftmost on ties: the start of a convex
// polygon's edges in counterclockwise angle order from 0
std::size_t lowest_vertex(const TileVertices<Coord2D> &vertices) {
  std::size_t lowest = 0;
  for (std::size_t v = 1; v < vertices.size(); ++v)
    if (vertices[v].y_ < vertices[lowest].y_ ||
        (vertices[v].y_ == vertices[lowest].y_ &&
         vertices[v].x_ < vertices[lowest].x_))
      lowest = v;
  return lowest;
}

// Vertices of the Minkowski difference B - A = B + (-A) of two counterclockwise
// convex polygons (tiles are counterclockwise, and so is -A). Each polygon is
// walked from its lowest vertex, whose sum is the lowest vertex of the result,
// and their edges are merged in angle order: the next edge of B comes first
// when the next edge of -A turns left from it, both on parallel edges. Every
// pending edge lies within a half turn of the last merged one, so the sign of
// the cross product orders them; on nearly parallel edges a wrong sign only
// moves a vertex by the rounding of the products. -A advances whenever B does
// not, also on a NaN cross product, so the loop always ends
MinkowskiVertices2D minkowski_difference_2D(const TileVertices<Coord2D> &a,
                                            const TileVertices<Coord2D> &b) {
  TileVertices<Coord2D> negated_a;
  for (const auto &vertex : a)
    negated_a.push_back(vertex.negative());

  const std::size_t b_count = b.size();
  const std::size_t a_count = negated_a.size();
  assert(0 < b_count && 0 < a_count);
  std::size_t b_vertex = lowest_vertex(b);
  std::size_t a_vertex = lowest_vertex(negated_a);

  MinkowskiVertices2D difference;
  for (std::size_t b_done = 0, a_done = 0;
       b_done < b_count || a_done < a_count;) {
    difference.push_back(b[b_vertex] + negated_a[a_vertex]);
    const std::size_t b_next = (b_vertex + 1) % b_count;
    const std::size_t a_next = (a_vertex + 1) % a_count;
    const space_t turn = cross_2D(b[b_next] - b[b_vertex],
                                  negated_a[a_next] - negated_a[a_vertex]);
    const bool advance_b = a_done == a_count || (b_done < b_count && 0 <= turn);
    const bool advance_a =
        b_done == b_count || (a_done < a_count && !(0 < turn));
    if (advance_b) {
      b_vertex = b_next;
      ++b_done;
    }
    if (advance_a) {
      a_vertex = a_next;
      ++a_done;
    }
  }
  return difference;
}
} // namespace

// Stage after the circumscribed-circle check of Mask::tiles_within_mask_range:
// A' = A + offset and B are within the radius of each other iff the offset
// lies in B - A (they overlap) or within the radius of its perimeter, exact for
// every pair of convex polygons
bool tiles_within_range_2D(const Tile<Coord2D> &a, const Tile<Coord2D> &b,
                           const Coord2D &offset, const space_t radius2) {
  const auto difference = minkowski_difference_2D(a.vertices_, b.vertices_);
  return point_in_convex_polygon(offset, difference) ||
         leq_test(distance2(offset, project_point_to_polygon_perimeter(
                                        offset, difference)),
                  radius2);
}
} // namespace sapi
