/*
 *  tile3d_geometry.cpp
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

/**
 * @file tile3d_geometry.cpp
 * @brief Definitions of the 3D tile geometry declared in tile3d_geometry.h,
 * and the file-local helpers for the prism frame and the sub-prism builds.
 *
 * The file-local helpers build the face frame of a prism (see
 * tile3d_geometry.h for the terms face, face frame, height edge, sub-tile and
 * partition) and the sub-prisms of a split from the face points of three
 * levels (bottom, middle, top).
 *
 * @ingroup tiles
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "convex_intersection.h"
#include "coordinate_geometry.h"
#include "coordinates.h"
#include "numerics.h"
#include "sapi_config.h"
#include "tile.h"
#include "tile3d_geometry.h"
#include "tile_geometry.h"
#include "type_erasure_helpers.h"

namespace sapi {
// The inline tile storage holds the largest 3D shape: the hexagonal prism,
// with 12 vertices and 7 helper vectors (the face edges of 3 cells and their
// shared height edge); every 3D shape has 4 helper scalars (cell determinant
// and its 3 numerator tolerances). The capacities change only with the shape
// set.
static_assert(12 <= MAX_TILE_VERTICES<3> && 7 <= MAX_TILE_HELPER_VECTORS<3> &&
              4 <= MAX_TILE_HELPER_SCALARS<3>);

namespace {

/**
 * @brief The face of a 3D tile in a frame built from its vertices.
 *
 * Bottom vertex 0 is the origin, `u` points to bottom vertex 1, `v = axis x u`
 * with the axis along the height edge, so the face is counterclockwise in
 * `(u, v)`. The frame follows the vertices, so the face coordinates do not
 * depend on how the tile is turned (up to rounding), and every sub-tile gets
 * its own frame. It is built per call by prism_frame and never stored.
 *
 * @ingroup tiles
 */
struct PrismFrame {
  Coord3D base;        /**< Origin of the frame, bottom vertex 0. */
  Coord3D u;           /**< Unit vector from bottom vertex 0 toward vertex 1. */
  Coord3D v;           /**< Unit vector `axis x u` in the bottom face plane. */
  Coord3D height_edge; /**< Vector from bottom vertex 0 to top vertex `n`. */
  TileVertices<Coord2D> face; /**< Bottom face vertices in `(u, v)`. */
};

/**
 * @brief Half width and half depth of the rectangle or triangle face.
 *
 * The depth defaults to the width when only one face length is given.
 *
 * @param dims dimensions of a box or triangular prism
 * @return the half width and the half depth
 *
 * @ingroup tiles
 */
std::pair<space_t, space_t> half_face_extents(const PrismDimensions &dims) {
  const space_t half_width = dims.face_lengths[0] / 2;
  return {half_width,
          1 < dims.face_lengths.size() ? dims.face_lengths[1] / 2 : half_width};
}

/**
 * @brief Squared distance from the center of a prism to its vertices.
 *
 * @param shape validated 3D tile shape
 * @param dims dimensions of the prism
 * @return the squared distance, computed from the side lengths (used only to
 * validate the tile radius; the stored sphere is computed from the vertices)
 *
 * @ingroup tiles
 */
space_t prism_radius2(const TILE_SHAPE shape, const PrismDimensions &dims) {
  const space_t half_height = dims.height / 2;
  if (shape == TILE_SHAPE::HEXAGONAL_PRISM)
    return dims.face_lengths[0] * dims.face_lengths[0] +
           half_height * half_height;

  const auto [half_width, half_depth] = half_face_extents(dims);
  return half_width * half_width + half_depth * half_depth +
         half_height * half_height;
}

/**
 * @brief Face vertices around the face center, before the tile is turned.
 *
 * The rectangle and triangle corners are `(+half_width, +half_depth)`,
 * `(-half_width, +half_depth)`, `(-half_width, -half_depth)` and
 * `(+half_width, -half_depth)` (the first three for the triangle, whose right
 * angle is at the second); the hexagon vertices are at `60 k` degrees times
 * the side length, counterclockwise.
 *
 * @param shape validated 3D tile shape
 * @param dims dimensions of the prism
 * @return the face vertices
 *
 * @ingroup tiles
 */
TileVertices<Coord2D> local_face(const TILE_SHAPE shape,
                                 const PrismDimensions &dims) {
  TileVertices<Coord2D> face;
  if (shape == TILE_SHAPE::HEXAGONAL_PRISM) {
    for (int angle_ix = 0; angle_ix < 6; ++angle_ix)
      face.push_back(create_angular_offset(angle_ix * 60) *
                     dims.face_lengths[0]);
    return face;
  }

  const auto [half_width, half_depth] = half_face_extents(dims);
  const vertidx_t total_vertices = shape == TILE_SHAPE::BOX ? 4 : 3;
  for (vertidx_t vert = 0; vert < total_vertices; ++vert) {
    const bool sign_width = vert == 1 || vert == 2;
    const bool sign_depth = 1 < vert;
    face.push_back(construct_coord_2D(sign_width ? -half_width : half_width,
                                      sign_depth ? -half_depth : half_depth));
  }
  return face;
}

/**
 * @brief The face points of a split at the bottom, middle and top levels.
 *
 * The middle level is the midpoints of the bottom and top points. Points
 * shared by two sub-prisms of one tile are computed once, so their faces
 * coincide bit for bit. Neighboring tiles do not share vertices bit for bit:
 * each tile's vertices come from its own origin, so a shared face agrees only
 * to rounding.
 *
 * @tparam P number of face points per level
 * @param bottom face points of the bottom level
 * @param top face points of the top level, in the same order
 * @return the bottom, middle and top levels
 *
 * @ingroup tiles
 */
template <std::size_t P>
std::array<std::array<Coord3D, P>, 3>
split_levels(const std::array<Coord3D, P> &bottom,
             const std::array<Coord3D, P> &top) {
  std::array<std::array<Coord3D, P>, 3> levels{bottom, {}, top};
  for (std::size_t point = 0; point < P; ++point)
    levels[1][point] = midpoint(bottom[point], top[point]);
  return levels;
}

/**
 * @brief Sphere around a sub-prism.
 *
 * A box's center is the midpoint of a diagonal (vertex 0 and the top vertex
 * above vertex 2); a triangular prism's lies midway between the centers of
 * the smallest enclosing disks of its two faces. The squared radius is the
 * largest squared distance to the stored, rounded vertices, never derived from
 * the parent.
 *
 * @param shape `BOX` or `TRIANGULAR_PRISM`
 * @param vertices vertices of the sub-prism
 * @return the sphere
 *
 * @ingroup tiles
 */
CircumscribedRadius<Coord3D>
sub_prism_sphere(const TILE_SHAPE shape,
                 const TileVertices<Coord3D> &vertices) {
  const std::size_t face_count = vertices.size() / 2;
  Coord3D center;
  if (shape == TILE_SHAPE::BOX) {
    assert(face_count + 2 < vertices.size());
    center = midpoint(vertices[0], vertices[face_count + 2]);
  } else {
    assert(face_count == 3);
    center = midpoint(smallest_enclosing_ball<Coord3D>(
                          std::span<const Coord3D, 3>(vertices.data(), 3))
                          .origin_,
                      smallest_enclosing_ball<Coord3D>(
                          std::span<const Coord3D, 3>(vertices.data() + 3, 3))
                          .origin_);
  }
  CircumscribedRadius<Coord3D> sphere{.radius2_ = 0., .origin_ = center};
  sphere.set_radius2(max_distance2(vertices, center));
  return sphere;
}

/**
 * @brief Appends the `2 F` sub-prisms of a split to `sub_tiles`, face part by
 * face part, and for each part its lower half before its upper half.
 *
 * The order is by face part, not by height level: part 0 lower, part 0 upper,
 * part 1 lower, and so on. Since `sub_tiles` is empty on entry (the split
 * functions assert it), the sub-prism of face part `f` and height half `z` (0
 * the lower, 1 the upper) lands at index `2 f + z`: its partition number, the
 * digit it adds to the leaf index. Each part lists indices into the face
 * points of a level, in the parent's face order.
 *
 * @tparam P number of face points per level
 * @tparam N number of face points of one part
 * @tparam F number of face parts
 * @param[in,out] sub_tiles receives the sub-tiles
 * @param shape shape of the sub-prisms
 * @param levels bottom, middle and top levels, from split_levels
 * @param face_parts the face parts
 *
 * @ingroup tiles
 */
template <std::size_t P, std::size_t N, std::size_t F>
void emplace_sub_prisms(
    std::vector<Tile<Coord3D>> &sub_tiles, const TILE_SHAPE shape,
    const std::array<std::array<Coord3D, P>, 3> &levels,
    const std::array<std::array<std::size_t, N>, F> &face_parts) {
  for (const auto &part : face_parts)
    for (std::size_t half = 0; half < 2; ++half) {
      TileVertices<Coord3D> vertices;
      for (const std::size_t level : {half, half + 1})
        for (const std::size_t point : part)
          vertices.push_back(levels[level][point]);
      sub_tiles.emplace_back(shape, sub_prism_sphere(shape, vertices),
                             vertices);
    }
}

/**
 * @brief Builds the face frame of a prism from its vertices.
 *
 * @param vertices vertices of the prism
 * @return the frame, see PrismFrame
 *
 * @ingroup tiles
 */
PrismFrame prism_frame(const TileVertices<Coord3D> &vertices) {
  const std::size_t face_count = vertices.size() / 2;
  assert(1 < vertices.size() && face_count < vertices.size());
  PrismFrame frame{.base = vertices[0],
                   .u = vertices[1] - vertices[0],
                   .v = {},
                   .height_edge = vertices[face_count] - vertices[0],
                   .face = {}};
  frame.u = frame.u / vector_norm(frame.u);
  frame.v =
      vector_cross(frame.height_edge / vector_norm(frame.height_edge), frame.u);
  for (std::size_t vert = 0; vert < face_count; ++vert) {
    const Coord3D displacement = vertices[vert] - frame.base;
    frame.face.push_back(construct_coord_2D(vector_dot(displacement, frame.u),
                                            vector_dot(displacement, frame.v)));
  }
  return frame;
}
} // namespace

PrismDimensions prism_dimensions(const TILE_SHAPE shape,
                                 const std::vector<space_t> &side_lengths) {
  const auto lengths = side_lengths.size();
  switch (shape) {
  case TILE_SHAPE::BOX:
    if (lengths == 1)
      return {{side_lengths[0]}, side_lengths[0]};
    if (lengths == 2)
      return {{side_lengths[0]}, side_lengths[1]};
    return {{side_lengths[0], side_lengths[1]}, side_lengths[2]};

  case TILE_SHAPE::TRIANGULAR_PRISM:
    if (lengths == 1)
      return {{side_lengths[0]}, side_lengths[0]};
    if (lengths == 2)
      return {{side_lengths[0]}, side_lengths[1]};
    return {{side_lengths[0], side_lengths[1]}, side_lengths[2]};

  case TILE_SHAPE::HEXAGONAL_PRISM:
    return {{side_lengths[0]}, side_lengths.back()};

  default:
    assert(false && "Invalid tile shape");
    return {{1.}, 1.};
  }
}

TileAngles3D
validate_tile_parameters_3D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<space_t> &angular_offsets) {
  if (3 < angular_offsets.size() || !all_finite(angular_offsets))
    throw std::invalid_argument("Invalid offsets for tile 3D");
  const auto lengths = side_lengths.size();

  switch (shape) {
  case TILE_SHAPE::BOX:
    if (lengths < 1 || 3 < lengths)
      throw std::invalid_argument("Invalid box length vector");
    break;

  case TILE_SHAPE::TRIANGULAR_PRISM:
    if (lengths < 1 || 3 < lengths)
      throw std::invalid_argument("Invalid triangular prism length vector");
    break;

  case TILE_SHAPE::HEXAGONAL_PRISM:
    if (lengths < 1 || 2 < lengths)
      throw std::invalid_argument("Invalid hexagonal prism length vector");
    break;

  default:
    throw std::invalid_argument("Invalid tile shape");
  }

  for (const auto side : side_lengths)
    if (!std::isfinite(side) || almost_zero(side * side) || std::signbit(side))
      throw std::invalid_argument("Invalid 3D side length");

  if (almost_zero(prism_radius2(shape, prism_dimensions(shape, side_lengths))))
    throw std::invalid_argument("Invalid 3D radius");

  // Reduced to (-360, 360) like the 2D angle
  TileAngles3D angles{};
  for (std::size_t axis = 0; axis < angular_offsets.size(); ++axis)
    angles[axis] = std::fmod(angular_offsets[axis], 360.);
  return angles;
}

TILE_SHAPE face_shape_3D(const TILE_SHAPE shape) {
  switch (shape) {
  case TILE_SHAPE::BOX:
    return TILE_SHAPE::RECTANGLE;

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return TILE_SHAPE::TRIANGLE;

  case TILE_SHAPE::HEXAGONAL_PRISM:
    return TILE_SHAPE::HEXAGON;

  default:
    assert(false && "Invalid tile shape");
    return TILE_SHAPE::NULL_TS;
  }
}

void initialize_tile_vertices_3D(TileVertices<Coord3D> &vertices,
                                 CircumscribedRadius<Coord3D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets,
                                 const TILE_SHAPE shape) {
  assert(vertices.empty() && angular_offsets.size() <= 3);
  const PrismDimensions dims = prism_dimensions(shape, side_lengths);
  const TileVertices<Coord2D> face = local_face(shape, dims);

  TileAngles3D angles{};
  std::ranges::copy(angular_offsets, angles.begin());
  const auto rotation = create_rotation_3D(angles[0], angles[1], angles[2]);

  for (const space_t height : {-dims.height / 2, dims.height / 2})
    for (const auto &face_vertex : face)
      vertices.push_back(
          c_radius.origin_ +
          rotate_displacement(
              construct_coord_3D(face_vertex.x_, face_vertex.y_, height),
              rotation));

  c_radius.set_radius2(max_distance2(vertices, c_radius.origin_));
  assert(0 < c_radius.radius2_);
}

void initialize_tile_helpers_3D(TileHelperVectors<Coord3D> &helper_vectors,
                                TileHelperScalars<Coord3D> &helper_scalars,
                                const TileVertices<Coord3D> &vertices,
                                const TILE_SHAPE shape) {
  assert(helper_vectors.empty() && helper_scalars.empty());
  const std::size_t face_count = vertices.size() / 2;

  switch (shape) {
  case TILE_SHAPE::BOX:
  case TILE_SHAPE::TRIANGULAR_PRISM: {
    assert(face_count == 4 || face_count == 3);
    assert(face_count + 1 < vertices.size());
    helper_vectors = {vertices[0] - vertices[1], vertices[2] - vertices[1],
                      vertices[face_count + 1] - vertices[1]};
    const CellEdges<Coord3D> edges(helper_vectors.data(), 3);
    helper_scalars.resize(4);
    helper_scalars[0] = cell_determinant<Coord3D>(edges);
    cell_tolerances<Coord3D>(edges, vector_norm2(vertices[1]),
                             stored_cell_tolerances<Coord3D>(helper_scalars));
    break;
  }

  case TILE_SHAPE::HEXAGONAL_PRISM: {
    assert(face_count == 6);
    assert(6 < vertices.size());
    for (std::size_t vert = 0; vert < 3; ++vert) {
      helper_vectors.push_back(vertices[vert + 1] - vertices[vert]);
      helper_vectors.push_back(vertices[(vert + 4) % 6] - vertices[vert]);
    }
    helper_vectors.push_back(vertices[6] - vertices[0]);
    const std::array<Coord3D, 3> first_cell{
        helper_vectors[0], helper_vectors[1], helper_vectors[6]};
    // One tolerance for the three cells, from the bottom corner farthest from
    // the origin (see initialize_hexagon_helpers); the determinant of cell 0
    // only checks that the prism is not flat, as coord_in_tile_3D computes
    // each cell's own
    const Coord3D &corner =
        vertices[max_norm2(std::span<const Coord3D, 3>(vertices.data(), 3))];
    const CellEdges<Coord3D> edges(first_cell.data(), 3);
    helper_scalars.resize(4);
    helper_scalars[0] = cell_determinant<Coord3D>(edges);
    cell_tolerances<Coord3D>(edges, vector_norm2(corner),
                             stored_cell_tolerances<Coord3D>(helper_scalars));
    break;
  }

  default:
    assert(false && "Invalid tile shape");
  }

  assert(helper_scalars.empty() || helper_scalars[0] != 0);
}

void split_box(std::vector<Tile<Coord3D>> &sub_tiles,
               std::vector<const Tile<Coord3D> *> &leaf_tiles,
               const TileVertices<Coord3D> &vertices, const tileidx_t prefix,
               const split_t splits, const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector &&
         vertices.size() == 8);

  constexpr split_t branches = split_t(TILE_SPLITS::BOX_SPLITS);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;

  // Face points: corners 0-3, edge midpoints 4-7 (4 + i between corners i
  // and i + 1), center 8; the quarters are cut as the 2D rectangle's
  std::array<Coord3D, 9> bottom, top;
  for (std::size_t corner = 0; corner < 4; ++corner) {
    bottom[corner] = vertices[corner];
    top[corner] = vertices[4 + corner];
  }
  for (std::size_t corner = 0; corner < 4; ++corner) {
    bottom[4 + corner] = midpoint(bottom[corner], bottom[(corner + 1) % 4]);
    top[4 + corner] = midpoint(top[corner], top[(corner + 1) % 4]);
  }
  bottom[8] = midpoint(bottom[0], bottom[2]);
  top[8] = midpoint(top[0], top[2]);

  constexpr std::array<std::array<std::size_t, 4>, 4> quarters{
      {{0, 4, 8, 7}, {1, 5, 8, 4}, {2, 6, 8, 5}, {3, 7, 8, 6}}};
  emplace_sub_prisms(sub_tiles, TILE_SHAPE::BOX, split_levels(bottom, top),
                     quarters);

#pragma omp taskloop num_tasks(strict : 8)                                     \
    mergeable final(rem_splits < 2) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_box(sub_tile.sub_tiles_, leaf_tiles, sub_tile.vertices_,
                child_prefix, rem_splits, generate_total_leaves_vector);
  }
}

void split_triangular_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                            std::vector<const Tile<Coord3D> *> &leaf_tiles,
                            const TileVertices<Coord3D> &vertices,
                            const tileidx_t prefix, const split_t splits,
                            const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector &&
         vertices.size() == 6);

  constexpr split_t branches = split_t(TILE_SPLITS::TRIANGULAR_PRISM_SPLITS);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;

  const std::span<const Coord3D, 3> face(vertices.data(), 3);
  const auto sorted_indices = sort_triangular_vertices(face);
  std::array<Coord3D, 4> bottom, top;
  for (std::size_t point = 0; point < 3; ++point) {
    bottom[point] = vertices[sorted_indices[point]];
    top[point] = vertices[3 + sorted_indices[point]];
  }
  bottom[3] = midpoint(bottom[0], bottom[1]);
  top[3] = midpoint(top[0], top[1]);

  constexpr std::array<std::array<std::size_t, 3>, 2> halves{
      {{2, 0, 3}, {2, 3, 1}}};
  emplace_sub_prisms(sub_tiles, TILE_SHAPE::TRIANGULAR_PRISM,
                     split_levels(bottom, top), halves);

#pragma omp taskloop num_tasks(strict : 4)                                     \
    mergeable final(rem_splits < 3) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_triangular_prism(sub_tile.sub_tiles_, leaf_tiles,
                             sub_tile.vertices_, child_prefix, rem_splits,
                             generate_total_leaves_vector);
  }
}

void split_hexagonal_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                           std::vector<const Tile<Coord3D> *> &leaf_tiles,
                           const TileVertices<Coord3D> &vertices,
                           const tileidx_t prefix, const split_t splits,
                           const bool generate_total_leaves_vector) {
  assert(0 < splits && sub_tiles.empty() && 0 <= prefix &&
         leaf_tiles.empty() != generate_total_leaves_vector &&
         vertices.size() == 12);

  constexpr split_t branches = split_t(TILE_SPLITS::HEXAGONAL_PRISM_SPLITS);
  sub_tiles.reserve(branches);
  const split_t rem_splits = splits - 1;

  // Face points: vertices 0-5 and the center 6 (the midpoint of opposite
  // vertices); the six sectors center, k, k + 1 as the 2D hexagon's
  std::array<Coord3D, 7> bottom, top;
  for (std::size_t vert = 0; vert < 6; ++vert) {
    bottom[vert] = vertices[vert];
    top[vert] = vertices[6 + vert];
  }
  bottom[6] = midpoint(bottom[0], bottom[3]);
  top[6] = midpoint(top[0], top[3]);

  constexpr std::array<std::array<std::size_t, 3>, 6> sectors{
      {{6, 0, 1}, {6, 1, 2}, {6, 2, 3}, {6, 3, 4}, {6, 4, 5}, {6, 5, 0}}};
  emplace_sub_prisms(sub_tiles, TILE_SHAPE::TRIANGULAR_PRISM,
                     split_levels(bottom, top), sectors);

#pragma omp taskloop num_tasks(strict : 6)                                     \
    mergeable final(rem_splits < 2) default(none)                              \
    shared(sub_tiles, leaf_tiles)                                              \
    firstprivate(prefix, rem_splits, generate_total_leaves_vector)
  for (split_t partition = 0; partition < branches; ++partition) {
    auto &sub_tile = sub_tiles[static_cast<std::size_t>(partition)];
    const tileidx_t child_prefix = prefix * branches + partition;

    if (prepare_sub_tile(sub_tile, leaf_tiles, child_prefix, rem_splits,
                         generate_total_leaves_vector))
      split_triangular_prism(sub_tile.sub_tiles_, leaf_tiles,
                             sub_tile.vertices_, child_prefix, rem_splits,
                             generate_total_leaves_vector);
  }
}

bool coord_in_tile_3D(const Coord3D &coord,
                      const CircumscribedRadius<Coord3D> &c_radius,
                      const TileVertices<Coord3D> &vertices,
                      const TileHelperVectors<Coord3D> &helper_vectors,
                      const TileHelperScalars<Coord3D> &helper_scalars,
                      const TILE_SHAPE shape) {
  if (!c_radius.coord_in_radius(coord).first)
    return false;

  switch (shape) {
  case TILE_SHAPE::BOX:
    assert(3 <= helper_vectors.size());
    assert(3 < helper_scalars.size() && 2 <= vertices.size());
    return algebraic_projection_comparison<false>(
        coord - vertices[1], helper_vectors[0], helper_vectors[1],
        helper_vectors[2], helper_scalars[0],
        stored_cell_tolerances<Coord3D>(helper_scalars));

  case TILE_SHAPE::TRIANGULAR_PRISM:
    assert(3 <= helper_vectors.size());
    assert(3 < helper_scalars.size() && 2 <= vertices.size());
    return algebraic_projection_comparison<false, true>(
        coord - vertices[1], helper_vectors[0], helper_vectors[1],
        helper_vectors[2], helper_scalars[0],
        stored_cell_tolerances<Coord3D>(helper_scalars));

  case TILE_SHAPE::HEXAGONAL_PRISM:
    assert(7 <= helper_vectors.size());
    assert(3 < helper_scalars.size() && 3 <= vertices.size());
    // Each cell uses the determinant of its own edges: with cell 0's, the
    // rounding of the short base edges moves the top and bottom faces of the
    // other cells by about height / side times the vertex rounding, past the
    // tolerance of tall prisms
    for (std::size_t vert = 0; vert < 3; ++vert) {
      const std::array<Coord3D, 3> cell_edges{helper_vectors[2 * vert],
                                              helper_vectors[2 * vert + 1],
                                              helper_vectors[6]};
      if (algebraic_projection_comparison<false>(
              coord - vertices[vert], cell_edges[0], cell_edges[1],
              cell_edges[2],
              cell_determinant<Coord3D>(
                  CellEdges<Coord3D>(cell_edges.data(), 3)),
              stored_cell_tolerances<Coord3D>(helper_scalars)))
        return true;
    }
    return false;

  default:
    assert(false && "Invalid tile shape");
    return false;
  }
}

std::vector<std::pair<nodeidx_t, Coord3D>> generate_coords_in_tile_3D(
    const nodeidx_t first_index, const nodeidx_t coord_count, AnyRNG &rng,
    const TileVertices<Coord3D> &vertices,
    const CircumscribedRadius<Coord3D> &c_radius, const TILE_SHAPE shape) {
  const PrismFrame frame = prism_frame(vertices);
  const TILE_SHAPE face_shape = face_shape_3D(shape);

  TileHelperVectors<Coord2D> face_vectors;
  TileHelperScalars<Coord2D> face_scalars;
  initialize_tile_helpers<Coord2D>(face_vectors, face_scalars, frame.face,
                                   face_shape);

  // The bottom face's center, half the height edge below the tile center
  const Coord3D face_center =
      c_radius.origin_ - frame.height_edge / 2 - frame.base;
  CircumscribedRadius<Coord2D> face_radius{
      .radius2_ = 0.,
      .origin_ = construct_coord_2D(vector_dot(face_center, frame.u),
                                    vector_dot(face_center, frame.v))};
  face_radius.set_radius2(max_distance2(frame.face, face_radius.origin_));

  const auto face_coords = generate_coords_in_tile<Coord2D>(
      first_index, coord_count, rng, frame.face, face_vectors, face_radius,
      face_shape);

  std::uniform_real_distribution<space_t> height_dist(0., 1.);
  std::vector<std::pair<nodeidx_t, Coord3D>> coords;
  coords.reserve(face_coords.size());
  for (const auto &[index, face_coord] : face_coords)
    coords.emplace_back(
        index, frame.base + frame.u * face_coord.x_ + frame.v * face_coord.y_ +
                   frame.height_edge * static_cast<space_t>(height_dist(rng)));
  return coords;
}

Coord3D project_point_to_prism_surface(const Coord3D &coord,
                                       const TileVertices<Coord3D> &vertices) {
  const PrismFrame frame = prism_frame(vertices);
  const space_t height = vector_norm(frame.height_edge);
  const Coord3D axis = frame.height_edge / height;
  const Coord3D displacement = coord - frame.base;
  const Coord2D point = construct_coord_2D(vector_dot(displacement, frame.u),
                                           vector_dot(displacement, frame.v));
  const bool in_face = point_in_convex_polygon(point, frame.face);
  const space_t z = vector_dot(displacement, axis);
  const bool in_slab = 0 <= z && z <= height;
  const Coord2D wall = project_point_to_polygon_perimeter(point, frame.face);
  const space_t distance_to_wall2 = distance2(point, wall);

  const bool face_and_slab = in_face && in_slab;
  const space_t cap_distance = fmin_inline(z, height - z);
  const bool close_to_wall_and_slab =
      std::islessequal(distance_to_wall2, cap_distance * cap_distance);
  const Coord2D surface_point =
      !in_face || (face_and_slab && close_to_wall_and_slab) ? wall : point;
  const space_t surface_z = face_and_slab && !close_to_wall_and_slab
                                ? z == cap_distance ? 0 : height
                                : std::clamp(z, space_t(0), height);

  return frame.base + frame.u * surface_point.x_ + frame.v * surface_point.y_ +
         axis * surface_z;
}

tileidx_t compute_leaves_count_3D(const split_t splits,
                                  const TILE_SHAPE shape) {
  switch (shape) {
  case TILE_SHAPE::BOX:
    return static_cast<tileidx_t>(
        std::pow(uint8_t(TILE_SPLITS::BOX_SPLITS), splits));

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return static_cast<tileidx_t>(
        std::pow(uint8_t(TILE_SPLITS::TRIANGULAR_PRISM_SPLITS), splits));

  case TILE_SHAPE::HEXAGONAL_PRISM:
    return static_cast<tileidx_t>(
        splits > 0 ? uint8_t(TILE_SPLITS::HEXAGONAL_PRISM_SPLITS) *
                         std::pow(uint8_t(TILE_SPLITS::TRIANGULAR_PRISM_SPLITS),
                                  splits - 1)
                   : 1);

  default:
    assert(false && "Invalid tile shape");
    return 1;
  }
}

std::vector<split_t> get_possible_sub_tile_branches_3D(const split_t splits,
                                                       const TILE_SHAPE shape) {
  if (splits == 0)
    return {};

  switch (shape) {
  case TILE_SHAPE::BOX:
    return std::vector<split_t>(splits, split_t(TILE_SPLITS::BOX_SPLITS));

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return std::vector<split_t>(splits,
                                split_t(TILE_SPLITS::TRIANGULAR_PRISM_SPLITS));

  case TILE_SHAPE::HEXAGONAL_PRISM: {
    std::vector<split_t> split_vec(
        splits, split_t(TILE_SPLITS::TRIANGULAR_PRISM_SPLITS));
    split_vec[0] = split_t(TILE_SPLITS::HEXAGONAL_PRISM_SPLITS);
    return split_vec;
  }

  default:
    assert(false && "Invalid tile shape");
    return {};
  }
}

split_t compute_minimal_splits_3D(const double expected_total_nodes,
                                  const double total_tiles,
                                  const double expected_nodes_per_leaf,
                                  const TILE_SHAPE shape) {
  switch (shape) {
  case TILE_SHAPE::BOX:
    return split_t(
        std::max(std::floor(std::log(expected_total_nodes /
                                     (expected_nodes_per_leaf * total_tiles)) /
                            std::log(8.)),
                 0.));

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return split_t(
        std::max(std::floor(std::log(expected_total_nodes /
                                     (expected_nodes_per_leaf * total_tiles)) /
                            std::log(4.)),
                 0.));

  case TILE_SHAPE::HEXAGONAL_PRISM:
    return split_t(std::max(
        std::floor(std::log(expected_total_nodes /
                            (12. * expected_nodes_per_leaf * total_tiles)) /
                       std::log(4.) +
                   1.),
        0.));

  default:
    assert(false && "Invalid tile shape");
    return 0;
  }
}

bool tiles_within_range_3D(const Tile<Coord3D> &a, const Tile<Coord3D> &b,
                           const Coord3D &offset, const space_t radius2) {
  return convex_sets_intersect(
      [&offset](const Coord3D &) { return offset; },
      [&a, &b](const Coord3D &u) {
        return b.support(u) - a.support(u.negative());
      },
      offset - (b.c_radius_.origin_ - a.c_radius_.origin_), std::sqrt(radius2));
}
} // namespace sapi
