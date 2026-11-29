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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "coordinate_geometry.h"
#include "tile.h"
#include "tile3d_geometry.h"
#include "tile_geometry.h"
#include "type_erasure_helpers.h"

namespace sapi {
// The inline tile storage holds the largest 3D shape: the hexagonal prism,
// with 12 vertices and 7 helper vectors (the face edges of 3 cells and their
// shared height edge); every 3D shape has 2 helper scalars (cell determinant
// and tolerance)
static_assert(12 <= MAX_TILE_VERTICES<3> && 7 <= MAX_TILE_HELPER_VECTORS<3> &&
              2 <= MAX_TILE_HELPER_SCALARS<3>);

namespace {
// Face lengths (as the 2D face shape takes them) and height of a 3D tile
struct PrismDimensions {
  std::vector<space_t> face_lengths;
  space_t height;
};

// Face of a 3D tile in a frame built from its vertices: bottom vertex 0 is the
// origin, u points to bottom vertex 1, v = axis x u with the axis along the
// height edge, so the face is counterclockwise in (u, v). The frame follows
// the vertices, so the face coordinates do not depend on how the tile is
// turned (up to rounding), and every sub-tile gets its own frame.
struct PrismFrame {
  Coord3D base;
  Coord3D u;
  Coord3D v;
  Coord3D height_edge;
  TileVertices<Coord2D> face;
};

// Validated lengths, see validate_tile_parameters_3D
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

// Half width and half depth of the rectangle or triangle face, the depth
// defaulting to the width
std::pair<space_t, space_t> half_face_extents(const PrismDimensions &dims) {
  const space_t half_width = dims.face_lengths[0] / 2;
  return {half_width,
          1 < dims.face_lengths.size() ? dims.face_lengths[1] / 2 : half_width};
}

// Squared distance from the center of a prism to its vertices
space_t prism_radius2(const TILE_SHAPE shape, const PrismDimensions &dims) {
  const space_t half_height = dims.height / 2;
  if (shape == TILE_SHAPE::HEXAGONAL_PRISM)
    return dims.face_lengths[0] * dims.face_lengths[0] +
           half_height * half_height;

  const auto [half_width, half_depth] = half_face_extents(dims);
  return half_width * half_width + half_depth * half_depth +
         half_height * half_height;
}

// Face vertices around the face center, before the tile is turned: the 2D
// rectangle and triangle corners (+w, +d), (-w, +d), (-w, -d), (+w, -d) and
// the hexagon vertices at 60 k degrees, counterclockwise
TileVertices<Coord2D> local_face(const TILE_SHAPE shape,
                                 const PrismDimensions &dims) {
  TileVertices<Coord2D> face;
  if (shape == TILE_SHAPE::HEXAGONAL_PRISM) {
    for (angle_t angle_ix = 0; angle_ix < 6; ++angle_ix)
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

PrismFrame prism_frame(const TileVertices<Coord3D> &vertices) {
  const std::size_t face_count = vertices.size() / 2;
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

TileAngles3D
validate_tile_parameters_3D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<angle_t> &angular_offsets) {
  if (3 < angular_offsets.size())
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
    angles[axis] = static_cast<angle_t>(angular_offsets[axis] % 360);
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

// The face turned with R = Rz(alpha) Ry(beta) Rx(gamma) about the tile center
// (clockwise like the 2D tiles for alpha alone, see rotate_displacement), the
// bottom face at -height / 2 along the turned z axis and the top face at
// +height / 2
void initialize_tile_vertices_3D(TileVertices<Coord3D> &vertices,
                                 CircumscribedRadius<Coord3D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<angle_t> &angular_offsets,
                                 const TILE_SHAPE shape) {
  assert(vertices.empty() && angular_offsets.size() <= 3);
  const PrismDimensions dims = prism_dimensions(shape, side_lengths);
  const TileVertices<Coord2D> face = local_face(shape, dims);

  TileAngles3D angles{};
  std::ranges::copy(angular_offsets, angles.begin());
  const Rotation3D rotation =
      create_rotation_3D(angles[0], angles[1], angles[2]);

  for (const space_t height : {-dims.height / 2, dims.height / 2})
    for (const auto &face_vertex : face)
      vertices.push_back(
          c_radius.origin_ +
          rotate_displacement(
              construct_coord_3D(face_vertex.x_, face_vertex.y_, height),
              rotation));

  c_radius.radius2_ = max_distance2(vertices, c_radius.origin_);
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
    // The cell (box) or prism spanned from bottom vertex 1 by the edges to
    // bottom vertices 0 and 2 and by the height edge
    assert(face_count == 4 || face_count == 3);
    helper_vectors = {vertices[0] - vertices[1], vertices[2] - vertices[1],
                      vertices[face_count + 1] - vertices[1]};
    const CellEdges<Coord3D> edges(helper_vectors.data(), 3);
    helper_scalars = {cell_determinant<Coord3D>(edges),
                      cell_tolerance<Coord3D>(edges, vertices[1])};
    break;
  }

  case TILE_SHAPE::HEXAGONAL_PRISM: {
    // Three rhombic prism cells, cornered at bottom vertices 0, 1 and 2 with
    // the face edges of the 2D hexagon cells, sharing the height edge (the last
    // helper vector). The cells are congruent, so they share the determinant
    // and the tolerance of the first.
    assert(face_count == 6);
    for (std::size_t vert = 0; vert < 3; ++vert) {
      helper_vectors.push_back(vertices[vert + 1] - vertices[vert]);
      helper_vectors.push_back(vertices[(vert + 4) % 6] - vertices[vert]);
    }
    helper_vectors.push_back(vertices[6] - vertices[0]);
    const std::array<Coord3D, 3> first_cell{
        helper_vectors[0], helper_vectors[1], helper_vectors[6]};
    const CellEdges<Coord3D> edges(first_cell.data(), 3);
    helper_scalars = {cell_determinant<Coord3D>(edges),
                      cell_tolerance<Coord3D>(edges, vertices[0])};
    break;
  }

  default:
    assert(false && "Invalid tile shape");
  }

  assert(helper_scalars.empty() || helper_scalars[0] != 0);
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
    return algebraic_projection_comparison<false>(
        coord - vertices[1], helper_vectors[0], helper_vectors[1],
        helper_vectors[2], helper_scalars[0], helper_scalars[1]);

  case TILE_SHAPE::TRIANGULAR_PRISM:
    return algebraic_projection_comparison<false, true>(
        coord - vertices[1], helper_vectors[0], helper_vectors[1],
        helper_vectors[2], helper_scalars[0], helper_scalars[1]);

  case TILE_SHAPE::HEXAGONAL_PRISM:
    for (std::size_t vert = 0; vert < 3; ++vert)
      if (algebraic_projection_comparison<false>(
              coord - vertices[vert], helper_vectors[2 * vert],
              helper_vectors[2 * vert + 1], helper_vectors[6],
              helper_scalars[0], helper_scalars[1]))
        return true;
    return false;

  default:
    assert(false && "Invalid tile shape");
    return false;
  }
}

// The 2D sampler of the face shape draws the face points of every node (in the
// face frame, see PrismFrame), then one uniform height fraction per node
// follows, in node order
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
  face_radius.radius2_ = max_distance2(frame.face, face_radius.origin_);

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

// Closest point of the prism's surface, in the face frame: outside the solid
// prism it is the closest point of the solid (the face point, or its closest
// perimeter point, with the height clamped to the caps); inside, the nearest of
// the side wall and the two caps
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
  const space_t cap_distance = std::fmin(z, height - z);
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
    throw std::invalid_argument("Invalid tile shape");
  }
}
} // namespace sapi
