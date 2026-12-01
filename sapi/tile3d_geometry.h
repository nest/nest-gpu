/*
 *  tile3d_geometry.h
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

#ifndef TILE3D_GEOMETRY_H
#define TILE3D_GEOMETRY_H

#include <array>
#include <utility>
#include <vector>

#include "coordinate_geometry.h"
#include "coordinates.h"
#include "enum_store.h"
#include "sapi_forward_declarations.h"

// 3D tiles are right prisms: the box, the triangular prism and the hexagonal
// prism, whose faces are the 2D rectangle, triangle and hexagon. Their
// vertices are the bottom face, counterclockwise seen from the top, followed
// by the top face in the same order: vertex n + i is vertex i moved by the
// height edge, n the number of face vertices.
namespace sapi {
// The three rotation angles of a 3D tile (alpha, beta, gamma)
using TileAngles3D = std::array<space_t, 3>;

// Face lengths (as the 2D face shape takes them) and height of a 3D tile
struct PrismDimensions {
  std::vector<space_t> face_lengths;
  space_t height;
};

// Checks the 3D tile parameters shared by tiles and grid functors: at most
// three angular offsets, then the number and the values of the side lengths
// of the shape (the face lengths followed by the height; one length is every
// edge, two are the face edges and the height: box {a}, {a, h} or {w, d, h};
// triangular prism (legs of the right angle) {a}, {a, h} or {a, b, h};
// hexagonal prism {a} or {a, h}).
// Returns the angles, the missing ones 0, each reduced modulo 360.
TileAngles3D
validate_tile_parameters_3D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<space_t> &angular_offsets);

// The 2D shape of the face of a 3D tile shape
TILE_SHAPE face_shape_3D(const TILE_SHAPE shape);

// The face lengths and height of validated side lengths (one length: every
// edge; two: the face edges and the height)
PrismDimensions prism_dimensions(const TILE_SHAPE shape,
                                 const std::vector<space_t> &side_lengths);

void initialize_tile_vertices_3D(TileVertices<Coord3D> &vertices,
                                 CircumscribedRadius<Coord3D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets,
                                 const TILE_SHAPE shape);

void initialize_tile_helpers_3D(TileHelperVectors<Coord3D> &helper_vectors,
                                TileHelperScalars<Coord3D> &helper_scalars,
                                const TileVertices<Coord3D> &vertices,
                                const TILE_SHAPE shape);

// Each split cuts the face as the 2D split does and halves the height: the
// sub-prism of face part f and height half z (0 the lower) is partition
// 2 f + z. Sub-prisms are built from midpoints of the 3D vertices.
void split_box(std::vector<Tile<Coord3D>> &sub_tiles,
               std::vector<const Tile<Coord3D> *> &leaf_tiles,
               const TileVertices<Coord3D> &vertices, const tileidx_t prefix,
               const split_t splits, const bool generate_total_leaves_vector);

void split_triangular_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                            std::vector<const Tile<Coord3D> *> &leaf_tiles,
                            const TileVertices<Coord3D> &vertices,
                            const tileidx_t prefix, const split_t splits,
                            const bool generate_total_leaves_vector);

void split_hexagonal_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                           std::vector<const Tile<Coord3D> *> &leaf_tiles,
                           const TileVertices<Coord3D> &vertices,
                           const tileidx_t prefix, const split_t splits,
                           const bool generate_total_leaves_vector);

bool coord_in_tile_3D(const Coord3D &coord,
                      const CircumscribedRadius<Coord3D> &c_radius,
                      const TileVertices<Coord3D> &vertices,
                      const TileHelperVectors<Coord3D> &helper_vectors,
                      const TileHelperScalars<Coord3D> &helper_scalars,
                      const TILE_SHAPE shape);

std::vector<std::pair<nodeidx_t, Coord3D>> generate_coords_in_tile_3D(
    const nodeidx_t first_index, const nodeidx_t coord_count, AnyRNG &rng,
    const TileVertices<Coord3D> &vertices,
    const CircumscribedRadius<Coord3D> &c_radius, const TILE_SHAPE shape);

Coord3D project_point_to_prism_surface(const Coord3D &coord,
                                       const TileVertices<Coord3D> &vertices);

tileidx_t compute_leaves_count_3D(const split_t splits, const TILE_SHAPE shape);

std::vector<split_t> get_possible_sub_tile_branches_3D(const split_t splits,
                                                       const TILE_SHAPE shape);

split_t compute_minimal_splits_3D(const double expected_total_nodes,
                                  const double total_tiles,
                                  const double expected_nodes_per_leaf,
                                  const TILE_SHAPE shape);

bool tiles_within_range_3D(const Tile<Coord3D> &a, const Tile<Coord3D> &b,
                           const Coord3D &offset, const space_t radius2);
} // namespace sapi

#endif
