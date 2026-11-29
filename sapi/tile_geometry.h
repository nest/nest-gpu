/*
 *  tile_geometry.h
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

#ifndef TILE_GEOMETRY_H
#define TILE_GEOMETRY_H

#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "enum_store.h"
#include "sapi_forward_declarations.h"
#include "tile2d_geometry.h"
#include "tile3d_geometry.h"

namespace sapi {
// The tile functions below run inside parallel regions (grid generation,
// splitting, node generation, insertion, slicing, mask overlap). Shapes come
// from checked registry keys and no 3D manager can be built, so their default
// branches and the 3D branches not implemented yet assert instead of throwing.
template <Coordinate CoordT>
inline void initialize_tile_vertices(
    TileVertices<CoordT> &vertices, CircumscribedRadius<CoordT> &c_radius,
    const std::vector<space_t> &side_lengths,
    const std::vector<angle_t> &angular_offsets, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_tile_vertices_2D(vertices, c_radius, side_lengths,
                                angular_offsets, shape);
  } else {
    initialize_tile_vertices_3D(vertices, c_radius, side_lengths,
                                angular_offsets, shape);
  }
}

template <Coordinate CoordT>
inline void initialize_tile_helpers(TileHelperVectors<CoordT> &helper_vectors,
                                    TileHelperScalars<CoordT> &helper_scalars,
                                    const TileVertices<CoordT> &vertices,
                                    const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (shape) {
    case TILE_SHAPE::RECTANGLE: {
      initialize_helpers_2D(helper_vectors, helper_scalars, vertices);

      break;
    }

    case TILE_SHAPE::TRIANGLE: {
      initialize_helpers_2D(helper_vectors, helper_scalars, vertices);

      break;
    }

    case TILE_SHAPE::HEXAGON: {
      initialize_hexagon_helpers(helper_vectors, helper_scalars, vertices);

      break;
    }

    default:
      assert(false && "Invalid tile shape");
    }
  } else {
    initialize_tile_helpers_3D(helper_vectors, helper_scalars, vertices, shape);
  }
}

// Shared body of the split taskloops of both dimensions: initializes the
// helpers of a sub-tile and, at the last split, assigns its leaf index and
// registers it. Returns whether the sub-tile has to be split further.
template <Coordinate CoordT>
inline bool prepare_sub_tile(Tile<CoordT> &sub_tile,
                             std::vector<const Tile<CoordT> *> &leaf_tiles,
                             const tileidx_t child_prefix,
                             const split_t rem_splits,
                             const bool generate_total_leaves_vector) {
  initialize_tile_helpers<CoordT>(sub_tile.helper_vectors_,
                                  sub_tile.helper_scalars_, sub_tile.vertices_,
                                  sub_tile.shape_);

  if (0 < rem_splits)
    return true;

  sub_tile.index_ = child_prefix;

  if (generate_total_leaves_vector) {
    const auto lt_it = leaf_tiles.begin() + sub_tile.index_;
    assert(lt_it != leaf_tiles.end() && *lt_it == nullptr);
    *lt_it = &sub_tile;
  }

  return false;
}

template <Coordinate CoordT>
inline void
split_tile(std::vector<Tile<CoordT>> &sub_tiles,
           std::vector<const Tile<CoordT> *> &leaf_tiles,
           const TileVertices<CoordT> &vertices,
           const CircumscribedRadius<CoordT> &c_radius, const split_t splits,
           const bool generate_total_leaves_vector, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (shape) {
    case TILE_SHAPE::RECTANGLE: {
      split_rectangle(sub_tiles, leaf_tiles, vertices, c_radius, 0, splits,
                      generate_total_leaves_vector);

      break;
    }

    case TILE_SHAPE::TRIANGLE: {
      split_triangle(sub_tiles, leaf_tiles, vertices, 0, splits,
                     generate_total_leaves_vector);

      break;
    }

    case TILE_SHAPE::HEXAGON: {
      split_hexagon(sub_tiles, leaf_tiles, vertices, c_radius, 0, splits,
                    generate_total_leaves_vector);

      break;
    }

    default:
      assert(false && "Invalid tile shape");
    }
  } else {
    switch (shape) {
    case TILE_SHAPE::BOX:
      split_box(sub_tiles, leaf_tiles, vertices, 0, splits,
                generate_total_leaves_vector);
      break;

    case TILE_SHAPE::TRIANGULAR_PRISM:
      split_triangular_prism(sub_tiles, leaf_tiles, vertices, 0, splits,
                             generate_total_leaves_vector);
      break;

    case TILE_SHAPE::HEXAGONAL_PRISM:
      split_hexagonal_prism(sub_tiles, leaf_tiles, vertices, 0, splits,
                            generate_total_leaves_vector);
      break;

    default:
      assert(false && "Invalid tile shape");
    }
  }
}

template <Coordinate CoordT>
inline bool coord_in_tile(const CoordT &coord,
                          const CircumscribedRadius<CoordT> &c_radius,
                          const TileVertices<CoordT> &vertices,
                          const TileHelperVectors<CoordT> &helper_vectors,
                          const TileHelperScalars<CoordT> &helper_scalars,
                          const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (shape) {
    case TILE_SHAPE::RECTANGLE:
      return coord_in_rectangle(coord, c_radius, vertices, helper_vectors,
                                helper_scalars);

    case TILE_SHAPE::TRIANGLE:
      return coord_in_triangle(coord, c_radius, vertices, helper_vectors,
                               helper_scalars);

    case TILE_SHAPE::HEXAGON:
      return coord_in_hexagon(coord, c_radius, vertices, helper_vectors,
                              helper_scalars);

    default:
      assert(false && "Invalid tile shape");
      return false;
    }
  } else {
    return coord_in_tile_3D(coord, c_radius, vertices, helper_vectors,
                            helper_scalars, shape);
  }
}

template <Coordinate CoordT>
inline std::vector<std::pair<nodeidx_t, CoordT>> generate_coords_in_tile(
    const nodeidx_t first_index, const nodeidx_t coord_count, AnyRNG &rng,
    const TileVertices<CoordT> &vertices,
    const TileHelperVectors<CoordT> &helper_vectors,
    const CircumscribedRadius<CoordT> &c_radius, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (shape) {
    case TILE_SHAPE::RECTANGLE:
      return generate_coords_in_rectangle(first_index, coord_count, rng,
                                          vertices, helper_vectors);

    case TILE_SHAPE::TRIANGLE:
      return generate_coords_in_triangle(first_index, coord_count, rng,
                                         vertices);

    case TILE_SHAPE::HEXAGON:
      return generate_coords_in_hexagon(first_index, coord_count, rng, vertices,
                                        c_radius);

    default:
      assert(false && "Invalid tile shape");
      return {};
    }
  } else {
    return generate_coords_in_tile_3D(first_index, coord_count, rng, vertices,
                                      c_radius, shape);
  }
}

template <Coordinate CoordT>
inline CoordT project_point_to_surface(const CoordT &coord,
                                       const TileVertices<CoordT> &vertices,
                                       const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (shape) {
    case TILE_SHAPE::RECTANGLE:
    case TILE_SHAPE::TRIANGLE:
    case TILE_SHAPE::HEXAGON:
      return project_point_to_polygon_perimeter(coord, vertices);

    default:
      assert(false && "Invalid tile shape");
      return coord;
    }
  } else {
    return project_point_to_prism_surface(coord, vertices);
  }
}

// Whether some displacement from the driver tile translated by the offset,
// A' = A + offset, to the pool tile B is within sqrt(radius2): their distance
// is within the radius, or they overlap. Called inside parallel regions: the
// unimplemented 3D branch asserts instead of throwing
template <Coordinate CoordT>
inline bool tiles_within_range(const Tile<CoordT> &a, const Tile<CoordT> &b,
                               const CoordT &offset, const space_t radius2) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return tiles_within_range_2D(a, b, offset, radius2);
  } else {
    assert(false && "3D implementation not available yet");
    return true;
  }
}

// Number of leaves of a tile of the given shape after splits splits
template <Coordinate CoordT>
inline tileidx_t compute_leaves_count(const split_t splits,
                                      const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return compute_leaves_count_2D(splits, shape);
  } else {
    return compute_leaves_count_3D(splits, shape);
  }
}

// Sub-tile fan-out of each of the splits splits
template <Coordinate CoordT>
inline std::vector<split_t>
get_possible_sub_tile_branches(const split_t splits, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return get_possible_sub_tile_branches_2D(splits, shape);
  } else {
    return get_possible_sub_tile_branches_3D(splits, shape);
  }
}

// Largest number of splits whose leaf count fits tileidx_t
template <Coordinate CoordT> split_t max_splits(const TILE_SHAPE shape) {
  const auto branches = get_possible_sub_tile_branches<CoordT>(
      std::numeric_limits<split_t>::max(), shape);

  // Leaf count after each split, in a wider type than tileidx_t
  int64_t leaves = 1;
  split_t splits = 0;
  for (const auto fan_out : branches) {
    leaves *= fan_out;
    if (std::numeric_limits<tileidx_t>::max() < leaves)
      break;
    ++splits;
  }

  return splits;
}

// Fewest splits so that leaves hold about expected_nodes_per_leaf nodes
template <Coordinate CoordT>
inline split_t compute_minimal_splits(const double expected_total_nodes,
                                      const double total_tiles,
                                      const double expected_nodes_per_leaf,
                                      const TILE_SHAPE shape) {
  if (expected_total_nodes < 1 || total_tiles < 1 ||
      expected_nodes_per_leaf < 1)
    throw std::invalid_argument("Invalid split parameters");

  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return compute_minimal_splits_2D(expected_total_nodes, total_tiles,
                                     expected_nodes_per_leaf, shape);
  } else {
    return compute_minimal_splits_3D(expected_total_nodes, total_tiles,
                                     expected_nodes_per_leaf, shape);
  }
}
} // namespace sapi

#endif
