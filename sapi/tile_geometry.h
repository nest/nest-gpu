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

/**
 * @file tile_geometry.h
 * @brief Dimension-agnostic interface of the tile geometry: the tile queries
 * dispatched to the 2D and 3D implementations.
 *
 * This is the dimension-agnostic layer of the tile geometry. Its functions
 * are templates over `CoordT`. The dispatching functions only forward: on the
 * dimension (`if constexpr` on `CoordT`) to the files `tile2d_geometry.*` and
 * `tile3d_geometry.*`, and on the shape (`switch` on `TILE_SHAPE`) to the
 * function of that shape. All dimension-specific logic lives in those files,
 * the dimension-aware layer, and `Tile` (`tile.h`) calls only the functions of
 * this file. The queries build the vertices and helpers of a tile,
 * splitting it, testing and sampling points, projecting a point to the
 * surface, a distance test between two tiles and the leaf and split counts.
 * The few shared helpers (`prepare_sub_tile`, `max_splits` and
 * `compute_minimal_splits`) hold dimension-independent logic.
 *
 * The tile functions run inside parallel regions (grid generation, splitting,
 * node generation, insertion, slicing, mask overlap). Shapes come from checked
 * registry keys and the parameters are validated before the regions, so a
 * `default` branch (a shape that is not valid for the dimension) asserts
 * instead of throwing. The functions that validate
 * user input throw `std::invalid_argument` before any region
 * (`compute_minimal_splits` here, `validate_tile_parameters_2D` and
 * `validate_tile_parameters_3D` in the dimension-aware files).
 *
 * Terms used in this file and in `tile2d_geometry.*` and `tile3d_geometry.*`:
 * - A tile is a convex polygon (2D) or right prism (3D) with its vertices in
 *   counterclockwise order, its circumscribed disk or ball (`c_radius`: the
 *   origin and the squared radius, which holds every vertex) and its helpers.
 * - The helper vectors and helper scalars are precomputed from the vertices
 *   for the point test: the edge vectors of the cells that cover the tile (a
 *   cell is defined in `tile2d_geometry.h` and `tile3d_geometry.h`; one cell
 *   for a rectangle, triangle, box or triangular prism, three for a hexagon or
 *   hexagonal prism) and the determinant and the numerator tolerances shared
 *   by the cells (the hexagonal prism's point test computes the determinant
 *   of each cell; see `algebraic_projection_comparison` in
 *   `coordinate_geometry.h`).
 * - A root tile is a tile of the grid. A split replaces a tile by its
 *   sub-tiles, which partition it. Splitting a tile several times builds a
 *   tree: each sub-tile is split again until the requested number of splits,
 *   the split level, is reached. The leaves are the sub-tiles of the last level
 *   (the tile itself when it is not split); they partition the tile, and they
 *   are the units that hold nodes.
 * - The partition of a sub-tile is its position among its siblings, from 0 up
 *   to the fan-out of the split, the number of sub-tiles of one cut
 *   (`TILE_SPLITS`). The index of a leaf is the
 *   mixed-radix number of the partitions taken from the root, most
 *   significant first, with the fan-out of each level as its radix. The prefix
 *   of a split is the leaf index digits above it. The fan-out of each level of
 *   a shape is given by `get_possible_sub_tile_branches`.
 * - The driver and pool tiles named by the distance test between two tiles
 *   are defined in `spatial_communication.h`.
 *
 * @ingroup tiles
 */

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
/**
 * @brief Builds the vertices and the circumscribed disk of a tile of the
 * given shape.
 *
 * Forwards to `initialize_tile_vertices_2D` or `initialize_tile_vertices_3D`.
 * The center of the tile is `c_radius.origin_`, which the caller sets before
 * the call; the function appends the vertices (counterclockwise, rotated
 * clockwise by the angular offset) and sets the squared radius over them.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[out] vertices vertices of the tile, empty on entry
 * @param[in,out] c_radius circumscribed disk or ball, with `origin_` set; the
 *        radius is set
 * @param side_lengths side lengths of the shape, already validated
 * @param angular_offsets angular offsets of the shape in degrees, already
 *        validated
 * @param shape tile shape
 * @pre The parameters were validated before the parallel region
 *      (`validate_tile_parameters_2D`, `validate_tile_parameters_3D`);
 *      `shape` is valid for the dimension (asserted in the dimension-aware
 *      layer).
 * @see initialize_tile_vertices_2D
 * @see initialize_tile_vertices_3D
 *
 * @ingroup tiles
 */
template <Coordinate CoordT>
inline void initialize_tile_vertices(
    TileVertices<CoordT> &vertices, CircumscribedRadius<CoordT> &c_radius,
    const std::vector<space_t> &side_lengths,
    const std::vector<space_t> &angular_offsets, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    initialize_tile_vertices_2D(vertices, c_radius, side_lengths,
                                angular_offsets, shape);
  } else {
    initialize_tile_vertices_3D(vertices, c_radius, side_lengths,
                                angular_offsets, shape);
  }
}

/**
 * @brief Builds the helper vectors and scalars that `coord_in_tile` uses.
 *
 * In 2D a rectangle and a triangle use `initialize_helpers_2D` (one cell) and
 * a hexagon `initialize_hexagon_helpers` (three cells); 3D forwards to
 * `initialize_tile_helpers_3D`.
 *
 * Unlike a mask's edges, a tile's stored vertices are rounded, by up to
 * `3.6 u (|corner| + L)` in a sampling of 200,000 boxes (`u = 2^-53`; a
 * measured value, not a derived one). Added to the rounding that
 * `cell_tolerances` derives for exactly stored cells, this raises the factor
 * `CELL_TOLERANCE_REL_TOL` must reach to about 13 u for triangle cells, 21 u
 * for rectangle cells and 61 u for 3D cells, below the 32 u and 128 u used.
 * The cells of a hexagon and of a hexagonal prism are covered at
 * `initialize_hexagon_helpers` and `initialize_tile_helpers_3D`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[out] helper_vectors edge vectors of the cells, empty on entry
 * @param[out] helper_scalars determinant and numerator tolerances of the cells,
 *        empty on entry
 * @param vertices vertices of the tile
 * @param shape tile shape
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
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

/**
 * @brief Prepares one sub-tile in the split taskloops of both dimensions.
 *
 * It initializes the helpers of the sub-tile and, at the last split, assigns
 * its leaf index and registers it in the flat list of leaves.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] sub_tile sub-tile to prepare; its vertices are set on entry,
 *        its helpers are initialized and, when `rem_splits` is 0, its leaf
 *        index is set
 * @param[in,out] leaf_tiles flat list of the leaves, indexed by leaf index;
 *        the entry of the sub-tile is set at the last split when
 *        `generate_total_leaves_vector` is true
 * @param child_prefix leaf index digits up to and including this sub-tile
 * @param rem_splits splits still to do below this sub-tile
 * @param generate_total_leaves_vector whether the flat list of leaves is
 *        built
 * @return whether the sub-tile has to be split further (`0 < rem_splits`)
 * @pre When the list is built, the entry of the leaf index is in range and
 *      still empty (asserted).
 *
 * @ingroup tiles
 */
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

/**
 * @brief Splits a tile into its sub-tile tree.
 *
 * Forwards to the split function of the shape (`split_rectangle`,
 * `split_triangle`, `split_hexagon`, `split_box`, `split_triangular_prism`,
 * `split_hexagonal_prism`) with prefix 0. Each of them builds the sub-tiles,
 * which partition the tile, and recurses until `splits` levels exist. The
 * numbering of the sub-tiles is described at those functions.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[out] sub_tiles sub-tiles of the first level, empty on entry
 * @param[in,out] leaf_tiles flat list of the leaves, indexed by leaf index;
 *        empty on entry when `generate_total_leaves_vector` is false,
 *        otherwise presized to the leaf count with null entries, which the
 *        leaves fill
 * @param vertices vertices of the tile
 * @param c_radius circumscribed disk of the tile (center of the rectangle and
 *        hexagon splits; unused by the others)
 * @param splits number of splits, at least 1
 * @param generate_total_leaves_vector whether the flat list of leaves is
 *        built
 * @param shape tile shape
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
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

/**
 * @brief Whether a point lies in a tile.
 *
 * The test starts with the circumscribed disk and then does the cell test of
 * the shape, closed within a tolerance, so a point on the boundary is in
 * (see `coord_in_rectangle`, `coord_in_triangle`, `coord_in_hexagon` and
 * `coord_in_tile_3D`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord point to test
 * @param c_radius circumscribed disk or ball of the tile
 * @param vertices vertices of the tile
 * @param helper_vectors helper vectors of the tile
 * @param helper_scalars helper scalars of the tile
 * @param shape tile shape
 * @return whether the point is in the tile
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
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

/**
 * @brief Draws uniformly distributed points in a tile.
 *
 * Forwards to the sampler of the shape (`generate_coords_in_rectangle`,
 * `generate_coords_in_triangle`, `generate_coords_in_hexagon`,
 * `generate_coords_in_tile_3D`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param first_index index of the first point
 * @param coord_count number of points to draw
 * @param[in,out] rng random number engine
 * @param vertices vertices of the tile
 * @param helper_vectors helper vectors of the tile (2D rectangle)
 * @param c_radius circumscribed disk or ball of the tile (2D hexagon and 3D)
 * @param shape tile shape
 * @return the points with their indexes `first_index`, `first_index + 1`,
 *         ..., in drawing order
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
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

/**
 * @brief Projects a point to the surface of a tile: the perimeter in 2D, the
 * surface of the prism in 3D.
 *
 * In 2D this is `project_point_to_polygon_perimeter` for every shape, the
 * minimum over all edges, which is exact for convex tiles; 3D forwards to
 * `project_point_to_prism_surface`. The projection is only meaningful for a
 * point outside the tile. Adjacent grid tiles share at most a perimeter, so a
 * tile center is never inside another tile.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param coord point to project
 * @param vertices vertices of the tile
 * @param shape tile shape
 * @return the closest point of the tile surface
 * @pre `shape` is valid for the dimension (asserted).
 * @see Tile::project_point_to_surface
 *
 * @ingroup tiles
 */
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

/**
 * @brief Whether the driver tile, translated by an offset, is within a radius
 * of the pool tile.
 *
 * With the translated driver tile `A' = A + offset` and the pool tile `B`,
 * some displacement from `A'` to `B` is within `sqrt(radius2)`: their distance
 * is within the radius, or they overlap. Forwards to `tiles_within_range_2D`
 * or `tiles_within_range_3D`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param a driver tile
 * @param b pool tile
 * @param offset translation of the driver tile
 * @param radius2 squared radius
 * @return whether the tiles are within the radius of each other
 *
 * @ingroup tiles
 */
template <Coordinate CoordT>
inline bool tiles_within_range(const Tile<CoordT> &a, const Tile<CoordT> &b,
                               const CoordT &offset, const space_t radius2) {
  if constexpr (std::is_same_v<CoordT, Coord2D>)
    return tiles_within_range_2D(a, b, offset, radius2);
  else
    return tiles_within_range_3D(a, b, offset, radius2);
}

/**
 * @brief Number of leaves of a tile of the given shape after a number of
 * splits.
 *
 * Forwards to `compute_leaves_count_2D` or `compute_leaves_count_3D`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param splits number of splits
 * @param shape tile shape
 * @return the leaf count
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
template <Coordinate CoordT>
inline tileidx_t compute_leaves_count(const split_t splits,
                                      const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return compute_leaves_count_2D(splits, shape);
  } else {
    return compute_leaves_count_3D(splits, shape);
  }
}

/**
 * @brief Fan-out (number of sub-tiles) of each split level of a tile.
 *
 * Forwards to `get_possible_sub_tile_branches_2D` or
 * `get_possible_sub_tile_branches_3D`. The fan-outs are the radixes of the
 * leaf index (see the file description).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param splits number of splits
 * @param shape tile shape
 * @return one fan-out per split level, outermost first; empty for 0 splits
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
template <Coordinate CoordT>
inline std::vector<split_t>
get_possible_sub_tile_branches(const split_t splits, const TILE_SHAPE shape) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    return get_possible_sub_tile_branches_2D(splits, shape);
  } else {
    return get_possible_sub_tile_branches_3D(splits, shape);
  }
}

/**
 * @brief Largest number of splits whose leaf count fits `tileidx_t`.
 *
 * It multiplies the fan-outs of the levels until the product exceeds the
 * range of `tileidx_t`. The 3D splits halve the height at each level, so a
 * box has 8 children per level (8^s leaves) and a triangular prism 4; a
 * hexagonal prism has 12 triangular prisms at the first level and then 4 per
 * level (12 * 4^(s - 1) leaves). The limits are therefore 10, 15 and 14 for
 * the box, the triangular prism and the hexagonal prism (15, 30 and 29 for the
 * rectangle, triangle and hexagon). Leaves grow as 8^s for boxes, so tests cap
 * the splits.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param shape tile shape
 * @return the largest number of splits
 * @pre `shape` is valid for the dimension (asserted).
 * @see get_possible_sub_tile_branches
 *
 * @ingroup tiles
 */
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

/**
 * @brief Number of splits that makes the leaves hold about the expected
 * number of nodes per leaf.
 *
 * Forwards to `compute_minimal_splits_2D` or `compute_minimal_splits_3D`
 * after validating the inputs.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param expected_total_nodes expected number of nodes in all the tiles
 * @param total_tiles number of tiles of the grid
 * @param expected_nodes_per_leaf wanted number of nodes per leaf
 * @param shape tile shape
 * @return the number of splits, rounded down, whose leaves hold at least
 *         `expected_nodes_per_leaf` nodes on average (the leaf count is
 *         `total_tiles` times the leaves per tile); 0 when the first split
 *         would already leave the leaves with fewer than
 *         `expected_nodes_per_leaf` nodes on average (this includes the case
 *         where even unsplit tiles hold fewer)
 * @throws std::invalid_argument if `expected_total_nodes`, `total_tiles` or
 *         `expected_nodes_per_leaf` is below 1.
 * @pre `shape` is valid for the dimension (asserted).
 *
 * @ingroup tiles
 */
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
