/*
 *  tile2d_geometry.h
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

#ifndef TILE2D_GEOMETRY_H
#define TILE2D_GEOMETRY_H

/**
 * @file tile2d_geometry.h
 * @brief Declarations of the 2D tile geometry: vertices, helpers, splitting,
 * point test, sampling and tile-to-tile distance test of the rectangle, the
 * triangle and the hexagon.
 *
 * This file and `tile2d_geometry.cpp` are the 2D part of the dimension-aware
 * layer of the tile geometry: all 2D-specific logic lives here, and the
 * dimension-agnostic dispatchers of `tile_geometry.h` forward to these
 * functions (the 3D counterparts are in `tile3d_geometry.*`). The terms tile,
 * leaf, sub-tile, split level, partition, prefix, helper vectors and helper
 * scalars are defined in `tile_geometry.h`, the driver and pool tiles in
 * `spatial_communication.h`.
 *
 * Terms used in this file:
 * - A cell is the region spanned at one vertex by the two edge vectors that
 *   leave it: a parallelogram, or its half (a triangle) in the simplex form.
 *   A rectangle is one cell, a triangle is one cell in the simplex form and a
 *   hexagon is the union of three cells. The point test of a cell is
 *   `algebraic_projection_comparison` (see `coordinate_geometry.h`).
 * - The tiles of a grid are counterclockwise convex polygons, and the 2D tile
 *   trees keep that orientation. A tile is turned clockwise by its angular
 *   offset (degrees, exact at multiples of 90).
 * - The vertices of a rectangle are the corners `(+x, +y)`, `(-x, +y)`,
 *   `(-x, -y)`, `(+x, -y)` of half its width and height around its center
 *   (before rotation); a triangle uses the first three of them, so its right
 *   angle is at vertex 1; a hexagon has vertex k at 60 k degrees at the
 *   distance of its side length from its center.
 * - The circumscribed disk of every tile is the maximum distance from its
 *   center over the stored, rounded vertices (`max_distance2`), never derived
 *   from a parent tile, a side length or a single vertex. The geometry halves
 *   exactly but the stored vertices do not: they are midpoints of rounded
 *   parent vertices (one more rounding per level, and the root's rotation
 *   already rounded them), so their absolute error stays at a few ulps of the
 *   coordinates, while a derived radius halves exactly at every level. The
 *   radius test of `coord_in_tile` is relative to the disk, so for small tiles
 *   far from the origin a derived disk can miss a vertex, and root tiles have
 *   no fallback: positions on root corners of hexagon grids were lost. With
 *   the disk computed from the rounded vertices, every vertex passes the
 *   radius test by construction (the stored `radius_` is derived from the
 *   stored square). The tile filters were never at risk: their margin is
 *   absolute and far larger.
 *
 * @ingroup tiles
 */

#include <stdexcept>
#include <vector>

#include "coordinate_geometry.h"
#include "coordinates.h"
#include "enum_store.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Validates the 2D parameters shared by tiles and grid functors.
 *
 * It checks that there is at most one angular offset, all offsets are finite,
 * and the number and the values of the side lengths of the shape: the same
 * conditions the tile vertices are built under (see `initialize_vertices_2D`
 * and `initialize_hexagon_vertices`). A rectangle or triangle takes 1 or 2
 * side lengths (width and optionally height; one value means a square), a
 * hexagon exactly 1. Each side length must be finite, positive and its square
 * not almost zero, and the circumscribed radius of a rectangle or triangle
 * (half its diagonal) must not be almost zero.
 *
 * The switch on the shape is the validation, so its `default` throws and does
 * not assert; the call is made before the parallel regions with data every
 * rank holds, so all ranks throw alike.
 *
 * @param shape tile shape
 * @param side_lengths side lengths of the shape
 * @param angular_offsets angular offsets in degrees, at most one
 * @return the angular offset reduced to `(-360, 360)` (`fmod` is exact, so
 *         large angles keep their rotation), 0 when none is given
 * @throws std::invalid_argument if the offsets, the shape, the number or the
 *         values of the side lengths, or the radius are invalid.
 *
 * @ingroup tiles
 */
space_t
validate_tile_parameters_2D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<space_t> &angular_offsets);

/**
 * @brief Builds the vertices of a rectangle or triangle and sets its disk.
 *
 * The vertices are the corners of the rectangle around `c_radius.origin_`
 * (4 of them, or the first 3 for a triangle, see the file description),
 * turned clockwise by the angular offset. The disk is computed over the
 * rounded vertices (see the file description); a triangle's disk is centered
 * at the center of its rectangle and covers its 3 vertices.
 *
 * @param[out] vertices vertices of the tile, empty on entry
 * @param[in,out] c_radius disk with `origin_` set (the center of the
 *        rectangle); the radius is computed and set here
 * @param side_lengths width, and optionally height (equal to the width when
 *        omitted)
 * @param angular_offset clockwise angle in degrees
 * @param triangular_vertices whether to build the triangle (3 vertices)
 *        instead of the rectangle (4)
 * @pre The side lengths were validated by `validate_tile_parameters_2D`
 *      (asserted for the values).
 *
 * @ingroup tiles
 */
void initialize_vertices_2D(TileVertices<Coord2D> &vertices,
                            CircumscribedRadius<Coord2D> &c_radius,
                            const std::vector<space_t> &side_lengths,
                            const space_t angular_offset,
                            const bool triangular_vertices);

/**
 * @brief Builds the vertices of a regular hexagon and sets its disk.
 *
 * Vertex k is at `60 k - angular_offset` degrees at the distance of the side
 * length from `c_radius.origin_`, so the hexagon is turned clockwise like the
 * other tiles and the grids (`rotate_displacement`). The disk is computed over
 * the rounded vertices (see the file description), which the rounding can put
 * beyond the side length.
 *
 * @param[out] vertices vertices of the tile, empty on entry
 * @param[in,out] c_radius disk with `origin_` set; the radius is set
 * @param side_length side length, which is also the circumscribed radius
 * @param angular_offset clockwise angle in degrees
 * @pre The side length was validated by `validate_tile_parameters_2D`
 *      (asserted).
 *
 * @ingroup tiles
 */
void initialize_hexagon_vertices(TileVertices<Coord2D> &vertices,
                                 CircumscribedRadius<Coord2D> &c_radius,
                                 const space_t side_length,
                                 const space_t angular_offset);

/**
 * @brief Builds the helpers of a rectangle or triangle.
 *
 * They are tested as the cell spanned at vertex 1 by the edges to vertices 0
 * and 2: the helper vectors are `vertices[0] - vertices[1]` and
 * `vertices[2] - vertices[1]`, the helper scalars the determinant and the
 * two numerator tolerances of that cell. A rectangle's vertex 3 is implied
 * (vertex 0 + vertex 2 - vertex 1): the point test never reads it, and the
 * stored vertex 3, which `Tile::support` and the projections use, differs from
 * it only by rounding, far below the filter margins.
 *
 * @param[out] helper_vectors the two edge vectors, empty on entry
 * @param[out] helper_scalars determinant and numerator tolerances, empty on
 *        entry
 * @param vertices 3 or 4 vertices of the tile
 * @pre The vertices are not flat (the determinant is nonzero) (asserted).
 *
 * @ingroup tiles
 */
void initialize_helpers_2D(TileHelperVectors<Coord2D> &helper_vectors,
                           TileHelperScalars<Coord2D> &helper_scalars,
                           const TileVertices<Coord2D> &vertices);

/**
 * @brief Builds the helpers of a regular hexagon.
 *
 * The hexagon is tested as three cells, each the rectangle spanned by two
 * opposite edges of the hexagon (for vertex `vix` in 0, 1 and 2: the edge to
 * vertex `vix + 1` and the vector to vertex `vix + 4`), so the helper vectors
 * are six: the two sides of each cell in order. The cells are congruent, so
 * they share their determinant and their edge lengths; the tolerances also
 * grow with the corner's distance from the origin, which differs per cell,
 * so they are taken from the corner farthest from the origin and cover all
 * three. The helper scalars are the determinant and the two tolerances.
 * Sharing the first cell's determinant adds its rounding to that of each
 * cell, so a coarse bound needs a factor of about 64 u (`u = 2^-53`), above
 * the 32 u of `CELL_TOLERANCE_REL_TOL<2>`, while exact boundary points of
 * 500,000 hexagons (center up to 10^6, side down to 10^-6) needed at most
 * about 5 u.
 *
 * Hexagon tiles are regular (built from one side length): the tile radius is
 * the side and the sector disks of `split_hexagon` have a squared radius of
 * about the squared side divided by 3. An irregular hexagon would need its
 * own cells and disks.
 *
 * @param[out] helper_vectors the six edge vectors, empty on entry
 * @param[out] helper_scalars determinant and numerator tolerances, empty on
 *        entry
 * @param vertices the 6 vertices of the tile
 * @pre The vertices are not flat (the determinant is nonzero) (asserted).
 *
 * @ingroup tiles
 */
void initialize_hexagon_helpers(TileHelperVectors<Coord2D> &helper_vectors,
                                TileHelperScalars<Coord2D> &helper_scalars,
                                const TileVertices<Coord2D> &vertices);

/**
 * @brief Splits a rectangle into 4 quarters and recurses to the requested
 * depth.
 *
 * Partition `p` is the quarter at vertex `p`, with the vertices (vertex `p`,
 * midpoint of edge `p`, center, midpoint of edge `p - 1`), so each quarter
 * keeps the orientation of the rectangle. The leaf indices are the
 * mixed-radix number of the partitions taken from the root, most significant
 * first, with each split's fan-out as its radix (see
 * `get_possible_sub_tile_branches`); `prefix` carries the digits above this
 * split. Each quarter's disk is centered at the midpoint of the parent's
 * center and the vertex and is computed over its rounded vertices (see the file
 * description). The sub-tiles are built with `prepare_sub_tile` and split
 * further in an OpenMP taskloop.
 *
 * @param[out] sub_tiles the quarters, empty on entry
 * @param[in,out] leaf_tiles flat list of the leaves; empty on entry exactly
 *        when `generate_total_leaves_vector` is false
 * @param vertices the 4 vertices of the rectangle
 * @param c_radius circumscribed disk of the rectangle (its origin is the
 *        center)
 * @param prefix leaf index digits above this split
 * @param splits number of splits left, at least 1
 * @param generate_total_leaves_vector whether the flat list of leaves is
 *        built
 * @pre `0 < splits`, `sub_tiles` empty, `0 <= prefix`, `leaf_tiles` empty
 *      exactly when `generate_total_leaves_vector` is false, and at least 4
 *      vertices (asserted).
 * @see split_tile
 *
 * @ingroup tiles
 */
void split_rectangle(std::vector<Tile<Coord2D>> &sub_tiles,
                     std::vector<const Tile<Coord2D> *> &leaf_tiles,
                     const TileVertices<Coord2D> &vertices,
                     const CircumscribedRadius<Coord2D> &c_radius,
                     const tileidx_t prefix, const split_t splits,
                     const bool generate_total_leaves_vector);

/**
 * @brief Splits a triangle into 2 halves and recurses to the requested depth.
 *
 * The split edge AB is the hypotenuse of a right triangle, the base of an
 * isosceles one (shorter than the legs when the apex angle is below 60
 * degrees) and any edge of an equilateral one (A, B, C come from
 * `sort_triangular_vertices`). The tile trees stay in a closed family: the
 * right triangle of angle alpha from a rectangle and its two isosceles halves,
 * and the equilateral, 30-60-90 and 120-degree isosceles triangles of hexagon
 * trees. The midpoint D of AB is a vertex of both halves, which have equal
 * areas. ABC is a cyclic rotation of the tile's vertices, so it keeps their
 * orientation, and so do its halves A, D, C and D, B, C. Partition 0 is the
 * half (C, A, D) and partition 1 the half (C, D, B): both are listed from C,
 * so every half keeps its parent's orientation and, since root triangles and
 * hexagon sectors are counterclockwise, every triangle tile is
 * counterclockwise (listing both as C, D, A and C, D, B would alternate the
 * orientation at every split). Each half gets its smallest enclosing disk,
 * whose center lies on the half: halves of non-square rectangles and of
 * hexagon sectors are obtuse at every other level, and their circumcenters
 * lie outside them. Leaf numbering as in `split_rectangle`.
 *
 * @param[out] sub_tiles the two halves, empty on entry
 * @param[in,out] leaf_tiles flat list of the leaves; empty on entry exactly
 *        when `generate_total_leaves_vector` is false
 * @param vertices the 3 vertices of the triangle
 * @param prefix leaf index digits above this split
 * @param splits number of splits left, at least 1
 * @param generate_total_leaves_vector whether the flat list of leaves is
 *        built
 * @pre `0 < splits`, `sub_tiles` empty, `0 <= prefix`, `leaf_tiles` empty
 *      exactly when `generate_total_leaves_vector` is false, at least 3
 *      vertices (asserted), and every edge has a positive length.
 * @see split_tile
 *
 * @ingroup tiles
 */
void split_triangle(std::vector<Tile<Coord2D>> &sub_tiles,
                    std::vector<const Tile<Coord2D> *> &leaf_tiles,
                    const TileVertices<Coord2D> &vertices,
                    const tileidx_t prefix, const split_t splits,
                    const bool generate_total_leaves_vector);

/**
 * @brief Splits a hexagon into its 6 triangular sectors and recurses to the
 * requested depth.
 *
 * Partition `p` is the sector (center, vertex `p`, vertex `p + 1`), a
 * counterclockwise triangle, and the deeper levels are split with
 * `split_triangle`. Each sector's disk is centered at the centroid of the
 * sector and is computed over its rounded vertices. Leaf
 * numbering as in `split_rectangle`; the first level has fan-out 6 and the
 * deeper levels 2.
 *
 * @param[out] sub_tiles the sectors, empty on entry
 * @param[in,out] leaf_tiles flat list of the leaves; empty on entry exactly
 *        when `generate_total_leaves_vector` is false
 * @param vertices the 6 vertices of the hexagon
 * @param c_radius circumscribed disk of the hexagon (its origin is the
 *        center)
 * @param prefix leaf index digits above this split
 * @param splits number of splits left, at least 1
 * @param generate_total_leaves_vector whether the flat list of leaves is
 *        built
 * @pre `0 < splits`, `sub_tiles` empty, `0 <= prefix`, `leaf_tiles` empty
 *      exactly when `generate_total_leaves_vector` is false, and at least 6
 *      vertices (asserted).
 * @see split_tile
 *
 * @ingroup tiles
 */
void split_hexagon(std::vector<Tile<Coord2D>> &sub_tiles,
                   std::vector<const Tile<Coord2D> *> &leaf_tiles,
                   const TileVertices<Coord2D> &vertices,
                   const CircumscribedRadius<Coord2D> &c_radius,
                   const tileidx_t prefix, const split_t splits,
                   const bool generate_total_leaves_vector);

/**
 * @brief Whether a point lies in a rectangle.
 *
 * It starts with the radius test of the circumscribed disk, then does the
 * cell test (`algebraic_projection_comparison` in its parallelogram form) of
 * the cell spanned at vertex 1, closed within the tolerance.
 *
 * @param coord point to test
 * @param c_radius circumscribed disk
 * @param vertices vertices of the rectangle
 * @param helper_vectors helper vectors from `initialize_helpers_2D`
 * @param helper_scalars helper scalars from `initialize_helpers_2D`
 * @return whether the point is in the rectangle
 * @pre The vectors and scalars have their sizes (asserted).
 *
 * @ingroup tiles
 */
bool coord_in_rectangle(const Coord2D &coord,
                        const CircumscribedRadius<Coord2D> &c_radius,
                        const TileVertices<Coord2D> &vertices,
                        const TileHelperVectors<Coord2D> &helper_vectors,
                        const TileHelperScalars<Coord2D> &helper_scalars);

/**
 * @brief Whether a point lies in a triangle.
 *
 * Like `coord_in_rectangle`, but with the simplex form of the cell test: the
 * half of the cell spanned at vertex 1.
 *
 * @param coord point to test
 * @param c_radius circumscribed disk
 * @param vertices vertices of the triangle
 * @param helper_vectors helper vectors from `initialize_helpers_2D`
 * @param helper_scalars helper scalars from `initialize_helpers_2D`
 * @return whether the point is in the triangle
 * @pre The vectors and scalars have their sizes (asserted).
 *
 * @ingroup tiles
 */
bool coord_in_triangle(const Coord2D &coord,
                       const CircumscribedRadius<Coord2D> &c_radius,
                       const TileVertices<Coord2D> &vertices,
                       const TileHelperVectors<Coord2D> &helper_vectors,
                       const TileHelperScalars<Coord2D> &helper_scalars);

/**
 * @brief Whether a point lies in a hexagon.
 *
 * It starts with the radius test of the circumscribed disk, then tests the
 * three cells of the hexagon in turn (parallelogram form) and stops at the
 * first that holds the point.
 *
 * @param coord point to test
 * @param c_radius circumscribed disk
 * @param vertices vertices of the hexagon
 * @param helper_vectors helper vectors from `initialize_hexagon_helpers`
 * @param helper_scalars helper scalars from `initialize_hexagon_helpers`
 * @return whether the point is in the hexagon
 * @pre The vectors and scalars have their sizes (asserted).
 *
 * @ingroup tiles
 */
bool coord_in_hexagon(const Coord2D &coord,
                      const CircumscribedRadius<Coord2D> &c_radius,
                      const TileVertices<Coord2D> &vertices,
                      const TileHelperVectors<Coord2D> &helper_vectors,
                      const TileHelperScalars<Coord2D> &helper_scalars);

/**
 * @brief Draws uniformly distributed points in a rectangle.
 *
 * Each point takes two uniform draws `m0` and `m1` from `[0, 1)` and is
 * `vertices[1] + m0 * helper_vectors[0] + m1 * helper_vectors[1]`.
 *
 * @param first_index index of the first point
 * @param coord_count number of points, at least 1
 * @param[in,out] rng random number engine
 * @param vertices vertices of the rectangle
 * @param helper_vectors helper vectors from `initialize_helpers_2D`
 * @return the points with the indexes `first_index + k`, in drawing order
 * @pre The sizes and counts are asserted.
 *
 * @ingroup tiles
 */
std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_rectangle(const nodeidx_t first_index,
                             const nodeidx_t coord_count, AnyRNG &rng,
                             const TileVertices<Coord2D> &vertices,
                             const TileHelperVectors<Coord2D> &helper_vectors);

/**
 * @brief Draws uniformly distributed points in a triangle.
 *
 * Each point takes two uniform draws, which `triangle_sample_weights` turns
 * into the barycentric weights of the three vertices.
 *
 * @param first_index index of the first point
 * @param coord_count number of points, at least 1
 * @param[in,out] rng random number engine
 * @param vertices vertices of the triangle
 * @return the points with the indexes `first_index + k`, in drawing order
 * @pre The sizes and counts are asserted.
 *
 * @ingroup tiles
 */
std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_triangle(const nodeidx_t first_index,
                            const nodeidx_t coord_count, AnyRNG &rng,
                            const TileVertices<Coord2D> &vertices);

/**
 * @brief Draws uniformly distributed points in a hexagon.
 *
 * Each point takes two uniform real draws, turned into barycentric weights as
 * in `generate_coords_in_triangle`, and then one uniform sector in `[0, 5]`:
 * the point is the weighted sum of the center and the two vertices of that
 * sector. The sectors have equal areas, so the points are uniform in the
 * hexagon.
 *
 * `vertidx_t` is `uint8_t`, which `std::uniform_int_distribution` does not
 * accept: the sector distribution is declared over `uniform_int_type_t<
 * vertidx_t>`, which maps the 8-bit integer to `unsigned short`, and the draw
 * is cast back to `vertidx_t`.
 *
 * @param first_index index of the first point
 * @param coord_count number of points, at least 1
 * @param[in,out] rng random number engine
 * @param vertices vertices of the hexagon
 * @param c_radius circumscribed disk, whose origin is the center
 * @return the points with the indexes `first_index + k`, in drawing order
 * @pre The sizes and counts are asserted.
 *
 * @ingroup tiles
 */
std::vector<std::pair<nodeidx_t, Coord2D>>
generate_coords_in_hexagon(const nodeidx_t first_index,
                           const nodeidx_t coord_count, AnyRNG &rng,
                           const TileVertices<Coord2D> &vertices,
                           const CircumscribedRadius<Coord2D> &c_radius);

/**
 * @brief Builds the vertices of a 2D tile of the given shape.
 *
 * Takes the single angular offset (0 when none is given) and forwards to
 * `initialize_vertices_2D` or `initialize_hexagon_vertices`. It runs per tile
 * inside grid generation tasks, so it only asserts: the parameters were
 * validated once, before the region, by `validate_tile_parameters_2D`. An
 * invalid shape asserts (`assert(false && "Invalid tile shape")`).
 *
 * @param[out] vertices vertices of the tile, empty on entry
 * @param[in,out] c_radius disk with `origin_` set; the radius is set
 * @param side_lengths side lengths of the shape
 * @param angular_offsets angular offsets in degrees, at most one
 * @param shape tile shape, `RECTANGLE`, `TRIANGLE` or `HEXAGON`
 * @see initialize_tile_vertices
 *
 * @ingroup tiles
 */
void initialize_tile_vertices_2D(TileVertices<Coord2D> &vertices,
                                 CircumscribedRadius<Coord2D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets,
                                 const TILE_SHAPE shape);

/**
 * @brief Number of leaves of a 2D tile after a number of splits.
 *
 * `4^splits` for a rectangle, `2^splits` for a triangle and, for a hexagon,
 * `6 * 2^(splits - 1)` (1 for no split). An invalid shape asserts.
 *
 * @param splits number of splits
 * @param shape tile shape
 * @return the leaf count
 * @see compute_leaves_count
 *
 * @ingroup tiles
 */
tileidx_t compute_leaves_count_2D(const split_t splits, const TILE_SHAPE shape);

/**
 * @brief Fan-out of each split level of a 2D tile.
 *
 * Every level has the fan-out of the shape (`TILE_SPLITS`), except the first
 * level of a hexagon, which has 6. An invalid shape asserts and returns an
 * empty vector.
 *
 * @param splits number of splits
 * @param shape tile shape
 * @return one fan-out per level, outermost first; empty for 0 splits
 * @see get_possible_sub_tile_branches
 *
 * @ingroup tiles
 */
std::vector<split_t> get_possible_sub_tile_branches_2D(const split_t splits,
                                                       const TILE_SHAPE shape);

/**
 * @brief Number of splits of a 2D tile whose leaves hold about the expected
 * number of nodes.
 *
 * With the ratio `r = expected_total_nodes / (expected_nodes_per_leaf *
 * total_tiles)` the result is `floor(log_4(r))` for a rectangle,
 * `floor(log_2(r))` for a triangle and `floor(log_2(r / 6) + 1)` for a
 * hexagon, never below 0. An invalid shape asserts and returns 0. The floor
 * has no guard against rounding: where the ratio is an exact power, the
 * logarithm can round below the integer and give one split fewer. That
 * changes the number of leaves, and with it the split of the work and the
 * order of the random draws, but not which node pairs the masks admit.
 *
 * @param expected_total_nodes expected number of nodes
 * @param total_tiles number of tiles of the grid
 * @param expected_nodes_per_leaf wanted number of nodes per leaf
 * @param shape tile shape
 * @return the number of splits
 * @pre The arguments are at least 1 (checked by `compute_minimal_splits`).
 * @see compute_minimal_splits
 *
 * @ingroup tiles
 */
split_t compute_minimal_splits_2D(const double expected_total_nodes,
                                  const double total_tiles,
                                  const double expected_nodes_per_leaf,
                                  const TILE_SHAPE shape);

/**
 * @brief 2D implementation of `tiles_within_range`.
 *
 * It is the stage after the circumscribed-circle check of
 * `Mask::tiles_within_mask_range`: `A' = A + offset` and `B` are within the
 * radius of each other if and only if the offset lies in the Minkowski
 * difference `B - A` (they overlap) or within the radius of its perimeter.
 * This is exact for every pair of convex polygons.
 *
 * @param a driver tile
 * @param b pool tile
 * @param offset translation of the driver tile
 * @param radius2 squared radius
 * @return whether the tiles are within the radius of each other
 * @see tiles_within_range
 *
 * @ingroup tiles
 */
bool tiles_within_range_2D(const Tile<Coord2D> &a, const Tile<Coord2D> &b,
                           const Coord2D &offset, const space_t radius2);
} // namespace sapi

#endif
