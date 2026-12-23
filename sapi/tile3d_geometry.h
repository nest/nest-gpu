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

/**
 * @file tile3d_geometry.h
 * @brief Declarations of the 3D tile geometry: the right-prism shapes, their
 * construction, splitting, point test and sampling.
 *
 * This file is part of the dimension-aware layer of the tile code (see
 * `tile.h` for the dimension-agnostic `Tile` and `tile_geometry.h` for the
 * dispatchers that forward to this file). It holds everything specific to 3D
 * tiles; `tile2d_geometry.h` is its 2D counterpart. The driver and pool tiles
 * of the tile pair tests are defined in `spatial_communication.h`.
 *
 * 3D tiles are right prisms: the box, the triangular prism and the hexagonal
 * prism, whose faces are the 2D rectangle, triangle and hexagon. A tile
 * stores its vertices (`TileVertices<Coord3D>`): the bottom face,
 * counterclockwise seen from the top, followed by the top face in the same
 * order, so vertex `n + i` is vertex `i` moved by the height edge, with `n`
 * the number of face vertices. The side lengths of a shape are the face
 * lengths followed by the height (see validate_tile_parameters_3D). Tiles turn
 * clockwise with the rotation convention of `coordinate_geometry.h`
 * (`rotate_displacement`, `create_rotation_3D`); tile3d_geometry.cpp
 * places the vertices with it.
 *
 * Terms used by the functions below:
 * - **Face:** the bottom or top polygon of a prism, a 2D rectangle, triangle
 *   or hexagon.
 * - **Height edge:** the edge from a bottom vertex to the top vertex above it,
 *   vertex 0 to vertex `n`.
 * - **Sub-tile and leaf:** a split cuts a tile into sub-tiles, which are
 *   themselves tiles; the split tree ends in the leaves (see
 *   `tile_geometry.h`). A split level is one such cut.
 * - **Partition:** the position of a sub-tile among its siblings; a leaf index
 *   is the mixed-radix number of the partitions taken from the root, as in 2D
 *   (see get_possible_sub_tile_branches_3D).
 * - **Cell:** a parallelepiped (box) or triangular prism spanned from one
 *   vertex by three edge vectors, which the point test evaluates natively in
 *   3D with the cell determinant and its numerator tolerances (the helper
 *   scalars), without
 *   a transform into a tile frame. The hexagonal prism uses three
 *   rectangular prism cells. The edges are the helper vectors of the tile.
 * - **Face frame:** the 2D frame `PrismFrame` builds from a tile's vertices
 *   (bottom vertex 0 is the origin, u points toward bottom vertex 1 and
 *   `v = axis x u` with `axis` along the height edge), in which the face is
 *   counterclockwise. It is computed per call by the sampling and by
 *   project_point_to_prism_surface, not stored in the tile: storing it
 *   (as a tile extension, as its vectors only, or in spare helper slots) cost
 *   93 to 386 MB more resident memory on a 5x5x5 box grid at 3 splits and 4%
 *   to 27% more 3D grid construction time, and gained no connection time (the
 *   frame takes 0.00% of the 3D profile).
 *
 * Every switch over the tile shape has a default: the functions that receive
 * validated shapes assert there, validate_tile_parameters_3D throws.
 *
 * @ingroup tiles
 */

#include <array>
#include <utility>
#include <vector>

#include "coordinate_geometry.h"
#include "coordinates.h"
#include "enum_store.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief The three rotation angles of a 3D tile (alpha, beta, gamma).
 *
 * Real angles in degrees; the rotation is R = Rz(alpha) Ry(beta) Rx(gamma)
 * (see `create_rotation_3D`).
 *
 * @ingroup tiles
 */
using TileAngles3D = std::array<space_t, 3>;

/**
 * @brief Face lengths and height of a 3D tile.
 *
 * @ingroup tiles
 */
struct PrismDimensions {
  std::vector<space_t>
      face_lengths; /**< Face lengths as the 2D face shape takes them. */
  space_t height;   /**< Length of the height edge. */

  /** @cond */
  // The dimensions always come from the side lengths of a shape
  PrismDimensions() = delete;
  PrismDimensions(const PrismDimensions &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  PrismDimensions(PrismDimensions &&) noexcept = default;

  /** Destroys the dimensions. */
  ~PrismDimensions() noexcept = default;

  /**
   * @brief Takes the face lengths and the height.
   *
   * @param face_lengths face lengths as the 2D face shape takes them
   * @param height length of the height edge
   */
  PrismDimensions(std::vector<space_t> &&face_lengths,
                  const space_t height) noexcept
      : face_lengths(std::move(face_lengths)), height(height) {}

  /** @cond */
  PrismDimensions &operator=(const PrismDimensions &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  PrismDimensions &operator=(PrismDimensions &&) noexcept = default;
};

/**
 * @brief Checks the 3D tile parameters shared by tiles and grid functors.
 *
 * Accepts at most three angular offsets, then checks the number and the
 * values of the side lengths of the shape: the face lengths followed by the
 * height. One length is every edge, two are the face edges and the height:
 * - box: `{edge}`, `{face_edge, height}` or `{width, depth, height}`;
 * - triangular prism (the lengths are the legs of the right angle):
 *   `{leg}`, `{leg, height}` or `{first_leg, second_leg, height}`;
 * - hexagonal prism: `{side}` or `{side, height}`.
 *
 * Every length must be finite, positive and not almost zero, and the radius
 * of the tile (the distance from its center to its vertices) must not be
 * almost zero.
 *
 * @param shape tile shape, `BOX`, `TRIANGULAR_PRISM` or `HEXAGONAL_PRISM`
 * @param side_lengths side lengths, as described above
 * @param angular_offsets up to three angles in degrees, which must be finite
 * @return the angles, the missing ones 0, each reduced modulo 360 with
 * `std::fmod` (so in (-360, 360))
 * @throws std::invalid_argument for more than three or non-finite angular
 * offsets, a shape that is not a 3D shape, a wrong number of side lengths for
 * the shape, a non-finite, negative or almost zero side length, or an almost
 * zero tile radius.
 *
 * @ingroup tiles
 */
TileAngles3D
validate_tile_parameters_3D(const TILE_SHAPE shape,
                            const std::vector<space_t> &side_lengths,
                            const std::vector<space_t> &angular_offsets);

/**
 * @brief The 2D shape of the face of a 3D tile shape.
 *
 * @param shape validated 3D tile shape
 * @return `RECTANGLE` for the box, `TRIANGLE` for the triangular prism and
 * `HEXAGON` for the hexagonal prism; `NULL_TS` for any other shape, which
 * asserts first (the shape has been validated by
 * validate_tile_parameters_3D).
 *
 * @ingroup tiles
 */
TILE_SHAPE face_shape_3D(const TILE_SHAPE shape);

/**
 * @brief The face lengths and height of validated side lengths.
 *
 * One length is every edge; two are the face edges and the height; three
 * (box and triangular prism) are both face lengths and the height. The
 * hexagonal prism takes its side first and its height last.
 *
 * @param shape validated 3D tile shape
 * @param side_lengths side lengths accepted by validate_tile_parameters_3D
 * @return the face lengths and the height
 *
 * @ingroup tiles
 */
PrismDimensions prism_dimensions(const TILE_SHAPE shape,
                                 const std::vector<space_t> &side_lengths);

/**
 * @brief Computes the vertices and the circumscribed sphere of a 3D tile.
 *
 * The face is turned with `R = Rz(alpha) Ry(beta) Rx(gamma)` about the tile
 * center, clockwise like the 2D tiles for alpha alone (see
 * `rotate_displacement`): before the turn the bottom face sits at
 * `-height / 2` along the z axis and the top face at `+height / 2`. The
 * vertices follow the order described in the file comment. The squared radius
 * of the sphere is the largest squared distance from its center to the stored,
 * rounded vertices (`max_distance2`), never derived from the side lengths, so
 * every vertex passes the radius test of coord_in_tile_3D.
 *
 * @param[out] vertices receives the vertices; must be empty
 * @param[in,out] c_radius the sphere: its center `origin_` is the tile center
 * and is read; its squared radius is set
 * @param side_lengths side lengths validated by validate_tile_parameters_3D
 * @param angular_offsets up to three angles in degrees (alpha, beta, gamma),
 * missing ones 0
 * @param shape validated 3D tile shape
 *
 * @ingroup tiles
 */
void initialize_tile_vertices_3D(TileVertices<Coord3D> &vertices,
                                 CircumscribedRadius<Coord3D> &c_radius,
                                 const std::vector<space_t> &side_lengths,
                                 const std::vector<space_t> &angular_offsets,
                                 const TILE_SHAPE shape);

/**
 * @brief Computes the helper vectors and scalars of a 3D tile.
 *
 * The helpers are the cells of the point test (see the file comment):
 * - box and triangular prism: one cell spanned from bottom vertex 1 by the
 *   edges to bottom vertices 0 and 2 and by the height edge, so three helper
 *   vectors, and four helper scalars (the cell determinant and the
 *   tolerances of its three numerators);
 * - hexagonal prism: three rectangular prism cells (the face is a rectangle of
 *   sides `s` by `sqrt(3) s`, `s` the hexagon side) cornered at bottom
 *   vertices 0, 1 and 2, each with two face edges (the face edges of the 2D
 *   hexagon cells) and sharing the height edge, which is the last of the
 *   seven helper vectors. The cells are congruent, so they share their edge
 *   lengths; the tolerances are taken from the bottom corner farthest from
 *   the origin, which covers all three cells. With the determinant of the
 *   first cell these are the four scalars. The point test computes each
 *   cell's determinant from its own edges: the first cell's would move the
 *   top and bottom faces of the others by about height / side times the
 *   rounding of the vertices.
 *
 * @param[out] helper_vectors receives the helper vectors; must be empty
 * @param[out] helper_scalars receives the helper scalars; must be empty
 * @param vertices vertices of the tile
 * @param shape validated 3D tile shape
 *
 * @ingroup tiles
 */
void initialize_tile_helpers_3D(TileHelperVectors<Coord3D> &helper_vectors,
                                TileHelperScalars<Coord3D> &helper_scalars,
                                const TileVertices<Coord3D> &vertices,
                                const TILE_SHAPE shape);

/**
 * @brief Splits a box into its eight sub-boxes, recursively.
 *
 * Each split cuts the face as the 2D rectangle split does (quarters around the
 * face center) and halves the height. The sub-prism of face part `f` (the
 * quarters 0 to 3 in face order) and height half `z` (0 the lower, 1 the
 * upper) is partition `p = 2 f + z`: its index among the eight children in
 * `sub_tiles`, and the digit it adds to the leaf index (`prefix * 8 + p`).
 * Sub-prisms are built from midpoints of the 3D vertices, so the split does
 * not depend on the rotation of the tile. The face points of a level are
 * computed once, so the faces that two sibling sub-prisms share coincide bit
 * for bit. A face shared with a neighboring tile agrees only to rounding:
 * each tile's vertices come from its own origin.
 * The sphere of a sub-box is centered on the midpoint of a diagonal, and its
 * squared radius is the largest squared distance to the stored vertices. The
 * recursion runs as OpenMP tasks.
 *
 * @param[out] sub_tiles receives the sub-tiles; must be empty
 * @param[in,out] leaf_tiles when `generate_total_leaves_vector` is set, a
 * vector with one null slot per leaf of the root tile, in which each leaf
 * stores its address at its leaf index; otherwise it must be empty
 * @param vertices the eight vertices of the tile to split
 * @param prefix mixed-radix number of the partitions from the root to the tile
 * to split (0 for the root); child `p` gets `prefix * branches + p`, which is
 * the leaf index at the last split
 * @param splits number of split levels left, at least 1
 * @param generate_total_leaves_vector whether the leaves are registered in
 * `leaf_tiles`
 *
 * @see split_triangular_prism
 * @see split_hexagonal_prism
 * @ingroup tiles
 */
void split_box(std::vector<Tile<Coord3D>> &sub_tiles,
               std::vector<const Tile<Coord3D> *> &leaf_tiles,
               const TileVertices<Coord3D> &vertices, const tileidx_t prefix,
               const split_t splits, const bool generate_total_leaves_vector);

/**
 * @brief Splits a triangular prism into its four sub-prisms, recursively.
 *
 * The face is cut as the 2D triangle is (`sort_triangular_vertices`: the first
 * two sorted vertices are the split edge, cut at its midpoint, and the halves
 * keep the orientation), the top face follows the bottom vertices it lies
 * over, and the height is halved; the numbering, the bitwise-coincident faces
 * of sibling sub-prisms and the sphere (centered midway between the smallest
 * enclosing disks of the two faces) are as in split_box. This is also the split
 * of the sub-prisms of a hexagonal prism.
 *
 * @param[out] sub_tiles receives the sub-tiles; must be empty
 * @param[in,out] leaf_tiles as in split_box
 * @param vertices the six vertices of the tile to split
 * @param prefix partition prefix of the tile to split, as in split_box
 * @param splits number of split levels left, at least 1
 * @param generate_total_leaves_vector whether the leaves are registered in
 * `leaf_tiles`
 *
 * @see split_box
 * @ingroup tiles
 */
void split_triangular_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                            std::vector<const Tile<Coord3D> *> &leaf_tiles,
                            const TileVertices<Coord3D> &vertices,
                            const tileidx_t prefix, const split_t splits,
                            const bool generate_total_leaves_vector);

/**
 * @brief Splits a hexagonal prism into twelve triangular prisms, recursively.
 *
 * The first level cuts the face as the 2D hexagon is (six sectors, each
 * spanned by the face center and two consecutive vertices k and k + 1, the
 * center being the midpoint of opposite vertices) and halves the height, so
 * the twelve sub-tiles are triangular prisms; they then split with
 * split_triangular_prism. Numbering and shared faces are as in split_box.
 *
 * @param[out] sub_tiles receives the sub-tiles; must be empty
 * @param[in,out] leaf_tiles as in split_box
 * @param vertices the twelve vertices of the tile to split
 * @param prefix partition prefix of the tile to split, as in split_box
 * @param splits number of split levels left, at least 1
 * @param generate_total_leaves_vector whether the leaves are registered in
 * `leaf_tiles`
 *
 * @see split_box
 * @ingroup tiles
 */
void split_hexagonal_prism(std::vector<Tile<Coord3D>> &sub_tiles,
                           std::vector<const Tile<Coord3D> *> &leaf_tiles,
                           const TileVertices<Coord3D> &vertices,
                           const tileidx_t prefix, const split_t splits,
                           const bool generate_total_leaves_vector);

/**
 * @brief Whether a point lies in a 3D tile.
 *
 * After the sphere reject (`coord_in_radius`), each shape evaluates its cells
 * natively in 3D, without transforming the point into a tile frame:
 * - box: the Cramer test of the parallelepiped spanned from bottom vertex 1;
 * - triangular prism: the same with the `prism_comparison` mode of
 *   `algebraic_projection_comparison` (`s + t <= 1` and `u <= 1`);
 * - hexagonal prism: the point is in the tile if it is in one of the three
 *   rectangular prism cells.
 *
 * @param coord point to test
 * @param c_radius circumscribed sphere of the tile
 * @param vertices vertices of the tile
 * @param helper_vectors helper vectors of the tile
 * @param helper_scalars helper scalars of the tile
 * @param shape validated 3D tile shape
 * @return whether the point is in the tile (boundary included up to the
 * tolerances of the cell test)
 * @pre The helpers were computed by initialize_tile_helpers_3D from the same
 * vertices.
 *
 * @ingroup tiles
 */
bool coord_in_tile_3D(const Coord3D &coord,
                      const CircumscribedRadius<Coord3D> &c_radius,
                      const TileVertices<Coord3D> &vertices,
                      const TileHelperVectors<Coord3D> &helper_vectors,
                      const TileHelperScalars<Coord3D> &helper_scalars,
                      const TILE_SHAPE shape);

/**
 * @brief Draws uniformly distributed node positions in a 3D tile.
 *
 * The face frame of the tile is computed for the call. The unchanged 2D
 * sampler of the face shape draws the face points of every node in that frame
 * first; then one uniform height fraction per node follows, in node order.
 * The 2D random streams are untouched; the draw order belongs to the
 * reproducibility contract.
 *
 * @param first_index node index of the first generated node
 * @param coord_count number of nodes to generate
 * @param[in,out] rng random number generator
 * @param vertices vertices of the tile
 * @param c_radius circumscribed sphere of the tile
 * @param shape validated 3D tile shape
 * @return the node indexes, `first_index` and up, with their positions
 *
 * @ingroup tiles
 */
std::vector<std::pair<nodeidx_t, Coord3D>> generate_coords_in_tile_3D(
    const nodeidx_t first_index, const nodeidx_t coord_count, AnyRNG &rng,
    const TileVertices<Coord3D> &vertices,
    const CircumscribedRadius<Coord3D> &c_radius, const TILE_SHAPE shape);

/**
 * @brief Closest point of the surface of a prism tile to a point.
 *
 * Computed in the face frame. For a point outside the solid prism it is the
 * closest point of the solid: the face point (or its closest perimeter point
 * if the face point is outside the face) with the height clamped to the caps.
 * Inside, it is the nearest of the side wall and the two caps. The projection
 * is only meaningful for points outside the tile (adjacent grid tiles touch
 * only at their boundaries, so a tile center is never inside another tile); it
 * is exact for convex tiles, being the minimum over all edges of the face.
 *
 * @param coord point to project
 * @param vertices vertices of the prism
 * @return the closest surface point
 * @pre The point is finite (positions are checked before they get here). A
 * NaN coordinate fails the slab test and yields a NaN surface point, whereas
 * `point_in_convex_polygon` reports a NaN point as inside, so the two do not
 * treat NaN alike.
 *
 * @see project_point_to_polygon_perimeter
 * @ingroup tiles
 */
Coord3D project_point_to_prism_surface(const Coord3D &coord,
                                       const TileVertices<Coord3D> &vertices);

/**
 * @brief Number of leaves after the given number of splits.
 *
 * The box has 8^splits leaves and the triangular prism 4^splits; the
 * hexagonal prism has 12 * 4^(splits - 1) for at least one split and 1 for
 * none. The largest count that fits `tileidx_t` bounds the splits
 * (`max_splits` of `tile_geometry.h`).
 *
 * @param splits number of split levels
 * @param shape validated 3D tile shape
 * @return the leaf count
 *
 * @ingroup tiles
 */
tileidx_t compute_leaves_count_3D(const split_t splits, const TILE_SHAPE shape);

/**
 * @brief Branching factor of every split level, root first.
 *
 * The box splits into 8 sub-tiles per level and the triangular prism into 4;
 * the hexagonal prism into 12 at the first level, then 4 per level. A leaf
 * index is the mixed-radix number of the partitions with these radixes.
 *
 * @param splits number of split levels
 * @param shape validated 3D tile shape
 * @return one branching factor per level; empty for no splits
 *
 * @ingroup tiles
 */
std::vector<split_t> get_possible_sub_tile_branches_3D(const split_t splits,
                                                       const TILE_SHAPE shape);

/**
 * @brief Number of splits that gives about the expected nodes per leaf.
 *
 * The largest split count whose leaves still hold at least
 * `expected_nodes_per_leaf` nodes on average, floored at 0: the logarithm of
 * `expected_total_nodes / (expected_nodes_per_leaf * total_tiles)` to the base
 * of the branching factor (8 for the box, 4 for the triangular prism; for the
 * hexagonal prism the first level branches 12 times, so it is
 * `log_4(expected_total_nodes / (12 * expected_nodes_per_leaf * total_tiles))
 * + 1`). The floor has no guard against rounding: where the ratio is an exact
 * power, the logarithm can round below the integer and give one split fewer.
 * That changes the number of leaves, and with it the split of the work and the
 * order of the random draws, but not which node pairs the masks admit.
 *
 * @param expected_total_nodes expected number of nodes in all tiles
 * @param total_tiles number of root tiles
 * @param expected_nodes_per_leaf wanted average nodes per leaf
 * @param shape validated 3D tile shape
 * @return the number of splits
 *
 * @ingroup tiles
 */
split_t compute_minimal_splits_3D(const double expected_total_nodes,
                                  const double total_tiles,
                                  const double expected_nodes_per_leaf,
                                  const TILE_SHAPE shape);

/**
 * @brief 3D implementation of `tiles_within_range`.
 *
 * A GJK query (`convex_sets_intersect`) of the point `offset` against the
 * displacements B - A, whose support is `b.support(u) - a.support(-u)`, with
 * the radius as the margin. It is a one-sided filter: false is certain up to
 * rounding, true may be conservative (uncertain cases report true). The
 * starting direction is `offset` minus the difference of the tile disk centers
 * (`c_radius_.origin_`). The
 * 2D test measures the polygon distance instead.
 *
 * @param a first tile
 * @param b second tile
 * @param offset displacement added to the first tile (the driver tile): the
 * test is for the tile A + offset against the second (the pool tile)
 * @param radius2 squared range (the margin is its square root)
 * @return false if the tiles are certainly farther apart than the range, true
 * otherwise
 * @pre `0 <= radius2`
 *
 * @see convex_sets_intersect
 * @ingroup tiles
 */
bool tiles_within_range_3D(const Tile<Coord3D> &a, const Tile<Coord3D> &b,
                           const Coord3D &offset, const space_t radius2);
} // namespace sapi

#endif
