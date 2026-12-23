/*
 *  tile.h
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

#ifndef TILE_H
#define TILE_H

/**
 * @defgroup tiles Tiles
 * @brief The `Tile` struct and its split tree, the 2D and 3D tile geometry
 * layers, tile positions and the tile grid with its edge-wrap images.
 *
 * A grid of tiles partitions the space of a spatial layer. Each tile is split
 * into sub-tiles down to the leaves that hold the nodes, and the grid keeps
 * for each tile its position, its neighbors and its edge-wrap images.
 */

/**
 * @file tile.h
 * @brief The `Tile` struct: one convex tile of a grid, its split tree and its
 * geometric queries.
 *
 * The terms tile, root tile, split, split level, fan-out, partition, leaf and
 * leaf index are defined in `tile_geometry.h`; the leaf index is stored in
 * `Tile::index_`. An unsplit tile that is asked for its leaves is its own only
 * leaf.
 *
 * `Tile` belongs to the dimension-agnostic layer of the geometry code: it
 * defines the members that the geometric operations need in both 2D and 3D and
 * forwards each query to the free functions of `tile_geometry.h`, which
 * dispatch to the dimension-aware files `tile2d_geometry.*` and
 * `tile3d_geometry.*`.
 *
 * @ingroup tiles
 */

#include <cassert>
#include <deque>
#include <utility>

#include "coordinate_geometry.h"
#include "sapi_forward_declarations.h"
#include "tile_geometry.h"

namespace sapi {
/**
 * @brief A convex tile (2D polygon or 3D right prism) with its split tree.
 *
 * A tile stores its shape, the vertices, the circumscribed disk or ball and the
 * precomputed helper data of its point test, and owns the sub-tiles produced by
 * `split`. 3D tiles are right prisms: `BOX`, `TRIANGULAR_PRISM` and
 * `HEXAGONAL_PRISM` are the 2D rectangle, triangle and hexagon extruded along a
 * height edge. The geometric queries forward to `tile_geometry.h`.
 *
 * A tile owns its sub-tiles and is move-only. `sub_tiles_` is the tree
 * (each sub-tile owns its own children) and `leaf_tiles_` points into it. The
 * prism face frame (an orthonormal frame of the bottom face) is not stored: it
 * is computed from the vertices on every call that needs it (sampling and
 * `project_point_to_surface`). The vertices and helper data live in
 * fixed-capacity inline storage, so a tile needs no heap allocation for them.
 * The measured sizes are 328 B for `Tile<Coord2D>` and 608 B for
 * `Tile<Coord3D>` (`sizeof`), where the 3D capacities (12 vertices,
 * 7 helper vectors, 4 helper scalars) are set by the hexagonal prism.
 *
 * Tiles are not synchronized. A tile shared between threads, such as the
 * tile of a `TilePosition`, is split under that position's `tile_lock_`.
 *
 * The move constructor and the move assignment are written by hand: a new
 * member must be added to both.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup tiles
 */
template <Coordinate CoordT> struct Tile {
  TILE_SHAPE shape_ = TILE_SHAPE::NULL_TS; /**< Shape; `NULL_TS` if unset. */

  /**
   * Leaf index of the tile after `split`: the mixed-radix number of the
   * partitions from the root tile. -1 for a root tile that was not split yet
   * and for sub-tiles above the leaves; 0 for an unsplit tile after `split`
   * with zero splits.
   */
  tileidx_t index_ = -1;

  /**
   * Circumscribed disk (2D) or ball (3D) of the tile.
   *
   * Its squared radius is `max_distance2` over the stored, rounded `vertices_`
   * and never derived from a parent tile, a side length or a single vertex, so
   * every vertex passes the radius test that `coord_in_tile` starts with: the
   * geometry halves exactly at every split level but the stored vertices do
   * not, and a derived radius can miss a rounded vertex by a few ulps, which
   * the tolerance of the test does not cover for small tiles far from the
   * origin (root tiles have no fallback). The constructors then widen it once
   * over the rounding of the stored vertices with the tile's distance from
   * the origin (`CircumscribedRadius::widen_over_vertex_rounding`), so a node
   * on an exact vertex of a far tile passes too. Nonzero radii are set through
   * `CircumscribedRadius::set_radius2` or `construct_circumscribed_radius`,
   * which also keep `radius_`.
   */
  CircumscribedRadius<CoordT> c_radius_;

  /**
   * Vertices of the convex tile in counterclockwise perimeter order. Root tiles
   * are built counterclockwise (a clockwise turn is a rotation, which keeps the
   * orientation) and every split keeps its parent's orientation, so all tiles
   * of a tree go around the same way. 3D tiles list the bottom face first,
   * counterclockwise seen from the top, then the top face in the same order, so
   * vertex `n + i` is vertex `i` moved by the height edge (`n` is the number of
   * face vertices).
   */
  TileVertices<CoordT> vertices_;

  /** Precomputed vectors of the point test and of the sampling, per shape. */
  TileHelperVectors<CoordT> helper_vectors_;

  /** Precomputed scalars of the point test, per shape. */
  TileHelperScalars<CoordT> helper_scalars_;

  /** Sub-tiles of the first split level, in partition order; empty if unsplit.
   */
  std::vector<Tile> sub_tiles_;

  /**
   * Leaves of the tree indexed by leaf index, pointing into `sub_tiles_`;
   * filled by `split` only when asked for, and `{this}` for an unsplit tile.
   * Empty otherwise.
   */
  std::vector<const Tile *> leaf_tiles_;

  /** Creates an empty tile: shape `NULL_TS`, index -1 and no vertices. */
  Tile() noexcept = default;

  /** @cond */
  Tile(const Tile &) = delete;
  /** @endcond */

  /**
   * @brief Move constructor; takes the contents of another tile.
   *
   * An unsplit tile may list itself as its only leaf (`split(0, true)`), so
   * that self-pointer is retargeted to the new tile. Pointers of `leaf_tiles_`
   * into `sub_tiles_` stay valid, since the sub-tile storage is moved.
   *
   * @param t tile to take the contents from
   */
  Tile(Tile &&) noexcept;

  /** Destroys the tile and its sub-tiles. */
  ~Tile() noexcept = default;

  /**
   * @brief Builds a root tile of a shape around an origin.
   *
   * The vertices, the circumscribed disk or ball and the helper data are
   * initialized by `initialize_tile_vertices` and `initialize_tile_helpers`;
   * the index is -1 and the tile is unsplit.
   *
   * @param shape tile shape (2D or 3D shape, matching `CoordT`)
   * @param origin center of the circumscribed disk or ball, which the vertices
   * are laid out around
   * @param side_lengths side lengths of the shape (see
   * `validate_tile_parameters_2D` and `validate_tile_parameters_3D` for the
   * accepted counts and values)
   * @param angular_offsets rotation angles in degrees, turned clockwise (at
   * most one in 2D, at most three in 3D)
   * @pre `side_lengths` is not empty (asserted). The parameters were
   * validated by `validate_tile_parameters_2D` or
   * `validate_tile_parameters_3D`: the constructor runs inside the parallel
   * grid generation, so it does not throw.
   */
  Tile(const TILE_SHAPE shape, const CoordT &origin,
       const std::vector<space_t> &side_lengths,
       const std::vector<space_t> &angular_offsets);

  /**
   * @brief Builds a sub-tile from its disk or ball and its vertices.
   *
   * The helper data stay empty and the index is -1: `split` initializes them
   * when it prepares the sub-tile.
   *
   * @param shape tile shape
   * @param c_radius circumscribed disk or ball, moved into the tile
   * @param vertices vertices in counterclockwise order
   */
  Tile(const TILE_SHAPE shape, CircumscribedRadius<CoordT> &&c_radius,
       const TileVertices<CoordT> &vertices) noexcept;

  /** @cond */
  Tile &operator=(const Tile &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another tile and resets it.
   *
   * The source is left with shape `NULL_TS`, index -1 and no vertices or
   * helper data, and its sub-tiles and leaf pointers are moved. As in the
   * move constructor, a self-pointer in `leaf_tiles_` is retargeted. Self
   * assignment does nothing.
   *
   * @param t tile to take the contents from
   * @return this tile
   */
  Tile &operator=(Tile &&) noexcept;

  /**
   * @brief Splits the tile into sub-tiles, recursively, down to the leaves.
   *
   * Every split cuts a tile into the sub-tiles given by its shape (see
   * `get_possible_sub_tile_branches`), and the leaves get their leaf index in
   * `index_`. With `splits` equal to 0 the tile is not cut: it becomes its own
   * only leaf (index 0). The call does nothing for a tile that is already
   * split or is a leaf (index of at least 0, sub-tiles or leaf pointers
   * present) and for a tile of shape `NULL_TS`, so it is safe to repeat.
   *
   * @param splits number of split levels
   * @param generate_total_leaves_vector whether to fill `leaf_tiles_` with
   * the pointers of all leaves, indexed by leaf index (`compute_leaves_count`
   * entries); the leaves of a tile split without it can still be listed with
   * `insert_leaf_sub_tiles`
   * @note Not synchronized: callers that share the tile hold its position's
   * `tile_lock_`.
   */
  void split(const split_t splits, const bool generate_total_leaves_vector);

  /**
   * @brief Whether a coordinate lies in the tile.
   *
   * The test rejects first with the circumscribed disk or ball and then
   * applies the shape's cell test, up to the tolerance of the tile geometry.
   *
   * @param coord coordinate to test
   * @return whether `coord` is in the tile
   * @pre The helper data are initialized (a root tile, or a sub-tile after
   * `split`).
   */
  bool coord_in_tile(const CoordT &coord) const;

  /**
   * @brief Draws uniformly distributed random points in the tile, numbered
   * consecutively.
   *
   * @param first_index node index of the first coordinate, at least 0
   * @param coord_count number of coordinates to draw, positive
   * @param rng random engine the coordinates are drawn from
   * @return `coord_count` pairs of node index (`first_index`, `first_index +
   * 1`, ...) and coordinate
   * @pre `shape` is valid for the dimension (asserted); `first_index` is at
   * least 0 and `coord_count` positive.
   */
  std::vector<std::pair<nodeidx_t, CoordT>>
  generate_coords_in_tile(const nodeidx_t first_index,
                          const nodeidx_t coord_count, AnyRNG &rng) const;

  /**
   * @brief Closest point of the tile's perimeter (2D) or surface (3D) to a
   * coordinate.
   *
   * The projection is the minimum over all edges (2D) or over the side wall
   * and the two caps (3D), which is exact for convex tiles. It is only
   * meaningful for points outside the tile: adjacent grid tiles share at most
   * a perimeter, so a tile center is never inside another tile.
   *
   * @param coord coordinate to project
   * @return the closest point on the perimeter or surface
   */
  CoordT project_point_to_surface(const CoordT &coord) const;

  /**
   * @brief Support point of the tile: the vertex farthest along a direction.
   *
   * The support point of a convex set is the point maximizing the dot product
   * with the direction. Among equal candidates the first vertex wins, but the
   * point does not depend on the vertex order apart from such ties.
   *
   * @param direction direction to maximize the dot product along
   * @return the farthest vertex
   * @pre The tile has vertices (asserted).
   * @see convex_sets_intersect
   */
  CoordT support(const CoordT &direction) const;

  /**
   * @brief Number of leaves of the tile after a number of splits.
   *
   * @param known_splits number of split levels
   * @return the leaf count, the product of the fan-outs of the levels
   */
  tileidx_t compute_leaves_count(const split_t known_splits) const;

  /**
   * @brief Fan-out of each split level of the tile.
   *
   * @param known_splits number of split levels
   * @return one fan-out (number of sub-tiles per cut) per level, from the
   * first level down; empty for zero splits
   */
  std::vector<split_t>
  get_possible_sub_tile_branches(const split_t known_splits) const;

  /**
   * @brief Appends the leaves of the tile to a deque.
   *
   * With `leaf_tiles_` filled the leaves are taken from it in leaf index
   * order; otherwise the tree of `sub_tiles_` is walked breadth first and the
   * tiles without sub-tiles are appended (an unsplit tile appends itself).
   *
   * @param[in,out] leaves deque the leaves are appended to
   */
  void insert_leaf_sub_tiles(std::deque<const Tile *> &leaves) const;

  /**
   * @brief Whether two tiles are the same tile.
   *
   * The shape, the circumscribed disk or ball and the vertices identify a tile
   * uniquely, since sub-tiles are generated from those properties: the index,
   * the helper data and the sub-tiles are not compared.
   *
   * @param t tile to compare with
   * @return whether the tiles are equal
   */
  bool operator==(const Tile &) const;

  /**
   * @brief Describes the tile and its sub-tiles as text.
   *
   * Each tile gives one entry (shape, index, circumscribed radius and
   * vertices); the sub-tiles follow on their own lines, indented by one more
   * tab per level.
   *
   * @param tabs number of tabs the first line is indented by
   * @return the description
   */
  std::string to_string(const uint8_t tabs = 0) const;
};

template <Coordinate CoordT>
Tile<CoordT>::Tile(const TILE_SHAPE shape, const CoordT &origin,
                   const std::vector<space_t> &side_lengths,
                   const std::vector<space_t> &angular_offsets)
    : shape_(shape) {
  // Built inside grid generation tasks from validated side lengths
  assert(!side_lengths.empty());

  c_radius_.origin_ = origin;

  initialize_tile_vertices(vertices_, c_radius_, side_lengths, angular_offsets,
                           shape_);
  c_radius_.widen_over_vertex_rounding();
  initialize_tile_helpers(helper_vectors_, helper_scalars_, vertices_, shape_);
}

template <Coordinate CoordT>
Tile<CoordT>::Tile(const TILE_SHAPE shape,
                   CircumscribedRadius<CoordT> &&c_radius,
                   const TileVertices<CoordT> &vertices) noexcept
    : shape_(shape), c_radius_(std::move(c_radius)), vertices_(vertices) {
  c_radius_.widen_over_vertex_rounding();
}

template <Coordinate CoordT>
Tile<CoordT>::Tile(Tile &&t) noexcept
    : shape_(t.shape_), index_(t.index_), c_radius_(std::move(t.c_radius_)),
      vertices_(std::move(t.vertices_)),
      helper_vectors_(std::move(t.helper_vectors_)),
      helper_scalars_(std::move(t.helper_scalars_)),
      sub_tiles_(std::move(t.sub_tiles_)),
      leaf_tiles_(std::move(t.leaf_tiles_)) {
  if (!leaf_tiles_.empty() && leaf_tiles_.front() == &t)
    leaf_tiles_.front() = this;
}

template <Coordinate CoordT>
inline Tile<CoordT> &Tile<CoordT>::operator=(Tile &&t) noexcept {
  if (this == &t)
    return *this;

  shape_ = t.shape_;
  index_ = t.index_;
  c_radius_ = t.c_radius_;

  vertices_ = t.vertices_;
  t.vertices_.clear();

  helper_vectors_ = t.helper_vectors_;
  t.helper_vectors_.clear();

  helper_scalars_ = t.helper_scalars_;
  t.helper_scalars_.clear();

  sub_tiles_ = std::move(t.sub_tiles_);

  leaf_tiles_ = std::move(t.leaf_tiles_);
  if (!leaf_tiles_.empty() && leaf_tiles_.front() == &t)
    leaf_tiles_.front() = this;

  t.shape_ = TILE_SHAPE::NULL_TS;
  t.index_ = -1;

  return *this;
}

template <Coordinate CoordT>
inline void Tile<CoordT>::split(const split_t splits,
                                const bool generate_total_leaves_vector) {
  static_assert(std::is_unsigned_v<split_t>);

  // Leaf tiles will meet first condition
  // intermediate sub tiles second
  // root tiles last
  if (0 <= index_ || !sub_tiles_.empty() || !leaf_tiles_.empty() ||
      shape_ == TILE_SHAPE::NULL_TS)
    return;

  if (0 < splits) {
    if (generate_total_leaves_vector) {
      const auto num_leaves = compute_leaves_count(splits);
      assert(0 < num_leaves);
      leaf_tiles_.resize(static_cast<std::size_t>(num_leaves), nullptr);
    }

    sapi::split_tile(sub_tiles_, leaf_tiles_, vertices_, c_radius_, splits,
                     generate_total_leaves_vector, shape_);
  } else {
    index_ = 0;

    if (generate_total_leaves_vector)
      leaf_tiles_.resize(1, this);
  }
}

template <Coordinate CoordT>
inline bool Tile<CoordT>::coord_in_tile(const CoordT &coord) const {
  return sapi::coord_in_tile(coord, c_radius_, vertices_, helper_vectors_,
                             helper_scalars_, shape_);
}

template <Coordinate CoordT>
inline std::vector<std::pair<nodeidx_t, CoordT>>
Tile<CoordT>::generate_coords_in_tile(const nodeidx_t first_index,
                                      const nodeidx_t coord_count,
                                      AnyRNG &rng) const {
  return sapi::generate_coords_in_tile(first_index, coord_count, rng, vertices_,
                                       helper_vectors_, c_radius_, shape_);
}

template <Coordinate CoordT>
inline CoordT
Tile<CoordT>::project_point_to_surface(const CoordT &coord) const {
  return sapi::project_point_to_surface(coord, vertices_, shape_);
}

template <Coordinate CoordT>
inline CoordT Tile<CoordT>::support(const CoordT &direction) const {
  return farthest_point(vertices_, direction);
}

template <Coordinate CoordT>
inline tileidx_t
Tile<CoordT>::compute_leaves_count(const split_t known_splits) const {
  return sapi::compute_leaves_count<CoordT>(known_splits, shape_);
}

template <Coordinate CoordT>
inline std::vector<split_t>
Tile<CoordT>::get_possible_sub_tile_branches(const split_t known_splits) const {
  return sapi::get_possible_sub_tile_branches<CoordT>(known_splits, shape_);
}

template <Coordinate CoordT>
void Tile<CoordT>::insert_leaf_sub_tiles(
    std::deque<const Tile *> &leaves) const {
  if (!leaf_tiles_.empty()) {
    for (const auto &lt : leaf_tiles_)
      leaves.emplace_back(lt);
  } else {
    std::deque<const Tile *> tree{this};
    do {
      auto tile = tree.front();
      tree.pop_front();

      if (!tile->sub_tiles_.empty())
        for (const auto &st : tile->sub_tiles_)
          tree.emplace_back(&st);
      else
        leaves.emplace_back(tile);

    } while (!tree.empty());
  }
}

template <Coordinate CoordT>
std::string Tile<CoordT>::to_string(const uint8_t tabs) const {
  std::string str = "";
  for (uint8_t t = 0; t < tabs; ++t)
    str += "\t";

  str += std::string(TILE_SHAPE_NAMES[uint8_t(shape_)]) +
         " - index: " + std::to_string(index_) +
         ", properties: " + c_radius_.to_string() + " , vertices: ";

  for (const auto &vt : vertices_)
    str += vt.to_string();

  for (const auto &st : sub_tiles_)
    str += "\n" + st.to_string(tabs + 1);

  return str;
}

template <Coordinate CoordT>
inline bool Tile<CoordT>::operator==(const Tile &t) const {
  return shape_ == t.shape_ && c_radius_ == t.c_radius_ &&
         vertices_ == t.vertices_;
}
} // namespace sapi

#endif
