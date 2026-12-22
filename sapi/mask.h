/*
 *  mask.h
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

#ifndef MASK_H
#define MASK_H

/**
 * @defgroup masks Masks
 * @brief Mask shapes and their anchors, the mask-versus-tile filters and the
 * per-node tests, mask collections and creators.
 *
 * A mask is a region of space, a convex shape or a shell, placed by an anchor.
 * Its node test decides which node pairs connect, and its tile filters select
 * the tiles and tile pairs whose nodes are worth testing. Masks are built by
 * name through the mask creators, held together by a `MaskCollection`, and
 * used by the connection tasks to filter nodes and to generate connections.
 */

/**
 * @file mask.h
 * @brief The `Mask` struct: one connection mask, its anchor and bounding disk,
 * its node test and its tile filters.
 *
 * Mask terms used by every file of the module:
 * - **Anchor** (`Mask::anchor_`): the point every shape is defined from. It is
 *   the center of circles, ellipses, parallelograms and of the shells, and a
 *   vertex of triangles and tetrahedra. The exact node tests, and the
 *   displacement handed to the weight, delay and probability functors, are
 *   taken relative to it.
 * - **Bounding disk** (`Mask::bounding_disk_`, a ball in 3D): the disk that
 *   holds the whole shape, in the frame of the anchor. It is centered on the
 *   anchor for the centered shapes (balls, ellipsoids, parallelotopes and
 *   shells) and on the smallest enclosing disk of the shape for triangles and
 *   tetrahedra, whose anchor is a vertex.  The tile filers and node tests use
 *   the reach of the disk as a maximum possible reach which rejects anything
 *   outside it first, and then proceed with shape dependent tests.
 * - **Convex shape**: circle, ellipse, parallelogram, triangle, and in 3D
 *   ball, ellipsoid, parallelepiped, tetrahedron. A convex shape contains its
 *   anchor.
 * - **Shell**: the annulus and the spherical shell, the closed region between
 *   an inner and an outer radius around the anchor. Shells are non-convex: the
 *   anchor lies in the hole and so belongs to the mask only when the inner
 *   radius is zero. Their node test and their tile tests are written once for
 *   both dimensions (`mask_query_geometry.h`) and answer through
 *   `coord_in_nonconvex_mask` and their own hole rejects. The tests of the
 *   generic `Mask` assume neither convexity nor an anchor in the mask; what
 *   depends on a shape property is dispatched per shape in `mask_geometry.h`.
 * - **Blueprint**: the mask that is placed at a driver node, so that the
 *   candidate nodes inside it are the ones the driver connects to. It is built
 *   without an origin: its anchor and bounding disk are offsets from the
 *   driver node, and the two-argument methods take the driver from their
 *   arguments and test `b - (a + anchor_)` for the candidate `b` and the driver
 *   `a`. Driver nodes and tiles, and pool nodes and tiles, are defined in
 *   `spatial_communication.h`.
 * - **Source mask and target mask**: optional masks that restrict which nodes
 *   may be connection sources or targets. They are built with an origin, so
 *   their anchor and bounding disk are absolute positions (origin + offset),
 *   and the one-argument methods serve them.
 * - **Node test** (`coord_in_mask`): decides whether a point or node pair is in
 *   the mask. Its verdict decides which node pairs are connection candidates;
 *   the connection rule (probability or degree) then decides which of them
 *   connect. It is run for every candidate node pair of the selected tiles,
 *   without a margin, and a node exactly on the boundary is decided by its
 *   rounding (a few ulps), which is the single, deterministic definition of
 *   the boundary.
 * - **Tile filters** (`tile_overlap`, `tiles_within_mask_range`,
 *   `overlap_with_tile_surface`): select the tiles, and the tile pairs, whose
 *   nodes are node-tested. They are one-sided prefilters: a false positive
 *   only costs node tests, while a false negative (a rejected tile that holds
 *   a node the node test accepts) loses a connection. Every filter therefore
 *   widens its reach by `exact_filter_margin` (`mask_geometry.h`), far above
 *   the rounding that differs between the filters and the node test and far
 *   below real gaps, so the filters are exact up to that margin and do not
 *   reject what the node test accepts. That rule holds under three conditions:
 *   the node test's band beyond the mask boundary stays below the margin;
 *   parallelotope and simplex masks, whose band grows as the angle between
 *   their edges shrinks (needles, slivers, spike-like tetrahedra), add their
 *   band bound (`node_band_`) to the margin; and the margin of a blueprint, and
 *   the cell tolerances of a parallelotope or simplex blueprint or the sizes
 *   of a curved one, share one scale, `position_scale_`, which bounds the
 *   positions its node test subtracts anywhere in the grid. The margin exceeds
 *   the node test's measured overshoot beyond the mask boundary by a factor of
 *   about 7 in 2D and 6 in 3D in the worst case, the sum face of thin simplices
 *   (`blueprint_headroom_test` fails below 5); a change to the margin
 *   (`EXACT_FILTER_REL_TOL`, `node_band_`) or to the cell tolerances must keep
 *   it above that overshoot. This includes the rejects on the bounding disks:
 *   far from the origin the node test and the tile tests round coordinates
 *   differently, so a node on the mask boundary can sit in a tile whose disk
 *   misses the mask disk by a few ulps. The tile filters run generic fast
 *   accepts and rejects first and then defer to the dimension- and shape-aware
 *   tests of `mask_geometry.h`. `OVERLAP_LEVEL::FULL` and `PARTIAL` only differ
 *   in how the leaf list of a tile is collected: the nodes of a `FULL` tile are
 *   node-tested as well. A tile (pair) that is accepted only costs node tests
 *   of its leaves, so the cost grows with the number of partially covered
 *   tiles. Masks are assumed not to be orders of magnitude larger than a tile:
 *   very large thin masks, whose tiles are mostly accepted without holding a
 *   node of the mask, can raise the runtime considerably. For distant
 *   connections, source and target masks limit which tiles enter these tests.
 *
 * Mask parameters: `construct_mask` takes the shape's parameters as a flat
 * vector of `space_t` values, which the shape initializers check
 * (`mask_query_geometry.h`, `mask2d_geometry.h`, `mask3d_geometry.h`). Balls
 * take `{radius}` and shells `{inner_radius, outer_radius}`. Ellipses and
 * ellipsoids take their semi-axes, then optional rotation angles in degrees
 * (clockwise, as for tiles and grids). Parallelograms and parallelepipeds take
 * half-edge vectors `e0, e1` (and `e2`) from the anchor, the center: the
 * corners are `anchor ± e0 ± e1 (± e2)`, so the edges are `2 e0`, `2 e1` from
 * the corner `anchor - (e0 + e1)`. Triangles and tetrahedra take the edge
 * vectors from the anchor vertex.
 *
 * The file defines the shape-independent part of the mask: construction, the
 * forwarding of the point tests, and the tile filters that run generic
 * rejects and accepts before they defer to the dimension- and shape-aware
 * tests of `mask_geometry.h`. It belongs to the dimension-agnostic layer of the
 * geometry code and includes the shape-aware files after the struct
 * definition, because their functions need the complete `Mask`.
 *
 * @ingroup masks
 */

#include <cassert>
#include <cmath>
#include <deque>
#include <utility>

#include "grid_containers.h"
#include "mask_geometry.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief A connection mask: a shape placed by its anchor, with its bounding
 * disk, its node test and its tile filters.
 *
 * A `Mask` is a source mask, a target mask or a blueprint (see the terms in
 * `mask.h`), and its frame follows from the method that is called: the
 * one-argument methods (`coord_in_mask(coord)`,
 * `overlap_with_tile_surface(tile)`, `tile_overlap` and
 * `get_overlapping_leaf_sub_tiles`) use `anchor_` and
 * `bounding_disk_` as absolute positions, as for a source or target mask built
 * with an origin. The two-argument methods (`coord_in_mask(a, b)`,
 * `overlap_with_tile_surface(coord, tile)` and `tiles_within_mask_range`) treat
 * them as offsets from the driver node, as for a blueprint. There is no flag
 * for the frame, and the user's mask offset is not stored: `construct_mask`
 * folds it into `anchor_`.
 *
 * The members are only the shape, the anchor, the bounding disk and the
 * per-shape helper data. A shape property such as convexity has no member: it
 * is resolved in the per-shape functions behind the dispatchers of
 * `mask_geometry.h`, and a new shape follows the `MASK_SHAPE` rule in
 * `enum_store.h`.
 *
 * Copyable on purpose (the per-thread `MaskCollection` clones and the shifted
 * blueprints copy it); not trivially copyable only because its `InplaceVector`
 * helpers copy just their used slots.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct Mask {
  MASK_SHAPE shape_ = MASK_SHAPE::NULL_MS; /**< Shape; `NULL_MS` if unset. */

  /**
   * Point every shape is defined from.
   *
   * The generic tests of `Mask` do not assume it lies in the mask; the
   * per-shape tests of the convex shapes, which contain it, do. For source and
   * target masks it is `origin + offset`, an absolute position; for a blueprint
   * it is the offset from the driver node.
   */
  CoordT anchor_;

  /**
   * Disk (ball in 3D) containing the whole shape, in the frame of `anchor_`.
   *
   * Centered on the anchor for the centered shapes (balls, ellipsoids,
   * parallelotopes, and the shells, whose anchor is the center and lies in the
   * hole), and on the shape otherwise: the smallest enclosing disk of a
   * triangle or tetrahedron, centered on the shape and not on its anchor
   * vertex. The radius is widened slightly where rounding could leave a vertex
   * outside, so the disk is a safe prefilter: every accepted point lies in it.
   * The center of a triangle's disk is rounded in the frame of the anchor,
   * which is absolute for source and target masks, and the widening covers
   * that rounding only while the anchor's distance from the origin stays below
   * roughly 10^6 times the radius (a conservative figure). Placed further out
   * relative to its size, the prefilter could reject a node exactly at a
   * vertex that the exact test accepts; the exact test rounds in the same
   * absolute coordinates, so this is the precision limit of placing very small
   * masks far from the origin. For blueprints the disk center is an offset
   * from the driver node.
   */
  CircumscribedRadius<CoordT> bounding_disk_;

  /**
   * Precomputed vectors of the node test, per shape (axes, edges or rotation
   * rows).
   */
  MaskHelperVectors<CoordT> helper_vectors_;

  /** Precomputed scalars of the node test, per shape. */
  MaskHelperScalars<CoordT> helper_scalars_;

  /**
   * Bound on the distance from the origin of the positions a blueprint is
   * applied to (see `scale_mask_to_positions`): twice the norm of the grid's
   * bounding-box corner farthest from the origin, which bounds every node
   * position, plus, with edge wrap, the farthest image displacement.
   *
   * The node test of a blueprint subtracts the driver's position from the
   * candidate's, so its rounding grows with their distance from the origin,
   * not only with the offset. 0 for source and target masks (their node test
   * rounds in the mask's own absolute frame, which the norm of the anchor
   * covers) and for a blueprint not yet scaled. It enters the cell tolerances
   * of parallelotope and simplex blueprints, the stored sizes of curved
   * blueprints (curved source and target masks grow with the norm of their
   * anchor alone) and the margin of every filter (`exact_filter_margin`).
   */
  space_t position_scale_ = 0;

  /**
   * Largest distance from the mask at which its node test can still accept
   * a node (`cell_acceptance_band`), an absolute length.
   *
   * Set for parallelotope and simplex masks at setup and again when the mask
   * is scaled before the per-pair tests (`scale_mask_to_positions`); 0 for
   * the other shapes, whose bands the relative margin covers. Every filter
   * margin adds it (`exact_filter_margin`), so the filters keep the nodes of
   * needle masks, masks whose edges meet at a small angle and thin simplices,
   * whose band exceeds the relative margin.
   */
  space_t node_band_ = 0;

  /**
   * @brief Node test of a source or target mask: whether `coord` is in the
   * mask.
   *
   * Dispatches to the per-shape test of `mask_geometry.h`. The displacement is
   * relative to `anchor_` and meaningful only if the verdict is true.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param coord absolute position to test
   * @return the verdict and the displacement `coord - anchor_`
   */
  OptDisp<CoordT> coord_in_mask(const CoordT &coord) const;

  /**
   * @brief Node test of a blueprint: whether the node `b` is in the mask when
   * the mask is placed at the driver node `a`.
   *
   * Dispatches to the per-shape test of `mask_geometry.h`. Every shape rejects
   * the points outside the bounding disk first. The verdict decides whether
   * the pair is a connection candidate; the connection rule decides whether it
   * connects.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param a position of the driver node
   * @param b position of the candidate node
   * @return the verdict and the displacement `b - (a + anchor_)`, meaningful
   * only if the verdict is true
   */
  OptDisp<CoordT> coord_in_mask(const CoordT &a, const CoordT &b) const;

  /**
   * @brief Whether the mask meets the surface of a tile: the last stage of
   * `tile_overlap`.
   *
   * `tile_overlap` calls it after its vertex and center tests, when no vertex
   * of the tile lies in the mask. It dispatches to the per-shape
   * test (`mask_meets_tile` in `mask_geometry.h`): closed forms for balls and
   * shells, and an exact convex-set query for the other convex shapes. Like
   * every tile filter it is exact up to `exact_filter_margin` and is a
   * one-sided prefilter: the node test decides (see the tile filters in
   * `mask.h`).
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param tile tile to test
   * @return whether the mask meets the tile
   */
  bool overlap_with_tile_surface(const Tile<CoordT> &tile) const;

  /**
   * @brief Whether the blueprint placed at the driver node `coord` meets a
   * tile.
   *
   * Dispatches to the per-shape test (`coord_tile_in_blueprint` in
   * `mask_geometry.h`); `anchor_` and `bounding_disk_` are relative to the
   * driver node. A one-sided prefilter, exact up to `exact_filter_margin`.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param coord position of the driver node
   * @param tile tile to test
   * @return whether the blueprint placed at `coord` meets the tile
   */
  bool overlap_with_tile_surface(const CoordT &coord,
                                 const Tile<CoordT> &tile) const;

  /**
   * @brief Whether the blueprint can hold a node of tile `b` for a driver node
   * of tile `a`.
   *
   * The blueprint tests the displacement `b - (a + anchor_)`, so the tile `A`
   * of the driver is translated first, `A' = A + offset`, where the offset is
   * the center of the bounding disk (the anchor for the centered shapes), and
   * the pair `(A', B)` is tested as if the offset were zero. The translated
   * tiles are no longer grid-aligned and may overlap, so projected centers
   * cannot decide the test. Two stages: a cheap reject when the circumscribed
   * disk of `A'` misses the circumscribed disk of `B`, widened by the radius of
   * the bounding disk and by `exact_filter_margin`; then the per-shape test
   * `tile_pair_in_blueprint` (`mask_geometry.h`). Balls use
   * `tiles_within_range` (2D: the Minkowski difference `B - A`, accepting when
   * the offset lies inside it or within the radius of its perimeter; 3D: a
   * convex-set query), the other convex shapes a convex-set query on the mask
   * support and the support of `B - A`, and shells their own blueprint test.
   * The result is exact up to `exact_filter_margin` and does not reject a pair
   * that holds a node pair the node test accepts, within the conditions
   * stated in the class comment.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param a tile of the driver node
   * @param b tile of the candidate node
   * @return whether some node of `a` and some node of `b` can be within the
   * blueprint
   */
  bool tiles_within_mask_range(const Tile<CoordT> &a,
                               const Tile<CoordT> &b) const;

  /**
   * @brief Overlap level of a source or target mask with a tile.
   *
   * `NONE` if the mask holds no point of the tile, `FULL` if the tile lies in
   * the mask, `PARTIAL` otherwise. The tile tests widen their reach by
   * `exact_filter_margin`, so a `NONE` never hides a point that the node test
   * accepts, while a `PARTIAL` may be a false positive for a mask that misses
   * the tile by less than the margin. The stages are generic, so they assume
   * neither convexity nor an anchor in the mask:
   * 1. the bounding disk of the mask against the circumscribed disk of the
   *    tile, widened by the margin: `NONE` if they miss;
   * 2. the vertices of the tile are tested one by one, stopping at the first
   *    failure: if every vertex is in, the shape decides whether the tile is
   *    `FULL` (`overlap_with_all_vertices_in_mask`: convex shapes answer
   *    `FULL`; shells check that the tile also misses the hole);
   * 3. some but not all vertices in the mask: `PARTIAL`;
   * 4. the center of the tile's circumscribed disk in the mask: `PARTIAL`;
   * 5. the vertices after the first failing one: any of them in the mask is
   *    `PARTIAL`;
   * 6. `overlap_with_tile_surface`, the shape-specific last stage, gives
   *    `PARTIAL` or `NONE`.
   *
   * The anchor accept ("the anchor lies in the tile, so the shapes meet") is
   * not a generic stage: each convex shape's last-stage test starts with it
   * (a shell reaches it only after its hole reject).
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param tile tile to test
   * @return the overlap level
   */
  OVERLAP_LEVEL tile_overlap(const Tile<CoordT> &tile) const;

  /**
   * @brief Whether edge wrap, which tests the images one period away, finds
   * the closest image of every pair this blueprint holds.
   *
   * Calls `blueprint_within_wrap` (`mask_geometry.h`) along every axis of
   * `wrap_geometry` with that axis' period and stagger.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param wrap_geometry periodicity of the grid
   * @return `true` if along every axis the images -1, 0 and +1 hold the
   * closest image of every pair; `false` if that cannot be guaranteed (some
   * axis may need images two or more periods away)
   */
  bool within_wrap(const WrapGeometry<CoordT> &wrap_geometry) const;

  /**
   * @brief Leaves below `tile` that the source or target mask may overlap.
   *
   * Walks the split tree breadth first with `tile_overlap`: the leaves below a
   * `FULL` tile are all collected, a `PARTIAL` tile is descended into (or
   * collected itself if it has no sub-tiles), a `NONE` tile is skipped. `FULL`
   * and `PARTIAL` differ only in how the list is collected, so the nodes of
   * the returned leaves are still node-tested.
   *
   * @pre the mask was built by `construct_mask`: `shape_` is a shape of the
   * dimension of `CoordT`
   * @param tile root of the tree to search; an unsplit tile is its own leaf
   * @return pointers to the leaf sub-tiles, which belong to `tile`
   */
  std::deque<const Tile<CoordT> *>
  get_overlapping_leaf_sub_tiles(const Tile<CoordT> &tile) const;
};

/**
 * @brief Builds a mask of a shape from its origin, parameters and offset.
 *
 * The anchor is `origin + offset` for a source or target mask, and the offset
 * alone for a blueprint (empty `mask_origin`); an empty `mask_offset` is the
 * zero vector. The shape initializer then sets the bounding disk and the helper
 * data in the frame of the anchor and checks the parameters of its shape.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @pre `shape` is a value of the dimension of `CoordT` (asserted by the shape
 * initializer)
 * @param shape shape of the mask
 * @param mask_origin origin of the mask, empty for a blueprint, otherwise
 * `CoordT::D` finite values
 * @param mask_params shape parameters, all finite (sizes, vectors or angles;
 * see `mask.h`)
 * @param mask_offset offset of the anchor from the origin, empty or `CoordT::D`
 * finite values
 * @return the mask
 * @throws std::invalid_argument if the origin or the offset has a size other
 * than 0 or `CoordT::D` or a non-finite value, if a parameter is non-finite,
 * or if the shape initializer rejects the parameters of its shape
 */
template <Coordinate CoordT>
Mask<CoordT> construct_mask(const MASK_SHAPE shape,
                            const std::vector<space_t> &mask_origin,
                            const std::vector<space_t> &mask_params,
                            const std::vector<space_t> &mask_offset) {
  if ((!mask_origin.empty() &&
       !std::cmp_equal(mask_origin.size(), CoordT::D)) ||
      !all_finite(mask_origin))
    throw std::invalid_argument("Invalid mask origin vector");

  if ((!mask_offset.empty() &&
       !std::cmp_equal(mask_offset.size(), CoordT::D)) ||
      !all_finite(mask_offset))
    throw std::invalid_argument("Invalid mask offset vector");

  // Every shape's parameters are sizes, vectors or angles: finite values only
  if (!all_finite(mask_params))
    throw std::invalid_argument("Invalid mask params vector");

  Mask<CoordT> m;
  m.shape_ = shape;

  CoordT offset;
  if (!mask_offset.empty())
    offset = CoordT::copy_from_vec(mask_offset.begin());

  m.anchor_ = mask_origin.empty()
                  ? offset
                  : CoordT::copy_from_vec(mask_origin.begin()) + offset;

  // The shape initializers set the bounding disk in the frame of anchor_
  initialize_mask_helpers(m, mask_params);

  return m;
}

template <Coordinate CoordT>
inline OptDisp<CoordT> Mask<CoordT>::coord_in_mask(const CoordT &coord) const {
  return sapi::coord_in_mask(coord, *this);
}

template <Coordinate CoordT>
inline OptDisp<CoordT> Mask<CoordT>::coord_in_mask(const CoordT &a,
                                                   const CoordT &b) const {
  return sapi::coord_in_mask(a, b, *this);
}

template <Coordinate CoordT>
inline bool
Mask<CoordT>::overlap_with_tile_surface(const Tile<CoordT> &tile) const {
  return sapi::mask_meets_tile(*this, tile);
}

template <Coordinate CoordT>
inline bool
Mask<CoordT>::overlap_with_tile_surface(const CoordT &coord,
                                        const Tile<CoordT> &tile) const {
  return sapi::coord_tile_in_blueprint(*this, coord, tile);
}

template <Coordinate CoordT>
inline bool Mask<CoordT>::tiles_within_mask_range(const Tile<CoordT> &a,
                                                  const Tile<CoordT> &b) const {
  // The circumscribed circles of A + disk center and B too far apart for the
  // bounding disk (by more than the margin of the exact tests)
  if (!a.c_radius_
           .coord_in_radius(b.c_radius_.origin_ - bounding_disk_.origin_,
                            b.c_radius_.radius_ + bounding_disk_.radius_ +
                                exact_filter_margin(position_scale_, node_band_,
                                                    bounding_disk_, a.c_radius_,
                                                    b.c_radius_))
           .first)
    return false;

  return sapi::tile_pair_in_blueprint(*this, a, b);
}

template <Coordinate CoordT>
inline bool
Mask<CoordT>::within_wrap(const WrapGeometry<CoordT> &wrap_geometry) const {
  for (dim_t axis = 0; axis < CoordT::D; ++axis)
    if (!blueprint_within_wrap(*this, wrap_geometry.periods_[axis],
                               wrap_geometry.staggers_[axis]))
      return false;
  return true;
}

template <Coordinate CoordT>
OVERLAP_LEVEL Mask<CoordT>::tile_overlap(const Tile<CoordT> &tile) const {

  if (!bounding_disk_
           .overlapping_radi(tile.c_radius_,
                             exact_filter_margin(position_scale_, node_band_,
                                                 bounding_disk_,
                                                 tile.c_radius_))
           .first)
    return OVERLAP_LEVEL::NONE;

  bool fully_in_mask = true;
  vertidx_t vertices_in_mask = 0;
  auto tile_vit = tile.vertices_.cbegin();
  const auto tile_vend = tile.vertices_.cend();
  for (; tile_vit != tile_vend; ++tile_vit) {
    fully_in_mask &= coord_in_mask(*tile_vit).first;
    if (!fully_in_mask)
      break; // Stop at first failure
    ++vertices_in_mask;
  }

  // Whether holding every vertex means holding the tile depends on the shape
  if (fully_in_mask)
    return sapi::overlap_with_all_vertices_in_mask(*this, tile);

  if (0 < vertices_in_mask)
    return OVERLAP_LEVEL::PARTIAL;

  if (coord_in_mask(tile.c_radius_.origin_).first)
    return OVERLAP_LEVEL::PARTIAL;

  // Continue after the vertex that failed the first loop (it always broke at
  // one, otherwise the tile would be FULL)
  for (++tile_vit; tile_vit != tile_vend; ++tile_vit)
    if (coord_in_mask(*tile_vit).first)
      return OVERLAP_LEVEL::PARTIAL; // return on first success

  if (overlap_with_tile_surface(tile))
    return OVERLAP_LEVEL::PARTIAL;

  return OVERLAP_LEVEL::NONE;
}

template <Coordinate CoordT>
std::deque<const Tile<CoordT> *>
Mask<CoordT>::get_overlapping_leaf_sub_tiles(const Tile<CoordT> &tile) const {

  std::deque<const Tile<CoordT> *> leaf_sub_tiles;
  std::deque<const Tile<CoordT> *> temps{&tile};
  do {
    auto current = temps.front();
    temps.pop_front();

    // Get level of overlap with tile
    switch (tile_overlap(*current)) {
      // If the tile is completely within the mask we insert all of
      // its leaf sub tiles ( defaults to the tile in question if no sub tiles
      // available )
    case OVERLAP_LEVEL::FULL: {
      current->insert_leaf_sub_tiles(leaf_sub_tiles);
      break;
    }

    // If there is only a partial overlap then we check into the sub-tiles
    // if there are no sub-tiles then we add the current tile to our result
    // queue
    case OVERLAP_LEVEL::PARTIAL: {
      if (!current->sub_tiles_.empty())
        for (const auto &st : current->sub_tiles_)
          temps.emplace_back(&st);
      else
        leaf_sub_tiles.emplace_back(current);

      break;
    }

    // No overlap: the tile is skipped
    case OVERLAP_LEVEL::NONE:
      break;

    default:
      assert(false && "Invalid overlap level");
      break;
    }

  } while (!temps.empty());

  return leaf_sub_tiles;
}
} // namespace sapi

// The shape-aware functions that mask_geometry.h dispatches to: the generic
// mask queries and the per-dimension initializers. The queries need the
// complete Mask, so they are included after it.
#include "mask_query_geometry.h"

#include "mask2d_geometry.h"
#include "mask3d_geometry.h"

#endif
