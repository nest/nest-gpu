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

#include <cassert>
#include <cmath>
#include <deque>
#include <utility>

#include "grid_containers.h"
#include "mask_geometry.h"
#include "sapi_forward_declarations.h"

namespace sapi {
template <Coordinate CoordT> struct Mask {
  MASK_SHAPE shape_ = MASK_SHAPE::NULL_MS;
  // Point every shape is defined from. The generic tests below do not assume
  // it lies in the mask; the per-shape tests of the convex shapes, which
  // contain it, do. Source/target masks are built with an origin and placed
  // absolutely (origin + offset); the one-argument methods use them.
  // Blueprints have no origin: anchor_ and bounding_disk_ are offsets from the
  // driver node (the offset), used by the two-argument methods.
  CoordT anchor_;
  // Disk containing the whole shape, in the frame of anchor_: centered on the
  // anchor for centered shapes (balls, ellipsoids, parallelotopes, shells,
  // whose anchor is the center and lies outside the shell), on the shape
  // otherwise (smallest enclosing disk of a triangle or tetrahedron)
  CircumscribedRadius<CoordT> bounding_disk_;
  MaskHelperVectors<CoordT> helper_vectors_;
  MaskHelperScalars<CoordT> helper_scalars_;

  OptDisp<CoordT> coord_in_mask(const CoordT &coord) const;

  OptDisp<CoordT> coord_in_mask(const CoordT &a, const CoordT &b) const;

  bool overlap_with_tile_surface(const Tile<CoordT> &tile) const;

  bool overlap_with_tile_surface(const CoordT &coord,
                                 const Tile<CoordT> &tile) const;

  bool tiles_within_mask_range(const Tile<CoordT> &a,
                               const Tile<CoordT> &b) const;

  OVERLAP_LEVEL tile_overlap(const Tile<CoordT> &tile) const;

  // Whether edge wrap, which tests the images one period away, finds the
  // closest image of every pair this blueprint holds on a grid of the given
  // periodicity (blueprint_within_wrap along every axis)
  bool within_wrap(const WrapGeometry<CoordT> &wrap_geometry) const;

  std::deque<const Tile<CoordT> *>
  get_overlapping_leaf_sub_tiles(const Tile<CoordT> &tile) const;
};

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

// The tile filters below run generic fast acceptance and rejection tests, then
// defer to the dimension- and shape-aware tests (mask_geometry.h), which are
// exact up to exact_filter_margin and never reject what the node test accepts.
// The disk rejects are widened by the same margin: far from the origin the
// node test and the tile test round coordinates differently, so a node on the
// mask boundary can sit in a tile whose disk misses the mask disk by a few
// ulps.

// Last stage of tile_overlap, after its vertex and center tests
template <Coordinate CoordT>
inline bool
Mask<CoordT>::overlap_with_tile_surface(const Tile<CoordT> &tile) const {
  return sapi::mask_meets_tile(*this, tile);
}

// Two-argument (blueprint) methods: the driver node places the mask, so anchor_
// and bounding_disk_ are relative to it.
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
                                exact_filter_margin(bounding_disk_, a.c_radius_,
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
           .overlapping_radi(
               tile.c_radius_,
               exact_filter_margin(bounding_disk_, tile.c_radius_))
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
