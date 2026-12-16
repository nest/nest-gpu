/*
 *  bounding_box.h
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

#ifndef BOUNDING_BOX_H
#define BOUNDING_BOX_H

/**
 * @file bounding_box.h
 * @brief Axis-aligned bounding boxes and their nesting.
 *
 * Holds `BoundingBox`, a box given by its minimum and maximum coordinates that
 * can own inner boxes enclosed by it, and `stack_boxes`, which joins boxes
 * under a common parent. Boxes are built over `Coord2D` or `Coord3D` and use
 * the coordinate primitives of `coordinates.h` and `coordinate_geometry.h`.
 *
 * @ingroup geometry
 */

#include <cassert>
#include <cmath>
#include <utility>
#include <vector>

#include "coordinates.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
// Forward definition to link with coordinate_geometry.h
template <Coordinate CoordT> std::pair<CoordT, CoordT> minmax_coords();
template <Coordinate CoordT> void update_min(CoordT &, const CoordT &);
template <Coordinate CoordT> void update_max(CoordT &, const CoordT &);

/**
 * @brief Axis-aligned box given by its minimum and maximum coordinates, with
 * optional inner boxes.
 *
 * The box is defined regardless of any rotation of what it encloses: the
 * bounds are in the local axes, so a coordinate inside it satisfies
 * `min_x <= x <= max_x`, `min_y <= y <= max_y` and, in 3D,
 * `min_z <= z <= max_z` (up to the tolerance of `coord_in_box`). The inner
 * boxes are the boxes stacked under this one by `stack_boxes`; leaf boxes have
 * none. A box owns its inner boxes and is move-only.
 *
 * The move assignment is written by hand: a new member must be added to it.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @see stack_boxes
 * @ingroup geometry
 */
template <Coordinate CoordT> struct BoundingBox {
  /**
   * Index of the tile the box covers. As all indexes are defined positive,
   * -1 acts as a sentinel for boxes not mapped to grid positions.
   */
  tileidx_t tile_index_ = -1;

  /** Minimum (`first`) and maximum (`second`) coordinates of the box. */
  std::pair<CoordT, CoordT> minmax_bounds_;

  /** Boxes stacked under this one, enclosed by its bounds; empty for leaves. */
  std::vector<BoundingBox<CoordT>> inner_boxes_;

  /** Creates a box with default-constructed bounds, no inner boxes and tile
   * index -1. */
  BoundingBox() noexcept = default;
  /** Boxes own their inner boxes and are move-only: copying is deleted. */
  BoundingBox(const BoundingBox &) = delete;

  /**
   * Move constructor; copies the bounds and the tile index and takes the inner
   * boxes. Unlike the move assignment, it leaves the tile index of the source
   * unchanged.
   */
  BoundingBox(BoundingBox &&) noexcept = default;
  /** Destroys the box and its inner boxes. */
  ~BoundingBox() noexcept = default;

  /**
   * @brief Creates a leaf box for a tile.
   *
   * @param minmax_bounds minimum and maximum coordinates, moved into the box
   * @param tile_index index of the tile the box covers
   */
  BoundingBox(std::pair<CoordT, CoordT> &&minmax_bounds,
              const tileidx_t tile_index) noexcept;

  /**
   * @brief Creates a parent box over inner boxes; its tile index stays -1.
   *
   * @param minmax_bounds minimum and maximum coordinates, moved into the box;
   * they must enclose the bounds of every inner box (not checked)
   * @param inner_boxes boxes stacked under this one, moved into the box
   */
  BoundingBox(std::pair<CoordT, CoordT> &&minmax_bounds,
              std::vector<BoundingBox<CoordT>> &&inner_boxes) noexcept;

  /** @cond */
  BoundingBox &operator=(const BoundingBox &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; the source keeps its bounds but its tile index is
   * reset to -1.
   *
   * The inner boxes are moved, which frees the destination's old buffer at
   * once instead of handing it to the source; the bounds are copied.
   * Self-assignment does nothing.
   *
   * @param bb the source box, modified as described
   * @return this box
   */
  BoundingBox &operator=(BoundingBox &&) noexcept;

  /**
   * @brief Tests whether a coordinate lies in the box, bounds included up to
   * the relative tolerance of `interval_test`.
   *
   * A NaN or infinite component puts the coordinate in no box: NaN fails every
   * comparison, but `interval_test`'s relative tolerance holds between a
   * finite bound and an infinity of the same sign (inf <= inf), so infinities
   * are excluded explicitly. Inserted positions with them are returned as
   * leftovers.
   *
   * @param coord coordinate to test
   * @return true if every component of `coord` is finite and within the
   * bounds of the corresponding axis
   */
  bool coord_in_box(const CoordT &coord) const;

  /**
   * @brief Largest distance from the origin of a point of the box.
   *
   * The farthest point is a corner: along each axis the bound of larger
   * magnitude.
   *
   * @return the norm of the box's corner farthest from the origin
   */
  space_t max_coord_norm() const;
};

template <Coordinate CoordT>
BoundingBox<CoordT>::BoundingBox(std::pair<CoordT, CoordT> &&minmax_bounds,
                                 const tileidx_t tile_index) noexcept
    : tile_index_(tile_index), minmax_bounds_(std::move(minmax_bounds)) {}

template <Coordinate CoordT>
BoundingBox<CoordT>::BoundingBox(
    std::pair<CoordT, CoordT> &&minmax_bounds,
    std::vector<BoundingBox<CoordT>> &&inner_boxes) noexcept
    : minmax_bounds_(std::move(minmax_bounds)),
      inner_boxes_(std::move(inner_boxes)) {}

template <Coordinate CoordT>
inline BoundingBox<CoordT> &
BoundingBox<CoordT>::operator=(BoundingBox &&bb) noexcept {
  if (this == &bb)
    return *this;

  tile_index_ = bb.tile_index_;
  bb.tile_index_ = -1;

  minmax_bounds_.first = bb.minmax_bounds_.first;
  minmax_bounds_.second = bb.minmax_bounds_.second;

  inner_boxes_ = std::move(bb.inner_boxes_);

  return *this;
}

template <Coordinate CoordT>
inline bool BoundingBox<CoordT>::coord_in_box(const CoordT &coord) const {
  for (dim_t axis = 0; axis < CoordT::D; ++axis)
    if (!std::isfinite(coord.component(axis)) ||
        !interval_test(minmax_bounds_.first.component(axis),
                       coord.component(axis),
                       minmax_bounds_.second.component(axis)))
      return false;

  return true;
}

template <Coordinate CoordT>
inline space_t BoundingBox<CoordT>::max_coord_norm() const {
  space_t norm2 = 0;
  for (dim_t axis = 0; axis < CoordT::D; ++axis) {
    const space_t lower = minmax_bounds_.first.component(axis);
    const space_t upper = minmax_bounds_.second.component(axis);
    norm2 += fmax_inline(lower * lower, upper * upper);
  }
  return std::sqrt(norm2);
}

/**
 * @brief Joins boxes under a new parent box that encloses them all.
 *
 * The parent's bounds are the union (componentwise minimum and maximum) of the
 * bounds of the boxes, and it takes them as inner boxes. A single box is
 * returned as it is.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] bbs boxes to join, moved from; their number is 1 or even
 * (an empty vector must not be passed, see the precondition)
 * @return the single box, or the parent box owning all of them
 * @pre `bbs.size()` is 1 or even (asserted; an empty vector passes the assert
 * and yields a box with inverted bounds and no inner boxes, so callers must
 * not pass one)
 * @ingroup geometry
 */
template <Coordinate CoordT>
BoundingBox<CoordT> stack_boxes(std::vector<BoundingBox<CoordT>> &&bbs) {
  const auto bb_count = bbs.size();
  assert(bb_count == 1 || bb_count % 2 == 0);

  if (bb_count == 1)
    return std::move(bbs[0]);

  auto min_max = minmax_coords<CoordT>();

  for (const auto &bb : bbs) {
    update_min(min_max.first, bb.minmax_bounds_.first);
    update_max(min_max.second, bb.minmax_bounds_.second);
  }

  return BoundingBox<CoordT>(std::move(min_max), std::move(bbs));
}
} // namespace sapi

#endif
