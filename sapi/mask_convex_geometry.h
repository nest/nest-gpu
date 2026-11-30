/*
 *  mask_convex_geometry.h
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

#ifndef MASK_CONVEX_GEOMETRY_H
#define MASK_CONVEX_GEOMETRY_H

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "convex_intersection.h"
#include "coordinate_geometry.h"
#include "enum_store.h"
#include "numerics.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

// Templates over Mask and Tile, which they only need complete at
// instantiation: no include of mask.h or tile.h, which include this header
// through the per-dimension mask geometry.
// Dimension-agnostic geometry of the convex masks: the balls' initializer and
// the tile tests. Tile tests (and of the balls inside
// the annulus and shell tests), shared by the per-shape dispatch of both
// dimensions (mask2d_geometry.h, mask3d_geometry.h). A ball equals its
// bounding disk, so the disk decides it exactly; the other convex shapes use
// the exact intersection (GJK) of their support (mask_support, per dimension)
// with the tiles. Both are widened by exact_filter_margin.
namespace sapi {
// Balls (circle, sphere): one radius; the bounding disk is the ball, centered
// on the anchor. As for every shape, squared sizes within SP_EPSILON of zero
// are degenerate, and the node tests compare relative to the squared size.
template <Coordinate CoordT>
inline void
initialize_ball_mask_helpers(Mask<CoordT> &mask,
                             const std::vector<space_t> &mask_params) {
  const std::string name = MASK_SHAPE_NAMES[uint8_t(mask.shape_)];
  if (mask_params.size() != 1)
    throw std::invalid_argument("Invalid " + name + " mask params vector");

  mask.bounding_disk_.radius2_ = mask_params[0] * mask_params[0];
  if (std::signbit(mask_params[0]) || almost_zero(mask.bounding_disk_.radius2_))
    throw std::invalid_argument("Invalid " + name + " mask param");

  mask.bounding_disk_.origin_ = mask.anchor_;
}

// Shared by the convex shapes: a mask holding every vertex of a tile holds
// the tile
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_convex_mask(const Mask<CoordT> &,
                                         const Tile<CoordT> &) {
  return OVERLAP_LEVEL::FULL;
}

// A convex mask contains its anchor, so a tile holding the anchor meets the
// mask (the cheap accept the tests below start with). The annulus does not
// contain its anchor (the center): it reaches this accept through the circle
// tests only after its hole reject, which makes it valid there too.
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const Tile<CoordT> &tile) {
  return tile.coord_in_tile(mask.anchor_);
}

// Blueprint placed at the node coord
template <Coordinate CoordT>
inline bool anchor_in_tile(const Mask<CoordT> &mask, const CoordT &coord,
                           const Tile<CoordT> &tile) {
  return tile.coord_in_tile(coord + mask.anchor_);
}

// Balls (circle, sphere), source/target masks: the tile surface point closest
// to the center lies within the radius, widened by exact_filter_margin
template <Coordinate CoordT>
inline bool ball_mask_meets_tile(const Mask<CoordT> &mask,
                                 const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return mask.bounding_disk_
      .coord_in_radius(
          tile.project_point_to_surface(mask.bounding_disk_.origin_),
          exact_filter_margin(mask.bounding_disk_, tile.c_radius_))
      .first;
}

template <Coordinate CoordT>
inline bool mask_support_meets_tile(const Mask<CoordT> &mask,
                                    const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, tile))
    return true;

  return convex_sets_intersect(
      [&mask](const CoordT &u) { return mask_support(mask, u); },
      [&tile](const CoordT &u) { return tile.support(u); },
      mask.bounding_disk_.origin_ - tile.c_radius_.origin_,
      exact_filter_margin(mask.bounding_disk_, tile.c_radius_));
}

// Ball blueprint placed at the node coord: the tile point closest to the
// center lies within the radius
template <Coordinate CoordT>
inline bool coord_tile_in_ball_blueprint(const Mask<CoordT> &mask,
                                         const CoordT &coord,
                                         const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, coord, tile))
    return true;

  const CoordT center = coord + mask.bounding_disk_.origin_;
  const space_t reach =
      std::sqrt(mask.bounding_disk_.radius2_) +
      exact_filter_margin(
          mask.bounding_disk_,
          CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
          tile.c_radius_);
  return leq_test(distance2(center, tile.project_point_to_surface(center)),
                  reach * reach);
}

// The disk test is cheaper than the query and exact for a circle, so other
// shapes first reject tiles out of reach of the disk placed at the node
template <Coordinate CoordT>
inline bool coord_tile_in_blueprint_support(const Mask<CoordT> &mask,
                                            const CoordT &coord,
                                            const Tile<CoordT> &tile) {
  if (anchor_in_tile(mask, coord, tile))
    return true;

  const CircumscribedRadius<CoordT> disk{
      .radius2_ = mask.bounding_disk_.radius2_,
      .origin_ = coord + mask.bounding_disk_.origin_};
  const space_t margin = exact_filter_margin(
      mask.bounding_disk_,
      CircumscribedRadius<CoordT>{.radius2_ = 0., .origin_ = coord},
      tile.c_radius_);
  if (!disk.overlapping_radi(tile.c_radius_, margin).first)
    return false;

  return convex_sets_intersect(
      [&coord, &mask](const CoordT &u) {
        return coord + mask_support(mask, u);
      },
      [&tile](const CoordT &u) { return tile.support(u); },
      disk.origin_ - tile.c_radius_.origin_, margin);
}

// The blueprint meets the displacements B - A, whose support is
// b.support(u) - a.support(-u)
template <Coordinate CoordT>
inline bool tile_pair_in_blueprint_support(const Mask<CoordT> &mask,
                                           const Tile<CoordT> &a,
                                           const Tile<CoordT> &b) {
  return convex_sets_intersect(
      [&mask](const CoordT &u) { return mask_support(mask, u); },
      [&a, &b](const CoordT &u) {
        return b.support(u) - a.support(u.negative());
      },
      mask.bounding_disk_.origin_ - (b.c_radius_.origin_ - a.c_radius_.origin_),
      exact_filter_margin(mask.bounding_disk_, a.c_radius_, b.c_radius_));
}

// A ball (circle, sphere) is its bounding disk. Take an image of the pair in
// the disk that is k >= 2 periods away along an axis (period P, grid spanning P
// + stagger): its displacement d projects beyond P - stagger. If the center c
// projects within P / 2 - stagger, then (d - c) projects beyond P / 2, so d -
// period is in the disk too, and it is shorter (d projects beyond P / 2 as
// well). Stepping down reaches a tested image (k = +1), which edge wrap then
// takes as the closest; likewise for k <= -2. Such a centered circle loses no
// pair at any radius; the radius is still capped below two periods, which
// covers the centered circles that the offset rows of hexagon grids push past P
// - stagger. Both limits are lowered by EXACT_FILTER_REL_TOL times the period,
// like the bounding disk's.
template <Coordinate CoordT>
inline bool ball_blueprint_within_wrap(const Mask<CoordT> &blueprint,
                                       const CoordT &period,
                                       const space_t stagger) {
  const space_t length = std::sqrt(vector_norm2(period));
  const space_t margin = EXACT_FILTER_REL_TOL * length;
  return bounding_disk_within_wrap(blueprint, period, stagger) ||
         (std::isless(
              std::fabs(vector_dot(blueprint.bounding_disk_.origin_, period)) /
                  length,
              length / 2 - stagger - margin) &&
          std::isless(std::sqrt(blueprint.bounding_disk_.radius2_),
                      2 * length - margin));
}
} // namespace sapi

#endif
