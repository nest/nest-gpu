/*
 *  mask_collection.h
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

#ifndef MASK_COLLECTION_H
#define MASK_COLLECTION_H

/**
 * @file mask_collection.h
 * @brief The `MaskCollection` struct: the blueprint, source mask and target
 * mask of one connection call, and the function that builds it.
 *
 * The terms anchor, bounding disk, blueprint, source mask, target mask, node
 * test and tile filters are defined in `mask.h`, the driver and pool nodes and
 * tiles that its queries name in `spatial_communication.h`. The collection
 * forwards its queries to the `Mask` methods, so the connection code asks for
 * "the blueprint overlap of two nodes" or "the source overlap of a tile"
 * without naming the mask. A mask that was not created has the shape `NULL_MS`
 * and is reported by the `has_*` queries. Each thread works on its own copy of
 * the collection, held in a thread-aligned array.
 *
 * @ingroup masks
 */

#include "mask.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief The masks of one connection call: a blueprint and optional source and
 * target masks.
 *
 * The blueprint decides which node pairs are connection candidates and is
 * required for a connection call; the source and target masks only restrict
 * which nodes may be sources or targets.
 *
 * Copyable on purpose: `TAArray::clone` copies it once per thread. Not
 * trivially copyable only through the `InplaceVector` helpers of its masks.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct MaskCollection {
  Mask<CoordT> blueprint_;   /**< Blueprint, built without an origin. */
  Mask<CoordT> source_mask_; /**< Source mask, built with an origin. */
  Mask<CoordT> target_mask_; /**< Target mask, built with an origin. */

  /**
   * @brief Whether a blueprint was created.
   *
   * @return whether `blueprint_` has a shape
   */
  bool has_blueprint() const;

  /**
   * @brief Whether a source mask was created.
   *
   * @return whether `source_mask_` has a shape
   */
  bool has_source_mask() const;

  /**
   * @brief Whether a target mask was created.
   *
   * @return whether `target_mask_` has a shape
   */
  bool has_target_mask() const;

  /**
   * @brief Node test of the blueprint for a driver node and a candidate node.
   *
   * @pre `has_blueprint()`
   * @param a position of the driver node
   * @param b position of the candidate node
   * @return the verdict and the displacement of `Mask::coord_in_mask`
   * @see Mask::coord_in_mask(const CoordT &, const CoordT &) const
   */
  OptDisp<CoordT> blueprint_overlap(const CoordT &a, const CoordT &b) const;

  /**
   * @brief Tile filter of the blueprint for a pair of tiles.
   *
   * @pre `has_blueprint()`
   * @param a tile of the driver nodes
   * @param b tile of the candidate nodes
   * @return whether some pair of their nodes can be within the blueprint
   * @see Mask::tiles_within_mask_range
   */
  bool blueprint_overlap(const Tile<CoordT> &a, const Tile<CoordT> &b) const;

  /**
   * @brief Tile filter of the blueprint placed at a driver node, against a
   * tile.
   *
   * @pre `has_blueprint()`
   * @param a position of the driver node
   * @param b tile of the candidate nodes
   * @return whether the blueprint placed at `a` meets the tile
   * @see Mask::overlap_with_tile_surface(const CoordT &, const Tile<CoordT> &)
   * const
   */
  bool blueprint_overlap(const CoordT &a, const Tile<CoordT> &b) const;

  /**
   * @brief Node test of the source mask.
   *
   * @pre `has_source_mask()`
   * @param c absolute position of the node
   * @return the verdict and the displacement of `Mask::coord_in_mask`
   * @see Mask::coord_in_mask(const CoordT &) const
   */
  OptDisp<CoordT> source_overlap(const CoordT &c) const;

  /**
   * @brief Tile filter of the source mask.
   *
   * @pre `has_source_mask()`
   * @param t tile to test
   * @return whether the overlap level of the tile with the source mask is not
   * `NONE`
   * @see Mask::tile_overlap
   */
  bool source_overlap(const Tile<CoordT> &t) const;

  /**
   * @brief Leaves below a tile that the source mask may overlap.
   *
   * @pre `has_source_mask()`
   * @param t tile to search
   * @return the leaf sub-tiles of `Mask::get_overlapping_leaf_sub_tiles`
   */
  std::deque<const Tile<CoordT> *>
  source_overlapping_leafs(const Tile<CoordT> &t) const;

  /**
   * @brief Node test of the target mask.
   *
   * @pre `has_target_mask()`
   * @param c absolute position of the node
   * @return the verdict and the displacement of `Mask::coord_in_mask`
   * @see Mask::coord_in_mask(const CoordT &) const
   */
  OptDisp<CoordT> target_overlap(const CoordT &c) const;

  /**
   * @brief Tile filter of the target mask.
   *
   * @pre `has_target_mask()`
   * @param t tile to test
   * @return whether the overlap level of the tile with the target mask is not
   * `NONE`
   * @see Mask::tile_overlap
   */
  bool target_overlap(const Tile<CoordT> &t) const;

  /**
   * @brief Leaves below a tile that the target mask may overlap.
   *
   * @pre `has_target_mask()`
   * @param t tile to search
   * @return the leaf sub-tiles of `Mask::get_overlapping_leaf_sub_tiles`
   */
  std::deque<const Tile<CoordT> *>
  target_overlapping_leafs(const Tile<CoordT> &t) const;
};

/**
 * @brief Builds the mask collection of a connection call from the names and
 * parameters of its masks.
 *
 * Each mask whose name is not empty is created by the creator registered under
 * that name in `mc_registry` (`MaskCreator`, `mask_creators.cpp`): the
 * blueprint without an origin, the source and target masks with theirs. A mask
 * with an empty name stays unset.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param blueprint_name shape name of the blueprint, empty for none
 * @param blueprint_params shape parameters of the blueprint
 * @param blueprint_offset offset of the blueprint's anchor from the driver node
 * @param source_mask_name shape name of the source mask, empty for none
 * @param source_mask_origin origin of the source mask
 * @param source_mask_params shape parameters of the source mask
 * @param source_mask_offset offset of the source mask's anchor from its origin
 * @param target_mask_name shape name of the target mask, empty for none
 * @param target_mask_origin origin of the target mask
 * @param target_mask_params shape parameters of the target mask
 * @param target_mask_offset offset of the target mask's anchor from its origin
 * @param mc_registry registry of the mask creators of the dimension
 * @return the collection
 * @throws std::invalid_argument if a name is not registered or `construct_mask`
 * rejects the origin, parameters or offset of a mask
 * @see construct_mask
 */
template <Coordinate CoordT>
inline MaskCollection<CoordT>
create_mask_collection(const std::string &blueprint_name,
                       const std::vector<space_t> &blueprint_params,
                       const std::vector<space_t> &blueprint_offset,
                       const std::string &source_mask_name,
                       const std::vector<space_t> &source_mask_origin,
                       const std::vector<space_t> &source_mask_params,
                       const std::vector<space_t> &source_mask_offset,
                       const std::string &target_mask_name,
                       const std::vector<space_t> &target_mask_origin,
                       const std::vector<space_t> &target_mask_params,
                       const std::vector<space_t> &target_mask_offset,
                       const CreatorRegistry<Mask<CoordT>> &mc_registry) {
  MaskCollection<CoordT> mc;
  if (!blueprint_name.empty())
    mc.blueprint_ = mc_registry.get_creator(blueprint_name)
                        ->create({}, blueprint_params, blueprint_offset);
  if (!source_mask_name.empty())
    mc.source_mask_ = mc_registry.get_creator(source_mask_name)
                          ->create(source_mask_origin, source_mask_params,
                                   source_mask_offset);
  if (!target_mask_name.empty())
    mc.target_mask_ = mc_registry.get_creator(target_mask_name)
                          ->create(target_mask_origin, target_mask_params,
                                   target_mask_offset);
  return mc;
}

template <Coordinate CoordT>
inline bool MaskCollection<CoordT>::has_blueprint() const {
  return blueprint_.shape_ != MASK_SHAPE::NULL_MS;
}

template <Coordinate CoordT>
inline bool MaskCollection<CoordT>::has_source_mask() const {
  return source_mask_.shape_ != MASK_SHAPE::NULL_MS;
}

template <Coordinate CoordT>
inline bool MaskCollection<CoordT>::has_target_mask() const {
  return target_mask_.shape_ != MASK_SHAPE::NULL_MS;
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
MaskCollection<CoordT>::blueprint_overlap(const CoordT &a,
                                          const CoordT &b) const {
  return blueprint_.coord_in_mask(a, b);
}

template <Coordinate CoordT>
inline bool
MaskCollection<CoordT>::blueprint_overlap(const Tile<CoordT> &a,
                                          const Tile<CoordT> &b) const {
  return blueprint_.tiles_within_mask_range(a, b);
}

template <Coordinate CoordT>
inline bool
MaskCollection<CoordT>::blueprint_overlap(const CoordT &a,
                                          const Tile<CoordT> &b) const {
  return blueprint_.overlap_with_tile_surface(a, b);
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
MaskCollection<CoordT>::source_overlap(const CoordT &c) const {
  return source_mask_.coord_in_mask(c);
}

template <Coordinate CoordT>
inline bool
MaskCollection<CoordT>::source_overlap(const Tile<CoordT> &t) const {
  return source_mask_.tile_overlap(t) != OVERLAP_LEVEL::NONE;
}

template <Coordinate CoordT>
inline std::deque<const Tile<CoordT> *>
MaskCollection<CoordT>::source_overlapping_leafs(const Tile<CoordT> &t) const {
  return source_mask_.get_overlapping_leaf_sub_tiles(t);
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
MaskCollection<CoordT>::target_overlap(const CoordT &c) const {
  return target_mask_.coord_in_mask(c);
}

template <Coordinate CoordT>
inline bool
MaskCollection<CoordT>::target_overlap(const Tile<CoordT> &t) const {
  return target_mask_.tile_overlap(t) != OVERLAP_LEVEL::NONE;
}

template <Coordinate CoordT>
inline std::deque<const Tile<CoordT> *>
MaskCollection<CoordT>::target_overlapping_leafs(const Tile<CoordT> &t) const {
  return target_mask_.get_overlapping_leaf_sub_tiles(t);
}
} // namespace sapi

#endif
