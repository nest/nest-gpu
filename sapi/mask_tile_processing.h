/*
 *  mask_tile_processing.h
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

#ifndef MASK_TILE_PROCESSING_H
#define MASK_TILE_PROCESSING_H

/**
 * @file mask_tile_processing.h
 * @brief Tile-level mask processing: which pairs of tiles and leaves can hold
 * connected nodes, and which nodes of a tile pass the source or target mask.
 *
 * The functions form the first stage of connection generation, from the
 * outermost level inward:
 * - `compute_distributed_tile_overlap` runs the two sides of the overlap, the
 *   local source tiles against the tiles of every rank (`side_overlap`) and
 *   the local target tiles against the source tiles of every rank, with the
 *   inverted roles;
 * - `distributed_overlap` takes one rank at a time, `rank_pair_overlap` one
 *   source tile at a time against the tiles of that rank, and
 *   `tile_pair_overlap` one pair of tiles, testing the blueprint against each
 *   edge-wrap image of the pool tile (`shift_blueprints`);
 * - `insert_leaf_tiles_within_range` descends the split levels of a tile pair
 *   in OpenMP tasks and `insert_overlapping_leaf_pairs` records the pairs of
 *   leaves within the blueprint's range;
 * - `aggregate_tile_set_info` and `check_insert_node_coord_pairs` then
 *   collect, for the leaves that appear in a leaf pair, the nodes that pass
 *   the source or target mask, ready for the payload of
 *   `prepare_data_payload` (`payload_preparation.h`).
 *
 * The tile tests are one-sided prefilters: a rejected tile or leaf pair holds
 * no connection, while an accepted one only costs node tests, and the per-pair
 * node test of the connection loops decides each connection. The mask
 * queries they call (`tiles_within_mask_range`, `source_overlap`,
 * `target_overlap`, `blueprint_overlap`) are defined by `Mask` (`mask.h`) and
 * `MaskCollection` (`mask_collection.h`); the results are stored in the
 * containers of `mask_containers.h`. The driver and pool tiles of the tile
 * pairs, and the two sides of `compute_distributed_tile_overlap`, are defined
 * in `spatial_communication.h`. There is no `try`, `catch` or `throw` in
 * the OpenMP regions and tasks of this file: inputs are validated by the
 * callers before the regions, and only asserts state what the validation
 * established.
 *
 * @ingroup masks
 */

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "dispatch.h"
#include "enum_store.h"
#include "grid_neighborhood.h"
#include "mask_containers.h"
#include "node_containers.h"
#include "payload_preparation.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Whether a tile can be rejected because it does not overlap the source
 * or the target mask of its side.
 *
 * With `inverted_source_target` false the tile is tested against the source
 * mask, otherwise against the target mask. A filter that is switched off
 * rejects nothing.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` to test against the target mask
 * @tparam filter_source whether the source mask filters (the collection holds
 *         one)
 * @tparam filter_target whether the target mask filters (the collection holds
 *         one)
 * @param tile the tile to test
 * @param mask_collection the masks to test against, the calling thread's copy
 * @return `true` if the tile does not overlap the mask of the selected side;
 *         always `false` when that side's filter is off
 * @ingroup masks
 */
template <Coordinate CoordT, bool inverted_source_target, bool filter_source,
          bool filter_target>
inline bool no_overlap(const Tile<CoordT> &tile,
                       const MaskCollection<CoordT> *const mask_collection) {
  if constexpr (inverted_source_target) {
    if constexpr (filter_target) {
      return !mask_collection->target_overlap(tile);
    } else {
      return false;
    }
  } else {
    if constexpr (filter_source) {
      return !mask_collection->source_overlap(tile);
    } else {
      return false;
    }
  }
}

/**
 * @brief Selects the blueprint of a tile pair test.
 *
 * For an edge-wrap image it is the blueprint moved by `-k` (see
 * `shift_blueprints`), which the tests of the image read, otherwise the
 * calling thread's copy of the blueprint. The choice is made at compile time.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam shifted `true` for an edge-wrap image of the pool tile
 * @param mc_array per-thread mask collections
 * @param shifted_blueprint the moved blueprint of the image; read only when
 *        `shifted` is `true`
 * @return the blueprint to test with
 * @ingroup masks
 */
template <Coordinate CoordT, bool shifted>
inline const Mask<CoordT> &
tile_pair_blueprint(const TAArray<MaskCollection<CoordT>> &mc_array,
                    const Mask<CoordT> *const shifted_blueprint) {
  if constexpr (shifted)
    return *shifted_blueprint;
  else
    return mc_array.get_local_thread_item()->blueprint_;
}

/**
 * @brief Records the leaf pairs within the blueprint's range between the
 * leaf sub-tiles of a driver and a pool tile.
 *
 * Every pair of a driver sub-tile in `d_st_ok` and a pool sub-tile in
 * `p_st_ok` is tested with `tiles_within_mask_range`. The pairs within range
 * are collected first and inserted under one acquisition of the tile pair's
 * lock, instead of locking once per pair. A pair enters
 * `tpi.aggregated_leaf_pairs_` as local leaf index, then remote leaf index
 * (the driver's leaf is local unless `inverted_source_target`, where the
 * pool's is), with the bit `image_index` set in the pair's bit mask.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` if the pool tile is the local one
 * @param[in,out] tpi tile pair information whose leaf pairs are extended
 * @param driver driver tile, whose sub-tiles are leaves
 * @param pool pool tile, whose sub-tiles are leaves
 * @param blueprint the blueprint to test with, moved by `-k` for an image
 * @param image_index index of the edge-wrap image of the pool tile (0 for the
 *        tile itself)
 * @param d_st_ok bit mask of the driver sub-tiles that passed their mask, one
 *        bit per position in `driver.sub_tiles_`
 * @param p_st_ok bit mask of the pool sub-tiles that passed their mask, one
 *        bit per position in `pool.sub_tiles_`
 * @pre The sub-tiles of both tiles are leaves with a leaf index (asserted for
 * the pairs inserted).
 * @see insert_leaf_tiles_within_range
 * @ingroup masks
 */
template <Coordinate CoordT, bool inverted_source_target>
void insert_overlapping_leaf_pairs(
    TilePairInfo<CoordT> &tpi, const Tile<CoordT> &driver,
    const Tile<CoordT> &pool, const Mask<CoordT> &blueprint,
    const shift_t image_index, const uint64_t d_st_ok, const uint64_t p_st_ok) {
  std::vector<std::pair<tileidx_t, tileidx_t>> overlapping_pairs;
  for (std::size_t d_st = 0; d_st < driver.sub_tiles_.size(); ++d_st) {
    if (!(d_st_ok >> d_st & 1))
      continue;

    const auto &d_leaf = driver.sub_tiles_[d_st];
    for (std::size_t p_st = 0; p_st < pool.sub_tiles_.size(); ++p_st) {
      const auto &p_leaf = pool.sub_tiles_[p_st];
      if (!(p_st_ok >> p_st & 1) ||
          !blueprint.tiles_within_mask_range(d_leaf, p_leaf))
        continue;

      assert(d_leaf.sub_tiles_.empty() && p_leaf.sub_tiles_.empty() &&
             0 <= d_leaf.index_ && 0 <= p_leaf.index_);
      if constexpr (inverted_source_target)
        overlapping_pairs.emplace_back(p_leaf.index_, d_leaf.index_);
      else
        overlapping_pairs.emplace_back(d_leaf.index_, p_leaf.index_);
    }
  }

  if (overlapping_pairs.empty())
    return;

  OmpLockGuard<CoordT> g(tpi.leaf_pairs_lock_);
  for (const auto &[local_leaf, remote_leaf] : overlapping_pairs)
    tpi.aggregated_leaf_pairs_[local_leaf][remote_leaf] |= 1 << image_index;
}

/**
 * @brief Descends the split levels of a tile pair and records the pairs of
 * leaves within the blueprint's range.
 *
 * The pair of tiles is already known to be within range. With 0 splits the
 * tiles are leaves and the pair is recorded directly. Otherwise the
 * sub-tiles of each tile are first tested once against the source or target
 * mask of their side (the driver is always the source population's tile and
 * the pool the target population's, on both the source side and the inverted
 * target side; without filtering every bit is set) and a tile with no passing
 * sub-tile ends the descent. The sub-tile pairs that pass and are within the
 * blueprint's range are then followed in OpenMP tasks one split level down;
 * one level above the leaves the leaf pairs are collected and recorded by
 * `insert_overlapping_leaf_pairs` instead. The recorded leaf pairs carry one
 * bit per image, `1 << image_index`. The tasks are not waited for here: they
 * complete with the caller's task group.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` if the pool tile is the local one
 * @tparam filter_source whether the source mask filters
 * @tparam filter_target whether the target mask filters
 * @tparam shifted `true` if the pool tile stands for an edge-wrap image of
 *         it, tested with the blueprint moved by `-k` (`shifted_blueprint`,
 *         read by every task of the image); the pool's sub-tiles are the
 *         unshifted ones, where its nodes are, so the target filter applies to
 *         them as well
 * @param[in,out] tpi tile pair information whose leaf pairs are extended
 * @param driver driver tile (or sub-tile)
 * @param pool pool tile (or sub-tile)
 * @param mc_array per-thread mask collections: the calling thread's copy
 *        gives the source and target masks and, unless `shifted`, the
 *        blueprint
 * @param shifted_blueprint the blueprint moved by `-k`, read only when
 *        `shifted` is `true`
 * @param image_index index of the edge-wrap image of the pool tile (0 for the
 *        tile itself)
 * @param splits number of split levels below the given tiles
 * @pre Both tiles have the same number of sub-tiles, at most 64 when they have
 * any (asserted), and are split `splits` levels deep; tiles without sub-tiles
 * are leaves and require 0 splits (asserted).
 * @see tile_pair_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool inverted_source_target, bool filter_source,
          bool filter_target, bool shifted>
void insert_leaf_tiles_within_range(
    TilePairInfo<CoordT> &tpi, const Tile<CoordT> &driver,
    const Tile<CoordT> &pool, const TAArray<MaskCollection<CoordT>> &mc_array,
    const Mask<CoordT> *const shifted_blueprint, const shift_t image_index,
    const split_t splits) {
  assert(driver.sub_tiles_.size() == pool.sub_tiles_.size());

  // Only entered when the first call already gets leaves, i.e. on a grid with
  // 0 splits; when splits > 0 the recursion stops one level above the leaves
  // in insert_overlapping_leaf_pairs
  if (driver.sub_tiles_.empty()) {
    assert(splits == 0 && 0 <= pool.index_ && 0 <= driver.index_);

    const auto local_leaf =
        inverted_source_target ? pool.index_ : driver.index_;
    const auto remote_leaf =
        inverted_source_target ? driver.index_ : pool.index_;
    OmpLockGuard<CoordT> g(tpi.leaf_pairs_lock_);
    tpi.aggregated_leaf_pairs_[local_leaf][remote_leaf] |= 1 << image_index;
  } else {
    assert(0 < splits);
    const auto d_st_count = driver.sub_tiles_.size();
    const auto d_sub_tiles = driver.sub_tiles_.data();
    const auto p_st_count = pool.sub_tiles_.size();
    const auto p_sub_tiles = pool.sub_tiles_.data();
    const auto rem_splits = static_cast<split_t>(splits - 1);

    // Sub-tiles passing their mask, one bit per position in sub_tiles_, so
    // each sub-tile is tested once instead of once per pair. The driver is
    // always the source tile and the pool the target tile, on both the source
    // and the (inverted) target side, see tile_pair_overlap callers. Without
    // source/target filtering no_overlap is false and the bits are all set.
    // For an edge-wrap image the pool sub-tiles are the unshifted ones, where
    // the pool's nodes are, so the target filter applies to them as well.
    assert(d_st_count <= 64 && p_st_count <= 64);
    const auto mask_collection = mc_array.get_local_thread_item();
    uint64_t d_st_ok = 0, p_st_ok = 0;
    for (std::size_t st = 0; st < d_st_count; ++st)
      d_st_ok |= static_cast<uint64_t>(
                     !no_overlap<CoordT, false, filter_source, filter_target>(
                         d_sub_tiles[st], mask_collection))
                 << st;
    for (std::size_t st = 0; st < p_st_count; ++st)
      p_st_ok |= static_cast<uint64_t>(
                     !no_overlap<CoordT, true, filter_source, filter_target>(
                         p_sub_tiles[st], mask_collection))
                 << st;

    if (0 == d_st_ok || 0 == p_st_ok)
      return;

    if (rem_splits == 0) {
      insert_overlapping_leaf_pairs<CoordT, inverted_source_target>(
          tpi, driver, pool,
          tile_pair_blueprint<CoordT, shifted>(mc_array, shifted_blueprint),
          image_index, d_st_ok, p_st_ok);
      return;
    }

#pragma omp taskloop collapse(2) num_tasks(strict : 4)                         \
    nogroup mergeable default(none) shared(tpi, mc_array)                      \
    firstprivate(d_st_count, d_sub_tiles, p_st_count, p_sub_tiles,             \
                     shifted_blueprint, image_index, rem_splits, d_st_ok,      \
                     p_st_ok)
    for (std::size_t d_st = 0; d_st < d_st_count; ++d_st) {
      for (std::size_t p_st = 0; p_st < p_st_count; ++p_st) {
        if ((d_st_ok >> d_st & 1) && (p_st_ok >> p_st & 1) &&
            tile_pair_blueprint<CoordT, shifted>(mc_array, shifted_blueprint)
                .tiles_within_mask_range(d_sub_tiles[d_st],
                                         p_sub_tiles[p_st])) {
          insert_leaf_tiles_within_range<CoordT, inverted_source_target,
                                         filter_source, filter_target, shifted>(
              tpi, d_sub_tiles[d_st], p_sub_tiles[p_st], mc_array,
              shifted_blueprint, image_index, rem_splits);
        }
      }
    }
  }
}

/**
 * @brief Builds the blueprint moved by `-k` for each image displacement `k`
 * of a pool position.
 *
 * An edge-wrap image of a pool tile is the tile moved by the displacement `k`,
 * and the image test is `B0 + k - A - anchor`, where `A` is the driver tile,
 * `B0` the pool tile and `anchor` the blueprint's anchor. Since
 * `B0 + k - A - anchor = B0 - A - (anchor - k)`, a copy of the blueprint with
 * `anchor_` and `bounding_disk_.origin_` both moved by `-k`, tested against
 * the pool's own tree, answers the image test. Every blueprint query reads the
 * anchor only through those two fields, so the mask geometry is unchanged.
 * Slot 0, the unshifted tile, is left default constructed.
 *
 * The moved blueprints belong to one connection call:
 * `compute_distributed_tile_overlap` clears them when its tile overlap is
 * done, before a call with another blueprint builds new ones.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[out] shifted_blueprints one blueprint per displacement, resized to
 *        the number of displacements
 * @param blueprint the blueprint to move
 * @param displacements the image displacements of the pool position, slot 0
 *        being the identity
 * @ingroup masks
 */
template <Coordinate CoordT>
void shift_blueprints(std::vector<Mask<CoordT>> &shifted_blueprints,
                      const Mask<CoordT> &blueprint,
                      const std::vector<CoordT> &displacements) {
  shifted_blueprints.resize(displacements.size());
  for (std::size_t image = 1; image < displacements.size(); ++image) {
    Mask<CoordT> &shifted = shifted_blueprints[image];
    shifted = blueprint;
    shifted.anchor_ = blueprint.anchor_ - displacements[image];
    shifted.bounding_disk_.origin_ =
        blueprint.bounding_disk_.origin_ - displacements[image];
  }
}

/**
 * @brief Finds the leaf pairs within the blueprint's range between a driver
 * tile and a pool tile, over every image of the pool tile when the grid wraps.
 *
 * The driver tile is split to `splits` levels. Without `edge_wrap`, the pool
 * tile is tested against the driver with the blueprint; if it overlaps, the
 * pool is split and `insert_leaf_tiles_within_range` records the leaf pairs.
 * With `edge_wrap`, the pool position's image displacements give one test per
 * image: the image `k` is the pool tile itself tested with the blueprint moved
 * by `-k` (`shift_blueprints`). The moved blueprints depend on the pool
 * position only, so the first tile pair that needs them builds them for every
 * driver and both sides, under the position's `image_lock_` (not
 * `tile_lock_`, which is held for whole lazy tree splits); they stay until the
 * call's tile overlap is done. Image 0 is the pool tile with the thread's
 * blueprint. The pool tile is split only when some image passes, and each
 * passing image is followed in its own OpenMP task, which completes with the
 * caller's task group. The tile splits run under the position's `tile_lock_`.
 * The leaf pairs carry one bit per image.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam edge_wrap whether the grid wraps at its edges
 * @tparam inverted_source_target `true` if the pool tile is the local one
 * @tparam filter_source whether the source mask filters
 * @tparam filter_target whether the target mask filters
 * @param[out] tpi tile pair information; its image displacements point at the
 *        pool position's and its leaf pairs are filled
 * @param driver_tile_pos position of the driver tile
 * @param pool_tile_pos position of the pool tile
 * @param mc_array per-thread mask collections
 * @param splits number of split levels of the tiles
 * @pre `tpi` has no leaf pairs yet, and the pool position has at least the
 * identity displacement; with `edge_wrap` it has at most `max_tile_images`
 * displacements, which fit one bit each in the leaf pair bit mask (both
 * asserted).
 * @see rank_pair_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool edge_wrap, bool inverted_source_target,
          bool filter_source, bool filter_target>
void tile_pair_overlap(TilePairInfo<CoordT> &tpi,
                       const TilePosition<CoordT> &driver_tile_pos,
                       const TilePosition<CoordT> &pool_tile_pos,
                       const TAArray<MaskCollection<CoordT>> &mc_array,
                       const split_t splits) {
  assert(tpi.aggregated_leaf_pairs_.empty() &&
         !pool_tile_pos.image_displacements_.empty());

  const auto mask_collection = mc_array.get_local_thread_item();
  tpi.image_displacements_ = std::addressof(pool_tile_pos.image_displacements_);

#pragma omp taskgroup
  {
    OmpLockGuard<CoordT> g(driver_tile_pos.tile_lock_);
    driver_tile_pos.tile_.split(splits, false);
  }

  if constexpr (edge_wrap) {
    // One bit per image in the leaf pair bitmask
    static_assert(
        max_tile_images<CoordT>() <
        static_cast<std::size_t>(std::numeric_limits<count_t>::digits));
    assert(pool_tile_pos.image_displacements_.size() <=
           max_tile_images<CoordT>());
    const shift_t total_images =
        static_cast<shift_t>(pool_tile_pos.image_displacements_.size());

    // Build the moved blueprints once per pool position
    {
      OmpLockGuard<CoordT> g(pool_tile_pos.image_lock_);
      if (pool_tile_pos.shifted_blueprints_.empty())
        shift_blueprints(pool_tile_pos.shifted_blueprints_,
                         mask_collection->blueprint_,
                         pool_tile_pos.image_displacements_);
    }

    bool pool_split = false;
    for (shift_t image_index = 0; image_index < total_images; ++image_index) {
      const bool is_shifted = 0 < image_index;
      const Mask<CoordT> &shifted =
          pool_tile_pos
              .shifted_blueprints_[static_cast<std::size_t>(image_index)];

      if (!(is_shifted ? shifted : mask_collection->blueprint_)
               .tiles_within_mask_range(driver_tile_pos.tile_,
                                        pool_tile_pos.tile_))
        continue;

      if (!pool_split) {
#pragma omp taskgroup
        {
          OmpLockGuard<CoordT> g(pool_tile_pos.tile_lock_);
          pool_tile_pos.tile_.split(splits, false);
        }
        pool_split = true;
      }

      if (is_shifted) {
        const Mask<CoordT> *const shifted_blueprint = &shifted;
#pragma omp task default(none)                                                 \
    shared(tpi, driver_tile_pos, pool_tile_pos, mc_array)                      \
    firstprivate(shifted_blueprint, image_index, splits)
        insert_leaf_tiles_within_range<CoordT, inverted_source_target,
                                       filter_source, filter_target, true>(
            tpi, driver_tile_pos.tile_, pool_tile_pos.tile_, mc_array,
            shifted_blueprint, image_index, splits);
      } else {
#pragma omp task default(none)                                                 \
    shared(tpi, driver_tile_pos, pool_tile_pos, mc_array) firstprivate(splits)
        insert_leaf_tiles_within_range<CoordT, inverted_source_target,
                                       filter_source, filter_target, false>(
            tpi, driver_tile_pos.tile_, pool_tile_pos.tile_, mc_array, nullptr,
            0, splits);
      }
    }
  } else {
    if (!mask_collection->blueprint_overlap(driver_tile_pos.tile_,
                                            pool_tile_pos.tile_))
      return;

#pragma omp taskgroup
    {
      OmpLockGuard<CoordT> g(pool_tile_pos.tile_lock_);
      pool_tile_pos.tile_.split(splits, false);
    }

    insert_leaf_tiles_within_range<CoordT, inverted_source_target,
                                   filter_source, filter_target, false>(
        tpi, driver_tile_pos.tile_, pool_tile_pos.tile_, mc_array, nullptr,
        0, // the first image in the image vector is never shifted
        splits);
  }
}

/**
 * @brief Collects the nodes of a leaf that belong to a node sequence and lie
 * in a mask.
 *
 * The leaf's node coordinates are stored as one sorted, contiguous vector per
 * node sequence (`indexed_coord_col`). Each vector's index range is joined with
 * `node_sequence` (`join_sequences`), and the nodes of the joint range are
 * appended as views, in index order, if their coordinate is in the mask (all
 * of them if `ignore_mask`). A node population is found in a leaf only by this
 * intersection of index ranges, and node indexes are unique per rank across
 * the populations of a grid, so at most one vector matches (asserted).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam ignore_mask `true` to take every node of the sequence without
 *         testing the mask
 * @param[out] node_coord_pairs views of the selected node coordinates
 * @param indexed_coord_col the coordinate vectors of the leaf
 * @param mask the mask to test the nodes with (`coord_in_mask`)
 * @param node_sequence the nodes of the population to select
 * @pre `node_coord_pairs` is empty and `indexed_coord_col` is not (asserted),
 * and each of its vectors is not empty (asserted).
 * @see aggregate_tile_set_info
 * @ingroup masks
 */
template <Coordinate CoordT, bool ignore_mask>
void check_insert_node_coord_pairs(
    FilteredIndexedCoordinates<CoordT> &node_coord_pairs,
    const IndexedCoordCollection<CoordT> &indexed_coord_col,
    const Mask<CoordT> &mask, const NodeSequence &node_sequence) {
  static_assert(std::is_trivially_copyable_v<IndexedCoordView<CoordT>>);
  assert(node_coord_pairs.empty() && !indexed_coord_col.empty());

  nodeidx_t sequences_found = 0;
  for (const auto &coord_vec : indexed_coord_col) {
    assert(!coord_vec.empty());

    // Taking into account the fact that vectors within
    // the coord_vec are sorted by coord index and contiguous
    // a quick jointure computation can be performed
    const nodeidx_t first_index = coord_vec.cbegin()->first;
    const auto jointure = join_sequences(
        NodeSequence(first_index, static_cast<nodeidx_t>(coord_vec.size())),
        node_sequence);

    if (jointure.second < 1)
      continue;

    // Due to how sequences are stored in the distributed tiled node sequence
    // map there is no apriori of which subsequence is stored in each leaf
    // however during mask tile processing at most one subsequence should match
    ++sequences_found;
    assert(0 < jointure.second);
    node_coord_pairs.reserve(static_cast<std::size_t>(jointure.second));

    const auto skip = jointure.first - first_index;
    assert(0 <= skip &&
           std::cmp_less_equal(skip + jointure.second, coord_vec.size()));
    const auto coord_it = coord_vec.begin() + skip;

    if constexpr (ignore_mask) {
      for (nodeidx_t index = 0; index < jointure.second; ++index)
        node_coord_pairs.emplace_back(coord_it + index);
    } else {
      for (nodeidx_t index = 0; index < jointure.second; ++index) {
        if (mask.coord_in_mask((coord_it + index)->second).first)
          node_coord_pairs.emplace_back(coord_it + index);
      }
    }
  }

  assert(sequences_found <= 1);
}

/**
 * @brief Collects the nodes of a local tile's leaves that are in a leaf pair
 * and pass the mask of the local side.
 *
 * The leaves are those that appear as local leaves in the leaf pairs of
 * `tpi_vec`. For each of them, in OpenMP tasks, `check_insert_node_coord_pairs`
 * selects the nodes of `node_sequence` in the source mask (in the target mask
 * if `inverted_source_target`; every node if that filter is off). Leaves with
 * no selected node are dropped. If any leaf remains, the tile counts are
 * added to `tsi` atomically (valid tiles, valid leaves, nodes) and the leaves
 * are stored in `fnc` under `source_tile_idx` (in a critical section).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` if the local tile is on the target
 *         side
 * @tparam filter_source whether the source mask filters
 * @tparam filter_target whether the target mask filters
 * @param[in,out] tsi counters of the valid tiles, leaves and nodes
 * @param[in,out] fnc the selected nodes by tile and leaf
 * @param tpi_vec the tile pair information of the local tile against every
 *        tile of one partner rank
 * @param leaf_node_col the node coordinates of the local tile, by leaf index
 * @param mc_array per-thread mask collections
 * @param node_sequence the nodes of the local population in the tile
 * @param source_tile_idx index of the local tile
 * @pre `tpi_vec` is complete and unique to the pair of ranks: the local tile
 * was checked against all tiles of the partner rank. `leaf_node_col` is not
 * empty (asserted).
 * @see rank_pair_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool inverted_source_target, bool filter_source,
          bool filter_target>
void aggregate_tile_set_info(
    TileSetInfo<CoordT> &tsi, FilteredTileNodeCollection<CoordT> &fnc,
    const std::vector<std::pair<tileidx_t, TilePairInfo<CoordT>>> &tpi_vec,
    const LeafNodeCollection<CoordT> &leaf_node_col,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const NodeSequence &node_sequence, const tileidx_t source_tile_idx) {
  assert(!leaf_node_col.empty());

  FilteredLeafNodeCollection<CoordT> checked_leaves;

  // At most all the leaves will be used
  checked_leaves.reserve(leaf_node_col.size());

  for (const auto &tpi_pair : tpi_vec)
    for (const auto &leaf_map : tpi_pair.second.aggregated_leaf_pairs_)
      checked_leaves.emplace(leaf_map.first,
                             FilteredIndexedCoordinates<CoordT>());

#pragma omp taskgroup
  for (auto leaf_it = checked_leaves.begin(); leaf_it != checked_leaves.end();
       ++leaf_it) {
    const auto ncv_it = leaf_node_col.cbegin() + leaf_it->first;
    assert(ncv_it != leaf_node_col.cend());

    if (ncv_it->empty())
      continue;

#pragma omp task default(none) shared(mc_array)                                \
    firstprivate(leaf_it, node_sequence, ncv_it)
    {
      if constexpr (inverted_source_target) {
        check_insert_node_coord_pairs<CoordT, !filter_target>(
            leaf_it->second, *ncv_it,
            mc_array.get_local_thread_item()->target_mask_, node_sequence);
      } else {
        check_insert_node_coord_pairs<CoordT, !filter_source>(
            leaf_it->second, *ncv_it,
            mc_array.get_local_thread_item()->source_mask_, node_sequence);
      }
    }
  }

  nodeidx_t total_nodes = 0;
  auto check_it = checked_leaves.cbegin();
  const auto check_end = checked_leaves.cend();
  while (check_it != check_end) {
    if (check_it->second.empty())
      check_it = checked_leaves.erase(check_it);
    else
      total_nodes += static_cast<nodeidx_t>((*check_it++).second.size());
  }

  if (checked_leaves.empty())
    return;
  assert(0 < total_nodes);

#pragma omp atomic
  ++tsi.valid_tiles_;
#pragma omp atomic
  tsi.valid_leaves_ += static_cast<tileidx_t>(checked_leaves.size());
#pragma omp atomic
  tsi.total_node_count_ += total_nodes;

#pragma omp critical(sapi_filtered_coords)
  {
    [[maybe_unused]] const auto emplace_res =
        fnc.emplace(source_tile_idx, std::move(checked_leaves)).second;
    assert(emplace_res);
  }
}

/**
 * @brief Computes the tile pairs and the nodes to send for the local tiles of
 * one side against the tiles of one partner rank.
 *
 * Each local tile of `tns_source` that passes its mask filter is paired with
 * every tile of `tns_target` that passes the filter of the other side (and, if
 * `only_neighborhood`, is in the tile's neighborhood). A source tile that
 * passes gets an entry in `rpi.tile_pairs_set_` even if none of its target
 * tiles does. Each pair is processed by `tile_pair_overlap` in an OpenMP task;
 * with `inverted_source_target` the roles are swapped, so the driver is
 * still the tile of the source population. When all of a tile's pairs are done,
 * `aggregate_tile_set_info` selects its nodes. Finally the payload of the
 * selected nodes is prepared with `prepare_data_payload`, if requested.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam edge_wrap whether the grid wraps at its edges
 * @tparam only_neighborhood whether to test only the tiles in the
 *         neighborhood of the tile
 * @tparam inverted_source_target `true` if the local tiles are on the target
 *         side
 * @tparam filter_source whether the source mask filters
 * @tparam filter_target whether the target mask filters
 * @param[out] rpi tile pairs, selected nodes and sender payload for the
 *        partner rank
 * @param tns_source the local tiles of the side and their node sequences
 * @param tns_target the partner rank's tiles and their node sequences
 * @param tile_grid the tile grid
 * @param grid_node_col the node coordinates of the grid, by tile and leaf
 * @param mc_array per-thread mask collections
 * @param prepare_payload whether to prepare the data payload of the selected
 *        nodes
 * @pre `rpi` has no tile pairs yet and `tns_target` is not empty (asserted).
 * @see distributed_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool edge_wrap, bool only_neighborhood,
          bool inverted_source_target, bool filter_source, bool filter_target>
void rank_pair_overlap(RankPairInfo<CoordT> &rpi,
                       const TileIdxNodeSequenceMap &tns_source,
                       const TileIdxNodeSequenceMap &tns_target,
                       const TileGrid<CoordT> &tile_grid,
                       const GridNodeCollection<CoordT> &grid_node_col,
                       const TAArray<MaskCollection<CoordT>> &mc_array,
                       const bool prepare_payload) {
  assert(rpi.tile_pairs_set_.tile_pairings_.empty() && !tns_target.empty());

  const auto mask_collection = mc_array.get_local_thread_item();

  rpi.tile_pairs_set_.tile_pairings_.reserve(tns_source.size());

#pragma omp taskgroup
  for (const auto &[source_tile_index, source_node_sequence] : tns_source) {
    const auto source_tile_pos =
        tile_grid.positions_.cbegin() + source_tile_index;

    if (no_overlap<CoordT, inverted_source_target, filter_source,
                   filter_target>(source_tile_pos->tile_, mask_collection))
      continue;

    bool valid_tiles = false;
    const auto source_pair = &rpi.tile_pairs_set_.tile_pairings_.emplace_back(
        source_tile_index,
        std::vector<std::pair<tileidx_t, TilePairInfo<CoordT>>>());
    source_pair->second.reserve(tns_target.size());

#pragma omp taskgroup
    for (const auto &[target_tile_index, target_node_sequence] : tns_target) {
      if constexpr (only_neighborhood) {
        if (!source_tile_pos->in_neighborhood(target_tile_index, edge_wrap))
          continue;
      }

      const auto target_tile_pos =
          tile_grid.positions_.cbegin() + target_tile_index;

      if (no_overlap<CoordT, !inverted_source_target, filter_source,
                     filter_target>(target_tile_pos->tile_, mask_collection))
        continue;

      const auto target_pair = &source_pair->second.emplace_back(
          target_tile_index, TilePairInfo<CoordT>());
      valid_tiles = true;

#pragma omp task default(none) shared(mc_array, tile_grid)                     \
    firstprivate(target_pair, source_tile_pos, target_tile_pos)
      {
        if constexpr (inverted_source_target) {
          tile_pair_overlap<CoordT, edge_wrap, inverted_source_target,
                            filter_source, filter_target>(
              target_pair->second, *target_tile_pos, *source_tile_pos, mc_array,
              tile_grid.splits_);
        } else {
          tile_pair_overlap<CoordT, edge_wrap, inverted_source_target,
                            filter_source, filter_target>(
              target_pair->second, *source_tile_pos, *target_tile_pos, mc_array,
              tile_grid.splits_);
        }
      }
    }

    if (valid_tiles) {
      const auto tile_nc_it = grid_node_col.begin() + source_tile_index;
      assert(tile_nc_it != grid_node_col.end());

#pragma omp task default(none) shared(rpi, mc_array)                           \
    firstprivate(source_pair, tile_nc_it, source_node_sequence)
      aggregate_tile_set_info<CoordT, inverted_source_target, filter_source,
                              filter_target>(
          rpi.tile_pairs_set_, rpi.sender_info_.filtered_coords_,
          source_pair->second, *tile_nc_it, mc_array, source_node_sequence,
          source_pair->first);
    }
  }

  if (prepare_payload)
    prepare_data_payload(rpi.sender_info_, rpi.tile_pairs_set_);
}

/**
 * @brief Runs `rank_pair_overlap` against every rank that holds tiles of the
 * other population.
 *
 * Creates an entry of `rpi_map` for each partner rank of `dist_tns_target`
 * (when `only_neighborhood`, only the local rank and the ranks in the grid
 * neighborhood) and processes it in an OpenMP task. The payload is prepared
 * for remote partners, whose data must be sent, and for the local rank only if
 * forced (for testing purposes).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam edge_wrap whether the grid wraps at its edges
 * @tparam only_neighborhood whether to test only the ranks and tiles in the
 *         neighborhood
 * @tparam inverted_source_target `true` if the local tiles are on the target
 *         side
 * @tparam filter_source whether the source mask filters
 * @tparam filter_target whether the target mask filters
 * @param[out] rpi_map per partner rank, the information of the rank pair
 * @param tns_source the local tiles of the side and their node sequences
 * @param dist_tns_target the tiles and node sequences of every rank
 * @param tile_grid the tile grid
 * @param grid_neighborhood the rank neighborhood of the grid
 * @param grid_node_col the node coordinates of the grid, by tile and leaf
 * @param mc_array per-thread mask collections
 * @param force_prepare_payload whether to prepare the payload also for the
 *        local rank
 * @pre `rpi_map` is empty, and `tns_source` and `grid_node_col` are not
 * (asserted).
 * @see side_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool edge_wrap, bool only_neighborhood,
          bool inverted_source_target, bool filter_source, bool filter_target>
void distributed_overlap(
    std::unordered_map<vp_t, RankPairInfo<CoordT>> &rpi_map,
    const TileIdxNodeSequenceMap &tns_source,
    const DistributedTiledNodeSequenceMap &dist_tns_target,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood,
    const GridNodeCollection<CoordT> &grid_node_col,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const bool force_prepare_payload) {
  assert(rpi_map.empty() && !tns_source.empty() && !grid_node_col.empty());

  for (auto tns_target_it = dist_tns_target.cbegin();
       tns_target_it != dist_tns_target.cend(); ++tns_target_it) {
    const auto is_remote =
        tns_target_it->first != grid_neighborhood.local_rank_;
    if constexpr (only_neighborhood) {
      if (is_remote &&
          !grid_neighborhood.in_neighborhood(tns_target_it->first, edge_wrap))
        continue;
    }

    const auto [emplace_it, success] =
        rpi_map.emplace(tns_target_it->first, RankPairInfo<CoordT>());
    assert(success);

#pragma omp task default(none)                                                 \
    shared(tns_source, tile_grid, grid_node_col, mc_array)                     \
    firstprivate(emplace_it, tns_target_it, force_prepare_payload, is_remote)
    rank_pair_overlap<CoordT, edge_wrap, only_neighborhood,
                      inverted_source_target, filter_source, filter_target>(
        emplace_it->second, tns_source, tns_target_it->second, tile_grid,
        grid_node_col, mc_array, force_prepare_payload || is_remote);
  }
}

/**
 * @brief Runs one side of the distributed overlap: the local rank's tiles of
 * `tns_source` against the tiles of `dist_tns_target` on every rank.
 *
 * With `inverted_source_target` the two populations are passed swapped, so the
 * local tiles are the target side. The runtime flags of the masks are turned
 * into the template arguments of `distributed_overlap`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam edge_wrap whether the grid wraps at its edges
 * @tparam only_neighborhood whether to test only the ranks and tiles in the
 *         neighborhood
 * @tparam inverted_source_target `true` if the local tiles are on the target
 *         side
 * @param[out] rpi_map per partner rank, the information of the rank pair
 * @param tns_source the local tiles of the side and their node sequences
 * @param dist_tns_target the tiles and node sequences of every rank
 * @param tile_grid the tile grid
 * @param grid_neighborhood the rank neighborhood of the grid
 * @param grid_node_col the node coordinates of the grid, by tile and leaf
 * @param mc_array per-thread mask collections
 * @param filter_source whether the source mask filters
 * @param filter_target whether the target mask filters
 * @param force_prepare_payload whether to prepare the payload also for the
 *        local rank
 * @see distributed_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool edge_wrap, bool only_neighborhood,
          bool inverted_source_target>
void side_overlap(std::unordered_map<vp_t, RankPairInfo<CoordT>> &rpi_map,
                  const TileIdxNodeSequenceMap &tns_source,
                  const DistributedTiledNodeSequenceMap &dist_tns_target,
                  const TileGrid<CoordT> &tile_grid,
                  const GridNeighborhood &grid_neighborhood,
                  const GridNodeCollection<CoordT> &grid_node_col,
                  const TAArray<MaskCollection<CoordT>> &mc_array,
                  const bool filter_source, const bool filter_target,
                  const bool force_prepare_payload) {
  dispatch_bools(
      [&]<bool filter_source_v, bool filter_target_v>() {
        distributed_overlap<CoordT, edge_wrap, only_neighborhood,
                            inverted_source_target, filter_source_v,
                            filter_target_v>(
            rpi_map, tns_source, dist_tns_target, tile_grid, grid_neighborhood,
            grid_node_col, mc_array, force_prepare_payload);
      },
      filter_source, filter_target);
}

/**
 * @brief Computes the tile overlap of a connection call for the local rank, on
 * both its source side and its target side.
 *
 * The local rank's source tiles are processed against the tiles of the target
 * population on every rank (`dpi.source_side_info_`), and its target tiles
 * against the source population's tiles (`dpi.target_side_info_`, inverted
 * roles), each side in its own OpenMP task (`side_overlap`). An empty
 * population is valid: a rank without tiles on a side takes no part on it.
 * With `edge_wrap`, the moved blueprints that the call built in the tile
 * positions (`shift_blueprints`) are released once every task reading them is
 * done. The source and target masks filter if the collection holds them.
 *
 * The tile tests are prefilters: the per-pair node test of the connection
 * loops decides the connections.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam edge_wrap whether the grid wraps at its edges
 * @tparam only_neighborhood whether to test only the ranks and tiles in the
 *         neighborhood
 * @param[out] dpi the rank pair information of the source and the target side
 * @param dist_tns_source the tiles and node sequences of the source population
 *        on every rank
 * @param dist_tns_target the tiles and node sequences of the target population
 *        on every rank
 * @param tile_grid the tile grid
 * @param grid_neighborhood the rank neighborhood of the grid
 * @param grid_node_col the node coordinates of the grid, by tile and leaf
 * @param mc_array per-thread mask collections
 * @param force_prepare_payload whether to prepare the payload also for the
 *        local rank's own tiles
 * @return whether `dpi.source_side_info_` or `dpi.target_side_info_` has an
 *         entry (the first value) and whether both have (the second). An entry
 *         is a partner rank to process tiles against, which can hold no
 *         overlapping tile pair, so the flags do not say that tiles overlap.
 * @pre The tile grid is split and the grid neighborhood has its owners, the
 * mask collections are initialized and hold a blueprint, and no tile position
 * holds moved blueprints from an earlier call (all asserted).
 * @see side_overlap
 * @ingroup masks
 */
template <Coordinate CoordT, bool edge_wrap, bool only_neighborhood>
std::pair<bool, bool> compute_distributed_tile_overlap(
    DistributedPairInfo<CoordT> &dpi,
    const DistributedTiledNodeSequenceMap &dist_tns_source,
    const DistributedTiledNodeSequenceMap &dist_tns_target,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood,
    const GridNodeCollection<CoordT> &grid_node_col,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const bool force_prepare_payload = false) {
  assert(tile_grid.has_split_ && grid_neighborhood.has_owners_ &&
         mc_array.is_initialized());

  bool is_source = false;
  bool is_target = false;
  const auto source_side = dist_tns_source.find(grid_neighborhood.local_rank_);
  const auto target_side = dist_tns_target.find(grid_neighborhood.local_rank_);

  const auto mask_collection = mc_array.get_local_thread_item();
  assert(mask_collection->has_blueprint());

  const bool filter_source = mask_collection->has_source_mask();
  const bool filter_target = mask_collection->has_target_mask();
  assert(std::ranges::all_of(tile_grid.positions_, [](const auto &pos) {
    return pos.shifted_blueprints_.empty();
  }));

#pragma omp taskgroup
  {
    if (source_side != dist_tns_source.end()) {
#pragma omp task default(none)                                                 \
    shared(dpi, dist_tns_target, tile_grid, grid_neighborhood, grid_node_col,  \
               mc_array) firstprivate(filter_source, filter_target,            \
                                          source_side, force_prepare_payload)
      side_overlap<CoordT, edge_wrap, only_neighborhood, false>(
          dpi.source_side_info_, source_side->second, dist_tns_target,
          tile_grid, grid_neighborhood, grid_node_col, mc_array, filter_source,
          filter_target, force_prepare_payload);
    }

    if (target_side != dist_tns_target.end()) {
#pragma omp task default(none)                                                 \
    shared(dpi, dist_tns_source, tile_grid, grid_neighborhood, grid_node_col,  \
               mc_array) firstprivate(filter_source, filter_target,            \
                                          target_side, force_prepare_payload)
      side_overlap<CoordT, edge_wrap, only_neighborhood, true>(
          dpi.target_side_info_, target_side->second, dist_tns_source,
          tile_grid, grid_neighborhood, grid_node_col, mc_array, filter_source,
          filter_target, force_prepare_payload);
    }
  }

  // Every task reading the positions' shifted blueprints is done
  if constexpr (edge_wrap)
    for (const auto &pos : tile_grid.positions_)
      std::vector<Mask<CoordT>>().swap(pos.shifted_blueprints_);

  is_source = !dpi.source_side_info_.empty();
  is_target = !dpi.target_side_info_.empty();

  return std::make_pair(is_source || is_target, is_source && is_target);
}
} // namespace sapi

#endif
