/*
 *  mask_containers.h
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

#ifndef MASK_CONTAINERS_H
#define MASK_CONTAINERS_H

/**
 * @file mask_containers.h
 * @brief The containers that carry the result of the tile filters to the node
 * level: tile and leaf pairs, the nodes of the call's node sequence that
 * passed the source and target masks (all of them if a mask is not set), and
 * the payload exchanged with another rank.
 *
 * For each pair of the local rank and a partner rank (which can be the local
 * rank itself) a `RankPairInfo` holds, per side (the local rank's tiles as
 * sources, or as targets), the tile and leaf pairs that the blueprint filter
 * kept (`TileSetInfo`, `TilePairInfo`), the nodes of the leaves that passed the
 * source or target mask (`CommunicationInfo::filtered_coords_`, views into the
 * node storage) and the payload that sends those nodes to the partner rank. A
 * `DistributedPairInfo` collects them over the partner ranks. The files that
 * fill and use them are `mask_tile_processing.h` (tile and leaf pairs, node
 * filtering), `payload_preparation.h` (payload), `spatial_communication.h`
 * (exchange) and `mask_node_processing.h` (connection tasks). The tile filters
 * and the node tests are defined in `mask.h`; tile index and leaf index in
 * `tile_geometry.h`.
 *
 * The `*Info` structs other than `LeafPairInfo` are not copyable
 * (`DistributedPairInfo` is not move-assignable either). Their `operator==`
 * compare the generated data and ignore the bookkeeping members. The
 * comparisons are not meant for use in the library: they were designed for
 * testing (`mask_tile_processing_test` compares sequential with parallel tile
 * filtering, and the nodes one rank sends with those its partner receives).
 *
 * @ingroup masks
 */

#include <forward_list>
#include <utility>

#include "comparisons.h"
#include "node_containers.h"
#include "sapi_forward_declarations.h"
#include "vp_interface.h"

namespace sapi {
/**
 * @brief Storage of the indexed coordinates received from one rank.
 *
 * One storage is instantiated per partner rank. Each list element holds the
 * `(node index, coordinate)` pairs of one received leaf, and the views of
 * `CommunicationInfo::filtered_coords_` point into it. A forward list does not
 * move its elements, so those views stay valid while the list grows or is
 * swapped.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT>
using RemoteIndexedCoordCache =
    std::forward_list<std::vector<std::pair<nodeidx_t, CoordT>>>;

/**
 * @brief A pair of a source and a target leaf, with the edge-wrap image of the
 * pair.
 *
 * @note Nothing in the library or in the tests uses this struct at present.
 *
 * @ingroup masks
 */
struct LeafPairInfo {
  tileidx_t source_index_; /**< Leaf index of the source leaf. */
  tileidx_t target_index_; /**< Leaf index of the target leaf. */
  shift_t image_index_;    /**< Edge-wrap image index of the pair. */
};

/**
 * @brief Builds a `LeafPairInfo`.
 *
 * @param source leaf index of the source leaf
 * @param target leaf index of the target leaf
 * @param image edge-wrap image index of the pair
 * @return the filled struct
 * @ingroup masks
 */
inline LeafPairInfo construct_leaf_pair_info(const tileidx_t source,
                                             const tileidx_t target,
                                             const shift_t image) {
  return {
      .source_index_ = source, .target_index_ = target, .image_index_ = image};
}

/**
 * @brief The leaf pairs of a local tile and a remote tile that the blueprint
 * filter kept.
 *
 * The pairs are aggregated by local leaf, then by remote leaf, and each pair
 * stores a bitmask of the image displacements that keep it. Under edge wrap
 * one tile of the pair is displaced by an image of its position
 * (`image_displacements_`, slot 0 the unshifted tile), and bit `k` is set when
 * the image `k` can hold nodes within the blueprint of the other tile's leaf;
 * the blueprint is tested shifted by the image displacement instead of moving
 * the tile.
 * The connection generator then tests only those images. Tasks of several leaf
 * pairs and images insert concurrently, which `leaf_pairs_lock_` guards.
 *
 * The struct is move-only.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct TilePairInfo {
  /**
   * Image displacements of the position of the displaced tile of the pair, not
   * owned; `nullptr` until the tile pair is processed.
   */
  const std::vector<CoordT> *image_displacements_ = nullptr;

  /**
   * Local leaf index -> remote leaf index -> bitmask of the used image
   * displacements (bit `k` for the image `k` of `image_displacements_`).
   */
  std::unordered_map<tileidx_t, std::unordered_map<tileidx_t, count_t>>
      aggregated_leaf_pairs_;

  /**
   * Guards `aggregated_leaf_pairs_` while tasks insert leaf pairs; a moved-to
   * lock is a fresh, unlocked lock.
   */
  OmpLock<CoordT> leaf_pairs_lock_;

  /** Creates an empty tile pair info. */
  TilePairInfo() noexcept = default;

  /** @cond */
  TilePairInfo(const TilePairInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another tile pair info. */
  TilePairInfo(TilePairInfo &&) noexcept = default;

  /** Destroys the tile pair info. */
  ~TilePairInfo() noexcept = default;

  /** @cond */
  TilePairInfo &operator=(const TilePairInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another tile pair info.
   *
   * The lock is not assigned. The image displacements pointer of the source is
   * reset to `nullptr` and its leaf pairs are moved.
   *
   * @param tpi tile pair info to take the contents from
   * @return this tile pair info
   */
  TilePairInfo &operator=(TilePairInfo &&) noexcept;

  /**
   * @brief Whether two tile pair infos hold the same leaf pairs.
   *
   * Only `aggregated_leaf_pairs_` is compared.
   *
   * @param tpi tile pair info to compare with
   * @return whether the leaf pair maps are equal
   */
  bool operator==(const TilePairInfo &) const;
};

template <Coordinate CoordT>
inline TilePairInfo<CoordT> &
TilePairInfo<CoordT>::operator=(TilePairInfo &&tpi) noexcept {
  image_displacements_ = tpi.image_displacements_;
  tpi.image_displacements_ = nullptr;

  aggregated_leaf_pairs_ = std::move(tpi.aggregated_leaf_pairs_);

  return *this;
}

template <Coordinate CoordT>
inline bool TilePairInfo<CoordT>::operator==(const TilePairInfo &tpi) const {
  return aggregated_leaf_pairs_ == tpi.aggregated_leaf_pairs_;
}

/**
 * @brief The tile pairs between the local rank's tiles and the tiles of a
 * partner rank, with the counts that size the payload.
 *
 * The three counts describe the nodes of the call's node sequence that passed
 * the source or target mask (all of them if that mask is not set) and belong
 * to a leaf of some kept leaf pair: `valid_tiles_` tiles with at least one
 * such leaf, `valid_leaves_` leaves and `total_node_count_` nodes.
 * They are accumulated by concurrent tasks and size the payload of
 * `CommunicationInfo`.
 *
 * The struct is move-only.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct TileSetInfo {
  tileidx_t valid_tiles_ = 0;      /**< Tiles with at least one valid leaf. */
  tileidx_t valid_leaves_ = 0;     /**< Valid leaves over all tiles. */
  nodeidx_t total_node_count_ = 0; /**< Nodes in the valid leaves. */

  /**
   * Tile-to-tile pair combinations between the locally owned tiles and the
   * tiles of the partner rank: local tile index -> list of (remote tile index,
   * tile pair info).
   */
  std::vector<std::pair<
      tileidx_t, std::vector<std::pair<tileidx_t, TilePairInfo<CoordT>>>>>
      tile_pairings_;

  /** Creates an empty tile set info. */
  TileSetInfo() noexcept = default;

  /** @cond */
  TileSetInfo(const TileSetInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another tile set info. */
  TileSetInfo(TileSetInfo &&) noexcept = default;

  /** Destroys the tile set info. */
  ~TileSetInfo() noexcept = default;

  /** @cond */
  TileSetInfo &operator=(const TileSetInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another tile set info and
   * zeroes its counts.
   *
   * @param tsi tile set info to take the contents from
   * @return this tile set info
   */
  TileSetInfo &operator=(TileSetInfo &&) noexcept;

  /**
   * @brief Whether two tile set infos hold the same tile pairings.
   *
   * Only `tile_pairings_` is compared.
   *
   * @param tsi tile set info to compare with
   * @return whether the tile pairings are equal
   */
  bool operator==(const TileSetInfo &) const;
};

template <Coordinate CoordT>
inline TileSetInfo<CoordT> &
TileSetInfo<CoordT>::operator=(TileSetInfo &&tsi) noexcept {
  valid_tiles_ = tsi.valid_tiles_;
  tsi.valid_tiles_ = 0;

  valid_leaves_ = tsi.valid_leaves_;
  tsi.valid_leaves_ = 0;

  total_node_count_ = tsi.total_node_count_;
  tsi.total_node_count_ = 0;

  tile_pairings_ = std::move(tsi.tile_pairings_);

  return *this;
}

template <Coordinate CoordT>
inline bool TileSetInfo<CoordT>::operator==(const TileSetInfo &tsi) const {
  return tile_pairings_ == tsi.tile_pairings_;
}

/**
 * @brief The nodes that one rank sends to or receives from a partner rank for
 * a connection call, and the payload that carries them.
 *
 * On the sending side `filtered_coords_` holds views of the local nodes of the
 * leaves that passed the source or target mask (all nodes of the call's node
 * sequence if that mask is not set), per tile and leaf, and
 * `data_payload_` is composed from it for the MPI message. On the receiving
 * side `data_payload_` holds the received message and is reconstructed into
 * `filtered_coords_`, whose views point into the `RemoteIndexedCoordCache` of
 * the `RankPairInfo`. When the partner rank is the local rank nothing is sent:
 * the receiving side takes the sending side's `filtered_coords_` of the other
 * side, whose views point into the local nodes.
 *
 * The struct is move-only.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct CommunicationInfo {
  /** Number of leaves of the received payload, summed over its tiles. */
  count_t total_received_num_leaves_ = 0;

  /**
   * Views of the nodes that passed the mask: tile index -> leaf index ->
   * views of the `(node index, coordinate)` pairs. On the sending side it is
   * what is copied into `data_payload_`.
   */
  FilteredTileNodeCollection<CoordT> filtered_coords_;

  /**
   * The message to send or the message received, as 64-bit words.
   *
   * The payload consists of a header and the content.
   * - Header: 32-bit fields packed two per word, so an odd count leaves the
   *   last half word unused.
   *   - the header length in words (1 field), the content length in words
   *     (1 field) and the number of tiles (1 field);
   *   - for each tile: its tile index and its number of leaves;
   *   - for each leaf of the tile: its leaf index and its number of nodes;
   *   - for each node of the leaf: its node index.
   * - Content: for each node in header order, each of its coordinates
   *   bit-cast to an unsigned 64-bit integer (`CoordT::D` words per node).
   *
   * The payload of the sending side is cleared manually once the partner has
   * received it. On the receiving side it is released as soon as the
   * reconstruction is done. A payload of only the minimal header (two words,
   * which hold the three fixed fields and no tile) means that no node was
   * sent.
   */
  std::vector<uint64_t> data_payload_;

  /** Creates an empty communication info. */
  CommunicationInfo() noexcept = default;

  /** @cond */
  CommunicationInfo(const CommunicationInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another communication info. */
  CommunicationInfo(CommunicationInfo &&) noexcept = default;

  /** Destroys the communication info. */
  ~CommunicationInfo() noexcept = default;

  /** @cond */
  CommunicationInfo &operator=(const CommunicationInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another communication info
   * and zeroes its leaf count.
   *
   * @param ci communication info to take the contents from
   * @return this communication info
   */
  CommunicationInfo &operator=(CommunicationInfo &&) noexcept;

  /**
   * @brief Whether two communication infos hold the same nodes.
   *
   * Only the nodes behind `filtered_coords_` are compared, not the payload.
   *
   * @param ci communication info to compare with
   * @return whether the filtered coordinates are equal
   */
  bool operator==(const CommunicationInfo &) const;
};

template <Coordinate CoordT>
inline CommunicationInfo<CoordT> &
CommunicationInfo<CoordT>::operator=(CommunicationInfo &&ci) noexcept {
  total_received_num_leaves_ = ci.total_received_num_leaves_;
  ci.total_received_num_leaves_ = 0;

  filtered_coords_ = std::move(ci.filtered_coords_);
  data_payload_ = std::move(ci.data_payload_);

  return *this;
}

template <Coordinate CoordT>
inline bool
CommunicationInfo<CoordT>::operator==(const CommunicationInfo &ci) const {
  return compare_indexed_node_ptr_maps<CoordT>(filtered_coords_,
                                               ci.filtered_coords_);
}

/**
 * @brief Everything the local rank holds for one connection call against one
 * partner rank on one side.
 *
 * The tile and leaf pairs, the nodes the local rank sends and the nodes it
 * receives, with the storage of the received coordinates.
 *
 * The struct is move-only.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct RankPairInfo {
  TileSetInfo<CoordT> tile_pairs_set_;    /**< Tile and leaf pairs kept. */
  CommunicationInfo<CoordT> sender_info_; /**< Nodes the local rank sends. */

  /** Nodes the local rank receives. */
  CommunicationInfo<CoordT> receiver_info_;

  /** Storage of the received coordinates, viewed by `receiver_info_`. */
  RemoteIndexedCoordCache<CoordT> remote_indexed_coord_cache_;

  /** Creates an empty rank pair info. */
  RankPairInfo() noexcept = default;

  /** @cond */
  RankPairInfo(const RankPairInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another rank pair info. */
  RankPairInfo(RankPairInfo &&) noexcept = default;

  /** Destroys the rank pair info. */
  ~RankPairInfo() noexcept = default;

  /** @cond */
  RankPairInfo &operator=(const RankPairInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another rank pair info.
   *
   * The coordinate cache is swapped and not moved element by element, so the
   * views of `receiver_info_` stay valid, and the cache of the source is then
   * cleared.
   *
   * @param rpi rank pair info to take the contents from
   * @return this rank pair info
   */
  RankPairInfo &operator=(RankPairInfo &&) noexcept;

  /**
   * @brief Whether two rank pair infos hold the same pairs and nodes.
   *
   * The tile pairs and the sender and receiver infos are compared, not the
   * coordinate cache.
   *
   * @param rpi rank pair info to compare with
   * @return whether the compared members are equal
   */
  bool operator==(const RankPairInfo &) const;
};

template <Coordinate CoordT>
inline RankPairInfo<CoordT> &
RankPairInfo<CoordT>::operator=(RankPairInfo &&rpi) noexcept {
  tile_pairs_set_ = std::move(rpi.tile_pairs_set_);
  sender_info_ = std::move(rpi.sender_info_);
  receiver_info_ = std::move(rpi.receiver_info_);

  remote_indexed_coord_cache_.swap(rpi.remote_indexed_coord_cache_);
  rpi.remote_indexed_coord_cache_.clear();

  return *this;
}

template <Coordinate CoordT>
inline bool RankPairInfo<CoordT>::operator==(const RankPairInfo &rpi) const {
  return tile_pairs_set_ == rpi.tile_pairs_set_ &&
         sender_info_ == rpi.sender_info_ &&
         receiver_info_ == rpi.receiver_info_;
}

/**
 * @brief The rank pair infos of both sides over all partner ranks.
 *
 * Keyed by the partner rank. The source side pairs the local rank's tiles as
 * sources with the target tiles of the partner rank, and the target side pairs
 * the local rank's tiles as targets with the source tiles of the partner rank.
 *
 * The struct is move-constructible, neither copyable nor assignable.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup masks
 */
template <Coordinate CoordT> struct DistributedPairInfo {
  /** Source side, per partner rank. */
  std::unordered_map<vp_t, RankPairInfo<CoordT>> source_side_info_;

  /** Target side, per partner rank. */
  std::unordered_map<vp_t, RankPairInfo<CoordT>> target_side_info_;

  /** Creates an empty distributed pair info. */
  DistributedPairInfo() noexcept = default;

  /** @cond */
  DistributedPairInfo(const DistributedPairInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another distributed pair info. */
  DistributedPairInfo(DistributedPairInfo &&) noexcept = default;

  /** Destroys the distributed pair info. */
  ~DistributedPairInfo() noexcept = default;

  /** @cond */
  DistributedPairInfo &operator=(const DistributedPairInfo &) = delete;
  DistributedPairInfo &operator=(DistributedPairInfo &&) = delete;
  /** @endcond */

  /**
   * @brief Whether two distributed pair infos hold the same pairs and nodes.
   *
   * Member-wise comparison of both side maps.
   *
   * @return whether the maps are equal
   */
  bool operator==(const DistributedPairInfo &) const = default;
};
} // namespace sapi

#endif
