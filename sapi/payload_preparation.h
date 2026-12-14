/*
 *  payload_preparation.h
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

#ifndef PAYLOAD_PREPARATION_H
#define PAYLOAD_PREPARATION_H

/**
 * @file payload_preparation.h
 * @brief The payload that carries the selected nodes of a rank pair as one MPI
 * message: its sizes, its header fields, and its composition from and
 * reconstruction into the node views of `CommunicationInfo`.
 *
 * A payload is a flat array of 64-bit words, `data_payload_` of
 * `CommunicationInfo`, sent with `MPI_UINT64_T`, made of a header and a
 * content:
 * - The *header* holds 32-bit fields, two per word with the first field in the
 *   high half (`header_write`, `header_read`); an odd number of fields leaves
 *   the low half of the last word zero. The fields, in order, are the header
 *   length in words, the content length in words and the number of tiles;
 *   then, for each tile, its tile index and its number of leaves; for each
 *   leaf of the tile, its leaf index and its number of nodes; and, for each
 *   node of the leaf, its node index. The tiles, the leaves of a tile and the
 *   nodes of a leaf follow one another depth first.
 * - The *content* holds, for each node in the order of the header, its
 *   coordinates, one word per dimension (`CoordT::D`), the values bit-cast to
 *   64-bit integers (`bit_copy_to_vec`).
 *
 * A payload with no node is the minimal header of two words (header length 2,
 * content length 0, zero tiles). It is still sent, so the partner knows that
 * nothing is coming. The tile, leaf and node indexes are 32 bits wide. A
 * payload is one message with an `int` count of words, so it must fit
 * `std::numeric_limits<int32_t>::max()` words, and its header fields are
 * counted in `int32_t` (`fits_message` of `PayloadSizes`), which
 * `validate_spatial_connections`
 * (`spatial_communication.h`) checks for the largest payload every rank can
 * send before anything is sent. The order of tiles and leaves is that of the
 * sender's maps and carries no meaning; the order of the nodes of a leaf is
 * kept. The terms tile index, leaf and leaf index are defined in
 * `tile_geometry.h`, node index in `node_containers.h`, and the exchange in
 * `spatial_communication.h`.
 *
 * @ingroup communication
 */

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mask_containers.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Writes one 32-bit field of a payload header.
 *
 * Fields are written in order, one index after the other. An even `index`
 * starts a new word with the field in the high half and the low half zero, an
 * odd `index` completes that word with the field in the low half and advances
 * `payload_it` to the next word.
 *
 * @param[in,out] payload_it position of the word that holds the field; advanced
 *        after an odd `index`
 * @param item value of the field, which must fit 32 bits
 * @param index position of the field in the header, counted from 0
 * @pre The fields before `index` have been written (the odd case adds to the
 * word that the previous field started).
 * @see header_read
 * @ingroup communication
 */
inline void header_write(std::vector<uint64_t>::iterator &payload_it,
                         const uint64_t item, const int32_t index) {
  if (evenTix(index)) {
    *payload_it = item << 32;
  } else {
    (*payload_it++) |= item;
  }
}

/**
 * @brief Reads one 32-bit field of a payload header.
 *
 * The inverse of `header_write`: an even `index` reads the high half of the
 * word, an odd `index` the low half and advances `payload_it` to the next word.
 *
 * @param[in,out] payload_it position of the word that holds the field; advanced
 *        after an odd `index`
 * @param index position of the field in the header, counted from 0
 * @return the field, as a signed 32-bit integer
 * @pre The fields before `index` have been read, in order.
 * @see header_write
 * @ingroup communication
 */
inline int32_t header_read(std::vector<uint64_t>::const_iterator &payload_it,
                           const int32_t index) {
  if (evenTix(index)) {
    return static_cast<int32_t>(*payload_it >> 32);
  } else {
    return static_cast<int32_t>((*payload_it++) &
                                std::numeric_limits<uint32_t>::max());
  }
}

/**
 * @brief The sizes of a payload: its header fields, its header words and its
 * content words.
 *
 * Computed in 64-bit integers, so they cannot overflow for 32-bit counts.
 *
 * @ingroup communication
 */
struct PayloadSizes {
  /** 32-bit header fields: 3 fixed, 2 per tile, 2 per leaf and 1 per node. */
  int64_t header_fields_;

  int64_t header_words_;  /**< Header words, two fields per word. */
  int64_t content_words_; /**< Content words, `D` per node. */

  /**
   * @brief Whether the payload fits one MPI message.
   *
   * A message has an `int` count of words, so the header and the content
   * together must not exceed `std::numeric_limits<int32_t>::max()` words. The
   * header fields are counted in `int32_t` when written and read
   * (`header_write`, `header_read`), so their number must not exceed it
   * either; with two fields per word it can while the words still fit.
   *
   * @return whether `header_words_ + content_words_` and `header_fields_` fit
   */
  bool fits_message() const {
    return header_words_ + content_words_ <=
               std::numeric_limits<int32_t>::max() &&
           header_fields_ <= std::numeric_limits<int32_t>::max();
  }
};

/**
 * @brief Computes the sizes of the payload of a number of tiles, leaves and
 * nodes.
 *
 * There are `3 + 2 * (tiles + leaves) + nodes` header fields, packed two per
 * word (an odd count rounds up), and `nodes * dimensions` content words.
 *
 * @param tiles number of tiles in the payload
 * @param leaves number of leaves, over all the tiles
 * @param nodes number of nodes, over all the leaves
 * @param dimensions coordinates per node (`CoordT::D`)
 * @return the sizes
 * @see prepare_data_payload
 * @ingroup communication
 */
inline PayloadSizes payload_sizes(const int64_t tiles, const int64_t leaves,
                                  const int64_t nodes, const dim_t dimensions) {
  const int64_t header_fields = 3 + 2 * (tiles + leaves) + nodes;
  return {.header_fields_ = header_fields,
          .header_words_ = (header_fields + header_fields % 2) / 2,
          .content_words_ = nodes * dimensions};
}

/**
 * @brief Composes the payload of the nodes a rank sends to a partner rank.
 *
 * Sizes `comm_info.data_payload_` from `tile_set_info` and writes into it the
 * header and the content of `comm_info.filtered_coords_`, tile by tile, leaf by
 * leaf and node by node (the layout is described in the file description). The
 * nodes of the views are copied, so the payload does not depend on the node
 * storage afterwards. With no tile in `filtered_coords_`, the payload is the
 * minimal header.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] comm_info the nodes to send, as views by tile and leaf; its
 *        payload is resized and written
 * @param tile_set_info the number of tiles, leaves and nodes of
 *        `comm_info.filtered_coords_`
 * @pre The counts of `tile_set_info` are those of `comm_info.filtered_coords_`,
 * whose tiles and leaves hold at least one node each, and the payload fits one
 * MPI message (asserted; `validate_spatial_connections` checks the bound
 * before the call).
 * @see reconstruct_received_info
 * @ingroup communication
 */
template <Coordinate CoordT>
void prepare_data_payload(CommunicationInfo<CoordT> &comm_info,
                          const TileSetInfo<CoordT> &tile_set_info) {
  static_assert(sizeof(tileidx_t) == 4ul && sizeof(nodeidx_t) == 4ul);

  const auto sizes =
      payload_sizes(tile_set_info.valid_tiles_, tile_set_info.valid_leaves_,
                    tile_set_info.total_node_count_, CoordT::D);

  // A payload is one MPI message with an int count; the largest one is
  // checked in validate_spatial_connections
  assert(sizes.fits_message());

  [[maybe_unused]] const int32_t _32bit_header_size =
      static_cast<int32_t>(sizes.header_fields_);
  const int32_t total_header_size = static_cast<int32_t>(sizes.header_words_);
  const int32_t total_content_size = static_cast<int32_t>(sizes.content_words_);
  const int32_t total_payload_size = total_header_size + total_content_size;

  assert((2 < total_payload_size) != comm_info.filtered_coords_.empty());

  // Prepare payload buffer
  assert(0 <= total_payload_size);
  comm_info.data_payload_.resize(static_cast<size_t>(total_payload_size));

  // Prepare writing iterators
  auto info_writing_pos = comm_info.data_payload_.begin();
  const auto info_writing_end =
      comm_info.data_payload_.begin() + total_header_size;
  auto content_writing_pos = info_writing_end;
  [[maybe_unused]] const auto content_writing_end =
      comm_info.data_payload_.end();

  // Write fixed header metadata
  int32_t header_pos = 0;
  header_write(info_writing_pos, static_cast<uint64_t>(total_header_size),
               header_pos++);
  header_write(info_writing_pos, static_cast<uint64_t>(total_content_size),
               header_pos++);
  header_write(info_writing_pos,
               static_cast<uint64_t>(tile_set_info.valid_tiles_), header_pos++);

  for (const auto &[tile_index, leaf_ncm] : comm_info.filtered_coords_) {
    assert(!leaf_ncm.empty());

    // Write tile index and total number of sub tiles in tile
    header_write(info_writing_pos, static_cast<uint64_t>(tile_index),
                 header_pos++);
    header_write(info_writing_pos, leaf_ncm.size(), header_pos++);

    for (const auto &[leaf_index, node_coord_pairs] : leaf_ncm) {
      assert(!node_coord_pairs.empty());

      // Write sub tile index and total number of nodes in sub tile
      const auto num_nodes = node_coord_pairs.size();
      header_write(info_writing_pos, static_cast<uint64_t>(leaf_index),
                   header_pos++);
      header_write(info_writing_pos, num_nodes, header_pos++);

      assert(std::cmp_less_equal(num_nodes, _32bit_header_size - header_pos) &&
             std::cmp_less_equal(
                 CoordT::D * num_nodes,
                 std::distance(content_writing_pos, content_writing_end)));

      for (const auto &nc_ptr : node_coord_pairs) {
        // Write node index and coord
        header_write(info_writing_pos, static_cast<uint64_t>(nc_ptr->first),
                     header_pos++);
        nc_ptr->second.bit_copy_to_vec(content_writing_pos);
      }
    }
  }

  assert(header_pos == _32bit_header_size &&
         (std::distance(info_writing_pos, info_writing_end) == 1 ||
          info_writing_pos == info_writing_end) &&
         content_writing_pos == content_writing_end);
}

/**
 * @brief Rebuilds the nodes of a received payload into node views.
 *
 * The inverse of `prepare_data_payload`: reads the header and the content of
 * `comm_info.data_payload_` and fills `comm_info.filtered_coords_` by tile and
 * leaf, adds the number of received leaves to
 * `comm_info.total_received_num_leaves_`, and stores the nodes as
 * `(node index, coordinate)` pairs in `remote_cache`, one vector per leaf,
 * which the views point to. A payload of the two-word minimal header, which
 * holds no node, only clears the payload (two words). After a reconstruction
 * that read nodes, the payload is released with
 * `std::vector<uint64_t>().swap`, since `clear` would keep its capacity through
 * the connection generation.
 *
 * The payload comes from a partner rank running the same library and is read in
 * an OpenMP task, where nothing may throw: its consistency (lengths, counts,
 * the end of header and content) is asserted, not validated.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] comm_info the received payload, and the views built from it
 * @param[out] remote_cache storage of the received coordinates, viewed by
 *        `comm_info.filtered_coords_`
 * @pre `comm_info.filtered_coords_` and `remote_cache` are empty, and the
 * payload has at least the two words of the minimal header (asserted).
 * @see prepare_data_payload
 * @ingroup communication
 */
template <Coordinate CoordT>
void reconstruct_received_info(CommunicationInfo<CoordT> &comm_info,
                               RemoteIndexedCoordCache<CoordT> &remote_cache) {
  static_assert(sizeof(tileidx_t) == 4ul && sizeof(nodeidx_t) == 4ul);
  assert(comm_info.filtered_coords_.empty() && remote_cache.empty());

  const auto payload_size = comm_info.data_payload_.size();

  // Senders always write the two size fields
  assert(2 <= payload_size);

  // If only two elements are received it means
  // the payload content is empty and only
  // minimum header was received
  if (2 == payload_size) {
    comm_info.data_payload_.clear();
    return;
  }

  // Prepare reading iterators
  int32_t header_pos = 0;
  auto info_reading_pos = comm_info.data_payload_.cbegin();

  const auto recv_header_length = header_read(info_reading_pos, header_pos++);
  const auto recv_content_length = header_read(info_reading_pos, header_pos++);
  [[maybe_unused]] const auto recv_payload_length =
      recv_header_length + recv_content_length;
  [[maybe_unused]] const auto max_32bit_header = recv_header_length * 2;

  assert(4 <= recv_header_length && // Minimum 1 tile 1 subtile 1 node -> 8
                                    // header items -> 4 compacted items
         0 < recv_content_length && 4 < recv_payload_length &&
         recv_content_length % CoordT::D == 0 &&
         std::cmp_equal(payload_size, recv_payload_length));

  const auto info_reading_end =
      comm_info.data_payload_.cbegin() + recv_header_length;
  auto content_reading_pos = info_reading_end;
  [[maybe_unused]] const auto content_reading_end =
      comm_info.data_payload_.cend();

  // Read total number of tiles
  auto recv_num_tiles = header_read(info_reading_pos, header_pos++);
  assert(0 < recv_num_tiles);

  comm_info.filtered_coords_.reserve(static_cast<size_t>(recv_num_tiles));

  for (; recv_num_tiles > 0; --recv_num_tiles) {
    // Read tile index
    auto &tile_map =
        comm_info.filtered_coords_[header_read(info_reading_pos, header_pos++)];
    assert(tile_map.empty());

    // Read total number of sub tiles
    auto recv_num_leaves = header_read(info_reading_pos, header_pos++);
    assert(0 < recv_num_leaves);

    tile_map.reserve(static_cast<size_t>(recv_num_leaves));
    comm_info.total_received_num_leaves_ += recv_num_leaves;

    for (; recv_num_leaves > 0; --recv_num_leaves) {
      // Read sub tile index
      auto &leaf_vec = tile_map[header_read(info_reading_pos, header_pos++)];
      assert(leaf_vec.empty());

      // Read total number of nodes
      auto recv_num_nodes = header_read(info_reading_pos, header_pos++);
      assert(0 < recv_num_nodes &&
             recv_num_nodes <= (max_32bit_header - header_pos) &&
             CoordT::D * recv_num_nodes <=
                 std::distance(content_reading_pos, content_reading_end));

      leaf_vec.reserve(static_cast<size_t>(recv_num_nodes));
      auto ncp_it = remote_cache.emplace_front(recv_num_nodes).begin();

      for (; recv_num_nodes > 0; --recv_num_nodes) {
        // Read node idx and coord data
        ncp_it->first = header_read(info_reading_pos, header_pos++);
        ncp_it->second = CoordT::bit_copy_from_vec(content_reading_pos);
        leaf_vec.emplace_back(ncp_it++);
      }
    }
  }

  assert(
      (header_pos == max_32bit_header - 1 || header_pos == max_32bit_header) &&
      (std::distance(info_reading_pos, info_reading_end) == 1 ||
       info_reading_pos == info_reading_end) &&
      content_reading_pos == content_reading_end);

  // Release the payload after a successful reconstruction: it is not read
  // again, and clear() would keep its capacity through connection generation
  std::vector<uint64_t>().swap(comm_info.data_payload_);
}
} // namespace sapi

#endif
