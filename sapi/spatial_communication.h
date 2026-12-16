/*
 *  spatial_communication.h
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

#ifndef SPATIAL_COMMUNICATION_H
#define SPATIAL_COMMUNICATION_H

/**
 * @defgroup communication Communication
 * @brief The exchange of tiles, leaves and nodes between ranks, the payloads
 * that carry them, and the distributed computation of the connections of a
 * connection call.
 *
 * Each rank selects, from its own tiles and the tiles of every partner rank,
 * the leaf pairs that can hold connected nodes, and sends a partner rank the
 * nodes of those leaves that the partner needs: only node positions travel,
 * never connections. Both ranks of a pair then generate the connections of the
 * pair from the same random streams. The terms driver and pool tile and node,
 * the two sides of the exchange and the steps of the exchange are defined in
 * the block of `spatial_communication.h`; the payload layout is in
 * `payload_preparation.h`.
 */

/**
 * @file spatial_communication.h
 * @brief The distributed computation of the connections of a connection call:
 * the exchange of the selected nodes between ranks and the connection tasks
 * run on what arrives.
 *
 * Terms used by the files of this group and of the tile and mask processing:
 * - A *driver node* is a node of the source population (that passes the source
 *   mask, if one is set), the node at which the mask blueprint is placed. A
 *   *pool node* is a node of the target population (that passes the target
 *   mask, if one is set): the connection partners of a driver node are chosen
 *   from the pool nodes inside its blueprint. A *driver tile* is a tile that
 *   holds driver nodes, that is, a tile of the source population's node
 *   sequences (`dist_tns_source`), and a *pool tile* one that holds pool nodes
 *   (`dist_tns_target`). A tile that holds nodes of both populations is a
 *   driver tile for the first and a pool tile for the second. The roles are
 *   fixed by the populations, not by which rank holds the tile: every tile and
 *   leaf pair test takes the driver first and the pool second, also on the
 *   target side, and the node test (`Mask::coord_in_mask`) takes the driver
 *   node and the pool node in that order.
 * - A rank handles every connection call in two *sides*, each against every
 *   partner rank (the local rank itself included). On the *source side*
 *   (`DistributedPairInfo::source_side_info_`) the tiles of the local rank are
 *   driver tiles and those of the partner rank are pool tiles: the local rank
 *   sends the partner its driver nodes and receives the partner's pool nodes,
 *   and the connections it generates are stored in
 *   `DistributedConnectionInfo::outgoing_connections_` (the sources are
 *   local). On the *target side* (`target_side_info_`) the tiles of the local
 *   rank are pool tiles and those of the partner rank are driver tiles: it
 *   sends its pool nodes, receives the partner's driver nodes, and stores the
 *   connections in `incoming_connections_` (the targets are local). The flag
 *   `inverted_source_target` of the templates is `true` on the target side.
 * - The nodes sent to a partner rank are those, in the leaves of the leaf
 *   pairs kept by the tile filters, that pass the mask of the sent side (all
 *   nodes of the call's node sequence if that mask is not set). They travel as
 *   one *payload* per partner rank and side, a flat array of 64-bit words laid
 *   out by `prepare_data_payload` (see `payload_preparation.h`), and are
 *   rebuilt by `reconstruct_received_info`.
 *
 * The exchange of a rank pair works as follows:
 * - `compute_distributed_tile_overlap` (`mask_tile_processing.h`) fills the
 *   rank pair info of each partner rank on each side, with the payload of the
 *   nodes to send prepared for every remote partner.
 * - The pair of the local rank with itself needs no message: its two sides are
 *   merged (the nodes the target side would send are the pool nodes the source
 *   side receives) and its connections are computed on the spot, and stored in
 *   `incoming_connections_` of the local rank.
 * - For every remote partner, `communicate_connect_distributed_pair_data` posts
 *   one nonblocking send per side, with tag 0 for the driver nodes of the
 *   source side and tag 1 for the pool nodes of the target side. The partner's
 *   mirrored side expects it: a rank that sent its driver nodes on the source
 *   side to a partner receives the pool nodes of that partner's target side
 *   (tag 1), and the other way round. Both exist exactly when the sender holds
 *   nodes of the source population, the partner holds nodes of the target
 *   population and, if only the neighborhood is used, they are neighbors, so
 *   every posted send has its receive and every receive its send. A payload
 *   without nodes is still sent, as the two-word minimal header, so that the
 *   receiver does not wait for it.
 * - The local rank polls for the payloads (`probe_payload_recv`) while it
 *   dispatches the connection computation of each rank whose payload has
 *   arrived (`dispatch_connection_procedures`, in OpenMP tasks), so that the
 *   computation of one pair overlaps the communication of the others. Finally
 *   it waits for its own sends and releases the sent payloads.
 * - The connections of a pair are never sent. The rank of the sources (outgoing
 *   side) and the rank of the targets (incoming side) both generate them from
 *   the same node data, the same pivot leaves and the same random streams
 *   (`RandomManager::reseed_rank_paired_rng` seeds the stream of a pair
 *   symmetrically from the two ranks and the leaf), so the two sets are equal,
 *   and each rank stores its copy in its own role (outgoing on the rank of the
 *   sources, incoming on the rank of the targets). Each rank pair is a
 *   computation of its own, so the fixed degree rules draw their degree per
 *   rank pair: with several ranks a node gets the fixed number of connections
 *   from each partner rank.
 *
 * Before any random number is drawn or any OpenMP region or message starts,
 * `validate_spatial_connections` checks the arguments, using only data every
 * rank holds (the node sequences and tile ownership of every rank), so all
 * ranks reach the same decision and throw the same `std::invalid_argument`
 * together: no rank is left waiting for a message of a rank that stopped. There
 * is no `try`, `catch` or `throw` inside the OpenMP regions and tasks of this
 * file.
 *
 * Without MPI (`HAVE_MPI` undefined) the local rank is the only rank, and
 * `communicate_connect_distributed_pair_data` does nothing.
 *
 * @ingroup communication
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dispatch.h"
#include "mask_node_processing.h"
#include "mask_tile_processing.h"
#include "sapi_forward_declarations.h"
#include "timer_manager.h"
#include "vp_interface.h"

namespace sapi {
#ifdef HAVE_MPI
/**
 * @brief The partner ranks of one side of the exchange, by progress: payload
 * sent and not yet received, and payload received and not yet dispatched.
 *
 * A rank enters `pending_ranks_` when the local rank sends it its payload
 * (`communicate_payload_async`), because the same partner answers with the
 * payload of the mirrored side. It moves to `done_ranks_` when that payload has
 * been received (`probe_payload_recv`) and leaves it when its connection
 * computation is dispatched (`dispatch_connection_procedures`). The exchange of
 * a side is over when both sets are empty.
 *
 * Exists only with MPI (`HAVE_MPI`).
 *
 * @ingroup communication
 */
struct QueuedRequests {
  /** Partner ranks whose payload has not been received yet. */
  std::unordered_set<vp_t> pending_ranks_;

  /** Partner ranks whose payload was received and not yet dispatched. */
  std::unordered_set<vp_t> done_ranks_;

  /** Creates empty queues. */
  QueuedRequests() noexcept = default;

  /** @cond */
  QueuedRequests(const QueuedRequests &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of other queues. */
  QueuedRequests(QueuedRequests &&) noexcept = default;

  /** Destroys the queues. */
  ~QueuedRequests() noexcept = default;

  /** @cond */
  QueuedRequests &operator=(const QueuedRequests &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of other queues.
   *
   * @return this object
   */
  QueuedRequests &operator=(QueuedRequests &&) noexcept = default;
};
#endif

// Forward definition to link with payload_preparation.h
template <Coordinate CoordT>
void reconstruct_received_info(CommunicationInfo<CoordT> &comm_info,
                               RemoteIndexedCoordCache<CoordT> &remote_cache);

/**
 * @brief Generates and consolidates the connections of one rank pair on one
 * side.
 *
 * Runs `compute_displacement_checks_across_tile_pairs`
 * (`mask_node_processing.h`), which builds the connection tasks from the leaf
 * pairs and the driver and pool nodes of the pair and runs the connection
 * generator over them, and then consolidates the generated connections into
 * the final per-rank connection map (`consolidate_connection_map` of
 * `RankConnectionInfo`). The two steps are timed in the calling
 * thread's timer registry. It runs in an OpenMP task. The first step releases
 * the tile pairings of `rpi`, the filtered coordinates of its sender and
 * receiver info and its received coordinate cache.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` on the target side, where the received
 *         nodes are the driver nodes, `false` on the source side
 * @param[out] rci connections of the rank pair
 * @param[in,out] rpi tile and leaf pairs and nodes of the rank pair; its
 *        inputs are released
 * @param mc_array per-thread mask collections
 * @param cg_array per-thread connection generators
 * @param rng_manager source of the rank-paired random streams
 * @param timer_manager timers of the call
 * @param target_rank partner rank of the pair (the local rank for the local
 *        pair); it seeds the random streams of the pair
 * @pre `rci` has no connections yet and the arrays and the RNG manager are
 * initialized (asserted by the first step).
 * @see compute_distributed_spatial_connections
 * @ingroup communication
 */
template <Coordinate CoordT, bool inverted_source_target>
inline void
compute_target_connections(RankConnectionInfo &rci, RankPairInfo<CoordT> &rpi,
                           const TAArray<MaskCollection<CoordT>> &mc_array,
                           const TAArray<ConnectionGenerator> &cg_array,
                           const RandomManager &rng_manager,
                           const TimerManager &timer_manager,
                           const vp_t target_rank) {
  const auto thread_timer_registry = timer_manager.get_thread_registry();

  ScopedTimer node_disp_timer(thread_timer_registry,
                              "compute_node_displacements_time");

  compute_displacement_checks_across_tile_pairs<CoordT, inverted_source_target>(
      rci, rpi, mc_array, cg_array, rng_manager, target_rank);

  node_disp_timer.stop();

  ScopedTimer map_consolidation_timer(thread_timer_registry,
                                      "consolidate_connections_time");

  rci.consolidate_connection_map();
}

/**
 * @brief Checks the arguments of `compute_distributed_spatial_connections`
 * before any random number is drawn, any OpenMP region starts or any message is
 * sent.
 *
 * Uses only data every rank holds (the node sequences and the tile ownership of
 * every rank, and the call's blueprint), so all ranks reach the same decision
 * and throw the same exception, and no rank is left waiting for a message of
 * another that stopped. The payload a rank sends to one partner holds at most
 * all the tiles it owns, all the leaves of those tiles and all its nodes of the
 * population it sends, and has to fit one MPI message (`fits_message` of
 * `PayloadSizes`: the message count is an `int` and the header fields are
 * counted in `int32_t`). Every rank's bound is checked: the larger of its node
 * counts of the source and the target population, the number of tiles it owns
 * and the leaves of those tiles (the leaves per tile of the grid times the
 * tiles), the last two capped at the node count, since a payload holds only
 * leaves with nodes and tiles with such leaves. A grid without tiles has
 * nothing to check.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param dist_tns_source the tiles and node sequences of the source population
 *        on every rank
 * @param dist_tns_target the tiles and node sequences of the target population
 *        on every rank
 * @param tile_grid the tile grid, split
 * @param grid_neighborhood the rank neighborhood of the grid, with the tile
 *        ownership of every rank
 * @param mc_array per-thread mask collections
 * @throws std::invalid_argument if the calling thread's mask collection holds
 * no blueprint, or if the largest payload a rank can send does not fit one MPI
 * message (the message names the rank).
 * @pre The grid neighborhood has its owners and the tile grid is split, when it
 * has tiles.
 * @see prepare_data_payload
 * @ingroup communication
 */
template <Coordinate CoordT>
void validate_spatial_connections(
    const DistributedTiledNodeSequenceMap &dist_tns_source,
    const DistributedTiledNodeSequenceMap &dist_tns_target,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood,
    const TAArray<MaskCollection<CoordT>> &mc_array) {
  if (!mc_array.get_local_thread_item()->has_blueprint())
    throw std::invalid_argument("Spatial connections require mask blueprints");

  // Largest payload any rank can send (all its owned tiles, leaves and nodes
  // of either population) has to fit one MPI message; every rank knows every
  // rank's counts, so all ranks reach the same decision. A payload holds only
  // leaves with nodes and tiles with such leaves, so neither count exceeds the
  // number of nodes
  if (0 < tile_grid.num_tiles_) {
    const int64_t leaves_per_tile = compute_leaves_count<CoordT>(
        tile_grid.splits_, tile_grid.positions_[0].tile_.shape_);
    for (vp_t rank = 0; rank < grid_neighborhood.num_processes_; ++rank) {
      const int64_t tiles = static_cast<int64_t>(
          grid_neighborhood
              .rank_tiles_ownership_map_[static_cast<std::size_t>(rank)]
              .size());
      const int64_t nodes = std::max(count_rank_nodes(dist_tns_source, rank),
                                     count_rank_nodes(dist_tns_target, rank));
      if (!payload_sizes(std::min(tiles, nodes),
                         std::min(tiles * leaves_per_tile, nodes), nodes,
                         CoordT::D)
               .fits_message())
        throw std::invalid_argument(
            "Too many nodes on rank " + std::to_string(rank) +
            " to exchange them in one connection payload");
    }
  }
}

/**
 * @brief Computes the connections of a connection call between the local rank
 * and every partner rank, exchanging the nodes the pairs need.
 *
 * The steps, after `validate_spatial_connections`:
 * - `compute_distributed_tile_overlap` selects, on the source side and on the
 *   target side, the leaf pairs within the blueprint's range against every
 *   partner rank and the nodes to send (see the file description for the two
 *   sides and the payloads).
 * - The pair of the local rank with itself is computed at once, in an OpenMP
 *   task, from its two sides merged: the driver nodes of the source side with
 *   the pool nodes of the target side, both local. The connections are stored
 *   in `incoming_connections_` under the local rank.
 * - If there is more than one rank, `communicate_connect_distributed_pair_data`
 *   exchanges the payloads with the remote partners and computes the
 *   connections of each pair when its payload arrives: those of the source
 *   side go to `outgoing_connections_` and those of the target side to
 *   `incoming_connections_`, under the partner rank.
 * - Last, the rank-paired seed counter of every partner rank in the result is
 *   advanced, so that the next call draws different random numbers, and the
 *   partner ranks without any connection are dropped from the result.
 *
 * The orchestration runs on one thread of the OpenMP team (`master`), while the
 * tile overlap (which completes first, in its own nested taskgroup) and the
 * connection tasks run as OpenMP tasks. The connections are reproducible for
 * the same number of ranks and threads per rank, as a multiset: their order is
 * not.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param dist_tns_source the tiles and node sequences of the source population
 *        on every rank
 * @param dist_tns_target the tiles and node sequences of the target population
 *        on every rank
 * @param tile_grid the tile grid, split
 * @param grid_neighborhood the rank neighborhood of the grid
 * @param grid_node_col the node coordinates of the grid, by tile and leaf
 * @param mc_array per-thread mask collections (a blueprint is required, the
 *        source and target masks are optional)
 * @param cg_array per-thread connection generators
 * @param rng_manager source of the random streams
 * @param timer_manager timers of the call
 * @param edge_wrap whether the grid wraps at its edges
 * @param only_neighborhood whether to consider only the partner ranks and the
 *        tiles in the neighborhood
 * @return the connections by partner rank: `outgoing_connections_` those whose
 *         sources are local nodes and `incoming_connections_` those whose
 *         targets are local nodes (the local rank itself appears only in the
 *         latter)
 * @throws std::invalid_argument see `validate_spatial_connections`; thrown
 * before any region or message.
 * @pre The timer manager is initialized (asserted), and the preconditions of
 * `compute_distributed_tile_overlap` hold.
 * @see communicate_connect_distributed_pair_data
 * @ingroup communication
 */
template <Coordinate CoordT>
DistributedConnectionInfo compute_distributed_spatial_connections(
    const DistributedTiledNodeSequenceMap &dist_tns_source,
    const DistributedTiledNodeSequenceMap &dist_tns_target,
    const TileGrid<CoordT> &tile_grid,
    const GridNeighborhood &grid_neighborhood,
    const GridNodeCollection<CoordT> &grid_node_col,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const TAArray<ConnectionGenerator> &cg_array,
    const RandomManager &rng_manager, const TimerManager &timer_manager,
    const bool edge_wrap, const bool only_neighborhood) {
  assert(timer_manager.is_initialized());

  validate_spatial_connections(dist_tns_source, dist_tns_target, tile_grid,
                               grid_neighborhood, mc_array);

  const auto rank_timer_registry = timer_manager.get_rank_registry();

  ScopedTimer connect_timer(rank_timer_registry,
                            "compute_distributed_spatial_connections_time");

  DistributedConnectionInfo dci;
  DistributedPairInfo<CoordT> dpi;
  RankPairInfo<CoordT> local_pairings;

#pragma omp parallel default(none)                                             \
    shared(dci, dpi, local_pairings, dist_tns_source, dist_tns_target,         \
               tile_grid, grid_neighborhood, grid_node_col, mc_array,          \
               cg_array, rng_manager, timer_manager)                           \
    firstprivate(rank_timer_registry, edge_wrap, only_neighborhood)
#pragma omp master
#pragma omp taskgroup
  {
    ScopedTimer tile_overlap_timer(rank_timer_registry,
                                   "compute_distributed_tile_overlap_time");

    const std::pair<bool, bool> available_targets = dispatch_bools(
        [&]<bool edge_wrap_v, bool only_neighborhood_v>() {
          return compute_distributed_tile_overlap<CoordT, edge_wrap_v,
                                                  only_neighborhood_v>(
              dpi, dist_tns_source, dist_tns_target, tile_grid,
              grid_neighborhood, grid_node_col, mc_array);
        },
        edge_wrap, only_neighborhood);

    tile_overlap_timer.stop();

    ScopedTimer node_overlap_timer(rank_timer_registry,
                                   "dispatch_distributed_node_overlap_time");

    if (available_targets.first) {
      const auto ssi_it =
          dpi.source_side_info_.find(grid_neighborhood.local_rank_);
      const auto tsi_it =
          dpi.target_side_info_.find(grid_neighborhood.local_rank_);
      [[maybe_unused]] const bool source_side =
          ssi_it != dpi.source_side_info_.end();
      [[maybe_unused]] const bool target_side =
          tsi_it != dpi.target_side_info_.end();
      assert(source_side == target_side &&
             source_side == available_targets.second);

      if (available_targets.second) {
        assert(ssi_it->second.sender_info_.data_payload_.empty() &&
               tsi_it->second.sender_info_.data_payload_.empty());

        local_pairings = std::move(ssi_it->second);
        local_pairings.receiver_info_ = std::move(tsi_it->second.sender_info_);

        dpi.source_side_info_.erase(ssi_it);
        dpi.target_side_info_.erase(tsi_it);

        const auto [emplace_it, success] = dci.incoming_connections_.emplace(
            grid_neighborhood.local_rank_, RankConnectionInfo());
        assert(success);

#pragma omp task default(none)                                                 \
    shared(local_pairings, mc_array, cg_array, rng_manager, timer_manager)     \
    firstprivate(emplace_it)
        compute_target_connections<CoordT, false>(
            emplace_it->second, local_pairings, mc_array, cg_array, rng_manager,
            timer_manager, emplace_it->first);
      }

      const bool empty_dpi =
          dpi.source_side_info_.empty() && dpi.target_side_info_.empty();
      assert(empty_dpi <= available_targets.first);

      if (!empty_dpi && grid_neighborhood.num_processes_ > 1) {
        ScopedTimer communicate_timer(
            rank_timer_registry, "dispatch_communicate_node_positions_time");

        communicate_connect_distributed_pair_data(dci, dpi, mc_array, cg_array,
                                                  rng_manager, timer_manager);
      }
    }
  }

  connect_timer.stop();

  ScopedTimer reseed_timer(rank_timer_registry, "seed_update_cleanup_time");

  for (auto &rank_map :
       {&dci.incoming_connections_, &dci.outgoing_connections_}) {
    auto rci_it = rank_map->begin();
    const auto rci_end = rank_map->end();
    while (rci_it != rci_end) {
      rng_manager.update_rank_paired_seed(rci_it->first);

      if (rci_it->second.partitioned_connections_.empty())
        rci_it = rank_map->erase(rci_it);
      else
        ++rci_it;
    }
  }

  return dci;
}

#ifdef HAVE_MPI
/**
 * @brief Posts one nonblocking send of the sender payload to every partner
 * rank of a side.
 *
 * Each payload goes as `MPI_UINT64_T` words to its partner rank on
 * `MPI_COMM_WORLD`, and the rank enters `request_queue.pending_ranks_`, since
 * the partner answers with the payload of its mirrored side. The sends are
 * completed by the caller, which keeps the payloads alive until then.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] request_queue the queue of the side; the ranks sent to are
 *        added to its pending ranks
 * @param[in,out] request_it position in the array of send requests, advanced
 *        by one request per partner rank
 * @param rank_info_map the rank pair infos of the side, by partner rank; the
 *        sender payload of each is sent
 * @param tag MPI tag of the messages: 0 for the source side, 1 for the target
 *        side
 * @pre No rank is pending yet, each payload is not empty (at least the minimal
 * header) and has fewer words than the maximum of `vp_t` (asserted), and the
 * request array has a slot for each entry of `rank_info_map`.
 * @see probe_payload_recv
 * @ingroup communication
 */
template <Coordinate CoordT>
void communicate_payload_async(
    QueuedRequests &request_queue,
    std::vector<MPI_Request>::iterator &request_it,
    const std::unordered_map<vp_t, RankPairInfo<CoordT>> &rank_info_map,
    const vp_t tag) {
  for (const auto &[rank, rpi] : rank_info_map) {
    assert(!request_queue.pending_ranks_.contains(rank) &&
           rpi.sender_info_.data_payload_.size() <
               std::numeric_limits<vp_t>::max());
    const auto payload_size =
        static_cast<vp_t>(rpi.sender_info_.data_payload_.size());
    assert(0 < payload_size);

    MPI_Isend(rpi.sender_info_.data_payload_.data(), payload_size, MPI_UINT64_T,
              rank, tag, MPI_COMM_WORLD, &(*request_it++));

    request_queue.pending_ranks_.insert(rank);
  }
}

/**
 * @brief Receives the payloads that have arrived from the pending ranks of a
 * side, without waiting for the others.
 *
 * Probes each pending rank for a message with `tag` (`MPI_Iprobe`); for one
 * that is there, sizes the receiver payload of the rank from the message count,
 * receives it and moves the rank from the pending to the done ranks. It
 * returns at once if no rank is pending.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] request_queue the queue of the side
 * @param[out] status status object of the probe, reused for every rank
 * @param[in,out] rank_info_map the rank pair infos of the side, by partner
 *        rank; the receiver payload of each received rank is filled
 * @param tag MPI tag of the messages to receive: the tag of the sends of the
 *        mirrored side
 * @pre Every pending rank has an entry in `rank_info_map` with an empty
 * receiver payload, and a message that is there is not empty (asserted).
 * @see communicate_payload_async
 * @ingroup communication
 */
template <Coordinate CoordT>
void probe_payload_recv(
    QueuedRequests &request_queue, MPI_Status &status,
    std::unordered_map<vp_t, RankPairInfo<CoordT>> &rank_info_map,
    const vp_t tag) {
  if (request_queue.pending_ranks_.empty())
    return;

  vp_t flag;
  auto ranks_it = request_queue.pending_ranks_.cbegin();
  const auto ranks_end = request_queue.pending_ranks_.cend();
  while (ranks_it != ranks_end) {
    flag = 0;
    MPI_Iprobe(*ranks_it, tag, MPI_COMM_WORLD, &flag, &status);
    if (flag) {
      int count = 0;
      MPI_Get_count(&status, MPI_UINT64_T, &count);
      assert(0 < count);

      const auto rank_map_it = rank_info_map.find(*ranks_it);
      assert(rank_map_it != rank_info_map.end() &&
             rank_map_it->second.receiver_info_.data_payload_.empty());
      rank_map_it->second.receiver_info_.data_payload_.resize(
          static_cast<size_t>(count));

      MPI_Recv(rank_map_it->second.receiver_info_.data_payload_.data(), count,
               MPI_UINT64_T, *ranks_it, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

      assert(!request_queue.done_ranks_.contains(*ranks_it));
      request_queue.done_ranks_.insert(*ranks_it);
      ranks_it = request_queue.pending_ranks_.erase(ranks_it);
    } else
      ++ranks_it;
  }
}

/**
 * @brief Starts, in an OpenMP task per rank, the connection computation of
 * every rank of a side whose payload has been received.
 *
 * Each done rank leaves the done ranks and gets an entry in
 * `connection_info_map`; its task rebuilds the received nodes
 * (`reconstruct_received_info`) and generates the connections of the pair
 * (`compute_target_connections`). The tasks are not waited for here: they end
 * with the taskgroup of the caller.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` on the target side, `false` on the
 *         source side
 * @param[in,out] request_queue the queue of the side; its done ranks are
 *        consumed
 * @param[in,out] connection_info_map the connections of the side by partner
 *        rank (`outgoing_connections_` or `incoming_connections_`); an entry
 *        is added for each dispatched rank
 * @param[in,out] rank_info_map the rank pair infos of the side, by partner
 *        rank
 * @param mc_array per-thread mask collections
 * @param cg_array per-thread connection generators
 * @param rng_manager source of the rank-paired random streams
 * @param timer_manager timers of the call
 * @pre Every done rank has an entry in `rank_info_map` and none in
 * `connection_info_map` (asserted).
 * @ingroup communication
 */
template <Coordinate CoordT, bool inverted_source_target>
void dispatch_connection_procedures(
    QueuedRequests &request_queue,
    std::unordered_map<vp_t, RankConnectionInfo> &connection_info_map,
    std::unordered_map<vp_t, RankPairInfo<CoordT>> &rank_info_map,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const TAArray<ConnectionGenerator> &cg_array,
    const RandomManager &rng_manager, const TimerManager &timer_manager) {
  if (request_queue.done_ranks_.empty())
    return;

  auto ranks_it = request_queue.done_ranks_.cbegin();
  const auto ranks_end = request_queue.done_ranks_.cend();
  while (ranks_it != ranks_end) {
    const auto rank_info_it = rank_info_map.find(*ranks_it);
    assert(rank_info_it != rank_info_map.end());
    ranks_it = request_queue.done_ranks_.erase(ranks_it);

    const auto [emplace_it, success] =
        connection_info_map.emplace(rank_info_it->first, RankConnectionInfo());
    assert(success);

    // The task gets pointers to the elements, not iterators: later emplaces
    // may rehash the map while the task runs, which invalidates iterators
    // but not pointers to the elements
    RankConnectionInfo *const connection_info = &emplace_it->second;
    RankPairInfo<CoordT> *const rank_info = &rank_info_it->second;
    const vp_t partner_rank = rank_info_it->first;

#pragma omp task default(none)                                                 \
    shared(mc_array, cg_array, rng_manager, timer_manager)                     \
    firstprivate(connection_info, rank_info, partner_rank)
    {
      reconstruct_received_info(rank_info->receiver_info_,
                                rank_info->remote_indexed_coord_cache_);
      compute_target_connections<CoordT, inverted_source_target>(
          *connection_info, *rank_info, mc_array, cg_array, rng_manager,
          timer_manager, partner_rank);
    }
  }
}
#endif

#ifdef HAVE_MPI
/**
 * @brief One step of the exchange loop for one side: receives the payloads that
 * arrived and dispatches the connection computations of the ranks done.
 *
 * The payloads are received with the mirrored tag: the source side receives
 * what the partners' target side sent with tag 1, the target side what the
 * partners' source side sent with tag 0 (`probe_payload_recv`), and the ranks
 * done are dispatched with `dispatch_connection_procedures`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target `true` on the target side, `false` on the
 *         source side
 * @param[in,out] request_queue the queue of the side
 * @param[out] status status object of the probe
 * @param[in,out] connection_info_map the connections of the side by partner
 *        rank
 * @param[in,out] rank_info_map the rank pair infos of the side, by partner
 *        rank
 * @param mc_array per-thread mask collections
 * @param cg_array per-thread connection generators
 * @param rng_manager source of the rank-paired random streams
 * @param timer_manager timers of the call
 * @return whether at least one rank was dispatched
 * @ingroup communication
 */
template <Coordinate CoordT, bool inverted_source_target>
inline bool probe_and_dispatch(
    QueuedRequests &request_queue, MPI_Status &status,
    std::unordered_map<vp_t, RankConnectionInfo> &connection_info_map,
    std::unordered_map<vp_t, RankPairInfo<CoordT>> &rank_info_map,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const TAArray<ConnectionGenerator> &cg_array,
    const RandomManager &rng_manager, const TimerManager &timer_manager) {
  probe_payload_recv(request_queue, status, rank_info_map,
                     inverted_source_target ? 0 : 1);

  if (request_queue.done_ranks_.empty())
    return false;

  dispatch_connection_procedures<CoordT, inverted_source_target>(
      request_queue, connection_info_map, rank_info_map, mc_array, cg_array,
      rng_manager, timer_manager);
  return true;
}
#endif

/**
 * @brief Exchanges the payloads with the remote partner ranks of both sides and
 * generates the connections of each pair as its payload arrives.
 *
 * All sends are posted first, one per partner rank and side (tag 0 for the
 * source side, tag 1 for the target side), and a single `MPI_Testall` lets MPI
 * start them. The local rank then loops over both sides, receiving the
 * payloads that arrived and dispatching the connection computation of each
 * (`probe_and_dispatch`), until no payload is pending or waiting on either
 * side; the loop never blocks on a particular rank, so the pairs whose payload
 * is already there are computed while the others are still in flight. When it
 * ends, the sends are completed with `MPI_Waitall` and the sender payloads are
 * released, since they are not read again: `clear` would keep their capacity
 * until the connection tasks finish. The timers of the stages (sending,
 * triggering, first and last dispatch, waiting) are in the rank registry.
 *
 * Every payload is sent even when it holds no node, and every send has its
 * receive on the partner (see the file description), so the loop ends. Without
 * MPI (`HAVE_MPI` undefined) it does nothing.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] distributed_connection_map the connections by partner rank:
 *        the entries of the source side are added to `outgoing_connections_`
 *        and those of the target side to `incoming_connections_`
 * @param[in,out] distributed_pair_data the rank pair infos of both sides by
 *        remote partner rank; the sender payloads are sent and then released
 * @param mc_array per-thread mask collections
 * @param cg_array per-thread connection generators
 * @param rng_manager source of the rank-paired random streams
 * @param timer_manager timers of the call
 * @pre The maps of `distributed_pair_data` hold only remote partner ranks
 * (the local pair is computed by the caller) and at least one entry in total
 * (asserted), with a prepared sender payload each.
 * @see compute_distributed_spatial_connections
 * @ingroup communication
 */
template <Coordinate CoordT>
void communicate_connect_distributed_pair_data(
    [[maybe_unused]] DistributedConnectionInfo &distributed_connection_map,
    [[maybe_unused]] DistributedPairInfo<CoordT> &distributed_pair_data,
    [[maybe_unused]] const TAArray<MaskCollection<CoordT>> &mc_array,
    [[maybe_unused]] const TAArray<ConnectionGenerator> &cg_array,
    [[maybe_unused]] const RandomManager &rng_manager,
    [[maybe_unused]] const TimerManager &timer_manager) {
#ifdef HAVE_MPI
  const auto num_requests = distributed_pair_data.source_side_info_.size() +
                            distributed_pair_data.target_side_info_.size();
  assert(0 < num_requests);

  std::vector<MPI_Request> send_requests(num_requests);
  auto req_it = send_requests.begin();

  QueuedRequests source_side_queue;
  QueuedRequests target_side_queue;

  const auto rank_timer_registry = timer_manager.get_rank_registry();

  ScopedTimer send_async_timer(rank_timer_registry,
                               "send_async_positions_time");

  if (!distributed_pair_data.source_side_info_.empty())
    communicate_payload_async(source_side_queue, req_it,
                              distributed_pair_data.source_side_info_,
                              0 // tag 0 for sending source side positions
    );

  if (!distributed_pair_data.target_side_info_.empty())
    communicate_payload_async(target_side_queue, req_it,
                              distributed_pair_data.target_side_info_,
                              1 // tag 1 for sending target side positions
    );

  assert(req_it == send_requests.end());

  send_async_timer.stop();

  ScopedTimer trigger_send_timer(rank_timer_registry, "trigger_send_timer");

  vp_t flag;
  MPI_Testall(static_cast<int>(send_requests.size()), send_requests.data(),
              &flag, MPI_STATUSES_IGNORE);

  trigger_send_timer.stop();

  ScopedTimer last_dispatch_timer(rank_timer_registry,
                                  "last_compute_connection_dispatch_timer");
  // Stopped by the first dispatch (later stops do nothing): num_requests > 0,
  // so at least one dispatch runs
  ScopedTimer first_dispatch_timer(rank_timer_registry,
                                   "first_compute_connection_dispatch_timer");

  MPI_Status status;
  while (!(source_side_queue.done_ranks_.empty() &&
           source_side_queue.pending_ranks_.empty()) ||
         !(target_side_queue.done_ranks_.empty() &&
           target_side_queue.pending_ranks_.empty())) {
    if (probe_and_dispatch<CoordT, false>(
            source_side_queue, status,
            distributed_connection_map.outgoing_connections_,
            distributed_pair_data.source_side_info_, mc_array, cg_array,
            rng_manager, timer_manager))
      first_dispatch_timer.stop();

    if (probe_and_dispatch<CoordT, true>(
            target_side_queue, status,
            distributed_connection_map.incoming_connections_,
            distributed_pair_data.target_side_info_, mc_array, cg_array,
            rng_manager, timer_manager))
      first_dispatch_timer.stop();
  }

  last_dispatch_timer.stop();

  ScopedTimer wait_send_timer(rank_timer_registry, "wait_send_timer");

  MPI_Waitall(static_cast<int>(send_requests.size()), send_requests.data(),
              MPI_STATUSES_IGNORE);

  // The sends completed: release the sender payloads (clear() would keep
  // their capacity until the connection tasks finish)
  for (const auto &rpi_map_ptr : {&distributed_pair_data.source_side_info_,
                                  &distributed_pair_data.target_side_info_})
    for (auto &rpi_pair : *rpi_map_ptr)
      std::vector<uint64_t>().swap(rpi_pair.second.sender_info_.data_payload_);
#endif
}
} // namespace sapi

#endif
