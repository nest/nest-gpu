/*
 *  mask_node_processing.h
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

#ifndef MASK_NODE_PROCESSING_H
#define MASK_NODE_PROCESSING_H

/**
 * @file mask_node_processing.h
 * @brief From the filtered nodes of a rank pair to connection tasks, and the
 * parallel generation of their connections.
 *
 * The tile filters (`mask_tile_processing.h`) leave, per rank pair, the leaf
 * pairs that can hold connected nodes (`TilePairInfo`) and the nodes of those
 * leaves that belong to the call's node sequence and passed the source and
 * target masks, all of them if a mask is not set
 * (`CommunicationInfo::filtered_coords_`, on both sides after the exchange).
 * This file turns them into `ConnectionTask`s, one per pivot leaf with every
 * leaf that combines with it, and runs the connection generator over the tasks
 * in parallel. The fixed degree rules require every leaf that can hold a
 * connection partner of the pivot leaf's nodes to be in the pivot leaf's one
 * task: for each node of the pivot leaf they gather the candidates of all
 * combined leaves and draw the fixed number of connections from them at once
 * (`generate_fixed_number_connections` in `connection_rules.h`), so a task
 * split over its combinations would draw the degree once per part and break
 * the degree accounting. The generator applies the blueprint's node test
 * (`mask.h`) to every node pair of a task; that verdict decides which pairs are
 * connection candidates, and the connection rule (probability or degree) then
 * decides which of them connect.
 *
 * A leaf is named in a task by a 64-bit key: the tile index in the high 32 bits
 * and the leaf index in the low 32 bits (tile and leaf index: see
 * `tile_geometry.h`). Tasks are keyed by their pivot leaf, so each pivot leaf
 * is one task however many leaves combine with it, and the combinations of a
 * task are sorted by their key so that the generated connections are
 * reproducible. The order of the tasks themselves follows the iteration order
 * of hash maps and is not reproducible, but the content of each task is, so
 * only the multiset of connections is.
 *
 * @ingroup masks
 */

#include <algorithm>
#include <cassert>
#include <vector>

#include "connection_generator.h"
#include "mask_containers.h"
#include "random_manager.h"
#include "sapi_forward_declarations.h"
#include "task_helpers.h"
#include "vp_interface.h"

namespace sapi {
// Forward definition to connection_containers.h
struct RankConnectionInfo;

/**
 * @brief Adds one combination of a pivot leaf and another leaf to the task of
 * the pivot leaf, creating the task if the pivot leaf has none yet.
 *
 * A new pivot key appends a task to `task_queue` (a deque, so the pointers
 * stored in `aggregation_map` stay valid). The combination is stored under its
 * key, which must be new for the task, and its node count is added to the
 * task's `total_possible_combinations_`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] aggregation_map pivot key to its task in `task_queue`
 * @param[in,out] task_queue the tasks, in creation order
 * @param pivot_view filtered nodes of the pivot leaf
 * @param combination_view filtered nodes of the leaf that combines with the
 * pivot leaf
 * @param image_displacements edge-wrap image displacements of the tile pair,
 * not owned
 * @param used_displacements bitmask of the images that keep the pair (bit `k`
 * for the image `k`)
 * @param pivot_key key of the pivot leaf
 * @param combination_key key of the combining leaf
 *
 * @pre if the pivot key already has a task, that task's pivot view equals
 * `pivot_view` and has no combination under `combination_key`
 */
template <Coordinate CoordT>
inline void
add_task(TaskMap<CoordT> &aggregation_map, TaskQueue<CoordT> &task_queue,
         const FilteredLeafView<CoordT> pivot_view,
         const FilteredLeafView<CoordT> combination_view,
         const std::vector<CoordT> *const image_displacements,
         const count_t used_displacements, const combined_idx_t pivot_key,
         const combined_idx_t combination_key) {
  static_assert(std::is_trivially_copyable_v<FilteredLeafView<CoordT>>);

  const auto [task_it, success] =
      aggregation_map.try_emplace(pivot_key, nullptr);

  if (success) {
    task_it->second = &task_queue.emplace_back(pivot_key, pivot_view).second;
  } else {
    assert(task_it->second->pivot_view_ == pivot_view);
  }

  [[maybe_unused]] const auto combination_emplace =
      task_it->second->possible_combinations_.emplace(
          combination_key,
          construct_possible_connections<CoordT>(
              used_displacements, image_displacements, combination_view));
  assert(combination_emplace.second);

  task_it->second->total_possible_combinations_ +=
      static_cast<nodeidx_t>(combination_view->second.size());
}

/**
 * @brief Builds the connection tasks of a rank pair from its leaf pairs and
 * its filtered nodes.
 *
 * Walks the tile pairings of `rpi`, and for every local leaf and remote leaf of
 * a kept leaf pair adds a combination to the task of the pivot leaf. Pairs
 * whose tile or leaf has no node in the filtered coordinates of its side were
 * filtered out by the masks and are skipped. With `aggregate_by_local` the
 * pivot is the local leaf and the combinations are the remote leaves, otherwise
 * the other way round, so one task holds all the combinations of one pivot
 * leaf.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam aggregate_by_local whether the pivot leaf of a task is the local leaf
 * (`true`) or the remote leaf (`false`)
 * @param[in,out] task_queue receives the tasks, in the order in which the tile
 * pairings and their leaf pairs are walked
 * @param rpi tile pairings of the rank pair and the filtered coordinates of
 * the sender side (local leaves) and the receiver side (remote leaves)
 *
 * @pre `rpi.tile_pairs_set_.valid_leaves_` (local pivot) or
 * `rpi.receiver_info_.total_received_num_leaves_` (remote pivot) is not
 * negative; it sizes the pivot map
 */
template <Coordinate CoordT, bool aggregate_by_local>
void generate_connection_tasks(TaskQueue<CoordT> &task_queue,
                               const RankPairInfo<CoordT> &rpi) {
  TaskMap<CoordT> aggregation_map;
  if constexpr (aggregate_by_local) {
    assert(0 <= rpi.tile_pairs_set_.valid_leaves_);
    aggregation_map.reserve(
        static_cast<std::size_t>(rpi.tile_pairs_set_.valid_leaves_));
  } else {
    assert(0 <= rpi.receiver_info_.total_received_num_leaves_);
    aggregation_map.reserve(static_cast<std::size_t>(
        rpi.receiver_info_.total_received_num_leaves_));
  }

  for (const auto &[local_tile_index, remote_tile_pairings] :
       rpi.tile_pairs_set_.tile_pairings_) {
    // Get aggregated local node coordinates
    const auto local_filtered_tile =
        rpi.sender_info_.filtered_coords_.find(local_tile_index);

    // Local tile index not found -> filtered out during masking
    if (local_filtered_tile == rpi.sender_info_.filtered_coords_.end() ||
        local_filtered_tile->second.empty())
      continue;

    const auto local_key_high = static_cast<combined_idx_t>(local_tile_index)
                                << 32;

    // Loop over remote tile pairings
    for (const auto &[remote_tile_index, tile_pair_info] :
         remote_tile_pairings) {
      if (tile_pair_info.aggregated_leaf_pairs_.empty())
        continue;

      // Get aggregated remote node coordinates
      const auto remote_filtered_tile =
          rpi.receiver_info_.filtered_coords_.find(remote_tile_index);

      // Remote tile not found -> filtered out during masking
      if (remote_filtered_tile == rpi.receiver_info_.filtered_coords_.end() ||
          remote_filtered_tile->second.empty())
        continue;

      assert(tile_pair_info.image_displacements_ != nullptr);

      const auto remote_key_high =
          static_cast<combined_idx_t>(remote_tile_index) << 32;

      // Loop over paired leafs aggregated by local leaf
      for (const auto &[local_leaf_index, remote_leaf_pairings] :
           tile_pair_info.aggregated_leaf_pairs_) {
        // Leaf pairing procedure guarantees that map entries
        // are only generated for matching pairs
        assert(!remote_leaf_pairings.empty());

        // Get node coordinates in local leaf
        const auto local_filtered_leaf =
            local_filtered_tile->second.find(local_leaf_index);

        // Local leaf not found -> filtered out during masking
        if (local_filtered_leaf == local_filtered_tile->second.end())
          continue;

        // If the local leaf is found then its vector cannot be empty
        assert(!local_filtered_leaf->second.empty());

        const auto local_key =
            local_key_high | static_cast<combined_idx_t>(local_leaf_index);

        // Loop over target leaf pairs
        for (const auto &[remote_leaf_index, used_displacements] :
             remote_leaf_pairings) {
          // Leaf pairing procedure guarantees that map entries
          // are only generated for matching pairs
          assert(0 < used_displacements);

          // Get node coordinates in remote leaf
          const auto remote_filtered_leaf =
              remote_filtered_tile->second.find(remote_leaf_index);

          // Remote leaf not found -> filtered out during masking
          if (remote_filtered_leaf == remote_filtered_tile->second.end())
            continue;

          if constexpr (aggregate_by_local) {
            add_task(aggregation_map, task_queue, local_filtered_leaf,
                     remote_filtered_leaf, tile_pair_info.image_displacements_,
                     used_displacements,
                     // Compose 64bit key made of tile index (high bits) and
                     // leaf index (low bits)
                     local_key,
                     remote_key_high |
                         static_cast<combined_idx_t>(remote_leaf_index));
          } else {
            add_task(aggregation_map, task_queue, remote_filtered_leaf,
                     local_filtered_leaf, tile_pair_info.image_displacements_,
                     used_displacements,
                     // Compose 64bit key made of tile index (high bits) and
                     // leaf index (low bits)
                     remote_key_high |
                         static_cast<combined_idx_t>(remote_leaf_index),
                     local_key);
          }
        }
      }
    }
  }
}

/**
 * @brief Generates the connections of a rank pair: builds its connection tasks
 * and runs the connection generator over them in parallel.
 *
 * Nothing is done, apart from releasing the inputs, when no tile pair or no
 * filtered node is left on a side. Otherwise the local thread's connection
 * generator gives `rci.aggregate_by_pool_indexes_` and
 * `rci.partition_connections_`, and the pivot side of the tasks follows from
 * them: the pivot leaf holds the sources, except for the fixed in-degree rule
 * (`ConnectionGenerator::aggregate_by_pool_indexes`), where it holds the
 * targets. The tasks are then balanced over the threads by their workload (the
 * number of pivot nodes times the number of possible combination nodes, every
 * pivot node being checked against every combination node) and processed by
 * `taskloop` tasks, one per bin. Each task keeps its queue index: it reseeds
 * the rank-paired RNG from its own key and writes its own slot of
 * `rci.procedural_connections_`, so the output does not depend on how the tasks
 * were assigned to threads. The generated connections are counted in
 * `rci.total_generated_connections_`. Connections across ranks skip the
 * self-connection check, since their nodes are never the same node.
 *
 * The tile pairings and the filtered coordinates of both sides and the
 * received coordinate cache are released at the end, since they are not read
 * again.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam inverted_source_target whether the local rank holds the targets of
 * the pairs (`true`) or the sources (`false`)
 * @param[out] rci connections of the rank pair: one
 * `ProceduralConnectivityBlocks` per task, and the connection generator's
 * sort and partition flags
 * @param[in,out] rpi rank pair info with the tile pairings and the filtered
 * coordinates; its inputs are released
 * @param mc_array mask collection of every thread
 * @param cg_array connection generator of every thread
 * @param rng_manager source of the rank-paired RNGs
 * @param target_rank partner rank of the pair, which seeds the RNG of the
 * tasks
 *
 * @pre `rci.procedural_connections_` is empty, the arrays and the RNG manager
 * are initialized and `target_rank` is not negative
 */
template <Coordinate CoordT, bool inverted_source_target>
void compute_displacement_checks_across_tile_pairs(
    RankConnectionInfo &rci, RankPairInfo<CoordT> &rpi,
    const TAArray<MaskCollection<CoordT>> &mc_array,
    const TAArray<ConnectionGenerator> &cg_array,
    const RandomManager &rng_manager, const vp_t target_rank) {
  assert(rci.procedural_connections_.empty() && mc_array.is_initialized() &&
         cg_array.is_initialized() && rng_manager.is_initialized() &&
         0 <= target_rank);

  // In the unlikely case that tiles passed mask filter
  // but no nodes in the tile passed the mask filter
  // (possible either in sender and/or receiver side)
  // then no work to be done
  if (rpi.tile_pairs_set_.tile_pairings_.empty() ||
      rpi.sender_info_.filtered_coords_.empty() ||
      rpi.receiver_info_.filtered_coords_.empty()) {
    rpi.tile_pairs_set_.tile_pairings_.clear();
    rpi.sender_info_.filtered_coords_.clear();
    rpi.receiver_info_.filtered_coords_.clear();
    rpi.remote_indexed_coord_cache_.clear();
    return;
  }

  const auto local_cg = cg_array.get_local_thread_item();
  rci.aggregate_by_pool_indexes_ = local_cg->aggregate_by_pool_indexes();
  rci.partition_connections_ = local_cg->partition_connections_;

  TaskQueue<CoordT> task_queue;
  if (inverted_source_target == rci.aggregate_by_pool_indexes_)
    generate_connection_tasks<CoordT, true>(task_queue, rpi);
  else
    generate_connection_tasks<CoordT, false>(task_queue, rpi);

  rpi.tile_pairs_set_.tile_pairings_.clear();

  if (!task_queue.empty()) {
    const auto num_threads = get_max_omp_threads();
    assert(0 < num_threads);
    rci.procedural_connections_.resize(task_queue.size());

    // Balance the entries over the threads by workload; each entry keeps its
    // queue index, so it still reseeds from its own key and writes its own
    // output slot: the output does not depend on the assignment
    std::vector<std::size_t> workloads;
    workloads.reserve(task_queue.size());
    // Workload estimate of a task: every pivot node is checked against every
    // possible combination node
    for (const auto &id_task_pair : task_queue) {
      const auto &task = id_task_pair.second;
      assert(0 <= task.total_possible_combinations_);
      workloads.push_back(
          task.pivot_view_->second.size() *
          static_cast<std::size_t>(task.total_possible_combinations_));
    }
    const auto task_bins = balance_into_bins(
        workloads,
        std::min(static_cast<std::size_t>(num_threads), task_queue.size()));
    const std::size_t num_bins = task_bins.size();

#pragma omp taskloop num_tasks(strict : num_bins) default(none)                \
    shared(rci, cg_array, mc_array, rng_manager, task_queue, task_bins)        \
    firstprivate(target_rank, num_bins)
    for (std::size_t bin = 0; bin < num_bins; ++bin) {
      const auto tid = get_thread_num();
      const auto &cg = *cg_array.get_thread_item(tid);
      const auto &blueprint = mc_array.get_thread_item(tid)->blueprint_;
      std::size_t bin_conns = 0;

      for (const auto task_index : task_bins[bin]) {
        auto &id_task_pair = task_queue[task_index];
        bin_conns += cg.generate_connections(
            *rng_manager.reseed_rank_paired_rng(
                tid, static_cast<rng_seed_t>(target_rank),
                inverted_source_target, id_task_pair.first),
            rci.procedural_connections_[task_index], id_task_pair.second,
            blueprint,
            rng_manager.local_rank_ != static_cast<rng_seed_t>(target_rank));
      }

#pragma omp atomic
      rci.total_generated_connections_ += bin_conns;
    }
  }

  rpi.sender_info_.filtered_coords_.clear();
  rpi.receiver_info_.filtered_coords_.clear();
  rpi.remote_indexed_coord_cache_.clear();
}
} // namespace sapi

#endif
