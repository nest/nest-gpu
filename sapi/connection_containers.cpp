/*
 *  connection_containers.cpp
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

/**
 * @file connection_containers.cpp
 * @brief Definitions of the connection containers: filling the arrays of a
 * partition and consolidating the connection blocks of a rank pair into
 * partitions.
 *
 * The declarations and their documentation are in `connection_containers.h`;
 * this file documents only its file-local helpers. The terms connection block,
 * pivot, partition and connection bounds are defined in that file's block.
 *
 * @ingroup connections
 */

#include <bit>
#include <cassert>
#include <cstddef>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "connection_containers.h"
#include "vp_interface.h"

namespace sapi {
void ConnectionVectors::prepare_vectors(const std::size_t size) {
  assert(connection_sources_.empty() && connection_targets_.empty() &&
         connection_weights_.empty() && connection_delays_.empty());

  if (size == 0)
    return;

  connection_sources_.resize(size);
  connection_targets_.resize(size);
  connection_weights_.resize(size);
  connection_delays_.resize(size);

  sizes_ = size;
}

std::unordered_multimap<combined_idx_t, combined_idx_t>
RankConnectionInfo::build_connection_map() const {
  std::unordered_multimap<combined_idx_t, combined_idx_t> conn_map;
  conn_map.reserve(total_generated_connections_);
  const conn_param_t *weights;
  const conn_param_t *delays;
  for (const auto &conn_vec : partitioned_connections_) {
    weights = conn_vec.connection_weights_.data();
    delays = conn_vec.connection_delays_.data();
    for (std::size_t conn_idx = 0; conn_idx < conn_vec.sizes_; ++conn_idx) {
      const conn_index_t weight =
          std::bit_cast<conn_index_t>(weights[conn_idx]);
      const conn_index_t delay = std::bit_cast<conn_index_t>(delays[conn_idx]);

      conn_map.emplace(
          (static_cast<combined_idx_t>(conn_vec.connection_sources_[conn_idx])
           << 32) |
              static_cast<combined_idx_t>(
                  conn_vec.connection_targets_[conn_idx]),
          (static_cast<combined_idx_t>(weight) << 32) |
              static_cast<combined_idx_t>(delay));
    }
  }

  return conn_map;
}

namespace {
/**
 * @brief Writes the connections of one block through the four array iterators
 * and widens the bounds by their indexes.
 *
 * The block's index (`pivot`) is the source and a connection info's index the
 * target, or the other way round with `inverted_pivot`. The pivot is added to
 * the bounds once, the info indexes one by one.
 *
 * @tparam inverted_pivot whether the pivot is the target instead of the source
 * @param[in,out] source_it write position in the source array, advanced past
 * the block
 * @param[in,out] target_it write position in the target array, advanced
 * @param[in,out] weight_it write position in the weight array, advanced
 * @param[in,out] delay_it write position in the delay array, advanced
 * @param conn_vec the connection infos of the block
 * @param pivot index of the block
 * @param[in,out] bounds bounds to widen
 * @pre each array has room for `conn_vec.size()` entries after its iterator
 */
template <bool inverted_pivot>
void copy_to_connection_vector(std::vector<conn_index_t>::iterator &source_it,
                               std::vector<conn_index_t>::iterator &target_it,
                               std::vector<conn_param_t>::iterator &weight_it,
                               std::vector<conn_param_t>::iterator &delay_it,
                               const std::deque<ConnectionInfo> &conn_vec,
                               const conn_index_t pivot,
                               ConnectionBounds &bounds) {
  if constexpr (inverted_pivot) {
    bounds.update_first_last_target(pivot);
    for (const auto &conn : conn_vec) {
      *source_it++ = conn.index_;
      *target_it++ = pivot;
      *weight_it++ = conn.weight_;
      *delay_it++ = conn.delay_;

      bounds.update_first_last_source(conn.index_);
    }
  } else {
    bounds.update_first_last_source(pivot);
    for (const auto &conn : conn_vec) {
      *source_it++ = pivot;
      *target_it++ = conn.index_;
      *weight_it++ = conn.weight_;
      *delay_it++ = conn.delay_;

      bounds.update_first_last_target(conn.index_);
    }
  }
}

/**
 * @brief Writes the connections of every non-empty block of a task through the
 * four array iterators, in block order.
 *
 * Overload for the blocks of a task: it calls the overload for one block on
 * each block that has connections.
 *
 * @tparam inverted_pivot whether a block's index is the target instead of the
 * source
 * @param[in,out] source_it write position in the source array, advanced past
 * the blocks
 * @param[in,out] target_it write position in the target array, advanced
 * @param[in,out] weight_it write position in the weight array, advanced
 * @param[in,out] delay_it write position in the delay array, advanced
 * @param proc_bloc the blocks of one connection task
 * @param[in,out] bounds bounds to widen
 * @pre each array has room for all the connections of `proc_bloc` after its
 * iterator
 */
template <bool inverted_pivot>
void copy_to_connection_vector(std::vector<conn_index_t>::iterator &source_it,
                               std::vector<conn_index_t>::iterator &target_it,
                               std::vector<conn_param_t>::iterator &weight_it,
                               std::vector<conn_param_t>::iterator &delay_it,
                               const ProceduralConnectivityBlocks &proc_bloc,
                               ConnectionBounds &bounds) {
  for (auto &conn_block : proc_bloc) {
    if (conn_block.second.empty())
      continue;

    copy_to_connection_vector<inverted_pivot>(source_it, target_it, weight_it,
                                              delay_it, conn_block.second,
                                              conn_block.first, bounds);
  }
}

} // namespace

void ConnectionVectors::copy_from_procedural_connections(
    const std::vector<ProceduralConnectivityBlocks> &procedural_connections,
    const std::size_t total_procedural_connections, const bool inverted_pivot) {
  prepare_vectors(total_procedural_connections);

  auto source_it = connection_sources_.begin();
  auto target_it = connection_targets_.begin();
  auto weight_it = connection_weights_.begin();
  auto delay_it = connection_delays_.begin();

  if (inverted_pivot) {
    for (const auto &proc_bloc : procedural_connections) {
      if (proc_bloc.empty())
        continue;

      copy_to_connection_vector<true>(source_it, target_it, weight_it, delay_it,
                                      proc_bloc, bounds_);
    }
  } else {
    for (const auto &proc_bloc : procedural_connections) {
      if (proc_bloc.empty())
        continue;

      copy_to_connection_vector<false>(source_it, target_it, weight_it,
                                       delay_it, proc_bloc, bounds_);
    }
  }

  assert(source_it == connection_sources_.end());
}

namespace {
/**
 * @brief Appends a connection to a partition, creating the partition when it
 * is the next one.
 *
 * Partition numbers are produced in order (the `k`-th connection of a pivot or
 * of a source index goes to partition `k`), so `p_index` is at most the
 * current number of partitions.
 *
 * @param[in,out] procedural_partitions the partitions, each a deque of (pivot
 * index, connection info) pairs
 * @param p_index number of the partition to append to
 * @param pivot index of the connection's block
 * @param conn the connection info
 * @pre `0 <= p_index <= procedural_partitions.size()` (asserted)
 */
inline void
add_to_partition(std::deque<std::deque<std::pair<conn_index_t, ConnectionInfo>>>
                     &procedural_partitions,
                 const nodeidx_t p_index, const conn_index_t pivot,
                 const ConnectionInfo &conn) {
  assert(0 <= p_index &&
         std::cmp_less_equal(p_index, procedural_partitions.size()));
  if (std::cmp_equal(p_index, procedural_partitions.size()))
    procedural_partitions.emplace_back();

  procedural_partitions[static_cast<std::size_t>(p_index)].emplace_back(pivot,
                                                                        conn);
}

/**
 * @brief Distributes the connections of all blocks over partitions and
 * releases the blocks.
 *
 * Without `inverted_pivot` the `k`-th connection of each block goes to
 * partition `k` (a local counter per block). With it, the `k`-th occurrence of
 * each source index goes to partition `k`, counted over all the blocks in the
 * order they are walked, which is the order of `procedural_connections`. A
 * partition therefore holds no source index twice, and the repeated pairs that
 * multiplicity produces fall in different partitions. Each block is cleared
 * as soon as it has been copied, and the outer buffer is released with a swap
 * (the member stays alive after the call, so `clear` would keep its
 * capacity).
 *
 * @tparam inverted_pivot whether a block's index is the target instead of the
 * source
 * @param[in,out] procedural_connections the blocks of each connection task;
 * released
 * @return the partitions, each a deque of (pivot index, connection info) pairs
 * in the order the connections were walked
 */
template <bool inverted_pivot>
std::deque<std::deque<std::pair<conn_index_t, ConnectionInfo>>>
generate_connection_partitions(
    std::vector<ProceduralConnectivityBlocks> &procedural_connections) {
  // An outer deque, not a vector: std::deque's move constructor is not
  // noexcept, so a growing vector would copy every partition
  std::deque<std::deque<std::pair<conn_index_t, ConnectionInfo>>>
      procedural_partitions;

  if constexpr (inverted_pivot) {
    std::unordered_map<conn_index_t, nodeidx_t> indexes;
    for (auto &proc_bloc : procedural_connections) {
      for (auto &[pivot, connections] : proc_bloc) {
        for (const auto &conn : connections)
          add_to_partition(procedural_partitions, indexes[conn.index_]++, pivot,
                           conn);

        connections.clear();
      }

      proc_bloc.clear();
    }
  } else {
    for (auto &proc_bloc : procedural_connections) {
      for (auto &[pivot, connections] : proc_bloc) {
        nodeidx_t index = 0;
        for (const auto &conn : connections)
          add_to_partition(procedural_partitions, index++, pivot, conn);

        connections.clear();
      }

      proc_bloc.clear();
    }
  }

  // Release the outer buffer too: the connection map keeps this member
  std::vector<ProceduralConnectivityBlocks>().swap(procedural_connections);

  return procedural_partitions;
}

/**
 * @brief Splits the connections of a rank pair into partitions and stores them
 * as `ConnectionVectors`.
 *
 * Distributes the connections with `generate_connection_partitions`, resizes
 * `consolidated_partitions` to the number of partitions and fills the arrays
 * and bounds of each partition in parallel, one OpenMP `taskloop` task per
 * thread.
 *
 * @tparam inverted_pivot whether a block's index is the target instead of the
 * source
 * @param[in,out] procedural_connections the blocks of each connection task;
 * released
 * @param[out] consolidated_partitions one `ConnectionVectors` per partition
 * @pre `consolidated_partitions` is empty
 */
template <bool inverted_pivot>
void consolidate_partitions(
    std::vector<ProceduralConnectivityBlocks> &procedural_connections,
    std::vector<ConnectionVectors> &consolidated_partitions) {
  auto procedural_partitions =
      generate_connection_partitions<inverted_pivot>(procedural_connections);

  const auto num_threads = get_max_omp_threads();
  assert(procedural_partitions.size() < std::numeric_limits<nodeidx_t>::max());
  const auto total_partitions =
      static_cast<nodeidx_t>(procedural_partitions.size());
  consolidated_partitions.resize(static_cast<std::size_t>(total_partitions));

#pragma omp taskloop num_tasks(strict : num_threads) default(none)             \
    shared(procedural_partitions, consolidated_partitions)                     \
    firstprivate(total_partitions)
  for (nodeidx_t p_index = 0; p_index < total_partitions; ++p_index) {
    auto &procedural_partition =
        procedural_partitions[static_cast<std::size_t>(p_index)];
    auto &partition =
        consolidated_partitions[static_cast<std::size_t>(p_index)];

    assert(!procedural_partition.empty());
    partition.prepare_vectors(procedural_partition.size());

    for (std::size_t c_index = 0; c_index < partition.sizes_; ++c_index) {
      const auto &index_conn_pair = procedural_partition[c_index];

      if constexpr (inverted_pivot) {
        partition.connection_sources_[c_index] = index_conn_pair.second.index_;
        partition.connection_targets_[c_index] = index_conn_pair.first;

        partition.bounds_.update_first_last_source(
            index_conn_pair.second.index_);
        partition.bounds_.update_first_last_target(index_conn_pair.first);
      } else {
        partition.connection_sources_[c_index] = index_conn_pair.first;
        partition.connection_targets_[c_index] = index_conn_pair.second.index_;

        partition.bounds_.update_first_last_source(index_conn_pair.first);
        partition.bounds_.update_first_last_target(
            index_conn_pair.second.index_);
      }

      partition.connection_weights_[c_index] = index_conn_pair.second.weight_;
      partition.connection_delays_[c_index] = index_conn_pair.second.delay_;
    }

    procedural_partition.clear();
  }
}

} // namespace

void RankConnectionInfo::consolidate_connection_map() {
  assert(partitioned_connections_.empty());

  if (total_generated_connections_ < 1)
    return;

  assert(!procedural_connections_.empty());

  if (partition_connections_) {
    if (aggregate_by_pool_indexes_)
      consolidate_partitions<true>(procedural_connections_,
                                   partitioned_connections_);
    else
      consolidate_partitions<false>(procedural_connections_,
                                    partitioned_connections_);
  } else {
    partitioned_connections_.resize(1);
    partitioned_connections_[0].copy_from_procedural_connections(
        procedural_connections_, total_generated_connections_,
        aggregate_by_pool_indexes_);

    // Release the outer buffer too: the connection map is kept until cleared
    std::vector<ProceduralConnectivityBlocks>().swap(procedural_connections_);
  }
}
} // namespace sapi
