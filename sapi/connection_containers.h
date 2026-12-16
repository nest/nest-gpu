/*
 *  connection_containers.h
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

#ifndef CONNECTION_CONTAINERS_H
#define CONNECTION_CONTAINERS_H

/**
 * @file connection_containers.h
 * @brief Containers of the connections SAPI generates: the work units of the
 * connection generators, the connections of one node, of one partner rank and
 * of a whole connection call.
 *
 * Terms used by the connection files (`connection_generator.h`,
 * `connection_rules.h`, `mask_node_processing.h`, `spatial_communication.h`):
 * - A *connection candidate* is a pair of a driver node and a pool node that
 *   the blueprint's node test accepts (`mask.h`). The driver node is a node of
 *   the source population, where the blueprint is placed, and the pool node a
 *   node of the target population; driver and pool tiles are defined in
 *   `spatial_communication.h`. The connection rule (a probability draw or a
 *   fixed degree selection, `connection_rules.h`) then decides which
 *   candidates become connections.
 * - A *connection info* (`ConnectionInfo`) is one generated connection as
 *   stored in a block: the index of the node at the end that the block's
 *   index does not name, and the weight and delay computed from the pair's
 *   displacement.
 * - A *connection block* is the pair of a *pivot* node's index and the deque of
 *   the connection infos generated for that node (an entry of
 *   `ProceduralConnectivityBlocks`). The pivot nodes of a task are the nodes
 *   of its pivot leaf. They are driver nodes, so a block lists the pool nodes
 *   of its driver, except with the fixed in-degree rule, where they are pool
 *   nodes and a block lists the driver nodes of its pool node
 *   (`ConnectionGenerator::aggregate_by_pool_indexes`,
 *   `RankConnectionInfo::aggregate_by_pool_indexes_`).
 * - A *connection task* (`ConnectionTask`) is the unit of work of a connection
 *   generator: one pivot leaf of a rank pair with its filtered nodes, and
 *   every leaf that combines with it in a leaf pair (the term leaf is defined
 *   in `tile_geometry.h`). `mask_node_processing.h` builds the tasks and runs
 *   the generator over them; a task's connection blocks are one
 *   `ProceduralConnectivityBlocks`.
 * - The *connection bounds* (`ConnectionBounds`) of a set of connections are
 *   its smallest and largest source index and its smallest and largest target
 *   index.
 * - A *partition* is a group of the connections of a rank pair in which no
 *   source index occurs twice, stored as one `ConnectionVectors`. The
 *   connection call requests partitions with
 *   `ConnectionParameters::partition_connections_`; otherwise one
 *   `ConnectionVectors` holds all the connections of the rank pair, with no
 *   such guarantee.
 * - The *distributed connection result* (`DistributedConnectionInfo`) is what
 *   a connection call leaves on the local rank: for each partner rank, the
 *   connections the local rank holds the sources of (outgoing) and the ones it
 *   holds the targets of (incoming), as a `RankConnectionInfo`. The CAPI hands
 *   it out as read-only zero-copy *views* (`api_converters.h`): pointers to
 *   the arrays of each partition, valid until the result is cleared
 *   (`DistributedConnectionInfo::clear`) or destroyed. The per-rank counts
 *   are exported as `ConnectionCounts` (`spatial_containers.h`).
 *
 * Only the multiset of connections is reproducible, not their order: the
 * order depends on the insertion order of the leaf pairs, which concurrent
 * tasks fill, and so on the order of the connection task queue (the content of
 * each task is deterministic). The order inside a partition and which
 * connection of a driver falls in which partition follow it.
 *
 * @ingroup connections
 */

#include <algorithm>
#include <cstddef>
#include <deque>
#include <limits>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "node_containers.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief One generated connection as stored in a connection block.
 *
 * The block's own index names one end of the connection (the pivot node); the
 * stored index names the other end: the pool node for a block of a driver
 * node, the driver node for a block of a pool node (see the file block).
 *
 * @ingroup connections
 */
struct ConnectionInfo {
  /** Index of the node at the end that the block's index does not name. */
  conn_index_t index_;
  /** Weight computed from the pair's displacement. */
  conn_param_t weight_;
  /** Delay computed from the pair's displacement. */
  conn_param_t delay_;

  /**
   * @brief Member-wise equality.
   *
   * @return whether index, weight and delay are equal
   * @note Used only by the tests; the library itself never calls it.
   */
  bool operator==(const ConnectionInfo &) const = default;
};

/**
 * @brief Builds a `ConnectionInfo` from its three members.
 *
 * Hot-path exception to `emplace_back(args...)`: the per-connection loops
 * build the `ConnectionInfo` here and move it in. Forwarding (index, weight,
 * delay) to the deque's in-place aggregate construction measured about 8%
 * slower on the circle and source/target mask scenarios (medians over four
 * code placements, 2026-11-28).
 *
 * @param index index of the node at the end the block does not name
 * @param weight connection weight
 * @param delay connection delay
 * @return the connection info
 * @ingroup connections
 */
inline ConnectionInfo construct_connection_info(const conn_index_t index,
                                                const conn_param_t weight,
                                                const conn_param_t delay) {
  return {.index_ = index, .weight_ = weight, .delay_ = delay};
}

/**
 * @brief The connection blocks of one connection task: for each pivot node of
 * the task's pivot leaf, the pivot index and its connections.
 *
 * The generators size it once to the number of pivot nodes (a pivot node
 * without connections keeps an empty block) and fill the blocks in the order
 * of the pivot leaf's filtered nodes.
 *
 * Connections are aggregated per pivot index, one index per container, rather
 * than stored with an index per connection. This bounds the memory when both
 * the number of indexes and the number of connections per index are large.
 *
 * The connection lists are deques, since they grow in fixed steps without
 * copying. Vectors were used first: their geometric growth over-allocated the
 * lists and copied them on every reallocation. Only the inner lists are
 * deques: the outer vector is sized once and never regrown.
 *
 * @see ConnectionInfo
 * @ingroup connections
 */
typedef std::vector<std::pair<conn_index_t, std::deque<ConnectionInfo>>>
    ProceduralConnectivityBlocks;

/**
 * @brief Smallest and largest source and target index of a set of
 * connections.
 *
 * A default-constructed object is the bounds of the empty set: the first
 * indexes are the largest `conn_index_t` and the last ones 0, so merging it
 * with other bounds changes nothing.
 *
 * @ingroup connections
 */
struct ConnectionBounds {
  /** Smallest source index. */
  conn_index_t first_source_index_ = std::numeric_limits<conn_index_t>::max();
  /** Largest source index. */
  conn_index_t last_source_index_ = 0;
  /** Smallest target index. */
  conn_index_t first_target_index_ = std::numeric_limits<conn_index_t>::max();
  /** Largest target index. */
  conn_index_t last_target_index_ = 0;

  /**
   * @brief Widens the bounds to include the bounds of another set.
   *
   * @param cb bounds to include
   */
  void update_bounds(const ConnectionBounds &);

  /**
   * @brief Widens the source bounds to include one source index.
   *
   * @param index source index
   */
  void update_first_last_source(const conn_index_t index);

  /**
   * @brief Widens the target bounds to include one target index.
   *
   * @param index target index
   */
  void update_first_last_target(const conn_index_t index);
};

inline void ConnectionBounds::update_bounds(const ConnectionBounds &cb) {
  first_source_index_ = std::min(first_source_index_, cb.first_source_index_);
  last_source_index_ = std::max(last_source_index_, cb.last_source_index_);
  first_target_index_ = std::min(first_target_index_, cb.first_target_index_);
  last_target_index_ = std::max(last_target_index_, cb.last_target_index_);
}

inline void
ConnectionBounds::update_first_last_source(const conn_index_t index) {
  first_source_index_ = std::min(index, first_source_index_);
  last_source_index_ = std::max(index, last_source_index_);
}

inline void
ConnectionBounds::update_first_last_target(const conn_index_t index) {
  first_target_index_ = std::min(index, first_target_index_);
  last_target_index_ = std::max(index, last_target_index_);
}

/**
 * @brief The connections of one partition as four parallel arrays, with their
 * bounds.
 *
 * Connection `i` is the quadruple of `connection_sources_[i]`,
 * `connection_targets_[i]`, `connection_weights_[i]` and
 * `connection_delays_[i]`. The arrays hold `sizes_` entries once filled.
 * Their order is not reproducible (see the file block).
 *
 * The struct is movable only: it cannot be copied.
 *
 * @ingroup connections
 */
struct ConnectionVectors {
  /** Number of connections in each of the arrays. */
  std::size_t sizes_ = 0;
  /** Bounds of the source and target indexes of the connections. */
  ConnectionBounds bounds_;

  /** Source index of each connection. */
  std::vector<conn_index_t> connection_sources_;
  /** Target index of each connection. */
  std::vector<conn_index_t> connection_targets_;
  /** Weight of each connection. */
  std::vector<conn_param_t> connection_weights_;
  /** Delay of each connection. */
  std::vector<conn_param_t> connection_delays_;

  /** Creates empty vectors. */
  ConnectionVectors() noexcept = default;

  /** @cond */
  ConnectionVectors(const ConnectionVectors &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of other vectors. */
  ConnectionVectors(ConnectionVectors &&) noexcept = default;

  /** Destroys the vectors. */
  ~ConnectionVectors() noexcept = default;

  /** @cond */
  ConnectionVectors &operator=(const ConnectionVectors &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of other vectors.
   *
   * @return this object
   */
  ConnectionVectors &operator=(ConnectionVectors &&) noexcept = default;

  /**
   * @brief Sizes the four arrays to `size` entries and sets `sizes_`.
   *
   * The entries are value-initialized. Nothing is done for `size == 0`.
   *
   * @param size number of connections
   * @pre the four arrays are empty (asserted)
   */
  void prepare_vectors(const std::size_t size);

  /**
   * @brief Fills the arrays with the connections of all the given blocks.
   *
   * Sizes the arrays to `total_procedural_connections` and writes the
   * connections of the blocks one after the other, in the order of
   * `procedural_connections` and of the blocks inside it; the connections of
   * a block stay together. A block's index is the source and a connection
   * info's index the target, or the other way round with `inverted_pivot`.
   * `bounds_` is widened by the indexes of every non-empty block. The blocks
   * are only read: the caller releases them.
   *
   * @param procedural_connections the blocks of each connection task
   * @param total_procedural_connections number of connections in all the
   * blocks
   * @param inverted_pivot whether a block's index is the target (the blocks
   * are keyed by pool nodes) instead of the source
   * @pre the arrays are empty (asserted) and
   * `total_procedural_connections` equals the number of connection infos in
   * `procedural_connections` (the end of the fill is asserted)
   */
  void copy_from_procedural_connections(
      const std::vector<ProceduralConnectivityBlocks> &procedural_connections,
      const std::size_t total_procedural_connections,
      const bool inverted_pivot);
};

/**
 * @brief The connections between the local rank and one partner rank: first
 * as the blocks of the connection tasks, then consolidated into partitions.
 *
 * The generators fill `procedural_connections_` (one
 * `ProceduralConnectivityBlocks` per task, in the order of the task queue) and
 * `total_generated_connections_`, and set the two flags from the connection
 * generator. `consolidate_connection_map` then moves the connections to
 * `partitioned_connections_` and releases the blocks. Only the multiset of
 * connections is reproducible, not their order (see the file block).
 *
 * The struct is movable only.
 *
 * @ingroup connections
 */
struct RankConnectionInfo {
  /**
   * Whether the blocks are keyed by pool (target) index; set from
   * `ConnectionGenerator::aggregate_by_pool_indexes`.
   */
  bool aggregate_by_pool_indexes_ = false;

  /** Whether the consolidation splits the connections into partitions. */
  bool partition_connections_ = false;

  /** Number of connections generated, over all tasks. */
  std::size_t total_generated_connections_ = 0;

  /**
   * The blocks of each connection task, in the order of the task queue. Empty
   * once consolidated.
   */
  std::vector<ProceduralConnectivityBlocks> procedural_connections_;

  /**
   * The consolidated connections: one `ConnectionVectors` per partition with
   * `partition_connections_`, otherwise one holding all of them. Empty before
   * the consolidation and when no connection was generated.
   */
  std::vector<ConnectionVectors> partitioned_connections_;

  /** Creates an empty rank connection info. */
  RankConnectionInfo() noexcept = default;

  /** @cond */
  RankConnectionInfo(const RankConnectionInfo &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another rank connection info. */
  RankConnectionInfo(RankConnectionInfo &&) noexcept = default;

  /** Destroys the rank connection info. */
  ~RankConnectionInfo() noexcept = default;

  /** @cond */
  RankConnectionInfo &operator=(const RankConnectionInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another rank connection info.
   *
   * @return this object
   */
  RankConnectionInfo &operator=(RankConnectionInfo &&) noexcept = default;

  /**
   * @brief Whether both hold the same multiset of consolidated connections.
   *
   * Compares `build_connection_map` of both, so the order, the partitioning
   * and the flags do not matter; weights and delays are compared bit for bit.
   *
   * @param tci rank connection info to compare with
   * @return whether the connection multisets are equal
   * @note Used only by the tests; the library itself never calls it.
   */
  bool operator==(const RankConnectionInfo &) const;

  /**
   * @brief The consolidated connections as a multimap from the (source,
   * target) pair to the (weight, delay) pair.
   *
   * The key holds the source index in its high 32 bits and the target index in
   * its low 32 bits. The value holds the bits of the weight in its high 32
   * bits and those of the delay in its low 32 bits. A multimap keeps repeated
   * pairs (multiplicity). Only `partitioned_connections_` is read, so call it
   * after `consolidate_connection_map`.
   *
   * @return the connection multimap, reserved for
   * `total_generated_connections_` entries
   * @note Used only by the tests and by `operator==`; the library itself
   * never calls it.
   */
  std::unordered_multimap<combined_idx_t, combined_idx_t>
  build_connection_map() const;

  /**
   * @brief Moves the generated connections from the blocks into
   * `partitioned_connections_` and releases the blocks.
   *
   * Does nothing when no connection was generated. Without
   * `partition_connections_` the result is one `ConnectionVectors` with all
   * the connections, in the order of the blocks. With it, partition `k`
   * holds the `k`-th connection of each pivot node, or, with
   * `aggregate_by_pool_indexes_`, the `k`-th occurrence of each source index in
   * the order the blocks are walked. No source index occurs twice in a
   * partition, and the repeated pairs that multiplicity produces fall in
   * different partitions. The partitions are filled in parallel with an OpenMP
   * `taskloop`.
   *
   * The connections are copied out of the blocks. With partitioning each
   * block is cleared as soon as it has been copied; without it the blocks are
   * only read. Either way the outer buffer of `procedural_connections_`, and
   * with it any remaining block, is then released with a swap, since `clear`
   * would keep the capacity and the cached connection map keeps this member
   * until it is cleared.
   *
   * @pre `partitioned_connections_` is empty (asserted) and, if connections
   * were generated, `procedural_connections_` is not empty (asserted)
   */
  void consolidate_connection_map();
};

inline bool
RankConnectionInfo::operator==(const RankConnectionInfo &tci) const {
  return build_connection_map() == tci.build_connection_map();
}

/**
 * @brief The result of a connection call on the local rank: its connections
 * with every partner rank.
 *
 * `compute_distributed_spatial_connections` builds it, and the manager caches
 * it for the CAPI views and the connection counts. A partner rank without any
 * connection has no entry.
 *
 * The struct is movable only.
 *
 * @ingroup connections
 */
struct DistributedConnectionInfo {
  /**
   * Partner rank -> connections whose sources the local rank holds and whose
   * targets the partner holds.
   */
  std::unordered_map<vp_t, RankConnectionInfo> outgoing_connections_;

  /**
   * Partner rank -> connections whose targets the local rank holds and whose
   * sources the partner holds. The connections between nodes of the local rank
   * are here, under the local rank.
   */
  std::unordered_map<vp_t, RankConnectionInfo> incoming_connections_;

  /** Creates an empty result. */
  DistributedConnectionInfo() noexcept = default;

  /** @cond */
  DistributedConnectionInfo(const DistributedConnectionInfo &) = delete;
  /** @endcond */

  /**
   * Move constructor; takes the contents of another result.
   *
   * @param rci result whose contents are taken
   */
  DistributedConnectionInfo(DistributedConnectionInfo &&rci) noexcept = default;

  /** Destroys the result. */
  ~DistributedConnectionInfo() noexcept = default;

  /** @cond */
  DistributedConnectionInfo &
  operator=(const DistributedConnectionInfo &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment; takes the contents of another result.
   *
   * @return this object
   */
  DistributedConnectionInfo &
  operator=(DistributedConnectionInfo &&) noexcept = default;

  /**
   * @brief Whether both hold the same connections for the same partner ranks.
   *
   * Compares the two maps with `RankConnectionInfo::operator==`.
   *
   * @return whether the results are equal
   * @note Used only by the tests; the library itself never calls it.
   */
  bool operator==(const DistributedConnectionInfo &) const = default;

  /**
   * @brief Empties both maps, which releases every connection and invalidates
   * the CAPI views of them.
   */
  void clear();
};

inline void DistributedConnectionInfo::clear() {
  outgoing_connections_.clear();
  incoming_connections_.clear();
}

/**
 * @brief One leaf that combines with the pivot leaf of a connection task: its
 * filtered nodes and the edge-wrap images under which the leaf pair is kept.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup connections
 */
template <Coordinate CoordT> struct PossibleConnections {
  /**
   * Bit mask of the edge-wrap images that keep the leaf pair (bit `k` for the
   * image `k` of `image_displacements_`).
   */
  count_t used_displacements_;

  /**
   * Image displacements of the pool tile position of the pair, not owned (the
   * `TilePosition` of `tile_grid.h` holds them; slot 0 is the identity).
   */
  const std::vector<CoordT> *image_displacements_;

  /** The leaf index and the filtered nodes of the combining leaf. */
  FilteredLeafView<CoordT> possible_pairs_;
};

/**
 * @brief The work unit of a connection generator: a pivot leaf with every leaf
 * that combines with it.
 *
 * A task belongs to one rank pair and is keyed by its pivot leaf, so each pivot
 * leaf of the rank pair is one task however many leaves combine with it.
 * Fixed degrees are therefore selected per pivot node over the candidates of
 * its task, which holds all that node's candidates in the rank pair (the
 * candidates of all combined leaves of the partner rank are gathered before
 * the degree is drawn). The generators empty `possible_combinations_`
 * when they are done with the task.
 *
 * The struct is move-constructible only (its pivot view is const, so it cannot
 * be assigned) and has no default constructor.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup connections
 */
template <Coordinate CoordT> struct ConnectionTask {
  /**
   * Number of filtered nodes of all the combining leaves, added up as the
   * combinations are added.
   */
  nodeidx_t total_possible_combinations_ = 0;

  /** The leaf index and the filtered nodes of the pivot leaf. */
  const FilteredLeafView<CoordT> pivot_view_;

  /**
   * The combining leaves, by their 64-bit leaf key (tile index in the high 32
   * bits, leaf index in the low 32 bits). The map is sorted so that the
   * content of each task is deterministic.
   */
  std::map<combined_idx_t, PossibleConnections<CoordT>> possible_combinations_;

  /** @cond */
  ConnectionTask() = delete;
  ConnectionTask(const ConnectionTask &) = delete;
  /** @endcond */

  /** Move constructor; takes the contents of another task. */
  ConnectionTask(ConnectionTask &&) noexcept = default;

  /** Destroys the task. */
  ~ConnectionTask() noexcept = default;

  /**
   * @brief Creates a task with no combination yet.
   *
   * @param pivot_view leaf index and filtered nodes of the pivot leaf
   */
  ConnectionTask(const FilteredLeafView<CoordT> pivot_view) noexcept;

  /** @cond */
  ConnectionTask &operator=(const ConnectionTask &) = delete;
  // Not assignable: the pivot view is a const member.
  ConnectionTask &operator=(ConnectionTask &&) = delete;
  /** @endcond */
};

template <Coordinate CoordT>
inline ConnectionTask<CoordT>::ConnectionTask(
    const FilteredLeafView<CoordT> pivot_view) noexcept
    : pivot_view_(pivot_view) {}

/**
 * @brief Pivot leaf key -> its task in a `TaskQueue`, not owned.
 *
 * The 64-bit leaf key holds the tile index in the high 32 bits and the leaf
 * index in the low 32 bits.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup connections
 */
template <Coordinate CoordT>
using TaskMap = std::unordered_map<combined_idx_t, ConnectionTask<CoordT> *>;

/**
 * @brief The connection tasks of a rank pair, each with its pivot leaf key, in
 * creation order.
 *
 * A deque, so that the pointers a `TaskMap` keeps stay valid while tasks are
 * appended. The position of a task is also the position of its blocks in
 * `RankConnectionInfo::procedural_connections_`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup connections
 */
template <Coordinate CoordT>
using TaskQueue = std::deque<std::pair<combined_idx_t, ConnectionTask<CoordT>>>;

/**
 * @brief Builds a `PossibleConnections` from its three members.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param used_displacements bit mask of the edge-wrap images that keep the leaf
 * pair
 * @param image_displacements image displacements of the pool tile position,
 * not owned
 * @param possible_pairs leaf index and filtered nodes of the combining leaf
 * @return the possible connections
 * @ingroup connections
 */
template <Coordinate CoordT>
inline PossibleConnections<CoordT> construct_possible_connections(
    const count_t used_displacements,
    const std::vector<CoordT> *const image_displacements,
    const FilteredLeafView<CoordT> possible_pairs) {
  static_assert(std::is_trivially_copyable_v<FilteredLeafView<CoordT>>);
  return {.used_displacements_ = used_displacements,
          .image_displacements_ = image_displacements,
          .possible_pairs_ = possible_pairs};
}
} // namespace sapi

#endif
