/*
 *  connection_generator.h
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

#ifndef CONNECTION_GENERATOR_H
#define CONNECTION_GENERATOR_H

/**
 * @defgroup connections Connections
 * @brief Connection generators and rules, candidate pairs, and the
 * containers and tasks that hold the generated connections.
 *
 * A connection call connects a source population to a target population
 * through a blueprint mask (`mask.h`). The node test of the blueprint decides
 * which node pairs are candidates; one of four rules (`pairwise_bernoulli`,
 * `pairwise_poisson`, `fixed_indegree`, `fixed_outdegree`, described in
 * `ConnectionGenerator`) then decides which of the candidates connect.
 *
 * The rules are implemented in `connection_rules.h`, bundled with their flags
 * and functors in `ConnectionGenerator`, and created by name through the
 * registry filled by `initialize_cg_registry` (`cg_creators.h`). The generated
 * connections are collected in the containers of `connection_containers.h`,
 * whose file block defines the connection terms (pivot, connection task, block
 * and partition); the driver and pool tiles and the exchange between ranks are
 * described in `spatial_communication.h`.
 */

/**
 * @file connection_generator.h
 * @brief The connection generator: a connection rule with its flags and
 * numeric functors, run over a connection task.
 *
 * `ConnectionGenerator` holds what the manager sets for one connection call
 * (the rule, the fixed degree or cap, the self-connection, multiplicity and
 * partition flags, and the weight, delay and probability functors) and
 * dispatches the call's connection tasks to the per-pair loops of
 * `connection_rules.h`, with the self-connection and multiplicity flags as
 * template arguments. Generators are created by name through the registry of
 * `cg_creators.h`. The terms pivot and connection task are defined in
 * `connection_containers.h`; the driver and pool nodes and tiles in
 * `spatial_communication.h`.
 *
 * @ingroup connections
 */

#include <cstddef>

#include "connection_containers.h"
#include "connection_rules.h"
#include "dispatch.h"
#include "numeric_functors.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Connection rule of a connection call with its parameters and numeric
 * functors; it generates the connections of connection tasks.
 *
 * The registry creators (`cg_creators.h`) only set `rule_`; the manager then
 * sets the other members from the connection parameters and calls
 * `check_parameters`. Every thread holds a copy.
 *
 * The rules, by their registry names:
 * - `pairwise_bernoulli`: a candidate pair (a driver node and a pool node
 *   inside its mask) connects with the probability of the probability functor
 *   at the pair's displacement (below 0 or NaN counts as 0, 1 or more always
 *   connects). Needs the probability functor.
 * - `pairwise_poisson`: a candidate pair gets a number of connections drawn
 *   from a Poisson distribution whose mean is that probability (a mean that is
 *   not positive gives none). Without multiplicity the pair connects once if
 *   the draw is positive, so the pair connects with probability `1 - exp(-p)`.
 *   Needs the probability functor.
 * - `fixed_indegree`: each pool node (target) gets `connection_counts_`
 *   incoming connections, drawn from the driver nodes (sources) whose mask
 *   holds it. The probability functor is optional: when set, its values are
 *   the selection weights of the candidates (candidates with probability 0 are
 *   never selected) and when unset every candidate is equally likely. Needs
 *   `connection_counts_` above 0.
 * - `fixed_outdegree`: as `fixed_indegree`, seen from the driver nodes: each
 *   driver node (source) gets `connection_counts_` outgoing connections, drawn
 *   from the pool nodes (targets) inside its mask.
 *
 * The weight and delay of a connection are the values of their functors at
 * the displacement of the pair; with edge wrap the closest image of the pool
 * node gives that displacement (see `find_minimal_displacement`), so a pair
 * has at most one displacement.
 *
 * Self-connections: unless `allow_self_connections_` is set, a pair of the
 * same node index is never a candidate. Pairs of nodes of different ranks are
 * never the same node, so the check is skipped for them.
 *
 * Multiplicity: unless `allow_multiplicity_` is set, a pair connects at most
 * once. With it, the Poisson rule connects a pair as often as it draws, and
 * the fixed rules may select a candidate repeatedly (see
 * `compute_fixed_connections`). The Bernoulli rule never connects a pair more
 * than once.
 *
 * @note The fixed degrees are drawn per rank pair: a connection task holds the
 * candidates of one partner rank, so with several MPI processes a node gets
 * `connection_counts_` connections from each partner rank, up to the degree
 * times the number of ranks in total. The requested degree is therefore
 * obtained only with one MPI process; multi-process fixed degrees are not
 * supported yet. Without multiplicity, a node with fewer candidates than the
 * degree in a rank pair gets all of them.
 *
 * Copyable although it owns vectors: `TAArray::clone` copies it once per
 * thread.
 *
 * @ingroup connections
 */
struct ConnectionGenerator {
  /**
   * Whether the connections are consolidated in partitions that hold each
   * indexed pair at most once, so pairs repeated by multiplicity land in
   * different partitions. Copied to
   * `RankConnectionInfo::partition_connections_`, which documents the
   * placement.
   */
  bool partition_connections_ = false;
  /** Whether a node may connect to itself (same node index). */
  bool allow_self_connections_ = false;
  /** Whether a pair may be connected more than once. */
  bool allow_multiplicity_ = false;
  /** The connection rule; `NULL_CM` (unset) is invalid. */
  CONNECTION_RULE rule_ = CONNECTION_RULE::NULL_CM;
  /**
   * Degree of the fixed rules, drawn per pivot node and rank pair. For the
   * pairwise rules a cap on the connections of a driver node per rank pair,
   * where 0 means no cap beyond the number of nodes in the task's
   * combinations.
   */
  count_t connection_counts_ = 0;
  /** Weight, delay and probability functors of the call. */
  NFCollection numeric_functors_;

  /**
   * @brief Whether the rule and its parameters are consistent.
   *
   * The weight and delay functors must be initialized. The pairwise rules
   * also need the probability functor, the fixed rules a degree above 0.
   *
   * @return whether the generator can generate connections; false for an
   * unset rule
   */
  bool check_parameters() const;

  /**
   * @brief Whether the pivot of the connection tasks is the pool side.
   *
   * Only the fixed in-degree rule draws the connections of each target (pool
   * node), so its tasks are pivoted on the targets and the blocks of
   * connections are keyed by pool (target) indexes; for the other rules the
   * pivot is the driver (source) side. See `generate_fixed_number_connections`
   * and `RankConnectionInfo::aggregate_by_pool_indexes_`.
   *
   * @return whether the rule is `FIXED_IN_DEGREE`
   */
  bool aggregate_by_pool_indexes() const;

  /**
   * @brief Generates the connections of one connection task.
   *
   * Dispatches on the self-connection and multiplicity flags and runs
   * `sapi::generate_connections` of `connection_rules.h`, which implements the
   * rule: see there for the layout of the result, the preconditions and the
   * order of the random draws. The task's candidate lists are consumed.
   *
   * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
   * @param[in,out] rng random engine of the task
   * @param[out] proc_block connections of the task, one block per pivot node;
   * must be empty
   * @param[in,out] task connection task; its `possible_combinations_` are
   * cleared
   * @param mask blueprint mask, placed at the driver nodes
   * @param generate_remote_connections whether the task pairs the nodes of
   * different ranks, whose nodes are never the same node: the self-connection
   * check is then skipped
   * @return number of connections generated
   * @pre `check_parameters()` is true, and the task has candidates (see
   * `sapi::generate_connections`)
   */
  template <Coordinate CoordT>
  std::size_t
  generate_connections(AnyRNG &rng, ProceduralConnectivityBlocks &proc_block,
                       ConnectionTask<CoordT> &task, const Mask<CoordT> &mask,
                       const bool generate_remote_connections) const;
};

inline bool ConnectionGenerator::check_parameters() const {
  if (!numeric_functors_.weight_functor_.is_initialized() ||
      !numeric_functors_.delay_functor_.is_initialized())
    return false;

  switch (rule_) {
  case CONNECTION_RULE::PAIRWISE_BERNOULLI:
    return numeric_functors_.probability_functor_.is_initialized();

  case CONNECTION_RULE::PAIRWISE_POISSON:
    return numeric_functors_.probability_functor_.is_initialized();

  case CONNECTION_RULE::FIXED_IN_DEGREE:
    return 0 < connection_counts_;

  case CONNECTION_RULE::FIXED_OUT_DEGREE:
    return 0 < connection_counts_;

  default:
    return false;
  }
}

inline bool ConnectionGenerator::aggregate_by_pool_indexes() const {
  return rule_ == CONNECTION_RULE::FIXED_IN_DEGREE;
}

template <Coordinate CoordT>
inline std::size_t ConnectionGenerator::generate_connections(
    AnyRNG &rng, ProceduralConnectivityBlocks &proc_block,
    ConnectionTask<CoordT> &task, const Mask<CoordT> &mask,
    const bool generate_remote_connections) const {
  // Pairs across ranks are never self-connections, so remote generation can
  // skip the self-connection check.
  return dispatch_bools(
      [&]<bool allow_self_connections, bool allow_multiplicity>() {
        return sapi::generate_connections<CoordT, allow_self_connections,
                                          allow_multiplicity>(
            rng, proc_block, task, mask, numeric_functors_, connection_counts_,
            rule_);
      },
      generate_remote_connections || allow_self_connections_,
      allow_multiplicity_);
}
} // namespace sapi

#endif
