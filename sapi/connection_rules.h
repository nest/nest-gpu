/*
 *  connection_rules.h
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

#ifndef CONNECTION_RULES_H
#define CONNECTION_RULES_H

/**
 * @file connection_rules.h
 * @brief The per-pair loops that apply a connection rule to the candidate
 * pairs of a connection task.
 *
 * A connection task (`ConnectionTask`, `connection_containers.h`) lists, for
 * each pivot node, the nodes of the leaves that can combine with it. These
 * loops test each pair with the blueprint's node test
 * (`find_minimal_displacement`): the pairs that pass are the candidates, and
 * the rule decides which of them connect. The two kinds are:
 * - the pairwise rules (`generate_probabilistic_connections`): the pivot is
 *   the driver node; each candidate draws its own number of connections
 *   (`draw_connections`) from its probability, for the Bernoulli rule a
 *   uniform draw below the probability, for the Poisson rule a Poisson draw
 *   with the probability as mean;
 * - the fixed degree rules (`generate_fixed_number_connections`): the
 *   candidates of one pivot node are gathered first, and
 *   `compute_fixed_connections` draws the degree from them, with the
 *   probabilities as selection weights if there is a probability functor. The
 *   pivot is the driver node for the fixed out-degree rule and the pool node
 *   for the fixed in-degree rule. The degree is drawn per rank pair, since
 *   each task holds the candidates of one partner rank.
 *
 * `generate_connections` picks the loop from the rule. The loops are
 * templates on the self-connection and multiplicity flags and on the
 * coordinate type, and are instantiated where the connection loops are
 * compiled (`spatial_manager.cpp`). The driver and pool nodes and tiles are
 * defined in `spatial_communication.h`, the pivot and the connection
 * containers in `connection_containers.h`.
 *
 * Edge wrap keeps only the closest image of each pair: the node test is run
 * for every image displacement the pair's leaf pair may use, and the pair is
 * tested, weighted and connected once, at the image of smallest squared
 * distance (`find_minimal_displacement`).
 *
 * The loops draw random numbers in a fixed order from the task's engine and
 * iterate the task's combinations in key order, so a task's connections are
 * reproducible; the order of the tasks is not, so only the multiset of the
 * connections of a call is.
 *
 * @ingroup connections
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <map>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "connection_containers.h"
#include "coordinates.h"
#include "numeric_functors.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Probability of a candidate pair, from the probability functor at its
 * displacement.
 *
 * Negative values and NaN are not valid probabilities: they count as 0, so
 * the candidate is never connected (or, in the fixed rules, never selected).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param kernel the probability functor
 * @param displacement displacement of the pair, as returned by the node test
 * @return the probability, never negative or NaN
 */
template <Coordinate CoordT>
inline conn_param_t
kernel_probability(const NumericFunctor &kernel,
                   const Displacement<CoordT> &displacement) {
  const auto probability = kernel(displacement);
  return std::isgreaterequal(probability, 0) ? probability : 0;
}

/**
 * @brief Draws the number of connections of one candidate pair.
 *
 * With `std::uniform_real_distribution` (the Bernoulli rule) the result is 1
 * if a draw of `dist` is below the probability and 0 otherwise, so a
 * probability of 1 or more always connects. With a Poisson distribution the
 * result is a draw with the probability as mean, set on `dist` here; a mean
 * that is not positive gives 0 without a draw. Without multiplicity the
 * Poisson result is capped at 1 (the pair connects once if the draw is
 * positive). `allow_multiplicity` has no effect on the Bernoulli draw.
 *
 * @tparam DistributionT `std::uniform_real_distribution<conn_param_t>`
 * (Bernoulli) or `std::poisson_distribution<count_t>`
 * @tparam allow_multiplicity whether a pair may connect more than once
 * @param[in,out] rng random engine
 * @param[in,out] dist the distribution; a Poisson one gets its mean set
 * @param probability probability of the pair
 * @return number of connections of the pair
 * @pre `probability` is never negative or NaN (see `kernel_probability`)
 */
template <typename DistributionT, bool allow_multiplicity>
inline count_t draw_connections(AnyRNG &rng, DistributionT &dist,
                                const conn_param_t probability) {
  if constexpr (std::is_same_v<DistributionT,
                               std::uniform_real_distribution<conn_param_t>>) {
    return std::isless(dist(rng), probability);
  } else {
    // A Poisson mean has to be positive
    if (!std::isless(0, probability))
      return 0;

    dist.param(typename DistributionT::param_type(probability));
    if constexpr (allow_multiplicity) {
      return dist(rng);
    } else {
      return 0 < dist(rng);
    }
  }
}

/**
 * @brief Node test over the edge-wrap images of a pool node: the displacement
 * of the closest image inside the mask.
 *
 * Tests the pool position moved by each image displacement selected by the
 * bits of `used_displacements` (bit `k` selects `image_displacements[k]`; slot
 * 0 is the identity) against the blueprint placed at the driver, and keeps the
 * displacement of smallest squared distance among those that pass. The
 * weight, delay and probability of a pair are computed at that displacement,
 * so each pair connects at most through one image.
 *
 * Shared by the per-pair loops, which must inline it with the node tests: it
 * sits above GCC's default per-callee limit, which `sapi_kernel` raises
 * (`max-inline-insns-single`, `CMakeLists.txt`; 24-50% slower when called).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param mask blueprint mask
 * @param driver position of the driver node
 * @param pool position of the pool node
 * @param image_displacements displacements of the images of the pool node's
 * tile
 * @param used_displacements bitmask of the images to test
 * @return the verdict (false if no selected image is in the mask) and the
 * displacement of the closest image, as returned by `Mask::coord_in_mask`
 */
template <Coordinate CoordT>
inline OptDisp<CoordT>
find_minimal_displacement(const Mask<CoordT> &mask, const CoordT &driver,
                          const CoordT &pool,
                          const std::vector<CoordT> &image_displacements,
                          const count_t used_displacements) {
  shift_t index = 0;
  OptDisp<CoordT> min_displacement;
  for (const auto &disp : image_displacements)
    if (0 != (used_displacements & 1 << index++)) {
      const auto displacement = mask.coord_in_mask(driver, pool + disp);
      if (displacement.first &&
          (!min_displacement.first ||
           std::isless(displacement.second.distance2_,
                       min_displacement.second.distance2_)))
        min_displacement = displacement;
    }
  return min_displacement;
}

/**
 * @brief Tests one driver-pool pair and, if it is a candidate, draws and
 * appends its connections (the pairwise rules).
 *
 * The pair is tested with `find_minimal_displacement`; if it passes, the
 * number of connections is drawn from the probability at the closest image's
 * displacement (`draw_connections`), at most `conn_limit`, and as many
 * connections with the weight and delay at that displacement are appended.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam DistributionT `std::uniform_real_distribution<conn_param_t>` or
 * `std::poisson_distribution<count_t>`
 * @tparam allow_self_connections if false, a pair of the same node index is
 * skipped; if true, there is no check (the caller passes true also for pairs
 * of different ranks, which are never the same node)
 * @tparam allow_multiplicity whether a pair may connect more than once
 * @param[in,out] rng random engine
 * @param[in,out] dist the distribution of the rule
 * @param[in,out] connections connections of the driver node; the new ones
 * are appended
 * @param driver_node index and position of the driver node
 * @param pool_node index and position of the pool node
 * @param mask blueprint mask
 * @param functors weight, delay and probability functors
 * @param image_displacements displacements of the images of the pool node's
 * tile
 * @param used_displacements bitmask of the images to test
 * @param conn_limit number of connections the driver node may still get
 * @return the remaining limit, `conn_limit` minus the connections appended
 * @pre `0 < conn_limit` and the probability functor is initialized
 */
template <Coordinate CoordT, typename DistributionT,
          bool allow_self_connections, bool allow_multiplicity>
count_t compute_minimal_displacement(
    AnyRNG &rng, DistributionT &dist, std::deque<ConnectionInfo> &connections,
    const std::pair<nodeidx_t, CoordT> &driver_node,
    const std::pair<nodeidx_t, CoordT> &pool_node, const Mask<CoordT> &mask,
    const NFCollection &functors,
    const std::vector<CoordT> &image_displacements,
    const count_t used_displacements, const count_t conn_limit) {
  assert(0 < conn_limit);

  if constexpr (!allow_self_connections) {
    if (driver_node.first == pool_node.first)
      return conn_limit;
  }

  const auto min_displacement =
      find_minimal_displacement(mask, driver_node.second, pool_node.second,
                                image_displacements, used_displacements);

  if (!min_displacement.first)
    return conn_limit;

  const auto probability = kernel_probability(functors.probability_functor_,
                                              min_displacement.second);

  if constexpr (std::is_same_v<DistributionT,
                               std::poisson_distribution<count_t>>) {
    const count_t multiplicity = std::min(
        conn_limit, draw_connections<DistributionT, allow_multiplicity>(
                        rng, dist, probability));

    if (0 == multiplicity)
      return conn_limit;

    const auto weight = functors.weight_functor_(min_displacement.second);
    const auto delay = functors.delay_functor_(min_displacement.second);
    assert(0 <= pool_node.first);
    const auto pool_index = static_cast<conn_index_t>(pool_node.first);
    for (count_t i = 0; i < multiplicity; ++i)
      connections.emplace_back(
          construct_connection_info(pool_index, weight, delay));

    return conn_limit - multiplicity;
  } else {
    if ((bool)draw_connections<DistributionT, allow_multiplicity>(
            rng, dist, probability)) {
      assert(0 <= pool_node.first);
      connections.emplace_back(construct_connection_info(
          static_cast<conn_index_t>(pool_node.first),
          functors.weight_functor_(min_displacement.second),
          functors.delay_functor_(min_displacement.second)));

      return conn_limit - 1;
    }

    return conn_limit;
  }
}

/**
 * @brief Generates the connections of a task under a pairwise rule (Bernoulli
 * or Poisson).
 *
 * The pivot nodes of the task are the driver nodes. For each driver node, in
 * the order of the pivot view, it walks the combinations of the task in key
 * order and their nodes, and tests and draws each pair with
 * `compute_minimal_displacement`. The block of the driver node holds its
 * connections, with the pool index of each in `ConnectionInfo::index_`.
 * `connection_counts` caps the connections of one driver node in this task
 * (so per rank pair): once it is reached, the remaining candidates of that
 * driver node are not visited, so which pairs are dropped depends on the
 * visiting order. With 0 the cap is the number of nodes in the combinations
 * of the task (`total_possible_combinations_`), which only matters with
 * multiplicity.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam DistributionT `std::uniform_real_distribution<conn_param_t>` or
 * `std::poisson_distribution<count_t>`
 * @tparam allow_self_connections as in `compute_minimal_displacement`
 * @tparam allow_multiplicity whether a pair may connect more than once
 * @param[in,out] rng random engine of the task
 * @param[in,out] dist the distribution of the rule
 * @param[out] proc_block one block per pivot node: the driver index and its
 * connections
 * @param[in,out] task the connection task; its `possible_combinations_` are
 * cleared
 * @param mask blueprint mask
 * @param functors weight, delay and probability functors
 * @param connection_counts cap on the connections of a driver node, or 0
 * @return number of connections generated
 * @pre `proc_block` is empty, `0 < task.total_possible_combinations_` and the
 * probability functor is initialized
 */
template <Coordinate CoordT, typename DistributionT,
          bool allow_self_connections, bool allow_multiplicity>
std::size_t generate_probabilistic_connections(
    AnyRNG &rng, DistributionT &dist, ProceduralConnectivityBlocks &proc_block,
    ConnectionTask<CoordT> &task, const Mask<CoordT> &mask,
    const NFCollection &functors, const count_t connection_counts) {
  assert(proc_block.empty() && 0 < task.total_possible_combinations_ &&
         functors.probability_functor_.is_initialized());

  std::size_t tracked_conn_counts = 0;
  const count_t individual_max_conns = 0 < connection_counts
                                           ? connection_counts
                                           : task.total_possible_combinations_;

  proc_block.resize(task.pivot_view_->second.size());
  auto block_it = proc_block.begin();
  for (const auto &driver_view : task.pivot_view_->second) {
    const auto &driver_pair = *driver_view;
    assert(0 <= driver_pair.first);
    block_it->first = static_cast<conn_index_t>(driver_pair.first);
    count_t individual_conn_counts = individual_max_conns;

    for (const auto &combination : task.possible_combinations_) {
      assert(combination.second.image_displacements_ != nullptr);
      const auto &image_displacements =
          *combination.second.image_displacements_;

      for (const auto &pool_view : combination.second.possible_pairs_->second) {
        const auto &pool_pair = *pool_view;

        individual_conn_counts = compute_minimal_displacement<
            CoordT, DistributionT, allow_self_connections, allow_multiplicity>(
            rng, dist, block_it->second, driver_pair, pool_pair, mask, functors,
            image_displacements, combination.second.used_displacements_,
            individual_conn_counts);

        if (individual_conn_counts < 1)
          break;
      }

      if (individual_conn_counts < 1)
        break;
    }

    assert(0 <= individual_conn_counts);

    tracked_conn_counts +=
        static_cast<std::size_t>(individual_max_conns - individual_conn_counts);
    ++block_it;
  }

  task.possible_combinations_.clear();

  return tracked_conn_counts;
}

/**
 * @brief Selects the connections of one pivot node under a fixed degree rule
 * from its candidates.
 *
 * With `connection_counts` the requested degree and `n` the number of
 * candidates:
 * - `n` is 0 or equals the degree: all the candidates are selected;
 * - `n` is below the degree: without multiplicity all the candidates are
 *   selected (fewer than the degree); with multiplicity a single candidate is
 *   repeated up to the degree, and several are drawn with replacement;
 * - `n` is above the degree: the degree is drawn from the candidates, with
 *   replacement if multiplicity is allowed and without otherwise. With a
 *   kernel (`has_kernel`) the selection probabilities follow the weights
 *   `connection_probabilities`; without it every candidate is equally likely.
 *
 * With a kernel and no multiplicity, the draw is the weighted sampling
 * without replacement "A-ExpJ" (reservoir with exponential jumps), where the
 * candidate with weight `w` gets the key `u^(1/w)` for a uniform `u` and the
 * candidates with the largest keys are kept. Without a kernel and multiplicity
 * the draws are uniform with replacement, and without multiplicity
 * `std::sample` keeps the order of the candidates. The degree is drawn from
 * the candidates of one pivot node in one task, so per rank pair (a node gets
 * up to the degree times the number of ranks in total).
 *
 * @tparam allow_multiplicity whether a candidate may be selected repeatedly
 * @tparam has_kernel whether `connection_probabilities` are the selection
 * weights
 * @param[in,out] rng random engine
 * @param[out] selected_connections the selected connections; must be empty
 * @param[in,out] possible_connections the candidates; left in an unspecified
 * state (the caller clears it)
 * @param connection_probabilities selection weights of the candidates, in the
 * order of `possible_connections`: all positive with a kernel, empty without
 * @param connection_counts requested degree
 * @pre `selected_connections` is empty, `0 <= connection_counts`, and with a
 * kernel `connection_probabilities` has one positive entry per candidate
 * @par References
 * Efraimidis and Spirakis, Weighted random sampling with a reservoir,
 * Information Processing Letters 97(5), 2006,
 * https://doi.org/10.1016/j.ipl.2005.11.003
 * (the original algorithm); Efraimidis, Weighted random sampling over data
 * streams, arXiv:1012.0256, 2010, https://arxiv.org/abs/1012.0256 (an openly
 * readable description of the keys and the exponential jumps).
 */
template <bool allow_multiplicity, bool has_kernel>
void compute_fixed_connections(
    AnyRNG &rng, std::deque<ConnectionInfo> &selected_connections,
    std::deque<ConnectionInfo> &possible_connections,
    const std::deque<conn_param_t> &connection_probabilities,
    const count_t connection_counts) {
  assert(selected_connections.empty());

  // Guaranteed cast from total possible combinations count
  const count_t available_counts =
      static_cast<count_t>(possible_connections.size());

  if (available_counts == 0 || available_counts == connection_counts) {
    selected_connections.swap(possible_connections);
    return;
  }

  if (available_counts < connection_counts) {
    if constexpr (allow_multiplicity) {
      if (available_counts == 1) {
        selected_connections.resize(static_cast<std::size_t>(connection_counts),
                                    possible_connections[0]);
        return;
      }
    } else {
      selected_connections.swap(possible_connections);
      return;
    }
  }

  assert(allow_multiplicity || connection_counts < available_counts);
  assert(0 <= connection_counts);
  selected_connections.resize(static_cast<std::size_t>(connection_counts));

  if constexpr (has_kernel) {
    assert(std::cmp_equal(connection_probabilities.size(), available_counts));

    if constexpr (allow_multiplicity) {
      std::discrete_distribution<count_t> dist(connection_probabilities.begin(),
                                               connection_probabilities.end());

      for (count_t index = 0; index < connection_counts; ++index)
        selected_connections[static_cast<std::size_t>(index)] =
            possible_connections[static_cast<std::size_t>(dist(rng))];
    } else {
      // A-ExpJ weighted sampling without replacement

      std::uniform_real_distribution<conn_param_t> weight_dist(
          std::numeric_limits<conn_param_t>::min(), 1.f);

      count_t index = 0;
      count_t inserted = 0;
      std::multimap<conn_param_t, count_t> priority_map;
      while (inserted < connection_counts && index < available_counts) {
        const auto weight =
            connection_probabilities[static_cast<std::size_t>(index)];
        if (std::isless(0, weight)) {
          priority_map.emplace(std::pow(weight_dist(rng), 1.f / weight), index);
          ++inserted;
        }
        ++index;
      }

      if (0 < inserted && index < available_counts) {
        std::uniform_real_distribution<conn_param_t> jump_dist;
        auto min_key = priority_map.cbegin();
        conn_param_t jump =
            std::log(weight_dist(rng)) / std::log(min_key->first);
        for (; index < available_counts; ++index) {
          const auto weight =
              connection_probabilities[static_cast<std::size_t>(index)];
          if (std::isless(0, weight)) {
            jump -= weight;
            if (std::islessequal(jump, 0)) {
              jump_dist.param(
                  std::uniform_real_distribution<conn_param_t>::param_type(
                      std::pow(min_key->first, weight), 1.f));

              priority_map.erase(min_key);
              priority_map.emplace(std::pow(jump_dist(rng), 1.f / weight),
                                   index);
              min_key = priority_map.cbegin();

              jump = std::log(weight_dist(rng)) / std::log(min_key->first);
            }
          }
        }
      }

      // Only positive candidates reach this point, more than requested
      assert(inserted == connection_counts);
      auto selected_it = selected_connections.begin();
      for (const auto &entry : priority_map)
        *selected_it++ =
            possible_connections[static_cast<std::size_t>(entry.second)];
    }
  } else {
    assert(connection_probabilities.empty());

    if constexpr (allow_multiplicity) {
      std::uniform_int_distribution<count_t> dist(0, available_counts - 1);

      for (count_t index = 0; index < connection_counts; ++index)
        selected_connections[static_cast<std::size_t>(index)] =
            possible_connections[static_cast<std::size_t>(dist(rng))];
    } else {
      std::sample(possible_connections.begin(), possible_connections.end(),
                  selected_connections.begin(), connection_counts, rng);
    }
  }
}

/**
 * @brief Generates the connections of a task under a fixed degree rule.
 *
 * For each pivot node of the task, in the order of the pivot view, it
 * gathers the candidates over all the combinations of the task: the pairs
 * that pass the node test (with the closest image) and are not excluded as
 * self-connections. With a kernel, the candidates of probability 0 are then
 * dropped, keeping the order of the others. `compute_fixed_connections` draws
 * the degree from the rest. The block of the pivot node holds the selected
 * connections, each with the index of its combination node in
 * `ConnectionInfo::index_`. The degree is therefore drawn once per pivot node
 * and task, that is per rank pair.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam allow_self_connections as in `compute_minimal_displacement`
 * @tparam allow_multiplicity whether a candidate may be selected repeatedly
 * @tparam inverted_pivot whether the pivot nodes are the pool nodes and the
 * combination nodes the driver nodes, as for the fixed in-degree rule (the
 * mask is placed at the combination node); otherwise the pivot nodes are the
 * driver nodes (fixed out-degree)
 * @tparam has_kernel whether the probability functor weights the selection
 * @param[in,out] rng random engine of the task
 * @param[out] proc_block one block per pivot node: its index and the selected
 * connections
 * @param[in,out] task the connection task; its `possible_combinations_` are
 * cleared
 * @param mask blueprint mask
 * @param functors weight, delay and (with a kernel) probability functors
 * @param connection_counts requested degree
 * @return number of connections generated
 * @pre `proc_block` is empty, `0 < task.total_possible_combinations_` and
 * `0 < connection_counts`
 */
template <Coordinate CoordT, bool allow_self_connections,
          bool allow_multiplicity, bool inverted_pivot, bool has_kernel>
std::size_t generate_fixed_number_connections(
    AnyRNG &rng, ProceduralConnectivityBlocks &proc_block,
    ConnectionTask<CoordT> &task, const Mask<CoordT> &mask,
    const NFCollection &functors, const count_t connection_counts) {
  assert(proc_block.empty() && 0 < task.total_possible_combinations_ &&
         0 < connection_counts);

  std::deque<ConnectionInfo> possible_connections;
  std::deque<conn_param_t> connection_probabilities;
  count_t positive_counts = 0;

  std::size_t tracked_conn_counts = 0;
  proc_block.resize(task.pivot_view_->second.size());
  auto block_it = proc_block.begin();
  for (const auto &pivot_view : task.pivot_view_->second) {
    const auto &pivot_pair = *pivot_view;
    assert(0 <= pivot_pair.first);
    block_it->first = static_cast<conn_index_t>(pivot_pair.first);

    for (const auto &combination : task.possible_combinations_) {
      assert(combination.second.image_displacements_ != nullptr);
      const auto &image_displacements =
          *combination.second.image_displacements_;

      for (const auto &combination_view :
           combination.second.possible_pairs_->second) {
        const auto &combination_pair = *combination_view;
        // The pivot drives the mask unless inverted; either way the stored
        // connection index is the combination node's
        const auto &driver_node =
            inverted_pivot ? combination_pair : pivot_pair;
        const auto &pool_node = inverted_pivot ? pivot_pair : combination_pair;

        if constexpr (!allow_self_connections) {
          if (driver_node.first == pool_node.first)
            continue;
        }

        const auto min_displacement = find_minimal_displacement(
            mask, driver_node.second, pool_node.second, image_displacements,
            combination.second.used_displacements_);

        if (!min_displacement.first)
          continue;

        assert(0 <= combination_pair.first);
        possible_connections.emplace_back(construct_connection_info(
            static_cast<conn_index_t>(combination_pair.first),
            functors.weight_functor_(min_displacement.second),
            functors.delay_functor_(min_displacement.second)));

        if constexpr (has_kernel) {
          const auto probability = kernel_probability(
              functors.probability_functor_, min_displacement.second);
          if (std::isless(0, probability))
            ++positive_counts;

          connection_probabilities.emplace_back(probability);
        }
      }
    }

    // Candidates with probability 0 are never selected: drop them, keeping
    // the order of the others, before the selection
    if constexpr (has_kernel) {
      if (std::cmp_less(positive_counts, possible_connections.size())) {
        auto conn_keep = possible_connections.begin();
        auto prob_keep = connection_probabilities.begin();
        auto prob_it = connection_probabilities.cbegin();
        for (const auto &conn : possible_connections) {
          if (std::isless(0, *prob_it)) {
            *conn_keep++ = conn;
            *prob_keep++ = *prob_it;
          }
          ++prob_it;
        }
        possible_connections.erase(conn_keep, possible_connections.end());
        connection_probabilities.erase(prob_keep,
                                       connection_probabilities.end());
      }
    }

    compute_fixed_connections<allow_multiplicity, has_kernel>(
        rng, block_it->second, possible_connections, connection_probabilities,
        connection_counts);

    possible_connections.clear();
    connection_probabilities.clear();
    positive_counts = 0;

    tracked_conn_counts += block_it->second.size();
    ++block_it;
  }

  task.possible_combinations_.clear();

  return tracked_conn_counts;
}

/**
 * @brief Generates the connections of a task under the given rule.
 *
 * Runs `generate_probabilistic_connections` for the pairwise rules (with a
 * uniform distribution on `[0, 1)` for Bernoulli and a Poisson distribution
 * for Poisson), and `generate_fixed_number_connections` for the fixed rules,
 * inverted for the fixed in-degree rule and with a kernel when the probability
 * functor is initialized.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam allow_self_connections as in `compute_minimal_displacement`
 * @tparam allow_multiplicity whether a pair may connect more than once
 * @param[in,out] rng random engine of the task
 * @param[out] proc_block one block per pivot node: its index and its
 * connections
 * @param[in,out] task the connection task; its `possible_combinations_` are
 * cleared
 * @param mask blueprint mask
 * @param functors weight, delay and probability functors
 * @param connection_counts the degree of the fixed rules, the cap of the
 * pairwise rules (0 for none)
 * @param method the connection rule
 * @return number of connections generated
 * @pre the preconditions of the rule's loop; `method` is a valid rule
 */
template <Coordinate CoordT, bool allow_self_connections,
          bool allow_multiplicity>
std::size_t
generate_connections(AnyRNG &rng, ProceduralConnectivityBlocks &proc_block,
                     ConnectionTask<CoordT> &task, const Mask<CoordT> &mask,
                     const NFCollection &functors,
                     const count_t connection_counts,
                     const CONNECTION_RULE method) {
  switch (method) {
  case CONNECTION_RULE::PAIRWISE_BERNOULLI: {
    std::uniform_real_distribution<conn_param_t> dist(0, 1);
    return generate_probabilistic_connections<
        CoordT, std::uniform_real_distribution<conn_param_t>,
        allow_self_connections, allow_multiplicity>(
        rng, dist, proc_block, task, mask, functors, connection_counts);
  }

  case CONNECTION_RULE::PAIRWISE_POISSON: {
    std::poisson_distribution<count_t> dist;
    return generate_probabilistic_connections<
        CoordT, std::poisson_distribution<count_t>, allow_self_connections,
        allow_multiplicity>(rng, dist, proc_block, task, mask, functors,
                            connection_counts);
  }

  case CONNECTION_RULE::FIXED_IN_DEGREE: {
    if (functors.probability_functor_.is_initialized()) {
      return generate_fixed_number_connections<CoordT, allow_self_connections,
                                               allow_multiplicity, true, true>(
          rng, proc_block, task, mask, functors, connection_counts);
    } else {
      return generate_fixed_number_connections<CoordT, allow_self_connections,
                                               allow_multiplicity, true, false>(
          rng, proc_block, task, mask, functors, connection_counts);
    }
  }

  case CONNECTION_RULE::FIXED_OUT_DEGREE: {
    if (functors.probability_functor_.is_initialized()) {
      return generate_fixed_number_connections<CoordT, allow_self_connections,
                                               allow_multiplicity, false, true>(
          rng, proc_block, task, mask, functors, connection_counts);
    } else {
      return generate_fixed_number_connections<
          CoordT, allow_self_connections, allow_multiplicity, false, false>(
          rng, proc_block, task, mask, functors, connection_counts);
    }
  }

  default:
    assert(false && "Invalid connection rule");
    return 0;
  }
}
} // namespace sapi

#endif
