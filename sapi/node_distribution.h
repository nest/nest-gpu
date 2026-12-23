/*
 *  node_distribution.h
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

#ifndef NODE_DISTRIBUTION
#define NODE_DISTRIBUTION

/**
 * @file node_distribution.h
 * @brief Random distribution of node counts over tiles and leaves, and the
 * assignment of node sequences to tiles.
 *
 * `uniform_distribute_node_counts` draws how many nodes each bin gets, where a
 * bin is a tile of the grid, a tile of a tile set or a leaf of a tile, in the
 * modes of `DISTRIBUTION_MODE` (the free mode in its dimension overload). The
 * draws use the streams of the `RandomManager`: the synchronized streams for
 * the grid level, so that every rank computes the same counts, and the
 * rank- and thread-specific ones within a tile. Draws are batched across the
 * OpenMP threads, each with its own stream (`uniform_histogram` states the
 * reproducibility). `claim_node_sequences` and
 * `consolidate_node_sequences_per_tile_per_rank` then turn the counts into node
 * sequences per rank and tile and keep node indexes unique per rank across the
 * populations of a grid. The terms node sequence, node interval, population
 * and distribution are defined in `node_containers.h`.
 *
 * @ingroup nodes
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "node_containers.h"
#include "random_manager.h"
#include "vp_interface.h"

namespace sapi {

/**
 * @brief Leaf index of the leaf reached by taking the given partition at each
 * split level.
 *
 * The index is the mixed-radix number of the partitions, most significant
 * first, with the fan-out of each level as radix: the same numbering the tile
 * split assigns to leaves. The fan-out of the first level is not needed (it is
 * the radix of the most significant digit), so `split_sequence[0]` is not
 * read. It runs once per drawn node, so it stays inline in the header.
 *
 * @param branch_sequence partition taken at each split level, outermost level
 * first
 * @param split_sequence fan-out of each split level, outermost level first
 * (`get_possible_sub_tile_branches`)
 * @return leaf index
 * @pre Both sequences are not empty and have the same length (asserted).
 * @see batched_draw
 *
 * @ingroup nodes
 */
inline tileidx_t
collapse_dimensions(const std::vector<split_t> &branch_sequence,
                    const std::vector<split_t> &split_sequence) {
  assert(!branch_sequence.empty() &&
         branch_sequence.size() == split_sequence.size());
  auto bs_it = branch_sequence.begin();
  tileidx_t index = *bs_it++;
  for (auto ss_it = split_sequence.begin() + 1; ss_it != split_sequence.end();
       ++ss_it)
    index = *bs_it++ + *ss_it * index;
  return index;
}

/**
 * @brief Converts a vector of counts to a `NodeCountVector`.
 *
 * A vector of `nodeidx_t` is moved as it is; other integer types are copied
 * element by element into `nodeidx_t` and the input is cleared.
 *
 * @tparam I integer type of the counts
 * @param count_vector counts, moved from
 * @return the counts as `nodeidx_t`
 * @pre Every count is at least 0 and smaller than the maximum of `nodeidx_t`
 * (asserted only when `I` is not `nodeidx_t`); the bound on the count of one
 * bin is validated before the draw (`validate_node_distribution` in
 * `node_creation.h`, called by `distribute_node_counts_in_grid`).
 *
 * @ingroup nodes
 */
template <typename I>
  requires std::integral<std::remove_cvref_t<I>>
NodeCountVector safe_convert_vector(std::vector<I> &&count_vector) {
  if constexpr (std::is_same_v<std::remove_cvref_t<I>, nodeidx_t>)
    return std::move(count_vector);
  else {
    NodeCountVector output_copy(count_vector.size());
    auto out_it = output_copy.begin();
    for (const auto &count : count_vector) {
      // The per-bin bound is checked in distribute_node_counts_in_grid
      assert(std::cmp_greater_equal(count, 0) &&
             std::cmp_less(count, std::numeric_limits<nodeidx_t>::max()));
      *out_it++ = static_cast<nodeidx_t>(count);
    }

    count_vector.clear();

    return output_copy;
  }
}

/**
 * @brief Adds a drawn bin to a dense histogram, or records it in a sparse
 * one.
 *
 * @tparam record `true` to append the bin index to `out` (sparse), `false` to
 * increment the count at the bin (dense)
 * @tparam T element type of `out`
 * @param[in,out] out dense histogram with one entry per bin, or the list of
 * drawn bins
 * @param bin drawn bin
 * @pre With `record == false` the bin is in range of `out` (not checked).
 *
 * @ingroup nodes
 */
template <bool record, typename T>
inline void add_to_bin(std::vector<T> &out, const tileidx_t bin) {
  if constexpr (record)
    out.push_back(bin);
  else
    ++out[static_cast<std::size_t>(bin)];
}

/**
 * @brief Random stream of a thread, for its full batches.
 *
 * @tparam global `true` for the thread-synchronized stream (equal on all
 * ranks, so every rank draws the same counts, provided every rank runs the
 * same number of OpenMP threads, which is not checked), `false` for the
 * thread-specific stream (differs between ranks)
 * @param rng_manager random manager that owns the streams
 * @param tid thread index
 * @return the stream of the thread
 * @see rank_rng
 *
 * @ingroup nodes
 */
template <bool global>
inline AnyRNG &thread_rng(const RandomManager &rng_manager, const vp_t tid) {
  if constexpr (global)
    return *rng_manager.get_tid_synced_rng(tid);
  else
    return *rng_manager.get_tid_specific_rng(tid);
}

/**
 * @brief Random stream of the local rank, for the partial batches.
 *
 * @tparam global `true` for the rank-synchronized stream (equal on all
 * ranks), `false` for the rank-specific stream
 * @param rng_manager random manager that owns the streams
 * @return the stream of the rank
 * @see thread_rng
 *
 * @ingroup nodes
 */
template <bool global>
inline AnyRNG &rank_rng(const RandomManager &rng_manager) {
  if constexpr (global)
    return *rng_manager.get_rank_synced_rng();
  else
    return *rng_manager.get_rank_specific_rng();
}

/**
 * @brief Draws `batches` bins uniformly into a histogram, in draw order.
 *
 * Each draw is added to `out` as in `add_to_bin`. The counter and the
 * distribution are copies, so a task's firstprivate values are never modified
 * and every call draws with its own distribution object. With `balanced` the
 * bins are distinct: they are the first `batches` steps of a Fisher-Yates
 * shuffle of all bins (R. Durstenfeld, Algorithm 235: Random permutation,
 * Communications of the ACM 7(7):420, 1964,
 * https://doi.org/10.1145/364520.364540, readable, not openly licensed: each
 * step swaps an element drawn uniformly from the first i into position i, in
 * place). The steps draw one of the equiprobable ordered samples, so the bins
 * are a uniform subset (Y. Zhang, Exact Online Rank Recycling in Floyd's
 * Uniform Subset Sampler, arXiv:2607.14302, 2026,
 * https://arxiv.org/abs/2607.14302, CC BY 4.0). The distribution is over tile
 * indexes of type `tileidx_t`, which `std::uniform_int_distribution` accepts
 * directly.
 *
 * @tparam balanced `true` to draw distinct bins (the remainder of a balanced
 * distribution), `false` to draw with repetition
 * @tparam record sparse (`true`) or dense (`false`) histogram, see
 * `add_to_bin`
 * @tparam T element type of `out`
 * @tparam I integer type of the draw count
 * @param[in,out] out histogram to add the drawn bins to
 * @param batches number of bins to draw
 * @param[in,out] rng random stream to draw from
 * @param distribution uniform distribution of the bin, over all bins (its
 * range is reset at every step with `balanced`)
 * @param num_bins number of bins
 * @pre With `balanced`, `0 < batches < num_bins` (asserted).
 * @see add_to_bin
 *
 * @ingroup nodes
 */
template <bool balanced, bool record, typename T, typename I>
  requires std::integral<std::remove_cvref_t<I>>
void batched_draw(std::vector<T> &out, I batches, AnyRNG &rng,
                  std::uniform_int_distribution<tileidx_t> distribution,
                  const tileidx_t num_bins) {
  if constexpr (balanced) {
    assert(0 < batches && batches < num_bins);
    std::vector<tileidx_t> indexes(static_cast<std::size_t>(num_bins));
    std::iota(indexes.begin(), indexes.end(), 0);

    using param_t = std::uniform_int_distribution<tileidx_t>::param_type;
    for (auto it = indexes.begin(); 0 < batches; ++it, --batches) {
      const auto step = static_cast<tileidx_t>(it - indexes.begin());
      distribution.param(param_t(step, num_bins - 1));
      std::iter_swap(it, indexes.begin() + distribution(rng));
      add_to_bin<record>(out, *it);
    }
  } else {
    while (0 < batches) {
      add_to_bin<record>(out, distribution(rng));
      --batches;
    }
  }
}

/**
 * @brief Tile index of a grid position: the collapsed position over the grid
 * dimensions.
 *
 * The first dimension varies fastest, as in the tile index of a grid position
 * (`position_to_index` in `grid_containers.h`).
 *
 * @tparam N number of dimensions
 * @param grid_pos position along each dimension
 * @param grid_dimensions number of tiles along each dimension
 * @return tile index
 * @pre `grid_pos` has `N` entries (asserted).
 * @see batched_draw
 *
 * @ingroup nodes
 */
template <std::size_t N>
tileidx_t collapse_dimensions(const std::vector<tileidx_t> &grid_pos,
                              const std::array<tileidx_t, N> &grid_dimensions) {
  assert(grid_pos.size() == N);
  auto gp_it = grid_pos.rbegin();
  tileidx_t index = *gp_it++;
  for (auto gd_it = grid_dimensions.rbegin() + 1;
       gd_it != grid_dimensions.rend(); ++gd_it)
    index = *gp_it++ + *gd_it * index;
  return index;
}

/**
 * @brief Dimension overload of `batched_draw`: draws `batches` bins, each from
 * one uniform draw per dimension.
 *
 * Every bin is a position along the dimensions, one distribution per
 * dimension, collapsed into one index with `collapse_dimensions` (the grid
 * dimensions for the free distribution over a grid, the fan-outs of the split
 * levels for the free distribution within a tile). There is no balanced mode
 * for dimensions. The distributions are copies, as in the other overload.
 *
 * @tparam balanced always `false`
 * @tparam record sparse (`true`) or dense (`false`) histogram, see
 * `add_to_bin`
 * @tparam T element type of `out`
 * @tparam I integer type of the draw count
 * @tparam D integer type of the distributions (see `uniform_int_type_t`)
 * @tparam DimensionBoundsT container of the dimension sizes: `GridPosition`
 * or the vector of fan-outs
 * @param[in,out] out histogram to add the drawn bins to
 * @param batches number of bins to draw
 * @param[in,out] rng random stream to draw from
 * @param distributions one distribution per dimension, over the range of
 * positions of that dimension
 * @param dimensions size of each dimension
 * @see collapse_dimensions
 *
 * @ingroup nodes
 */
template <bool balanced, bool record, typename T, typename I, typename D,
          typename DimensionBoundsT>
  requires std::integral<std::remove_cvref_t<I>>
void batched_draw(std::vector<T> &out, I batches, AnyRNG &rng,
                  std::vector<std::uniform_int_distribution<D>> distributions,
                  const DimensionBoundsT &dimensions) {
  static_assert(!balanced);
  std::vector<typename DimensionBoundsT::value_type> dimension_pos(
      dimensions.size(), 0);
  while (0 < batches) {
    auto dist_it = distributions.begin();
    for (auto pos_it = dimension_pos.begin(); pos_it != dimension_pos.end();
         ++pos_it)
      *pos_it =
          static_cast<typename DimensionBoundsT::value_type>((*dist_it++)(rng));
    add_to_bin<record>(out, collapse_dimensions(dimension_pos, dimensions));
    --batches;
  }
}

/**
 * @brief Histogram of the full batches of all threads plus `init_val` per bin.
 *
 * Every thread draws `full_batches` bins with its own stream (`batched_draw`
 * with the distribution and bounds given); the stream of a task is that of its
 * index from 0 to `num_threads - 1`, whichever thread runs it. With more bins
 * than draws per thread the drawn bins are recorded and added up; otherwise
 * each thread fills a dense buffer and one taskloop over bin chunks sums the
 * buffers. The integer sums do not depend on the merge order. Private
 * histograms per thread summed at the end ("privatization") avoid contention
 * on shared bins (S. Ashkiani, A. Davidson, U. Meyer, J. D. Owens, GPU
 * Multisplit: an extended study of a parallel algorithm, arXiv:1701.01189,
 * 2017, https://arxiv.org/abs/1701.01189, CC BY 4.0).
 *
 * @tparam global `true` for the thread-synchronized streams, `false` for the
 * thread-specific ones (`thread_rng`)
 * @tparam I integer type of the counts
 * @tparam DistT distribution (or vector of distributions) passed to
 * `batched_draw`
 * @tparam BoundsT bounds passed to `batched_draw`: the number of bins, or the
 * dimension sizes
 * @param rng_manager random manager that owns the streams
 * @param num_threads number of threads, one stream each
 * @param num_bins number of bins
 * @param full_batches number of bins each thread draws
 * @param init_val count every bin starts with
 * @param distribution distribution passed to `batched_draw`
 * @param bounds bounds passed to `batched_draw`
 * @return count of every bin
 * @pre `0 < num_threads`, `0 < num_bins` and `0 < full_batches` (asserted).
 * @see uniform_histogram
 *
 * @ingroup nodes
 */
template <bool global, typename I, typename DistT, typename BoundsT>
  requires std::integral<std::remove_cvref_t<I>>
std::vector<I> thread_histograms(const RandomManager &rng_manager,
                                 const vp_t num_threads,
                                 const tileidx_t num_bins, const I full_batches,
                                 const I init_val, const DistT &distribution,
                                 const BoundsT &bounds) {
  assert(0 < num_threads && 0 < num_bins && 0 < full_batches);
  const auto threads = static_cast<std::size_t>(num_threads);
  const auto bins = static_cast<std::size_t>(num_bins);

  if (std::cmp_greater(num_bins, full_batches)) {
    std::vector<std::vector<tileidx_t>> drawn(threads);

#pragma omp taskloop num_tasks(strict : num_threads) default(none)             \
    shared(rng_manager, distribution, bounds, drawn)                           \
    firstprivate(num_threads, full_batches)
    for (vp_t curr_idx = 0; curr_idx < num_threads; ++curr_idx) {
      auto &curr_drawn = drawn[static_cast<std::size_t>(curr_idx)];
      curr_drawn.reserve(static_cast<std::size_t>(full_batches));
      batched_draw<false, true>(curr_drawn, full_batches,
                                thread_rng<global>(rng_manager, curr_idx),
                                distribution, bounds);
    }

    std::vector<I> count_vec(bins, init_val);
    for (const auto &thread_drawn : drawn)
      for (const auto bin : thread_drawn)
        add_to_bin<false>(count_vec, bin);

    return count_vec;
  }

  std::vector<std::vector<I>> buffers(threads);

#pragma omp taskloop num_tasks(strict : num_threads) default(none)             \
    shared(rng_manager, distribution, bounds, buffers)                         \
    firstprivate(num_threads, bins, full_batches)
  for (vp_t curr_idx = 0; curr_idx < num_threads; ++curr_idx) {
    auto &curr_buff = buffers[static_cast<std::size_t>(curr_idx)];
    curr_buff.resize(bins, 0);
    batched_draw<false, false>(curr_buff, full_batches,
                               thread_rng<global>(rng_manager, curr_idx),
                               distribution, bounds);
  }

  auto count_vec = std::move(buffers[0]);

#pragma omp taskloop num_tasks(strict : num_threads) default(none)             \
    shared(buffers, count_vec)                                                 \
    firstprivate(num_threads, bins, threads, init_val)
  for (std::size_t bin = 0; bin < bins; ++bin) {
    I sum = init_val;
    for (std::size_t thread = 1; thread < threads; ++thread)
      sum += buffers[thread][bin];
    count_vec[bin] += sum;
  }

  return count_vec;
}

/**
 * @brief The uniform part of both distribution drivers: histogram of
 * `num_nodes` draws plus `init_val` per bin.
 *
 * The draws are split into full batches per thread (`thread_histograms`) and
 * a partial batch on the rank stream. Batching happens only with more than
 * one OpenMP thread and when each thread gets at least `BATCHING_THRESHOLD`
 * full batches; otherwise every draw is made on the rank stream. The counts
 * therefore depend on the number of threads (and ranks): they are reproducible
 * for the same number of MPI processes and threads per process, not across
 * different numbers. `distribution` and `bounds` are passed on to
 * `batched_draw` unchanged.
 *
 * @tparam global `true` for the synchronized streams, `false` for the rank-
 * and thread-specific ones (see `thread_rng`)
 * @tparam I integer type of the counts
 * @tparam DistT distribution (or vector of distributions) passed to
 * `batched_draw`
 * @tparam BoundsT bounds passed to `batched_draw`
 * @param num_nodes number of draws
 * @param num_bins number of bins
 * @param init_val count every bin starts with
 * @param rng_manager random manager that owns the streams
 * @param distribution distribution passed to `batched_draw`
 * @param bounds bounds passed to `batched_draw`
 * @return count of every bin
 * @see thread_histograms
 *
 * @ingroup nodes
 */
template <bool global, typename I, typename DistT, typename BoundsT>
  requires std::integral<std::remove_cvref_t<I>>
std::vector<I>
uniform_histogram(const I num_nodes, const tileidx_t num_bins, const I init_val,
                  const RandomManager &rng_manager, const DistT &distribution,
                  const BoundsT &bounds) {
  const auto num_threads = get_max_omp_threads();

  // Batch tile index drawing with steps equal to the total number of threads
  I full_batches = 0, partial_batches = 0;

  // Only batch if running in multithreaded environment
  if (1 < num_threads) {
    const auto batch_steps = std::div(num_nodes, static_cast<I>(num_threads));
    full_batches = batch_steps.quot;
    partial_batches = batch_steps.rem;
  }

  if (full_batches < static_cast<I>(BATCHING_THRESHOLD)) {
    full_batches = 0;
    partial_batches = num_nodes;
  }

  assert((full_batches * num_threads + partial_batches) == num_nodes);

  std::vector<I> count_vec;
  if (0 < full_batches)
    count_vec =
        thread_histograms<global>(rng_manager, num_threads, num_bins,
                                  full_batches, init_val, distribution, bounds);
  else
    count_vec.assign(static_cast<std::size_t>(num_bins), init_val);

  if (0 < partial_batches)
    batched_draw<false, false>(count_vec, partial_batches,
                               rank_rng<global>(rng_manager), distribution,
                               bounds);

  return count_vec;
}

/**
 * @brief Distributes a number of nodes over bins (tiles or leaves) uniformly.
 *
 * Without `balanced` (the squeezed mode) each node draws its bin uniformly
 * over all bins. With `balanced` every bin gets `num_nodes / num_bins` nodes
 * and the remainder (fewer nodes than bins) goes to distinct bins drawn once on
 * the rank stream, so every bin gets one of two counts regardless of the thread
 * count. One bin takes all nodes without a draw.
 *
 * @tparam I integer type of the node count (`largenodeidx_t` only for the
 * balanced distribution of a large number of nodes)
 * @tparam balanced `true` for the balanced mode
 * @tparam global `true` to draw with the synchronized streams, so every rank
 * computes the same counts (grid level), `false` for the rank- and
 * thread-specific streams (within a tile); see `thread_rng`
 * @param num_nodes number of nodes to distribute
 * @param num_bins number of bins
 * @param rng_manager random manager that owns the streams
 * @return node count of each bin, indexed by bin
 * @pre `0 < num_bins` and `0 < num_nodes` (asserted); the random manager is
 * initialized (not checked here); each bin's count fits `nodeidx_t`
 * (see `safe_convert_vector`).
 * @see uniform_histogram
 *
 * @ingroup nodes
 */
template <typename I, bool balanced, bool global>
  requires std::integral<std::remove_cvref_t<I>>
NodeCountVector
uniform_distribute_node_counts(I num_nodes, const tileidx_t num_bins,
                               const RandomManager &rng_manager) {
  assert(0 < num_bins &&
         0 < num_nodes // RNG manager initialization is assumed already tested
  );

  // Trivial case
  if (num_bins == 1)
    return safe_convert_vector(std::vector<I>{num_nodes});

  const auto bins = static_cast<std::size_t>(num_bins);
  I init_val = 0;
  if constexpr (balanced) {
    const auto balancing = std::div(num_nodes, static_cast<I>(num_bins));
    num_nodes = balancing.rem;
    init_val = balancing.quot;
  }
  if (num_nodes == 0)
    return safe_convert_vector(std::vector<I>(bins, init_val));

  const std::uniform_int_distribution<tileidx_t> tile_idx_dist(0, num_bins - 1);

  // The remainder (fewer nodes than bins) goes to distinct bins, drawn once on
  // the rank stream, so every bin gets init_val or init_val + 1 regardless of
  // the thread count
  if constexpr (balanced) {
    std::vector<I> count_vec(bins, init_val);
    batched_draw<true, false>(count_vec, num_nodes,
                              rank_rng<global>(rng_manager), tile_idx_dist,
                              num_bins);
    return safe_convert_vector(std::move(count_vec));
  }

  return safe_convert_vector(uniform_histogram<global>(
      num_nodes, num_bins, init_val, rng_manager, tile_idx_dist, num_bins));
}

/**
 * @brief Dimension overload of `uniform_distribute_node_counts`: each node
 * draws one position per dimension.
 *
 * It is the free distribution: over a grid each node draws a grid position
 * over the grid's dimensions, so it cannot be restricted to a subset of tiles
 * (the other modes draw over a number of bins); within a tile each node draws
 * one partition per split level, which together name its leaf. There is no
 * balanced mode. The distributions use `uniform_int_type_t` of the dimension
 * type, since `std::uniform_int_distribution` accepts only some integer types
 * (see `uniform_int_type_t`). Zero nodes give zero counts and one bin takes
 * all nodes without a draw.
 *
 * @tparam I integer type of the node count
 * @tparam DimensionBoundsT container of the dimension sizes: `GridPosition`
 * or the vector of fan-outs
 * @tparam global `true` to draw with the synchronized streams, `false` for the
 * rank- and thread-specific ones (see `thread_rng`)
 * @param num_nodes number of nodes to distribute
 * @param num_bins number of bins, the product of the dimension sizes (not
 * checked)
 * @param dimensions size of each dimension
 * @param rng_manager random manager that owns the streams
 * @return node count of each bin, indexed by the collapsed position
 * @see collapse_dimensions
 *
 * @ingroup nodes
 */
template <typename I, typename DimensionBoundsT, bool global>
  requires std::integral<std::remove_cvref_t<I>>
NodeCountVector
uniform_distribute_node_counts(I num_nodes, const tileidx_t num_bins,
                               const DimensionBoundsT &dimensions,
                               const RandomManager &rng_manager) {
  // Trivial case
  if (num_bins == 1)
    return safe_convert_vector(std::vector<I>{num_nodes});

  if (num_nodes == 0)
    return safe_convert_vector(
        std::vector<I>(static_cast<std::size_t>(num_bins), 0));

  using dist_t = uniform_int_type_t<typename DimensionBoundsT::value_type>;
  std::vector<std::uniform_int_distribution<dist_t>> distributions;
  distributions.reserve(dimensions.size());
  for (const auto &dim : dimensions)
    distributions.emplace_back(0, static_cast<dist_t>(dim - 1));

  return safe_convert_vector(uniform_histogram<global>(
      num_nodes, num_bins, I{0}, rng_manager, distributions, dimensions));
}

/**
 * @brief Records the node sequences of a new population in the intervals of
 * the grid's earlier populations.
 *
 * Node indexes identify nodes within a rank, so a sequence that intersects an
 * earlier population on its rank is rejected before anything is recorded (its
 * nodes would join those of the other population; see `node_containers.h`).
 * Only the intersection is rejected: gaps between populations and any order of
 * first indexes are allowed, and the stored intervals stay disjoint, so one
 * `lower_bound` per rank decides. The sequences are the ones every rank
 * holds, so all ranks reach the same decision. The intervals belong to one
 * grid; a reset starts a new manager and with it an empty record.
 *
 * @param node_sequences_per_rank node sequence of the new population, by rank
 * @param[in,out] used_node_intervals intervals of the populations of the grid,
 * by rank; the new intervals are added when none is rejected
 * @throws std::invalid_argument if a sequence intersects an earlier
 * population's interval on its rank ("... overlaps the nodes of an earlier
 * population").
 * @pre The sequences were validated by
 * `consolidate_node_sequences_per_tile_per_rank`: a known rank with nodes, at
 * least one node, a first index of at least 0 and an end within the node index
 * range.
 *
 * @ingroup nodes
 */
void claim_node_sequences(const RankNodeSequenceMap &node_sequences_per_rank,
                          RankNodeIntervals &used_node_intervals);

/**
 * @brief Splits the node sequence of each rank into the sequences of its
 * tiles.
 *
 * The node sequences of the ranks are assumed to be generated externally: this
 * library draws a number of nodes per tile and aggregates it by rank, then the
 * caller instantiates the nodes in the rank and returns the sequence of nodes
 * generated in the rank. The sequence of a rank is handed out tile by tile in
 * the order of the rank's queue of tile counts, starting at its first index;
 * tiles with no node get none. The sequences have to match the counts of the
 * preceding distribution or insertion: one sequence of exactly that length per
 * rank with nodes, none for the others. Every rank holds every rank's counts
 * and sequences, so all ranks reach the same decision before anything is
 * built.
 *
 * @param node_sequences_per_rank node sequence instantiated in each rank
 * @param node_counts_per_tile_per_rank node counts of the tiles of each rank,
 * indexed by rank
 * @return the node sequence of each tile, by rank and tile index; a rank
 * without nodes is absent
 * @throws std::invalid_argument if a sequence is given for an unknown rank or
 * for a rank without nodes, a rank with nodes has none, a sequence starts below
 * 0 or its length differs from the rank's node count, or its end exceeds the
 * node index range.
 * @see claim_node_sequences
 *
 * @ingroup nodes
 */
DistributedTiledNodeSequenceMap consolidate_node_sequences_per_tile_per_rank(
    const RankNodeSequenceMap &node_sequences_per_rank,
    const RankTileIdxNodeCountPairs &node_counts_per_tile_per_rank);
} // namespace sapi

#endif
