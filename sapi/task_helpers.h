/*
 *  task_helpers.h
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

#ifndef TASK_HELPERS_H
#define TASK_HELPERS_H

/**
 * @defgroup runtime Runtime support
 * @brief Rank and thread interface, task chunking and compile-time dispatch.
 *
 * - The rank and thread interface (`vp_interface.h`) wraps MPI and OpenMP with
 *   serial fallbacks: without `HAVE_MPI` there is one rank, without `HAVE_OMP`
 *   one thread.
 * - The task helpers (`task_helpers.h`) group jobs of known weight into
 *   chunks or bins that become OpenMP tasks.
 * - `dispatch_bools` (`dispatch.h`) turns runtime flags into template
 *   arguments.
 *
 * No exception is thrown inside an OpenMP region or task, because an
 * exception leaving a structured block ends the program. Inputs are validated
 * before a region opens; inside it only asserts state the invariants that the
 * validation established.
 */

/**
 * @file task_helpers.h
 * @brief Helpers that distribute jobs of known weight over OpenMP tasks.
 *
 * A job is a unit of work with a weight (for example a node count). Many small
 * jobs cost more as separate tasks than they do to run, so the helpers group
 * them: `chunk_bounds` into consecutive ranges, `balance_into_bins` into
 * arbitrary sets of similar total weight. The callers keep every job's own
 * seeding and output slot, so the grouping never changes the output. The
 * number of chunks per thread is `CHUNKS_PER_THREAD` (`sapi_config.h`).
 *
 * @ingroup runtime
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "sapi_config.h"
#include "vp_interface.h"

namespace sapi {
/**
 * @brief Returns the weight a chunk of jobs reaches before the next chunk
 * starts, so that `total_weight` splits into about `num_chunks` chunks.
 *
 * The target is `ceil(total_weight / num_chunks)`, at least 1.
 *
 * @param total_weight sum of the job weights, not negative
 * @param num_chunks wanted number of chunks, positive
 * @return chunk target weight, at least 1
 * @pre `0 <= total_weight` and `0 < num_chunks` (asserted)
 * @see chunk_bounds
 */
inline nodeidx_t chunk_target(const nodeidx_t total_weight,
                              const nodeidx_t num_chunks) {
  assert(0 <= total_weight && 0 < num_chunks);
  return std::max<nodeidx_t>(1, total_weight / num_chunks +
                                    (total_weight % num_chunks != 0));
}

/**
 * @brief Groups the jobs `[0, weights.size())` into consecutive ranges of
 * similar total weight.
 *
 * Each range but the last reaches `chunk_target(total, num_chunks)`, where
 * `total` is the sum of the weights, so there are about `num_chunks` ranges
 * (one more if trailing jobs weigh 0). A range is closed at the first job that
 * brings its weight to the target, unless that job is the last one, so a job
 * heavier than the target ends the range it falls into (which may also hold
 * lighter jobs before it). Jobs and weights belong to the local rank, so they
 * fit in `nodeidx_t`.
 *
 * @param weights weight of each job, not negative
 * @param num_chunks wanted number of chunks, positive
 * @return range bounds, from 0 to `weights.size()`: chunk `i` holds the jobs
 * `[bounds[i], bounds[i + 1])`
 * @pre The job count and the weight sum fit in `nodeidx_t`, and no weight is
 * negative (all asserted only). The caller guarantees them: the weights are
 * node counts of the local rank. The caller handles zero jobs before the
 * call (`slice_jobs_in_chunks` returns early).
 *
 * @par References
 * Splitting weighted jobs into consecutive blocks so that the heaviest block
 * is as light as possible is the one-dimensional partitioning problem; the
 * left-to-right fill up to a weight bound is its "Probe" test. Both are
 * stated in C. Konrad, Streaming Partitioning of Sequences and Trees, 19th
 * International Conference on Database Theory (ICDT 2016), LIPIcs 48, article
 * 13, 2016, https://doi.org/10.4230/LIPIcs.ICDT.2016.13 (CC BY). Here the
 * bound is the fixed target `chunk_target` rather than a searched optimum.
 * @see get_num_chunks
 */
std::vector<nodeidx_t> chunk_bounds(const std::vector<nodeidx_t> &weights,
                                    const nodeidx_t num_chunks);

/**
 * @brief Returns the number of chunk tasks for the current thread team.
 *
 * That is `CHUNKS_PER_THREAD` times `get_max_omp_threads()`, which leaves the
 * runtime enough chunks to balance unequal ones.
 *
 * @return number of chunks, positive
 * @pre The product fits in `nodeidx_t` (asserted).
 */
inline nodeidx_t get_num_chunks() {
  const auto num_threads = get_max_omp_threads();
  assert(0 < num_threads &&
         num_threads <=
             std::numeric_limits<nodeidx_t>::max() / CHUNKS_PER_THREAD);
  return CHUNKS_PER_THREAD * num_threads;
}

/**
 * @brief Assigns the jobs `[0, weights.size())` to bins of similar total
 * weight.
 *
 * Longest processing time first: the heaviest remaining job goes to the
 * lightest bin. Unlike `chunk_bounds` the jobs of a bin need not be
 * consecutive.
 *
 * @param weights weight of each job
 * @param num_bins number of bins, from 1 to `weights.size()`
 * @return job indices of each bin, in the order they were assigned (heaviest
 * first)
 * @pre `0 < num_bins && num_bins <= weights.size()` (asserted only). The
 * caller guarantees it: it handles an empty job list before the call and
 * passes the smaller of the thread count and the job count.
 *
 * @par References
 * The rule is Graham's longest processing time (LPT) heuristic (SIAM Journal
 * on Applied Mathematics, 1969), with its makespan within `4/3 - 1/(3 m)` of
 * the optimum on `m` bins, as stated in A. Benoit, L.-C. Canon, R. Elghazi,
 * P.-C. Heam, An update on the asymptotic optimality of the longest processing
 * time heuristic, Journal of Scheduling 29(2):125-141, 2026,
 * https://doi.org/10.1007/s10951-025-00862-z (CC BY 4.0 copy:
 * https://inria.hal.science/hal-05573804).
 * @see chunk_bounds
 */
std::vector<std::vector<std::size_t>>
balance_into_bins(const std::vector<std::size_t> &weights,
                  const std::size_t num_bins);
} // namespace sapi

#endif
