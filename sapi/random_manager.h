/*
 *  random_manager.h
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

#ifndef RANDOM_MANAGER_H
#define RANDOM_MANAGER_H

/**
 * @file random_manager.h
 * @brief The random streams of the spatial API and their seeding.
 *
 * Holds `RandomManager`, which owns every random engine the node generation
 * and the connection generation draw from. Every stream is a type-erased
 * `AnyRNG` created by the engine creator selected by name in the manager's
 * registry (`rng_creators.h`), and is seeded from a list of 32-bit values
 * (`rng_seed_t`): the base seed followed by the seeder constants of
 * `sapi_config.h` and the indexes that make the stream unique.
 *
 * The streams are of three kinds:
 * - Rank-level streams, one per rank, drawn by one thread: the
 *   rank-synchronized stream is seeded from the base seed and `RANK_SEEDER_`
 *   alone and is therefore equal on all ranks; the rank-specific stream adds
 *   `PARITY_SEEDER_` and the local rank.
 * - Thread-level streams, one per thread: the thread-synchronized stream is
 *   seeded from the base seed, `THREAD_SEEDER_` and the thread index, equal
 *   on all ranks that run that thread; the thread-specific stream adds
 *   `PARITY_SEEDER_` and the local rank.
 * - Rank-paired streams, one slot per thread, which are not seeded when the
 *   manager is initialized but reseeded at every use from the identity of the
 *   work (a tile and leaf, or a pair of ranks and a leaf pair), so the result
 *   of a task does not depend on which thread runs it or on the order of the
 *   tasks. The seeds include a counter per partner rank
 *   (`update_rank_paired_seed`), which the callers advance after each node
 *   generation (counter of the local rank) and after each connection
 *   computation (the counter of every rank that has incoming or outgoing
 *   connections), so that successive calls draw different numbers.
 *
 * Results are reproducible for the same number of MPI processes and the same
 * number of OpenMP threads per process: the stream seeds contain the local
 * rank and the thread index, and the thread-level streams and the batching
 * of the draws depend on the thread count. Across different counts the
 * results differ.
 *
 * @ingroup runtime
 */

#include <cassert>
#include <cstddef>
#include <limits>

#include "creator_registry.h"
#include "thread_aligned_array.h"
#include "type_erasure_helpers.h"

namespace sapi {
/**
 * @brief Owns the random engines of the local rank and seeds them.
 *
 * Non-copyable and not move-assignable (const members); move-constructible.
 * See the file description for the kinds of streams and the reproducibility
 * contract.
 * The engine type is selected by name (`set_rng_type`) from the names
 * registered by `initialize_rng_registry` for `AnyRNG`; `DEFAULT_RNG_TYPE_`
 * is used until another one is set. The seed is `DEFAULT_BASE_SEED_` until
 * `set_rng_seed` sets another one.
 *
 * The streams that the getters and the reseed functions return are owned by
 * the manager and stay valid until the next `initialize`, `set_rng_seed` or
 * `set_rng_type`.
 *
 * The manager has no guard of its own: reseeding restarts every stream and
 * zeroes the counters of the rank-paired seeds, so a caller that must not
 * repeat random numbers refuses `set_rng_seed`, `set_rng_type` and
 * `initialize` after the first draw (`SpatialManager` does, with its
 * `rng_used` flag).
 *
 * @ingroup runtime
 */
class RandomManager {
public:
  /** Rank of the local process, in the seeds of the rank-dependent streams. */
  const rng_seed_t local_rank_;
  /** Number of processes, which sizes the table of the rank-paired seeds. */
  const rng_seed_t num_processes_;

  /**
   * @brief Creates a manager for the MPI rank of the local process, with the
   * default engine and seed.
   *
   * The streams exist only after `initialize`.
   *
   * @throws std::invalid_argument as the two-argument constructor, if the
   * MPI rank is not below the number of MPI processes.
   * @see RandomManager(const vp_t, const vp_t)
   */
  RandomManager();
  /** @cond */
  // Owns its streams, which are never copied
  RandomManager(const RandomManager &) = delete;
  RandomManager(RandomManager &&) noexcept = default;
  /** @endcond */

  /** @brief Destroys the manager and its streams. */
  ~RandomManager() noexcept = default;

  /**
   * @brief Creates a manager for the given rank and number of processes,
   * with the default engine and seed.
   *
   * Registers the engines and selects `DEFAULT_RNG_TYPE_`. The streams exist
   * only after `initialize`.
   *
   * @param local_rank rank of the local process
   * @param num_processes number of processes
   * @throws std::invalid_argument if `local_rank` is not in
   * `[0, num_processes)` (`check_rank_in_range`).
   */
  RandomManager(const vp_t local_rank, const vp_t num_processes);

  /** @cond */
  RandomManager &operator=(const RandomManager &) = delete;
  // The const rank members cannot be reassigned
  RandomManager &operator=(RandomManager &&) = delete;
  /** @endcond */

  /**
   * @brief Creates and seeds all streams from the current engine type and
   * base seed.
   *
   * Replaces the existing streams, zeroes the counters of the rank-paired
   * seeds, and prepares the per-thread arrays for the current maximum number
   * of OpenMP threads: call it again after the thread count changed. The
   * thread-level streams are seeded in an OpenMP region of their own, each
   * thread seeding its own items. The rank-paired streams are created but
   * left unseeded (see `reseed_rank_paired_rng`).
   *
   * Seeds of the streams (the base seed first in every list):
   * - rank-synchronized: `RANK_SEEDER_`;
   * - rank-specific: `RANK_SEEDER_`, `PARITY_SEEDER_`, local rank;
   * - thread-synchronized: `THREAD_SEEDER_`, thread index;
   * - thread-specific: `THREAD_SEEDER_`, `PARITY_SEEDER_`, local rank,
   *   thread index.
   *
   * @see is_initialized
   */
  void initialize();

  /**
   * @brief Whether `initialize` created all streams.
   *
   * @return `true` if the rank-level streams and all three per-thread arrays
   * exist
   */
  bool is_initialized() const;

  /**
   * @brief Returns the rank-synchronized stream, which is equal on all ranks.
   *
   * Every rank draws the same sequence from it if every rank draws the same
   * amounts in the same order.
   *
   * @return the stream
   * @pre `initialize` was called (asserted)
   */
  AnyRNG *get_rank_synced_rng() const;

  /**
   * @brief Returns the rank-specific stream, which differs between ranks.
   *
   * @return the stream
   * @pre `initialize` was called (asserted)
   */
  AnyRNG *get_rank_specific_rng() const;

  /**
   * @brief Returns the thread-synchronized stream of a thread, which is equal
   * on all ranks that run that thread.
   *
   * @param tid thread index
   * @return the stream
   * @pre `initialize` was called and `tid` is below the maximum number of
   * threads of that call
   */
  AnyRNG *get_tid_synced_rng(const vp_t tid) const;

  /**
   * @brief Returns the thread-specific stream of a thread, which differs
   * between ranks and between threads.
   *
   * @param tid thread index
   * @return the stream
   * @pre `initialize` was called and `tid` is below the maximum number of
   * threads of that call
   */
  AnyRNG *get_tid_specific_rng(const vp_t tid) const;

  /**
   * @brief Reseeds the rank-paired stream of the calling thread for the
   * generation of the nodes of one leaf of the local rank.
   *
   * The seed is the base seed, `THREAD_SEEDER_`, `PARITY_SEEDER_`, the
   * counter of the local rank's own seed (`update_rank_paired_seed`), the tile
   * index and the leaf index. The stream therefore depends on the leaf, not on
   * the thread that draws.
   *
   * @param tile_index index of the tile that holds the leaf
   * @param leaf_index index of the leaf
   * @return the reseeded stream of the calling thread (`get_thread_num`);
   * valid until the next reseed by that thread
   * @pre `initialize` was called
   */
  AnyRNG *reseed_rank_paired_rng(const rng_seed_t tile_index,
                                 const rng_seed_t leaf_index) const;

  /**
   * @brief Reseeds the rank-paired stream of a thread for the connection
   * computation of the local rank and a partner rank.
   *
   * The seed is the base seed, `THREAD_SEEDER_`, `PARITY_SEEDER_`, the pair of
   * ranks, the counter of the partner rank's seed
   * (`update_rank_paired_seed`) and the two 32-bit halves of `combined_seed`.
   * The pair is ordered (local rank, partner rank), or (partner rank, local
   * rank) if `inverted_source_target` is set, so that the rank of the sources
   * and the rank of the targets, which both compute the connections of the
   * pair, seed the same stream.
   *
   * @param tid thread index
   * @param rank partner rank, below the number of processes
   * @param inverted_source_target whether the local rank holds the targets of
   * the pair, so that the partner rank comes first in the seed
   * @param combined_seed identity of the leaf pair, split into its upper and
   * lower 32 bits
   * @return the reseeded stream of the thread `tid`; valid until the next
   * reseed of that thread
   * @pre `initialize` was called, `tid` is below the maximum number of threads
   * of that call, and `rank` is below `num_processes_` (asserted)
   */
  AnyRNG *reseed_rank_paired_rng(const vp_t tid, const rng_seed_t rank,
                                 const bool inverted_source_target,
                                 const combined_idx_t combined_seed) const;

  /**
   * @brief Advances the seed counter of a partner rank, which changes the
   * rank-paired seeds of the later calls for that rank.
   *
   * The counter is shared by all threads and not synchronized. Passing the
   * local rank advances the counter used by the node generation.
   *
   * @param rank rank whose counter is advanced, not negative and below the
   * number of processes
   * @pre `0 <= rank` and `rank < num_processes_` (asserted)
   */
  void update_rank_paired_seed(const vp_t rank) const;

  /**
   * @brief Sets the base seed and reseeds all streams (`initialize`).
   *
   * Restarts every stream, so a caller that has drawn random numbers must not
   * call it (see the class description).
   *
   * @param seed new base seed
   */
  void set_rng_seed(const rng_seed_t seed);

  /**
   * @brief Selects the random engine by its registered name and reseeds all
   * streams (`initialize`).
   *
   * The registered names depend on the width of `rng_bits_t`:
   * `initialize_rng_registry` registers those of `RNG_NAMES_32BIT` for a 32-bit
   * `rng_bits_t` and those of `RNG_NAMES_64BIT` for a 64-bit one. The
   * two tables currently hold the same names (`"pcg"`, `"fake"`,
   * `"mersenne_twister"`), but they may differ. Restarts
   * every stream, so a caller that has drawn random numbers must not call it
   * (see the class description).
   *
   * @param name registered name of the engine
   * @throws std::invalid_argument if the name is not registered; the engine
   * and the streams are then unchanged
   */
  void set_rng_type(const std::string &name);

protected:
  /** Creators of the engines, by name. */
  CreatorRegistry<AnyRNG> rng_registry_;
  /** Creator of the selected engine; owned by `rng_registry_`. */
  StateLessCreator<AnyRNG> *current_creator_;

  /** Rank-synchronized stream, equal on all ranks. */
  std::unique_ptr<AnyRNG> rank_synced_rng_;
  /** Rank-specific stream. */
  std::unique_ptr<AnyRNG> rank_specific_rng_;
  /** Thread-synchronized streams, one per thread. */
  TAArray<AnyRNG> tid_synced_rng_vec_;
  /** Thread-specific streams, one per thread. */
  TAArray<AnyRNG> tid_specific_rng_vec_;
  /** Rank-paired streams, one per thread; reseeded at every use. */
  TAArray<AnyRNG> tid_rank_paired_rng_vec_;

  /** First element of every seed list. */
  rng_seed_t base_seed_ = DEFAULT_BASE_SEED_;
  /** Seed counters by rank, advanced by `update_rank_paired_seed`. */
  mutable std::vector<rng_seed_t> rank_paired_seeds_;

  /**
   * @brief Returns the seed counter of a rank.
   *
   * Ranks come from the grid neighborhood, so they are always below
   * `num_processes_` (the size of `rank_paired_seeds_`).
   *
   * @param rank rank, below the number of processes
   * @return reference to the counter
   * @pre `rank < rank_paired_seeds_.size()` (asserted)
   */
  rng_seed_t &rank_paired_seed(const std::size_t rank) const;
};

inline bool RandomManager::is_initialized() const {
  return rank_synced_rng_ && rank_specific_rng_ &&
         tid_synced_rng_vec_.is_initialized() &&
         tid_specific_rng_vec_.is_initialized() &&
         tid_rank_paired_rng_vec_.is_initialized();
}

inline AnyRNG *RandomManager::get_rank_synced_rng() const {
  assert(rank_synced_rng_);
  return rank_synced_rng_.get();
}

inline AnyRNG *RandomManager::get_rank_specific_rng() const {
  assert(rank_specific_rng_);
  return rank_specific_rng_.get();
}

inline AnyRNG *RandomManager::get_tid_synced_rng(const vp_t tid) const {
  return tid_synced_rng_vec_.get_thread_item(tid);
}

inline AnyRNG *RandomManager::get_tid_specific_rng(const vp_t tid) const {
  return tid_specific_rng_vec_.get_thread_item(tid);
}

inline rng_seed_t &
RandomManager::rank_paired_seed(const std::size_t rank) const {
  assert(rank < rank_paired_seeds_.size());
  return rank_paired_seeds_[rank];
}

inline AnyRNG *
RandomManager::reseed_rank_paired_rng(const rng_seed_t tile_index,
                                      const rng_seed_t leaf_index) const {
  auto rng = tid_rank_paired_rng_vec_.get_thread_item(get_thread_num());
  rng->seed({base_seed_, THREAD_SEEDER_, PARITY_SEEDER_,
             rank_paired_seed(local_rank_), tile_index, leaf_index});
  return rng;
}

inline AnyRNG *RandomManager::reseed_rank_paired_rng(
    const vp_t tid, const rng_seed_t rank, const bool inverted_source_target,
    const combined_idx_t combined_seed) const {
  auto rng = tid_rank_paired_rng_vec_.get_thread_item(tid);
  if (inverted_source_target)
    rng->seed({base_seed_, THREAD_SEEDER_, PARITY_SEEDER_, rank, local_rank_,
               rank_paired_seed(rank),
               static_cast<rng_seed_t>(combined_seed >> 32),
               static_cast<rng_seed_t>(combined_seed &
                                       std::numeric_limits<uint32_t>::max())});
  else
    rng->seed({base_seed_, THREAD_SEEDER_, PARITY_SEEDER_, local_rank_, rank,
               rank_paired_seed(rank),
               static_cast<rng_seed_t>(combined_seed >> 32),
               static_cast<rng_seed_t>(combined_seed &
                                       std::numeric_limits<uint32_t>::max())});

  return rng;
}

inline void RandomManager::update_rank_paired_seed(const vp_t rank) const {
  assert(0 <= rank);
  ++rank_paired_seed(static_cast<std::size_t>(rank));
}

inline void RandomManager::set_rng_seed(const rng_seed_t seed) {
  base_seed_ = seed;
  initialize();
}

inline void RandomManager::set_rng_type(const std::string &name) {
  current_creator_ = rng_registry_.get_creator(name).get();
  initialize();
}
} // namespace sapi

#endif
