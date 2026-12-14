/*
 *  vp_interface.h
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

#ifndef VP_INTERFACE_HPP
#define VP_INTERFACE_HPP

/**
 * @file vp_interface.h
 * @brief Interface to the MPI processes and OpenMP threads (the virtual
 * processes), with serial fallbacks.
 *
 * Every function compiles in all builds. Without `HAVE_MPI` the run has one
 * process (rank 0) and the MPI calls do nothing. Without `HAVE_OMP` the run
 * has one thread (thread number 0) and the thread-count calls do nothing; the
 * locks become empty shells. The rank is the index of the local rank among the
 * MPI processes, the thread number the index of the calling thread in its
 * team.
 *
 * With OpenMP, the setters refuse to run inside a parallel region.
 *
 * @ingroup runtime
 */

#include <stdexcept>

#include "sapi_config.h"

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_OMP
#include <omp.h>
#endif

namespace sapi {
/**
 * @brief Initializes MPI if it is not initialized yet.
 *
 * Requests the funneled thread level: SAPI calls MPI only from the main
 * thread, also from the master thread of OpenMP regions, which a lower level
 * does not allow. Does nothing without `HAVE_MPI`, and checks nothing when MPI
 * was already initialized by the caller.
 *
 * @param[in,out] argc address of the argument count, passed on to MPI
 * @param[in,out] argv address of the argument vector, passed on to MPI
 * @throws std::runtime_error if the MPI library initializes with a thread
 * level below `MPI_THREAD_FUNNELED`
 * @see finalize_mpi
 */
inline void init_mpi([[maybe_unused]] vp_t *const argc,
                     [[maybe_unused]] char ***const argv) {
#ifdef HAVE_MPI
  vp_t initialized;
  MPI_Initialized(&initialized);
  if (!initialized) {
    vp_t provided_thread_level;
    MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided_thread_level);
    if (provided_thread_level < MPI_THREAD_FUNNELED)
      throw std::runtime_error(
          "The MPI library does not provide the funneled thread level");
  }
#endif
}

/**
 * @brief Finalizes MPI if it is initialized and not finalized yet.
 *
 * Does nothing without `HAVE_MPI`.
 *
 * @see init_mpi
 */
inline void finalize_mpi() {
#ifdef HAVE_MPI
  vp_t finalized;
  MPI_Finalized(&finalized);
  if (!finalized)
    MPI_Finalize();
#endif
}

/**
 * @brief Waits until all MPI processes have reached the barrier.
 *
 * Does nothing without `HAVE_MPI`.
 */
inline void mpi_barrier() {
#ifdef HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
}

/**
 * @brief Returns the rank of the local process in the world communicator.
 *
 * @return rank, always 0 without `HAVE_MPI`
 */
inline vp_t get_mpi_rank() {
#ifdef HAVE_MPI
  vp_t rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return static_cast<vp_t>(rank);
#else
  return 0;
#endif
}

/**
 * @brief Returns the number of MPI processes in the world communicator.
 *
 * @return number of processes, always 1 without `HAVE_MPI`
 */
inline vp_t get_num_mpi_processes() {
#ifdef HAVE_MPI
  vp_t size;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return static_cast<vp_t>(size);
#else
  return 1;
#endif
}

/**
 * @brief Disables dynamic OpenMP teams and sets the number of threads.
 *
 * Dynamic adjustment is switched off explicitly, so every parallel region gets
 * a team of exactly `get_max_omp_threads()` threads and per-thread arrays
 * always hold one slot per thread. Does nothing without `HAVE_OMP`.
 *
 * @param num_threads number of threads, from 1 to 2^30; 0 keeps the current
 * maximum
 * @throws std::runtime_error if called inside a parallel region
 * @throws std::invalid_argument if `num_threads` is negative or above 2^30
 * @see set_max_omp_threads
 */
inline void init_omp(vp_t num_threads = 0) {
#ifdef HAVE_OMP
  if (omp_in_parallel())
    throw std::runtime_error("Cannot initialize OpenMP in parallel context");
  if (num_threads < 0 || 1 << 30 < num_threads)
    throw std::invalid_argument("Incorrect number of threads to set");
  omp_set_dynamic(false);
  if (num_threads == 0)
    num_threads = omp_get_max_threads();
  omp_set_num_threads(num_threads);
#endif
}

/**
 * @brief Returns the maximum number of threads of a parallel team.
 *
 * Per-thread containers are sized with this value; it equals the size of a
 * top-level parallel team once `init_omp` has disabled dynamic teams.
 *
 * @return number of threads, always 1 without `HAVE_OMP`
 */
inline vp_t get_max_omp_threads() {
#ifdef HAVE_OMP
  return static_cast<vp_t>(omp_get_max_threads());
#else
  return 1;
#endif
}

/**
 * @brief Changes the number of threads of later parallel regions.
 *
 * Without `HAVE_OMP` it does nothing and checks nothing. Per-thread data has
 * to be resized afterwards (the manager's `update_num_threads`).
 *
 * @param num_threads new number of threads, from 1 to 2^30
 * @throws std::runtime_error if called inside a parallel region
 * @throws std::invalid_argument if `num_threads` is out of range
 * @see init_omp
 */
inline void set_max_omp_threads(const vp_t num_threads) {
#ifdef HAVE_OMP
  if (omp_in_parallel())
    throw std::runtime_error(
        "Cannot change OpenMP threads in parallel context");
  if (num_threads < 1 || 1 << 30 < num_threads)
    throw std::invalid_argument("Incorrect number of threads to set");
  omp_set_num_threads(num_threads);
#endif
}

/**
 * @brief Returns the number of the calling thread in its team.
 *
 * @return thread number from 0 to `get_max_omp_threads() - 1`, always 0
 * outside a parallel region and without `HAVE_OMP`
 */
inline vp_t get_thread_num() {
#ifdef HAVE_OMP
  return static_cast<vp_t>(omp_get_thread_num());
#else
  return 0;
#endif
}

/**
 * @brief OpenMP lock, an empty shell without `HAVE_OMP`.
 *
 * The lock is not copyable and not movable by assignment. Its move
 * constructor creates a fresh, unlocked lock, since an `omp_lock_t` must not
 * be copied bitwise (both copies would destroy it); locks are never moved
 * while held.
 *
 * @see OmpLockGuard
 */
struct OmpLock {
#ifdef HAVE_OMP
  omp_lock_t lock_{}; /**< OpenMP lock handle */
#endif

  /** @brief Creates an unlocked lock. */
  OmpLock() noexcept {
#ifdef HAVE_OMP
    omp_init_lock(&lock_);
#endif
  }

  /** @cond */
  // A bitwise copy would destroy the lock twice
  OmpLock(const OmpLock &) = delete;
  /** @endcond */
  /** @brief Creates a fresh, unlocked lock (see the class). */
  OmpLock(OmpLock &&) noexcept : OmpLock() {}

  /** @brief Destroys the lock, which must not be held. */
  ~OmpLock() noexcept {
#ifdef HAVE_OMP
    omp_destroy_lock(&lock_);
#endif
  }

  /** @cond */
  // The lock has an identity that others lock on: it is not reassigned
  OmpLock &operator=(const OmpLock &) = delete;
  OmpLock &operator=(OmpLock &&) = delete;
  /** @endcond */

  /** @brief Blocks until the lock is acquired; does nothing without OpenMP. */
  void lock() noexcept;
  /**
   * @brief Acquires the lock if it is free.
   *
   * @return `true` if acquired, always `true` without OpenMP
   */
  bool try_lock() noexcept;
  /** @brief Releases the lock held by the calling thread. */
  void unlock() noexcept;
};

inline void OmpLock::lock() noexcept {
#ifdef HAVE_OMP
  omp_set_lock(&lock_);
#endif
}

inline bool OmpLock::try_lock() noexcept {
#ifdef HAVE_OMP
  return omp_test_lock(&lock_) != 0;
#else
  return true;
#endif
}

inline void OmpLock::unlock() noexcept {
#ifdef HAVE_OMP
  omp_unset_lock(&lock_);
#endif
}

/**
 * @brief Scope guard that holds an `OmpLock` from construction to destruction.
 *
 * The guard is neither copyable nor movable.
 */
struct OmpLockGuard {
  OmpLock &lock_; /**< guarded lock */

  /**
   * @brief Acquires the lock.
   *
   * @param[in,out] l lock to hold, which must outlive the guard
   */
  explicit OmpLockGuard(OmpLock &l) noexcept : lock_(l) { lock_.lock(); }

  /** @cond */
  // A guard needs a lock, and its identity (one acquire, one release) must
  // not be copied or moved
  OmpLockGuard() = delete;
  OmpLockGuard(const OmpLockGuard &) = delete;
  OmpLockGuard(OmpLockGuard &&) = delete;

  OmpLockGuard &operator=(const OmpLockGuard &) = delete;
  OmpLockGuard &operator=(OmpLockGuard &&) = delete;
  /** @endcond */

  /** @brief Releases the lock. */
  ~OmpLockGuard() noexcept { lock_.unlock(); }
};
} // namespace sapi

#endif
