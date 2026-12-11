/*
 *  timer_manager.h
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

#ifndef TIMER_MANAGER_H
#define TIMER_MANAGER_H

/**
 * @file timer_manager.h
 * @brief Named wall-clock timers, kept per rank and per thread.
 *
 * A `StopWatch` accumulates elapsed time. A `TimerRegister` maps names to
 * stop watches and creates one on first use. `ScopedTimer` starts a named
 * stop watch of a registry on construction and stops it at the end of the
 * scope. The `TimerManager` holds one registry for the local rank and one per
 * OpenMP thread (a `TAArray`), so threads never share a stop watch. Its
 * `get_times` gathers all accumulated times in a `RecordedTimes`, which
 * `CAPI::get_timer_data` hands to the C API as copies.
 *
 * The timer names are those chosen by the callers; the values are not part of
 * the contract. Time is measured with `std::chrono::steady_clock`.
 *
 * @ingroup runtime
 */

#include <cassert>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "thread_aligned_array.h"

namespace sapi {
/**
 * @brief Accumulates the time between pairs of `start` and `stop` calls.
 *
 * Intervals add up: the total is the sum of all completed intervals. A stop
 * watch is used by one thread at a time and has no synchronization.
 */
struct StopWatch {
  /** Start of the open interval */
  std::chrono::steady_clock::time_point start_;
  std::chrono::nanoseconds duration_{}; /**< Sum of the completed intervals */

  /** @brief Opens an interval at the current time. */
  void start();

  /**
   * @brief Closes the interval opened by the last `start` and adds it to the
   * total.
   *
   * @pre `start` was called; otherwise the interval begins at the clock's
   * epoch value of a default-constructed time point.
   */
  void stop();

  /**
   * @brief Total accumulated time.
   *
   * @return the sum of the completed intervals in seconds
   */
  double time() const;
};

inline void StopWatch::start() { start_ = std::chrono::steady_clock::now(); }

inline void StopWatch::stop() {
  duration_ += std::chrono::steady_clock::now() - start_;
}

inline double StopWatch::time() const {
  return static_cast<double>(duration_.count()) / 1e9;
}

/**
 * @brief Map from timer names to their stop watches.
 *
 * The registry belongs to one owner (the local rank or one thread) and is not
 * synchronized. It stays an aggregate with its implicit copy: `TAArray::clone`
 * copies a model registry into the slot of each thread.
 */
struct TimerRegister {
  /** Stop watches by name */
  std::unordered_map<std::string, StopWatch> registered_timers_;

  /**
   * @brief Finds the stop watch of a name, creating it if it is new.
   *
   * The returned pointer stays valid as long as the registry lives, since
   * `std::unordered_map` does not move its elements when it grows.
   *
   * @param name timer name
   * @return the stop watch registered under `name`
   */
  StopWatch *get_register_timer(std::string &&name);

  /**
   * @brief Copies the accumulated times out of the registry.
   *
   * @return the time in seconds (`StopWatch::time`) of every registered
   * name
   */
  std::unordered_map<std::string, double> to_map() const;
};

inline StopWatch *TimerRegister::get_register_timer(std::string &&name) {
  return &registered_timers_[std::move(name)];
}

/**
 * @brief Starts a named timer on construction and stops it on destruction or
 * on the first call to `stop`, whichever comes first.
 *
 * The class is non-copyable, so one timer interval is stopped exactly once;
 * a move hands the running interval to the new timer. The interval also ends
 * when an exception leaves the scope.
 *
 * The move constructor and the move assignment are written by hand: a new
 * member must be added to both.
 */
class ScopedTimer {
public:
  /**
   * @brief Starts the stop watch registered under a name.
   *
   * @param registry registry that holds (or receives) the stop watch; it must
   * outlive the timer and be used by the calling thread only
   * @param name timer name
   * @pre `registry` is not null
   */
  [[nodiscard]] ScopedTimer(TimerRegister *const registry, std::string &&name);

  /** @cond */
  // The timer needs a registry to time in
  ScopedTimer() = delete;
  // A copy would stop the same interval twice
  ScopedTimer(const ScopedTimer &) = delete;
  /** @endcond */

  /**
   * @brief Takes over the running interval of another timer.
   *
   * @param other timer whose interval continues here; it no longer times
   */
  ScopedTimer(ScopedTimer &&other) noexcept;

  /** @brief Stops the timer unless `stop` already did. */
  ~ScopedTimer();

  /** @cond */
  // See the copy constructor
  ScopedTimer &operator=(const ScopedTimer &) = delete;
  /** @endcond */

  /**
   * @brief Stops the own interval, then takes over the running interval of
   * another timer.
   *
   * @param other timer whose interval continues here; it no longer times
   * @return this timer
   */
  ScopedTimer &operator=(ScopedTimer &&other) noexcept;

  /**
   * @brief Stops the timer before the end of the scope.
   *
   * Calling it again, or letting the destructor run afterwards, does nothing.
   */
  void stop();

protected:
  StopWatch *watch_; /**< Stop watch being timed; null once stopped */
};

inline ScopedTimer::ScopedTimer(TimerRegister *const registry,
                                std::string &&name)
    : watch_(registry->get_register_timer(std::move(name))) {
  watch_->start();
}

inline ScopedTimer::ScopedTimer(ScopedTimer &&other) noexcept
    : watch_(std::exchange(other.watch_, nullptr)) {}

inline ScopedTimer::~ScopedTimer() { stop(); }

inline ScopedTimer &ScopedTimer::operator=(ScopedTimer &&other) noexcept {
  if (this != &other) {
    stop();
    watch_ = std::exchange(other.watch_, nullptr);
  }
  return *this;
}

inline void ScopedTimer::stop() {
  if (watch_ != nullptr) {
    watch_->stop();
    watch_ = nullptr;
  }
}

/**
 * @brief Snapshot of all timers, as gathered by `TimerManager::get_times`.
 */
struct RecordedTimes {
  /** Creates an empty snapshot. */
  RecordedTimes() = default;

  /** @cond */
  // Owns its maps; returned by value (moved) and never copied
  RecordedTimes(const RecordedTimes &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  RecordedTimes(RecordedTimes &&) noexcept = default;

  /** Destroys the snapshot. */
  ~RecordedTimes() noexcept = default;

  /** @cond */
  // See the copy constructor
  RecordedTimes &operator=(const RecordedTimes &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  RecordedTimes &operator=(RecordedTimes &&) noexcept = default;

  /** Seconds by name, timed by the local rank */
  std::unordered_map<std::string, double> rank_times_;
  /** Seconds by name, one value per thread in thread order; a thread that
   * never used the name holds 0 */
  std::unordered_map<std::string, std::vector<double>> thread_times_;

  /**
   * @brief Formats the times as text, one line per name.
   *
   * A rank time reads `name: seconds`; a thread time reads
   * `name: [ t0, t1, ...,  ]` with a trailing separator. Values have six
   * decimals (`std::to_string`). All rank lines come before all thread lines;
   * the order within each group follows the hash maps and is unspecified.
   *
   * @param tabs number of tab characters that start each line
   * @return the text
   */
  std::string to_string(uint8_t tabs = 0) const;
};

/**
 * @brief Owns the timer registries of the local rank and of every thread.
 *
 * The rank registry is for code that runs once per rank, on one thread at a
 * time (for example on the master thread of a parallel region); the thread
 * registries are for code that every thread runs. Each thread uses only its
 * own registry, so no timer needs a lock.
 */
class TimerManager {
public:
  /** Creates a manager without registries; `initialize` creates them. */
  TimerManager() noexcept = default;

  /** @cond */
  // Owns its registries, which are never copied
  TimerManager(const TimerManager &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  TimerManager(TimerManager &&) noexcept = default;

  /** Destroys the manager and its registries. */
  ~TimerManager() noexcept = default;

  /** @cond */
  // See the copy constructor
  TimerManager &operator=(const TimerManager &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  TimerManager &operator=(TimerManager &&) noexcept = default;

  /**
   * @brief Creates empty registries, dropping the earlier ones.
   *
   * The thread registries are cloned by an OpenMP region over the current
   * maximum thread count (`TAArray::clone`).
   *
   * @pre Not called inside a parallel region (see `TAArray::clone`).
   */
  void initialize();

  /**
   * @brief Tells whether `initialize` created the registries.
   *
   * @return true if the rank registry and the thread registries exist
   */
  bool is_initialized() const;

  /**
   * @brief Registry of the local rank.
   *
   * @return the rank registry
   * @pre the manager is initialized
   */
  TimerRegister *get_rank_registry() const;

  /**
   * @brief Registry of the calling thread.
   *
   * @return the registry of the thread that calls it
   * @pre the manager is initialized and the caller is not in a region with
   * more threads than at initialization
   */
  TimerRegister *get_thread_registry() const;

  /**
   * @brief Gathers the times of the rank and of all threads.
   *
   * Each thread time vector holds one entry per thread of the maximum thread
   * count; a thread that did not use a name contributes 0. It reads the
   * registries serially, so it must not run while threads still time. The
   * thread count must be unchanged since `initialize`.
   *
   * @return the recorded times, empty if the manager is not initialized
   */
  RecordedTimes get_times() const;

protected:
  /** Registry of the local rank */
  std::unique_ptr<TimerRegister> rank_registry_;
  /** One registry per thread */
  TAArray<TimerRegister> thread_registers_;
};

inline void TimerManager::initialize() {
  rank_registry_ = std::make_unique<TimerRegister>();
  thread_registers_.clone(TimerRegister());
}

inline bool TimerManager::is_initialized() const {
  return rank_registry_ && thread_registers_.is_initialized();
}

inline TimerRegister *TimerManager::get_rank_registry() const {
  assert(rank_registry_);
  return rank_registry_.get();
}

inline TimerRegister *TimerManager::get_thread_registry() const {
  return thread_registers_.get_thread_item(get_thread_num());
}
} // namespace sapi

#endif
