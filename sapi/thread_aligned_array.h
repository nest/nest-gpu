/*
 *  thread_aligned_array.h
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

#ifndef THREAD_ALIGNED_ARRAY_H
#define THREAD_ALIGNED_ARRAY_H

/**
 * @file thread_aligned_array.h
 * @brief Array with one separately allocated item per OpenMP thread.
 *
 * Threads that write to items placed next to each other in memory slow each
 * other down by false sharing. `TAArray` reduces it by giving every thread its
 * own heap allocation, made by that thread; the allocator, not `TAArray`,
 * decides the placement, since no alignment is requested. The array has one
 * slot per thread because `init_omp` (`vp_interface.h`) disables dynamic
 * teams with `omp_set_dynamic(false)`, so every region gets the maximum thread
 * count. The thread count must stay fixed while items exist.
 *
 * @ingroup runtime
 */

#include <cassert>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
// Forward definition to link with vp_interface
vp_t get_thread_num();
vp_t get_max_omp_threads();

/**
 * @brief One item of type `T` per OpenMP thread, each in its own allocation.
 *
 * Each item is a separate `std::make_unique` allocation (`clone`); see the
 * file description for the placement and the thread-count requirement.
 *
 * @tparam T item type, copy-constructible
 */
template <typename T>
  requires std::is_copy_constructible_v<T>
class TAArray {
public:
  /** Creates an array without slots. */
  TAArray() noexcept = default;

  /** @cond */
  // The items are owned by unique pointers; a copy of the array would have to
  // clone them on every thread (`clone`)
  TAArray(const TAArray &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  TAArray(TAArray &&) noexcept = default;

  /** Destroys the array and its items. */
  ~TAArray() noexcept = default;

  /** @cond */
  // See the copy constructor
  TAArray &operator=(const TAArray &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  TAArray &operator=(TAArray &&) noexcept = default;

  /**
   * @brief Tells whether the items were cloned.
   *
   * @return true after `clone`, false after `clear` or before any call
   */
  bool is_initialized() const;

  /** @brief Drops all items and returns to the uninitialized state. */
  void clear();

  /**
   * @brief Sizes the array to one empty slot per thread.
   *
   * Does nothing if the array is already prepared with the current maximum
   * thread count and not cloned. Otherwise it drops existing items and
   * allocates the empty slots.
   *
   * @pre the maximum thread count is positive
   */
  void prepare();

  /**
   * @brief Fills every slot with a copy of an item.
   *
   * Calls `prepare`, then opens an OpenMP region in which each thread copies
   * the item into its own slot (`std::make_unique<T>(item)`), so the item's
   * memory is allocated by the thread that uses it. The copy constructor
   * must be safe to call concurrently.
   *
   * An array that is already cloned drops its items first and is cloned
   * again.
   *
   * @param item the model item
   * @pre Not called inside a parallel region: a nested region may run with
   * one thread and leave the other slots empty.
   */
  void clone(const T &item);

  /**
   * @brief Item of a thread.
   *
   * @param tid thread number, at least 0 and below the maximum thread count
   * @return the item of thread `tid`; null if the slot is not filled
   * @pre the array is prepared (`prepare` or `clone` ran)
   */
  T *get_thread_item(const vp_t tid) const;

  /**
   * @brief Item of the calling thread.
   *
   * @return the item of the thread that calls it
   * @see get_thread_item
   */
  const T *get_local_thread_item() const;

protected:
  bool cloned_ = false;                      /**< Slots are filled by `clone` */
  bool prepared_ = false;                    /**< Slots exist, filled or not */
  std::vector<std::unique_ptr<T>> item_vec_; /**< Slot of each thread */
};

template <typename T>
  requires std::is_copy_constructible_v<T>
inline void TAArray<T>::clear() {
  item_vec_.clear();
  cloned_ = false;
  prepared_ = false;
}

template <typename T>
  requires std::is_copy_constructible_v<T>
inline bool TAArray<T>::is_initialized() const {
  assert(cloned_ <= prepared_);
  return cloned_;
}

template <typename T>
  requires std::is_copy_constructible_v<T>
inline void TAArray<T>::prepare() {
  if (!prepared_ || cloned_ ||
      !std::cmp_equal(item_vec_.size(), get_max_omp_threads())) {
    item_vec_.clear();
    assert(0 < get_max_omp_threads());
    item_vec_.resize(static_cast<std::size_t>(get_max_omp_threads()));
    prepared_ = true;
    cloned_ = false;
  }
}

template <typename T>
  requires std::is_copy_constructible_v<T>
inline void TAArray<T>::clone(const T &item) {
  prepare();
  assert(!cloned_ && prepared_);

  // prepare() sized item_vec_ to the maximum thread count
#pragma omp parallel default(none) shared(item_vec_, item)
  item_vec_[static_cast<std::size_t>(get_thread_num())] =
      std::make_unique<T>(item);

  cloned_ = true;
}

template <typename T>
  requires std::is_copy_constructible_v<T>
inline T *TAArray<T>::get_thread_item(const vp_t tid) const {
  // The thread count stays fixed once items are cloned
  assert(0 <= tid && std::cmp_less(tid, item_vec_.size()));
  return item_vec_[static_cast<std::size_t>(tid)].get();
}

template <typename T>
  requires std::is_copy_constructible_v<T>
inline const T *TAArray<T>::get_local_thread_item() const {
  return get_thread_item(get_thread_num());
}
} // namespace sapi

#endif
