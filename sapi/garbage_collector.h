/*
 *  garbage_collector.h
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

#ifndef GARBAGE_COLLECTOR_H
#define GARBAGE_COLLECTOR_H

/**
 * @file garbage_collector.h
 * @brief Type-erased owner of heap objects that the C API hands out.
 *
 * The C API returns raw pointers into data of different types. The collector
 * `GC` keeps that data alive, whatever its type, and frees all of it at once
 * on request. `CAPI` holds two collectors with different lifetimes: see the
 * group `capi` in `c_api.h`.
 *
 * @ingroup runtime
 */

#include <forward_list>
#include <memory>
#include <utility>

namespace sapi {
/**
 * @brief Owns objects of any type until `free_gc` destroys them all.
 *
 * Objects are created in or moved into the collector, which becomes their
 * owner; the callers keep only raw pointers, valid until `free_gc` or the
 * collector's destruction. A collected pointer is never freed individually.
 * The collector is not synchronized.
 */
class GC {
public:
  /** Creates a collector that owns nothing. */
  GC() noexcept = default;
  /** @cond */
  // Owns the collected objects: moved, never copied
  GC(const GC &) = delete;
  /** @endcond */
  /** Move constructor; takes the owned objects, which keep their addresses. */
  GC(GC &&) noexcept = default;
  /** Destroys every collected object. */
  ~GC() noexcept = default;
  /** @cond */
  // See the copy constructor
  GC &operator=(const GC &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment; destroys the owned objects, then takes the other's.
   *
   * @return this object
   */
  GC &operator=(GC &&) noexcept = default;

  /**
   * @brief Creates a value-initialized object owned by the collector.
   *
   * @tparam T object type
   * @return pointer to the new object, valid until `free_gc`
   */
  template <typename T> T *make_collected();

  /**
   * @brief Creates a value-initialized array owned by the collector.
   *
   * @tparam T element type
   * @param size number of elements
   * @return pointer to the first element, valid until `free_gc`; null and
   * nothing collected if `size` is 0
   */
  template <typename T> T *make_collected(const std::size_t size);

  /**
   * @brief Takes ownership of an existing object.
   *
   * @tparam T object type; for an array, the unique pointer's `T[]` form
   * @param ptr the pointer to take over, left empty
   */
  template <typename T> void collect(std::unique_ptr<T> &&ptr);

  /** @brief Destroys every collected object; pointers handed out become
   * invalid. */
  void free_gc();

protected:
  /** Type-erased base that destroys the owned object through its virtual
   * destructor. */
  struct PtrConcept {
    /** Creates the empty base. */
    PtrConcept() noexcept = default;
    /** @cond */
    // Polymorphic base: a copy or move would slice
    PtrConcept(const PtrConcept &) = delete;
    PtrConcept(PtrConcept &&) = delete;
    /** @endcond */
    /** Destroys the owned object of the derived holder. */
    virtual ~PtrConcept() noexcept = default;
    /** @cond */
    // See the constructors
    PtrConcept &operator=(const PtrConcept &) = delete;
    PtrConcept &operator=(PtrConcept &&) = delete;
    /** @endcond */
  };

  /** Holder of a `std::unique_ptr<T>` behind the `PtrConcept` interface. */
  template <typename T> class PtrModel final : public PtrConcept {
  public:
    /** @cond */
    // Owns one object through a const pointer: it has no valid empty or
    // moved-from state and cannot be copied or moved
    PtrModel() = delete;
    PtrModel(const PtrModel &) = delete;
    PtrModel(PtrModel &&) = delete;
    /** @endcond */
    /**
     * @brief Takes over the pointer.
     *
     * @param ptr the object to own; left empty
     */
    PtrModel(std::unique_ptr<T> &&ptr) noexcept : ptr_(std::move(ptr)) {}
    /** Destroys the owned object. */
    ~PtrModel() noexcept = default;
    /** @cond */
    // See the constructors
    PtrModel &operator=(const PtrModel &) = delete;
    PtrModel &operator=(PtrModel &&) = delete;
    /** @endcond */

  protected:
    const std::unique_ptr<T> ptr_; /**< The owned object. */
  };

  /** Owns a `std::unique_ptr<T>` of any `T` by type erasure. */
  class AnyPtr {
  public:
    /** @cond */
    // Owns one holder through a const pointer: it has no valid empty or
    // moved-from state and cannot be copied or moved
    AnyPtr() = delete;
    AnyPtr(const AnyPtr &) = delete;
    AnyPtr(AnyPtr &&) = delete;
    /** @endcond */
    /**
     * @brief Wraps the pointer in a `PtrModel<T>`.
     *
     * @tparam T type of the owned object
     * @param ptr the object to own; left empty
     */
    template <typename T>
    AnyPtr(std::unique_ptr<T> &&ptr)
        : internal_ptr_(std::make_unique<PtrModel<T>>(std::move(ptr))) {}
    /** Destroys the owned holder and its object. */
    ~AnyPtr() noexcept = default;
    /** @cond */
    // See the constructors
    AnyPtr &operator=(const AnyPtr &) = delete;
    AnyPtr &operator=(AnyPtr &&) = delete;
    /** @endcond */

  protected:
    const std::unique_ptr<PtrConcept> internal_ptr_; /**< The type-erased
                                                        holder. */
  };

  std::forward_list<AnyPtr> gc_fl_; /**< Owned objects, newest first */
};

template <typename T> inline T *GC::make_collected() {
  auto u_ptr = std::make_unique<T>();
  auto ptr = u_ptr.get();
  gc_fl_.emplace_front(std::move(u_ptr));
  return ptr;
}

template <typename T> inline T *GC::make_collected(const std::size_t size) {
  if (size < 1)
    return static_cast<T *>(nullptr);

  auto u_ptr = std::make_unique<T[]>(size);
  auto ptr = u_ptr.get();
  gc_fl_.emplace_front(std::move(u_ptr));
  return ptr;
}

template <typename T> inline void GC::collect(std::unique_ptr<T> &&ptr) {
  gc_fl_.emplace_front(std::move(ptr));
}

inline void GC::free_gc() { gc_fl_.clear(); }
} // namespace sapi

#endif
