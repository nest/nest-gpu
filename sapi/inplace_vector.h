/*
 *  inplace_vector.h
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

#ifndef INPLACE_VECTOR_H
#define INPLACE_VECTOR_H

/**
 * @file inplace_vector.h
 * @brief Fixed-capacity vector stored inline, for small trivially copyable
 * elements.
 *
 * Holds `InplaceVector`, the container behind the tile vertex and helper
 * types and the mask helper types (`TileVertices`, `TileHelperVectors`,
 * `TileHelperScalars`, `MaskHelperVectors`, `MaskHelperScalars` in
 * `sapi_forward_declarations.h`). It has no dependency on the rest of SAPI.
 *
 * @ingroup geometry
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace sapi {
/**
 * @brief Vector with a fixed capacity `N`, stored inline (no heap
 * allocation).
 *
 * It is the subset of C++26 `std::inplace_vector` that SAPI uses, for small
 * trivially copyable elements (tile vertices and helpers). The slots past
 * `size()` are never read: they hold whatever the element's default
 * construction leaves (indeterminate for `space_t`, zero for the coordinate
 * types, whose members have initializers). Copies (moves too, since the
 * elements are trivially copyable) and swaps touch only the used elements,
 * never an indeterminate slot. Exceeding the capacity is a programming error,
 * checked by `assert` (the capacities are set per tile shape); indexing is not
 * checked. The size is stored in a `uint8_t`, so the capacity is at most 255.
 *
 * The copy and move operations are written by hand (through `assign`): a new
 * member must be added to all four.
 *
 * @tparam T element type, trivially copyable
 * @tparam N capacity, from 1 to 255
 * @ingroup geometry
 */
template <typename T, std::size_t N> class InplaceVector {
  static_assert(std::is_trivially_copyable_v<T>);
  static_assert(0 < N && N <= UINT8_MAX);

public:
  using value_type = T;              /**< Element type. */
  using size_type = std::size_t;     /**< Type of sizes and indexes. */
  using reference = T &;             /**< Reference to an element. */
  using const_reference = const T &; /**< Const reference to an element. */
  using iterator = T *;              /**< Iterator: a pointer. */
  using const_iterator = const T *;  /**< Const iterator: a pointer. */
  /** Reverse iterator. */
  using reverse_iterator = std::reverse_iterator<iterator>;
  /** Const reverse iterator. */
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  /** Creates an empty vector. */
  constexpr InplaceVector() noexcept = default;

  /**
   * @brief Copy constructor; copies only the used elements.
   *
   * @param other vector to copy
   */
  constexpr InplaceVector(const InplaceVector &other) noexcept {
    assign(other.data(), other.size());
  }

  /**
   * @brief Move constructor; copies only the used elements (the elements are
   * trivially copyable, so a move is a copy).
   *
   * @param other vector to take the elements from, left unchanged
   */
  constexpr InplaceVector(InplaceVector &&other) noexcept {
    assign(other.data(), other.size());
  }

  /** Destroys the vector. */
  constexpr ~InplaceVector() noexcept = default;

  /**
   * @brief Copy assignment; copies only the used elements, and nothing for a
   * self-assignment.
   *
   * @param other vector to copy
   * @return this vector
   */
  constexpr InplaceVector &operator=(const InplaceVector &other) noexcept {
    assign(other.data(), other.size());
    return *this;
  }

  /**
   * @brief Move assignment; copies only the used elements, and nothing for a
   * self-assignment.
   *
   * @param other vector to take the elements from, left unchanged
   * @return this vector
   */
  constexpr InplaceVector &operator=(InplaceVector &&other) noexcept {
    assign(other.data(), other.size());
    return *this;
  }

  /**
   * @brief Creates a vector holding the given values.
   *
   * @param values initial elements
   * @pre `values.size() <= N` (asserted)
   */
  constexpr InplaceVector(const std::initializer_list<T> values) noexcept {
    assign(values.begin(), values.size());
  }

  /**
   * @brief Replaces the contents with the given values.
   *
   * @param values new elements
   * @return this vector
   * @pre `values.size() <= N` (asserted)
   */
  constexpr InplaceVector &
  operator=(const std::initializer_list<T> values) noexcept {
    return *this = InplaceVector(values);
  }

  /** @return the capacity `N` */
  static constexpr size_type capacity() noexcept { return N; }
  /** @return the number of elements */
  constexpr size_type size() const noexcept { return size_; }
  /** @return true if the vector holds no elements */
  constexpr bool empty() const noexcept { return size_ == 0; }

  /** @return pointer to the first slot of the storage */
  constexpr T *data() noexcept { return data_.data(); }
  /** @return const pointer to the first slot of the storage */
  constexpr const T *data() const noexcept { return data_.data(); }

  /** @return iterator to the first element */
  constexpr iterator begin() noexcept { return data(); }
  /** @return iterator past the last element */
  constexpr iterator end() noexcept { return data() + size_; }
  /** @return const iterator to the first element */
  constexpr const_iterator begin() const noexcept { return data(); }
  /** @return const iterator past the last element */
  constexpr const_iterator end() const noexcept { return data() + size_; }
  /** @return const iterator to the first element */
  constexpr const_iterator cbegin() const noexcept { return begin(); }
  /** @return const iterator past the last element */
  constexpr const_iterator cend() const noexcept { return end(); }
  /** @return reverse iterator to the last element */
  constexpr reverse_iterator rbegin() noexcept {
    return reverse_iterator(end());
  }
  /** @return reverse iterator before the first element */
  constexpr reverse_iterator rend() noexcept {
    return reverse_iterator(begin());
  }
  /** @return const reverse iterator to the last element */
  constexpr const_reverse_iterator rbegin() const noexcept {
    return const_reverse_iterator(end());
  }
  /** @return const reverse iterator before the first element */
  constexpr const_reverse_iterator rend() const noexcept {
    return const_reverse_iterator(begin());
  }

  /**
   * @brief Unchecked element access, like `std::vector`'s.
   *
   * Callers check the size once (e.g. that the helper vectors hold a cell's
   * edges) rather than on every access, which the per-pair node tests would
   * pay for.
   *
   * @param i index of the element
   * @return reference to the element
   * @pre `i < size()`, not checked
   */
  constexpr T &operator[](const size_type i) noexcept { return data_[i]; }
  /** @copydoc operator[](const size_type) */
  constexpr const T &operator[](const size_type i) const noexcept {
    return data_[i];
  }

  /**
   * @brief Checked element access.
   *
   * @param i index of the element
   * @return reference to the element
   * @throws std::out_of_range if `size() <= i`
   */
  constexpr T &at(const size_type i) {
    if (size_ <= i)
      throw std::out_of_range("InplaceVector::at");
    return data_[i];
  }
  /** @copydoc at(const size_type) */
  constexpr const T &at(const size_type i) const {
    if (size_ <= i)
      throw std::out_of_range("InplaceVector::at");
    return data_[i];
  }

  /** @return reference to the first element; the vector must not be empty */
  constexpr T &front() noexcept { return (*this)[0]; }
  /** @return const reference to the first element; must not be empty */
  constexpr const T &front() const noexcept { return (*this)[0]; }
  /** @return reference to the last element; the vector must not be empty */
  constexpr T &back() noexcept { return (*this)[size_ - 1]; }
  /** @return const reference to the last element; must not be empty */
  constexpr const T &back() const noexcept { return (*this)[size_ - 1]; }

  /**
   * @brief Appends an element constructed from the arguments, as `T{args...}`.
   *
   * @tparam Args argument types
   * @param args arguments forwarded to the brace initialization of `T`
   * @return reference to the new element
   * @pre `size() < N` (asserted)
   */
  template <typename... Args> constexpr T &emplace_back(Args &&...args) {
    assert(size_ < N);
    data_[size_] = T{std::forward<Args>(args)...};
    return data_[size_++];
  }

  /**
   * @brief Appends a copy of an element.
   *
   * @param value element to append
   * @pre `size() < N` (asserted)
   */
  constexpr void push_back(const T &value) { emplace_back(value); }

  /**
   * @brief Changes the size; new elements are value-initialized.
   *
   * @param count new size
   * @pre `count <= N` (asserted)
   */
  constexpr void resize(const size_type count) noexcept {
    assert(count <= N);
    if (size_ < count)
      std::fill(data_.begin() + size_, data_.begin() + count, T{});
    size_ = static_cast<uint8_t>(count);
  }

  /**
   * @brief Checks that the capacity suffices; the storage is fixed, so nothing
   * else happens.
   *
   * @param count requested capacity
   * @pre `count <= N` (asserted)
   */
  constexpr void reserve([[maybe_unused]] const size_type count) noexcept {
    assert(count <= N);
  }

  /** Removes all elements. */
  constexpr void clear() noexcept { size_ = 0; }

  /**
   * @brief Exchanges the contents with another vector, touching only the used
   * elements.
   *
   * @param[in,out] other vector to exchange with
   */
  constexpr void swap(InplaceVector &other) noexcept {
    const InplaceVector tmp(other);
    other = *this;
    *this = tmp;
  }

  /**
   * @brief Tests two vectors for equality of their used elements.
   *
   * @param a first vector
   * @param b second vector
   * @return true if both have the same size and equal elements
   */
  friend constexpr bool operator==(const InplaceVector &a,
                                   const InplaceVector &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
  }

protected:
  /**
   * @brief Copies `count` values into the first slots and sets the size.
   *
   * A self-assignment (or a self-swap) copies nothing, since `std::copy` may
   * not copy onto its source.
   *
   * @param values first value to copy
   * @param count number of values
   * @pre `count <= N` (asserted)
   */
  constexpr void assign(const T *const values, const size_type count) noexcept {
    assert(count <= N);
    if (values != data_.data())
      std::copy(values, values + count, data_.begin());
    size_ = static_cast<uint8_t>(count);
  }

  std::array<T, N> data_; /**< Storage; slots past `size_` are unused. */
  uint8_t size_ = 0;      /**< Number of used slots. */
};
} // namespace sapi

#endif
