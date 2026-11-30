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
// A vector with a fixed capacity N, stored inline (no heap allocation): the
// subset of C++26 std::inplace_vector that SAPI uses, for small trivially
// copyable elements (tile vertices and helpers). The slots past size() are
// never read: they hold whatever the element's default construction leaves
// (indeterminate for space_t, zero for the coordinate types, whose members
// have initializers). Copies (moves too: the elements are trivially copyable)
// and swaps touch only the used elements, never an indeterminate slot.
// Exceeding the capacity is a programming error, checked by assert (the
// capacities are set per tile shape); indexing is not checked.
template <typename T, std::size_t N> class InplaceVector {
  static_assert(std::is_trivially_copyable_v<T>);
  static_assert(0 < N && N <= UINT8_MAX);

public:
  using value_type = T;
  using size_type = std::size_t;
  using reference = T &;
  using const_reference = const T &;
  using iterator = T *;
  using const_iterator = const T *;
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  constexpr InplaceVector() noexcept = default;

  constexpr InplaceVector(const InplaceVector &other) noexcept {
    assign(other.data(), other.size());
  }

  constexpr InplaceVector &operator=(const InplaceVector &other) noexcept {
    assign(other.data(), other.size());
    return *this;
  }

  constexpr InplaceVector(const std::initializer_list<T> values) noexcept {
    assign(values.begin(), values.size());
  }

  constexpr InplaceVector &
  operator=(const std::initializer_list<T> values) noexcept {
    return *this = InplaceVector(values);
  }

  static constexpr size_type capacity() noexcept { return N; }
  constexpr size_type size() const noexcept { return size_; }
  constexpr bool empty() const noexcept { return size_ == 0; }

  constexpr T *data() noexcept { return data_.data(); }
  constexpr const T *data() const noexcept { return data_.data(); }

  constexpr iterator begin() noexcept { return data(); }
  constexpr iterator end() noexcept { return data() + size_; }
  constexpr const_iterator begin() const noexcept { return data(); }
  constexpr const_iterator end() const noexcept { return data() + size_; }
  constexpr const_iterator cbegin() const noexcept { return begin(); }
  constexpr const_iterator cend() const noexcept { return end(); }
  constexpr reverse_iterator rbegin() noexcept {
    return reverse_iterator(end());
  }
  constexpr reverse_iterator rend() noexcept {
    return reverse_iterator(begin());
  }
  constexpr const_reverse_iterator rbegin() const noexcept {
    return const_reverse_iterator(end());
  }
  constexpr const_reverse_iterator rend() const noexcept {
    return const_reverse_iterator(begin());
  }

  // Unchecked, like std::vector's: callers check the size once (e.g. that the
  // helper vectors hold a cell's edges) rather than on every access, which
  // the per-pair node tests would pay for
  constexpr T &operator[](const size_type i) noexcept { return data_[i]; }
  constexpr const T &operator[](const size_type i) const noexcept {
    return data_[i];
  }

  constexpr T &at(const size_type i) {
    if (size_ <= i)
      throw std::out_of_range("InplaceVector::at");
    return data_[i];
  }
  constexpr const T &at(const size_type i) const {
    if (size_ <= i)
      throw std::out_of_range("InplaceVector::at");
    return data_[i];
  }

  constexpr T &front() noexcept { return (*this)[0]; }
  constexpr const T &front() const noexcept { return (*this)[0]; }
  constexpr T &back() noexcept { return (*this)[size_ - 1]; }
  constexpr const T &back() const noexcept { return (*this)[size_ - 1]; }

  template <typename... Args> constexpr T &emplace_back(Args &&...args) {
    assert(size_ < N);
    data_[size_] = T{std::forward<Args>(args)...};
    return data_[size_++];
  }

  constexpr void push_back(const T &value) { emplace_back(value); }

  // New elements are value-initialized
  constexpr void resize(const size_type count) noexcept {
    assert(count <= N);
    if (size_ < count)
      std::fill(data_.begin() + size_, data_.begin() + count, T{});
    size_ = static_cast<uint8_t>(count);
  }

  // The storage is fixed: only checks that the capacity suffices
  constexpr void reserve([[maybe_unused]] const size_type count) noexcept {
    assert(count <= N);
  }

  constexpr void clear() noexcept { size_ = 0; }

  constexpr void swap(InplaceVector &other) noexcept {
    const InplaceVector tmp(other);
    other = *this;
    *this = tmp;
  }

  friend constexpr bool operator==(const InplaceVector &a,
                                   const InplaceVector &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
  }

private:
  // Copies count values into the first slots; a self-assignment (or a
  // self-swap) copies nothing, since std::copy may not copy onto its source
  constexpr void assign(const T *const values, const size_type count) noexcept {
    assert(count <= N);
    if (values != data_.data())
      std::copy(values, values + count, data_.begin());
    size_ = static_cast<uint8_t>(count);
  }

  std::array<T, N> data_;
  uint8_t size_ = 0;
};
} // namespace sapi

#endif
