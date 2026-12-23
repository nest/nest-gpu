/*
 *  coordinates.h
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

#ifndef COORDINATES_H
#define COORDINATES_H

/**
 * @defgroup geometry Geometry primitives
 * Coordinate types, the `Coordinate` concept, numeric helpers and the convex
 * geometry primitives (projections, GJK building blocks, rotations) shared by
 * 2D and 3D.
 */

/**
 * @file coordinates.h
 *
 * Coordinate types and convex geometry primitives shared by 2D and 3D.
 *
 * Holds the point and vector types `Coord2D` and `Coord3D` (the two models of
 * the `Coordinate` concept, which is defined in `sapi_forward_declarations.h`
 * and static-asserted here), the iterator concepts of their `*_vec` members,
 * and the small value types built on them: `Simplex` (vertices of a GJK
 * simplex), `Displacement` and `CircumscribedRadius` (a disk or ball around
 * an origin). The geometric functions on these types are in
 * `coordinate_geometry.h`, the tolerant comparisons in `numerics.h`.
 *
 * A k-simplex is the convex hull of k + 1 affinely independent points: a
 * point, a segment, a triangle and, in 3D, a tetrahedron. A (convex)
 * polytope is the convex hull of finitely many points: a convex polygon in
 * 2D, a convex polyhedron in 3D, such as a tile. `Simplex` holds the vertices
 * of the simplices built by the GJK query, which `convex_intersection.h`
 * defines.
 *
 * This file and `coordinate_geometry.h` hold 2D and 3D implementations side by
 * side by design. Dimension-agnostic code depends on them only through the
 * `Coordinate` requirement (`CoordT`, `CoordT::D`, the generic operators and
 * helpers); only the dimension-specific layer calls a 2D- or 3D-specific
 * primitive.
 *
 * @ingroup geometry
 */

#include <array>
#include <bit>
#include <cassert>
#include <concepts>
#include <iterator>
#include <string>
#include <type_traits>

#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Input iterator that yields values convertible to `space_t`.
 *
 * Reader requirement of the `Coord*::copy_from_vec` members. The concepts of
 * this header are applied to the decayed iterator type, since the members take
 * the iterator by forwarding reference and advance it in place.
 *
 * @tparam It iterator type
 */
template <typename It>
concept SpaceReadIterator =
    std::input_iterator<It> &&
    std::convertible_to<std::iter_reference_t<It>, space_t>;

/**
 * @brief Output iterator that accepts `space_t` values.
 *
 * Writer requirement of the `Coord*::copy_to_vec` members: it must allow
 * assignment through it, which rules out const iterators.
 *
 * @tparam It iterator type
 */
template <typename It>
concept SpaceWriteIterator = std::output_iterator<It, space_t>;

/**
 * @brief Input iterator over trivially copyable values of the size of
 * `space_t`.
 *
 * Reader requirement of the `Coord*::bit_copy_from_vec` members: the values
 * are `std::bit_cast` to `space_t`, so the iterated type must have the same
 * size and be trivially copyable.
 *
 * @tparam It iterator type
 */
template <typename It>
concept BitReadIterator = std::input_iterator<It> &&
                          std::is_trivially_copyable_v<std::iter_value_t<It>> &&
                          sizeof(std::iter_value_t<It>) == sizeof(space_t);

/**
 * @brief Output iterator over trivially copyable values of the size of
 * `space_t`.
 *
 * Writer requirement of the `Coord*::bit_copy_to_vec` members: `space_t`
 * values are `std::bit_cast` to the iterated type, so it must have the same
 * size and be trivially copyable.
 *
 * @tparam It iterator type
 */
template <typename It>
concept BitWriteIterator =
    std::output_iterator<It, std::iter_value_t<It>> &&
    std::is_trivially_copyable_v<std::iter_value_t<It>> &&
    sizeof(std::iter_value_t<It>) == sizeof(space_t);

/**
 * @brief Point or vector in 2D space.
 *
 * Models the `Coordinate` concept. The arithmetic operators act component by
 * component; a `space_t` operand is applied to every component. Value
 * semantics, trivially copyable, default-initialized to the origin.
 */
struct Coord2D {
  constexpr static const dim_t D = 2; /**< Number of dimensions (2). */
  space_t x_ = 0.;                    /**< Coordinate along the x axis. */
  space_t y_ = 0.;                    /**< Coordinate along the y axis. */

  /**
   * @brief Component along one axis.
   *
   * For dimension-agnostic code that loops over `D` or picks an axis; inlines
   * to the member access.
   *
   * @param axis 0 (x) or 1 (y)
   * @return the component of the given axis
   * @pre `axis` is below `D`; checked only by `assert`, the release build then
   * returns 0.
   */
  constexpr space_t component(const dim_t axis) const {
    switch (axis) {
    case 0:
      return x_;
    case 1:
      return y_;
    default:
      assert(false && "Axis out of range for a 2D coordinate");
      return 0.;
    }
  }

  /**
   * @brief Component-wise sum.
   *
   * @param coord addend
   * @return the sum of the two coordinates
   */
  Coord2D operator+(const Coord2D &coord) const;

  /**
   * @brief Adds a scalar to every component.
   *
   * @param scalar value added to each component
   * @return the shifted coordinate
   */
  Coord2D operator+(const space_t scalar) const;

  /**
   * @brief Component-wise difference.
   *
   * @param coord subtrahend
   * @return `*this - coord`, component by component
   */
  Coord2D operator-(const Coord2D &coord) const;

  /**
   * @brief Subtracts a scalar from every component.
   *
   * @param scalar value subtracted from each component
   * @return the shifted coordinate
   */
  Coord2D operator-(const space_t scalar) const;

  /**
   * @brief Component-wise (Hadamard) product.
   *
   * @param coord factor
   * @return the component-wise product
   */
  Coord2D operator*(const Coord2D &coord) const;

  /**
   * @brief Scales every component.
   *
   * @param scalar factor applied to each component
   * @return the scaled coordinate
   */
  Coord2D operator*(const space_t scalar) const;

  /**
   * @brief Component-wise quotient.
   *
   * @param coord divisor; a zero component gives an infinite or NaN result
   * @return `*this / coord`, component by component
   */
  Coord2D operator/(const Coord2D &coord) const;

  /**
   * @brief Divides every component by a scalar.
   *
   * @param scalar divisor; zero gives infinite or NaN components
   * @return the scaled coordinate
   */
  Coord2D operator/(const space_t scalar) const;

  /**
   * @brief Tolerant equality.
   *
   * Compares each component with `almost_equal` (default tolerances), so
   * coordinates that differ by rounding compare equal.
   *
   * @param coord coordinate to compare with
   * @return whether all components are almost equal
   */
  bool operator==(const Coord2D &coord) const;

  /**
   * @brief Whether the coordinate is the origin up to tolerance.
   *
   * @return whether every component is `almost_zero`
   */
  bool is_null() const;

  /**
   * @brief Negated coordinate.
   *
   * @return the coordinate with every component negated
   */
  Coord2D negative() const;

  /**
   * @brief Sum of the components.
   *
   * @return the sum of the components
   */
  space_t sum() const;

  /**
   * @brief Product of the components.
   *
   * @return the product of the components
   */
  space_t product() const;

  /**
   * @brief Text form, for messages and diagnostics.
   *
   * @return the components as `{ x: ... , y: ... }` (with `z` in 3D), formatted
   * by `std::to_string`
   */
  std::string to_string() const;

  /**
   * @brief Writes the components consecutively.
   *
   * Writes `D` values (x, y, then z in 3D) and advances the caller's iterator
   * by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `SpaceWriteIterator`
   * @param[in,out] write_it output position, advanced by `D`
   */
  template <typename ForwardIteratorT>
    requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void copy_to_vec(ForwardIteratorT &&write_it) const;

  /**
   * @brief Reads a coordinate from consecutive values.
   *
   * Reads `D` values (x, y, then z in 3D) and advances the caller's iterator
   * by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `SpaceReadIterator`
   * @param[in,out] read_it input position, advanced by `D`
   * @return the coordinate read
   */
  template <typename ForwardIteratorT>
    requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord2D copy_from_vec(ForwardIteratorT &&read_it);

  /**
   * @brief Writes the components consecutively as their bit patterns.
   *
   * Each component is `std::bit_cast` to the iterated value type, which is
   * lossless and lets the values travel in integer buffers (for example MPI
   * payloads). Advances the caller's iterator by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `BitWriteIterator`
   * @param[in,out] write_it output position, advanced by `D`
   */
  template <typename ForwardIteratorT>
    requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void bit_copy_to_vec(ForwardIteratorT &&write_it) const;

  /**
   * @brief Reads a coordinate from consecutive bit patterns.
   *
   * Each value is `std::bit_cast` to `space_t`, the inverse of
   * `bit_copy_to_vec`. Advances the caller's iterator by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `BitReadIterator`
   * @param[in,out] read_it input position, advanced by `D`
   * @return the coordinate read
   */
  template <typename ForwardIteratorT>
    requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord2D bit_copy_from_vec(ForwardIteratorT &&read_it);
};

/**
 * @brief Builds a 2D coordinate from its components.
 *
 * @param x x component
 * @param y y component
 * @return the coordinate `{x, y}`
 */
inline Coord2D construct_coord_2D(const space_t x, const space_t y) {
  return {.x_ = x, .y_ = y};
}

inline Coord2D Coord2D::operator+(const Coord2D &coord) const {
  return construct_coord_2D(x_ + coord.x_, y_ + coord.y_);
}

inline Coord2D Coord2D::operator+(const space_t scalar) const {
  return construct_coord_2D(x_ + scalar, y_ + scalar);
}

inline Coord2D Coord2D::operator-(const Coord2D &coord) const {
  return construct_coord_2D(x_ - coord.x_, y_ - coord.y_);
}

inline Coord2D Coord2D::operator-(const space_t scalar) const {
  return construct_coord_2D(x_ - scalar, y_ - scalar);
}

inline Coord2D Coord2D::operator*(const Coord2D &coord) const {
  return construct_coord_2D(x_ * coord.x_, y_ * coord.y_);
}

inline Coord2D Coord2D::operator*(const space_t scalar) const {
  return construct_coord_2D(x_ * scalar, y_ * scalar);
}

inline Coord2D Coord2D::operator/(const Coord2D &coord) const {
  return construct_coord_2D(x_ / coord.x_, y_ / coord.y_);
}

inline Coord2D Coord2D::operator/(const space_t scalar) const {
  return construct_coord_2D(x_ / scalar, y_ / scalar);
}

inline bool Coord2D::operator==(const Coord2D &coord) const {
  return almost_equal(x_, coord.x_) && almost_equal(y_, coord.y_);
}

inline bool Coord2D::is_null() const {
  return almost_zero(x_) && almost_zero(y_);
}

inline Coord2D Coord2D::negative() const {
  return construct_coord_2D(-x_, -y_);
}

inline space_t Coord2D::sum() const { return x_ + y_; }

inline space_t Coord2D::product() const { return x_ * y_; }

inline std::string Coord2D::to_string() const {
  return "{ x: " + std::to_string(x_) + " , y: " + std::to_string(y_) + " }";
}

template <typename ForwardIteratorT>
  requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
inline void Coord2D::copy_to_vec(ForwardIteratorT &&write_it) const {
  *write_it++ = x_;
  *write_it++ = y_;
}

template <typename ForwardIteratorT>
  requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
inline Coord2D Coord2D::copy_from_vec(ForwardIteratorT &&read_it) {
  Coord2D coord;
  coord.x_ = *read_it++;
  coord.y_ = *read_it++;
  return coord;
}

template <typename ForwardIteratorT>
  requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
inline void Coord2D::bit_copy_to_vec(ForwardIteratorT &&write_it) const {
  using ValueT = std::iter_value_t<std::remove_cvref_t<ForwardIteratorT>>;
  *write_it++ = std::bit_cast<ValueT>(x_);
  *write_it++ = std::bit_cast<ValueT>(y_);
}

template <typename ForwardIteratorT>
  requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
inline Coord2D Coord2D::bit_copy_from_vec(ForwardIteratorT &&read_it) {
  Coord2D coord;
  coord.x_ = std::bit_cast<space_t>(*read_it++);
  coord.y_ = std::bit_cast<space_t>(*read_it++);
  return coord;
}

/**
 * @brief Point or vector in 3D space.
 *
 * Models the `Coordinate` concept. The arithmetic operators act component by
 * component; a `space_t` operand is applied to every component. Value
 * semantics, trivially copyable, default-initialized to the origin.
 */
struct Coord3D {
  constexpr static const dim_t D = 3; /**< Number of dimensions (3). */
  space_t x_ = 0.;                    /**< Coordinate along the x axis. */
  space_t y_ = 0.;                    /**< Coordinate along the y axis. */
  space_t z_ = 0.;                    /**< Coordinate along the z axis. */

  /**
   * @brief Component along one axis.
   *
   * For dimension-agnostic code that loops over `D` or picks an axis; inlines
   * to the member access.
   *
   * @param axis 0 (x), 1 (y) or 2 (z)
   * @return the component of the given axis
   * @pre `axis` is below `D`; checked only by `assert`, the release build then
   * returns 0.
   */
  constexpr space_t component(const dim_t axis) const {
    switch (axis) {
    case 0:
      return x_;
    case 1:
      return y_;
    case 2:
      return z_;
    default:
      assert(false && "Axis out of range for a 3D coordinate");
      return 0.;
    }
  }

  /**
   * @brief Component-wise sum.
   *
   * @param coord addend
   * @return the sum of the two coordinates
   */
  Coord3D operator+(const Coord3D &coord) const;

  /**
   * @brief Adds a scalar to every component.
   *
   * @param scalar value added to each component
   * @return the shifted coordinate
   */
  Coord3D operator+(const space_t scalar) const;

  /**
   * @brief Component-wise difference.
   *
   * @param coord subtrahend
   * @return `*this - coord`, component by component
   */
  Coord3D operator-(const Coord3D &coord) const;

  /**
   * @brief Subtracts a scalar from every component.
   *
   * @param scalar value subtracted from each component
   * @return the shifted coordinate
   */
  Coord3D operator-(const space_t scalar) const;

  /**
   * @brief Component-wise (Hadamard) product.
   *
   * @param coord factor
   * @return the component-wise product
   */
  Coord3D operator*(const Coord3D &coord) const;

  /**
   * @brief Scales every component.
   *
   * @param scalar factor applied to each component
   * @return the scaled coordinate
   */
  Coord3D operator*(const space_t scalar) const;

  /**
   * @brief Component-wise quotient.
   *
   * @param coord divisor; a zero component gives an infinite or NaN result
   * @return `*this / coord`, component by component
   */
  Coord3D operator/(const Coord3D &coord) const;

  /**
   * @brief Divides every component by a scalar.
   *
   * @param scalar divisor; zero gives infinite or NaN components
   * @return the scaled coordinate
   */
  Coord3D operator/(const space_t scalar) const;

  /**
   * @brief Tolerant equality.
   *
   * Compares each component with `almost_equal` (default tolerances), so
   * coordinates that differ by rounding compare equal.
   *
   * @param coord coordinate to compare with
   * @return whether all components are almost equal
   */
  bool operator==(const Coord3D &coord) const;

  /**
   * @brief Whether the coordinate is the origin up to tolerance.
   *
   * @return whether every component is `almost_zero`
   */
  bool is_null() const;

  /**
   * @brief Negated coordinate.
   *
   * @return the coordinate with every component negated
   */
  Coord3D negative() const;

  /**
   * @brief Sum of the components.
   *
   * @return the sum of the components
   */
  space_t sum() const;

  /**
   * @brief Product of the components.
   *
   * @return the product of the components
   */
  space_t product() const;

  /**
   * @brief Text form, for messages and diagnostics.
   *
   * @return the components as `{ x: ... , y: ... }` (with `z` in 3D), formatted
   * by `std::to_string`
   */
  std::string to_string() const;

  /**
   * @brief Writes the components consecutively.
   *
   * Writes `D` values (x, y, then z in 3D) and advances the caller's iterator
   * by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `SpaceWriteIterator`
   * @param[in,out] write_it output position, advanced by `D`
   */
  template <typename ForwardIteratorT>
    requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void copy_to_vec(ForwardIteratorT &&write_it) const;

  /**
   * @brief Reads a coordinate from consecutive values.
   *
   * Reads `D` values (x, y, then z in 3D) and advances the caller's iterator
   * by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `SpaceReadIterator`
   * @param[in,out] read_it input position, advanced by `D`
   * @return the coordinate read
   */
  template <typename ForwardIteratorT>
    requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord3D copy_from_vec(ForwardIteratorT &&read_it);

  /**
   * @brief Writes the components consecutively as their bit patterns.
   *
   * Each component is `std::bit_cast` to the iterated value type, which is
   * lossless and lets the values travel in integer buffers (for example MPI
   * payloads). Advances the caller's iterator by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `BitWriteIterator`
   * @param[in,out] write_it output position, advanced by `D`
   */
  template <typename ForwardIteratorT>
    requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void bit_copy_to_vec(ForwardIteratorT &&write_it) const;

  /**
   * @brief Reads a coordinate from consecutive bit patterns.
   *
   * Each value is `std::bit_cast` to `space_t`, the inverse of
   * `bit_copy_to_vec`. Advances the caller's iterator by `D`.
   *
   * @tparam ForwardIteratorT iterator type, satisfies `BitReadIterator`
   * @param[in,out] read_it input position, advanced by `D`
   * @return the coordinate read
   */
  template <typename ForwardIteratorT>
    requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord3D bit_copy_from_vec(ForwardIteratorT &&read_it);
};

/**
 * @brief Builds a 3D coordinate from its components.
 *
 * @param x x component
 * @param y y component
 * @param z z component
 * @return the coordinate `{x, y, z}`
 */
inline Coord3D construct_coord_3D(const space_t x, const space_t y,
                                  const space_t z) {
  return {.x_ = x, .y_ = y, .z_ = z};
}

inline Coord3D Coord3D::operator+(const Coord3D &coord) const {
  return construct_coord_3D(x_ + coord.x_, y_ + coord.y_, z_ + coord.z_);
}

inline Coord3D Coord3D::operator+(const space_t scalar) const {
  return construct_coord_3D(x_ + scalar, y_ + scalar, z_ + scalar);
}

inline Coord3D Coord3D::operator-(const Coord3D &coord) const {
  return construct_coord_3D(x_ - coord.x_, y_ - coord.y_, z_ - coord.z_);
}

inline Coord3D Coord3D::operator-(const space_t scalar) const {
  return construct_coord_3D(x_ - scalar, y_ - scalar, z_ - scalar);
}

inline Coord3D Coord3D::operator*(const Coord3D &coord) const {
  return construct_coord_3D(x_ * coord.x_, y_ * coord.y_, z_ * coord.z_);
}

inline Coord3D Coord3D::operator*(const space_t scalar) const {
  return construct_coord_3D(x_ * scalar, y_ * scalar, z_ * scalar);
}

inline Coord3D Coord3D::operator/(const Coord3D &coord) const {
  return construct_coord_3D(x_ / coord.x_, y_ / coord.y_, z_ / coord.z_);
}

inline Coord3D Coord3D::operator/(const space_t scalar) const {
  return construct_coord_3D(x_ / scalar, y_ / scalar, z_ / scalar);
}

inline bool Coord3D::operator==(const Coord3D &coord) const {
  return almost_equal(x_, coord.x_) && almost_equal(y_, coord.y_) &&
         almost_equal(z_, coord.z_);
}

inline bool Coord3D::is_null() const {
  return almost_zero(x_) && almost_zero(y_) && almost_zero(z_);
}

inline Coord3D Coord3D::negative() const {
  return construct_coord_3D(-x_, -y_, -z_);
}

inline space_t Coord3D::sum() const { return x_ + y_ + z_; }

inline space_t Coord3D::product() const { return x_ * y_ * z_; }

inline std::string Coord3D::to_string() const {
  return "{ x: " + std::to_string(x_) + " , y: " + std::to_string(y_) +
         " , z: " + std::to_string(z_) + " }";
}

template <typename ForwardIteratorT>
  requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
inline void Coord3D::copy_to_vec(ForwardIteratorT &&write_it) const {
  *write_it++ = x_;
  *write_it++ = y_;
  *write_it++ = z_;
}

template <typename ForwardIteratorT>
  requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
inline Coord3D Coord3D::copy_from_vec(ForwardIteratorT &&read_it) {
  Coord3D coord;
  coord.x_ = *read_it++;
  coord.y_ = *read_it++;
  coord.z_ = *read_it++;
  return coord;
}

template <typename ForwardIteratorT>
  requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
inline void Coord3D::bit_copy_to_vec(ForwardIteratorT &&write_it) const {
  using ValueT = std::iter_value_t<std::remove_cvref_t<ForwardIteratorT>>;
  *write_it++ = std::bit_cast<ValueT>(x_);
  *write_it++ = std::bit_cast<ValueT>(y_);
  *write_it++ = std::bit_cast<ValueT>(z_);
}

template <typename ForwardIteratorT>
  requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
inline Coord3D Coord3D::bit_copy_from_vec(ForwardIteratorT &&read_it) {
  Coord3D coord;
  coord.x_ = std::bit_cast<space_t>(*read_it++);
  coord.y_ = std::bit_cast<space_t>(*read_it++);
  coord.z_ = std::bit_cast<space_t>(*read_it++);
  return coord;
}

static_assert(Coordinate<Coord2D> && Coordinate<Coord3D>);

/**
 * @brief Vertices of a GJK simplex.
 *
 * A point, a segment, a triangle and, in 3D, a tetrahedron (at most `D + 1`
 * points). A k-simplex is the convex hull of k + 1 affinely independent
 * points (S. Boyd, L. Vandenberghe, Convex Optimization, Cambridge University
 * Press, 2004, section 2.2.4, "Simplexes", eq. (2.7),
 * https://doi.org/10.1017/CBO9780511804441; readable, not openly licensed,
 * free copy from the authors: https://web.stanford.edu/~boyd/cvxbook/).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @see convex_sets_intersect
 */
template <Coordinate CoordT> struct Simplex {
  /** Vertices; the first `size_` are valid. */
  std::array<CoordT, CoordT::D + 1> points_{};
  dim_t size_ = 0; /**< Number of valid vertices. */

  /**
   * @brief Appends a vertex.
   *
   * @param point vertex to append
   * @pre The simplex holds fewer than `D + 1` vertices; checked by `assert`.
   */
  void push(const CoordT &point) {
    assert(size_ < points_.size());
    points_[size_++] = point;
  }

  /**
   * @brief Replaces all vertices.
   *
   * The arguments may alias the current vertices: they are copied before the
   * assignment.
   *
   * @tparam Points coordinate types, all `CoordT`
   * @param points the new vertices, at most `D + 1`
   */
  template <std::same_as<CoordT>... Points>
  void assign(const Points &...points) {
    points_ = {points...};
    size_ = sizeof...(points);
  }
};

/**
 * @brief Displacement vector with its squared length.
 *
 * Stores the squared length next to the vector so that range tests compare
 * squared distances without taking a square root.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 */
template <Coordinate CoordT> struct Displacement {
  space_t distance2_ = 0.; /**< Squared length of `displacement_`. */
  CoordT displacement_;    /**< The displacement vector. */

  /**
   * @brief Length of the displacement.
   *
   * @return the square root of `distance2_`
   */
  space_t get_distance() const;

  /**
   * @brief Equality of the displacement vectors.
   *
   * Compares only `displacement_` (tolerantly); `distance2_` follows from it.
   *
   * @param d displacement to compare with
   * @return whether the vectors are almost equal
   */
  bool operator==(const Displacement &) const;
};

template <Coordinate CoordT>
inline space_t Displacement<CoordT>::get_distance() const {
  return std::sqrt(distance2_);
}

template <Coordinate CoordT>
inline bool
Displacement<CoordT>::operator==(const Displacement<CoordT> &d) const {
  return displacement_ == d.displacement_;
}

/**
 * @brief Result of a range test: the verdict and the displacement computed.
 *
 * `first` is the verdict and `second` the displacement the test computed, so a
 * caller that needs the displacement does not recompute it.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 */
template <Coordinate CoordT>
using OptDisp = std::pair<bool, Displacement<CoordT>>;

/**
 * @brief Disk (2D) or ball (3D) around an origin that covers a shape.
 *
 * Used as the circumscribed disk of tiles and the bounding disk of masks, for
 * cheap reject and accept tests before the exact ones.
 * `radius_` is `sqrt(radius2_)`, stored because the filters add radii to
 * distances in every tile pair test. A nonzero radius is set through
 * `set_radius2` or `construct_circumscribed_radius`, which keep both.
 *
 * @note A tile's disk is computed over the tile's stored, rounded vertices
 * (`max_distance2`), never derived from a parent tile, a side length or a
 * single vertex, so each vertex passes the radius test of `coord_in_tile`: the
 * halved radius of an exact parent can fall a few ulps short of a rounded
 * vertex, and root tiles have no fallback. `radius_` is derived from the
 * stored `radius2_`, not from the geometry.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 */
template <Coordinate CoordT> struct CircumscribedRadius {
  space_t radius2_ = 0.; /**< Squared radius. */
  space_t radius_ = 0.;  /**< Radius, `sqrt(radius2_)`. */
  CoordT origin_;        /**< Center of the disk or ball. */

  /**
   * @brief Sets the squared radius and the radius derived from it.
   *
   * @param radius2 new squared radius
   */
  void set_radius2(const space_t radius2);

  /**
   * @brief Widens the radius over the rounding of a tile's stored vertices.
   *
   * Adds `TILE_DISK_REL_TOL * (|origin_| + 3 radius_)` to the radius
   * (`3 radius_` bounds the tile size `L` plus the vertex's distance from the
   * origin beyond `|origin_|`). The stored vertices are rounded with the
   * tile's distance from the origin `|B|` and its size (measured: up to
   * `1.9 u (|B| + L)` beyond the stored radius for a node on an exact vertex,
   * `u = 2^-53`). The disk test that starts `coord_in_tile` compares squared
   * distances with a relative tolerance, which does not cover that rounding
   * far from the origin: without the widening a node on an exact vertex would
   * fail it, and on the outer boundary of a grid no neighbor would take the
   * node; with it, the cell test behind the disk decides. Called once by the
   * tile constructors.
   */
  void widen_over_vertex_rounding();

  /**
   * @brief Whether a displacement from the origin lies within the radius.
   *
   * The comparison is the tolerant `leq_test` of the squared distance against
   * `radius2_`, so a point on the circle passes despite rounding.
   *
   * @param disp displacement from `origin_`
   * @return whether `disp.distance2_` is at most `radius2_` up to tolerance
   */
  bool disp_in_radius(const Displacement<CoordT> &disp) const;

  /**
   * @brief Whether a displacement lies within the radius widened by an offset.
   *
   * Overload of `disp_in_radius` that tests against `(radius_ + offset)^2`.
   *
   * @param disp displacement from `origin_`
   * @param offset widening of the radius (a negative offset shrinks it, down to
   * `offset = -radius_`; a more negative offset is squared and so widens the
   * test again)
   * @return whether `disp.distance2_` is at most `(radius_ + offset)^2` up to
   * tolerance
   */
  bool disp_in_radius(const Displacement<CoordT> &disp, space_t offset) const;

  /**
   * @brief Tests a point against the disk and returns its displacement.
   *
   * @param coord point to test
   * @return the verdict of `disp_in_radius` and the displacement `coord -
   * origin_`
   */
  OptDisp<CoordT> coord_in_radius(const CoordT &coord) const;

  /**
   * @brief Tests a point against the disk widened by an offset.
   *
   * Overload of `coord_in_radius` with the widened radius of `disp_in_radius`.
   *
   * @param coord point to test
   * @param offset widening of the radius
   * @return the verdict and the displacement `coord - origin_`
   */
  OptDisp<CoordT> coord_in_radius(const CoordT &coord, space_t offset) const;

  /**
   * @brief Whether the disks meet, with the reach widened by a margin.
   *
   * Tests the origin of the other disk against this disk widened by the other
   * radius and `margin`. The filters that call it pass `exact_filter_margin`,
   * so the test only admits false positives (which the per-node test then
   * rejects) and does not reject a pair whose shapes touch, within the
   * conditions stated in the class comment of `Mask` (`mask.h`): the tile
   * filters are one-sided prefilters and the node test defines the connections.
   *
   * @param cr the other disk
   * @param margin absolute widening of the reach
   * @return the verdict and the displacement from this origin to the other
   * origin
   */
  OptDisp<CoordT> overlapping_radi(const CircumscribedRadius &,
                                   space_t margin) const;

  /**
   * @brief Text form, for messages and diagnostics.
   *
   * @return the center and the radius as `{ center: ... , radius: ... }`
   */
  std::string to_string() const;

  /**
   * @brief Tolerant equality.
   *
   * @param cr disk to compare with
   * @return whether the origins are almost equal and the squared radii are
   * `almost_equal`
   */
  bool operator==(const CircumscribedRadius &) const;
};

/**
 * @brief Squared Euclidean norm of a vector.
 *
 * Defined here rather than in `coordinate_geometry.h` because the member
 * functions of `Displacement` and `CircumscribedRadius` need it and
 * `coordinate_geometry.h` includes this header.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param vector the vector
 * @return the sum of the squared components
 */
template <Coordinate CoordT> inline space_t vector_norm2(const CoordT &vector) {
  return (vector * vector).sum();
}

/**
 * @brief Builds a displacement from a vector, computing its squared length.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D` (deduced, may be a
 * reference type)
 * @param vector the displacement vector
 * @return the displacement with `distance2_` set
 */
template <Coordinate CoordT>
inline Displacement<CoordT> construct_displacement(CoordT &&vector) {
  return {.distance2_ = vector_norm2(vector), .displacement_ = vector};
}

/**
 * @brief Builds a disk from its origin and squared radius, setting both radii.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D` (deduced, may be a
 * reference type)
 * @param origin center of the disk
 * @param radius2 squared radius
 * @return the disk with `radius_ = sqrt(radius2)`
 */
template <Coordinate CoordT>
inline CircumscribedRadius<CoordT>
construct_circumscribed_radius(CoordT &&origin, const space_t radius2) {
  return {
      .radius2_ = radius2, .radius_ = std::sqrt(radius2), .origin_ = origin};
}

template <Coordinate CoordT>
inline std::string CircumscribedRadius<CoordT>::to_string() const {
  return "{ center: " + origin_.to_string() +
         " , radius: " + std::to_string(radius_) + " }";
}

template <Coordinate CoordT>
inline void CircumscribedRadius<CoordT>::set_radius2(const space_t radius2) {
  radius2_ = radius2;
  radius_ = std::sqrt(radius2);
}

template <Coordinate CoordT>
inline void CircumscribedRadius<CoordT>::widen_over_vertex_rounding() {
  const space_t radius =
      radius_ +
      TILE_DISK_REL_TOL * (std::sqrt(vector_norm2(origin_)) + 3 * radius_);
  set_radius2(radius * radius);
}

template <Coordinate CoordT>
inline bool CircumscribedRadius<CoordT>::disp_in_radius(
    const Displacement<CoordT> &disp) const {
  return leq_test(disp.distance2_, radius2_);
}

template <Coordinate CoordT>
inline bool
CircumscribedRadius<CoordT>::disp_in_radius(const Displacement<CoordT> &disp,
                                            space_t offset) const {
  offset = radius_ + offset;
  return leq_test(disp.distance2_, offset * offset);
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
CircumscribedRadius<CoordT>::coord_in_radius(const CoordT &coord) const {
  OptDisp<CoordT> od(false, construct_displacement(coord - origin_));
  od.first = disp_in_radius(od.second);
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
CircumscribedRadius<CoordT>::coord_in_radius(const CoordT &coord,
                                             space_t offset) const {
  OptDisp<CoordT> od(false, construct_displacement(coord - origin_));
  od.first = disp_in_radius(od.second, offset);
  return od;
}

template <Coordinate CoordT>
inline OptDisp<CoordT>
CircumscribedRadius<CoordT>::overlapping_radi(const CircumscribedRadius &cr,
                                              const space_t margin) const {
  return coord_in_radius(cr.origin_, cr.radius_ + margin);
}

template <Coordinate CoordT>
inline bool
CircumscribedRadius<CoordT>::operator==(const CircumscribedRadius &cr) const {
  return origin_ == cr.origin_ && almost_equal(radius2_, cr.radius2_);
}
} // namespace sapi

#endif
