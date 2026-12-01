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
// Iterators accepted by the Coord*::*_vec members. The concepts are applied
// to the decayed type, since the members take the iterator by forwarding
// reference and advance it in place. Readers are input iterators, writers
// must allow assignment through them, which rules out const iterators.
template <typename It>
concept SpaceReadIterator =
    std::input_iterator<It> &&
    std::convertible_to<std::iter_reference_t<It>, space_t>;

template <typename It>
concept SpaceWriteIterator = std::output_iterator<It, space_t>;

// Bitwise variants: values are std::bit_cast to and from space_t, so the
// iterated type must have the same size and be trivially copyable.
template <typename It>
concept BitReadIterator = std::input_iterator<It> &&
                          std::is_trivially_copyable_v<std::iter_value_t<It>> &&
                          sizeof(std::iter_value_t<It>) == sizeof(space_t);

template <typename It>
concept BitWriteIterator =
    std::output_iterator<It, std::iter_value_t<It>> &&
    std::is_trivially_copyable_v<std::iter_value_t<It>> &&
    sizeof(std::iter_value_t<It>) == sizeof(space_t);

struct Coord2D {
  constexpr static const dim_t D = 2;
  space_t x_ = 0.;
  space_t y_ = 0.;

  // Component along axis 0 (x) or 1 (y), for dimension-agnostic code that
  // loops over D or picks an axis; inlines to the member access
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

  Coord2D operator+(const Coord2D &coord) const;

  Coord2D operator+(const space_t scalar) const;

  Coord2D operator-(const Coord2D &coord) const;

  Coord2D operator-(const space_t scalar) const;

  Coord2D operator*(const Coord2D &coord) const;

  Coord2D operator*(const space_t scalar) const;

  Coord2D operator/(const Coord2D &coord) const;

  Coord2D operator/(const space_t scalar) const;

  bool operator==(const Coord2D &coord) const;

  bool is_null() const;

  Coord2D negative() const;

  space_t sum() const;

  space_t product() const;

  std::string to_string() const;

  template <typename ForwardIteratorT>
    requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void copy_to_vec(ForwardIteratorT &&write_it) const;

  template <typename ForwardIteratorT>
    requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord2D copy_from_vec(ForwardIteratorT &&read_it);

  template <typename ForwardIteratorT>
    requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void bit_copy_to_vec(ForwardIteratorT &&write_it) const;

  template <typename ForwardIteratorT>
    requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord2D bit_copy_from_vec(ForwardIteratorT &&read_it);
};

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

struct Coord3D {
  constexpr static const dim_t D = 3;
  space_t x_ = 0.;
  space_t y_ = 0.;
  space_t z_ = 0.;

  // Component along axis 0 (x), 1 (y) or 2 (z), for dimension-agnostic code
  // that loops over D or picks an axis; inlines to the member access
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

  Coord3D operator+(const Coord3D &coord) const;

  Coord3D operator+(const space_t scalar) const;

  Coord3D operator-(const Coord3D &coord) const;

  Coord3D operator-(const space_t scalar) const;

  Coord3D operator*(const Coord3D &coord) const;

  Coord3D operator*(const space_t scalar) const;

  Coord3D operator/(const Coord3D &coord) const;

  Coord3D operator/(const space_t scalar) const;

  bool operator==(const Coord3D &coord) const;

  bool is_null() const;

  Coord3D negative() const;

  space_t sum() const;

  space_t product() const;

  std::string to_string() const;

  template <typename ForwardIteratorT>
    requires SpaceWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void copy_to_vec(ForwardIteratorT &&write_it) const;

  template <typename ForwardIteratorT>
    requires SpaceReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord3D copy_from_vec(ForwardIteratorT &&read_it);

  template <typename ForwardIteratorT>
    requires BitWriteIterator<std::remove_cvref_t<ForwardIteratorT>>
  void bit_copy_to_vec(ForwardIteratorT &&write_it) const;

  template <typename ForwardIteratorT>
    requires BitReadIterator<std::remove_cvref_t<ForwardIteratorT>>
  static Coord3D bit_copy_from_vec(ForwardIteratorT &&read_it);
};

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

// Vertices of a GJK simplex: a point, a segment, a triangle and, in 3D, a
// tetrahedron (at most D + 1 points). A k-simplex is the convex hull of k + 1
// affinely independent points:
//   B. Grünbaum, Convex Polytopes, 2nd ed., Graduate Texts in Mathematics,
//   Springer, New York, 2003. https://doi.org/10.1007/978-1-4613-0019-9
template <Coordinate CoordT> struct Simplex {
  std::array<CoordT, CoordT::D + 1> points_{};
  dim_t size_ = 0;

  void push(const CoordT &point) {
    assert(size_ < points_.size());
    points_[size_++] = point;
  }

  // Replaces the vertices (the arguments may alias them: they are copied
  // before the assignment)
  template <std::same_as<CoordT>... Points>
  void assign(const Points &...points) {
    points_ = {points...};
    size_ = sizeof...(points);
  }
};

template <Coordinate CoordT> struct Displacement {
  space_t distance2_ = 0.;
  CoordT displacement_;

  space_t get_distance() const;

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

template <Coordinate CoordT>
using OptDisp = std::pair<bool, Displacement<CoordT>>;

// radius_ is sqrt(radius2_), stored because the filters add radii to
// distances in every tile pair test: a nonzero radius is set through
// set_radius2 or construct_circumscribed_radius, which keep both. A tile's
// disk is computed over its rounded vertices (max_distance2), so each vertex
// passes the radius test of coord_in_tile
template <Coordinate CoordT> struct CircumscribedRadius {
  space_t radius2_ = 0.;
  space_t radius_ = 0.;
  CoordT origin_;

  void set_radius2(const space_t radius2);

  bool disp_in_radius(const Displacement<CoordT> &disp) const;

  bool disp_in_radius(const Displacement<CoordT> &disp, space_t offset) const;

  OptDisp<CoordT> coord_in_radius(const CoordT &coord) const;

  OptDisp<CoordT> coord_in_radius(const CoordT &coord, space_t offset) const;

  OptDisp<CoordT> overlapping_radi(const CircumscribedRadius &,
                                   space_t margin) const;

  std::string to_string() const;

  bool operator==(const CircumscribedRadius &) const;
};

// Defined here rather than in coordinate_geometry.h because the member
// functions of Displacement and CircumscribedRadius need it and
// coordinate_geometry.h includes this header.
template <Coordinate CoordT> inline space_t vector_norm2(const CoordT &vector) {
  return (vector * vector).sum();
}

template <Coordinate CoordT>
inline Displacement<CoordT> construct_displacement(CoordT &&vector) {
  return {.distance2_ = vector_norm2(vector), .displacement_ = vector};
}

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

// Whether the disks meet, with the reach widened by margin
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
