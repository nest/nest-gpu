/*
 *  numerics.h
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

#ifndef NUMERICS_H
#define NUMERICS_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include "sapi_config.h"

namespace sapi {
// Throws unless 0 <= rank < num_processes; for the classes that use both
inline void check_rank_in_range(const vp_t rank, const vp_t num_processes) {
  if (rank < 0 || num_processes <= rank)
    throw std::invalid_argument("Invalid rank " + std::to_string(rank) +
                                " for " + std::to_string(num_processes) +
                                " processes");
}

// Whether every value of a range of space_t is finite (neither NaN nor
// infinite): parameter checks reject the others, which would pass the
// comparisons of the size checks
template <typename Range> inline bool all_finite(const Range &values) {
  return std::ranges::all_of(values,
                             [](const space_t v) { return std::isfinite(v); });
}

constexpr inline bool positiveTix(const tileidx_t v) { return 0 < v; }

constexpr inline bool negativeTix(const tileidx_t v) { return v < 0; }

constexpr inline bool evenTix(const tileidx_t v) { return !(v % 2); }

constexpr inline tileidx_t minusTix(const tileidx_t x, const tileidx_t y) {
  return x - y;
}

constexpr inline tileidx_t minusOneTix(const tileidx_t x) { return x - 1; }

constexpr inline space_t radians(const space_t degrees) {
  return SP_PI_180 * degrees;
}

constexpr inline bool abs_less(const space_t smaller, const space_t bigger) {
  return std::isless(std::fabs(smaller), std::fabs(bigger));
}

// std::fmax and std::fmin compile to library calls (their NaN rules keep GCC
// from inlining them), in loops over vertices and per connection. These forms
// inline and return the same values as glibc's on x86-64, checked bit for
// bit: y only if it is strictly larger (smaller) or x is a NaN, so x on ties
// (+0 and -0; other libraries may pick either) and the other argument when
// one is a NaN.
constexpr inline space_t fmax_inline(const space_t x, const space_t y) {
  return x < y || x != x ? y : x;
}

constexpr inline space_t fmin_inline(const space_t x, const space_t y) {
  return y < x || x != x ? y : x;
}

constexpr inline bool almost_zero(const space_t x) {
  return (x == 0) || std::islessequal(std::fabs(x), SP_EPSILON);
}

// Equal up to an absolute floor or up to a relative tolerance times
// |a| + |b| (equal signs only), the tolerances of sapi_config.h by default.
// The floor SP_EPSILON compares numbers near zero, but it dominates the
// relative tolerance for |a| + |b| below about 4e-3, so squared mask sizes
// below that would compare with a tolerance far wider than their rounding. The
// node tests use floor 0: their larger operand is a squared mask size bounded
// away from zero, and the relative tolerance alone keeps them independent of
// the length scale (and within the margins of the conservative tile filters).
// Both tolerances are template arguments: every caller knows its tolerances
// at compile time.
template <space_t floor = SP_EPSILON, space_t relative = SP_RELATIVE_TOLERANCE>
constexpr inline bool almost_equal(const space_t a, const space_t b) {
  // Trivial case
  if (a == b)
    return true;

  const space_t diff = std::fabs(a - b);
  if (std::islessequal(diff, floor))
    return true;

  // Scaled on the side of diff: 1 / relative is exact for the default (a power
  // of two), and relative * (|a| + |b|) made the parallelogram and triangle
  // connection loops 4-7% slower (measured 2026-11-27)
  return std::signbit(a) == std::signbit(b) &&
         std::islessequal(diff * (1 / relative), std::fabs(a) + std::fabs(b));
}

constexpr inline bool interval_test(const space_t lower_bound,
                                    const space_t value,
                                    const space_t upper_bound) {
  return (std::isless(lower_bound, value) && std::isless(value, upper_bound)) ||
         almost_equal(lower_bound, value) || almost_equal(value, upper_bound);
}

template <space_t floor = SP_EPSILON, space_t relative = SP_RELATIVE_TOLERANCE>
constexpr inline bool leq_test(const space_t smaller, const space_t bigger) {
  return std::isless(smaller, bigger) ||
         almost_equal<floor, relative>(smaller, bigger);
}

// Tolerance of comparisons between products of edge vectors (squared lengths,
// dot products) of a shape with edges up to sqrt(max_length2) long and
// vertices up to sqrt(max_coord2) from the origin. Computing a product of
// coordinate differences rounds it by about 3 ulps of its size (Ozaki,
// Bünger, Ogita, Oishi, Rump, Simple floating-point filters for the
// two-dimensional orientation problem, BIT Numer. Math. 56:729-749, 2016,
// https://doi.org/10.1007/s10543-015-0574-9), and the vertices themselves
// (midpoints of split tiles, rotated corners) are rounded by a few ulps of
// their coordinates, which moves the product by a few ulps of
// coordinate * length. The tolerance follows the shape's size and distance
// from the origin, so equal lengths and right angles are found at every scale
// and false ones only within rounding.
inline space_t edge_product_tolerance(const space_t max_length2,
                                      const space_t max_coord2) {
  const space_t length = std::sqrt(max_length2);
  return EDGE_PRODUCT_REL_TOL * (length + std::sqrt(max_coord2)) * length;
}

constexpr inline space_t determinant3x3(const space_t a, const space_t b,
                                        const space_t c, const space_t d,
                                        const space_t e, const space_t f,
                                        const space_t g, const space_t h,
                                        const space_t i) {
  // Using Laplace expansion on first row
  return (a * e * i) - (a * f * h) - (b * d * i) + (b * f * g) + (c * d * h) -
         (c * e * g);
}
} // namespace sapi

#endif
