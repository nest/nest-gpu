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

/**
 * @file numerics.h
 *
 * Numeric helpers shared by the geometry code: tolerant floating-point
 * comparisons, `fmax`/`fmin` replacements that inline, the rounding tolerance
 * of edge-vector products, a 3x3 determinant, and small checks and tile-index
 * functors. The tolerances are the constants of `sapi_config.h`; the
 * coordinate types that use these comparisons are in `coordinates.h`.
 *
 * @ingroup geometry
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include "sapi_config.h"

namespace sapi {
/**
 * @brief Throws unless the rank is in range.
 *
 * For the classes that hold both a rank and a process count.
 *
 * @param rank rank to check
 * @param num_processes number of processes
 * @throws std::invalid_argument if `rank < 0` or `num_processes <= rank`.
 */
inline void check_rank_in_range(const vp_t rank, const vp_t num_processes) {
  if (rank < 0 || num_processes <= rank)
    throw std::invalid_argument("Invalid rank " + std::to_string(rank) +
                                " for " + std::to_string(num_processes) +
                                " processes");
}

/**
 * @brief Whether every value of a range of `space_t` is finite.
 *
 * Neither NaN nor infinite. Parameter checks reject the others, which would
 * pass the comparisons of the size checks.
 *
 * @tparam Range range type whose elements are convertible to `space_t`
 * @param values the values to check
 * @return whether `std::isfinite` holds for every value (true for an empty
 * range)
 */
template <typename Range> inline bool all_finite(const Range &values) {
  return std::ranges::all_of(values,
                             [](const space_t v) { return std::isfinite(v); });
}

/**
 * @brief Whether a tile index is positive.
 *
 * Tile-index predicate for the grid generation, which passes it as a functor.
 *
 * @param v tile index (`tileidx_t` is signed to handle overflow)
 * @return whether `v > 0`
 */
constexpr inline bool positiveTix(const tileidx_t v) { return 0 < v; }

/**
 * @brief Whether a tile index is negative.
 *
 * @param v tile index
 * @return whether `v < 0`
 */
constexpr inline bool negativeTix(const tileidx_t v) { return v < 0; }

/**
 * @brief Whether a tile index is even.
 *
 * @param v tile index
 * @return whether `v` is divisible by 2 (true for 0 and negative even values)
 */
constexpr inline bool evenTix(const tileidx_t v) { return !(v % 2); }

/**
 * @brief Difference of two tile indexes.
 *
 * Tile-index functor for the grid generation.
 *
 * @param x minuend
 * @param y subtrahend
 * @return `x - y`
 */
constexpr inline tileidx_t minusTix(const tileidx_t x, const tileidx_t y) {
  return x - y;
}

/**
 * @brief Tile index decreased by one.
 *
 * Tile-index functor for the grid generation.
 *
 * @param x tile index
 * @return `x - 1`
 */
constexpr inline tileidx_t minusOneTix(const tileidx_t x) { return x - 1; }

/**
 * @brief Converts degrees to radians.
 *
 * @param degrees angle in degrees
 * @return the angle in radians
 */
constexpr inline space_t radians(const space_t degrees) {
  return SP_PI_180 * degrees;
}

/**
 * @brief Whether one value is smaller in magnitude than another.
 *
 * @param smaller candidate with the smaller magnitude
 * @param bigger candidate with the bigger magnitude
 * @return whether `|smaller| < |bigger|` (false if either is NaN)
 */
constexpr inline bool abs_less(const space_t smaller, const space_t bigger) {
  return std::isless(std::fabs(smaller), std::fabs(bigger));
}

/**
 * @brief Inlinable replacement for `std::fmax`.
 *
 * `std::fmax` and `std::fmin` compile to library calls (their NaN rules keep
 * GCC from inlining them), in loops over vertices and per connection. These
 * forms inline and return the same values as glibc's on x86-64, checked bit
 * for bit: `y` only if it is strictly larger or `x` is a NaN, so `x` on ties
 * (+0 and -0; other libraries may pick either) and the other argument when
 * one is a NaN. The argument order matters on signed-zero ties.
 *
 * @param x first value
 * @param y second value
 * @return the larger value; `y` if `x` is a NaN; `x` if only `y` is a NaN
 */
constexpr inline space_t fmax_inline(const space_t x, const space_t y) {
  return x < y || x != x ? y : x;
}

/**
 * @brief Inlinable replacement for `std::fmin`.
 *
 * Same rationale and tie rules as `fmax_inline`: `y` only if it is strictly
 * smaller or `x` is a NaN.
 *
 * @param x first value
 * @param y second value
 * @return the smaller value; `y` if `x` is a NaN; `x` if only `y` is a NaN
 */
constexpr inline space_t fmin_inline(const space_t x, const space_t y) {
  return y < x || x != x ? y : x;
}

/**
 * @brief Whether a value is zero up to the absolute floor.
 *
 * @param x value to test
 * @return whether `x == 0` or `|x| <= SP_EPSILON`
 */
constexpr inline bool almost_zero(const space_t x) {
  return (x == 0) || std::islessequal(std::fabs(x), SP_EPSILON);
}

/**
 * @brief Tolerant equality: equal up to an absolute floor or a relative
 * tolerance.
 *
 * The values are equal if they are identical, differ by at most `floor`, or
 * differ by at most `relative * (|a| + |b|)` with equal signs (the sign check
 * rejects values on opposite sides of zero that are only close in the
 * relative sense). The floor `SP_EPSILON` compares numbers near zero, but it
 * dominates the relative tolerance for `|a| + |b|` below about 4e-3, so
 * squared mask sizes below that would compare with a tolerance far wider than
 * their rounding. The node tests use floor 0: their larger operand is a
 * squared mask size bounded away from zero, and the relative tolerance alone
 * keeps them independent of the length scale (and within the margins of the
 * conservative tile filters). Both tolerances are template arguments: every
 * caller knows its tolerances at compile time.
 *
 * @tparam floor absolute floor, `SP_EPSILON` by default
 * @tparam relative relative tolerance, `SP_RELATIVE_TOLERANCE` by default
 * @param a first value
 * @param b second value
 * @return whether the values are equal within the tolerances
 */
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

/**
 * @brief Whether a value lies in a closed interval, up to tolerance.
 *
 * @param lower_bound lower end of the interval
 * @param value value to test
 * @param upper_bound upper end of the interval
 * @return whether `lower_bound < value < upper_bound`, or `value` is
 * `almost_equal` (default tolerances) to either end
 */
constexpr inline bool interval_test(const space_t lower_bound,
                                    const space_t value,
                                    const space_t upper_bound) {
  return (std::isless(lower_bound, value) && std::isless(value, upper_bound)) ||
         almost_equal(lower_bound, value) || almost_equal(value, upper_bound);
}

/**
 * @brief Tolerant less-or-equal.
 *
 * @tparam floor absolute floor of `almost_equal`, `SP_EPSILON` by default
 * @tparam relative relative tolerance of `almost_equal`,
 * `SP_RELATIVE_TOLERANCE` by default
 * @param smaller value expected to be at most `bigger`
 * @param bigger the bound
 * @return whether `smaller < bigger` or the two are `almost_equal` with the
 * given tolerances
 */
template <space_t floor = SP_EPSILON, space_t relative = SP_RELATIVE_TOLERANCE>
constexpr inline bool leq_test(const space_t smaller, const space_t bigger) {
  return std::isless(smaller, bigger) ||
         almost_equal<floor, relative>(smaller, bigger);
}

/**
 * @brief Tolerance of comparisons between products of edge vectors.
 *
 * Applies to squared lengths and dot products of a shape with edges up to
 * `sqrt(max_length2)` long and vertices up to `sqrt(max_coord2)` from the
 * origin. A sum of products of coordinate differences is rounded by a few
 * units of roundoff of the sum of the absolute values of its terms: at most
 * `3 eps + 16 eps^2` of it for a 2D orientation determinant, `eps = 2^-53`
 * being the unit roundoff (half an ulp) of a double (Shewchuk's stage A bound
 * as given in M. Bartels, V. Fisikopoulos, M. Weiser, Fast floating-point
 * filters for robust predicates, BIT Numerical Mathematics 63(2), article 31,
 * 2023, example 1, https://doi.org/10.1007/s10543-023-00975-x, CC BY 4.0;
 * there the bound is the threshold of a floating-point filter, whose sign is
 * "uncertain" below it, while here a sum within the tolerance counts as zero),
 * and the vertices themselves (midpoints of split tiles, rotated corners) are
 * rounded by a few ulps of their coordinates, which moves the product by a few
 * ulps of coordinate * length. The tolerance follows the shape's size and
 * distance from the origin, so equal lengths and right angles are found at
 * every scale and false ones only within rounding.
 *
 * @param max_length2 largest squared edge length of the shape
 * @param max_coord2 largest squared distance of a vertex from the origin
 * @return the absolute tolerance
 * `EDGE_PRODUCT_REL_TOL * (length + sqrt(max_coord2)) * length` with `length =
 * sqrt(max_length2)`
 */
inline space_t edge_product_tolerance(const space_t max_length2,
                                      const space_t max_coord2) {
  const space_t length = std::sqrt(max_length2);
  return EDGE_PRODUCT_REL_TOL * (length + std::sqrt(max_coord2)) * length;
}

/**
 * @brief Determinant of a 3x3 matrix given row by row.
 *
 * Computed by Laplace expansion on the first row.
 *
 * @param a element of row 1, column 1
 * @param b element of row 1, column 2
 * @param c element of row 1, column 3
 * @param d element of row 2, column 1
 * @param e element of row 2, column 2
 * @param f element of row 2, column 3
 * @param g element of row 3, column 1
 * @param h element of row 3, column 2
 * @param i element of row 3, column 3
 * @return the determinant
 */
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
