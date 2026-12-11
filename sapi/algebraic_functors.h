/*
 *  algebraic_functors.h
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

#ifndef ALGEBRAIC_FUNCTORS_H
#define ALGEBRAIC_FUNCTORS_H

/**
 * @file algebraic_functors.h
 * @brief The two kinds of functor a numeric functor is made of.
 *
 * Holds `DisplacementFunctor`, which reads a quantity of a displacement, and
 * `UnaryFunctor`, which transforms a real value, with their evaluation and the
 * `required_dimensions` query that tells which axis a displacement functor
 * reads. Each functor is a function enumerator (`DISPLACEMENT_FUNCTION`,
 * `UNARY_FUNCTION`) with its stored parameters, evaluated by a `switch`:
 * the functors are plain values, copied into the connection generators, and
 * evaluated for every candidate pair. They draw no random numbers. A
 * displacement is the vector from a source to a target position
 * (`Displacement`, `coordinates.h`). The functors are chained in
 * `numeric_functors.h` and created by name in `nf_creators.cpp`.
 *
 * @ingroup functors
 */

#include <cassert>

#include "enum_store.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Function of one real value, selected by an enumerator with up to two
 * stored parameters.
 *
 * The formula of every function is given with `UNARY_FUNCTION`. The creators
 * in `nf_creators.cpp` build the functors from user parameters; for the
 * exponential and the Gaussian they store transformed parameters, as noted
 * there.
 *
 * @ingroup functors
 */
struct UnaryFunctor {
  UNARY_FUNCTION func_ = UNARY_FUNCTION::NULL_UF; /**< Selected function. */
  space_t var_[2] = {0.}; /**< Parameters, as the formula of `func_` uses. */

  /**
   * @brief Evaluates the function.
   *
   * `LOWER_BOUND` and `UPPER_BOUND` compare with `leq_test`, so values within
   * the tolerance of `var_[0]` count as equal to it. `INVERSE` returns
   * infinity with the sign of `x` for an almost zero `x` (including `-0`)
   * instead of a huge quotient. The other functions are the plain formulas of
   * `UNARY_FUNCTION`.
   *
   * @param x value to transform
   * @return the transformed value
   */
  inline space_t operator()(const space_t x) const;
};

/**
 * @brief Builds a unary functor from its function and parameters.
 *
 * @param function function to evaluate
 * @param var0 first stored parameter, `var_[0]`; 0 if the function has none
 * @param var1 second stored parameter, `var_[1]`; 0 if the function has fewer
 * than two
 * @return the functor
 */
inline UnaryFunctor construct_unary_functor(const UNARY_FUNCTION function,
                                            const space_t var0 = 0.,
                                            const space_t var1 = 0.) {
  return {.func_ = function, .var_ = {var0, var1}};
}

inline space_t UnaryFunctor::operator()(const space_t x) const {
  switch (func_) {
  case UNARY_FUNCTION::IDENTITY:
    return x;

  case UNARY_FUNCTION::MIN:
    return fmin_inline(x, var_[0]);

  case UNARY_FUNCTION::MAX:
    return fmax_inline(x, var_[0]);

  case UNARY_FUNCTION::LOWER_BOUND:
    return leq_test(x, var_[0]) ? var_[1] : x;

  case UNARY_FUNCTION::UPPER_BOUND:
    return leq_test(var_[0], x) ? var_[1] : x;

  case UNARY_FUNCTION::INVERSE:
    return almost_zero(x) ? std::signbit(x)
                                ? -std::numeric_limits<space_t>::infinity()
                                : std::numeric_limits<space_t>::infinity()
                          : 1. / x;

  case UNARY_FUNCTION::FACTOR:
    return x * var_[0];

  case UNARY_FUNCTION::OFFSET:
    return x + var_[0];

  case UNARY_FUNCTION::EXPONENTIAL:
    return std::exp(x * var_[0]);

  case UNARY_FUNCTION::GAUSSIAN: {
    const auto u = x + var_[0];
    return std::exp(u * u * var_[1]);
  }

  default:
    assert(false && "Invalid unary function");
    return x;
  }
}

/**
 * @brief Function of a displacement, selected by an enumerator with one stored
 * parameter.
 *
 * The functions are `CONSTANT` (the stored value), `DISTANCE` (Euclidean
 * norm), the signed components `DISPLACEMENT_X/Y/Z` and their absolute values
 * `DISTANCE_X/Y/Z`; see `DISPLACEMENT_FUNCTION`. The first value of a
 * `NumericFunctor` comes from one of these.
 *
 * @ingroup functors
 */
struct DisplacementFunctor {
  /** Selected function; `NULL_DF` means unset. */
  DISPLACEMENT_FUNCTION func_ = DISPLACEMENT_FUNCTION::NULL_DF;
  space_t var_ = 0; /**< The value of `CONSTANT`; unused by the others. */

  /**
   * @brief Evaluates the function on a displacement.
   *
   * The axis functions read component 0, 1 or 2 (x, y, z) of the displacement
   * vector; `DISTANCE` takes the square root of the stored squared length.
   *
   * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
   * @param d displacement from the source to the target position
   * @return the selected quantity
   * @pre `d` has the axis the function reads (`required_dimensions`); the
   * axis components assert it
   */
  template <Coordinate CoordT>
  space_t operator()(const Displacement<CoordT> &d) const;
};

/**
 * @brief Number of dimensions a displacement needs for the function.
 *
 * It is the index of the axis the function reads plus one (x 1, y 2, z 3), and
 * 0 for the functions that read no axis (`CONSTANT`, `DISTANCE`) and for an
 * unset functor (`NULL_DF`, e.g. no probability kernel).
 *
 * @param df displacement functor to query
 * @return the number of dimensions needed
 * @see validate_displacement_dimensions
 */
constexpr inline dim_t
required_dimensions(const DisplacementFunctor &df) noexcept {
  switch (df.func_) {
  case DISPLACEMENT_FUNCTION::DISPLACEMENT_X:
  case DISPLACEMENT_FUNCTION::DISTANCE_X:
    return 1;

  case DISPLACEMENT_FUNCTION::DISPLACEMENT_Y:
  case DISPLACEMENT_FUNCTION::DISTANCE_Y:
    return 2;

  case DISPLACEMENT_FUNCTION::DISPLACEMENT_Z:
  case DISPLACEMENT_FUNCTION::DISTANCE_Z:
    return 3;

  case DISPLACEMENT_FUNCTION::CONSTANT:
  case DISPLACEMENT_FUNCTION::DISTANCE:
  case DISPLACEMENT_FUNCTION::NULL_DF:
    return 0;

  default:
    assert(false && "Invalid displacement function");
    return 0;
  }
}

/**
 * @brief Builds a displacement functor from its function and parameter.
 *
 * @param function function to evaluate
 * @param var value of `CONSTANT`; 0 for the other functions
 * @return the functor
 */
inline DisplacementFunctor
construct_displacement_functor(const DISPLACEMENT_FUNCTION function,
                               const space_t var = 0.) {
  return {.func_ = function, .var_ = var};
}

template <Coordinate CoordT>
inline space_t
DisplacementFunctor::operator()(const Displacement<CoordT> &d) const {
  switch (func_) {
  case DISPLACEMENT_FUNCTION::CONSTANT:
    return var_;

  case DISPLACEMENT_FUNCTION::DISTANCE:
    return d.get_distance();

  // Axis functions only reach here when the displacement has the axis
  // (validate_displacement_dimensions); component asserts otherwise
  case DISPLACEMENT_FUNCTION::DISPLACEMENT_X:
    return d.displacement_.component(0);

  case DISPLACEMENT_FUNCTION::DISPLACEMENT_Y:
    return d.displacement_.component(1);

  case DISPLACEMENT_FUNCTION::DISPLACEMENT_Z:
    return d.displacement_.component(2);

  case DISPLACEMENT_FUNCTION::DISTANCE_X:
    return std::fabs(d.displacement_.component(0));

  case DISPLACEMENT_FUNCTION::DISTANCE_Y:
    return std::fabs(d.displacement_.component(1));

  case DISPLACEMENT_FUNCTION::DISTANCE_Z:
    return std::fabs(d.displacement_.component(2));

  default:
    assert(false && "Invalid displacement function");
    return 0;
  }
}
} // namespace sapi

#endif
