/*
 *  numeric_functors.h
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

#ifndef NUMERIC_FUNCTORS_H
#define NUMERIC_FUNCTORS_H

/**
 * @defgroup functors Numeric functors
 * @brief Displacement functors and unary functors that compute connection
 * probabilities, weights and delays from displacements, and their creator
 * registries.
 *
 * A numeric functor maps the displacement of a source-target pair to one
 * connection parameter: a displacement functor reads a quantity of the
 * displacement (its distance or one component, or a constant), and a chain of
 * unary functors then transforms that value in order. The probability, the
 * weight and the delay of a connection call each have one numeric functor
 * (`NFCollection`). Displacement and unary functors are built by name from
 * `CreatorRegistry` objects filled by `initialize_df_registry` and
 * `initialize_uf_registry`; the names are those of
 * `DISPLACEMENT_FUNCTION_NAMES` and `UNARY_FUNCTION_NAMES`. The functors draw
 * no random numbers.
 */

/**
 * @file numeric_functors.h
 * @brief Numeric functors: a displacement functor followed by unary functors.
 *
 * Holds `NumericFunctor`, the functor of one connection parameter, its
 * construction from registry names (`construct_numeric_functor`, defined in
 * `numeric_functors.cpp`), the collection of the three functors of a
 * connection call (`NFCollection`) and the check that their displacement
 * functors fit the grid's dimension (`validate_displacement_dimensions`). The
 * two kinds of functor are defined in `algebraic_functors.h` and their creators
 * in `nf_creators.cpp`.
 *
 * @ingroup functors
 */

#include <cassert>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "algebraic_functors.h"
#include "numerics.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Function that maps a displacement to a connection parameter: a
 * displacement functor followed by a chain of unary functors.
 *
 * The displacement functor `df_` gives a value from the displacement, each
 * unary functor of `ufs_` then replaces the value, in order. A default
 * constructed functor holds the `NULL_DF` displacement function and is not
 * initialized; the connection generator uses that for a probability kernel
 * that is not given.
 *
 * Copyable although it owns a vector: it is part of the `ConnectionGenerator`
 * that `TAArray::clone` copies once per thread.
 *
 * @ingroup functors
 */
struct NumericFunctor {
  DisplacementFunctor df_;        /**< Displacement functor, applied first. */
  std::vector<UnaryFunctor> ufs_; /**< Unary functors, applied in order. */

  /**
   * @brief Tells whether the functor has been set.
   *
   * @return whether `df_` is not the `NULL_DF` function
   */
  bool is_initialized() const;

  /**
   * @brief Evaluates the functor on a displacement.
   *
   * Computes `df_(d)`, applies every unary functor of `ufs_` in order, and
   * clamps the result to the range of `conn_param_t` before the conversion:
   * values beyond it, infinities included, become its lowest or largest
   * finite value, and a NaN becomes the lowest value.
   *
   * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
   * @param d displacement from the source to the target position
   * @return the connection parameter
   * @pre `d` has the axes read by `df_` (see
   * `validate_displacement_dimensions`)
   */
  template <Coordinate CoordT>
  conn_param_t operator()(const Displacement<CoordT> &d) const;
};

/**
 * @brief Builds a numeric functor from registry names and parameters.
 *
 * An empty `df_name` gives the uninitialized functor (no displacement
 * functor, no unary functors), which requires all the other vectors to be
 * empty. Otherwise the displacement functor is created from `df_params` by the
 * creator registered under `df_name`, and each name of `ufs_names` is created
 * from the parameter vector at the same position of `ufs_params`, in order.
 * The parameters each function expects are listed in `nf_creators.cpp`.
 *
 * @param df_name name of the displacement function, or empty for none
 * @param df_params parameters of the displacement function
 * @param df_reg registry of the displacement functors
 * @param ufs_names names of the unary functions, in application order
 * @param ufs_params parameters of each unary function, one vector per name
 * @param uf_reg registry of the unary functors
 * @return the numeric functor
 * @throws std::invalid_argument if `df_name` is empty and any other vector is
 * not, if `ufs_names` and `ufs_params` differ in size, if a name is not
 * registered, or if a creator rejects its parameters
 */
NumericFunctor
construct_numeric_functor(const std::string &df_name,
                          const std::vector<space_t> &df_params,
                          const CreatorRegistry<DisplacementFunctor> &df_reg,
                          const std::vector<std::string> &ufs_names,
                          const std::vector<std::vector<space_t>> &ufs_params,
                          const CreatorRegistry<UnaryFunctor> &uf_reg);

inline bool NumericFunctor::is_initialized() const {
  return df_.func_ != DISPLACEMENT_FUNCTION::NULL_DF;
}

template <Coordinate CoordT>
conn_param_t NumericFunctor::operator()(const Displacement<CoordT> &dc) const {
  auto val = df_(dc);
  for (const auto &uf : ufs_)
    val = uf(val);

  return static_cast<conn_param_t>(
      fmin_inline(fmax_inline(val, std::numeric_limits<conn_param_t>::lowest()),
                  std::numeric_limits<conn_param_t>::max()));
}

/**
 * @brief The weight, delay and probability functors of a connection call.
 *
 * `ConnectionGenerator::check_parameters` requires the weight and delay
 * functors to be initialized, and the probability functor for the pairwise
 * Bernoulli and Poisson rules only.
 *
 * @note The fixed in-degree and out-degree rules may use a probability functor
 * but do not require one. When it is set, its values weight the choice among
 * the candidates (those with probability 0 are never chosen); when it is
 * unset, every candidate is equally likely.
 *
 * Copyable although it owns vectors: it is part of the `ConnectionGenerator`
 * that `TAArray::clone` copies once per thread.
 *
 * @ingroup functors
 */
struct NFCollection {
  NumericFunctor weight_functor_;      /**< Functor of the connection weight. */
  NumericFunctor delay_functor_;       /**< Functor of the connection delay. */
  NumericFunctor probability_functor_; /**< Functor of the connection
                                            probability; may be unset. */
};

/**
 * @brief Checks that the weight, delay and probability functors only read axes
 * that displacements of `CoordT` have.
 *
 * Needed because the creators are not templated on the coordinate type: a
 * `displacement_z` or `distance_z` functor is created for a 2D grid too, and
 * evaluating it there would read a missing axis. The check runs before any
 * connection region, on parameters every rank holds, so all ranks throw
 * alike.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param functors the numeric functors of the connection call
 * @throws std::invalid_argument if a functor needs more dimensions than
 * `CoordT::D`
 */
template <Coordinate CoordT>
void validate_displacement_dimensions(const NFCollection &functors) {
  for (const auto *functor :
       {&functors.weight_functor_, &functors.delay_functor_,
        &functors.probability_functor_})
    if (CoordT::D < required_dimensions(functor->df_))
      throw std::invalid_argument(
          "displacement_z and distance_z need a 3D grid");
}
} // namespace sapi

#endif
