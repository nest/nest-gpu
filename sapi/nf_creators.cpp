/*
 *  nf_creators.cpp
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

#include "nf_creators.h"
#include "algebraic_functors.h"
#include "creator_registry.h"
#include "type_erasure_helpers.h"

/**
 * @file nf_creators.cpp
 * @brief Creators of the unary and displacement functors and their
 * registration.
 *
 * Each creator is a state-less creator (`StateLessCreator`) that checks the
 * parameter vector it gets and builds the functor with
 * `construct_unary_functor` or `construct_displacement_functor`. A creator
 * accepts exactly the number of parameters listed in its block; an unusable
 * parameter vector throws `std::invalid_argument`. The registry names are
 * those of `UNARY_FUNCTION_NAMES` and `DISPLACEMENT_FUNCTION_NAMES`.
 *
 * @ingroup functors
 */

namespace sapi {
/**
 * @brief Creator of the `identity` unary functor.
 *
 * Evaluates `x`; expects no parameters.
 *
 * @ingroup functors
 */
struct IdentityUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect IdentityUF params");
    return construct_unary_functor(UNARY_FUNCTION::IDENTITY);
  }
};

/**
 * @brief Creator of the `min` unary functor.
 *
 * Evaluates `min(x, threshold)`; expects one parameter, `threshold`.
 *
 * @ingroup functors
 */
struct MinUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 1)
      throw std::invalid_argument("Incorrect MinUF params");
    return construct_unary_functor(UNARY_FUNCTION::MIN, params[0]);
  }
};

/**
 * @brief Creator of the `max` unary functor.
 *
 * Evaluates `max(x, threshold)`; expects one parameter, `threshold`.
 *
 * @ingroup functors
 */
struct MaxUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 1)
      throw std::invalid_argument("Incorrect MaxUF params");
    return construct_unary_functor(UNARY_FUNCTION::MAX, params[0]);
  }
};

/**
 * @brief Creator of the `lower_bound` unary functor.
 *
 * Evaluates `value` if `x` is at most `threshold` (tolerant comparison), else
 * `x`; expects two parameters, `threshold` and `value`.
 *
 * @ingroup functors
 */
struct LowerBoundUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 2)
      throw std::invalid_argument("Incorrect LowerBoundUF params");
    return construct_unary_functor(UNARY_FUNCTION::LOWER_BOUND, params[0],
                                   params[1]);
  }
};

/**
 * @brief Creator of the `upper_bound` unary functor.
 *
 * Evaluates `value` if `x` is at least `threshold` (tolerant comparison), else
 * `x`; expects two parameters, `threshold` and `value`.
 *
 * @ingroup functors
 */
struct UpperBoundUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 2)
      throw std::invalid_argument("Incorrect UpperBoundUF params");
    return construct_unary_functor(UNARY_FUNCTION::UPPER_BOUND, params[0],
                                   params[1]);
  }
};

/**
 * @brief Creator of the `inverse` unary functor.
 *
 * Evaluates `1/x`, infinity with the sign of `x` if `x` is almost zero;
 * expects no parameters.
 *
 * @ingroup functors
 */
struct InverseUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect InverseUF params");
    return construct_unary_functor(UNARY_FUNCTION::INVERSE);
  }
};

/**
 * @brief Creator of the `factor` unary functor.
 *
 * Evaluates `x * factor`; expects one parameter, `factor`.
 *
 * @ingroup functors
 */
struct FactorUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 1)
      throw std::invalid_argument("Incorrect FactorUF params");
    return construct_unary_functor(UNARY_FUNCTION::FACTOR, params[0]);
  }
};

/**
 * @brief Creator of the `offset` unary functor.
 *
 * Evaluates `x + offset`; expects one parameter, `offset`.
 *
 * @ingroup functors
 */
struct OffsetUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 1)
      throw std::invalid_argument("Incorrect OffsetUF params");
    return construct_unary_functor(UNARY_FUNCTION::OFFSET, params[0]);
  }
};

/**
 * @brief Creator of the `exponential` unary functor.
 *
 * Evaluates `exp(-x / beta)`; expects one parameter, the scale `beta`. The
 * functor stores `var_[0] = -1 / beta` and evaluates `exp(x * var_[0])`.
 *
 * @ingroup functors
 */
struct ExponentialUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params one value, `beta`
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have one element or
   * `beta` is almost zero
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 1 || almost_zero(params.at(0)))
      throw std::invalid_argument("Incorrect ExponentialUF params");
    return construct_unary_functor(UNARY_FUNCTION::EXPONENTIAL,
                                   -1. / params[0]);
  }
};

/**
 * @brief Creator of the `gaussian` unary functor.
 *
 * Evaluates `exp(-(x - mu)^2 / (2 sigma^2))`; expects two parameters, the mean
 * `mu` and the standard deviation `sigma`. The functor stores `var_[0] = -mu`
 * and `var_[1] = -1 / (2 sigma^2)` and evaluates
 * `exp((x + var_[0])^2 * var_[1])`. The curve has height 1 at `mu`, it is not
 * normalized.
 *
 * @ingroup functors
 */
struct GaussianUFCreator final : public StateLessCreator<UnaryFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params two values, `mu` and `sigma`
   * @return the unary functor
   * @throws std::invalid_argument if `params` does not have two elements or
   * `sigma` squared is almost zero
   */
  UnaryFunctor create(const std::vector<space_t> &params) const override {
    if (params.size() != 2 || almost_zero(params.at(1) * params.at(1)))
      throw std::invalid_argument("Incorrect GaussianUF params");
    return construct_unary_functor(UNARY_FUNCTION::GAUSSIAN, -params[0],
                                   -1. / (2. * params[1] * params[1]));
  }
};

/**
 * @brief Creator of the `constant` displacement functor.
 *
 * Evaluates `value` whatever the displacement; expects one parameter,
 * `value`.
 *
 * @ingroup functors
 */
struct ConstantDFCreator final : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (params.size() != 1)
      throw std::invalid_argument("Incorrect ConstantDF params");
    return construct_displacement_functor(DISPLACEMENT_FUNCTION::CONSTANT,
                                          params[0]);
  }
};

/**
 * @brief Creator of the `distance` displacement functor.
 *
 * Evaluates the Euclidean norm of the displacement; expects no parameters.
 *
 * @ingroup functors
 */
struct DistanceDFCreator final : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DistanceDF params");
    return construct_displacement_functor(DISPLACEMENT_FUNCTION::DISTANCE);
  }
};

/**
 * @brief Creator of the `displacement_x` displacement functor.
 *
 * Evaluates the signed x component of the displacement; expects no parameters.
 *
 * @ingroup functors
 */
struct DisplacementXDFCreator final
    : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DisplacementXDF params");
    return construct_displacement_functor(
        DISPLACEMENT_FUNCTION::DISPLACEMENT_X);
  }
};

/**
 * @brief Creator of the `displacement_y` displacement functor.
 *
 * Evaluates the signed y component of the displacement; expects no parameters.
 *
 * @ingroup functors
 */
struct DisplacementYDFCreator final
    : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DisplacementYDF params");
    return construct_displacement_functor(
        DISPLACEMENT_FUNCTION::DISPLACEMENT_Y);
  }
};

/**
 * @brief Creator of the `displacement_z` displacement functor.
 *
 * Evaluates the signed z component of the displacement (3D grids only);
 * expects no parameters. The creator does not know the grid's dimension: a z
 * functor on a 2D grid is rejected later by `validate_displacement_dimensions`.
 *
 * @ingroup functors
 */
struct DisplacementZDFCreator final
    : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DisplacementZDF params");
    return construct_displacement_functor(
        DISPLACEMENT_FUNCTION::DISPLACEMENT_Z);
  }
};

/**
 * @brief Creator of the `distance_x` displacement functor.
 *
 * Evaluates the absolute value of the x component; expects no parameters.
 *
 * @ingroup functors
 */
struct DistanceXDFCreator final : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DistanceXDF params");
    return construct_displacement_functor(DISPLACEMENT_FUNCTION::DISTANCE_X);
  }
};

/**
 * @brief Creator of the `distance_y` displacement functor.
 *
 * Evaluates the absolute value of the y component; expects no parameters.
 *
 * @ingroup functors
 */
struct DistanceYDFCreator final : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DistanceYDF params");
    return construct_displacement_functor(DISPLACEMENT_FUNCTION::DISTANCE_Y);
  }
};

/**
 * @brief Creator of the `distance_z` displacement functor.
 *
 * Evaluates the absolute value of the z component (3D grids only); expects no
 * parameters. The creator does not know the grid's dimension: a z functor on a
 * 2D grid is rejected later by `validate_displacement_dimensions`.
 *
 * @ingroup functors
 */
struct DistanceZDFCreator final : public StateLessCreator<DisplacementFunctor> {
  /**
   * @brief Creates the functor.
   *
   * @param params the parameters listed above
   * @return the displacement functor
   * @throws std::invalid_argument if `params` does not have the size expected
   */
  DisplacementFunctor
  create(const std::vector<space_t> &params) const override {
    if (!params.empty())
      throw std::invalid_argument("Incorrect DistanceZDF params");
    return construct_displacement_functor(DISPLACEMENT_FUNCTION::DISTANCE_Z);
  }
};

void initialize_uf_registry(CreatorRegistry<UnaryFunctor> &ufr) {
  ufr.register_creator<IdentityUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::IDENTITY)]);
  ufr.register_creator<MinUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::MIN)]);
  ufr.register_creator<MaxUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::MAX)]);
  ufr.register_creator<LowerBoundUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::LOWER_BOUND)]);
  ufr.register_creator<UpperBoundUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::UPPER_BOUND)]);
  ufr.register_creator<InverseUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::INVERSE)]);
  ufr.register_creator<FactorUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::FACTOR)]);
  ufr.register_creator<OffsetUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::OFFSET)]);
  ufr.register_creator<ExponentialUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::EXPONENTIAL)]);
  ufr.register_creator<GaussianUFCreator>(
      UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::GAUSSIAN)]);
}

void initialize_df_registry(CreatorRegistry<DisplacementFunctor> &dfr) {
  dfr.register_creator<ConstantDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::CONSTANT)]);
  dfr.register_creator<DistanceDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::DISTANCE)]);
  dfr.register_creator<DisplacementXDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(
          DISPLACEMENT_FUNCTION::DISPLACEMENT_X)]);
  dfr.register_creator<DisplacementYDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(
          DISPLACEMENT_FUNCTION::DISPLACEMENT_Y)]);
  dfr.register_creator<DisplacementZDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(
          DISPLACEMENT_FUNCTION::DISPLACEMENT_Z)]);
  dfr.register_creator<DistanceXDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::DISTANCE_X)]);
  dfr.register_creator<DistanceYDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::DISTANCE_Y)]);
  dfr.register_creator<DistanceZDFCreator>(
      DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::DISTANCE_Z)]);
}
} // namespace sapi
