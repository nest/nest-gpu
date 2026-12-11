/*
 *  type_erasure_helpers.h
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

#ifndef TYPE_ERASURE_HELPERS_H
#define TYPE_ERASURE_HELPERS_H

/**
 * @file type_erasure_helpers.h
 * @brief Bases and wrappers that erase the concrete type of registered
 * creators and random engines.
 *
 * Holds `StateLessCreator`, the base of every creator registered by name in a
 * `CreatorRegistry`, and `AnyRNG_T` (with `RNGConcept` and `RNGModel`), which
 * holds any random engine behind one type so that the engines can be chosen by
 * name at run time. It also holds `uniform_int_type`, which maps integer types
 * to the types `std::uniform_int_distribution` accepts. The `AnyRNG` alias for
 * the engine of the configured result width is in
 * `sapi_forward_declarations.h`.
 *
 * @ingroup configuration
 */

#include <concepts>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Integer type to declare a `std::uniform_int_distribution` with, for
 * results used as the integer type `T`.
 *
 * `std::uniform_int_distribution` only accepts `short`, `int`, `long`,
 * `long long` and their unsigned versions. This primary template leaves the
 * type unchanged; the specializations map the two 8-bit types to the closest
 * accepted type. Other integer types (`tileidx_t`, `count_t`, 32-bit types)
 * are used directly.
 *
 * @tparam T integer type the results are used as
 *
 * @ingroup configuration
 */
template <std::integral T> struct uniform_int_type {
  using type = T; /**< The type itself. */
};

/**
 * @brief Specialization for `signed char` (`int8_t`): the type is `short`.
 *
 * @ingroup configuration
 */
template <> struct uniform_int_type<signed char> {
  using type = short; /**< Closest accepted type. */
};

/**
 * @brief Specialization for `unsigned char` (`uint8_t`): the type is
 * `unsigned short`.
 *
 * @ingroup configuration
 */
template <> struct uniform_int_type<unsigned char> {
  using type = unsigned short; /**< Closest accepted type. */
};

/**
 * @brief Shorthand for `uniform_int_type<T>::type`.
 *
 * @tparam T integer type the results are used as
 *
 * @ingroup configuration
 */
template <std::integral T>
using uniform_int_type_t = typename uniform_int_type<T>::type;

/**
 * @brief Base of every creator registered in a `CreatorRegistry`: a creator
 * with no state that builds an `RT` from zero to three parameter vectors.
 *
 * A derived creator overrides the overload whose number of parameter vectors
 * it takes. The default of each overload throws `std::runtime_error`, so
 * calling a creator with a number of vectors it does not support is an error.
 *
 * @tparam RT type the creator builds
 *
 * @ingroup configuration
 */
template <typename RT> struct StateLessCreator {
  /** Creates a creator. */
  StateLessCreator() noexcept = default;

  /** @cond */
  // Polymorphic base: a copy through it would slice, and the registries own
  // their creators through unique pointers, which are never copied
  StateLessCreator(const StateLessCreator &) = delete;
  /** @endcond */

  /** Destroys the creator. */
  virtual ~StateLessCreator() noexcept = default;

  /** @cond */
  StateLessCreator &operator=(const StateLessCreator &) = delete;
  /** @endcond */

protected:
  // Only a derived creator moves its (empty) base, so a move cannot slice
  /** Move constructor, defaulted; for derived creators. */
  StateLessCreator(StateLessCreator &&) noexcept = default;

  /**
   * @brief Move assignment, defaulted; for derived creators.
   *
   * @return this object
   */
  StateLessCreator &operator=(StateLessCreator &&) noexcept = default;

public:
  /**
   * @brief Creates an `RT` without parameters.
   *
   * @return The new object.
   * @throws std::runtime_error unless overridden.
   */
  virtual RT create() const;

  /**
   * @brief Creates an `RT` from one parameter vector of parameter values.
   *
   * @return The new object.
   * @throws std::runtime_error unless overridden.
   */
  virtual RT create(const std::vector<space_t> &) const;

  /**
   * @brief Creates an `RT` from two parameter vectors, given in order.
   *
   * @return The new object.
   * @throws std::runtime_error unless overridden.
   */
  virtual RT create(const std::vector<space_t> &,
                    const std::vector<space_t> &) const;

  /**
   * @brief Creates an `RT` from three parameter vectors, given in order.
   *
   * @return The new object.
   * @throws std::runtime_error unless overridden.
   */
  virtual RT create(const std::vector<space_t> &, const std::vector<space_t> &,
                    const std::vector<space_t> &) const;
};

template <typename RT> inline RT StateLessCreator<RT>::create() const {
  throw std::runtime_error("Undefined creation method for state-less creator");
}

template <typename RT>
inline RT StateLessCreator<RT>::create(const std::vector<space_t> &) const {
  throw std::runtime_error("Undefined creation method for state-less creator");
}

template <typename RT>
inline RT StateLessCreator<RT>::create(const std::vector<space_t> &,
                                       const std::vector<space_t> &) const {
  throw std::runtime_error("Undefined creation method for state-less creator");
}

template <typename RT>
inline RT StateLessCreator<RT>::create(const std::vector<space_t> &,
                                       const std::vector<space_t> &,
                                       const std::vector<space_t> &) const {
  throw std::runtime_error("Undefined creation method for state-less creator");
}

/**
 * @brief Interface of a type-erased random engine that returns `RT`.
 *
 * Implemented by `RNGModel`; used through `AnyRNG_T`.
 *
 * @tparam RT result type of the engine
 *
 * @ingroup configuration
 */
template <typename RT> struct RNGConcept {
  /** Creates the base of an engine. */
  RNGConcept() noexcept = default;

  /** @cond */
  // Polymorphic base: a copy or a move through it would slice (engines are
  // copied by `clone`)
  RNGConcept(const RNGConcept &) = delete;
  RNGConcept(RNGConcept &&) = delete;
  /** @endcond */

  /** Destroys the engine. */
  virtual ~RNGConcept() noexcept = default;

  /** @cond */
  // Polymorphic base: see the constructors
  RNGConcept &operator=(const RNGConcept &) = delete;
  RNGConcept &operator=(RNGConcept &&) = delete;
  /** @endcond */

  /**
   * @brief Copies the engine with its current state.
   *
   * @return A new engine of the same concrete type and state.
   */
  virtual std::unique_ptr<RNGConcept<RT>> clone() const = 0;

  /**
   * @brief Seeds the engine.
   *
   * @param seeds seed values
   */
  virtual void seed(const std::initializer_list<rng_seed_t> &seeds) = 0;

  /**
   * @brief Draws the next random value.
   *
   * @return The value.
   */
  virtual RT operator()() = 0;
};

/**
 * @brief Holds a concrete random engine behind the `RNGConcept` interface.
 *
 * @tparam RNG engine type, with a `result_type` member and a `noexcept` copy
 * constructor
 *
 * @ingroup configuration
 */
template <typename RNG>
  requires std::is_nothrow_copy_constructible_v<RNG>
class RNGModel final : public RNGConcept<typename RNG::result_type> {
public:
  /** Result type of the engine. */
  using result_type = typename RNG::result_type;

  /** @cond */
  // The model needs an engine; it is held through a pointer to its base and
  // copied by `clone`, so it is neither copied nor moved
  RNGModel() = delete;
  RNGModel(const RNGModel &) = delete;
  RNGModel(RNGModel &&) = delete;
  /** @endcond */

  /** Destroys the model and its engine. */
  ~RNGModel() noexcept = default;

  /**
   * @brief Copies the given engine, with its state, into the model.
   *
   * @param engine engine to copy
   */
  RNGModel(const RNG &) noexcept;

  /** @cond */
  // See the constructors
  RNGModel &operator=(const RNGModel &) = delete;
  RNGModel &operator=(RNGModel &&) = delete;
  /** @endcond */

  /**
   * @brief Seeds the engine with a 256-bit seed sequence mixed from `seeds`.
   *
   * The sequence is a `randutils::auto_seed_256` built from the given values.
   * Defined in `rng_creators.cpp`, which is therefore the only unit that can
   * create an `RNGModel`.
   *
   * @param seeds seed values
   */
  void seed(const std::initializer_list<rng_seed_t> &seeds) override;

  /** @copydoc RNGConcept::operator()() */
  result_type operator()() override;

  /** @copydoc RNGConcept::clone() */
  std::unique_ptr<RNGConcept<result_type>> clone() const override;

protected:
  RNG engine_; /**< The engine. */
};

template <typename RNG>
  requires std::is_nothrow_copy_constructible_v<RNG>
inline RNGModel<RNG>::RNGModel(const RNG &engine) noexcept : engine_(engine) {}

template <typename RNG>
  requires std::is_nothrow_copy_constructible_v<RNG>
inline typename RNG::result_type RNGModel<RNG>::operator()() {
  return engine_();
}

template <typename RNG>
  requires std::is_nothrow_copy_constructible_v<RNG>
inline std::unique_ptr<RNGConcept<typename RNG::result_type>>
RNGModel<RNG>::clone() const {
  return std::make_unique<RNGModel>(engine_);
}

/**
 * @brief Type-erased random engine that returns `RT`: it holds any engine
 * with that result type, so engines can be chosen by name at run time.
 *
 * It satisfies `std::uniform_random_bit_generator`: it has `result_type`,
 * static `min()` and `max()` (the full range of `RT`) and `operator()`, so
 * it works with the standard distributions. It owns its engine; copying it
 * clones the engine with its state. The default constructor and both
 * assignments are deleted (the members are const), so replace an engine by
 * constructing a new one. The defaulted move constructor is defined as deleted
 * by the const members, so a move falls back to the copy constructor.
 *
 * @tparam RT result type, `uint32_t` or `uint64_t`
 *
 * @ingroup configuration
 */
template <RNGResult RT> class AnyRNG_T {
public:
  /** Result type of the engine. */
  using result_type = RT;

  /**
   * @brief Wraps a copy of the given engine, with its state.
   *
   * @tparam RNG engine type, with `result_type` equal to `RT`
   * @param engine engine to copy
   */
  template <typename RNG>
    requires std::same_as<typename RNG::result_type, RT>
  AnyRNG_T(const RNG &);

  /** @cond */
  // An engine always exists, so there is no empty state
  AnyRNG_T() = delete;
  /** @endcond */

  // Copying is used on purpose: `TAArray::clone` copies one model engine per
  // thread
  /**
   * @brief Copies the engine of the given `AnyRNG_T` with its current state.
   *
   * @param any_rng engine to copy
   */
  AnyRNG_T(const AnyRNG_T &);

  /** @cond */
  // Defined as deleted by the const members, so a move uses the copy
  AnyRNG_T(AnyRNG_T &&) = default;
  /** @endcond */

  /** Destroys the engine. */
  ~AnyRNG_T() noexcept = default;

  /** @cond */
  // The const members cannot be reassigned; an engine is replaced by
  // constructing a new one
  AnyRNG_T &operator=(const AnyRNG_T &) = delete;
  AnyRNG_T &operator=(AnyRNG_T &&) = delete;
  /** @endcond */

  /**
   * @brief Smallest value `operator()` can return.
   *
   * @return 0.
   */
  constexpr static RT min();

  /**
   * @brief Largest value `operator()` can return.
   *
   * @return The largest value of `RT`.
   */
  constexpr static RT max();

  /**
   * @brief Seeds the engine.
   *
   * @param seeds seed values
   */
  void seed(const std::initializer_list<rng_seed_t> &seeds);

  /**
   * @brief Draws the next random value.
   *
   * @return The value.
   */
  RT operator()();

protected:
  const std::unique_ptr<RNGConcept<RT>> rng_; /**< Owned engine. */
  RNGConcept<RT> *const ptr_; /**< Pointer to the owned engine, for calls. */
};

template <RNGResult RT>
template <typename RNG>
  requires std::same_as<typename RNG::result_type, RT>
inline AnyRNG_T<RT>::AnyRNG_T(const RNG &engine)
    : rng_(std::make_unique<RNGModel<RNG>>(engine)), ptr_(rng_.get()) {}

template <RNGResult RT>
inline AnyRNG_T<RT>::AnyRNG_T(const AnyRNG_T &any_rng)
    : rng_(any_rng.ptr_->clone()), ptr_(rng_.get()) {}

template <RNGResult RT> constexpr inline RT AnyRNG_T<RT>::min() { return 0; }

template <RNGResult RT> constexpr inline RT AnyRNG_T<RT>::max() {
  return std::numeric_limits<RT>::max();
}

template <RNGResult RT>
inline void AnyRNG_T<RT>::seed(const std::initializer_list<rng_seed_t> &seeds) {
  ptr_->seed(seeds);
}

template <RNGResult RT> inline RT AnyRNG_T<RT>::operator()() {
  return ptr_->operator()();
}
} // namespace sapi

#endif
