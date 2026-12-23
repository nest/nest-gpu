/*
 *  rng_creators.h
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

#ifndef RNG_CREATORS_H
#define RNG_CREATORS_H

/**
 * @file rng_creators.h
 * @brief Registration of the random engines by name.
 *
 * Declares `initialize_rng_registry`, which fills a `CreatorRegistry` of
 * type-erased engines (`AnyRNG_T`) with the engines of one result width. The
 * `RandomManager` calls the overload for `AnyRNG` (the width `rng_bits_t`) and
 * selects an engine by one of the names of the table that matches the width
 * (`RNG_NAMES_32BIT` for a 32-bit `rng_bits_t`; the 64-bit overload and
 * `RNG_NAMES_64BIT` serve a 64-bit `rng_bits_t`; `enum_store.h`).
 *
 * @ingroup runtime
 */

#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Registers the 32-bit random engines in a registry.
 *
 * Names and engines (`RNG32`): `"pcg"` is `pcg32_k1024_fast`; `"fake"` is a
 * counter that returns 0, 1, 2, ... and restarts at 0 when seeded, whatever
 * the seed, for tests; `"mersenne_twister"` is `std::mt19937` through
 * `std::independent_bits_engine`, which takes its 32 output bits and gives
 * `std::uint32_t` results.
 *
 * @param anr registry to fill
 * @throws std::invalid_argument if one of the names is already registered
 * @see RandomManager
 */
void initialize_rng_registry(CreatorRegistry<AnyRNG_T<uint32_t>> &anr);

/**
 * @brief Registers the 64-bit random engines in a registry.
 *
 * Names and engines (`RNG64`): `"pcg"` is `pcg64_k1024_fast`;
 * `"mersenne_twister"` is `std::mt19937_64`; `"fake"` is the counter engine
 * of the 32-bit overload with 64-bit results.
 *
 * @param anr registry to fill
 * @throws std::invalid_argument if one of the names is already registered
 * @see RandomManager
 */
void initialize_rng_registry(CreatorRegistry<AnyRNG_T<uint64_t>> &anr);
} // namespace sapi

#endif
