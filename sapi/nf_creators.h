/*
 *  nf_creators.h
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

#ifndef CF_CREATORS_H
#define CF_CREATORS_H

/**
 * @file nf_creators.h
 * @brief Registration of the unary and displacement functor creators.
 *
 * Declares the two functions that fill the registries the manager builds
 * numeric functors from (`construct_numeric_functor`). The creators and the
 * names and parameters they accept are documented in `nf_creators.cpp`.
 *
 * @ingroup functors
 */

#include "sapi_forward_declarations.h"

namespace sapi {
// Forward definition to algebraic_functors.h
struct UnaryFunctor;
struct DisplacementFunctor;

/**
 * @brief Registers a creator for each unary function, under the names of
 * `UNARY_FUNCTION_NAMES`.
 *
 * The registered names are `identity`, `min`, `max`, `lower_bound`,
 * `upper_bound`, `inverse`, `factor`, `offset`, `exponential` and `gaussian`.
 *
 * @param[in,out] ufr registry to fill, expected empty
 * @throws std::invalid_argument if a name is already registered
 */
void initialize_uf_registry(CreatorRegistry<UnaryFunctor> &ufr);
/**
 * @brief Registers a creator for each displacement function, under the names
 * of `DISPLACEMENT_FUNCTION_NAMES`.
 *
 * The registered names are `constant`, `distance`, `displacement_x`,
 * `displacement_y`, `displacement_z`, `distance_x`, `distance_y` and
 * `distance_z`.
 *
 * @param[in,out] dfr registry to fill, expected empty
 * @throws std::invalid_argument if a name is already registered
 */
void initialize_df_registry(CreatorRegistry<DisplacementFunctor> &dfr);
} // namespace sapi

#endif
