/*
 *  cg_creators.h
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

#ifndef CG_CREATORS_H
#define CG_CREATORS_H

/**
 * @file cg_creators.h
 * @brief Registration of the connection generator creators.
 *
 * Declares the function that fills the registry the manager creates its
 * `ConnectionGenerator` from, by the name of the connection rule. The creators
 * are in `cg_creators.cpp`.
 *
 * @ingroup connections
 */

#include "sapi_forward_declarations.h"

namespace sapi {
// Forward definition to connection_generator.h
struct ConnectionGenerator;

/**
 * @brief Registers a creator for each connection rule, under the names of
 * `CONNECTION_RULE_NAMES`.
 *
 * The registered names are `pairwise_bernoulli`, `pairwise_poisson`,
 * `fixed_indegree` and `fixed_outdegree`; see `ConnectionGenerator` for what
 * each rule does. The creators take no parameters: they only set the rule.
 * The manager sets the other members of the generator from its
 * `ConnectionParameters` (`connection_counts_`, `allow_self_connections_`,
 * `allow_multiplicity_`, `partition_connections_` and the functors).
 *
 * @param[in,out] cgr registry to fill, expected empty
 * @throws std::invalid_argument if a name is already registered
 */
void initialize_cg_registry(CreatorRegistry<ConnectionGenerator> &cgr);
} // namespace sapi

#endif
