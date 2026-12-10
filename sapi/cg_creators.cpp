/*
 *  cg_creators.cpp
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

#include <cstdint>

#include "cg_creators.h"
#include "connection_generator.h"
#include "creator_registry.h"
#include "type_erasure_helpers.h"

/**
 * @file cg_creators.cpp
 * @brief The connection generator creator and the registration of the four
 * connection rules.
 *
 * One state-less creator template (`BaseGCCreator`) serves all rules: a rule
 * differs only by the `CONNECTION_RULE` value it sets, so the registry maps
 * each name of `CONNECTION_RULE_NAMES` (`pairwise_bernoulli`,
 * `pairwise_poisson`, `fixed_indegree`, `fixed_outdegree`) to the creator of
 * its rule. The creators expect no parameters (`create()` without parameter
 * vectors); the degree, the flags and the functors are set on the generator
 * afterward. The rules are documented in `ConnectionGenerator`; the fixed
 * degrees are drawn per rank pair, so the requested degree is reached only
 * with one MPI process.
 *
 * @ingroup connections
 */

namespace sapi {
/**
 * @brief Creator of the connection generator of one rule.
 *
 * @tparam method the connection rule of the created generators
 *
 * @ingroup connections
 */
template <CONNECTION_RULE method>
struct BaseGCCreator final : public StateLessCreator<ConnectionGenerator> {
  /**
   * @brief Creates a generator that has only its rule set.
   *
   * @return the connection generator, with `rule_` equal to `method` and every
   * other member at its default
   */
  ConnectionGenerator create() const override {
    ConnectionGenerator cg;
    cg.rule_ = method;
    return cg;
  }
};

void initialize_cg_registry(CreatorRegistry<ConnectionGenerator> &cgr) {
  cgr.register_creator<BaseGCCreator<CONNECTION_RULE::PAIRWISE_BERNOULLI>>(
      CONNECTION_RULE_NAMES[uint8_t(CONNECTION_RULE::PAIRWISE_BERNOULLI)]);
  cgr.register_creator<BaseGCCreator<CONNECTION_RULE::PAIRWISE_POISSON>>(
      CONNECTION_RULE_NAMES[uint8_t(CONNECTION_RULE::PAIRWISE_POISSON)]);
  cgr.register_creator<BaseGCCreator<CONNECTION_RULE::FIXED_IN_DEGREE>>(
      CONNECTION_RULE_NAMES[uint8_t(CONNECTION_RULE::FIXED_IN_DEGREE)]);
  cgr.register_creator<BaseGCCreator<CONNECTION_RULE::FIXED_OUT_DEGREE>>(
      CONNECTION_RULE_NAMES[uint8_t(CONNECTION_RULE::FIXED_OUT_DEGREE)]);
}
} // namespace sapi
