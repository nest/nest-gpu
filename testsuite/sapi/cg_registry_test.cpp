/*
 *  cg_registry_test.cpp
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

// The connection generator registry creates the pairwise Bernoulli, pairwise
// Poisson, fixed in-degree and fixed out-degree generators by name, each with
// the matching rule. Serial.

#include "cg_creators.h"
#include "connection_generator.h"
#include "creator_registry.h"
#include "type_erasure_helpers.h"

using namespace sapi;

int main() {
  CreatorRegistry<ConnectionGenerator> cgr;

  initialize_cg_registry(cgr);

  auto cg = cgr.get_creator("pairwise_bernoulli")->create();
  assert(cg.rule_ == CONNECTION_RULE::PAIRWISE_BERNOULLI);

  cg = cgr.get_creator("pairwise_poisson")->create();
  assert(cg.rule_ == CONNECTION_RULE::PAIRWISE_POISSON);

  cg = cgr.get_creator("fixed_indegree")->create();
  assert(cg.rule_ == CONNECTION_RULE::FIXED_IN_DEGREE);

  cg = cgr.get_creator("fixed_outdegree")->create();
  assert(cg.rule_ == CONNECTION_RULE::FIXED_OUT_DEGREE);

  return 0;
}
