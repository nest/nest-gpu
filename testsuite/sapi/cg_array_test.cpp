/*
 *  cg_array_test.cpp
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

// A ConnectionGenerator cloned into a thread-aligned array reaches every
// OpenMP thread with its rule, connection count and initialized numeric
// functors intact, and a later clone replaces it. Serial.

#include "vp_interface.h"

#include "connection_generator.h"
#include "thread_aligned_array.h"

using namespace sapi;

namespace {

void test_manager() {
  TAArray<ConnectionGenerator> taa;
  {
    NumericFunctor cf;
    cf.df_.func_ = DISPLACEMENT_FUNCTION::DISTANCE;
    NFCollection cfc;
    cfc.weight_functor_ = cf;
    cfc.delay_functor_ = cf;
    cfc.probability_functor_ = cf;

    ConnectionGenerator cg;
    cg.rule_ = CONNECTION_RULE::PAIRWISE_BERNOULLI;
    cg.numeric_functors_ = cfc;
    taa.clone(cg);

#pragma omp parallel default(shared)
    {
      const auto item = taa.get_local_thread_item();
      assert(item->rule_ == CONNECTION_RULE::PAIRWISE_BERNOULLI &&
             item->numeric_functors_.weight_functor_.is_initialized() &&
             item->numeric_functors_.delay_functor_.is_initialized() &&
             item->numeric_functors_.probability_functor_.is_initialized() &&
             item->connection_counts_ == 0 && item->check_parameters());
    }

    cg.rule_ = CONNECTION_RULE::FIXED_IN_DEGREE;
    cg.connection_counts_ = 10;
    cg.numeric_functors_.probability_functor_ = NumericFunctor();
    taa.clone(cg);

#pragma omp parallel default(shared)
    {
      const auto item = taa.get_local_thread_item();
      assert(item->rule_ == CONNECTION_RULE::FIXED_IN_DEGREE &&
             item->numeric_functors_.weight_functor_.is_initialized() &&
             item->numeric_functors_.delay_functor_.is_initialized() &&
             !item->numeric_functors_.probability_functor_.is_initialized() &&
             item->connection_counts_ == 10 && item->check_parameters());
    }
  }

#pragma omp parallel default(shared)
  {
    const auto item = taa.get_local_thread_item();
    assert(item->rule_ == CONNECTION_RULE::FIXED_IN_DEGREE &&
           item->numeric_functors_.weight_functor_.is_initialized() &&
           item->numeric_functors_.delay_functor_.is_initialized() &&
           !item->numeric_functors_.probability_functor_.is_initialized() &&
           item->connection_counts_ == 10 && item->check_parameters());
  }
}

} // namespace

int main() {
  init_omp();
  test_manager();
  return 0;
}
