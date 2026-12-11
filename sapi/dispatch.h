/*
 *  dispatch.h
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

#ifndef DISPATCH_H
#define DISPATCH_H

/**
 * @file dispatch.h
 * @brief Compile-time dispatch on runtime values.
 *
 * Holds `dispatch_bools`, which turns runtime flags into template arguments so
 * that the selected code is compiled without the branch. Callers include
 * `connection_generator.h`, `node_creation.h`, `mask_tile_processing.h` and
 * `spatial_communication.h`.
 *
 * @ingroup runtime
 */

#include <utility>

namespace sapi {
/**
 * @brief Calls the template call operator of `f` with the given bools as
 * template arguments (end of the recursion).
 *
 * @tparam Bs bool values collected so far, in order
 * @tparam F type of the callable
 * @param f callable with a templated `operator()<Bs...>()`, usually a
 * template lambda
 * @return what the call returns
 * @see dispatch_bools
 */
template <bool... Bs, typename F> inline decltype(auto) dispatch_bools(F &&f) {
  return std::forward<F>(f).template operator()<Bs...>();
}

/**
 * @brief Turns runtime bools into template arguments.
 *
 * Calls `f.template operator()<b0, b1, ...>()` with the values of the bools,
 * in order. Each bool doubles the number of instantiations: every combination
 * is compiled, so `f` is called with one of `2^n` template argument lists. The
 * instantiations must return the same type, or types with a common type,
 * because the choice is a runtime conditional expression.
 *
 * @tparam Bs bool values already chosen; empty for the first call
 * @tparam F type of the callable
 * @tparam Rest types of the remaining bools, each convertible to `bool`
 * @param f callable with a templated `operator()<bool...>()`, usually a
 * template lambda
 * @param b first bool to turn into a template argument
 * @param rest remaining bools, in order
 * @return what the selected call of `f` returns
 */
template <bool... Bs, typename F, typename... Rest>
inline decltype(auto) dispatch_bools(F &&f, const bool b, const Rest... rest) {
  return b ? dispatch_bools<Bs..., true>(std::forward<F>(f), rest...)
           : dispatch_bools<Bs..., false>(std::forward<F>(f), rest...);
}
} // namespace sapi

#endif
