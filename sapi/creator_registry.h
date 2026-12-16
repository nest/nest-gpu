/*
 *  creator_registry.h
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

#ifndef CREATOR_REGISTRY_H
#define CREATOR_REGISTRY_H

/**
 * @defgroup registries Registries and creators
 * @brief String-keyed registries from which masks, functors, generators and
 * random engines are created by name.
 *
 * A `CreatorRegistry<RT>` maps a name to a stateless creator of `RT`. The
 * spatial manager holds a registry for masks, grid functors (target position
 * shifts, shifted origins and cached tiles), unary and displacement numeric
 * functors and connection generators, and the random manager holds one for
 * random engines (`rng_creators.h`). Each kind registers its creators once and
 * later looks them up by the name that the caller passes. The names of the
 * masks, functors, connection rules and random engines are among those that
 * `CAPI::get_parameter_names` lists for Python. The creator files
 * themselves (`mask_creators`, `gf*_creators`, `nf_*`, `cg_creators`,
 * `rng_creators`) stay in the groups of their topics.
 */

/**
 * @file creator_registry.h
 * @brief The string-keyed `CreatorRegistry` that holds creators by name.
 *
 * Holds `CreatorRegistry`, a template over the type `RT` that its creators
 * create. The creators derive from `StateLessCreator<RT>`
 * (`type_erasure_helpers.h`), so a registry owns one object per name and the
 * caller picks the `create` overload that takes the parameters of the object.
 *
 * @ingroup registries
 */

#include <algorithm>
#include <concepts>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Registry that owns one creator of `RT` per name.
 *
 * A name identifies a creator uniquely: registering it twice is an error, and
 * so is looking up a name that was never registered. The registry stores the
 * creators as `std::unique_ptr` and hands out only references, so it is
 * movable but its creators are never shared or copied. The names that the
 * registration sites use come from the constant name tables
 * (`TILE_SHAPE_NAMES`, `MASK_SHAPE_NAMES`, `CONNECTION_RULE_NAMES`,
 * the RNG names of `rng_names()` in `api_converters.cpp`, ...), which are the
 * valid parameter values in Python (see the group description).
 *
 * @tparam RT type that the registered creators create
 * @ingroup registries
 */
template <typename RT> class CreatorRegistry {
public:
  /** Creates an empty registry. */
  CreatorRegistry() noexcept = default;

  /** @cond */
  // The creators are owned by unique pointers and never shared
  CreatorRegistry(const CreatorRegistry &) = delete;
  /** @endcond */

  /** Move constructor, defaulted. */
  CreatorRegistry(CreatorRegistry &&) noexcept = default;

  /** Destroys the registry and its creators. */
  ~CreatorRegistry() noexcept = default;

  /** @cond */
  // See the copy constructor
  CreatorRegistry &operator=(const CreatorRegistry &) = delete;
  /** @endcond */

  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  CreatorRegistry &operator=(CreatorRegistry &&) noexcept = default;

  /**
   * @brief Registers a new creator of type `CT` under `name`.
   *
   * The registry constructs the creator with its default constructor.
   *
   * @tparam CT creator type, derived from `StateLessCreator<RT>`
   * @param[in,out] name name to register; moved into the registry unless it
   * is already registered
   * @throws std::invalid_argument if `name` is already registered. The
   * registry is unchanged then.
   */
  template <std::derived_from<StateLessCreator<RT>> CT>
  void register_creator(std::string &&name);

  /**
   * @brief Returns the creator registered under `name`.
   *
   * The message of the exception lists the registered names in sorted order,
   * so it does not depend on the hash order of the registry.
   *
   * @param name name of the creator
   * @return reference to the creator, valid as long as the registry lives
   * @throws std::invalid_argument if `name` is not registered; the message
   * holds `name` and all registered names, or says that none is registered.
   */
  const std::unique_ptr<StateLessCreator<RT>> &
  get_creator(const std::string &name) const;

protected:
  /** Creators by name. */
  std::unordered_map<std::string, std::unique_ptr<StateLessCreator<RT>>>
      registry_;
};

template <typename RT>
template <std::derived_from<StateLessCreator<RT>> CT>
inline void CreatorRegistry<RT>::register_creator(std::string &&name) {
  if (registry_.contains(name))
    throw std::invalid_argument(name + " is already registered");
  else
    registry_.emplace(std::move(name), std::make_unique<CT>());
}

template <typename RT>
inline const std::unique_ptr<StateLessCreator<RT>> &
CreatorRegistry<RT>::get_creator(const std::string &name) const {
  if (const auto it = registry_.find(name); it != registry_.end())
    return it->second;

  // Sorted, so the message does not depend on the hash order
  std::vector<std::string> names;
  names.reserve(registry_.size());
  for (const auto &entry : registry_)
    names.push_back(entry.first);
  std::ranges::sort(names);

  std::string message = "Unknown name \"" + name + "\"; ";
  if (names.empty()) {
    message += "no names are registered";
  } else {
    message += "registered names: " + names.front();
    for (auto it = names.cbegin() + 1; it != names.cend(); ++it)
      message += ", " + *it;
  }

  throw std::invalid_argument(message);
}
} // namespace sapi

#endif
