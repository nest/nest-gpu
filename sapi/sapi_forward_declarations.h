/*
 *  sapi_forward_declarations.h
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

#ifndef SAPI_FORWARD_DECLARATIONS_H
#define SAPI_FORWARD_DECLARATIONS_H

/**
 * @file sapi_forward_declarations.h
 *
 * The `Coordinate` concept, the inline-storage aliases and the forward
 * declarations that let the headers of the spatial API refer to each other's
 * templates.
 *
 * Holds the `Coordinate` requirement on `CoordT`, the `InplaceVector` aliases
 * of tile and mask storage (their capacities are in `sapi_config.h`), the
 * `RNGResult` requirement of the type-erased random engine and its alias
 * `AnyRNG`. The classes only declared here are documented at their
 * definitions.
 *
 * @ingroup configuration
 */

#include <concepts>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "inplace_vector.h"
#include "sapi_config.h"

namespace sapi {
/**
 * @brief Interface shared by `Coord2D` and `Coord3D`, required from every
 * `CoordT`.
 *
 * Dimension-agnostic code depends on the coordinate types only through this
 * concept (`CoordT`, `CoordT::D`, the generic operators and helpers); only the
 * dimension-specific layer calls a 2D- or 3D-specific primitive. The types are
 * in `coordinates.h`, which static-asserts the concept for both. The `*_vec`
 * members read or write `D` consecutive values and advance the caller's
 * iterator by `D`, which a concept cannot express.
 *
 * @tparam C candidate coordinate type
 * @see Coord2D
 * @see Coord3D
 * @ingroup geometry
 */
template <typename C>
concept Coordinate =
    std::default_initializable<C> && std::is_trivially_copyable_v<C> &&
    requires(const C c, const space_t s,
             std::vector<space_t>::const_iterator read_space_it,
             std::vector<space_t>::iterator write_space_it,
             std::vector<uint64_t>::const_iterator read_uint_it,
             std::vector<uint64_t>::iterator write_uint_it) {
      { C::D } -> std::convertible_to<dim_t>;
      { c + c } -> std::same_as<C>;
      { c + s } -> std::same_as<C>;
      { c - c } -> std::same_as<C>;
      { c - s } -> std::same_as<C>;
      { c * c } -> std::same_as<C>;
      { c * s } -> std::same_as<C>;
      { c / c } -> std::same_as<C>;
      { c / s } -> std::same_as<C>;
      { c == c } -> std::convertible_to<bool>;
      { c.is_null() } -> std::convertible_to<bool>;
      { c.negative() } -> std::same_as<C>;
      { c.sum() } -> std::same_as<space_t>;
      { c.component(dim_t{}) } -> std::same_as<space_t>;
      { c.product() } -> std::same_as<space_t>;
      { c.to_string() } -> std::same_as<std::string>;
      { c.copy_to_vec(write_space_it) } -> std::same_as<void>;
      { c.bit_copy_to_vec(write_uint_it) } -> std::same_as<void>;
      { C::copy_from_vec(read_space_it) } -> std::same_as<C>;
      { C::bit_copy_from_vec(read_uint_it) } -> std::same_as<C>;
    };

/**
 * @brief Inline storage of the vertices of a tile.
 *
 * Capacity `MAX_TILE_VERTICES` of the dimension, so a tile of any shape needs
 * no allocation.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup configuration
 */
template <Coordinate CoordT>
using TileVertices = InplaceVector<CoordT, MAX_TILE_VERTICES<CoordT::D>>;
/**
 * @brief Inline storage of the helper vectors of a tile (edges and cell
 * edges).
 *
 * Capacity `MAX_TILE_HELPER_VECTORS` of the dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup configuration
 */
template <Coordinate CoordT>
using TileHelperVectors =
    InplaceVector<CoordT, MAX_TILE_HELPER_VECTORS<CoordT::D>>;
/**
 * @brief Inline storage of the helper scalars of a tile.
 *
 * Capacity `MAX_TILE_HELPER_SCALARS` of the dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup configuration
 */
template <Coordinate CoordT>
using TileHelperScalars =
    InplaceVector<space_t, MAX_TILE_HELPER_SCALARS<CoordT::D>>;

/**
 * @brief Inline storage of the helper vectors of a mask.
 *
 * Capacity `MAX_MASK_HELPER_VECTORS` of the dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup configuration
 */
template <Coordinate CoordT>
using MaskHelperVectors =
    InplaceVector<CoordT, MAX_MASK_HELPER_VECTORS<CoordT::D>>;
/**
 * @brief Inline storage of the helper scalars of a mask.
 *
 * Capacity `MAX_MASK_HELPER_SCALARS` of the dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup configuration
 */
template <Coordinate CoordT>
using MaskHelperScalars =
    InplaceVector<space_t, MAX_MASK_HELPER_SCALARS<CoordT::D>>;

/**
 * @brief Result types of the random engines that `AnyRNG_T` supports:
 * `uint32_t` and `uint64_t`.
 *
 * @tparam RT candidate result type
 * @ingroup configuration
 */
template <typename RT>
concept RNGResult = std::same_as<RT, uint32_t> || std::same_as<RT, uint64_t>;

// Forward declaration, defined in tile.h
template <Coordinate CoordT> struct Tile;

// Forward declaration, defined in bounding_box.h
template <Coordinate CoordT> struct BoundingBox;

// Forward declarations, defined in mask.h and mask_collection.h
template <Coordinate CoordT> struct Mask;
template <Coordinate CoordT> struct MaskCollection;

// Forward declarations, defined in coordinates.h
template <Coordinate CoordT> struct Displacement;
template <Coordinate CoordT> struct CircumscribedRadius;

// Forward declarations, defined in grid_functors.h
template <Coordinate CoordT> struct GridTargetPositionShifts;
template <Coordinate CoordT> struct ShiftedOriginCreator;
template <Coordinate CoordT> struct CachedTileCreator;

// Forward declarations, defined in type_erasure_helpers.h and
// creator_registry.h
template <typename RT> struct StateLessCreator;
template <typename RT> class CreatorRegistry;

// Forward declarations, defined in vp_interface.h
template <typename T> struct OmpLock;
template <typename T> struct OmpLockGuard;

// Forward declaration, defined in thread_aligned_array.h
template <typename T>
  requires std::is_copy_constructible_v<T>
class TAArray;

// Forward declaration, defined in type_erasure_helpers.h
template <RNGResult RT> class AnyRNG_T;
/**
 * @brief The type-erased random engine used throughout the spatial API.
 *
 * `AnyRNG_T` with the result type `rng_bits_t`.
 *
 * @ingroup configuration
 */
using AnyRNG = AnyRNG_T<rng_bits_t>;
} // namespace sapi

#endif
