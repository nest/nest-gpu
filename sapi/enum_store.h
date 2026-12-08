/*
 *  enum_store.h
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

#ifndef ENUM_STORE_H
#define ENUM_STORE_H

/**
 * @file enum_store.h
 * @brief Free-standing header holding every namespace-level SAPI enumeration
 * and its name table.
 *
 * Any header or source file can include it without pulling in other
 * dependencies. An enumeration with a registry or Python name has a
 * `*_NAMES` array indexed by the enumerator value; the names are the strings
 * used from Python and in the creator registries. Enumerators that mean
 * something per dimension say so in their documentation, and only the
 * dimension-aware layer uses them. New enumerators are appended, so the values
 * of the existing ones stay stable (they index the name tables and cross the C
 * boundary).
 *
 * @ingroup configuration
 */

#include <cstddef>
#include <cstdint>

namespace sapi {
/**
 * @brief Shape of the tiles of a grid.
 *
 * The 2D shapes come first and the 3D shapes are appended, so the values of the
 * 2D shapes stay. The 3D shapes are right prisms: the 2D faces (rectangle,
 * triangle, hexagon) extruded along a height edge. Names are in
 * `TILE_SHAPE_NAMES`.
 *
 * @ingroup configuration
 */
enum class TILE_SHAPE : uint8_t {
  RECTANGLE,        /**< 2D rectangle. */
  TRIANGLE,         /**< 2D triangle. */
  HEXAGON,          /**< 2D hexagon. */
  BOX,              /**< 3D box: the rectangle extruded into a right prism. */
  TRIANGULAR_PRISM, /**< 3D prism over the triangle. */
  HEXAGONAL_PRISM,  /**< 3D prism over the hexagon. */
  NULL_TS           /**< Count of shapes, sizes `TILE_SHAPE_NAMES`; not a
                       valid shape. */
};

/**
 * @brief Names of the tile shapes, as used from Python, indexed by the
 * `TILE_SHAPE` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const
    TILE_SHAPE_NAMES[uint8_t(TILE_SHAPE::NULL_TS)] = {
        "rectangle", "triangle",         "hexagon",
        "box",       "triangular_prism", "hexagonal_prism"};

/**
 * @brief Number of sub-tiles produced by one split of each tile shape.
 *
 * It is the radix of every split level in the leaf numbering, so the split
 * functions, the leaf count and the per-level branches of each dimension's
 * layer must all use these values. The counts are per level: a hexagon splits
 * into 6 triangles at its first level, so its deeper levels use
 * `TRIANGLE_SPLITS`. A prism splits its face as in 2D and halves its height;
 * a hexagonal prism splits into 12 triangular prisms at its first level, so
 * its deeper levels use `TRIANGULAR_PRISM_SPLITS`. The enumerators are the
 * counts themselves, not indexes.
 *
 * @ingroup configuration
 */
enum class TILE_SPLITS : uint8_t {
  RECTANGLE_SPLITS = 4,        /**< Rectangle: 4 rectangles per level. */
  TRIANGLE_SPLITS = 2,         /**< Triangle: 2 triangles per level. */
  HEXAGON_SPLITS = 6,          /**< Hexagon: 6 triangles at the first level. */
  BOX_SPLITS = 8,              /**< Box: 8 boxes per level. */
  TRIANGULAR_PRISM_SPLITS = 4, /**< Triangular prism: 4 prisms per level. */
  HEXAGONAL_PRISM_SPLITS = 12  /**< Hexagonal prism: 12 triangular prisms at
                                  the first level. */
};

/**
 * @brief Role of a grid tile in the local rank's split, which decides whether
 * and how `split_tiles_in_grid` splits it.
 *
 * A tile that neighbors several owned tiles would be reached once per owned
 * tile, so every position gets its role before any split task is spawned:
 * each tile is then split by exactly one task. An owned tile keeps its role
 * even when it also neighbors another owned tile.
 *
 * @ingroup configuration
 */
enum class SPLIT_ROLE : uint8_t {
  NONE,     /**< Neither owned nor a neighbor of an owned tile: not split. */
  NEIGHBOR, /**< In the wrapped neighborhood of an owned tile but not owned:
               split into its sub-tile tree, without the flat list of
               leaves. */
  OWNED     /**< Owned by the local rank: split with the flat list of leaves,
               which holds its nodes. */
};

/**
 * @brief Shape of a connection mask.
 *
 * The 2D shapes come first, then the 3D ones; a shape is registered only for
 * its dimension. Names are in `MASK_SHAPE_NAMES`.
 *
 * Every convex shape must contain its anchor: the anchor-in-tile accept and
 * the all-vertices-in FULL conclusion rely on it. A non-convex shape (the
 * annulus and the spherical shell) answers through `coord_in_nonconvex_mask`
 * and its own tile tests instead. The per-pair `coord_in_mask` dispatchers
 * switch over the convex shapes only, because a fifth case in them would cost a
 * jump table on the per-pair path.
 *
 * @ingroup configuration
 */
enum class MASK_SHAPE : uint8_t {
  CIRCULAR,        /**< 2D disk. */
  ELLIPTICAL,      /**< 2D ellipse. */
  PARALLELOGRAM,   /**< 2D parallelogram. */
  TRIANGULAR,      /**< 2D triangle. */
  ANNULAR,         /**< 2D annulus (non-convex, centered on its anchor). */
  SPHERICAL,       /**< 3D ball. */
  ELLIPSOIDAL,     /**< 3D ellipsoid. */
  PARALLELEPIPED,  /**< 3D parallelepiped. */
  TETRAHEDRAL,     /**< 3D tetrahedron. */
  SPHERICAL_SHELL, /**< 3D spherical shell (non-convex, centered on its
                      anchor). */
  NULL_MS          /**< Count of shapes, sizes `MASK_SHAPE_NAMES`; not a valid
                      shape. */
};

/**
 * @brief Names of the mask shapes, as used from Python, indexed by the
 * `MASK_SHAPE` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const
    MASK_SHAPE_NAMES[uint8_t(MASK_SHAPE::NULL_MS)] = {
        "circular",    "elliptical",     "parallelogram", "triangular",
        "annular",     "spherical",      "ellipsoidal",   "parallelepiped",
        "tetrahedral", "spherical_shell"};

/**
 * @brief How much of a tile a mask covers.
 *
 * @ingroup configuration
 */
enum class OVERLAP_LEVEL : uint8_t {
  NONE,    /**< The mask and the tile do not meet. */
  PARTIAL, /**< The mask meets the tile but does not cover all of it. */
  FULL     /**< The mask covers the whole tile. */
};

/**
 * @brief How the nodes of a population are distributed, over the tiles of the
 * grid and then over the leaves of each tile.
 *
 * The mode applies at two levels, each drawing node counts:
 * - over the grid (`distribute_node_counts_in_grid` in `node_creation.h`),
 *   which gives each tile its node count;
 * - within a tile (`distribute_node_counts_in_tiles`), which gives each leaf
 *   of the tile's split tree its share of the tile's nodes.
 *
 * Names are in `DISTRIBUTION_MODE_NAMES`.
 *
 * @ingroup configuration
 */
enum class DISTRIBUTION_MODE : uint8_t {
  /**
   * Over the grid, each node draws its grid position per dimension, over all
   * tiles of the grid. Within a tile, each node draws one child at every
   * level of the tile tree (one draw per split level, with that level's
   * branch count), which together name its leaf.
   */
  FREE,
  /**
   * Each node draws a bin uniformly: over the grid a tile of the set (all
   * tiles if no set is given), within a tile one of its leaves.
   */
  SQUEEZED,
  /**
   * Every bin (tile, or leaf within a tile) gets the same count, plus one for
   * a random subset of distinct bins that takes the remainder. Over the grid
   * it is the only mode for a large number of nodes.
   */
  BALANCED,
  NULL_DM /**< Count of modes, sizes `DISTRIBUTION_MODE_NAMES`; not a valid
             mode. */
};

/**
 * @brief Names of the distribution modes, as used from Python, indexed by the
 * `DISTRIBUTION_MODE` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const DISTRIBUTION_MODE_NAMES[uint8_t(
    DISTRIBUTION_MODE::NULL_DM)] = {"free", "squeezed", "balanced"};

/**
 * @brief Rule that decides which of the candidate source-target pairs inside
 * the mask become connections.
 *
 * Names are in `CONNECTION_RULE_NAMES`.
 *
 * @ingroup configuration
 */
enum class CONNECTION_RULE : uint8_t {
  PAIRWISE_BERNOULLI, /**< Each pair connects with a probability. */
  PAIRWISE_POISSON,   /**< Each pair draws its number of connections from a
                         Poisson distribution. */
  FIXED_IN_DEGREE,    /**< Every target gets a fixed number of incoming
                         connections from each source rank. */
  FIXED_OUT_DEGREE,   /**< Every source gets a fixed number of outgoing
                         connections to each target rank. */
  NULL_CM             /**< Count of rules, sizes `CONNECTION_RULE_NAMES`; not
                         a valid rule. */
};

/**
 * @brief Names of the connection rules, as used from Python, indexed by the
 * `CONNECTION_RULE` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const CONNECTION_RULE_NAMES[uint8_t(
    CONNECTION_RULE::NULL_CM)] = {"pairwise_bernoulli", "pairwise_poisson",
                                  "fixed_indegree", "fixed_outdegree"};

/**
 * @brief Function of one real value `x` that a `UnaryFunctor` applies; it has
 * up to two parameters, `var_[0]` and `var_[1]`.
 *
 * Names are in `UNARY_FUNCTION_NAMES`.
 *
 * @note The stored parameters are those of the formulas below. For most
 * functions they are the user's parameters as given; the exponential and the
 * Gaussian creators transform them once, so that the functor evaluates a
 * single product inside `exp` on every call:
 * - `EXPONENTIAL` takes the scale `beta` (not almost zero) and stores
 *   `var_[0] = -1/beta`, giving `exp(-x/beta)`;
 * - `GAUSSIAN` takes the mean `mu` and the standard deviation `sigma` (`sigma`
 *   squared not almost zero) and stores `var_[0] = -mu` and
 *   `var_[1] = -1/(2 sigma^2)`, giving `exp(-(x - mu)^2 / (2 sigma^2))`.
 *
 * @see ExponentialUFCreator, GaussianUFCreator and the other unary function
 * creators in `nf_creators.cpp`
 * @ingroup configuration
 */
enum class UNARY_FUNCTION : uint8_t {
  IDENTITY,    /**< `x`; no parameter. */
  MIN,         /**< `min(x, var_[0])`. */
  MAX,         /**< `max(x, var_[0])`. */
  LOWER_BOUND, /**< `var_[1]` if `x` is at most `var_[0]` (tolerant
                  comparison), else `x`. */
  UPPER_BOUND, /**< `var_[1]` if `x` is at least `var_[0]` (tolerant
                  comparison), else `x`. */
  INVERSE,     /**< `1/x`; infinity with the sign of `x` if `x` is almost
                  zero. No parameter. */
  FACTOR,      /**< `x * var_[0]`. */
  OFFSET,      /**< `x + var_[0]`. */
  EXPONENTIAL, /**< `exp(x * var_[0])`. */
  GAUSSIAN,    /**< `exp((x + var_[0])^2 * var_[1])`. */
  NULL_UF      /**< Count of functions, sizes `UNARY_FUNCTION_NAMES`; not a
                  valid function. */
};

/**
 * @brief Names of the unary functions, as used from Python, indexed by the
 * `UNARY_FUNCTION` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const
    UNARY_FUNCTION_NAMES[uint8_t(UNARY_FUNCTION::NULL_UF)] = {
        "identity", "min",    "max",    "lower_bound", "upper_bound",
        "inverse",  "factor", "offset", "exponential", "gaussian",
};

/**
 * @brief Quantity of a source-target displacement that a
 * `DisplacementFunctor` evaluates; it has one parameter, `var_`, used only by
 * `CONSTANT`.
 *
 * The `DISPLACEMENT_*` functions give a signed component and the `DISTANCE_*`
 * ones its absolute value. The axis functions need a displacement with that
 * axis (`Z` only in 3D). Names are in `DISPLACEMENT_FUNCTION_NAMES`.
 *
 * @ingroup configuration
 */
enum class DISPLACEMENT_FUNCTION : uint8_t {
  CONSTANT,       /**< `var_`, whatever the displacement. */
  DISTANCE,       /**< Euclidean norm of the displacement. */
  DISPLACEMENT_X, /**< Signed x component. */
  DISPLACEMENT_Y, /**< Signed y component. */
  DISPLACEMENT_Z, /**< Signed z component (3D only). */
  DISTANCE_X,     /**< Absolute value of the x component. */
  DISTANCE_Y,     /**< Absolute value of the y component. */
  DISTANCE_Z,     /**< Absolute value of the z component (3D only). */
  NULL_DF         /**< Count of functions, sizes `DISPLACEMENT_FUNCTION_NAMES`;
                     not a valid function. */
};

/**
 * @brief Names of the displacement functions, as used from Python, indexed by
 * the `DISPLACEMENT_FUNCTION` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const
    DISPLACEMENT_FUNCTION_NAMES[uint8_t(DISPLACEMENT_FUNCTION::NULL_DF)] = {
        "constant",       "distance",   "displacement_x", "displacement_y",
        "displacement_z", "distance_x", "distance_y",     "distance_z",
};

/**
 * @brief Engines of the 32-bit random generators.
 *
 * The enumerators are appended, so the values of the existing engines stay.
 * Names are in `RNG_NAMES_32BIT`. The 64-bit engines are in `RNG64`; the two
 * enumerations order their engines differently, so each indexes its own table.
 *
 * @ingroup configuration
 */
enum class RNG32 : uint8_t {
  PCG,     /**< PCG `pcg32_k1024_fast`. */
  FAKE,    /**< Counter that returns 0, 1, 2, ... and restarts at 0 when
              seeded; for tests. */
  MT,      /**< Mersenne Twister `std::mt19937`, 32 output bits. */
  NULL_RNG /**< Count of engines, sizes `RNG_NAMES_32BIT`; not a valid
              engine. */
};

/**
 * @brief Names of the 32-bit engines, as used from Python, indexed by the
 * `RNG32` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const RNG_NAMES_32BIT[uint8_t(RNG32::NULL_RNG)] = {
    "pcg", "fake", "mersenne_twister"};

/**
 * @brief Engines of the 64-bit random generators.
 *
 * Names are in `RNG_NAMES_64BIT`. See `RNG32` for the 32-bit engines.
 *
 * @ingroup configuration
 */
enum class RNG64 : uint8_t {
  PCG,     /**< PCG `pcg64_k1024_fast`. */
  MT,      /**< Mersenne Twister `std::mt19937_64`. */
  FAKE,    /**< Counter that returns 0, 1, 2, ... and restarts at 0 when
              seeded; for tests. */
  NULL_RNG /**< Count of engines, sizes `RNG_NAMES_64BIT`; not a valid
              engine. */
};

/**
 * @brief Names of the 64-bit engines, as used from Python, indexed by the
 * `RNG64` value.
 *
 * @ingroup configuration
 */
constexpr static const char *const RNG_NAMES_64BIT[uint8_t(RNG64::NULL_RNG)] = {
    "pcg", "mersenne_twister", "fake"};

/**
 * @brief Kind of each type in the ABI layout table (`CAPI::get_abi_layout`).
 *
 * The values cross the C boundary: `ll_sapi.py` mirrors them (`AbiKind`), so
 * new kinds are appended.
 *
 * @ingroup configuration
 */
enum class ABI_KIND : uint8_t {
  UNSIGNED_INTEGER, /**< Unsigned integer type. */
  SIGNED_INTEGER,   /**< Signed integer type. */
  FLOATING_POINT,   /**< Floating-point type. */
  BOOLEAN,          /**< `bool`. */
  CHARACTER,        /**< `char`. */
  POINTER,          /**< Pointer. */
  STRUCTURE         /**< Structure, described by its fields. */
};

/**
 * @brief Whether every entry of a `*_NAMES` array is a non-empty string.
 *
 * Each `*_NAMES` array is sized by its `NULL_` enumerator, so a missing entry
 * is value-initialized to `nullptr` and two adjacent literals without a comma
 * silently merge (leaving another entry missing). Used in `static_assert`s
 * below to reject both at compile time.
 *
 * @tparam N number of entries
 * @param names the names table
 * @return `true` if no entry is `nullptr` or empty.
 *
 * @ingroup configuration
 */
template <std::size_t N>
consteval bool all_names_set(const char *const (&names)[N]) {
  for (const char *name : names)
    if (name == nullptr || name[0] == '\0')
      return false;
  return true;
}

static_assert(all_names_set(TILE_SHAPE_NAMES));
static_assert(all_names_set(MASK_SHAPE_NAMES));
static_assert(all_names_set(DISTRIBUTION_MODE_NAMES));
static_assert(all_names_set(CONNECTION_RULE_NAMES));
static_assert(all_names_set(UNARY_FUNCTION_NAMES));
static_assert(all_names_set(DISPLACEMENT_FUNCTION_NAMES));
static_assert(all_names_set(RNG_NAMES_32BIT));
static_assert(all_names_set(RNG_NAMES_64BIT));
} // namespace sapi

#endif
