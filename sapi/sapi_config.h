/*
 *  sapi_config.h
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

#ifndef SAPI_CONFIG_H
#define SAPI_CONFIG_H

/**
 * @defgroup configuration Configuration and enumerations
 * Type aliases and constants, the free-standing enumerations and their name
 * tables, and the companions of the `Coordinate` concept: the inline-storage
 * aliases, the forward declarations, and the type-erased random engine and
 * creator bases.
 */

/**
 * @file sapi_config.h
 *
 * Type aliases and constants shared by the whole spatial API.
 *
 * Holds the fixed-width index, count and parameter types (their signedness and
 * width are deliberate and stated per alias), the numeric tolerances, the
 * capacities of the inline tile and mask storage, the grid image shifts, the
 * task-grouping constants and the default random-number seeds. The
 * free-standing enumerations are in `enum_store.h`, the forward declarations,
 * the `Coordinate` concept and the inline-storage aliases built on these
 * capacities in `sapi_forward_declarations.h`.
 *
 * The tolerances are multiples of the machine epsilon (`eps`), each relative
 * to a different scale, in increasing order:
 * - `EDGE_PRODUCT_REL_TOL` times a geometric scale the caller computes (edge
 *   length times edge length plus distance from the origin): the rounding of
 *   one product of edge vectors, applied as an absolute tolerance;
 * - `CELL_TOLERANCE_REL_TOL` (the same in 2D, four times it in 3D) times the
 *   scale of one numerator of the cell test (`cell_tolerances`);
 * - `TILE_DISK_REL_TOL` times a tile's distance from the origin and size: the
 *   widening of tile disks over the rounding of their stored vertices;
 * - `SP_RELATIVE_TOLERANCE` times the operands `|a| + |b|` of `almost_equal`:
 *   closes comparisons between values computed along different paths, with the
 *   absolute floor `SP_EPSILON` near zero;
 * - `EXACT_FILTER_REL_TOL` times the sizes and coordinates of the shapes
 *   involved: the margin of the conservative filters, which must exceed the
 *   slack of every test they stand in for.
 *
 * Merging them would either loosen the rounding tolerances or break the
 * margin's lead over them.
 *
 * @ingroup configuration
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#include "config.h"

namespace sapi {
/**
 * @brief Virtual process id: an MPI rank or an OpenMP thread id, and counts of
 * them.
 *
 * Signed 32-bit, like the `int` of MPI ranks and OpenMP thread numbers. Used
 * for the local rank, the number of processes and threads, thread ids and the
 * ranks that key per-rank maps.
 *
 * @ingroup configuration
 */
typedef int32_t vp_t;

/**
 * @brief Index of a node, local to a rank, and counts of nodes.
 *
 * Signed so that overflow is detectable. Counts and indexes of one rank fit
 * in 32 bits; totals over all ranks use `largenodeidx_t`.
 *
 * @ingroup configuration
 */
typedef int32_t nodeidx_t;

/**
 * @brief Count of nodes that may exceed `nodeidx_t`, such as the number of
 * nodes requested for a grid.
 *
 * Signed 64-bit, so it is at least as wide as `nodeidx_t`. The node creation
 * rejects requests above `std::numeric_limits<largenodeidx_t>::max()`.
 *
 * @ingroup configuration
 */
typedef int64_t largenodeidx_t;

/**
 * @brief Index of a tile in a grid, and counts of tiles.
 *
 * Signed so that overflow is detectable. It names what is iterated: tiles, as
 * `nodeidx_t` names nodes and `vertidx_t` names tile vertices.
 *
 * @ingroup configuration
 */
typedef int32_t tileidx_t;

/**
 * @brief Index or count of the vertices of one tile, and the bound of loops
 * over a fixed vertex count.
 *
 * Unsigned 8-bit: it holds up to 255 vertices, far above the tile vertex
 * capacities (`MAX_TILE_VERTICES`). Loops over a fixed vertex count (the 3 or 4
 * vertices of a root tile or triangle) use it for the index and the bound, and
 * so do counters of vertices. Loops bounded by the `size()` of a container use
 * `std::size_t` instead, and a modular neighbor index such as `(vix + 1) % 3`
 * is converted with `static_cast`. The explicit type says what a loop iterates
 * over and the expected order of magnitude of its iteration count.
 *
 * @ingroup configuration
 */
typedef uint8_t vertidx_t;

/**
 * @brief Number of sub-tiles a tile is split into (the values of
 * `TILE_SPLITS`, at most 12).
 *
 * Unsigned 8-bit. It must be unsigned and exponentially smaller than
 * `tileidx_t`, since the tile count grows as a power of the split count.
 *
 * @ingroup configuration
 */
typedef uint8_t split_t;

/**
 * @brief Number of coordinate dimensions or the index of an axis, such as the
 * `D` of `Coord2D` and `Coord3D`.
 *
 * Unsigned 8-bit, for the static dimension count.
 *
 * @ingroup configuration
 */
typedef uint8_t dim_t;

/**
 * @brief Index or count of the edge-wrap images of a tile.
 *
 * Signed 8-bit, since it is also the type of the grid shifts (`IMAGE_SHIFTS`,
 * which contains -1) and must be smaller than `tileidx_t`: a tile has at most
 * `IMAGE_SHIFTS.size()` to the power `D` images, 27 in 3D.
 *
 * @ingroup configuration
 */
typedef int8_t shift_t;

/**
 * @brief Count of displacements, connections and similar quantities.
 *
 * Signed 32-bit. Its bit width (`std::numeric_limits<count_t>::digits`) also
 * bounds the number of images of a tile, since the leaf pair bitmask holds one
 * bit per image.
 *
 * @ingroup configuration
 */
typedef int32_t count_t;

/**
 * @brief Type of every spatial quantity: coordinates, lengths, angles and
 * tolerances.
 *
 * Double precision.
 *
 * @ingroup configuration
 */
typedef double space_t;

/**
 * @brief Index of a connection endpoint (a node index) as stored and handed
 * to C and Python.
 *
 * Unsigned 32-bit.
 *
 * @ingroup configuration
 */
typedef uint32_t conn_index_t;

/**
 * @brief Connection parameter (weight or delay) as stored and handed to C and
 * Python.
 *
 * Single precision.
 *
 * @ingroup configuration
 */
typedef float conn_param_t;

/**
 * @brief Result type of the random engines, 32 or 64 bits.
 *
 * Fixes the instantiation `AnyRNG = AnyRNG_T<rng_bits_t>`; it must satisfy
 * `RNGResult`.
 *
 * @ingroup configuration
 */
typedef uint32_t rng_bits_t;

/**
 * @brief Seed element of the random engines: every seed is a list of 32-bit
 * values.
 *
 * Fixed to unsigned 32-bit, independently of `rng_bits_t`.
 *
 * @ingroup configuration
 */
typedef uint32_t rng_seed_t;

/**
 * @brief Key that combines two 32-bit indexes, such as a tile index in the
 * upper half and a leaf index in the lower half.
 *
 * Unsigned 64-bit.
 *
 * @ingroup configuration
 */
typedef uint64_t combined_idx_t;

/**
 * @brief The factor pi / 180 that converts degrees to radians.
 *
 * Used by the degree conversion in `numerics.h`.
 *
 * @ingroup configuration
 */
inline constexpr space_t SP_PI_180 = std::numbers::pi_v<space_t> / space_t(180);

/**
 * @brief Absolute tolerance of tolerant comparisons: 2 machine epsilons.
 *
 * Absolute floor of `almost_equal` and threshold of `almost_zero` in
 * `numerics.h`, and the threshold within which squared mask sizes count as
 * zero.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
inline constexpr space_t SP_EPSILON =
    std::numeric_limits<space_t>::epsilon() * 2;

/**
 * @brief Relative tolerance of tolerant comparisons: 512 machine epsilons
 * (256 times `SP_EPSILON`), exactly 2^-43.
 *
 * Applied to the operands `|a| + |b|` by `almost_equal` and the related
 * comparisons of `numerics.h`, with the floor `SP_EPSILON` near zero. It
 * closes comparisons between values computed along different paths.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
inline constexpr space_t SP_RELATIVE_TOLERANCE = SP_EPSILON * 256;

/**
 * @brief Relative margin of the conservative filters: 2^-30, about 4.2e6
 * machine epsilons.
 *
 * The conservative mask filters (bounding disks, exact tile tests) are widened
 * by this margin times the scale of the shapes involved, and the edge-wrap
 * reach limits (`mask_query_geometry.h`) are lowered by it times the period.
 * It is far above the rounding slack of the node-level tests and far below any
 * real gap, so a filter does not reject what the node test accepts.
 * `exact_filter_margin` (`mask_geometry.h`) turns it into the absolute margin
 * of the tile filters; the class comment of `Mask` (`mask.h`) states the
 * conditions under which the filters keep that rule and the measured lead of
 * the margin over the node test, which a change to this value must keep.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
constexpr static const space_t EXACT_FILTER_REL_TOL = 0x1p-30;

/**
 * @brief Relative rounding of products of edge vectors: 16 machine epsilons.
 *
 * Covers squared lengths, dot products and determinants computed from rounded
 * coordinates, a few rounding errors per edge. `edge_product_tolerance` in
 * `numerics.h` scales it into an absolute tolerance, and the thin-cell test of
 * `coordinate_geometry.h` uses it.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
constexpr static const space_t EDGE_PRODUCT_REL_TOL =
    16 * std::numeric_limits<space_t>::epsilon();

/**
 * @brief Relative tolerance of the numerators of the cell test in `D`
 * dimensions: 16 machine epsilons in 2D, 64 in 3D.
 *
 * In units of `u = 2^-53` (half an epsilon) the factor is 32 u in 2D and
 * 128 u in 3D. `cell_tolerances` (`coordinate_geometry.h`) scales it into the
 * tolerance of each numerator of the cell test and derives the factor that
 * cells with exactly stored edges (masks) need; `initialize_tile_helpers`
 * (`tile_geometry.h`) gives the factor that tile cells need, whose stored
 * vertices are rounded.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see @ref tolerances
 * @ingroup configuration
 */
template <dim_t D>
inline constexpr space_t CELL_TOLERANCE_REL_TOL =
    D == 2 ? EDGE_PRODUCT_REL_TOL : 4 * EDGE_PRODUCT_REL_TOL;

/**
 * @brief Relative widening of tile disks: 16 machine epsilons.
 *
 * Tile disks and balls are widened once, at construction, by this factor
 * times the tile's distance from the origin and size, over the rounding of
 * their stored vertices; `CircumscribedRadius::widen_over_vertex_rounding`
 * (`coordinates.h`) applies it and gives the reason.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
constexpr static const space_t TILE_DISK_REL_TOL =
    16 * std::numeric_limits<space_t>::epsilon();

/**
 * @brief Iteration cap of the GJK intersection query.
 *
 * Default of `max_iterations` of `convex_sets_intersect`
 * (`convex_intersection.h`), where a query that reaches the cap reports an
 * intersection, which is conservative.
 *
 * @see @ref tolerances
 * @ingroup configuration
 */
constexpr static const uint8_t GJK_MAX_ITERATIONS = 64;

/**
 * @brief Capacity of the inline vertex storage of a tile in `D` dimensions.
 *
 * The most vertices any tile shape of that dimension has. The shapes are
 * described in `tile2d_geometry.h` and `tile3d_geometry.h`, and
 * `tile2d_geometry.cpp` and `tile3d_geometry.cpp` check the capacities of the
 * tile storage against their largest shape.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see TileVertices
 * @ingroup configuration
 */
template <dim_t D>
inline constexpr std::size_t MAX_TILE_VERTICES = D == 2 ? 6 : 12;

/**
 * @brief Capacity of the inline helper-vector storage of a tile in `D`
 * dimensions.
 *
 * The most helper vectors (cell edges) any tile shape of that dimension
 * uses. The cells of each shape are described with its helper setup
 * (`initialize_tile_helpers`, `tile_geometry.h`) and checked like
 * `MAX_TILE_VERTICES`.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see TileHelperVectors
 * @ingroup configuration
 */
template <dim_t D>
inline constexpr std::size_t MAX_TILE_HELPER_VECTORS = D == 2 ? 6 : 7;

/**
 * @brief Capacity of the inline helper-scalar storage of a tile in `D`
 * dimensions.
 *
 * Room for a cell determinant and the tolerances of the `D` numerators of the
 * cell test (the layout of `stored_cell_tolerances`, `coordinate_geometry.h`),
 * which every tile shape stores.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see TileHelperScalars
 * @ingroup configuration
 */
template <dim_t D> inline constexpr std::size_t MAX_TILE_HELPER_SCALARS = D + 1;

/**
 * @brief Capacity of the inline helper-vector storage of a mask in `D`
 * dimensions.
 *
 * The most helper vectors any mask shape of that dimension stores. The needs
 * of each shape are listed in `mask2d_geometry.h` and `mask3d_geometry.h`, and
 * `mask2d_geometry.cpp` and `mask3d_geometry.cpp` check the capacities.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see MaskHelperVectors
 * @ingroup configuration
 */
template <dim_t D> inline constexpr std::size_t MAX_MASK_HELPER_VECTORS = 4;

/**
 * @brief Capacity of the inline helper-scalar storage of a mask in `D`
 * dimensions.
 *
 * At most `D + 1` helper scalars, room for a cell determinant and the
 * tolerances of its `D` numerators. The needs of each shape are listed and
 * checked like `MAX_MASK_HELPER_VECTORS`.
 *
 * @tparam D number of dimensions, 2 or 3
 * @see MaskHelperScalars
 * @ingroup configuration
 */
template <dim_t D> inline constexpr std::size_t MAX_MASK_HELPER_SCALARS = D + 1;

/**
 * @brief Grid periods a tile is shifted by along each dimension to form its
 * images under edge wrap.
 *
 * A tile has `IMAGE_SHIFTS.size()` to the power `D` images. Used by the grid
 * image generation and by the image counts of the grid containers.
 *
 * @ingroup configuration
 */
constexpr static const std::array<shift_t, 3> IMAGE_SHIFTS = {-1, 0, 1};

/**
 * @brief Tasks per thread when many small jobs are grouped into chunk tasks.
 *
 * Enough for the runtime to balance chunks of unequal duration, few enough
 * that the task overhead stays small. `get_num_chunks` multiplies it with the
 * thread count.
 *
 * @ingroup configuration
 */
constexpr static const uint8_t CHUNKS_PER_THREAD = 4;

/**
 * @brief Threshold of the node distribution batching across tasks.
 *
 * Tile indexes are drawn in batches only when more than one thread runs and
 * each thread would get at least this many full batches (the node count
 * divided by the thread count); otherwise all draws take the unbatched path
 * (`node_distribution.h`).
 *
 * @ingroup configuration
 */
constexpr static const uint8_t BATCHING_THRESHOLD = 100;

/**
 * @brief Name of the random engine used until another one is set.
 *
 * Initial engine of the `RandomManager` and default of the C API.
 *
 * @ingroup configuration
 */
constexpr static const char *const DEFAULT_RNG_TYPE_ = "pcg";

/**
 * @brief Base seed used until another one is set.
 *
 * First element of every seed list built by the `RandomManager`.
 *
 * @ingroup configuration
 */
constexpr static const rng_seed_t DEFAULT_BASE_SEED_ = 143202461;

/**
 * @brief Seed element of the rank-level streams.
 *
 * The rank-synchronized stream is seeded with the base seed and this value
 * alone, so every rank draws the same sequence. The rank-specific stream adds
 * `PARITY_SEEDER_` and the local rank.
 *
 * @ingroup configuration
 */
constexpr static const rng_seed_t RANK_SEEDER_ = 0xc229212d;

/**
 * @brief Seed element of the per-thread streams.
 *
 * Present in the thread-synchronized streams (with the thread id, equal on all
 * ranks), the thread-specific streams (with `PARITY_SEEDER_`, the local rank
 * and the thread id) and the rank-paired streams.
 *
 * @ingroup configuration
 */
constexpr static const rng_seed_t THREAD_SEEDER_ = 0x37722d5e;

/**
 * @brief Seed element that separates the rank-dependent streams from the
 * synchronized ones.
 *
 * Present in the rank-specific, thread-specific and rank-paired streams, which
 * all depend on the local rank, and absent from the synchronized streams. The
 * rank-paired streams add the pair of ranks, the pair's seed counter and the
 * tile and leaf indexes.
 *
 * @ingroup configuration
 */
constexpr static const rng_seed_t PARITY_SEEDER_ = 0xb84c9bae;
} // namespace sapi

#endif
