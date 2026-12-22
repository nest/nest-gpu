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
 * Unsigned 8-bit: it holds up to 255 vertices, while the implemented tiles
 * have at most 6 vertices in 2D and 12 in 3D (the hexagonal prism). Loops over
 * a fixed vertex count (the 3 or 4 vertices of a root tile or triangle) use it
 * for the index and the bound, and so do counters of vertices. Loops bounded
 * by the `size()` of a container use `std::size_t` instead, and a modular
 * neighbor index such as `(vix + 1) % 3` is converted with `static_cast`. The
 * explicit type says what a loop iterates over and the expected order of
 * magnitude of its iteration count.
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
 * @ingroup configuration
 */
inline constexpr space_t SP_RELATIVE_TOLERANCE = SP_EPSILON * 256;

/**
 * @brief Relative margin of the conservative filters: 2^-30, about 4.2e6
 * machine epsilons.
 *
 * The conservative mask filters (bounding disks, exact tile tests) are widened
 * by this margin, and the edge-wrap reach limits are lowered by it. It is far
 * above the rounding slack of the node-level tests and far below any real gap,
 * so a filter does not reject what the node test accepts, as long as the band
 * beyond the mask boundary in which the node test still accepts a point (its
 * closing tolerance) stays below the margin. The band does not depend on a
 * mask's aspect ratio, but it grows as the angle between its edges shrinks
 * and can exceed this margin for skewed masks (slivers, spike-like
 * tetrahedra), so polygonal and polyhedral masks add their band
 * (`Mask::node_band_`) to the margin. A blueprint's node test also rounds in
 * the positions it subtracts, anywhere in the grid: its margin, and the cell
 * tolerances of a parallelotope or simplex blueprint, are sized from the same
 * scale (`Mask::position_scale_`, set by `scale_mask_to_positions`), so the
 * band and the margin grow together. The margin exceeds the node test's
 * measured overshoot beyond the mask boundary by a factor of about 7 in 2D
 * and 6 in 3D in the worst case, the sum face of thin simplices at the
 * placement that minimizes the margin (other faces by far more); a change to
 * this margin or to the cell tolerances must keep it above that overshoot.
 *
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
 * @ingroup configuration
 */
constexpr static const space_t EDGE_PRODUCT_REL_TOL =
    16 * std::numeric_limits<space_t>::epsilon();

/**
 * @brief Relative tolerance of the numerators of the cell test in `D`
 * dimensions: 16 machine epsilons in 2D, 64 in 3D.
 *
 * A numerator of the cell test (`coordinate_geometry.h`) is a product of the
 * displacement and `D - 1` edges; `cell_tolerances` multiplies this factor by
 * `(L + |corner|)` and those edges' lengths. In units of `u = 2^-53` (half an
 * epsilon) the factor is 32 u in 2D and 128 u in 3D. Rounding the
 * displacement and the products moves numerator `i` by at most `3 u |d| P_i`
 * for the 2D cross product and `6 sqrt(2) u |d| P_i` for the 3D triple
 * product, `P_i` the product of the other edges' lengths: the triple
 * product's error is a few `u` times its permanent (the sum of the absolute
 * values of its terms, `(7 u + 56 u^2)` times it for the orientation
 * determinant in J. R. Shewchuk, Adaptive precision floating-point arithmetic
 * and fast robust geometric predicates, Discrete & Computational Geometry
 * 18(3), 305-363, 1997, table 3, https://doi.org/10.1007/PL00009321,
 * readable, not openly licensed), and the
 * permanent of three vectors is at most `sqrt(2)` times the product of their
 * lengths. With the rounding of the stored cell itself, a point of the closed
 * cell is accepted if the factor is at least about 10 u (2D) or 36 u (3D) for
 * masks, whose edges are stored exactly. Tiles also round their stored
 * vertices, by up to `3.6 u (|corner| + L)` in a sampling of 200,000 boxes (a
 * measured value, not a derived one), which raises the need to about 13 u for
 * triangle cells, 21 u for rectangle cells and 61 u for 3D cells. The three
 * cells of a hexagon share the determinant of the first: its rounding adds
 * to their own, and a coarse bound then needs about 64 u, while exact
 * boundary points of 500,000 hexagons (center up to 10^6, side down to 10^-6)
 * needed at most about 5 u. The cells of a hexagonal prism each use their own
 * determinant, since a shared one moves the top and bottom faces by about
 * height / side times the vertex rounding.
 * The numerator errors measured by `cell_tolerance_test` over thin and fair
 * cells are about 0.05 of the tolerance; the test requires less than 0.25.
 *
 * @tparam D number of dimensions, 2 or 3
 * @ingroup configuration
 */
template <dim_t D>
inline constexpr space_t CELL_TOLERANCE_REL_TOL =
    D == 2 ? EDGE_PRODUCT_REL_TOL : 4 * EDGE_PRODUCT_REL_TOL;

/**
 * @brief Relative widening of tile disks: 16 machine epsilons.
 *
 * A tile's disk or ball is the largest distance to its stored vertices, which
 * are rounded with the tile's distance from the origin `|B|` and its size `L`
 * (measured: up to `1.9 u (|B| + L)` beyond the stored radius for a node on
 * an exact vertex, `u = 2^-53`). The disk test that starts `coord_in_tile`
 * compares squared distances with a relative tolerance, which does not cover
 * that rounding far from the origin: a node on an exact vertex would fail it,
 * and on the outer boundary of a grid no neighbor takes the node. Tile disks
 * are therefore widened once, at construction, by this factor times
 * `|origin| + 3 r` (`r` the radius; `3 r` bounds `L` plus the vertex's
 * distance from the origin beyond `|origin|`), so the cell test behind the
 * disk decides.
 *
 * @ingroup configuration
 */
constexpr static const space_t TILE_DISK_REL_TOL =
    16 * std::numeric_limits<space_t>::epsilon();

/**
 * @brief Iteration cap of the GJK intersection query.
 *
 * Default of `max_iterations` in `convex_intersection.h`. Polygons finish in a
 * few iterations and curved shapes converge geometrically; a query that
 * reaches the cap reports an intersection, which is conservative.
 *
 * @ingroup configuration
 */
constexpr static const uint8_t GJK_MAX_ITERATIONS = 64;

/**
 * @brief Capacity of the inline vertex storage of a tile in `D` dimensions.
 *
 * The most vertices any tile shape of that dimension has. 2D: 6 (the
 * hexagon). 3D: 12 (the hexagonal prism; the 3D tiles are right prisms, the
 * 2D rectangle, triangle and hexagon extruded along a height edge).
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
 * The most helper vectors any tile shape of that dimension uses. 2D: 6 (the
 * hexagon has 3 cells of 2 edges). 3D: 7 (the hexagonal prism has 3 cells of 2
 * face edges and their shared height edge).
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
 * Every tile shape has `D + 1` helper scalars: the cell determinant and the
 * tolerances of its `D` numerators.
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
 * 2D: the parallelogram has 4 helper vectors (`e0 + e1`, `2 e0`, `2 e1`,
 * `e1 - e0` for its half-edges `e0`, `e1`). 3D: the parallelepiped has 4
 * (`e0 + e1 + e2`, `2 e0`, `2 e1`, `2 e2`) and the turned ellipsoid 4 (the
 * squared semi-axes and three rotation rows).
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
 * At most `D + 1` helper scalars. The parallelotope and simplex masks hold
 * the cell determinant and the tolerances of its `D` numerators; the annulus
 * and the spherical shell hold the squared inner radius and the inner radius.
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
 * divided by the thread count); otherwise all draws take the unbatched path.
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
