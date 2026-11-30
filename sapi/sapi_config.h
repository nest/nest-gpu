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

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#include "config.h"

namespace sapi {
typedef int32_t vp_t;      // Virtual process id type
typedef int32_t nodeidx_t; // Needs to be signed to handle overflow
typedef int64_t
    largenodeidx_t; // Needs to be at least equal or larger than nodeidx_t
typedef int32_t tileidx_t; // Needs to be signed to handle overflow
typedef uint8_t
    vertidx_t; // Current implemented tiles count with up to 12 vertices
typedef uint8_t
    split_t; // Needs to be unsigned and exponentially smaller than tileidx_t
typedef uint8_t dim_t;         // For static coordinate dimension count
typedef int8_t shift_t;        // Needs to be signed and smaller than tileidx_t
typedef int32_t count_t;       // Needs to be signed
typedef double space_t;        // For spatial data
typedef uint32_t conn_index_t; // For connection indexes
typedef float conn_param_t;    // For connection parameters
typedef uint32_t
    rng_bits_t; // Determines random engine result size can be 32 or 64 bits
typedef uint32_t rng_seed_t; // RNG seed type fixed u32bit with type
typedef uint64_t
    combined_idx_t; // Type for storing bitwise combination of two 32bit indexes

// Numerics constants
// The tolerances are multiples of the machine epsilon, each relative to a
// different scale, in increasing order:
// - EDGE_PRODUCT_REL_TOL (16 eps) times a geometric scale the caller computes
//   (edge length times edge length plus distance from the origin): the
//   rounding of one product of edge vectors, applied as an absolute tolerance
// - SP_RELATIVE_TOLERANCE (512 eps) times the operands |a| + |b| of
//   almost_equal: closes comparisons between values computed along different
//   paths, with the absolute floor SP_EPSILON (2 eps) near zero
// - EXACT_FILTER_REL_TOL (2^-30, about 4.2e6 eps) times the sizes and
//   coordinates of the shapes involved: the margin of the conservative
//   filters, which must exceed the slack of every test they stand in for
// Merging them would either loosen the rounding tolerances or break the
// margin's lead over them.
constexpr static const uint8_t TOLERANCE = 2;
constexpr static const uint8_t RELATIVE_TOLERANCE = 8;
inline constexpr space_t SP_PI_180 = std::numbers::pi_v<space_t> / space_t(180);
inline constexpr space_t SP_EPSILON =
    std::numeric_limits<space_t>::epsilon() * TOLERANCE;
// 512 eps, exactly 2^-43
inline constexpr space_t SP_RELATIVE_TOLERANCE =
    SP_EPSILON * (1UL << RELATIVE_TOLERANCE);
// Relative margin by which conservative mask filters (bounding disks, exact
// tile tests) are widened, and by which the edge-wrap reach limits are
// lowered: far above the rounding slack of the node-level tests, far below
// any real gap, so a filter never rejects what the node test accepts
constexpr static const space_t EXACT_FILTER_REL_TOL = 0x1p-30;
// Relative rounding of products of edge vectors (squared lengths, dot
// products, determinants) computed from rounded coordinates: a few rounding
// errors per edge (edge_product_tolerance)
constexpr static const space_t EDGE_PRODUCT_REL_TOL =
    16 * std::numeric_limits<space_t>::epsilon();
// Iteration cap of the GJK intersection query (convex_intersection.h):
// polygons finish in a few iterations, curved shapes converge geometrically;
// a query that reaches the cap reports an intersection (conservative)
constexpr static const uint8_t GJK_MAX_ITERATIONS = 64;

// Tile storage constants
// Capacities of the inline tile storage (InplaceVector) per dimension: the
// most any tile shape of that dimension uses. 2D: the hexagon has 6 vertices
// and 6 helper vectors (3 cells of 2 edges); every 2D shape has 2 helper
// scalars (cell determinant and tolerance). 3D: the hexagonal prism has 12
// vertices and 7 helper vectors (3 cells of 2 face edges and their shared
// height edge); every 3D shape has the same 2 helper scalars.
template <dim_t D>
inline constexpr std::size_t MAX_TILE_VERTICES = D == 2 ? 6 : 12;
template <dim_t D>
inline constexpr std::size_t MAX_TILE_HELPER_VECTORS = D == 2 ? 6 : 7;
template <dim_t D> inline constexpr std::size_t MAX_TILE_HELPER_SCALARS = 2;
// Capacities of the inline mask storage per dimension. 2D: the parallelogram
// has 4 helper vectors (e0 + e1, 2 e0, 2 e1, e1 - e0 for its half-edges e0,
// e1) and 2 helper scalars (cell determinant and tolerance). 3D: the
// parallelepiped has 4 (e0 + e1 + e2, 2 e0, 2 e1, 2 e2) and the turned
// ellipsoid 4 (squared semi-axes and three rotation rows), with 2 scalars.
template <dim_t D> inline constexpr std::size_t MAX_MASK_HELPER_VECTORS = 4;
template <dim_t D> inline constexpr std::size_t MAX_MASK_HELPER_SCALARS = 2;

// Grid constants
// Grid periods a tile is shifted by along each dimension to form its images
// under edge wrap; a tile has IMAGE_SHIFTS.size()^D images
constexpr static const std::array<shift_t, 3> IMAGE_SHIFTS = {-1, 0, 1};

// Task constants
// Tasks per thread when many small jobs are grouped into chunk tasks: enough
// for the runtime to balance chunks of unequal duration, few enough that the
// task overhead stays small
constexpr static const uint8_t CHUNKS_PER_THREAD = 4;
// Node distribution batching across tasks threshold
constexpr static const uint8_t BATCHING_THRESHOLD = 100;

// RNG constants
constexpr static const char *const DEFAULT_RNG_TYPE_ = "pcg";
constexpr static const rng_seed_t DEFAULT_BASE_SEED_ = 143202461;
constexpr static const rng_seed_t RANK_SEEDER_ = 0xc229212d;
constexpr static const rng_seed_t THREAD_SEEDER_ = 0x37722d5e;
constexpr static const rng_seed_t PARITY_SEEDER_ = 0xb84c9bae;
} // namespace sapi

#endif
