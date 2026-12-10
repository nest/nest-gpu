<!--
  sapi_mainpage.md

  This file is part of NEST GPU.

  Copyright (C) 2021 The NEST Initiative

  NEST GPU is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 2 of the License, or
  (at your option) any later version.

  NEST GPU is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.
-->

# SAPI: the spatial API of NEST GPU {#mainpage}

NEST GPU is a CUDA and MPI library for simulating large-scale spiking neural
networks, used from Python, C++ and C; its Python interface mirrors the NEST
simulator. SAPI, the Spatial API, is its pure C++20 library (no CUDA) for
distributed spatial node placement and spatially masked connection generation
across MPI ranks and OpenMP threads. Everything is in `namespace sapi`, mostly
header-only templates over a coordinate type `CoordT` (`Coord2D` or
`Coord3D`): tiles, grids and masks exist in 2D and 3D.

## How SAPI is reached and organized

- **Entry points.** `CAPI` (`c_api.h`) is the boundary object. It owns the
  rank, thread and random-number configuration, the garbage collectors that
  keep the arrays handed out to C and Python, and the `SpatialManager`, which
  runs the pipeline. NEST GPU's flat C API (`nestgpu/nestgpu_C.cpp`) forwards
  to it and creates on the GPU the nodes and connections SAPI computes; Python
  reaches it through ctypes, whose structure mirrors are checked against
  SAPI's layout table at the first spatial call.
- **Creators by name.** Masks, grid functors, numeric functors, connection
  generators and random engines are registered by name in a `CreatorRegistry`
  and built from parameter structures; adding a new kind means adding a
  creator and registering its name, which Python can list.
- **Edge wrap** stores no image tiles: each tile position keeps the
  displacements of its images, and a connection call moves the mask
  blueprint by them instead.
- **Parallelism.** MPI code is guarded by `HAVE_MPI` and OpenMP work runs as
  tasks; per-thread data is kept in thread-aligned arrays to limit false
  sharing.

## Pipeline

A spatial manager handles one grid of one dimension (2D or 3D) and runs these
steps:

1. **Grid.** A grid functor generates a tile grid, and every rank learns which
   ranks own which tiles. Tiles are split into leaves.
2. **Populations.** Nodes are created in two steps: either the node counts are
   distributed over the grid and the nodes are then generated in the tiles, or
   given positions are inserted in the grid and then in the tiles. Every
   distribution of node counts or insertion of positions in the grid is
   completed by exactly one generation or insertion in the tiles; a caller
   that abandons a population discards its pending first step.
3. **Connections.** A mask selects, for every driver node, the pool nodes that
   are candidates. Tile filters first select the tiles and leaf pairs within
   reach; the per-pair node test then decides which pairs are candidates, and
   the connection rule decides which candidates connect. Leaves and nodes are
   exchanged between ranks for this.
4. **Results.** Node positions, connections, counts and grid vertices are
   handed to the caller as copies or as views.

## Modules

In pipeline order:

- @ref configuration : typedefs, constants, enumerations, forward
  declarations and the type-erased bases.
- @ref geometry : coordinates and the geometric primitives.
- @ref tiles : tile shapes, the split tree of leaves, tile geometry, tile
  positions and the tile grid with its edge-wrap images.
- @ref grids : grid functors, grid generation, tile ownership.
- @ref masks : mask shapes, the tile filters and the node test.
- @ref nodes : node distribution, generation, insertion and slicing.
- @ref functors : the probability, weight and delay functors.
- @ref connections : connection rules, generators and containers.
- @ref communication : the exchange between ranks and the distributed
  connection computation.
- @ref manager : the spatial manager that runs the pipeline.
- @ref capi : the C API boundary, its structures and converters.
- @ref registries : the name-keyed registries of creators.
- @ref runtime : ranks and threads, task chunking, compile-time dispatch,
  random streams and their engines, timers, garbage collection and
  thread-aligned storage.

## Rules that hold across the library

**Reproducibility.** Results are reproducible for the same number of MPI
processes and the same number of OpenMP threads per process. Across different
counts they are not: the node counts are drawn in batches, each thread with
its own stream, so the number of streams and the size of each batch depend on
the thread count; the rank-specific streams are seeded with the local rank,
the thread streams with the thread index, and the per-pair draws per partner
rank. Only the multiset of connections is reproducible, not their order (see
@ref runtime).

**No exceptions in parallel regions.** No `try`, `catch` or `throw` appears
inside an OpenMP parallel region or task, because an exception that leaves a
structured block calls `std::terminate`. Inputs are validated before the
region, in the function that uses them and from data every rank holds, so all
ranks throw the same `std::invalid_argument`. Inside a region, assertions
state the invariants that the validation established.

**Assertions are active.** The default build (no `CMAKE_BUILD_TYPE`) does not
define `NDEBUG`, so the assertions are also active in the library that Python
loads; a `Release`, `RelWithDebInfo` or `MinSizeRel` build defines it and
removes them.

**Every switch has a default.** A `default` that only an invalid value can
reach, after validation rejected such values, asserts
(`assert(false && "Invalid <thing>")`) and returns a neutral value. Switches
that are the validation (`validate_tile_parameters_2D`,
`validate_tile_parameters_3D`, `get_distribution_mode` and the checks of the
grid dimensions) throw `std::invalid_argument` from their `default`, before
any parallel region and from data every rank holds. Valid cases are named,
never folded into `default` (for example `DISTRIBUTION_MODE::BALANCED` and
`OVERLAP_LEVEL::NONE`). There are two deliberate exceptions. The per-pair
`coord_in_mask` dispatchers name only the convex shapes and forward the
others through `default` to `coord_in_nonconvex_mask`, which keeps the
compiler from building a jump table on the per-pair path (see @ref masks).
Switches on a computed bit key (`create_angular_offset`,
`displacement_in_ellipsoid`) use `default` for the general case.

**Geometry has two layers.** Files without `2d` or `3d` in their name hold
the dimension-agnostic interface of tiles, masks and grid functors, the
objects that 2D and 3D share, and the dispatch to dimension-aware code (on
`CoordT` or on the shape, forwarding only). All dimension-specific logic lives
in the `*2d_*` and `*3d_*` files (`gf2d_lattice.h` is the 2D face lattice
that the 3D grid functors reuse). A new dimension is added by writing its
dimension-aware files and the dispatch branches, without changing the shared
logic. `coordinates.h` and `coordinate_geometry.h` are the library of
primitives for both dimensions by design, reached from generic code only
through the `Coordinate` concept; only the dimension-aware files call a
primitive that exists for one dimension only, such as `cross_2D`.
`mask_query_geometry.h` holds the generic mask queries, which call the 2D and
3D primitives (see @ref geometry and @ref tiles).

**Tile filters are one-sided; the node test defines the connections.** The
tile filters only preselect: a false positive costs node tests, a false
negative would lose a connection. They return plain lists of leaves: leaves
that lie fully inside the mask are listed like partially overlapping ones,
and the nodes of both are node-tested. Every filter widens its reach by
`exact_filter_margin`, `2^-30` times the square root of the summed squared
radii and squared origin norms of the disks involved: far above the filter
rounding and far below real gaps. It admits only false positives, in a band
of about one part in 10^9 of the scale, which the node test rejects, so the
connections do not change. The node test is not widened: that would change
the connectivity itself, would not remove the mismatch between filter and
node rounding, and the per-pair loops inline the node tests only through
raised compiler limits, so extra work there is costly. Its verdict, rounding
included, is the single definition of the mask boundary. A change that
skipped the node test for fully covered leaves would turn the invariant
around: such leaves would then have to be shrunk by the margin (see
@ref masks).

## References

The external sources cited in SAPI, by topic. Each one is cited in full
(DOI or URL, section, license) once, in the documentation of the code it
supports; this list names it and points there.

| Topic | Source | Cited at |
|---|---|---|
| Simplex definition | Boyd and Vandenberghe, *Convex Optimization*, 2004 | `Simplex` (`coordinates.h`) |
| GJK on the Minkowski difference, boolean query | Montaut et al., *GJK++*, 2024 | `convex_sets_intersect` (`convex_intersection.h`) |
| Rounding of products of coordinate differences | Bartels, Fisikopoulos and Weiser, *Fast floating-point filters for robust predicates*, 2023 | `edge_product_tolerance` (`numerics.h`) |
| Smallest enclosing ball of at most d + 1 points | Welzl, *Smallest enclosing disks (balls and ellipsoids)*, 1991 | `smallest_enclosing_ball` (`coordinate_geometry.h`) |
| Point in a convex polygon, vertex order | Bourke, *Polygons and meshes* | `point_in_convex_polygon` (`coordinate_geometry.h`) |
| Closest point of a triangle to a point | Eberly, *Distance Between Point and Triangle in 3D*, 2020 | `closest_point_on_triangle_to_origin` (`coordinate_geometry.h`) |
| Weighted sampling keys and exponential jumps | Wikipedia, *Reservoir sampling* | `compute_fixed_connections` (`connection_rules.h`) |
| One-dimensional partitioning, the probe | Konrad, *Streaming Partitioning of Sequences and Trees*, 2016 | `chunk_bounds` (`task_helpers.h`) |
| Longest processing time rule | Benoit et al., *An update on the asymptotic optimality of the longest processing time heuristic*, 2026 | `balance_into_bins` (`task_helpers.h`) |
| Privatized per-thread histograms | Ashkiani et al., *GPU Multisplit*, 2017 | `thread_histograms` (`node_distribution.h`) |
| Partial Fisher-Yates shuffle as a uniform subset | Zhang, *Exact Online Rank Recycling in Floyd's Uniform Subset Sampler*, 2026 | `batched_draw` (`node_distribution.h`) |

The original works of some methods are not openly readable and are named in
the text only: Gilbert, Johnson and Keerthi (GJK, 1988), Ericson (closest
points, 2005), Efraimidis and Spirakis (A-ExpJ, 2006), Graham (LPT, 1969) and
Durstenfeld (in-place shuffle, 1964).
