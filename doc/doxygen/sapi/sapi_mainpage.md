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
  rank, thread and random-number configuration, the garbage collectors
  (`garbage_collector.h`) that keep the arrays handed out to C and Python, and
  a `std::unique_ptr` to the `SpatialManager`, which runs the pipeline for a
  2D or a 3D grid. NEST GPU's flat C API (`nestgpu/nestgpu_C.cpp`) forwards to
  it and creates on the GPU the nodes and connections SAPI computes; Python
  reaches it through ctypes, whose structure mirrors are checked against
  SAPI's layout table at the first spatial call. `c_api.cpp` holds the ABI
  layer only and sees the manager's declarations.
- **The manager.** `spatial_manager.h` declares the concrete
  `SpatialManager` and `SpatialManagerState`, which holds its
  dimension-independent members. `DimensionState<CoordT>` (tile grid, node
  collections, registries, mask and connection arrays) and the pipeline steps
  (`impl::` function templates, reached through a `dynamic_cast` of the
  state) are defined only in `spatial_manager.cpp`. That is the one
  translation unit that compiles the spatial infrastructure, including the
  connection loops of `spatial_communication.h`.
- **Creators by name.** Masks, grid functors, numeric functors (`nf_*`),
  connection generators (`cg_*`) and random engines (`rng_*`) are registered
  by name in a `CreatorRegistry` (`creator_registry.h`) and built from
  parameter structures (`MPStruct`, `GPStruct`, `CPStruct`). Adding a new
  kind means adding a creator and registering its name; Python lists the
  names and their parameters through `CAPI::get_parameter_names`.
- **Edge wrap** stores no image tiles. Each `TilePosition` keeps the
  displacements of its images (`image_displacements_`, slot 0 the identity),
  and a connection call tests the images through copies of the mask
  blueprint moved by the negated displacements (`shifted_blueprints_`, built
  under `image_lock_` and cleared after the tile filtering of the call). For
  a pool position `B0`, an image displacement `k`, a driver position `A` and
  the mask anchor, `B0 + k - A - anchor = B0 - A - (anchor - k)`
  (`shifted_blueprint_test` checks the equivalence).
- **Parallelism.** MPI code is guarded by `HAVE_MPI` (defined by the
  configuration header generated at build time, included by
  `sapi_config.h`). OpenMP work runs as tasks (`taskloop` with
  `num_tasks(strict: ...)`), and per-thread data is kept in thread-aligned
  arrays (`thread_aligned_array.h`) to limit false sharing.
- **Types.** The signed or unsigned types and the widths of the typedefs in
  `sapi_config.h` are deliberate (see the comments there); conversions that
  narrow are avoided.

## Pipeline

A spatial manager, created for 2D or 3D, holds one grid (the `CAPI` refuses
to replace it) and runs these steps:

1. **Grid.** A grid functor generates a tile grid (`grid_generation.h`, the
   `tile*` files, and the `gf*` files for the grid functor geometry and
   creators), and every rank learns which ranks own which tiles. The root
   tiles that the local rank owns or neighbors are then split into leaves.
2. **Populations.** Nodes are created in two steps (`node_creation.h`,
   `node_insertion.h`, `node_distribution.h`, `node_slicing.h`): either the
   node counts are distributed over the grid and the nodes are then generated
   in the tiles, or given positions are inserted in the grid and then in the
   tiles. Every distribution of node counts or insertion of positions in the
   grid (`*_in_grid`) is completed by exactly one generation or insertion in
   the tiles (`*_in_tiles`), also for empty populations, because the first step
   queues pending data that only the second step consumes. A caller that
   abandons a population discards its pending first step
   (`discard_pending_node_generation` or `discard_pending_node_insertion`, in
   `CAPI` and in the manager), as the `nestgpu_C.cpp` wrappers do on errors
   between the steps. Node indexes are unique per rank across the populations
   of a grid: `claim_node_sequences` rejects reuse, since leaf collections are
   joined by index range.
3. **Connections.** A mask (`mask*.h`) selects, for every driver node, the
   pool nodes that are candidates. Tile filters (`mask_tile_processing.h`)
   first select the tiles and leaf pairs within reach; the per-pair node test
   (`mask_node_processing.h`) then decides which pool nodes are candidates for
   each driver node, and the
   connection rule (`connection_rules.h`, `connection_generator.h`,
   `cg_creators.h`) decides which candidates connect. Leaves and nodes are
   exchanged between ranks for this (`spatial_communication.h`; the MPI
   messages are composed in `payload_preparation.h`), and the connections are
   stored in the structures of `connection_containers.h`.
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
processes and the same number of OpenMP threads per process
(`repeatability_test` checks repeated construction within one run). Across
different counts they are not: the node counts are drawn in batches, each
thread with its own stream, so the number of streams and the size of each
batch depend on the thread count; the rank-specific streams are seeded with
the local rank, the thread streams with the thread index, and the per-pair
draws per partner rank, all from constants in `sapi_config.h`. Only the
multiset of connections is reproducible, not their order (see @ref runtime).
A change of the generation order or of the random draws must keep this.

**No exceptions in parallel regions.** No `try`, `catch` or `throw` appears
inside an OpenMP parallel region or task, because an exception that leaves a
structured block calls `std::terminate`. Inputs are validated before the
region, in the function that uses them and from data every rank holds, so all
ranks throw the same `std::invalid_argument`. Inside a region, assertions
state the invariants that the validation established. Each input is checked
once, where it is used: the manager does not repeat the checks of the modules
it forwards to.

**Assertions are active.** The default build (no `CMAKE_BUILD_TYPE`) does not
define `NDEBUG`, so the assertions are also active in the library that Python
loads; a `Release`, `RelWithDebInfo` or `MinSizeRel` build gets `NDEBUG`
from CMake's default flags for that type and removes them.

**Every switch has a default.** A `default` that only an invalid value can
reach, after validation rejected such values, asserts
(`assert(false && "Invalid <thing>")`, or a message naming the unsupported
case) and returns a neutral value. Switches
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

**Geometry has two layers.** Files without `2d` or `3d` in their name hold the
dimension-agnostic interface of tiles, masks and grid functors, the objects
that 2D and 3D share, and the dispatch to dimension-aware code (`if constexpr`
on `CoordT` or a `switch` on the shape, forwarding only). All
dimension-specific logic lives in the `*2d_*` and `*3d_*` files
(`gf2d_lattice.h` is the 2D face lattice that the 3D grid functors reuse). A
new dimension is added by writing its dimension-aware files and the dispatch
branches; the shared logic stays dimension-agnostic, although a new dimension
also needs its coordinate type, enumerators and the dimension switches of
`CAPI`. `coordinates.h` and `coordinate_geometry.h` are the library of
primitives for both dimensions by design, reached from generic code only
through the `Coordinate` concept; only the dimension-aware files call a
primitive that exists for one dimension only, such as `cross_2D`.
`mask_query_geometry.h` holds the generic mask queries, which call the 2D and
3D primitives, and `enum_store.h` is the free-standing header of the
enumerations (see @ref geometry and @ref tiles).

**Mask shapes.** The generic `Mask` code assumes neither convexity nor an
anchor inside the mask; code that depends on a shape property lives in the
per-shape functions behind the `mask_geometry.h` dispatchers. A new shape
follows the `MASK_SHAPE` comment in `enum_store.h`: a convex shape contains
its `anchor_` (its per-shape tile tests rely on it, and their first accept is
`anchor_in_tile`); a non-convex one answers through `coord_in_nonconvex_mask`
and its own tile tests; the shells (annulus and spherical shell) are centered
on their anchor and start with the reject of their hole. `bounding_disk_` is
centered on the shape, so for a triangle it is not centered on the anchor,
which is a vertex (see @ref masks).

**Tile filters are one-sided; the node test defines the connections.** The tile
filters only preselect: a false positive costs node tests, a false negative
would lose a connection. They return plain lists of leaves: leaves that lie
fully inside the mask are listed like partially overlapping ones, and the nodes
of both are node-tested. Every filter widens its reach by `exact_filter_margin`,
`2^-30` times the square root of the summed squared radii and squared origin
norms of the disks involved: far above the filter rounding and far below real
gaps. A filter rejects nothing that the node test accepts only while the node
test's band beyond the mask boundary stays below this margin. The band of thin
or skewed polygonal and polyhedral masks (needles, slivers, thin tetrahedra) can
exceed it, so the band bound of each such mask (`Mask::node_band_`, from
`cell_acceptance_band`) is added to the margin. A blueprint's node test also
rounds in the positions it subtracts, anywhere in the grid, so its margin, and
the cell tolerances of a parallelotope or simplex blueprint or the sizes of a
curved one, share one scale (`Mask::position_scale_`, set by
`scale_mask_to_positions`). The rule thus holds under three conditions: band
below margin, the node band added for skewed cells, and the shared scale for
blueprints. The margin exceeds the node test's measured overshoot beyond the
mask boundary by a factor of about 7 in 2D and 6 in 3D in the worst case, the
sum face of thin simplices (other faces by far more); a change to the margin
(`EXACT_FILTER_REL_TOL`, `Mask::node_band_`) or to the cell tolerances must keep
it above that overshoot (`blueprint_headroom_test` fails below a factor of 5,
and `thin_tiles3d_test` checks the filters on very thin 3D tiles). The margin
admits only false positives, in a band of about one part in 10^9 of the scale
plus the node band, which the node test rejects, so the connections do not
change. The node test is not widened: that would change the connectivity itself,
would not remove the mismatch between filter and node rounding, and the per-pair
loops inline the node tests only through raised compiler limits, so extra work
there is costly. Its verdict, rounding included, is the single definition of the
mask boundary. A change that skipped the node test for fully covered leaves
would turn the invariant around: such leaves would then have to be shrunk by the
margin (see @ref masks). Every tolerance and margin, how each is applied and how
to measure one before changing it: @ref tolerances.

**Tile disks come from the rounded vertices.** The circumscribed disk or ball
of a tile is `max_distance2` over the tile's rounded vertices, never derived
from a parent, a side length or one vertex: a rounded vertex would then fail
the radius test of `coord_in_tile`, and root tiles have no fallback. The tile
constructors then widen it once by `TILE_DISK_REL_TOL` times the tile's
distance from the origin and size (`widen_over_vertex_rounding`): a node on an
exact vertex of a far tile is off the stored vertices by their rounding, and
on the outer boundary of a grid no neighbor would take it. Nonzero
`CircumscribedRadius` values go through `set_radius2` or
`construct_circumscribed_radius`, which keep `radius_` consistent;
`tile_disk_cover_test` and `stored_radius_test` guard both, and
`node_test_scale_test` the far vertices.

**Rotations turn clockwise everywhere.** `rotate_displacement` places a body
(2D: R(-alpha), computed from the cosine and sine of +alpha; 3D: `Rotation3D`
stores the rows of R = Rz Ry Rx, and `rotate_displacement` applies R
transposed), and `inverse_rotate_displacement` maps into its frame. Tiles,
grids and the ellipse store the cosine and sine of the positive angle;
`create_angular_offset` is exact at multiples of 90 degrees.

**Cross products stay uncompensated.** `cross_2D`, on which the 3D
`vector_cross` builds, does not compensate its rounding: compensation changed
no connection, since every caller compares with a tolerance, is one-sided or
agrees on the boundary (the documentation of `cross_2D` lists them).

**The per-pair loops rely on inlining.** The connection loops and the node
tests they call are compiled in `spatial_manager.cpp`, and GCC decides inlining
per translation unit (`inline-unit-growth` is a share of the unit's size), so
moving code between units can outline helpers. `sapi_kernel` raises GCC's
limits (`--param=inline-unit-growth=160` and
`--param=max-inline-insns-single=800`, four times GCC's default values; see
`sapi/CMakeLists.txt`). The per-pair loops share `find_minimal_displacement`,
and the ball, ellipsoid and parallelotope node tests share
`anchor_displacement_in_disk`; both must stay inlined, and the per-pair
functions are expected to call out of line only the recursive tile-level tests.
No attributes force inlining. `std::fmax` and `std::fmin` compile to library
calls, so the code uses `fmax_inline` and `fmin_inline` (`numerics.h`), which
give glibc's results on x86-64 bit for bit (argument order matters on ties of
+0 and -0).

**Correctness before speed, measured.** A correctness fix is tried even on a
hot path and kept if the gain in correctness outweighs the measured slowdown;
otherwise the limit is documented where the code is.

## Coding conventions

**Special members.** Unless it is one of the exceptions below, every struct and
class is move constructible and move assignable, and it is copyable only if it
is trivially copyable: every other type deletes its copy constructor and copy
assignment, and aggregates listed below keep their implicit copies. A type that
declares any constructor or assignment declares all of the default, copy and
move constructors, the destructor and the copy and move assignments
(`= default`, `= delete` or defined; deleted ones inside `@cond`, with a comment
giving the reason when it is not plain ownership, as in `StateLessCreator` or
`OmpLock`). Aggregates that need no change declare none of the special members
and stay aggregates, since a declared constructor ends brace and designated
initialization. A class whose move or copy operations are written by hand says
so in its description: a new member must be added to them. The exceptions give
their reason at the declaration or in the class description:

- const members, which forbid the move assignment (`ConnectionTask`,
  `RandomManager`, `GridNeighborhood`, and `SpatialManagerState` through its
  `RandomManager`; `AnyRNG_T`, whose move constructor falls back to its
  copy);
- identity: `OmpLockGuard`, `SpatialManager` and the type-erased holders
  inside `GC` are neither copied nor moved (`GC` itself is move-only);
  `OmpLock` (which gets a fresh lock) and `TilePosition` are move
  constructed but never assigned, since the locks of a position serialize
  changes of its tile and images;
- polymorphic bases (copies deleted; moves deleted, or protected in
  `StateLessCreator` so that only the derived creators move);
- per-thread prototypes that `TAArray::clone` copies (`ConnectionGenerator`,
  `GFCollection`, `MaskCollection`, `TimerRegister` and their members,
  aggregates with implicit copies, and `AnyRNG_T`, whose copy constructor
  clones the engine);
- `InplaceVector` and the types holding it, such as `Mask`: its copies touch
  only the used slots, never the indeterminate ones;
- a `NodeSequence` member (`LeafSliceJob`): it is a `std::pair`, whose
  assignment is not trivial.

`special_members_test` asserts at compile time the category of every type it
lists: the types reachable from the headers, not those defined in `.cpp`
files or as protected nested types. A new type, or a type that changes
category, updates its lists.

**Parameters.** Only trivially copyable types smaller than 128 bits are passed
by value (`Coord2D` is 128 bits and a dynamic `std::span` is passed by `const&`
too). Parameters that are not modified are `const`; random engines that are
called, and so modified, are never `const`. Tile vertices and helpers and mask
helpers are `InplaceVector`s (`TileVertices`, `TileHelperVectors`,
`TileHelperScalars`, `MaskHelperVectors`, `MaskHelperScalars` in
`sapi_forward_declarations.h`), taken by `const&` to read and by `&` to write,
not as spans. Spans stay for sub-ranges (`CellEdges`) and for generic
primitives that take any range; contiguous sub-ranges are passed as fixed-size
spans instead of copies, and separate arguments stay where some callers'
elements are not contiguous.

**Unchecked indexing.** `InplaceVector::operator[]` does not check its index.
Each function asserts the size of each indexed vector once, for the largest
index it uses (not for loops bounded by `size()` or for vectors it fills
itself); on per-pair paths the assertion comes after the prefilter.

**Releasing memory.** A buffer that is no longer needed inside a live object
is released with `std::vector<T>().swap(v)`, since `clear()` and `= {}` keep
the capacity; hand-written move assignments move their containers.

**Functions and helpers.** Operations shared by several functions are
factored out into free functions, except single-use simple helpers and the
per-pair loop. A single-use helper is folded into its caller only if it does
simple reads or arithmetic (helpers that keep a switch case simple stay). An
existing function is generalized, or look-alikes merged, rather than a
similar one added, when this costs no measurable performance. Named free
functions are preferred over lambdas that hold logic; lambdas stay for short
predicates and one-line forwarders (such as `dispatch_bools`). `inline` is
used only on simple functions (no loops, few locals), except hot-path
functions that rely on inlining; other non-template functions that are not
simple are defined in a `.cpp` file.

**Locals and control flow.** No local only aliases an object that is already
available (dereferenced pointers and elements at a variable index are fine).
Switch ladders on a bit-keyed integer (as in `displacement_in_ellipsoid`) are
preferred over chains of `if`; early returns that skip further computation
are the exception. Typedefs and `using` aliases stand at the top of the file
(an alias may follow a structure of the same header that it uses).

**Tests.** Each test in `testsuite/sapi` defines its test functions, helpers
and globals in an unnamed namespace, and `main` outside it. Internal linkage
lets GCC report a function that nothing calls (`-Wunused-function`, part of
`-Wall`), so a test that `main` forgets to call shows up as a compiler warning
(the build uses `-Wall` without `-Werror` and is otherwise warning-free)
instead of passing unnoticed; with external linkage GCC stays silent, since
another unit might call the function. A helper that only `assert`
expressions call is marked `[[maybe_unused]]`: the build keeps asserts on,
but a build that defines `NDEBUG` removes those calls and would otherwise
warn. A test source is built only when it is listed in
`testsuite/sapi/CMakeLists.txt`.

## References

The external sources cited in SAPI, by topic. Each one is cited in full (DOI
or URL, section, and its license or that it is readable but not openly
licensed) once, in the documentation of the code it supports; this list names
it and points there.

| Topic | Source | Cited at |
|---|---|---|
| Simplex definition | Boyd and Vandenberghe, *Convex Optimization*, 2004 | `Simplex` (`coordinates.h`) |
| GJK, support function of the set difference | Gilbert, Johnson and Keerthi, *A fast procedure for computing the distance between complex objects in three-dimensional space*, 1988 | `convex_sets_intersect` (`convex_intersection.h`) |
| GJK on the Minkowski difference, boolean query | Montaut et al., *GJK++*, 2024 | `convex_sets_intersect` (`convex_intersection.h`) |
| Johnson sub-algorithm inaccurate on degenerate simplices | Montanari, Petrinic and Barbieri, *Improving the GJK Algorithm for Faster and More Reliable Distance Queries Between Convex Objects*, 2017 | `convex_sets_intersect` (`convex_intersection.h`) |
| Minkowski sum of convex polygons by merging edges | Das and Sarvottamananda, *Computing the Minkowski Sum of Convex Polytopes in R^d*, 2018 (arXiv preprint) | `minkowski_difference_2D` (`tile2d_geometry.cpp`) |
| Rounding of products of coordinate differences | Bartels, Fisikopoulos and Weiser, *Fast floating-point filters for robust predicates*, 2023 | `edge_product_tolerance` (`numerics.h`) |
| Error bound of the 3D orientation determinant | Shewchuk, *Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates*, 1997 | `cell_tolerances` (`coordinate_geometry.h`) |
| Smallest enclosing ball of at most d + 1 points, its uniqueness | Welzl, *Smallest enclosing disks (balls and ellipsoids)*, 1991 | `smallest_enclosing_ball` (`coordinate_geometry.h`) |
| Point in a convex polygon, vertex order | Bourke, *Polygons and meshes* | `point_in_convex_polygon` (`coordinate_geometry.h`) |
| Closest point of a triangle to a point | Eberly, *Distance Between Point and Triangle in 3D*, 2020 | `closest_point_on_triangle_to_origin` (`coordinate_geometry.h`) |
| Hausdorff distance | Wikipedia, *Hausdorff distance* | `cross_2D` (`coordinate_geometry.h`) |
| Weighted sampling keys and exponential jumps | Wikipedia, *Reservoir sampling* | `compute_fixed_connections` (`connection_rules.h`) |
| One-dimensional partitioning, the probe | Konrad, *Streaming Partitioning of Sequences and Trees*, 2016 | `chunk_bounds` (`task_helpers.h`) |
| Longest processing time rule | Benoit et al., *An update on the asymptotic optimality of the longest processing time heuristic*, 2026 | `balance_into_bins` (`task_helpers.h`) |
| Privatized per-thread histograms | Ashkiani et al., *GPU Multisplit*, 2017 | `thread_histograms` (`node_distribution.h`) |
| Fisher-Yates shuffle in place | Durstenfeld, *Algorithm 235: Random permutation*, 1964 | `batched_draw` (`node_distribution.h`) |
| Partial Fisher-Yates shuffle as a uniform subset | Zhang, *Exact Online Rank Recycling in Floyd's Uniform Subset Sampler*, 2026 | `batched_draw` (`node_distribution.h`) |

The original works of some methods could not be read and are not cited;
the cited sources that describe the methods name their authors: Efraimidis and
Spirakis (A-ExpJ, through Wikipedia) and Graham (LPT, through Benoit et al.).
