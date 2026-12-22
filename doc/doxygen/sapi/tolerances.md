<!--
  tolerances.md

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

# Tolerances and margins {#tolerances}

Every floating-point decision in SAPI either defines a result or only skips
work. A test that defines a result closes its boundary with a small rounding
tolerance. A test that skips work widens its reach by a margin much larger
than those tolerances. This page explains which tolerance each test uses, how
the margins are applied, where the code is deliberately exact, the known
limits, and how to measure a tolerance before changing one. The values are
defined in `sapi_config.h`; each one is derived, or its measured need is
given, next to the code that uses it, and this page points there where it
discusses the tolerance instead of repeating the proof.

Notation:

- u = 2^-53 is the unit roundoff of a double and eps = 2u its machine
  epsilon.
- A *cell* is the parallelotope or simplex spanned by D edge vectors from a
  corner (`CellEdges`, `coordinate_geometry.h`). L is the longest of these
  edges and B the corner: a mask's anchor, a blueprint's offset or a tile
  vertex.
- The *anchor*, *blueprint*, *source mask*, *target mask* and *bounding
  disk* are defined in the file comment of `mask.h`. A blueprint's *offset*
  is the position of its anchor relative to the driver node, a source or
  target mask's offset that of its anchor relative to the mask's origin
  (`MaskParameters`, `spatial_containers.h`). R is a mask's bounding radius.
- G is the largest norm of a node position in the grid, bounded by the
  grid's bounding-box corner farthest from the origin
  (`BoundingBox::max_coord_norm`). It is a coordinate norm, not a *grid
  position*, which is the integer index of a root tile in the grid
  (`GridPosition`, `grid_containers.h`).
- S is a blueprint's corner norm, `Mask::position_scale_` plus the norm of
  its anchor.

## Deciding tests and conservative filters

1. **Deciding tests** define the result:
   - the mask node tests (is node b in the mask placed at node a?);
   - the tile membership of a node;
   - the validation of user input.

   They use small *rounding tolerances*. A point on the boundary, or off it
   only by rounding, counts as inside; the shape keeps its meaning.
2. **Conservative filters** only skip work:
   - tile against mask;
   - tile pair against blueprint;
   - bounding disk against node;
   - the edge-wrap reach check.

   A deciding test re-checks everything they pass, so they may accept extra
   but must never reject what the deciding test accepts. They use a *margin*
   far larger than the slack of every deciding test they stand in for, and far
   smaller than any real gap.

The invariant that ties the two together is the filter rule of the main page
(@ref mainpage, "Tile filters are one-sided"): a filter rejects nothing that
the node test accepts. It holds under three conditions:

1. the node test's band beyond the mask boundary stays below the margin;
2. parallelotope and simplex masks add their band bound, `Mask::node_band_`
   from `cell_acceptance_band`, to the margin;
3. a blueprint uses one position scale, `Mask::position_scale_`, for its
   margin and for its cell tolerances or, if it is curved, its stored sizes.

## Constants and their order

All constants are defined in `sapi_config.h`. The last column names where each
is derived or its need is measured.

| Constant | Value | Relative to | Role | Derived or measured at |
|---|---|---|---|---|
| `SP_EPSILON` | 2 eps = 2^-51 | nothing (absolute) | floor of `almost_equal`, threshold of `almost_zero` | `almost_equal` (`numerics.h`): when the floor dominates |
| `EDGE_PRODUCT_REL_TOL` | 16 eps | (L + ‖B‖) L in `edge_product_tolerance`; the product of the edge lengths in `flat_cell` | rounding of one product of edge vectors | `edge_product_tolerance` (`numerics.h`), `flat_cell` (`coordinate_geometry.h`) |
| `CELL_TOLERANCE_REL_TOL<D>` | 16 eps (2D), 64 eps (3D) | (L + ‖B‖) times the lengths of the other edges | tolerance T_i of numerator i of the cell test | `cell_tolerances` (`coordinate_geometry.h`) for masks; `initialize_tile_helpers` (`tile_geometry.h`) for tiles; `initialize_hexagon_helpers` (`tile2d_geometry.h`) and `initialize_tile_helpers_3D` (`tile3d_geometry.h`) for hexagons and hexagonal prisms |
| `TILE_DISK_REL_TOL` | 16 eps | ‖origin‖ + 3r of a tile's disk | widening of tile disks over the rounding of their stored vertices | `CircumscribedRadius::widen_over_vertex_rounding` (`coordinates.h`) |
| `SP_RELATIVE_TOLERANCE` | 512 eps = 2^-43 | the operands, ‖a‖ + ‖b‖ | relative branch of `almost_equal` and `leq_test` | chosen, not derived: it closes comparisons of values computed along different paths (`sapi_config.h`); `almost_equal` (`numerics.h`) gives where the floor dominates it |
| `EXACT_FILTER_REL_TOL` | 2^-30 (about 9.3e-10) | sizes, centers and positions involved | margin of the conservative filters | class comment of `Mask` (`mask.h`), `exact_filter_margin` (`mask_geometry.h`); measured by `blueprint_headroom_test` |
| `GJK_MAX_ITERATIONS` | 64 | none | iteration cap of `convex_sets_intersect`; reaching it reports an intersection | `max_iterations` of `convex_sets_intersect` (`convex_intersection.h`) |

The order is

    16 eps (edge products), 16 or 64 eps (cell numerators)
      < 512 eps (operand-relative closing)
      << 2^22 eps (filter margin)

The values are kept separate on purpose:

- Merging the margin with any rounding tolerance breaks the filter rule.
- Merging the two rounding tolerances at 16 eps would tighten every
  `almost_equal` 32-fold. Merging them at 512 eps would loosen the cell tests
  32-fold in 2D and 8-fold in 3D.
- The tolerances also scale differently. `almost_equal` only knows its
  operands, while a cell test must follow the geometry: a Cramer numerator can
  be near 0 while its rounding, about eps ‖B‖ L, is not. An operand-relative
  tolerance would therefore reject points exactly on an edge.

## Comparison helpers (`numerics.h`)

| Helper | Definition |
|---|---|
| `almost_zero(x)` | `x == 0` or `abs(x) <= SP_EPSILON` (absolute) |
| `almost_equal<floor, relative>(a, b)` | `a == b`, or `abs(a - b) <= floor`, or same sign and `abs(a - b) <= relative * (abs(a) + abs(b))` |
| `leq_test<floor, relative>(s, b)` | `s < b`, or `almost_equal<floor, relative>(s, b)`: a closed comparison that accepts rounding-level excess |
| `interval_test(lo, v, hi)` | `lo < v < hi`, or `v` almost equal to either bound (default tolerances) |
| `edge_product_tolerance` | `EDGE_PRODUCT_REL_TOL` (L + ‖B‖) L |

`floor` and `relative` are template arguments, so a floor of 0 removes the
floor comparison from the inlined per-pair code.

The floor of 2 eps exceeds the relative term when ‖a‖ + ‖b‖ < 1/256; below
that the comparison is effectively absolute. That suits numbers near zero, not
squared mask sizes, which are scales of their own. So:

- the mask node tests use **floor 0** (`leq_test<0.>`), relative to the mask's
  size;
- everything else keeps the **default floor**, where values can legitimately be
  near zero or where the floor covers coordinate rounding (the tile disk
  prefilter).

## Tolerances by module

### Mask node tests

The node tests run on the per-pair path (see @ref masks).

| Shape | Test |
|---|---|
| ball (circle, sphere) | `leq_test<0.>(d², r²)` |
| ellipse, ellipsoid | bounding-disk prefilter, then the quadratic form in the frame of the axes, the comparisons relative only (floor 0); a displacement component within `SP_EPSILON` of 0 in that frame skips its term (`almost_zero`) |
| parallelotope | prefilter on the bounding disk widened by `1 + 2 EXACT_FILTER_REL_TOL` on r², then the cell test with the mask's stored T_i |
| simplex | as the parallelotope, with the sum test of the simplex |
| shell (annulus, spherical shell) | outer `leq_test<0.>(d², r_out²)`; inner `!(d² < r_in²)`, exact |

The one-node forms (source and target masks) forward to the pair forms with a
zero driver, so both share one tolerance per shape. A curved mask (ball,
shell, ellipse, ellipsoid) also tests stored sizes that
`scale_mask_to_positions` grew once, before the per-pair tests, for the
positions it subtracts, with S the corner norm (a blueprint's
`position_scale` plus |anchor|, a source or target mask's |anchor|):

- r², and a shell's r_out², by `edge_product_tolerance` of r and S, about
  32 u (r + S) r;
- a shell's r_in² narrowed by as much, to 0 when the hole is smaller;
- the squared semi-axes and the bounding disk of an ellipse or ellipsoid by
  the relative `EDGE_PRODUCT_REL_TOL` (a_max + S) / a_min.

Its filters read the same stored sizes, so its `node_band_` stays 0. Source
and target masks need the growth too, although their difference b - anchor
rounds only with the mask's size: a shell's inner test has no tolerance, so
the rounding of d² alone would decide nodes on the inner sphere, and the
rotation into a turned ellipse's axes moves its quadratic form by about the
axis ratio times the rounding, beyond the relative tolerance from ratios of a
few thousand.

A prefilter inside a node test must be at least as loose as the exact test
after it. This is why the disks of parallelograms, triangles and their 3D
counterparts, which pass through corners of the cell, are widened by about
2^-30 R.

### The cell test

The cell test, `algebraic_projection_comparison` (see @ref geometry), is
Cramer's rule without division. The numerators are sign-normalized by the
determinant, and each one is compared with its own tolerance, set by
`cell_tolerances`:

    T_i = CELL_TOLERANCE_REL_TOL<D> (L + ‖B‖) prod_{j != i} ‖e_j‖

- A point passes when `-T_i <= n_i` and `n_i <= abs(det) + T_i` for every i.
  The sum test of a simplex, and the base of a triangular prism, compares the
  sum of the numerators with `abs(det)` plus the sum of the T_i.
- **The scale is L, the longest edge from the corner.** The edge opposite the
  corner never enters a numerator product, and every point of a simplex lies
  within L of its corner (2L in a triangular prism).
- The corner norm enters because the displacement from the corner is a
  difference of rounded coordinates. The function takes a squared norm, so a
  caller may pass a bound that covers several corners or positions:
  - hexagon cells pass the farthest of their three cell corners (`max_norm2`).
    The three cells of a 2D hexagon share the determinant of cell 0, while
    each cell of a hexagonal prism computes its own: with cell 0's, the top
    and bottom faces of a tall prism move by about height / side times the
    vertex rounding;
  - blueprints pass `position_scale_ + ‖anchor‖` (`scale_mask_to_positions`).
- **The band.** A point is accepted at most about 2 T_i over the area spanned
  by the face's edges beyond face i. That is about 7e-15 (2D) or 3e-14 (3D)
  times (L + ‖B‖) for a cell with right angles, whatever its aspect ratio. It
  is divided by the sine of the angle between the face's edges for a skewed
  cell, and it is wider beyond the sum face of a simplex.
- `cell_acceptance_band` bounds all of these at setup. The bound is stored as
  `Mask::node_band_` and added to every filter margin, which is the second
  condition of the filter rule.

What `CELL_TOLERANCE_REL_TOL` provably covers differs by cell kind. Mask
cells, whose edges are stored exactly, are proved (`cell_tolerances`). Tile
cells rest on a measured bound for the rounding of stored vertices, about
3.6 u (‖B‖ + L), which raises the factor they need to about 13 u for
triangles, 21 u for rectangles and 61 u for 3D cells
(`initialize_tile_helpers`), below the 32 u and 128 u used. The 2D hexagon
rests on a measurement: its shared determinant makes a coarse bound about
64 u, while exact boundary points needed at most about 5 u
(`initialize_hexagon_helpers`).

### Tile membership and node insertion

See @ref tiles and @ref nodes.

- `BoundingBox::coord_in_box`: `interval_test` per axis, default tolerances.
  A node on a box border is not lost; the exact tile test decides afterwards.
- `Tile::coord_in_tile`:
  1. A disk prefilter (`CircumscribedRadius::coord_in_radius`, default
     `leq_test`, with the floor). The disk covers the stored vertices and is
     widened once at construction by `TILE_DISK_REL_TOL` (‖origin‖ + 3r)
     (`widen_over_vertex_rounding`). That widening covers nodes on the *exact*
     vertices of far tiles, which differ from the stored ones by their rounding.
  2. The cell test with the tile's stored T_i.
- Tiles are closed: a node on a tile's border, or off it by rounding, counts
  as inside. Neighboring tiles meet along a common edge or face only in exact
  arithmetic. Each root tile is built around the center that the grid
  computes from its grid position, and its stored vertices are rounded on
  their own, so the stored borders of two neighbors overlap or leave a gap of
  the size of the vertex rounding. The cell tolerance covers that rounding: a
  node on a tile's exact border is accepted by that tile
  (`cell_tolerance_test`), so a node on the exact common border is never
  rejected by both neighbors.
- Every node is inserted exactly once. `recursive_bounds_test`
  (`node_insertion.h`) descends the bounding boxes in order and stops at the
  first owned tile that accepts the node; `recursive_sub_tile_test` likewise
  descends into the first sub-tile that accepts it.
- If no sub-tile claims a node, `recursive_sub_tile_test` places it in the
  nearest sub-tile (strict `isless`, so the first wins ties). Placement never
  loses a node inside a tile that accepted it.

### Validation of user input

- **Absolute size floors.** `almost_zero` on squared sizes rejects lengths
  below about 2.1e-8 (the square root of 2 eps), for masks and tiles. Above the
  floor the node tests are scale-free.
- **Flat cells.** `flat_cell` rejects a parallelotope or simplex when
  `det² <= (16 eps)² prod ‖e_j‖²`, a sine below about 3.6e-15, because the sign
  of the determinant is not reliable there. Thin cells above that limit are
  valid; their larger band goes into `node_band_`.

### Other geometry

- **`sort_triangular_vertices`** compares squared edge lengths with
  `edge_product_tolerance`, so right-angle, isosceles, equilateral, 30-60-90
  and 120-degree tiles are recognized after their midpoints are rounded. A
  tolerance comparison is not transitive; the split it chooses stays valid
  either way.
- **`smallest_enclosing_ball`** works in a frame relative to the first point and
  compares candidates with `leq_test`. Its final radius is recomputed from the
  rounded center, so the ball always covers. It is minimal only up to the
  `leq_test` tolerance.
- **`project_point_to_polygon_perimeter`** projects onto each edge with the
  clamped projection and keeps the nearest result. It does not snap to
  vertices, so the result is exact up to rounding.

## Margins

`exact_filter_margin(position_scale, node_band, disks...)` (`mask_geometry.h`)
returns

    EXACT_FILTER_REL_TOL * sqrt(position_scale² + sum_i (r_i² + ‖o_i‖²)) + node_band

over the disks involved:

- the mask's bounding disk;
- the tile disks;
- for blueprint tests, a zero-radius disk at the node.

`position_scale` is 0 for source and target masks. For a blueprint it is twice
the norm of the grid's bounding-box corner farthest from the origin, plus the
farthest image displacement under edge wrap (set once by
`scale_mask_to_positions`).

The difference lies in what the node test subtracts. A source or target mask
stores its anchor as an absolute position and tests the node's position b
against it, b - anchor, two stored doubles. Only a node near the mask can be
inside it, and for such a node each coordinate of the difference rounds by at
most about u (|anchor| + size), wherever the mask is placed: the corner norm
in its cell tolerances and curved sizes, and the origin norms in its margin,
cover it. A blueprint tests b - (a + anchor) for a driver a anywhere in the
grid: the sum a + anchor rounds by about u ‖a‖, which no size of the
blueprint bounds, so the blueprint carries the scale of the positions.

The margin grows with the sizes, because the rounding of distances and GJK
supports grows with them. It also grows with the coordinates, because
positions far from the origin round by about eps times their norm. A fixed
absolute margin would fail for large or distant geometry. A margin relative to
the mask alone would fail far from the origin.

### How a margin is applied

The rule is the same everywhere: move the filter's boundary in the direction in
which it can only accept more.

| Filter | How the margin enters | Examples |
|---|---|---|
| disk reject ("too far") | added to the reach: ‖c1 - c2‖ ≤ r1 + r2 + margin | `Mask::tile_overlap` first stage, `Mask::tiles_within_mask_range`, `coord_tile_in_blueprint_support` |
| ball against tile | added to the radius before squaring | `ball_mask_meets_tile`, `coord_tile_in_ball_blueprint` |
| tile pair against ball | added to the radius of the range test (2D polygon distance, 3D GJK) | `tile_pair_in_ball_blueprint` |
| convex shape against tile (GJK) | grows the shape by a ball of radius margin | `mask_support_meets_tile`, `coord_tile_in_blueprint_support`, `tile_pair_in_blueprint_support` |
| reject inside a hole | **subtracted** from the inner radius: reject only if the farthest vertex is within r_in - margin | `inside_shell_hole` |
| "fully inside" claim | FULL only if the tile clears r_in + margin, otherwise PARTIAL | `overlap_with_all_vertices_in_shell_mask` |
| stored bounding disk | widened once at setup, r² (1 + 2 `EXACT_FILTER_REL_TOL`) | parallelogram, triangle, parallelepiped, tetrahedron masks |
| allowed reach | **lowered** to P (1 - `EXACT_FILTER_REL_TOL`) | `bounding_disk_within_wrap`, `ball_blueprint_within_wrap` |

Subtracting and lowering follow the same rule: there the smaller value is the
conservative one.

`convex_sets_intersect` (`convex_intersection.h`) reports "separated" only when
its distance lower bound exceeds the margin, the threshold of the boolean GJK
query it follows (cited there; see the main page's References). Every
uncertain outcome reports "intersect":

- a zero direction;
- a simplex already within the margin;
- a full or flat simplex;
- no progress;
- NaN;
- reaching `GJK_MAX_ITERATIONS`.

## Deliberately exact comparisons

Where a tolerance would hurt determinism, or where safety comes from
elsewhere, the code compares exactly. It uses the NaN-safe `std::isless` and
`std::islessequal`, so that NaN falls on the safe side.

- The inner edge of a shell in the node test: the stored r_in² is narrowed by
  the rounding allowance instead (`scale_mask_to_positions`), and the filters
  carry the margin.
- `r_in < r_out` in shell validation.
- Nearest-candidate picks, with strict `isless` so that the first or lowest
  index wins ties deterministically:
  - the nearest-sub-tile fallback;
  - `project_point_to_polygon_perimeter`;
  - the minimal image displacement (`find_minimal_displacement`).
- `point_in_convex_polygon`: the orientation comes from the sign of the
  polygon's area, and the inputs must be finite.
- GJK feature selection: every uncertain branch is conservative.

## Rounding model

The bounds behind these tolerances hold:

- for any evaluation order of the sums;
- for any fused multiply-add contraction. The build uses `-march=native` with
  GCC's default contraction, so one expression can round differently at
  different inlined call sites.

They assume no overflow or underflow, and that stored edge vectors and corners
are the exact inputs of the test.

## Known limits

- **Curved masks.** They are closed at any distance because their stored
  sizes grow with the positions they subtract: a blueprint's with the grid's
  extent, a source or target mask's with the norm of its anchor. In exchange,
  nodes up to about 16 u (r + S) beyond the border of a ball or shell count
  as inside, about 4e-15 G for a blueprint and 2e-15 times the distance of
  the anchor from the origin for a source or target mask. Approximately
  proportional to the axis ratio for an ellipse or ellipsoid.
- **Polygonal and polyhedral blueprints.** They are closed at any distance
  because their T_i follow the grid's extent. In exchange, the band beyond each
  face grows with the largest position norm G: about 1.4e-14 G in 2D and
  6e-14 G in 3D.
- **Skewed cells.** The band grows as 1/sin of the angle between a face's
  edges, down to the `flat_cell` limit. `node_band_` keeps the filters
  conservative, at the price of passing more tiles for such masks.
- **Edge wrap far from the origin.** Lowering the reach by 2^-30 P absorbs
  coordinate rounding only while the grid lies within about 2^22 periods of the
  origin, measured in its own length along the wrapped axis.
- **Tile cells.** The tile tolerances, and the 2D hexagon's shared
  determinant, rest on measured bounds, not derived ones (see the cell test
  above).
- **Filter headroom.** The margin exceeds the node test's overshoot by a
  measured factor of about 7 in 2D (7.15) and 6 in 3D (6.00), at the sum face
  of thin simplices; other faces have far more. `blueprint_headroom_test`
  fails below 5 in both.

## Measuring a tolerance

A tolerance or margin change is accepted on measurements, not on argument
alone. The protocols below found or settled every limit on this page; follow
them when a test is added, a constant changes or a new shape arrives.

1. **Use the project's flags.** Build against the library with its own flags
   (`-O3 -march=native`). Results change with FMA contraction and inlining, so
   a probe built with other flags measures other code. A test that claims a
   closed boundary must also pass with its test unit built at `-O0` (the
   library keeps its flags, so this covers the node tests compiled in the
   test unit, the inline templates): a check that passes only by how one build
   rounds rests on no bound. Tests that failed this way get a second CTest
   build at `-O0` (`unoptimized_tests` in `testsuite/sapi/CMakeLists.txt`);
   Test the full suite with the library also at `-O0` with
   `-Dwith-cxx-optimize=-O0`.
2. **Use an independent oracle.**
   - Judge each verdict in extended precision (`long double` or `__float128`),
     with no SAPI geometry.
   - Build the reference from definitions, such as the lattice formulas and the
     prism definition, not from SAPI's helpers.
   - If a SAPI-built reference cannot be avoided (for example, a tile built at
     the origin and then translated), state its own error and check that it is
     small against what is measured.
   - Before trusting the oracle, check the stored geometry against it (for
     example, every stored vertex against the oracle's vertices).
3. **Round inputs once from exact points.** Place nodes on exact boundary
   points and round each once to double:
   - vertices;
   - edge points at 1/3, 1/2 and 2/3;
   - face centroids;
   - lattice nodes k/10.

   Report the exact verdict on the stored doubles next to the code's verdict.
   This separates the test's error from input rounding.
4. **Measure the band.**
   - Find the farthest node the node test accepts along a ray normal to the
     face: a geometric scan, then bisection.
   - Report its distance beyond the exact face plane in extended precision.
   - Bisection assumes that acceptance is monotone along the ray. Near the
     rounding level it can flicker, so scan densely enough to see a gap, or
     report the first rejection as well.
5. **Test the filters at the worst gap.** Put a tile whose near face passes
   through the farthest accepted node. For tile pairs, add a tile whose far
   face touches the driver, so that the gap seen by the filter equals the
   band. Then run the real filters:
   - source and target masks: `tile_overlap`, `overlap_with_tile_surface`, and
     the leaf chosen by `recursive_sub_tile_test`;
   - blueprints: the point and pair filters.

   A node that the node test accepts but a filter rejects is a loss.
6. **Report in fixed units.**
   - Overshoot in units of 2^-30 R.
   - The ratio of band to margin, and the headroom: margin over overshoot.
   - Stored-geometry rounding in units of u (‖B‖ + L).

   These are the units in which the constants are stated.
7. **Sweep to the worst case.**
   - Aspect ratios from 10^2 to 10^7, densely (several points per decade):
     the worst sum-face case lies between decades.
   - Face-angle sines from 10^-3 down to the `flat_cell` limit.
   - Distances from the origin in mask or tile sizes up to 10^5.
   - For blueprints, G = 3R to 300R.
   - Anchor offsets, and tile radii of R/5 and R/4.
   - Translate the driver and tiles to the placements that minimize the
     margin, and re-run the node test at each placement.
   - Include the cases a regular grid hides: the outer corner of a grid (one
     owner tile), isolated tiles, and thin tiles with nodes on shared faces.
8. **Validate an emulation, then measure a proposed tolerance with it.** A
   change can be measured before it is made by copying the numerator formulas
   into the probe with the tolerance as a parameter. First run the emulation
   with the library's current tolerance against the library at every scanned
   node and count the disagreements: expect 0, or a rare rounding-level flip
   from a different FMA contraction. Only then run it with the new tolerance;
   its disagreements with the library are the effect of the change.
   Re-validate after any change to the library, because a stale emulation
   gives wrong numbers silently. The same applies to local copies of the
   filters with the margin as a parameter: validate them against the library
   at the current margin before running them with another.
9. **Edge wrap.** Under edge wrap a pool node is tested at its images, its
   position moved by -P, 0 and +P along each wrapped axis of period P, and
   `find_minimal_displacement` (`connection_rules.h`) connects the pair
   through the image in the mask closest to the anchor. A blueprint is
   accepted only if it is narrower than the period by its margin
   (`Mask::within_wrap`), so that no image beyond the nearest ones can be in
   the mask. Rounding can break both assumptions far from the origin, so
   measure them:
   - Place the grid 10^2 to 10^5 periods from the origin, and set the
     blueprint's offset to the largest one `within_wrap` still accepts
     (bisection on the real check), then slightly smaller.
   - Draw pairs so that some image lands within a tiny relative distance of
     the mask boundary, plus uniform pairs.
   - In the oracle, test the images from -3 to +3 periods in extended
     precision, with a signed distance to the boundary for each, and pick the
     image in the mask closest to the anchor.
   - Compare with the code's verdict and image, and count three kinds of
     disagreement, each beyond a tolerance of 2^-30 P (the reach margin): a
     pair the code does not connect although an image lies inside the mask; a
     pair the code connects through an image that lies outside the mask; and
     a pair connected through a different image than the closest one in the
     mask, when the two differ in squared distance by more than rounding.
   - Count separately the pairs whose only images in the mask are beyond the
     nearest ones: the image set cannot reach them, so any such pair means the
     reach check accepted a blueprint too wide.
10. **Coverage of tolerance branches.** To see whether a test reaches an
    `almost_zero` branch, build the test at `-O0 --coverage`. Read the counts
    from the test objects: inlined copies in the library are not counted.
11. **Turn a probe into a test.**
    - Set the threshold below the measured value, not at it. For example,
      `blueprint_headroom_test` fails below 5 against measured minima of
      7.15 (2D) and 6.00 (3D).
    - Guard against a vacuous pass: every case must accept at least one node
      beyond the face.
    - Check by mutation that the test fails on the code it guards against
      (for example, with `node_band_` removed from the margin).

## Tests that guard these rules

| Test | What it guards |
|---|---|
| `exact_geometry_test`, `exact_geometry3d_test` | the mask and tile filters never reject what an independent oracle accepts; 3D thin masks (needles, slivers, plates, thin tetrahedra) |
| `blueprint_headroom_test` | 2D and 3D blueprint and source-mask filters keep the farthest accepted node, with a margin at least 5 times the overshoot |
| `hexagonal_prism_cells_test` | tall hexagonal prisms far from the origin accept their exact boundary points (each cell its own determinant) |
| `curved_mask_scale_test` | curved source masks, blueprints and wrapped copies, at the origin and far from it, accept nodes exactly on their border, and their filters keep them; thin turned source ellipses and ellipsoids up to an axis ratio of 10^5; also built at `-O0` (`curved_mask_scale_test_O0`), since its node tests are compiled in the test unit |
| `thin_tiles3d_test` | thin 3D tiles: stored vertices against an oracle, nodes on exact vertices, edges and faces placed, and the filters keep the holding tile and leaf |
| `cell_tolerance_test` | cell tests closed at every scale, offset and aspect ratio; shared edges in both tiles; numerator rounding below 0.25 T_i; needle end faces; hexagon corners |
| `node_test_scale_test` | node tests independent of the length scale; far blueprints; nodes on exact vertices of far tiles |
| `circle_filter_margin_test` | circle and annulus filters with the margin, far from the origin |
| `degeneracy_checks_test` | relative degeneracy checks (flat cells, slivers) |
| `triangle_tile_disk_test`, `tile_disk_cover_test`, `stored_radius_test` | tile disks contain their vertices and keep `radius_` consistent |
| `mask_reach_test`, `geometry_connections_test` | edge-wrap reach limits against a brute force over two periods |
| `tile2d_projection_test`, `tiles3d_test` | perimeter and prism-surface projections, near vertices and edges |

## Checklist for new geometry

1. Decide whether the new test decides a result or is a filter.
2. In a deciding test:
   - squared distances against a mask size use `leq_test<0.>`;
   - products of edge vectors use a tolerance built like `cell_tolerances`:
     one per numerator, scaled by the lengths in its own product and by the
     corner norm;
   - a curved mask grows its stored sizes for the positions it subtracts
     (`scale_mask_to_positions`, once per call for every mask), so that its
     filters read the same sizes;
   - degeneracy checks are relative, as in `flat_cell`, above an `almost_zero`
     floor.
3. In a filter:
   - apply `exact_filter_margin` over every disk involved, including a
     zero-radius disk at the node for blueprints, plus the mask's
     `position_scale_` and `node_band_`;
   - move the boundary toward accepting more (see the table above);
   - report "intersect" on every uncertain GJK outcome.
4. A prefilter inside a deciding test must be at least as loose as the exact
   test after it: widen stored disks that pass through vertices.
5. Measure as in "Measuring a tolerance", and keep the result as a test in the
   table above.
