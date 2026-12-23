.. _spatially_structured_networks:

Spatially structured networks with NEST GPU
===========================================

In a spatially structured network, every neuron has a position in space, and
whether two neurons connect, and with which weight and delay, depends on where
they are. NEST GPU builds such networks from Python with its spatial API
(SAPI), in two or three dimensions. Space is divided into tiles that are shared
among the MPI processes, and each process computes the connections of the
tiles it owns, in parallel over its OpenMP threads. The resulting neurons and
connections are ordinary NEST GPU nodes and connections, simulated like any
other.

This guide follows the steps of a typical script: define a tile grid, place
neurons in it (randomly or at given positions), select neurons by region, and
connect them. It ends with the known limitations and the differences from
NEST's :ref:`spatially structured networks <nest:spatial_networks>`.

A complete two-dimensional example looks as follows:

.. code-block:: python

   import nestgpu as ngpu
   from nestgpu import spatial

   ngpu.ConnectMpiInit()  # before any spatial call, also with a single process

   # 4 square tiles covering a 2 x 2 square centered on the origin; with
   # "round_robin" any number of MPI processes can share them
   grid_params = ngpu.centered_grid_params(num_tiles=4, dimensions=2, extent=4.0)
   ngpu.generate_tile_grid(grid_params, rank_tile_ownership="round_robin")

   # 1000 neurons at random positions in the grid
   neurons = ngpu.generate_nodes_in_grid("iaf_psc_exp", 1000)

   # every neuron connects with probability 0.5 * exp(-d / 0.2) to the neurons
   # within distance 0.5, d being the distance between them
   ngpu.compute_spatial_connections(
       neurons,
       neurons,
       {"mask_blueprint_name": "circular", "mask_blueprint_params": [0.5]},
       {
           "rule": "pairwise_bernoulli",
           "p": 0.5 * spatial.exp(spatial.distance, beta=0.2),
           "weight": 1.0,
           "delay": 1.0 + spatial.distance,
       },
   )

   ngpu.Simulate(100.0)
   ngpu.MpiFinalize()

Some rules hold for every spatial call:

* **Calls are collective.** Every MPI process makes every spatial call, in the
  same order and with the same arguments; the processes exchange nodes and
  connections during these calls. Results of the ``get_`` and ``view_`` queries
  are those of the local process (rank) only.
* **One grid per process.** A script defines one tile grid, before any spatial
  node is created; all spatial populations of the script live in it.
* **MPI first.** Call ``ngpu.ConnectMpiInit()`` before the first spatial call;
  until then SAPI sees a single process.
* **Errors.** Invalid arguments and errors of the library raise ``ValueError``
  with the library's message, an unknown key in a parameter dictionary raises
  ``KeyError``, and a value of the wrong type (for example a weight that is
  neither a number nor a spatial expression) raises ``TypeError``.
  ``ngpu.get_parameter_names()`` lists the valid names of tile shapes, mask
  shapes, connection rules, distribution modes, spatial functions and random
  number generators.

.. _spatial_tile_grid:

Defining a tile grid
--------------------

The tile grid divides space into tiles of one shape and assigns each tile to
one or more MPI processes. Neurons are placed only inside tiles, and each
process holds the neurons of the tiles it owns. The snippets of this guide
start after ``import nestgpu as ngpu`` and ``ngpu.ConnectMpiInit()``; since a
script has a single grid, the grid snippets are alternatives.

Tile shapes and grid parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A grid is described by a dictionary ``grid_params`` with the following keys.
The number of entries of ``grid_dimensions`` sets whether the grid is two- or
three-dimensional.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning
   * - ``grid_dimensions``
     - Number of tiles along x, y (and z): 2 or 3 positive integers.
   * - ``tile_type``
     - Tile shape (see the table below).
   * - ``tile_side_lengths``
     - 1 to 3 positive lengths of the tile, depending on the shape (see the
       table below), in the units of the neuron positions.
   * - ``grid_origin``
     - Position of the first tile (grid position 0), one coordinate per
       dimension.
   * - ``tile_angular_offsets``
     - Optional rotation of the whole grid about ``grid_origin``, in degrees,
       clockwise. In 2D one angle; in 3D up to three angles ``alpha``,
       ``beta``, ``gamma`` about z, y and x (missing ones are 0). Any finite
       angle is valid. Empty or missing: no rotation.

.. list-table::
   :header-rows: 1
   :widths: 8 20 47 25

   * - Dim.
     - ``tile_type``
     - ``tile_side_lengths``
     - ``grid_dimensions``
   * - 2D
     - ``rectangle``
     - ``[edge]`` (square) or ``[width, height]``
     - any
   * - 2D
     - ``triangle``
     - ``[leg]`` or ``[first_leg, second_leg]``: the legs of a right triangle
       along x and y
     - x even
   * - 2D
     - ``hexagon``
     - ``[side]``
     - y even
   * - 3D
     - ``box``
     - ``[edge]`` (cube), ``[edge, height]`` or ``[width, depth, height]``
     - any
   * - 3D
     - ``triangular_prism``
     - ``[leg]``, ``[leg, height]`` or ``[first_leg, second_leg, height]``
     - x even
   * - 3D
     - ``hexagonal_prism``
     - ``[side]`` or ``[side, height]``
     - y even

Rectangles, boxes and hexagons are centered on their grid positions. Triangles
come in pairs: two right triangles of opposite orientation fill one rectangle
with the given legs, placed like a rectangle tile, so a triangle grid has an
even number of tiles along x. Hexagons are pointed at the top and laid out in
rows, every other row shifted by half a hexagon, so a hexagon grid has an even
number of rows (y). A single triangle or hexagon (one tile along x and y) is
also valid. In 3D the tiles are prisms over the 2D shapes, stacked in layers
along z, with any number of layers.

Tiles are numbered with x varying fastest: in a grid of ``nx`` by ``ny``
(by ``nz``) tiles, the tile at grid position (x, y, z) has the index
``x + nx * (y + ny * z)``. Tile indexes are used for the ownership of tiles and
to restrict a population to a set of tiles.

A two-dimensional grid of 4 x 2 squares of side 0.5, starting at the origin and
turned by 30 degrees:

.. code-block:: python

   grid_params = {
       "grid_dimensions": [4, 2],
       "tile_type": "rectangle",
       "tile_side_lengths": [0.5],
       "grid_origin": [0.0, 0.0],
       "tile_angular_offsets": [30.0],
   }
   ngpu.generate_tile_grid(grid_params, rank_tile_ownership="round_robin")

Centered grids
~~~~~~~~~~~~~~

``ngpu.centered_grid_params(num_tiles, dimensions, extent, angles=None,
tile_type=None)`` returns the ``grid_params`` of a grid of ``num_tiles`` tiles
whose total area (2D) or volume (3D) is ``extent``, arranged to fill a square
or cube as nearly as the tile count allows, and centered on the origin. The
tile shape defaults to ``rectangle`` in 2D and ``box`` in 3D. Triangle and
hexagon shapes (and their prisms) need an even number of tiles, or a single
one. A tile count with unbalanced factors, such as a prime number, gives
elongated tiles and a warning. The returned dictionary can be changed before it
is passed to ``generate_tile_grid``, but changing the lengths or angles moves
the grid off center: the origin in the dictionary was computed for the
returned lattice, so new lengths change the lattice and its mean, and new
angles turn the grid about the old origin, which is no longer the mean of the
tile centroids. To get a different centered grid, call
``centered_grid_params`` again with another extent, tile count or angles
instead of editing the dictionary.

The center is the mean of the tile centroids. For every grid except a single
triangle (or a single triangular prism face, stacked along z), this is also the
center of the grid's bounding box. A single triangle is centered on its vertex
mean, which is not the center of its bounding box.

A three-dimensional grid of 8 hexagonal prisms filling a volume of 1, turned
about the z axis by 15 degrees:

.. code-block:: python

   grid_params = ngpu.centered_grid_params(
       8, 3, 1.0, angles=[15.0], tile_type="hexagonal_prism"
   )
   ngpu.generate_tile_grid(grid_params, rank_tile_ownership="round_robin")

Tile ownership
~~~~~~~~~~~~~~

The argument ``rank_tile_ownership`` of ``generate_tile_grid`` assigns the
tiles to the MPI processes (ranks):

* ``"unique"`` (default): rank ``i`` owns tile ``i``; the grid must have as
  many tiles as there are processes.
* ``"round_robin"``: rank ``r`` owns the tiles ``r``, ``r + P``,
  ``r + 2P``, ..., with ``P`` processes. With fewer tiles than processes, some
  ranks own no tile.
* ``"shared"``: every rank owns every tile.
* A list with one collection of tile indexes per rank, for any other
  assignment.

A tile may have several owners, which then divide its neurons among them. A tile
without an owner cannot hold neurons: positions inserted there are not placed
but returned as leftovers. Each rank computes the connections of the neurons it
holds, so the ownership spreads the work over the processes. For example, with
two processes, rank 0 owns the left half and rank 1 the right half of a 4 x 2
grid:

.. code-block:: python

   grid_params = ngpu.centered_grid_params(8, 2, 1.0)  # 4 x 2 squares
   ngpu.generate_tile_grid(grid_params, [[0, 1, 4, 5], [2, 3, 6, 7]])

Splitting tiles
~~~~~~~~~~~~~~~

Each tile can be split into smaller cells (leaves), which speeds up the search
for neurons inside a mask. Each split level divides every leaf again: a
rectangle into 4, a triangle into 2, a box into 8 and a triangular prism into
4; the first split divides a hexagon into 6 and a hexagonal prism into 12,
every further split into 2 and 4. The number of levels is given directly with
``num_splits`` (default 0, no splitting). When ``expected_total_nodes`` is
positive, ``num_splits`` is ignored and the number of levels is the largest
whose leaves still hold at least ``expected_nodes_per_leaf`` neurons (default
100) on average:

.. code-block:: python

   ngpu.generate_tile_grid(
       ngpu.centered_grid_params(4, 2, 1.0),
       "round_robin",
       expected_total_nodes=100000,
       expected_nodes_per_leaf=50,
   )

Splitting does not change where neurons can be placed, but it changes the
random positions drawn for a given seed (see :ref:`spatial_rng`).

Edge wrapping
~~~~~~~~~~~~~

Connections can wrap around the edges of the grid, as on a torus, so that
neurons near opposite edges are neighbors. Edge wrapping is not a property of
the grid: it is chosen per connection call (key ``edge_wrap`` in the
connection parameters, see :ref:`spatial_connections`). The grid defines the
periods of the wrapping, along every axis at once: the size of the grid along
the axis, that is the tile length times the number of tiles for rectangles and
boxes; for triangles, half the number of triangles times the first leg along
x and the second leg times the number of rows along y; and
``sqrt(3) * side`` times the number of hexagons along x and ``1.5 * side``
times the number of rows along y for hexagons; in 3D the layer height times
the number of layers along z. The periods turn with the grid. A grid of a
single triangle or hexagon (or a single prism over one) cannot be wrapped. A
mask that reaches two or more periods away along an axis raises
``ValueError`` (see :ref:`spatial_connections`).

Plotting the grid
~~~~~~~~~~~~~~~~~

``ngpu.get_grid_vertices()`` returns ``(tile_indexes, tile_vertices,
leaf_vertices)`` for the tiles the local rank owns, and
``ngpu.get_grid_collections()`` returns Matplotlib collections of the same
tiles and leaves, ready to be added to an axes. In 3D they are
``Poly3DCollection`` objects with one polygon per face, to be added with
``ax.add_collection3d`` to axes created with ``projection="3d"``. To draw the
whole grid, gather the tiles of every rank, or plot on each rank.

.. code-block:: python

   import matplotlib.pyplot as plt

   grid, tiles, leaves = ngpu.get_grid_collections(
       {"facecolor": "none", "edgecolor": "black"},
       {"facecolor": "none", "edgecolor": "gray"},
   )
   fig, ax = plt.subplots()
   ax.add_collection(leaves)
   ax.add_collection(tiles)
   ax.autoscale()
   ngpu.free_view_gc()  # releases grid, a view of library memory
   fig.savefig(f"grid_rank{ngpu.get_rank()}.png")

.. _spatial_distributing_nodes:

Spatially distributing neurons in a tile grid
---------------------------------------------

``generate_nodes_in_grid`` creates a population of neurons at random positions
in the grid:

.. code-block:: python

   neurons = ngpu.generate_nodes_in_grid(
       "iaf_psc_exp",
       num_nodes=10000,
       status_dict={"I_e": 300.0},
   )

Like every spatial call, it is made on every rank with the same arguments. It
creates ``num_nodes`` neurons (at least 1) of the model over all processes, each
with ``num_ports`` receptor ports (default 1, for multisynapse models), and
applies ``status_dict`` to the neurons of the local rank. The positions are
drawn uniformly within the tiles, in two stages: first the number of neurons of
each tile is drawn according to ``grid_distribution_mode``, then the neurons a
rank holds in a tile are distributed over the tile's leaves according to
``tile_distribution_mode``, uniformly within the area or volume of each leaf.
The modes are given by name or by index:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - Counts per tile (grid level) or per leaf (tile level)
   * - ``"free"`` (0)
     - Each neuron draws a random grid position along every axis (grid level),
       or a random child cell at every split level (tile level). At the grid
       level it cannot be combined with a tile set.
   * - ``"squeezed"`` (1)
     - Each neuron draws one tile (or leaf) uniformly at random. Default at
       the tile level.
   * - ``"balanced"`` (2)
     - Every tile (or leaf) gets the same number of neurons, and a random
       subset of them one more for the remainder, so counts differ by at most
       one. Default at the grid level.

With ``"free"`` and ``"squeezed"`` the counts vary randomly around the mean,
as for independently placed neurons; ``"balanced"`` gives the most even
density the counts allow.

The argument ``tiles`` restricts the population to a set of tile indexes
(all tiles when it is ``None`` or empty). Every tile the population uses must
be owned by some rank, so in a grid with unowned tiles a population needs a
tile set. Neurons of a tile with several owners are divided among the owners.
In 3D, for example, a population can be placed in the lowest layer of a grid
of 2 x 2 x 2 boxes:

.. code-block:: python

   ngpu.generate_tile_grid(ngpu.centered_grid_params(8, 3, 1.0), "round_robin")
   bottom = ngpu.generate_nodes_in_grid(
       "iaf_psc_exp",
       1000,
       tiles={0, 1, 2, 3},
       grid_distribution_mode="squeezed",
       tile_distribution_mode="balanced",
   )

Populations above 2147483647 neurons are possible only over all tiles, with
the grid mode ``"balanced"``, with each rank owning exactly one tile and each
tile having exactly one owner, and with enough tiles that none gets more than
2147483647 neurons.

Spatial populations
~~~~~~~~~~~~~~~~~~~

``generate_nodes_in_grid`` returns a ``SpatialNodeSeq``, the handle that the
other spatial calls take. Its field ``total_length`` is the number of neurons
over all ranks, and ``local_index`` and ``local_length`` give the neurons of
the local rank as one contiguous range of node indexes (both are ``None`` when
the rank holds none). These are ordinary NEST GPU nodes:

.. code-block:: python

   if neurons.local_index is not None:
       local = ngpu.NodeSeq(neurons.local_index, neurons.local_length)
       ngpu.SetStatus(local, {"C_m": 200.0})

Node indexes are those of the local rank's simulator.
``ngpu.get_node_positions(neurons)`` returns ``(indexes, coordinates)`` of the
local neurons, with one list of coordinates per dimension (all x, then all y,
...), and ``ngpu.view_node_positions`` returns the same data as read-only NumPy
arrays, valid until ``ngpu.free_view_gc()``.
``ngpu.get_distributed_node_sequences(neurons)`` returns, identically on every
rank, the node ranges of the whole population as
``{rank: {tile index: (first index, number of nodes)}}``; ranks without
neurons of the population are left out.

.. _spatial_rng:

Random numbers and reproducibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SAPI draws its random numbers (neuron positions and counts, and random
connections) from its own generators. The base seed, the generator and the
number of OpenMP threads are set with ``ngpu.set_rng_seed`` (an unsigned 32-bit
integer), ``ngpu.set_rng_type`` (``"pcg"``, the default, or
``"mersenne_twister"``) and ``ngpu.set_num_threads`` (default 1), and read
with the corresponding ``get_`` functions. They can be set before or after
``generate_tile_grid``, but only until SAPI draws its first random number,
that is until the first population is created or connected; afterwards they
raise ``ValueError``. ``set_rng_seed`` also sets the seed of the simulator's
own random generator to the same value.

.. code-block:: python

   ngpu.set_rng_seed(12345)
   ngpu.set_num_threads(4)
   ngpu.generate_tile_grid(ngpu.centered_grid_params(4, 2, 1.0), "round_robin")
   neurons = ngpu.generate_nodes_in_grid("iaf_psc_exp", 1000)

A script gives the same positions in every run with the same seed, generator,
number of processes, tile ownership, splits and order of spatial calls, and
with the same number of threads on every rank. Each population draws new
random numbers, so creating another population first changes the positions of
the following ones. Positions differ for another number of processes or
another tile ownership. With both distribution modes ``"balanced"`` they do
not depend on the number of threads. With the other modes, including the
default tile mode ``"squeezed"``, the counts of tiles or leaves with many
neurons (at least 100 per thread) are drawn in batches per thread, so the
positions change with the number of threads.

.. _spatial_inserting_positions:

Inserting neuron positions in a tile grid
-----------------------------------------

``insert_positions_in_grid`` creates one neuron at each given position, for
example positions taken from data or computed by the script. Every rank passes
the same positions, since each rank decides from them which neurons it holds.
It returns the population handle and the positions that were not placed (the
leftovers):

.. code-block:: python

   ngpu.generate_tile_grid(ngpu.centered_grid_params(4, 2, 4.0), "round_robin")

   xs = [-0.5, 0.25, 0.75, 5.0]
   ys = [0.5, -0.25, 0.75, 5.0]
   neurons, leftovers = ngpu.insert_positions_in_grid("iaf_psc_exp", [xs, ys])
   # neurons.total_length == 3, leftovers == [[5.0], [5.0]]

The positions are given per dimension (``[xs, ys]``, or ``[xs, ys, zs]`` in
3D), the layout that ``get_node_positions`` returns, or a NumPy array of shape
``(dimensions, points)``. With ``point_major=True`` they are given point by
point instead (``[[x0, y0], [x1, y1], ...]``, or an array of shape
``(points, dimensions)``). Without ``point_major``, an input that fits only
point by point (such as five points of two coordinates) raises ``ValueError``,
and so does an input with as many points as dimensions (such as two points in
2D which is ambiguous). The number of coordinates per point must equal the
dimension of the grid. A C-contiguous ``float64`` array of shape
``(dimensions, points)`` reaches the library without a copy. As for generated
neurons, ``num_ports`` sets the receptor ports and ``status_dict`` is applied
to the neurons of the local rank.

A position gets no neuron and is returned as a leftover when it lies in no
tile, lies in a tile that no rank owns, or has a NaN or infinite coordinate.
Leftovers keep the layout and the order of the input, and are the same on every
rank. If no position can be placed, the call raises ``ValueError``. A position
on the border between two tiles counts as inside both, but is placed in exactly
one of them, the same on every rank. Duplicate positions each get their own
neuron.

Within a tile, neurons are numbered leaf by leaf, so their node indexes do not
follow the order of the input positions: ``get_node_positions`` gives the
position of each node. When a tile has several owners, its positions are
divided among them in shares that differ by at most one position.

Inserted positions are not random. The only random draw of an insertion chooses
which owners of a shared tile get one of the remaining positions when they
cannot all get the same number. It depends on the seed, the generator, the
ownership and the order of spatial calls, but not on the number of threads.
An insertion that places at least one position counts as the first random draw
for the settings of the random generators (see :ref:`spatial_rng`), even when
no number is drawn.

.. _spatial_slicing:

Slicing a spatially distributed population
------------------------------------------

``get_node_positions(population, mask_params)`` returns the node indexes and
positions of the neurons of a population that lie inside a mask. The mask is
absolute: it is placed at a fixed position in space, given by the keys
``source_mask_name``, ``source_mask_params``, ``source_mask_origin`` and
``source_mask_offset``. Like every query, it returns only the neurons the local
rank holds; gather the results of all ranks (for example with ``mpi4py``) for
the whole slice.

.. code-block:: python

   indexes, (xs, ys) = ngpu.get_node_positions(
       neurons,
       {
           "source_mask_name": "circular",
           "source_mask_params": [0.5],
           "source_mask_origin": [0.25, 0.0],
       },
   )
   if indexes:  # neurons of the slice held by the local rank
       ngpu.SetStatus(indexes, {"I_e": 100.0})

The mask's anchor is ``source_mask_origin + source_mask_offset``; both are
optional and default to zero, so without them the mask is anchored at the
origin. A neuron exactly on the mask's border counts as inside. Masks do not
wrap around the edges of the grid. The indexes are listed in no particular
order. Only the ``source_mask_*`` keys select neurons: without
``source_mask_name`` (for example with ``mask_params`` ``None`` or empty), all
local neurons of the population are returned, and without a population, those of
all populations. The keys of the connection masks (see
:ref:`spatial_connections`) are checked but have no effect here.
``view_node_positions`` takes the same arguments and returns read-only NumPy
arrays, valid until ``ngpu.free_view_gc()``.

.. _spatial_mask_shapes:

Mask shapes
~~~~~~~~~~~

The same mask shapes and parameters serve for slicing and, in
:ref:`spatial_connections`, for the masks of connections, where a mask moves
with each source neuron instead of staying at a fixed position. Lengths are in
the units of the positions, angles in degrees, turning clockwise. The anchor is
the center of the shape, except for triangular and tetrahedral masks, where it
is a vertex.

.. list-table::
   :header-rows: 1
   :widths: 8 18 30 44

   * - Dim.
     - Name
     - Parameters
     - Shape
   * - 2D
     - ``circular``
     - ``[radius]``
     - Disk of the given radius.
   * - 2D
     - ``elliptical``
     - ``[semi_axis_x, semi_axis_y]`` or ``[semi_axis_x, semi_axis_y,
       angle]``
     - Ellipse with the given semi-axes along x and y, optionally turned by
       ``angle``.
   * - 2D
     - ``annular``
     - ``[inner_radius, outer_radius]``
     - Ring between the two radii (both borders included); an inner radius of
       0 gives a disk.
   * - 2D
     - ``parallelogram``
     - ``[e0x, e0y, e1x, e1y]``
     - Parallelogram with corners ``anchor ± e0 ± e1``: ``e0`` and ``e1`` are
       half the edge vectors. ``[0.5, 0, 0, 0.25]`` is a 1 x 0.5 rectangle.
   * - 2D
     - ``triangular``
     - ``[a0x, a0y, a1x, a1y]``
     - Triangle with vertices ``anchor``, ``anchor + a0`` and
       ``anchor + a1``.
   * - 3D
     - ``spherical``
     - ``[radius]``
     - Ball of the given radius.
   * - 3D
     - ``ellipsoidal``
     - ``[semi_axis_x, semi_axis_y, semi_axis_z]``, optionally followed by
       up to three angles ``alpha``, ``beta``, ``gamma``
     - Ellipsoid with the given semi-axes, optionally turned about z, y and x
       (as the grid angles).
   * - 3D
     - ``spherical_shell``
     - ``[inner_radius, outer_radius]``
     - Shell between the two radii (both borders included); an inner radius
       of 0 gives a ball.
   * - 3D
     - ``parallelepiped``
     - ``[e0x, e0y, e0z, e1x, e1y, e1z, e2x, e2y, e2z]``
     - Parallelepiped with corners ``anchor ± e0 ± e1 ± e2`` (half edge
       vectors).
   * - 3D
     - ``tetrahedral``
     - ``[a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z]``
     - Tetrahedron with vertices ``anchor``, ``anchor + a0``,
       ``anchor + a1`` and ``anchor + a2``.

Radii and semi-axes must be positive (an inner radius may be 0, but must be
smaller than the outer radius), and the edge vectors of parallelograms,
triangles, parallelepipeds and tetrahedra must not be degenerate (collinear or
coplanar). Calls with incorrect parameters raises ``ValueError``, also if the
dimension of the shape does not match the dimension of the grid.
In 3D, for example, a slice of the neurons in a shell around a point:

.. code-block:: python

   ngpu.generate_tile_grid(ngpu.centered_grid_params(8, 3, 1.0), "round_robin")
   neurons = ngpu.generate_nodes_in_grid("iaf_psc_exp", 2000)
   indexes, (xs, ys, zs) = ngpu.get_node_positions(
       neurons,
       {
           "source_mask_name": "spherical_shell",
           "source_mask_params": [0.1, 0.3],
           "source_mask_origin": [0.1, 0.0, 0.0],
       },
   )

.. _spatial_connections:

Connecting spatially distributed neurons
----------------------------------------

``compute_spatial_connections`` connects a source population to a target
population (which may be the same) and creates the connections in the
simulator. Like every spatial call, it is made on every rank with the same
arguments:

.. code-block:: python

   conn_index = ngpu.compute_spatial_connections(
       sources,
       targets,
       {"mask_blueprint_name": "circular", "mask_blueprint_params": [0.3]},
       {
           "rule": "pairwise_bernoulli",
           "p": spatial.gaussian(spatial.distance, mean=0.0, std=0.1),
           "weight": 2.0,
           "delay": 1.0 + 5.0 * spatial.distance,
       },
       {"receptor": 0},
   )

After the populations come the masks (``mask_params``), the connection rule
with its spatial functions (``conn_params``), and optionally the receptor port
and synapse group of the new connections (``synspec_params``). The call
returns an index for reading the connections back.

Drivers, pools and masks
~~~~~~~~~~~~~~~~~~~~~~~~

The neurons of the source population are the drivers: a mask, the mask
blueprint, is placed at every source neuron, and the target neurons inside it
form the pool of candidate partners of that source. The rule then decides which
candidates connect. The blueprint is required and is given by the keys
``mask_blueprint_name`` and ``mask_blueprint_params`` (the shapes of
:ref:`spatial_mask_shapes`), and optionally ``mask_blueprint_offset``: the
mask's anchor is placed at the source position plus this offset, so the mask
moves with each source neuron. A neuron is never connected to itself unless
``allow_autapses`` is set (see below).

The blueprint is placed at the source neuron for every rule, so the candidates
of a target neuron under ``fixed_indegree`` are the sources whose masks contain
the target. NEST instead places the mask at the target for ``fixed_indegree``;
for masks that are symmetric about their anchor the candidates are the same
either way (see :ref:`spatial_limitations`).

Two optional absolute masks, placed at fixed positions like the masks of
:ref:`spatial_slicing`, restrict which neurons take part: the source mask
(keys ``source_mask_name``, ``source_mask_params``, ``source_mask_origin``,
``source_mask_offset``) selects the source neurons that are drivers, and the
target mask (the same keys with ``target_mask_``) selects the target neurons
that can be partners. For example, to connect only the sources in the left
half of a grid of 2 x 2 squares (spanning -1 to 1) to the targets in a disk of
radius 0.3 centered 0.3 to the right of each source:

.. code-block:: python

   mask_params = {
       "mask_blueprint_name": "circular",
       "mask_blueprint_params": [0.3],
       "mask_blueprint_offset": [0.3, 0.0],
       "source_mask_name": "parallelogram",
       "source_mask_params": [0.5, 0.0, 0.0, 1.0],
       "source_mask_origin": [-0.5, 0.0],
   }

Connection rules
~~~~~~~~~~~~~~~~

``conn_params["rule"]`` names one of four rules:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Rule
     - Connections
   * - ``pairwise_bernoulli``
     - Each candidate pair connects with probability ``p`` (values of 1 or
       more always connect, negative or NaN values never). A pair connects at
       most once.
   * - ``pairwise_poisson``
     - Each candidate pair draws a number of connections from a Poisson
       distribution with mean ``p``. Without ``allow_multapses`` the pair
       connects once if the number is positive, that is with probability
       ``1 - exp(-p)``.
   * - ``fixed_outdegree``
     - Each source neuron connects to ``connection_counts`` targets drawn from
       its candidates.
   * - ``fixed_indegree``
     - Each target neuron receives ``connection_counts`` connections from the
       sources whose masks contain it.

For the fixed-degree rules ``p`` is optional: when given, its values weight
the choice of the candidates (candidates with weight 0 are never chosen);
otherwise every candidate is equally likely. A neuron with fewer candidates
than the degree connects to all of them, unless ``allow_multapses`` is set,
in which case candidates are drawn with replacement. With several MPI
processes the degree is drawn per pair of ranks: a neuron gets
``connection_counts`` connections from (or to) the neurons of each rank that
holds candidates, so its total degree can be up to the degree times the number
of ranks.

The other keys of ``conn_params`` are:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Meaning
   * - ``connection_counts``
     - Degree of the fixed-degree rules (required, positive). For the pairwise
       rules an optional cap: each source neuron makes at most this many
       connections with the neurons of each rank (default 0, no cap). Once
       it is reached, the remaining candidates of that source are skipped in
       the order they are visited, not at random.
   * - ``allow_autapses``
     - Allow a neuron to connect to itself (default ``False``).
   * - ``allow_multapses``
     - Allow a pair to connect more than once (default ``False``).
   * - ``edge_wrap``
     - Wrap the grid around its edges (default ``False``), see below.
   * - ``only_neighborhood``
     - Consider only the tiles next to each source tile, and the ranks that
       own them (default ``False``). This saves communication, but connections
       beyond the neighboring tiles are not made: use it only with masks
       that do not reach further.
   * - ``partition_connections``
     - Group the stored connections into partitions in which no source occurs
       twice (default ``False``).

The flags take Python or NumPy booleans. ``allow_autapses`` and
``allow_multapses`` are NEST's names; the same flags can also be given under
their library names ``allow_self_connections`` and ``allow_multiplicity``, but
not both names for the same flag.

Spatial functions for probabilities, weights and delays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``p``, ``weight`` and ``delay`` are numbers or expressions of the module
``nestgpu.spatial``, evaluated for every candidate pair from the displacement
between the two neurons. ``p`` is needed by the pairwise rules; ``weight`` and
``delay`` by every rule. An expression starts from one of these quantities:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Expression
     - Value
   * - ``spatial.distance``
     - Distance between the two neurons.
   * - ``spatial.displacement.x``, ``.y``, ``.z``
     - Signed component of the displacement from source to target.
   * - ``spatial.distance_x``, ``_y``, ``_z``
     - Absolute value of the component (also ``abs(spatial.displacement.x)``).
   * - a number
     - Scalar constant.

The displacement is measured from the mask's anchor: with a
``mask_blueprint_offset``, it is the target position minus the source position
minus the offset. The ``z`` quantities need a 3D grid. The quantity can then be
transformed with arithmetic by numbers (``+``, ``-``, ``*``, ``/``, also
``number / expression``) and with these functions, applied in the order they
are written:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Function
     - Value
   * - ``spatial.exp(x, beta)``
     - ``exp(-x / beta)``
   * - ``spatial.gaussian(x, mean, std)``
     - ``exp(-(x - mean)**2 / (2 * std**2))``, 1 at the mean
   * - ``spatial.min(x, value)``, ``spatial.max(x, value)``
     - Smaller or larger of ``x`` and ``value``
   * - ``spatial.lower_bound(x, threshold, value)``
     - ``value`` where ``x <= threshold``, otherwise ``x``
   * - ``spatial.upper_bound(x, threshold, value)``
     - ``value`` where ``x >= threshold``, otherwise ``x``
   * - ``spatial.inverse(x)``
     - ``1 / x``

An expression holds a single quantity: two expressions cannot be combined
(``spatial.distance * spatial.distance_x`` raises ``TypeError``). For example:

.. code-block:: python

   conn_params = {
       "rule": "pairwise_bernoulli",
       # 0.8 at distance 0, decaying with length scale 0.2
       "p": 0.8 * spatial.exp(spatial.distance, beta=0.2),
       # excitatory to the right, inhibitory to the left
       "weight": 10.0 * spatial.displacement.x,
       # 0.5 ms plus 2 ms per unit of distance, at least 1 ms
       "delay": spatial.max(0.5 + 2.0 * spatial.distance, 1.0),
   }

``nestgpu.spatial.expand_connection_params(conn_params)`` shows the raw keys
an expression stands for (``prob_df_name``, ``prob_ufs_names``, ...,
``weight_*``, ``delay_*``), which can also be given directly instead of
``p``, ``weight`` or ``delay``. The values are stored in single precision and
kept finite; ``lower_bound`` and ``upper_bound`` compare with a small
tolerance, and ``inverse`` of a value close to 0 is infinite.

Delays are in milliseconds and are rounded to steps of the simulation
resolution. SAPI does not check them: the simulator raises ``ValueError``
during the call for a delay below one step (or above the largest delay it can
store), on the ranks that hold such a connection, and the connections created
before the error may remain (see :ref:`spatial_limitations`). Keep delays at or
above the resolution, for example with ``spatial.max(..., 1.0)`` as above.

Edge wrapping
~~~~~~~~~~~~~

With ``"edge_wrap": True`` the grid wraps around its edges with the periods
described in :ref:`spatial_tile_grid`, so targets near the opposite edge of the
grid can be inside a source's mask. A pair is considered once, at the shortest
of its wrapped displacements that lie inside the mask, which is also the
displacement the spatial functions see. The blueprint must fit the period: a
mask that could reach two or more periods away along an axis raises
``ValueError``. Grids of a single triangle or hexagon tile, or of prisms over
one, cannot wrap. The source and target masks are not wrapped.

Synapse parameters and created connections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``synspec_params`` accepts only ``"receptor"`` (the receptor port) and
``"synapse_group"`` (an index or the result of ``ngpu.CreateSynGroup``). They
set the simulator's current synapse specification, which keeps them for later
calls. The connections are created on the GPU during the call, as ordinary NEST
GPU connections, so after ``ngpu.Calibrate()`` (or a simulation) they can be
queried with ``ngpu.GetConnections``. With several MPI processes, a connection
from a neuron of another rank has, as in every NEST GPU MPI simulation, a local
image of that neuron as its source.

Reading connections back
~~~~~~~~~~~~~~~~~~~~~~~~

SAPI keeps the connections of each call, with their weights and delays, until
they are cleared:

.. code-block:: python

   incoming, outgoing = ngpu.get_spatial_connections(conn_index)
   for source_rank, partitions in incoming.items():
       for source_ids, target_ids, weights, delays in partitions:
           ...
   (source_ranks, received), (target_ranks, sent) = ngpu.get_connection_counts(
       conn_index
   )
   ngpu.clear_spatial_connections(conn_index)  # the GPU connections remain

``incoming`` holds the connections whose targets are on the local rank, keyed by
the rank of their sources (connections within the local rank are listed under
its own number), and ``outgoing`` those whose sources are on the local rank and
whose targets are on other ranks, keyed by the target rank. Sources and targets
are the node indexes on their own ranks. ``get_connection_counts`` returns the
number of connections received from each source rank (the local rank included)
and sent to each other rank. ``view_spatial_connections`` and
``view_connection_counts`` return read-only NumPy views instead of lists: the
connection views stay valid until ``clear_spatial_connections``, the count
views until ``ngpu.free_view_gc()``. ``clear_spatial_connections`` frees
SAPI's copy; the index is not reused.

RNG reproducibility of connections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The random draws of the rules come from the generators set as described in
:ref:`spatial_rng`. The connection algorithm itself does not depend on the
number of threads: with the same seed, generator, number of processes, tiles,
tile ownership, splits and order of spatial calls, the same neuron positions
give the same connections. Only the set of connections is reproducible, not
the order in which they are listed. A different number of processes or tile
ownership gives different connections, and with the fixed-degree rules also
different degrees, since they are drawn per pair of ranks.

The neuron positions, however, can depend on the number of threads (see
:ref:`spatial_rng`), and different positions naturally give different
connections. In practice, a network is reproducible for any number of threads
only when its populations are generated with both distribution modes
``"balanced"``, or inserted at given positions: the draws that share the
positions of a tile among several owners use the same balanced distribution and
do not depend on the number of threads either.

.. _spatial_limitations:

Known limitations and differences from NEST
-------------------------------------------

Spatial queries use floating-point arithmetic, which limits their accuracy in a
few geometric cases. SAPI also differs from NEST's spatial module in how grids
are defined and in the spatial functions it offers.

Numerical limitations of spatial queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Positions and lengths are double-precision numbers, so a position is known only
up to a rounding error that grows with its distance ``R`` from the origin (about
``2e-16 * R``). The tests that decide whether a neuron lies in a tile or a mask
count a neuron on the border, or off it only by rounding, as inside. The faster
tests SAPI runs before them are conservative: they accept every neuron the
deciding test accepts, up to the limits below. The remaining limits concern
neurons on or very close to a border:

* **Small tiles far from the origin.** For tiles small compared with their
  distance from the origin, a position on a tile's edge or corner is decided by
  rounding. Inside the grid the position is still placed in exactly one of
  the neighboring tiles, but which one can depend on rounding. A position
  exactly on a vertex of the grid's outer boundary, which has no neighbor to
  fall to, is placed too: each tile allows for the rounding of its own
  corners, which grows with its distance from the origin (tested up to
  ``1e5`` tile sizes from the origin and for tiles with an aspect ratio up to
  ``1e4``). Tile sides below about ``2e-8`` (about ``3e-8`` for a rectangle or
  triangle given by a single length) are rejected as zero with ``ValueError``,
  as are masks smaller than about ``2e-8``, and tiles just above that size are
  handled only coarsely.
* **Thin masks.** Parallelogram, triangle, parallelepiped and tetrahedron masks
  whose edge vectors are parallel (or coplanar) up to rounding, that is with
  the sine of their angle below about ``3.5e-15``, are rejected as flat.
  Thinner masks above that limit are valid. The rounding band around each side
  or face is at most about ``7e-15`` (2D) or ``3e-14`` (3D) times the sum of
  the mask's longest edge and its distance from the origin, whatever the
  mask's aspect ratio, and a few times that at the corners of triangles and
  tetrahedra: a mask not much thicker than that band can count neurons next to
  a long side as inside. Where edges meet at a small angle (slivers), the
  band beyond the faces they span grows with one over the sine of that angle,
  and a spike-like tetrahedron, whose three edges leave the anchor corner in
  nearly the same direction, has a wide band beyond its far face. The faster
  tests that run first, which skip whole tiles or leaves (groups of neurons)
  at once, widen their reach by each mask's widest band, so they keep every
  neuron the deciding test accepts (tested for needles up to an aspect ratio
  of ``1e6`` and slivers down to a sine of ``1e-8``). For slivers and spikes
  they then skip fewer tiles, which costs time but does not change the
  connections.
* **Small masks in big tiles.** A mask can be much smaller than the tiles: the
  inside tests are relative to the mask's size. Far from the origin, however,
  the rounding of positions exceeds that relative accuracy, so the masks of a
  mask blueprint (the mask placed at each source neuron) allow for the
  rounding of every position in the grid: neurons exactly on the border are
  kept far from the origin (tested from 50 to 10000 mask sizes for polygonal
  and polyhedral masks and from 10 to 100000 for circles, annuli, ellipses
  and their 3D counterparts, with and without ``edge_wrap``). In exchange,
  with ``G`` the largest distance of a neuron from the origin, neurons within
  about ``1.4e-14 * G`` (2D) or ``6e-14 * G`` (3D) of a side or face of a
  polygonal or polyhedral mask count as inside, and within about
  ``4e-15 * G`` of the border of a circle, sphere or shell; for an ellipse or
  ellipsoid this is multiplied by the ratio of its longest to its shortest
  semi-axis. Circles, annuli, ellipses and their 3D counterparts used as
  source or target masks allow for the rounding of their own position:
  neurons exactly on their border, the inner border of an annulus or shell
  included, are kept wherever they are placed, also for thin turned ellipses
  and ellipsoids (tested to an axis ratio of 100000), and neurons within about
  ``2e-15 * (r + d)`` of the border count as inside, with ``r`` the radius (the
  longest semi-axis of an ellipse or ellipsoid) and ``d`` the distance of the
  center from the origin (times the axis ratio for an ellipse or ellipsoid).
* **Edge wrapping far from the origin.** With ``edge_wrap``, the test that
  checks whether a mask fits the period allows for the rounding of coordinates
  only while the grid lies within about ``2**22`` (about four million) periods
  of the origin, a period being the grid's size along the wrapped axis.
  Beyond that, a mask that reaches just past the tested images could be
  accepted, and a pair whose closest image lies farther away would be missed.
  This limit is not reached in practice: a mask must fit within about one
  period (two for centered circles and balls), so such a grid places every
  mask millions of its own sizes away from the origin, far beyond the limits
  of the items above. Grids up to ``1e5`` periods from the origin showed no
  error.

These limits rarely matter. For most of them the remedy is the same: keep
the grid centered on the origin (as ``centered_grid_params`` does) and choose
units in which masks, tiles and coordinates are of similar magnitude; thin 3D
masks need to be made thicker instead.

Other limitations
~~~~~~~~~~~~~~~~~

* **One grid per instance.** A process can define only one tile grid, and SAPI
  offers no way to reset it: a second ``generate_tile_grid`` raises
  ``ValueError``. Another grid needs a new Python instance.
* **Collective calls are not checked.** Every rank must make the same spatial
  calls with the same arguments, including the same positions for
  ``insert_positions_in_grid``; SAPI does not verify this.
* **Fixed degrees per rank pair.** With several MPI processes,
  ``fixed_indegree`` and ``fixed_outdegree`` draw the degree for each pair of
  ranks, so a neuron's total degree can exceed ``connection_counts``.
* **Delays are not checked by SAPI.** Delays must be at least the simulation
  resolution. SAPI computes them from the spatial functions without checking
  them; only the NEST GPU kernel checks them, when it creates the connections
  of each rank. A delay below the resolution therefore raises ``ValueError``
  only on the ranks that hold such a connection; the other ranks notice only
  at their next collective call, so treat it as a fatal error of the run. Keep
  delays at or above the resolution, for example with
  ``spatial.max(..., resolution)``.
* **Edge wrapping reaches one period.** With ``edge_wrap``, only the images of
  the grid shifted by one period in each direction are considered, and each
  pair uses its closest image. A mask that reaches further than that raises
  ``ValueError``, as does ``edge_wrap`` on a grid of a single triangle or
  hexagon (see :ref:`spatial_connections`).

Differences from NEST
~~~~~~~~~~~~~~~~~~~~~

SAPI follows the concepts of NEST's
:ref:`spatially structured networks <nest:spatial_networks>`, with these
differences:

* **A grid is a grid of tiles, not of neurons.** In NEST, a grid-based layer
  places one neuron at each point of a regular grid, and a free layer places
  neurons at given or random positions. SAPI has no fixed grid of neurons: its
  grid is a grid of tiles that divides space and the work among the MPI
  processes, and neurons are placed inside the tiles at random or given
  positions, as in NEST's free layers. Neurons have no grid row or column
  indices.
* **Fewer position distributions.** NEST can draw free positions from uniform,
  normal, exponential or lognormal distributions. SAPI draws them uniformly
  within the tiles (with the counts per tile set by the distribution modes);
  other distributions can be drawn by the script and inserted with
  ``insert_positions_in_grid``.
* **Layer properties.** NEST attaches positions, extent, center and
  ``edge_wrap`` to the layer's node collection. In SAPI the extent and center
  follow from the tile grid, ``edge_wrap`` is chosen per connection call, and
  spatial populations are ``SpatialNodeSeq`` handles.
* **Masks.** NEST's circular and spherical masks correspond to SAPI's. NEST's
  rectangular and box masks correspond to parallelogram and parallelepiped
  masks, given by half edge vectors around the anchor instead of corners; a
  rotated rectangle or box is given by rotated edge vectors instead of an angle.
  SAPI's annular and spherical shell masks count a neuron exactly at the inner
  radius as inside (the hole excludes only neurons closer than that); NEST's
  doughnut excludes neurons on its inner circle. SAPI's elliptical and
  ellipsoidal masks take semi-axes and angles in degrees that turn clockwise,
  while NEST's ``azimuth_angle`` turns from the x axis toward the y axis; check
  the axis lengths when porting a NEST ellipse. Triangular, tetrahedral and
  spherical shell masks have no counterpart in NEST, and NEST's grid masks and
  custom masks have none in SAPI.
* **Where the mask is placed.** The mask is always placed at the source neuron
  and selects among the targets. In NEST it is placed at the driver, which is
  the target for ``fixed_indegree`` (and for ``pairwise_bernoulli`` with
  ``use_on_source=True``). For masks that are symmetric about their anchor the
  candidates are the same either way.
* **Displacement from the anchor.** With a ``mask_blueprint_offset``, the
  spatial functions see the displacement measured from the mask's anchor (the
  target position minus the source position minus the offset). NEST defines
  the displacement as the vector from the driver to the pool neuron, and its
  anchor sets the center of the mask relative to the driver.
* **Fewer spatial parameters and functions.** An expression of
  ``nestgpu.spatial`` holds a single quantity (a distance or one displacement
  component) transformed by arithmetic and the functions of
  :ref:`spatial_connections`. There are no positions of the source or target
  (NEST's ``nest.spatial.source_pos`` and ``target_pos``), no combinations of
  two quantities, no ``gaussian2D``, ``gabor`` or ``gamma`` distributions, no
  random parameters and no conditionals beyond the bounds and ``min``/``max``.
  Degrees are fixed numbers, not parameters.
* **Autapses and multapses are off by default.** ``allow_autapses`` and
  ``allow_multapses`` default to ``False``, while NEST permits both by
  default.
* **Queries and plots.** ``get_node_positions`` stands in for NEST's
  ``GetPosition`` and, with a mask, for ``SelectNodesByMask``;
  ``get_spatial_connections`` returns the connections with their weights and
  delays. Both return only what the local rank holds. There are no
  counterparts of ``Displacement``, ``Distance``, ``FindNearestElement``,
  ``FindCenterElement``, the ``Dump`` functions or NEST's plotting functions;
  ``get_grid_collections`` plots the tiles.
