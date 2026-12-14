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
the grid off center.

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
``tile_distribution_mode``, uniformly within each leaf. The modes are given by
name or by index:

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

``insert_positions_in_grid`` creates one neuron at each given position.

.. _spatial_slicing:

Slicing a spatially distributed population
------------------------------------------

A mask placed at a fixed position selects the neurons of a population that lie
inside it.

.. _spatial_connections:

Connecting spatially distributed neurons
----------------------------------------

``compute_spatial_connections`` connects two spatial populations: a mask
placed at every source neuron selects its candidate partners, and a connection
rule with spatial functions for the probability, weight and delay decides the
connections.

.. _spatial_limitations:

Known limitations and differences from NEST
-------------------------------------------

Spatial queries use floating-point arithmetic, which limits their accuracy in a
few geometric cases. SAPI also differs from NEST's spatial module in how grids
are defined and in the spatial functions it offers.
