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
  neither a number nor a spatial expression) raises ``TypeError``. ``ngpu.get_parameter_names()`` lists the valid names of
  tile shapes, mask shapes, connection rules, distribution modes, spatial
  functions and random number generators.

.. _spatial_tile_grid:

Defining a tile grid
--------------------

The tile grid divides space into tiles of one shape, and assigns each tile to
one or more MPI processes. Neurons are placed only inside tiles.

.. _spatial_distributing_nodes:

Spatially distributing neurons in a tile grid
---------------------------------------------

``generate_nodes_in_grid`` creates a population of neurons at random positions
in the grid, divided among the tiles and the processes that own them.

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
