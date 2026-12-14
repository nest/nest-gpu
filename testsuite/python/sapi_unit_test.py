"""
Unit test of the spatial Python API (nestgpu.spatial_api) through the live
library: every spatial call succeeds and the user input reaches the library,
checked by reading it back (round trips). Each run builds one grid (the
library holds one per process), chosen by --dims and --shape; the scenario of
each shape also varies the tile ownership, splits, distribution modes, random
generator and tile subset. Run it with mpirun -np 1 and 2 for every shape and
dimension.

The Python-only argument checks, the converters and the functor expressions
are tested by test_ctypes_converters.py and test_spatial.py, and the
geometry and connection rules by the C++ tests; this test does not repeat
them. sapi_gpu_test.py compares the connections on the GPU with SAPI's.
"""

import collections
import logging
import math
import sys
import typing
from argparse import ArgumentParser
from traceback import format_exc

import numpy as np
from mpi4py import MPI

import nestgpu
from nestgpu import spatial

LOG = logging.getLogger(__name__)

parser = ArgumentParser()
parser.add_argument("--dims", type=int, choices=(2, 3), default=2)
parser.add_argument(
    "--shape",
    choices=("rectangle", "triangle", "hexagon"),
    default="rectangle",
    help="tile shape of the grid (3D: box, triangular or hexagonal prism)",
)
parser.add_argument("--rng_seed", type=int, default=12345)
parser.add_argument("--verbosity", type=int, default=20)
args = parser.parse_args()

# Nodes per process for a single process run, scaled by the number of processes
NODES_PER_PROCESS = 40
# Nodes per process of the population that compares the connection key formats
EQUIVALENCE_NODES_PER_PROCESS = 60
# Total area (2D) or volume (3D) of every grid: the unit square or cube
EXTENT = 1.0
OUTSIDE = 10.0  # A coordinate outside every grid
TILE_TYPES = {
    2: {"rectangle": "rectangle", "triangle": "triangle", "hexagon": "hexagon"},
    3: {
        "rectangle": "box",
        "triangle": "triangular_prism",
        "hexagon": "hexagonal_prism",
    },
}
VERTICES_PER_TILE = {
    "rectangle": 4,
    "triangle": 3,
    "hexagon": 6,
    "box": 8,
    "triangular_prism": 6,
    "hexagonal_prism": 12,
}
ANGLES = {2: (37.5,), 3: (30.0, -10.0, 20.0)}
# A model whose receptor port count is free: its port parameters (E_rev) hold
# one value per port, which shows the num_ports the library got
MODEL = "aeif_cond_beta_multisynapse"
NUM_PORTS = 3


def scenario(shape: str, num_processes: int) -> dict:
    """The grid and population arguments of a run. Each shape takes another
    tile ownership, split setting, set of distribution modes (by name or
    number), random generator and tile subset, so that every kind of input
    reaches the library in some run.

    - rectangle: one tile per rank ("Unique", any case), one split, all tiles.
    - triangle: round robin over 4 tiles per rank, splits from the expected
      node count, the even tiles only (with 2 ranks rank 1 holds no nodes).
    - hexagon: explicit tile lists, unsorted and with duplicates, and two
      unowned tiles; the population takes the owned tiles.
    """
    if shape == "rectangle":
        num_tiles = num_processes
        return dict(
            num_tiles=num_tiles,
            ownership="Unique",
            owned=[[rank] for rank in range(num_processes)],
            splits=dict(num_splits=1),
            tiles=None,
            grid_mode="balanced",
            tile_mode="squeezed",
            rng_type="pcg",
            num_threads=2,
        )
    if shape == "triangle":
        num_tiles = 4 * num_processes
        return dict(
            num_tiles=num_tiles,
            ownership="round_robin",
            owned=[
                list(range(rank, num_tiles, num_processes))
                for rank in range(num_processes)
            ],
            splits=dict(expected_total_nodes=1000, expected_nodes_per_leaf=10),
            tiles=set(range(0, num_tiles, 2)),
            grid_mode=2,  # balanced, by number
            tile_mode="balanced",
            rng_type="mersenne_twister",
            num_threads=3,
        )
    num_tiles = 2 * num_processes + 2
    owned = [[2 * rank, 2 * rank + 1] for rank in range(num_processes)]
    return dict(
        num_tiles=num_tiles,
        # Unsorted lists with a duplicate: the library gets them sorted, once
        ownership=[[t1, t0, t0] for t0, t1 in owned],
        owned=owned,
        splits={},
        tiles={tile for tiles in owned for tile in tiles},
        grid_mode="squeezed",
        tile_mode=1,  # squeezed, by number
        rng_type="pcg",
        num_threads=1,
    )


def update_verbosity():
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(logging.Formatter("%(levelname)s:\n%(message)s"))
    logging.basicConfig(level=args.verbosity, handlers=(stdout,))


def expect_value_error(
    call: typing.Callable, *call_args, match: str = "", **call_kwargs
) -> str:
    """Call and require a ValueError whose message contains match"""
    try:
        call(*call_args, **call_kwargs)
    except ValueError as e:
        assert match in str(e), str(e)
        return str(e)
    raise AssertionError(f"{call.__name__}{call_args} raised no ValueError")


def as_lists(data: typing.Any) -> typing.Any:
    """data with every NumPy array, tuple and list as nested lists, so views
    and copies compare equal"""
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, dict):
        return {key: as_lists(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [as_lists(value) for value in data]
    return data


def read_only_arrays(data: typing.Any) -> typing.Iterator[np.ndarray]:
    if isinstance(data, np.ndarray):
        yield data
    elif isinstance(data, dict):
        for value in data.values():
            yield from read_only_arrays(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from read_only_arrays(value)


def check_runtime_settings(config: dict) -> None:
    """The rank and process count are MPI's; the thread count, seed and
    generator set before any random draw read back as set"""
    assert nestgpu.get_rank() == MPI.COMM_WORLD.Get_rank()
    assert nestgpu.get_num_processes() == MPI.COMM_WORLD.Get_size()
    for num_threads in (4, config["num_threads"]):
        nestgpu.set_num_threads(num_threads)
        assert nestgpu.get_num_threads() == num_threads
    for seed in (args.rng_seed + 1, args.rng_seed):
        nestgpu.set_rng_seed(seed)
        assert nestgpu.get_rng_seed() == seed
    for rng_type in [
        *nestgpu.get_parameter_names()["random_generators"],
        config["rng_type"],
    ]:
        nestgpu.set_rng_type(rng_type)
        assert nestgpu.get_rng_type() == rng_type


def check_settings_locked(config: dict) -> None:
    """Once random numbers were drawn, the library refuses new settings with
    its message, and the old ones stay"""
    expect_value_error(nestgpu.set_rng_seed, args.rng_seed + 1)
    expect_value_error(nestgpu.set_rng_type, "pcg")
    expect_value_error(nestgpu.set_num_threads, config["num_threads"] + 1)
    assert nestgpu.get_rng_seed() == args.rng_seed
    assert nestgpu.get_rng_type() == config["rng_type"]
    assert nestgpu.get_num_threads() == config["num_threads"]
    assert nestgpu.GetErrorCode() == 0


def tile_measure(tile: typing.List[typing.List[float]], dims: int) -> float:
    """The area (2D) or volume (3D) of a tile, from its vertices in perimeter
    order (2D), or a prism's bottom face then its top face, each in perimeter
    order (3D): the face's vector area (shoelace), times the edge from the
    bottom to the top face along it in 3D"""
    face = np.array(tile[: len(tile) // 2] if dims == 3 else tile)
    if dims == 2:
        x, y = face[:, 0], face[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    vector_area = 0.5 * np.cross(face, np.roll(face, -1, axis=0)).sum(axis=0)
    return abs(np.dot(vector_area, np.array(tile[len(tile) // 2]) - face[0]))


def gather_tiles() -> typing.Dict[int, typing.List[typing.List[float]]]:
    """The vertices of every owned tile, gathered from all ranks"""
    tile_indexes, tile_vertices, _ = nestgpu.get_grid_vertices()
    tiles = {}
    for part in MPI.COMM_WORLD.allgather(dict(zip(tile_indexes, tile_vertices))):
        tiles.update(part)
    return tiles


def faces_volume(tile: typing.List[typing.List[float]]) -> float:
    """The volume a 3D tile's faces (tile_faces) enclose, by the divergence
    theorem; the outward face vector areas must also sum to zero"""
    vertices = np.array(tile)
    total_area, volume = np.zeros(3), 0.0
    for face in nestgpu.tile_faces(3, len(tile)):
        points = vertices[face]
        area = 0.5 * np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
        total_area += area
        volume += np.dot(points.mean(axis=0), area) / 3
    assert np.allclose(total_area, 0.0, atol=1e-9), total_area
    return volume


def check_grid_collections(dims: int) -> None:
    """get_grid_collections returns the zero-copy views of view_grid_vertices
    with one polygon per tile and per leaf (2D) or one per face of each (3D),
    styled as asked; the collections own their vertices, so they outlive
    free_view_gc"""
    try:
        import matplotlib.figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        LOG.warning("no Matplotlib: grid collections not checked")
        return
    grid, tiles, leaves = nestgpu.get_grid_collections(
        {"facecolor": "red"}, {"edgecolor": "black"}
    )
    copies = nestgpu.get_grid_vertices()
    assert as_lists(grid) == as_lists(copies)
    assert not any(array.flags.writeable for array in grid)
    if dims == 3:
        # 3D collections have paths once drawn (off screen)
        figure = matplotlib.figure.Figure()
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(projection="3d")
        for collection in (tiles, leaves):
            axes.add_collection3d(collection)
        figure.canvas.draw()
    # No collection points into the views, which end with free_view_gc
    for collection in (tiles, leaves):
        for path in collection.get_paths():
            assert not any(np.shares_memory(path.vertices, view) for view in grid[1:])
    nestgpu.free_view_gc()
    tile_indexes, tile_vertices, leaf_vertices = copies
    num_tiles = len(tile_indexes)
    num_leaves = num_tiles * len(leaf_vertices[0]) if num_tiles else 0
    faces = lambda vertices: 1 if dims == 2 else vertices // 2 + 2
    if num_tiles:
        num_vertices = len(tile_vertices[0])
        num_leaf_vertices = len(leaf_vertices[0][0])
        assert len(tiles.get_paths()) == num_tiles * faces(num_vertices)
        assert len(leaves.get_paths()) == num_leaves * faces(num_leaf_vertices)
    else:
        assert not tiles.get_paths() and not leaves.get_paths()
    if dims == 2:
        for t, path in enumerate(tiles.get_paths()):
            points = tile_vertices[t]
            assert path.vertices[: len(points)].tolist() == points, t
    if num_tiles:
        assert tuple(tiles.get_facecolor()[0]) == (1.0, 0.0, 0.0, 1.0)
        assert tuple(leaves.get_edgecolor()[0]) == (0.0, 0.0, 0.0, 1.0)


def check_grid(config: dict, dims: int) -> typing.Dict[int, list]:
    """centered_grid_params and the ownership, splits and angles reach the
    library: each rank sees the tiles it owns, each built tile has the shape's
    vertex count and its share of the extent, the edges are turned, and the
    leaves follow the split setting. Returns the gathered tile vertices."""
    tile_type = TILE_TYPES[dims][args.shape]
    num_tiles = config["num_tiles"]
    params = nestgpu.centered_grid_params(
        num_tiles, dims, EXTENT, ANGLES[dims], tile_type
    )
    assert params["tile_type"] == tile_type
    nestgpu.generate_tile_grid(params, config["ownership"], **config["splits"])

    tile_indexes, tile_vertices, leaf_vertices = nestgpu.get_grid_vertices()
    assert tile_indexes == config["owned"][nestgpu.get_rank()], tile_indexes
    leaves = [len(tile_leaves) for tile_leaves in leaf_vertices]
    if "num_splits" in config["splits"]:
        # Every split halves each axis
        expected = 2 ** (dims * config["splits"]["num_splits"])
        assert all(count == expected for count in leaves), leaves
    elif config["splits"]:
        # Computed from the expected node counts: equal tiles, equal splits
        assert len(set(leaves)) <= 1 and all(1 < count for count in leaves), leaves
    else:
        assert all(count == 1 for count in leaves), leaves

    tiles = gather_tiles()
    owned = {tile for tiles_of_rank in config["owned"] for tile in tiles_of_rank}
    assert set(tiles) == owned, sorted(tiles)
    size = EXTENT / num_tiles
    for index, vertices in tiles.items():
        assert len(vertices) == VERTICES_PER_TILE[tile_type], (index, len(vertices))
        assert math.isclose(tile_measure(vertices, dims), size, rel_tol=1e-9), index
        if dims == 3:
            # tile_faces closes the prism with outward faces
            assert math.isclose(faces_volume(vertices), size, rel_tol=1e-9), index
        else:
            assert nestgpu.tile_faces(2, len(vertices)) == [list(range(len(vertices)))]
        # The angles turned every edge off the axes
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            edge = np.subtract(b, a)
            assert 2 <= np.count_nonzero(np.abs(edge) > 1e-9 * size), (index, edge)
    if len(tiles) == num_tiles:
        # The library centered the grid: the mean of the equal tiles' vertices
        # is the mean of their centroids
        mean = np.mean([v for vertices in tiles.values() for v in vertices], axis=0)
        assert np.all(np.abs(mean) <= 1e-9), mean

    view = nestgpu.view_grid_vertices()
    assert as_lists(view) == as_lists(nestgpu.get_grid_vertices())
    if tile_indexes and all(count == 1 for count in leaves):
        # Unsplit: every tile is its own leaf, viewed without a second copy
        _, tile_view, leaf_view = view
        assert np.shares_memory(tile_view, leaf_view)
        assert np.array_equal(leaf_view[:, 0], tile_view)
    nestgpu.free_view_gc()
    check_grid_collections(dims)
    return tiles


def tile_bounds(tiles: typing.Dict[int, list], indexes) -> np.ndarray:
    """The bounding box (low, high per dimension) of some tiles"""
    vertices = np.array([v for index in indexes for v in tiles[index]])
    return np.array([vertices.min(axis=0), vertices.max(axis=0)])


def check_population(
    sp_ns, config: dict, num_nodes: int, tiles: typing.Dict[int, list], dims: int
) -> None:
    """The node count, port count, tile subset, distribution modes and status
    reach the library: the distributed sequences are the same on every rank,
    sum to the node count, use only the requested tiles of each rank, spread
    the nodes evenly in the balanced grid mode (equal tiles) and match the
    local part of the handle; the local nodes have the status and port count
    and lie in the local tiles"""
    rank = nestgpu.get_rank()
    sequences = nestgpu.get_distributed_node_sequences(sp_ns)
    assert all(other == sequences for other in MPI.COMM_WORLD.allgather(sequences))
    assert sp_ns.total_length == num_nodes
    counts = [count for by_tile in sequences.values() for _, count in by_tile.values()]
    assert sum(counts) == num_nodes, sequences
    modes = nestgpu.get_parameter_names()["distribution_modes"]
    if config["grid_mode"] in ("balanced", modes.index("balanced")):
        # Equal tiles get equal shares
        assert max(counts) - min(counts) <= 1, counts
    requested = config["tiles"]
    for owner, by_tile in sequences.items():
        allowed = set(config["owned"][owner])
        if requested is not None:
            allowed &= requested
        assert set(by_tile) <= allowed, (owner, sorted(by_tile))
    if requested is not None:
        used = {tile for by_tile in sequences.values() for tile in by_tile}
        assert used == requested, sorted(used)

    local = sequences.get(rank, {})
    if not local:
        assert sp_ns.local_index is None and sp_ns.local_length is None
        assert nestgpu.get_node_positions(sp_ns) == ([], [[]] * dims)
        return
    assert sp_ns.local_index == min(first for first, _ in local.values())
    assert sp_ns.local_length == sum(count for _, count in local.values())
    check_status(sp_ns, 5.0)

    indexes, coordinates = nestgpu.get_node_positions(sp_ns)
    assert sorted(indexes) == list(
        range(sp_ns.local_index, sp_ns.local_index + sp_ns.local_length)
    )
    assert len(coordinates) == dims
    low, high = tile_bounds(tiles, local)
    margin = 1e-9 * EXTENT
    for d in range(dims):
        assert all(low[d] - margin <= x <= high[d] + margin for x in coordinates[d])


def check_status(sp_ns, i_e: float) -> None:
    """The local nodes have the status and the port count they were created
    with"""
    nodes = nestgpu.NodeSeq(sp_ns.local_index, sp_ns.local_length)
    assert set(nestgpu.GetStatus(nodes, "I_e")) == {i_e}
    assert all(len(ports) == NUM_PORTS for ports in nestgpu.GetStatus(nodes, "E_rev"))


def check_mask_slice(sp_ns, ball_name: str, radius: float, dims: int) -> None:
    """A source mask given to get_node_positions slices the local nodes
    within it: none outside, none robustly inside missing"""
    eps = 1e-9
    indexes, coordinates = nestgpu.get_node_positions(sp_ns)
    if not indexes:
        return
    center = [coordinates[d][0] for d in range(dims)]
    sliced, sliced_coordinates = nestgpu.get_node_positions(
        sp_ns,
        {
            "source_mask_name": ball_name,
            "source_mask_origin": tuple(center),
            "source_mask_params": (radius,),
        },
    )
    assert indexes[0] in sliced and set(sliced) <= set(indexes)
    for n in range(len(sliced)):
        distance2 = sum(
            (sliced_coordinates[d][n] - center[d]) ** 2 for d in range(dims)
        )
        assert distance2 <= radius * radius * (1 + eps), distance2
    sliced_set = set(sliced)
    for n, index in enumerate(indexes):
        distance2 = sum((coordinates[d][n] - center[d]) ** 2 for d in range(dims))
        if distance2 < radius * radius * (1 - eps):
            assert index in sliced_set, index


def inserted_points(sp_ins) -> list:
    """The positions of a population's nodes on every rank, point by point"""
    _, coordinates = nestgpu.get_node_positions(sp_ins)
    return [
        point for part in MPI.COMM_WORLD.allgather(coordinates) for point in zip(*part)
    ]


def check_insertion(tiles: typing.Dict[int, list], dims: int) -> None:
    """Positions all outside the grid are rejected; the center of tile 0 is
    inserted with the status and port count and read back by the rank that
    owns it, and a point outside the grid comes back as the only leftover,
    the same on every rank, in the layout of the input: point by point, per
    dimension, and from a NumPy array per dimension. The same positions given
    per dimension place the same node. An input without points and a square
    one (as many points as dimensions) without point_major are rejected, and
    so are positions of another dimension."""
    outside = [OUTSIDE] * dims
    expect_value_error(
        nestgpu.insert_positions_in_grid, MODEL, [outside], point_major=True
    )
    center = np.mean(tiles[0], axis=0).tolist()
    sp_ins, leftovers = nestgpu.insert_positions_in_grid(
        MODEL, [center, outside], NUM_PORTS, {"I_e": 7.0}, point_major=True
    )
    assert sp_ins.total_length == 1, sp_ins.total_length
    assert leftovers == [outside], leftovers
    assert all(part == leftovers for part in MPI.COMM_WORLD.allgather(leftovers))
    points = inserted_points(sp_ins)
    assert len(points) == 1 and np.allclose(points[0], center, atol=1e-12), points
    if sp_ins.local_index is not None:
        check_status(sp_ins, 7.0)

    # The same two positions per dimension
    per_dimension = [[c, o] for c, o in zip(center, outside)]
    sp_again, leftovers = nestgpu.insert_positions_in_grid(
        MODEL, per_dimension, NUM_PORTS, point_major=False
    )
    assert sp_again.total_length == 1 and leftovers == [[o] for o in outside]
    assert inserted_points(sp_again) == points

    # A NumPy array per dimension, of three insertable points and one outside
    array = np.array([center, center, center, outside]).T
    sp_array, leftovers = nestgpu.insert_positions_in_grid(MODEL, array, NUM_PORTS)
    assert sp_array.total_length == 3 and leftovers == [[o] for o in outside]

    # Rows without points are rejected before the library spends a population
    expect_value_error(
        nestgpu.insert_positions_in_grid, MODEL, [[]] * dims, match="empty"
    )
    # Ambiguous without the keyword; another dimension is the library's error
    expect_value_error(
        nestgpu.insert_positions_in_grid, MODEL, [center] * dims, match="point_major"
    )
    expect_value_error(
        nestgpu.insert_positions_in_grid,
        MODEL,
        [[0.0] * (5 - dims)],
        point_major=True,
    )


# Per dimension: a ball (for slices and the raw-key check) and one mask per
# connection call, each with another rule and flags. The masks stay within
# half the unit period for edge wrap.
CONNECTION_MASKS = {
    2: {
        "ball": ("circular", 0.2),
        "bernoulli": {
            "mask_blueprint_name": "circular",
            "mask_blueprint_params": (0.2,),
        },
        "poisson": {
            "mask_blueprint_name": "elliptical",
            "mask_blueprint_params": (0.25, 0.1, 30.0),
        },
        "indegree": {
            "mask_blueprint_name": "parallelogram",
            "mask_blueprint_params": (0.15, 0.0, 0.05, 0.1),
            "mask_blueprint_offset": (0.05, 0.0),
        },
        "outdegree": {
            "mask_blueprint_name": "annular",
            "mask_blueprint_params": (0.05, 0.2),
        },
        "source_target": (
            ("triangular", (0.6, 0.0, 0.0, 0.6)),
            ("circular", (0.3,)),
        ),
    },
    3: {
        "ball": ("spherical", 0.25),
        "bernoulli": {
            "mask_blueprint_name": "spherical",
            "mask_blueprint_params": (0.25,),
        },
        "poisson": {
            "mask_blueprint_name": "ellipsoidal",
            "mask_blueprint_params": (0.3, 0.2, 0.15),
        },
        "indegree": {
            "mask_blueprint_name": "parallelepiped",
            "mask_blueprint_params": (0.15, 0, 0, 0, 0.15, 0, 0, 0.05, 0.15),
            "mask_blueprint_offset": (0.05, 0.0, 0.0),
        },
        "outdegree": {
            "mask_blueprint_name": "spherical_shell",
            "mask_blueprint_params": (0.05, 0.3),
        },
        "source_target": (
            ("tetrahedral", (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0)),
            ("spherical", (0.45,)),
        ),
    },
}

COMMON = {
    "edge_wrap": True,
    "only_neighborhood": False,
    "allow_self_connections": False,
    "allow_multiplicity": False,
    "partition_connections": True,
}


def connection_calls(dims: int, tiles: typing.Dict[int, list]) -> typing.List[dict]:
    """One call per rule, each with its own mask, constant weight and flags.
    The last one adds a source and a target mask around the center of tile 0
    to its blueprint."""
    masks = CONNECTION_MASKS[dims]
    center = np.mean(tiles[0], axis=0)
    # The triangle and tetrahedron extend from their anchor vertex along the
    # positive axes: anchor them so that they contain the center
    anchor = tuple((center - 0.2).tolist())
    center = tuple(center.tolist())
    (source_name, source_params), (target_name, target_params) = masks["source_target"]
    return [
        dict(
            name="bernoulli",
            mask=masks["bernoulli"],
            conn=dict(
                COMMON,
                rule="pairwise_bernoulli",
                p=0.5,
                weight=1.0,
                delay=spatial.distance + 1,
                partition_connections=False,
            ),
        ),
        dict(
            name="poisson",
            mask=masks["poisson"],
            conn=dict(
                COMMON,
                rule="pairwise_poisson",
                p=0.3,
                weight=2.0,
                delay=2.0,
                allow_multiplicity=True,
            ),
        ),
        dict(
            name="indegree",
            mask=masks["indegree"],
            conn=dict(
                COMMON,
                rule="fixed_indegree",
                connection_counts=3,
                weight=3.0,
                delay=3.0,
                allow_multiplicity=True,
                allow_self_connections=True,
            ),
        ),
        dict(
            name="outdegree",
            mask=masks["outdegree"],
            conn=dict(
                COMMON,
                rule="fixed_outdegree",
                connection_counts=2,
                weight=4.0,
                delay=4.0,
                allow_multiplicity=True,
                edge_wrap=False,
                only_neighborhood=True,
            ),
        ),
        dict(
            name="source_target",
            mask={
                **masks["bernoulli"],
                "source_mask_name": source_name,
                "source_mask_origin": anchor,
                "source_mask_params": source_params,
                "target_mask_name": target_name,
                "target_mask_origin": center,
                "target_mask_params": target_params,
            },
            conn=dict(COMMON, rule="pairwise_bernoulli", p=1, weight=5.0, delay=5.0),
        ),
    ]


def flatten(direction: dict) -> typing.List[tuple]:
    """(rank, source, target, weight, delay) of every connection of one
    direction of get_spatial_connections"""
    return [
        (rank, *connection)
        for rank, partitions in direction.items()
        for sources, targets, weights, delays in partitions
        for connection in zip(sources, targets, weights, delays)
    ]


def check_connection_call(call: dict, conn_index: int, sp_ns, dims: int) -> int:
    """The flags, weight, delay, rule and connection count of one call reach
    the library; returns the number of connections of the local rank"""
    conn = call["conn"]
    rank = nestgpu.get_rank()
    incoming, outgoing = nestgpu.get_spatial_connections(conn_index)
    received, sent = flatten(incoming), flatten(outgoing)
    for _, source, target, weight, delay in received + sent:
        assert weight == conn["weight"], (call["name"], weight)
        if isinstance(conn["delay"], float):
            assert delay == conn["delay"], (call["name"], delay)
        else:
            # distance + 1, the distance within the mask
            assert 1 <= delay <= 1 + CONNECTION_MASKS[dims]["ball"][1] + 1e-6, delay
    if not conn["allow_self_connections"]:
        # Node indexes are per rank: only the local rank's own pairs can be self
        # connections
        for source_rank, source, target, _, _ in received:
            assert source_rank != rank or source != target, (call["name"], source)
    if not conn["partition_connections"]:
        for direction in (incoming, outgoing):
            assert all(len(parts) <= 1 for parts in direction.values()), call["name"]

    # The counts agree with the connections, on both sides of each rank pair
    (in_ranks, in_counts), (out_ranks, out_counts) = nestgpu.get_connection_counts(
        conn_index
    )
    by_rank = collections.Counter(r for r, *_ in received)
    assert dict(zip(in_ranks, in_counts)) == {r: by_rank[r] for r in in_ranks}
    assert sum(in_counts) == len(received), call["name"]
    by_rank = collections.Counter(r for r, *_ in sent)
    assert dict(zip(out_ranks, out_counts)) == {r: by_rank[r] for r in out_ranks}
    sent_to = MPI.COMM_WORLD.allgather(dict(zip(out_ranks, out_counts)))
    for source_rank, count in zip(in_ranks, in_counts):
        if source_rank != rank:
            assert sent_to[source_rank].get(rank) == count, (call["name"], source_rank)

    # Fixed degrees: K per driver and partner rank (with multiplicity every
    # driver with a candidate gets all K)
    degree = conn.get("connection_counts", 0)
    if conn["rule"] == "fixed_indegree":
        per_target = collections.Counter((r, t) for r, _, t, _, _ in received)
        assert set(per_target.values()) <= {degree}, per_target
    if conn["rule"] == "fixed_outdegree":
        # Outgoing holds the other ranks, incoming the local rank's own
        per_source = collections.Counter((r, s) for r, s, _, _, _ in sent)
        per_source.update((rank, s) for r, s, _, _, _ in received if r == rank)
        assert set(per_source.values()) <= {degree}, per_source

    if "source_mask_name" in call["mask"]:
        # Sources and targets lie in the nodes the masks slice
        mask = call["mask"]
        sliced = {}
        for role in ("source", "target"):
            local, _ = nestgpu.get_node_positions(
                sp_ns,
                {
                    "source_mask_name": mask[f"{role}_mask_name"],
                    "source_mask_origin": mask[f"{role}_mask_origin"],
                    "source_mask_params": mask[f"{role}_mask_params"],
                },
            )
            sliced[role] = {i for part in MPI.COMM_WORLD.allgather(local) for i in part}
        for _, source, target, _, _ in received + sent:
            assert source in sliced["source"] and target in sliced["target"]
    return len(received)


def check_connections(
    sp_ns, dims: int, tiles: typing.Dict[int, list]
) -> typing.List[int]:
    """Every rule, with a mask shape, offset, source and target masks and
    flags per call, reaches the library; returns the connection indexes"""
    indexes = []
    for call in connection_calls(dims, tiles):
        conn_index = nestgpu.compute_spatial_connections(
            sp_ns, sp_ns, call["mask"], call["conn"]
        )
        assert conn_index not in indexes, conn_index
        indexes.append(conn_index)
        local = check_connection_call(call, conn_index, sp_ns, dims)
        # The checks must not pass without checking anything
        assert 0 < MPI.COMM_WORLD.allreduce(local), f"no {call['name']} connections"
    return indexes


def connection_multiset(conn_index: int) -> typing.List[typing.List[tuple]]:
    """The connections of conn_index that involve the local rank, independent of
    their order: per direction (incoming, outgoing), the sorted (rank, source,
    target, weight, delay) tuples"""
    return [
        sorted(flatten(direction))
        for direction in nestgpu.get_spatial_connections(conn_index)
    ]


def check_raw_key_equivalence(eq_ns, ball_name: str, ball_radius: float) -> None:
    """Connections given by spatial expressions equal those given by the
    equivalent raw keys, so both reach the library alike. Both calls use
    p = 1, so no random draw decides a pair."""
    mask_params = {
        "mask_blueprint_name": ball_name,
        "mask_blueprint_params": (ball_radius,),
    }
    common = dict(COMMON, rule="pairwise_bernoulli")
    expression_index = nestgpu.compute_spatial_connections(
        eq_ns,
        eq_ns,
        mask_params,
        dict(
            common,
            p=1,
            weight=spatial.exp(spatial.distance, beta=0.5) * 3 + 1,
            delay=1 + 2 * spatial.distance_x,
        ),
    )
    raw_index = nestgpu.compute_spatial_connections(
        eq_ns,
        eq_ns,
        mask_params,
        dict(
            common,
            prob_df_name="constant",
            prob_df_params=[1],
            weight_df_name="distance",
            weight_df_params=[],
            weight_ufs_names=["exponential", "factor", "offset"],
            weight_ufs_params=[[0.5], [3], [1]],
            delay_df_name="distance_x",
            delay_df_params=[],
            delay_ufs_names=["factor", "offset"],
            delay_ufs_params=[[2], [1]],
        ),
    )
    expression_connections = connection_multiset(expression_index)
    assert expression_connections == connection_multiset(raw_index)
    local_count = sum(len(direction) for direction in expression_connections)
    assert 0 < MPI.COMM_WORLD.allreduce(local_count), "no connections to compare"


def check_conn_param_aliases(eq_ns, ball_name: str) -> None:
    """NEST's names allow_autapses and allow_multapses reach the library as
    allow_self_connections and allow_multiplicity, without changing the
    caller's dictionary, and a flag given under both names raises. A mask
    smaller than any node distance leaves each source only itself, so a fixed
    out-degree of 2 needs both flags and connects every node to itself twice
    (once with allow_autapses alone), with no random draw deciding a
    connection."""
    mask_params = {"mask_blueprint_name": ball_name, "mask_blueprint_params": (1e-6,)}
    common = {
        name: value
        for name, value in COMMON.items()
        if name not in ("allow_self_connections", "allow_multiplicity")
    }
    common.update(rule="fixed_outdegree", connection_counts=2, weight=1.0, delay=1.0)
    nest_names = dict(common, allow_autapses=True, allow_multapses=True)
    nest_names_copy = dict(nest_names)
    alias_index = nestgpu.compute_spatial_connections(
        eq_ns, eq_ns, mask_params, nest_names
    )
    assert nest_names == nest_names_copy, nest_names
    library_index = nestgpu.compute_spatial_connections(
        eq_ns,
        eq_ns,
        mask_params,
        dict(common, allow_self_connections=True, allow_multiplicity=True),
    )
    alias_connections = connection_multiset(alias_index)
    assert alias_connections == connection_multiset(library_index)
    incoming, outgoing = alias_connections
    rank = nestgpu.get_rank()
    assert not outgoing, outgoing
    pair_counts = collections.Counter(
        (conn_rank, source, target) for conn_rank, source, target, _, _ in incoming
    )
    assert all(
        conn_rank == rank and source == target and count == 2
        for (conn_rank, source, target), count in pair_counts.items()
    ), pair_counts
    local_nodes = eq_ns.local_length or 0
    assert len(pair_counts) == local_nodes, (len(pair_counts), local_nodes)
    assert 0 < MPI.COMM_WORLD.allreduce(local_nodes), "no nodes to connect"
    # allow_autapses alone: each node is its own single candidate, connected once
    autapses_only = connection_multiset(
        nestgpu.compute_spatial_connections(
            eq_ns, eq_ns, mask_params, dict(common, allow_autapses=True)
        )
    )[0]
    assert sorted(set(incoming)) == autapses_only, autapses_only
    for alias, name in (
        ("allow_autapses", "allow_self_connections"),
        ("allow_multapses", "allow_multiplicity"),
    ):
        expect_value_error(
            nestgpu.compute_spatial_connections,
            eq_ns,
            eq_ns,
            mask_params,
            dict(common, **{alias: True, name: True}),
            match="not both",
        )


def check_views(sp_ns, conn_index: int) -> None:
    """Each view_* call returns the data of its get_* call as read-only
    arrays, which stay valid across later get_* calls until free_view_gc"""
    views = {
        "nodes": nestgpu.view_node_positions(sp_ns),
        "grid": nestgpu.view_grid_vertices(),
        "connections": nestgpu.view_spatial_connections(conn_index),
        "counts": nestgpu.view_connection_counts(conn_index),
    }
    expected = {
        "nodes": nestgpu.get_node_positions(sp_ns),
        "grid": nestgpu.get_grid_vertices(),
        "connections": nestgpu.get_spatial_connections(conn_index),
        "counts": nestgpu.get_connection_counts(conn_index),
    }
    for name, view in views.items():
        assert as_lists(view) == as_lists(expected[name]), name
        for array in read_only_arrays(view):
            assert not array.flags.writeable, name
    # View data builds up until freed, which invalidates every view at once
    nestgpu.free_view_gc()
    nestgpu.free_gc()


def check_errors(sp_ns, ball_name: str) -> None:
    """A library error raises ValueError with the library's message, and
    leaves no error state behind for the next call"""
    invalid_mask = {
        "source_mask_name": ball_name,
        "source_mask_origin": (0.0,) * args.dims,
        "source_mask_params": (-1.0,),
    }
    expected = nestgpu.get_node_positions(sp_ns)
    for call in (nestgpu.get_node_positions, nestgpu.view_node_positions):
        # The library's message, e.g. "Invalid circular mask param"
        expect_value_error(call, sp_ns, invalid_mask, match="mask param")
        assert nestgpu.GetErrorCode() == 0, call.__name__
        assert nestgpu.get_node_positions(sp_ns) == expected, call.__name__
        assert as_lists(nestgpu.view_node_positions(sp_ns)) == as_lists(expected)
    nestgpu.free_view_gc()


def check_lifecycle(conn_indexes: typing.List[int], config: dict) -> None:
    """Clearing empties the connections of its index only (the index stays
    taken), an unknown index raises the library's error, and the timers hold
    one value per thread"""
    cleared, kept = conn_indexes[0], conn_indexes[1]
    expected = nestgpu.get_spatial_connections(kept)
    nestgpu.clear_spatial_connections(cleared)
    assert nestgpu.get_spatial_connections(cleared) == ({}, {})
    (_, in_counts), (_, out_counts) = nestgpu.get_connection_counts(cleared)
    assert sum(in_counts) == sum(out_counts) == 0
    nestgpu.clear_spatial_connections(cleared)
    assert nestgpu.get_spatial_connections(kept) == expected
    unknown = max(conn_indexes) + 100
    for call in (
        nestgpu.get_spatial_connections,
        nestgpu.get_connection_counts,
        nestgpu.clear_spatial_connections,
    ):
        expect_value_error(call, unknown)

    timers = nestgpu.get_timer_data()
    assert timers, "no timers recorded"
    for name, value in timers.items():
        if isinstance(value, list):
            assert len(value) == config["num_threads"], (name, value)
        assert np.all(np.asarray(value) >= 0), (name, value)


def main() -> None:
    nestgpu.SetBoolParam("check_node_maps", True)
    dims = args.dims
    num_processes = nestgpu.HostNum()
    config = scenario(args.shape, num_processes)
    rank = nestgpu.HostId()
    ball_name, ball_radius = CONNECTION_MASKS[dims]["ball"]

    LOG.info("RANK %i: runtime settings", rank)
    check_runtime_settings(config)

    LOG.info("RANK %i: %iD %s grid", rank, dims, args.shape)
    tiles = check_grid(config, dims)

    # Node density grows with the number of processes, so that each rank keeps
    # a high chance of having local connections
    num_nodes = NODES_PER_PROCESS * num_processes * num_processes
    LOG.info("RANK %i: generating %i nodes", rank, num_nodes)
    population = dict(
        tiles=config["tiles"],
        grid_distribution_mode=config["grid_mode"],
        tile_distribution_mode=config["tile_mode"],
    )
    sp_ns = nestgpu.generate_nodes_in_grid(
        MODEL, num_nodes, NUM_PORTS, {"I_e": 5.0}, **population
    )
    check_population(sp_ns, config, num_nodes, tiles, dims)
    check_mask_slice(sp_ns, ball_name, ball_radius, dims)
    check_settings_locked(config)
    check_insertion(tiles, dims)

    LOG.info("RANK %i: computing spatial connections", rank)
    conn_indexes = check_connections(sp_ns, dims, tiles)
    eq_ns = nestgpu.generate_nodes_in_grid(
        MODEL, EQUIVALENCE_NODES_PER_PROCESS * num_processes, **population
    )
    check_raw_key_equivalence(eq_ns, ball_name, ball_radius)
    check_conn_param_aliases(eq_ns, ball_name)

    LOG.info("RANK %i: checking views, errors and clearing", rank)
    check_views(sp_ns, conn_indexes[0])
    check_errors(sp_ns, ball_name)
    check_lifecycle(conn_indexes, config)


if __name__ == "__main__":
    update_verbosity()
    try:
        nestgpu.ConnectMpiInit()
        main()
        nestgpu.MpiFinalize()
    except Exception:
        LOG.critical(format_exc())
        MPI.COMM_WORLD.Abort(1)
