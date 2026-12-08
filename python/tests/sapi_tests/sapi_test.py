import json
import logging
import sys
import typing
from argparse import ArgumentParser
from functools import reduce
from traceback import format_exc

LOG = logging.getLogger(__name__)

# Nodes per process for a single process run, scaled by the number of processes
NODES_PER_PROCESS = 40
# Nodes per process of the population that compares the connection key formats
EQUIVALENCE_NODES_PER_PROCESS = 60

import numpy as np
from mpi4py import MPI

import nestgpu
from nestgpu import spatial

parser = ArgumentParser()
parser.add_argument(
    "--centered",
    nargs="?",
    const="rectangle",
    choices=("rectangle", "triangle", "hexagon"),
    help="check a grid from centered_grid_params instead (one grid per run) of "
    "this tile shape (default rectangle); 3D runs use its prism or box",
)
parser.add_argument("--dims", type=int, choices=(2, 3), default=2)
parser.add_argument("--rng_seed", type=int, default=12345)
parser.add_argument("--verbosity", type=int, default=20)
args = parser.parse_args()


# Per dimension: the grid (one tile shared by all ranks), a ball mask and a
# shell mask disjoint from it (the GPU check tells the two connection sets
# apart by their weight). A unit cube is sparser per node than a unit square,
# so the 3D masks are larger; both stay within half the period for edge wrap.
GEOMETRY = {
    2: {
        "grid": {
            "grid_origin": (0, 0),
            "grid_dimensions": (1, 1),
            "tile_type": "rectangle",
            "tile_side_lengths": (1,),
            # Real-valued angle (degrees), passed as a ctypes double
            "tile_angular_offsets": (37.5,),
        },
        "vertices_per_tile": 4,
        "ball": ("circular", 0.1),
        "shell": ("annular", 0.12, 0.2),
    },
    3: {
        "grid": {
            "grid_origin": (0, 0, 0),
            "grid_dimensions": (1, 1, 1),
            "tile_type": "box",
            "tile_side_lengths": (1,),
            "tile_angular_offsets": (37.5, -10, 20),
        },
        "vertices_per_tile": 8,
        "ball": ("spherical", 0.25),
        "shell": ("spherical_shell", 0.3, 0.45),
    },
}


def update_verbosity():
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(logging.Formatter("%(levelname)s:\n%(message)s"))
    logging.basicConfig(level=args.verbosity, handlers=(stdout,))


def check_grid_vertices(dims: int, vertices_per_tile: int) -> typing.List[float]:
    """The grid view has the grid's dimension and tile shape; returns the
    center of the (single) tile, the mean of its vertices."""
    tile_indexes, tile_vertices, leaf_vertices = nestgpu.get_grid_vertices()
    # The tile is shared, so every rank owns it
    assert tile_indexes == [0], tile_indexes
    vertices = tile_vertices[0]
    assert len(vertices) == vertices_per_tile, len(vertices)
    assert all(len(v) == dims for v in vertices)
    assert leaf_vertices[0] and all(
        len(v) == dims for leaf in leaf_vertices[0] for v in leaf
    )
    return [sum(v[d] for v in vertices) / len(vertices) for d in range(dims)]


def tile_bounds(dims: int) -> typing.List[typing.Tuple[float, float]]:
    _, tile_vertices, _ = nestgpu.get_grid_vertices()
    return [
        (min(v[d] for v in tile_vertices[0]), max(v[d] for v in tile_vertices[0]))
        for d in range(dims)
    ]


def check_node_positions(
    sp_ns, dims: int, center: typing.List[float], ball_name: str, radius: float
) -> None:
    """Local node positions have the grid's dimension and lie within the
    tile's bounds; a ball source mask slices the ones within its radius."""
    eps = 1e-9
    bounds = tile_bounds(dims)
    indexes, coords = nestgpu.get_node_positions(sp_ns)
    if not indexes:
        return
    assert len(coords) == dims, len(coords)
    for d, (low, high) in enumerate(bounds):
        assert all(low - eps <= x <= high + eps for x in coords[d])

    sliced, sliced_coords = nestgpu.get_node_positions(
        sp_ns,
        {
            "source_mask_name": ball_name,
            "source_mask_origin": tuple(center),
            "source_mask_params": (radius,),
        },
    )
    assert set(sliced) <= set(indexes)
    for n in range(len(sliced)):
        distance2 = sum((sliced_coords[d][n] - center[d]) ** 2 for d in range(dims))
        assert distance2 <= radius * radius * (1 + eps), distance2
    # And no node robustly inside the ball is missing from the slice
    sliced_set = set(sliced)
    for n, index in enumerate(indexes):
        distance2 = sum((coords[d][n] - center[d]) ** 2 for d in range(dims))
        if distance2 < radius * radius * (1 - eps):
            assert index in sliced_set, index


def check_insertion(dims: int, center: typing.List[float]) -> None:
    """Positions all outside the grid are rejected (and leave the next
    insertion unaffected); the tile center is inserted and a point far outside
    the grid comes back as the only leftover; positions of another dimension
    are rejected."""
    outside = [10.0] * dims
    try:
        nestgpu.insert_positions_in_grid("iaf_psc_exp", [outside])
    except ValueError:
        pass
    else:
        raise AssertionError("an insertion outside the grid was accepted")
    sp_ins, leftovers = nestgpu.insert_positions_in_grid(
        "iaf_psc_exp", [list(center), outside]
    )
    assert sp_ins.total_length == 1, sp_ins.total_length
    assert leftovers == [outside], leftovers
    try:
        nestgpu.insert_positions_in_grid("iaf_psc_exp", [[0.5] * (5 - dims)])
    except ValueError:
        pass
    else:
        raise AssertionError("positions of another dimension were accepted")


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


def check_errors(sp_ns, center: typing.List[float], ball_name: str) -> None:
    """A library error raises ValueError with the library's message, and
    leaves no error state behind for the next call"""
    invalid_mask = {
        "source_mask_name": ball_name,
        "source_mask_origin": tuple(center),
        "source_mask_params": (-1.0,),
    }
    expected = nestgpu.get_node_positions(sp_ns)
    for call in (nestgpu.get_node_positions, nestgpu.view_node_positions):
        try:
            call(sp_ns, invalid_mask)
        except ValueError as e:
            # The library's message, e.g. "Invalid circular mask param"
            assert "mask param" in str(e), str(e)
        else:
            raise AssertionError(f"{call.__name__} accepted a negative radius")
        assert nestgpu.GetErrorCode() == 0, call.__name__
        assert nestgpu.get_node_positions(sp_ns) == expected, call.__name__
        assert as_lists(nestgpu.view_node_positions(sp_ns)) == as_lists(expected)
    nestgpu.free_view_gc()


def connection_multiset(conn_index: int) -> typing.List[typing.List[tuple]]:
    """The connections of conn_index that involve the local rank, independent of
    their order: per direction (incoming, outgoing), the sorted (rank, source,
    target, weight, delay) tuples"""
    return [
        sorted(
            (rank, *connection)
            for rank, blocks in direction.items()
            for sources, targets, weights, delays in blocks
            for connection in zip(sources, targets, weights, delays)
        )
        for direction in nestgpu.get_spatial_connections(conn_index)
    ]


def check_raw_key_equivalence(
    ball_name: str, ball_radius: float, num_processes: int
) -> None:
    """Connections given by spatial expressions equal those given by the
    equivalent raw keys. A separate population is connected twice with p = 1,
    so no random draw decides a pair, and the GPU check of the main population
    does not see these connections."""
    eq_ns = nestgpu.generate_nodes_in_grid(
        "iaf_psc_exp",
        EQUIVALENCE_NODES_PER_PROCESS * num_processes,
        grid_distribution_mode="balanced",
    )
    mask_params = {
        "mask_blueprint_name": ball_name,
        "mask_blueprint_params": (ball_radius,),
    }
    common = {
        "edge_wrap": True,
        "only_neighborhood": False,
        "allow_self_connections": False,
        "allow_multiplicity": False,
        "partition_connections": True,
        "rule": "pairwise_bernoulli",
    }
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
    # The comparison must not pass without comparing anything
    local_count = sum(len(direction) for direction in expression_connections)
    assert 0 < MPI.COMM_WORLD.allreduce(local_count), "no connections to compare"


# The tile type and vertex count per tile of each --centered shape and
# dimension
CENTERED_TILES = {
    ("rectangle", 2): ("rectangle", 4),
    ("rectangle", 3): ("box", 8),
    ("triangle", 2): ("triangle", 3),
    ("triangle", 3): ("triangular_prism", 6),
    ("hexagon", 2): ("hexagon", 6),
    ("hexagon", 3): ("hexagonal_prism", 12),
}


def tile_size_from_vertices(tile: typing.List[typing.List[float]], dims: int) -> float:
    """The area (2D) or volume (3D) of a tile the library built, measured from
    its vertices, so it checks the grid itself, independently of how the side
    lengths are read (test_ctypes_converters.py checks the lengths' formulas).
    The vertices are in perimeter order (2D), or a prism's bottom face then
    its top face, each in perimeter order (3D): the face's vector area
    (shoelace), times the edge from the bottom to the top face along it in
    3D"""
    face = np.array(tile[: len(tile) // 2] if dims == 3 else tile)
    if dims == 2:
        x, y = face[:, 0], face[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    vector_area = 0.5 * np.cross(face, np.roll(face, -1, axis=0)).sum(axis=0)
    return abs(np.dot(vector_area, np.array(tile[len(tile) // 2]) - face[0]))


def centered_main() -> None:
    """A grid from centered_grid_params of the --centered shape: every tile,
    rotated, around the origin, with the tiles covering the requested extent"""
    nestgpu.SetBoolParam("check_node_maps", True)
    num_processes = nestgpu.HostNum()
    dims = args.dims
    tile_type, vertices_per_tile = CENTERED_TILES[(args.centered, dims)]
    # Even counts, which every shape takes
    num_tiles = (6 if dims == 2 else 12) * num_processes
    angles = (37.5,) if dims == 2 else (30.0, -10.0, 20.0)
    extent = 2.0
    params = nestgpu.centered_grid_params(num_tiles, dims, extent, angles, tile_type)
    assert reduce(lambda x, y: x * y, params["grid_dimensions"], 1) == num_tiles
    nestgpu.generate_tile_grid(params, rank_tile_ownership="shared")

    tile_indexes, tile_vertices, _ = nestgpu.get_grid_vertices()
    assert sorted(tile_indexes) == list(range(num_tiles)), tile_indexes
    assert all(len(t) == vertices_per_tile for t in tile_vertices)
    vertices = [v for tile in tile_vertices for v in tile]
    # Equal tiles with as many vertices each: the mean of all vertices is the
    # mean of the tile centroids
    tolerance = 1e-9 * extent ** (1 / dims)
    for d in range(dims):
        mean = sum(v[d] for v in vertices) / len(vertices)
        assert abs(mean) <= tolerance, (tile_type, d, mean)
    # The tiles cover the extent
    total = sum(tile_size_from_vertices(tile, dims) for tile in tile_vertices)
    assert abs(total - extent) <= 1e-9 * extent, (tile_type, total, extent)
    if tile_type in ("rectangle", "box"):
        # And fill its square or cube: the corners are the vertices farthest
        # from the origin, at half its diagonal
        radius = 0.5 * extent ** (1 / dims) * dims**0.5
        farthest = max(sum(x * x for x in v) ** 0.5 for v in vertices)
        assert abs(farthest - radius) <= 1e-9 * radius, (farthest, radius)

    view = nestgpu.view_grid_vertices()
    assert as_lists(view) == as_lists(nestgpu.get_grid_vertices())
    nestgpu.free_view_gc()


def main() -> None:
    nestgpu.set_rng_seed(args.rng_seed)
    nestgpu.SetBoolParam("check_node_maps", True)

    local_rank = nestgpu.HostId()
    num_processes = nestgpu.HostNum()
    # Node density grows with the number of processes, so that each rank keeps
    # a high chance of having local connections
    total_nodes = NODES_PER_PROCESS * num_processes * num_processes

    dims = args.dims
    geometry = GEOMETRY[dims]
    ball_name, ball_radius = geometry["ball"]
    shell_name, r_in, r_out = geometry["shell"]
    names = nestgpu.get_parameter_names()["mask_shapes"]
    assert ball_name in names and shell_name in names

    LOG.info("RANK %i: %iD tile grid", local_rank, dims)
    nestgpu.generate_tile_grid(geometry["grid"], rank_tile_ownership="shared")
    center = check_grid_vertices(dims, geometry["vertices_per_tile"])

    LOG.info("RANK %i: generating %i nodes in grid", local_rank, total_nodes)
    sp_ns = nestgpu.generate_nodes_in_grid(
        "iaf_psc_exp", total_nodes, grid_distribution_mode="balanced"
    )
    check_node_positions(sp_ns, dims, center, ball_name, ball_radius)
    check_insertion(dims, center)

    LOG.info("RANK %i: computing spatial connections", local_rank)
    conn_index = nestgpu.compute_spatial_connections(
        sp_ns,
        sp_ns,
        {
            "mask_blueprint_name": ball_name,
            "mask_blueprint_params": (ball_radius,),
        },
        {
            "edge_wrap": True,
            "only_neighborhood": False,
            "allow_self_connections": False,
            "allow_multiplicity": False,
            "partition_connections": True,
            "rule": "pairwise_bernoulli",
            "p": 0.2,
            "weight": 42,
            "delay": spatial.distance + 42,
        },
    )

    # Shell mask: closed shell r_in <= distance <= r_out, disjoint from the ball
    # mask above so that the GPU check below can tell the two sets apart by
    # their weight. The delay is the distance (no offset).
    LOG.info("RANK %i: computing %s spatial connections", local_rank, shell_name)
    ring_index = nestgpu.compute_spatial_connections(
        sp_ns,
        sp_ns,
        {
            "mask_blueprint_name": shell_name,
            "mask_blueprint_params": (r_in, r_out),
        },
        {
            "edge_wrap": True,
            "only_neighborhood": False,
            "allow_self_connections": False,
            "allow_multiplicity": False,
            "partition_connections": True,
            "rule": "pairwise_bernoulli",
            "p": 0.2,
            "weight": 43,
            "delay": spatial.distance,
        },
    )

    LOG.info("RANK %i: checking the raw connection keys", local_rank)
    check_raw_key_equivalence(ball_name, ball_radius, num_processes)

    LOG.info("RANK %i: checking views and errors", local_rank)
    check_views(sp_ns, conn_index)
    check_errors(sp_ns, center, ball_name)

    LOG.info("RANK %i: calibrating network", local_rank)
    nestgpu.Calibrate()

    LOG.info("RANK %i: checking local connections", local_rank)
    if sp_ns.local_index is not None and sp_ns.local_length is not None:
        local_conns = []
        for index in (conn_index, ring_index):
            incoming_conns, _ = nestgpu.get_spatial_connections(index)
            # Ranks without local connections have no entry
            local_conns.extend(incoming_conns.get(local_rank, []))
        # Every shell connection (weight 43) lies within the closed shell and
        # every ball connection (weight 42, delay offset by 42) within the
        # ball; the delay is the (wrapped) distance
        eps = 1e-5
        ring_conns = 0
        for _, _, weights, delays in local_conns:
            for weight, delay in zip(weights, delays):
                if weight == 43:
                    ring_conns += 1
                    assert r_in - eps <= delay <= r_out + eps, delay
                else:
                    assert weight == 42, weight
                    assert -eps <= delay - 42 <= ball_radius + eps, delay
        # The ring check must not pass without checking anything
        assert not local_conns or 0 < ring_conns, f"no {shell_name} connections"
        print(json.dumps(local_conns, indent=4))
        total_cons = 0
        spatial_conn_map = {}
        for sources, targets, weights, delays in local_conns:
            total_cons += len(sources)
            for i, source in enumerate(sources):
                target = targets[i]
                if source in spatial_conn_map:
                    assert target not in spatial_conn_map[source]
                    spatial_conn_map[source][target] = (weights[i], delays[i])
                else:
                    spatial_conn_map[source] = {target: (weights[i], delays[i])}

        if total_cons == 0:
            # Nothing to compare, and the GPU may hold no connections to retrieve
            LOG.warning("RANK %i: no local connections, skipping check", local_rank)
            return

        ns = nestgpu.NodeSeq(sp_ns.local_index, sp_ns.local_length)
        conn_list = nestgpu.GetConnections(ns, ns)
        conn_status = nestgpu.GetConnectionStatus(conn_list)
        print(json.dumps(conn_status, indent=4))

        gpu_conn_map = {}
        for conn_d in conn_status:
            source = conn_d["source"]
            target = conn_d["target"]
            weight = conn_d["weight"]
            delay = conn_d["delay"]
            if source in gpu_conn_map:
                source_map = gpu_conn_map[source]
                assert target not in source_map
                source_map[target] = (weight, delay)
            else:
                source_map = gpu_conn_map[source] = {}
                source_map[target] = (weight, delay)

        assert len(spatial_conn_map) == len(gpu_conn_map), (
            f"sapi: {len(spatial_conn_map)}, gpu: {len(gpu_conn_map)}"
        )

        for source, target_map in gpu_conn_map.items():
            assert source in spatial_conn_map
            sp_target_map = spatial_conn_map[source]
            assert len(target_map) == len(sp_target_map)
            for target, (weight, delay) in target_map.items():
                assert target in sp_target_map
                sp_weight, sp_delay = sp_target_map[target]
                computed_sp_delay = float(
                    int(np.round(np.float32(sp_delay) / np.float32(0.1)))
                    * np.float32(0.1)
                )  # Conversion to mimic delay discretization in kernel
                assert weight == sp_weight and np.isclose(delay, computed_sp_delay)


if __name__ == "__main__":
    update_verbosity()
    try:
        nestgpu.ConnectMpiInit()
        if args.centered:
            centered_main()
        else:
            main()
        nestgpu.MpiFinalize()
    except Exception:
        LOG.critical(format_exc())
        MPI.COMM_WORLD.Abort(1)
