"""
Behavioral test of spatial connections: the connections that
compute_spatial_connections created on the GPU, read back with
GetConnections and GetConnectionStatus, equal SAPI's copies in CPU memory
(get_spatial_connections). Each connection call has its own synapse group, so
the GPU connections of each call are told apart, and the calls cover every
rule, several masks, constant and expression weights and delays, both
receptor ports and synapse groups given as numbers and as SynGroup objects.
Run it with mpirun -np 1 and 2, in 2D and with --dims 3.

With several ranks, a connection from another rank's node has a local image
node as its source on the GPU, whose index differs from the remote one, and
the library exposes no map between the two. Those connections are compared
without their source (target, weight, delay, port), and then grouped by
source on each side: the groups must be equal as a collection, so no
connection may move to another source. A consistent renaming of whole
sources (each image node standing for another remote node with all of its
connections) would still pass. The local connections are compared with
their source.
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
parser.add_argument("--rng_seed", type=int, default=12345)
parser.add_argument("--verbosity", type=int, default=20)
args = parser.parse_args()

# Nodes per process for a single process run, scaled by the number of processes
NODES_PER_PROCESS = 40
ANGLES = {2: (37.5,), 3: (30.0, -10.0, 20.0)}

# Per dimension, the masks of the calls; within half the unit period for
# edge wrap. Parallelogram and parallelepiped parameters are half-edges, the
# triangle's and tetrahedron's the edge vectors from the anchor vertex.
MASKS = {
    2: {
        "ball": ("circular", (0.2,)),
        "ellipse": ("elliptical", (0.25, 0.1, 30.0)),
        "box": ("parallelogram", (0.15, 0.0, 0.05, 0.1)),
        "shell": ("annular", (0.05, 0.2)),
        "simplex": ("triangular", (0.3, 0.0, 0.0, 0.3)),
    },
    3: {
        "ball": ("spherical", (0.25,)),
        "ellipse": ("ellipsoidal", (0.3, 0.2, 0.15)),
        "box": ("parallelepiped", (0.15, 0, 0, 0, 0.15, 0, 0, 0.05, 0.15)),
        "shell": ("spherical_shell", (0.05, 0.3)),
        "simplex": ("tetrahedral", (0.6, 0, 0, 0, 0.6, 0, 0, 0, 0.6)),
    },
}

COMMON = {
    "edge_wrap": True,
    "only_neighborhood": False,
    "allow_self_connections": False,
    "allow_multiplicity": False,
    "partition_connections": True,
}


def connection_calls(dims: int) -> typing.List[dict]:
    """One call per rule and mask, each with its own weight and delay
    (constant or a spatial expression), receptor port and flags. Delays stay
    at or above the time resolution (0.1 ms), the GPU's minimum."""
    distance = spatial.distance
    return [
        dict(
            name="bernoulli_ball",
            mask="ball",
            conn=dict(
                COMMON, rule="pairwise_bernoulli", p=0.5, weight=1.5, delay=distance + 1
            ),
            receptor=0,
        ),
        dict(
            name="poisson_ellipse",
            mask="ellipse",
            conn=dict(
                COMMON,
                rule="pairwise_poisson",
                p=0.4,
                weight=spatial.exp(distance, beta=-2) * 2,
                delay=2.0,
                allow_multiplicity=True,
            ),
            receptor=1,
        ),
        dict(
            name="indegree_box",
            mask="box",
            conn=dict(
                COMMON,
                rule="fixed_indegree",
                connection_counts=3,
                weight=-1.0,
                delay=0.5 + 4 * spatial.distance_x,
                allow_multiplicity=True,
                allow_self_connections=True,
            ),
            receptor=1,
        ),
        dict(
            name="outdegree_shell",
            mask="shell",
            conn=dict(
                COMMON,
                rule="fixed_outdegree",
                connection_counts=2,
                weight=distance * 10,
                delay=3.0,
                edge_wrap=False,
            ),
            receptor=0,
        ),
        dict(
            name="bernoulli_simplex",
            mask="simplex",
            conn=dict(
                COMMON,
                rule="pairwise_bernoulli",
                p=1,
                weight=0.25,
                delay=0.3,
                allow_self_connections=True,
                partition_connections=False,
            ),
            receptor=1,
        ),
    ]


def update_verbosity():
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(logging.Formatter("%(levelname)s:\n%(message)s"))
    logging.basicConfig(level=args.verbosity, handlers=(stdout,))


def delay_steps(delay: float, resolution: float) -> int:
    """The delay in time steps as the GPU stores it: (int)round(float delay /
    time resolution) in single precision, C's round going half away from
    zero"""
    return int(math.floor(np.float32(delay) / np.float32(resolution) + 0.5))


Remote = typing.Dict[typing.Hashable, collections.Counter]


def sapi_connections(
    conn_index: int, receptor: int, resolution: float
) -> typing.Tuple[collections.Counter, Remote]:
    """SAPI's connections to the local rank's nodes: those within the local
    rank keyed by (source, target, weight, delay steps, port), those from
    other ranks by (target, weight, delay steps, port) per (rank, source).
    The weight is in single precision, as on the GPU."""
    local, remote = collections.Counter(), collections.defaultdict(collections.Counter)
    incoming, _ = nestgpu.get_spatial_connections(conn_index)
    rank = nestgpu.get_rank()
    for source_rank, partitions in incoming.items():
        for sources, targets, weights, delays in partitions:
            for source, target, weight, delay in zip(sources, targets, weights, delays):
                key = (
                    target,
                    np.float32(weight),
                    delay_steps(delay, resolution),
                    receptor,
                )
                if source_rank == rank:
                    local[(source, *key)] += 1
                else:
                    remote[(source_rank, source)][key] += 1
    return local, remote


def gpu_connections(
    nodes: nestgpu.NodeSeq, syn_group: int, resolution: float
) -> typing.Tuple[collections.Counter, Remote]:
    """The GPU's connections of a synapse group to the local nodes, keyed as
    in sapi_connections: a source outside the local nodes is the image of a
    node of another rank, and stands for that node's group"""
    local, remote = collections.Counter(), collections.defaultdict(collections.Counter)
    first, last = nodes.i0, nodes.i0 + nodes.n
    connections = nestgpu.GetConnections(None, nodes, syn_group)
    for status in nestgpu.GetConnectionStatus(connections) if connections else []:
        assert status["syn_group"] == syn_group, status
        steps = round(status["delay"] / resolution)
        key = (status["target"], np.float32(status["weight"]), steps, status["port"])
        if first <= status["source"] < last:
            local[(status["source"], *key)] += 1
        else:
            remote[status["source"]][key] += 1
    return local, remote


def check_remote(name: str, sapi: Remote, gpu: Remote) -> None:
    """The remote connections are equal without their sources, and then as
    groups per source"""
    check_counters(
        name,
        "remote",
        sum(sapi.values(), collections.Counter()),
        sum(gpu.values(), collections.Counter()),
    )

    def groups(remote: Remote) -> collections.Counter:
        return collections.Counter(
            frozenset(group.items()) for group in remote.values()
        )

    sapi_groups, gpu_groups = groups(sapi), groups(gpu)
    if sapi_groups != gpu_groups:
        raise AssertionError(
            f"{name}, remote connections: equal in total but grouped by source "
            f"differently: {len(sapi)} sources in SAPI, {len(gpu)} image nodes on "
            f"the GPU, {sum((sapi_groups - gpu_groups).values())} SAPI groups "
            "unmatched"
        )


def check_counters(
    name: str, part: str, sapi: collections.Counter, gpu: collections.Counter
):
    if sapi != gpu:
        missing, extra = sapi - gpu, gpu - sapi
        raise AssertionError(
            f"{name}, {part} connections: {sum(sapi.values())} in SAPI, "
            f"{sum(gpu.values())} on the GPU; missing on the GPU (up to 5): "
            f"{list(missing.items())[:5]}, extra (up to 5): {list(extra.items())[:5]}"
        )


def main() -> None:
    nestgpu.set_rng_seed(args.rng_seed)
    nestgpu.SetBoolParam("check_node_maps", True)
    dims = args.dims
    rank = nestgpu.HostId()
    num_processes = nestgpu.HostNum()
    resolution = nestgpu.GetTimeResolution()

    # Shared tiles: every rank places nodes everywhere, so every rank pair
    # has connections in both directions
    nestgpu.generate_tile_grid(
        nestgpu.centered_grid_params(2 * num_processes, dims, 1.0, ANGLES[dims]),
        rank_tile_ownership="shared",
    )
    num_nodes = NODES_PER_PROCESS * num_processes * num_processes
    LOG.info("RANK %i: generating %i nodes in a %iD grid", rank, num_nodes, dims)
    sp_ns = nestgpu.generate_nodes_in_grid("iaf_psc_exp", num_nodes, num_ports=2)

    calls = connection_calls(dims)
    for number, call in enumerate(calls):
        # Every call its own synapse group, every other one given as a number
        syn_group = nestgpu.CreateSynGroup("test_syn_model")
        call["syn_group"] = syn_group.i_syn_group
        mask_name, mask_params = MASKS[dims][call["mask"]]
        LOG.info("RANK %i: computing %s connections", rank, call["name"])
        call["index"] = nestgpu.compute_spatial_connections(
            sp_ns,
            sp_ns,
            {"mask_blueprint_name": mask_name, "mask_blueprint_params": mask_params},
            call["conn"],
            {
                "receptor": call["receptor"],
                "synapse_group": syn_group if number % 2 else syn_group.i_syn_group,
            },
        )

    LOG.info("RANK %i: calibrating network", rank)
    nestgpu.Calibrate()

    # A rank without nodes compares nothing, but joins every collective
    nodes = None
    if sp_ns.local_index is not None:
        nodes = nestgpu.NodeSeq(sp_ns.local_index, sp_ns.local_length)
    else:
        LOG.warning("RANK %i: no local nodes, nothing to compare", rank)
    total = 0
    for call in calls:
        count = 0
        if nodes is not None:
            sapi_local, sapi_remote = sapi_connections(
                call["index"], call["receptor"], resolution
            )
            gpu_local, gpu_remote = gpu_connections(
                nodes, call["syn_group"], resolution
            )
            check_counters(call["name"], "local", sapi_local, gpu_local)
            check_remote(call["name"], sapi_remote, gpu_remote)
            count = sum(sapi_local.values()) + sum(
                sum(group.values()) for group in sapi_remote.values()
            )
        # The comparison must not pass without comparing anything
        assert 0 < MPI.COMM_WORLD.allreduce(count), f"no {call['name']} connections"
        LOG.info("RANK %i: %s: %i connections equal", rank, call["name"], count)
        total += count
    if nodes is not None:
        # And the GPU holds no other connections to the local nodes
        connections = nestgpu.GetConnections(None, nodes)
        assert len(connections) == total, (len(connections), total)


if __name__ == "__main__":
    update_verbosity()
    try:
        nestgpu.ConnectMpiInit()
        main()
        nestgpu.MpiFinalize()
    except Exception:
        LOG.critical(format_exc())
        MPI.COMM_WORLD.Abort(1)
