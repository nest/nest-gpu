#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python interface of the Spatial API (SAPI): tile grids, spatially placed
populations and spatially masked connections.

The wrappers call the library loaded by nestgpu_api (its _nestgpu object) and
use its node, status and synapse functions. The package exports every public
name, so they are reachable as nestgpu.<name>.

Authors: JoseJVS.

"""

import ctypes
import typing
import warnings
from functools import cache, partial, wraps

from . import ll_sapi
from . import spatial_functors as spatial
from .nestgpu_api import (
    GetErrorCode,
    GetErrorMessage,
    NodeSeq,
    SetStatus,
    SetSynSpecIntParam,
    SynGroup,
    _nestgpu,
)

__all__ = [
    "get_parameter_names",
    "free_gc",
    "free_view_gc",
    "get_rank",
    "get_num_processes",
    "get_num_threads",
    "set_num_threads",
    "get_rng_seed",
    "set_rng_seed",
    "get_rng_type",
    "set_rng_type",
    "centered_grid_params",
    "generate_tile_grid",
    "generate_nodes_in_grid",
    "insert_positions_in_grid",
    "compute_spatial_connections",
    "get_node_positions",
    "view_node_positions",
    "get_spatial_connections",
    "view_spatial_connections",
    "get_connection_counts",
    "view_connection_counts",
    "get_grid_vertices",
    "view_grid_vertices",
    "tile_faces",
    "get_grid_collections",
    "get_distributed_node_sequences",
    "get_timer_data",
    "clear_spatial_connections",
]

# Collective calls: all ranks make every spatial call, in the same order, with
# the same grid and population arguments. The calls that communicate between
# ranks are generate_nodes_in_grid, insert_positions_in_grid (every rank passes
# the same positions) and compute_spatial_connections; generate_tile_grid and
# the calls that create or connect nodes also rely on identical arguments on
# every rank. The get_ and view_ queries return what the local rank holds.
#
# Errors: invalid arguments raise ValueError (TypeError for values ctypes
# cannot convert, KeyError for an unknown key in a parameter dictionary).
# Library errors raise ValueError with the library's message: the library
# reports one global error code and message, so there are no finer exception
# classes. A mismatch between the library and the ctypes mirrors
# raises RuntimeError at the first spatial call.
#
# Results: the library hands results to Python through two collectors. The
# temporary one holds what Python copies, and free_gc empties it as a whole:
# every wrapper that copies a result converts it with _read_result, which
# releases the collector afterward. The view wrappers ask for views (as_view):
# the library keeps those, structure and data, in its view collector until
# free_view_gc, so they convert with _read_view and call no free_gc.
_nestgpu.get_abi_layout.restype = ctypes.POINTER(ll_sapi.AbiLayoutPairArray)
_nestgpu.centered_grid_origin.argtypes = (ctypes.POINTER(ll_sapi.GPStruct),)
_nestgpu.centered_grid_origin.restype = ctypes.POINTER(ll_sapi.SpaceTArray)
_nestgpu.get_parameter_names.restype = ctypes.POINTER(ll_sapi.ParameterNamesPairArray)
_nestgpu.free_gc.restype = ctypes.c_bool
_nestgpu.free_view_gc.restype = ctypes.c_bool
_nestgpu.get_rank.restype = ll_sapi.OptionalIndex
_nestgpu.get_num_processes.restype = ll_sapi.OptionalIndex
_nestgpu.get_num_threads.restype = ll_sapi.OptionalIndex
_nestgpu.set_num_threads.argtypes = (ll_sapi.vp_t,)
_nestgpu.set_num_threads.restype = ctypes.c_bool
_nestgpu.get_rng_seed.restype = ll_sapi.OptionalIndex
_nestgpu.set_rng_seed.argtypes = (ll_sapi.rng_seed_t,)
_nestgpu.set_rng_seed.restype = ctypes.c_bool
_nestgpu.get_rng_type.restype = ctypes.POINTER(ll_sapi.CharArray)
_nestgpu.set_rng_type.argtypes = (ctypes.POINTER(ll_sapi.CharArray),)
_nestgpu.set_rng_type.restype = ctypes.c_bool

_nestgpu.generate_tile_grid.argtypes = (
    ctypes.POINTER(ll_sapi.NestedTileIdxArray),
    ctypes.POINTER(ll_sapi.GPStruct),
)
_nestgpu.generate_tile_grid.restype = ctypes.c_bool

_nestgpu.generate_nodes_in_grid.argtypes = (
    ctypes.POINTER(ll_sapi.CharArray),
    ll_sapi.lnix_t,
    ctypes.POINTER(ll_sapi.TileIdxArray),
    ctypes.c_int,
    ctypes.c_uint8,
    ctypes.c_uint8,
)
_nestgpu.generate_nodes_in_grid.restype = ll_sapi.NodeGenerationResult

_nestgpu.insert_positions_in_grid.argtypes = (
    ctypes.POINTER(ll_sapi.CharArray),
    ctypes.POINTER(ll_sapi.CoordinatesViewStruct),
    ctypes.c_int,
)
_nestgpu.insert_positions_in_grid.restype = ll_sapi.NodeInsertionResult

_nestgpu.compute_spatial_connections.argtypes = (
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ll_sapi.MPStruct),
    ctypes.POINTER(ll_sapi.CPStruct),
)
_nestgpu.compute_spatial_connections.restype = ll_sapi.OptionalIndex

_nestgpu.view_node_positions.argtypes = (
    ll_sapi.OptionalIndex,
    ctypes.POINTER(ll_sapi.MPStruct),
    ctypes.c_bool,
)
_nestgpu.view_node_positions.restype = ctypes.POINTER(ll_sapi.CoordinatesViewStruct)

_nestgpu.view_spatial_connections.argtypes = (ctypes.c_size_t, ctypes.c_bool)
_nestgpu.view_spatial_connections.restype = ctypes.POINTER(
    ll_sapi.RemoteConnectionsViewPair
)

_nestgpu.view_connection_counts.argtypes = (ctypes.c_size_t, ctypes.c_bool)
_nestgpu.view_connection_counts.restype = ctypes.POINTER(
    ll_sapi.ConnectionCountsViewStruct
)

_nestgpu.view_grid_vertices.argtypes = (ctypes.c_bool,)
_nestgpu.view_grid_vertices.restype = ctypes.POINTER(ll_sapi.GridViewStruct)

_nestgpu.get_distributed_node_sequences.argtypes = (ctypes.c_size_t,)
_nestgpu.get_distributed_node_sequences.restype = ctypes.POINTER(
    ll_sapi.TiledNodeSequencePairArray
)

_nestgpu.get_timer_data.restype = ctypes.POINTER(ll_sapi.RecordedTimesArrayPair)

_nestgpu.clear_spatial_connections.argtypes = (ctypes.c_size_t,)
_nestgpu.clear_spatial_connections.restype = ctypes.c_bool


# A stale ctypes mirror would read wrong bytes. The check runs once, at the
# first spatial call, so a mismatch does not block the rest of the simulator.
def _check_error() -> None:
    """Raise the error of the last library call, if it failed"""
    if GetErrorCode() != 0:
        message = GetErrorMessage()
        raise ValueError(
            message.decode("utf-8", "replace") if message else "Unknown library error"
        )


@cache
def _check_abi_layout() -> None:
    """Compare the library's struct layouts with the ctypes mirrors once, at
    the first spatial call. Raises RuntimeError on a mismatch. Releases the
    result collector, so every wrapper runs it before its own library call
    (see _read_result)."""
    ret = _nestgpu.get_abi_layout()
    _check_error()
    try:
        ll_sapi.check_abi_layout(ll_sapi.safe_ptr_deref(ret))
    finally:
        _free_gc()


def _spatial_call(function):
    """Decorator: run the ABI check before the first spatial call"""

    @wraps(function)
    def checked(*args, **kwargs):
        _check_abi_layout()
        return function(*args, **kwargs)

    return checked


def _read_result(ret: typing.Any, convert: typing.Callable) -> typing.Any:
    """Check the call that returned the pointer ret and convert what it points
    to. free_gc then releases the call's results, also on errors, so convert
    must copy what it keeps, unless the data was asked for as a view (kept by
    the library until free_view_gc).

    free_gc empties the library's shared result collector, not only this
    call's results. Anything read from a pointer after another library call
    that may release the collector (_parameter_names on its first use, the ABI
    check) would be freed memory: wrappers therefore read _parameter_names()
    before their own library call."""
    try:
        _check_error()
        return convert(ll_sapi.safe_ptr_deref(ret))
    finally:
        free_gc()


def _read_view(ret: typing.Any, convert: typing.Callable) -> typing.Any:
    """Check the call that returned the pointer ret and convert what it points
    to, for calls made with as_view set: the library keeps the result (its
    structure and data) until free_view_gc, so no free_gc follows a successful
    call. After a failed call free_gc runs only to clear the library's error
    state, as every library call does on entry; the failed call left nothing
    in the temporary collector."""
    try:
        _check_error()
    except ValueError:
        free_gc()
        raise
    return convert(ll_sapi.safe_ptr_deref(ret))


@_spatial_call
def get_parameter_names() -> typing.Dict[str, typing.List[str]]:
    """The names the library accepts, by registry or parameter group (e.g.
    "random_generators"), as lists of strings. The "unary_functions" and
    "displacement_functions" are also reachable as nestgpu.spatial
    expressions."""
    return _read_result(
        _nestgpu.get_parameter_names(), ll_sapi.parameter_name_pair_array_to_dict
    )


# One dict shared by every spatial call: read it, never change it. The first
# call queries the library and releases its result collector (see
# _read_result for why wrappers read it before their own library call).
@cache
def _parameter_names() -> typing.Dict[str, typing.List[str]]:
    """The cached names of get_parameter_names"""
    return get_parameter_names()


# Undecorated, for _check_abi_layout: the decorated free_gc would run the
# check again before its result is cached
def _free_gc() -> None:
    ret = _nestgpu.free_gc()
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def free_gc() -> None:
    """Release the results of the library calls read so far. The wrappers call
    it after reading results; view arrays are not affected (see free_view_gc)."""
    _free_gc()


@_spatial_call
def free_view_gc() -> None:
    """Release the data behind view_node_positions, view_connection_counts and
    view_grid_vertices, and the index tables of view_spatial_connections,
    which the library keeps until this call: every such view is invalid
    afterward, all at once (the connection data itself stays until
    clear_spatial_connections), and the data builds up until then, so call it
    once the views are no longer needed. The get_ functions copy their data
    and do not use this collector."""
    ret = _nestgpu.free_view_gc()
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rank() -> int:
    """The local rank: the MPI rank of this process"""
    ret = _nestgpu.get_rank()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def get_num_processes() -> int:
    """The number of processes"""
    ret = _nestgpu.get_num_processes()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def get_num_threads() -> int:
    """The number of OpenMP threads of this process"""
    ret = _nestgpu.get_num_threads()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def set_num_threads(num_threads: int) -> None:
    """Set the number of OpenMP threads of this process (at least 1). Raises
    ValueError once random numbers were drawn, since the random streams are
    per thread."""
    ll_sapi.validate_param(
        "num_threads",
        num_threads,
        partial(ll_sapi.is_integer, ctype=ll_sapi.vp_t, minimum=1),
    )
    ret = _nestgpu.set_num_threads(ll_sapi.vp_t(num_threads))
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rng_seed() -> int:
    """The base seed of the random number streams"""
    ret = _nestgpu.get_rng_seed()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def set_rng_seed(seed: int) -> None:
    """Set the base seed of the random number streams (an integer of the seed
    type's width); the simulator's random seed (SetRandomSeed) is set to the
    same value. Raises ValueError once random numbers were drawn."""
    ll_sapi.validate_param(
        "seed", seed, partial(ll_sapi.is_integer, ctype=ll_sapi.rng_seed_t)
    )
    ret = _nestgpu.set_rng_seed(ll_sapi.rng_seed_t(seed))
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rng_type() -> str:
    """The name of the random number generator"""
    return _read_result(_nestgpu.get_rng_type(), ll_sapi.carr_to_str)


@_spatial_call
def set_rng_type(rng_type: str) -> None:
    """Select the random number generator by name (see get_parameter_names()
    under "random_generators"). Raises ValueError once random numbers were
    drawn."""
    ll_sapi.validate_param(
        "rng_type", rng_type, "random_generators", _parameter_names()
    )
    carr = ll_sapi.str_to_carr(rng_type)
    ret = _nestgpu.set_rng_type(ctypes.byref(carr))
    _check_error()
    ll_sapi.check_bool(ret)


# Grids whose tiles are elongated beyond this ratio (see
# ll_sapi.centered_grid_layout) raise a warning: 6 rectangles, 3 x 2, stay
# below; 7, 7 x 1, do not
_CENTERED_TILE_ASPECT_LIMIT = 2


@_spatial_call
def centered_grid_params(
    num_tiles: int,
    dimensions: int,
    extent: float,
    angles: typing.Sequence[float] | None = None,
    tile_type: str | None = None,
) -> dict:
    """grid_params for generate_tile_grid: num_tiles tiles of tile_type with
    a total area (2D) or volume (3D) of extent, filling a square or cube as
    nearly as the tile count allows, centered on the origin (the mean of the
    tile centroids) and turned by angles (degrees, clockwise; 3D: about z, y,
    x). tile_type is rectangle (default), triangle or hexagon in 2D, box
    (default), triangular_prism or hexagonal_prism in 3D.

    Rectangles and boxes take the most balanced factors of num_tiles, largest
    along x, each tile spanning the side divided by its axis' factor; any
    count works. Triangles pair into rectangles (and triangular prisms into
    boxes) laid out the same way; hexagon grids take the factors with an
    even y whose edge-wrap period is closest to a square, and hexagonal
    prisms those whose prisms are closest to isotropic (height near the
    hexagon width). Triangles and hexagons need an even num_tiles or a
    single tile, else ValueError. Warns when the tiles or the period are
    elongated (e.g. a prime num_tiles).

    Call it before generate_tile_grid and adjust the result if needed, e.g.
    num_tiles = get_num_processes() for one tile per rank. Lengths are in the
    units of the node positions. The origin is computed by the library, so
    the grid is centered exactly."""
    validate = ll_sapi.validate_param
    validate(
        "num_tiles",
        num_tiles,
        partial(ll_sapi.is_integer, ctype=ll_sapi.tix_t, minimum=1),
    )
    validate(
        "dimensions",
        dimensions,
        lambda d: ll_sapi.is_integer(d, ll_sapi.dim_t) and d in (2, 3),
    )
    validate("extent", extent, lambda e: ll_sapi.is_real(e) and 0 < e < float("inf"))
    tile_types = ll_sapi.CENTERED_TILE_TYPES[dimensions]
    if tile_type is None:
        tile_type = tile_types[0]
    elif tile_type not in tile_types:
        raise ValueError(
            f"Invalid value {tile_type!r} for parameter tile_type: {dimensions}D "
            "centered grids take " + ", ".join(tile_types)
        )
    grid_dimensions, side_lengths, aspect = ll_sapi.centered_grid_layout(
        tile_type, num_tiles, dimensions, extent
    )
    # Elongated tiles have large enclosing disks for their area, which widens
    # the tile overlap tests
    if _CENTERED_TILE_ASPECT_LIMIT < aspect:
        warnings.warn(
            f"{num_tiles} tiles give a {' x '.join(map(str, grid_dimensions))} "
            f"{tile_type} grid of elongated tiles (aspect {aspect:g}); a tile "
            "count with more balanced factors gives more even tiles",
            stacklevel=3,
        )
    grid_params = {
        "grid_origin": [0.0] * dimensions,
        "grid_dimensions": grid_dimensions,
        "tile_type": tile_type,
        "tile_side_lengths": side_lengths,
        "tile_angular_offsets": list(angles) if angles is not None else [],
    }
    gps = ll_sapi.GPStruct()
    gps.from_dict(grid_params, _parameter_names())
    grid_params["grid_origin"] = _read_result(
        _nestgpu.centered_grid_origin(ctypes.byref(gps)), ll_sapi.num_arr_to_num_seq
    )
    return grid_params


# Set by generate_tile_grid from its arguments
_GRID_ARGUMENT_KEYS = frozenset(
    ("compute_splits", "num_splits", "expected_total_nodes", "expected_nodes_per_leaf")
)


@_spatial_call
def generate_tile_grid(
    grid_params: dict,
    rank_tile_ownership: str | typing.Sequence[typing.Set[int]] = "unique",
    num_splits: int = 0,
    expected_total_nodes: int = 0,
    expected_nodes_per_leaf: int = 100,
) -> None:
    """Generate the tile grid that the populations are placed in. Call it on
    every rank with the same arguments, once before creating nodes.

    grid_params holds the grid geometry (see centered_grid_params and
    get_parameter_names()); compute_splits, num_splits, expected_total_nodes
    and expected_nodes_per_leaf are set through the arguments, not in the
    dictionary. rank_tile_ownership is "unique" (one tile per rank: needs as
    many tiles as processes; default), "round_robin", "shared" (every rank
    owns every tile), or one collection of tile indexes per rank. With
    expected_total_nodes above 0 the number of splits is computed from
    expected_total_nodes and expected_nodes_per_leaf and num_splits is
    ignored; otherwise num_splits is the number of splits (0 for none). Raises
    ValueError for invalid arguments and for library errors, and KeyError for
    an unknown key in grid_params."""
    reserved = _GRID_ARGUMENT_KEYS & grid_params.keys()
    if reserved:
        raise ValueError(
            f"Set {', '.join(sorted(reserved))} through the arguments of "
            "generate_tile_grid, not in grid_params"
        )
    if (0 < expected_total_nodes) and not (0 < expected_nodes_per_leaf):
        raise ValueError(
            "Need to set both expected total nodes and nodes per leaf to compute splits"
        )
    gps = ll_sapi.GPStruct()
    gps.from_dict(
        grid_params
        | {
            "compute_splits": (0 < expected_total_nodes),
            "num_splits": num_splits,
            "expected_total_nodes": expected_total_nodes,
            "expected_nodes_per_leaf": expected_nodes_per_leaf,
        },
        _parameter_names(),
    )
    rank_tile_ownership = ll_sapi.check_rank_tile_ownership(
        rank_tile_ownership,
        ll_sapi.num_arr_to_num_seq(gps.grid_dimensions),
        get_num_processes(),
    )
    rto_arr = ll_sapi.nested_num_seq_to_nested_arr(
        ll_sapi.NestedTileIdxArray, rank_tile_ownership
    )
    ret = _nestgpu.generate_tile_grid(ctypes.byref(rto_arr), ctypes.byref(gps))
    _check_error()
    ll_sapi.check_bool(ret)


def _spatial_node_seq(
    sequence: ll_sapi.SpatialNodeSequence,
    total_length: int,
    status_dict: dict | None,
) -> ll_sapi.SpatialNodeSeq:
    """The handle of a new population; status_dict is applied to its local
    nodes, after the nodes exist. A negative local index means the local rank
    holds none of them."""
    if sequence.second_ < 0:
        return ll_sapi.SpatialNodeSeq(sequence.first_, total_length)
    if sequence.third_ < 1:
        raise ValueError("Malformed spatial node sequence")
    if status_dict is not None:
        SetStatus(NodeSeq(sequence.second_, sequence.third_), status_dict)
    return ll_sapi.SpatialNodeSeq(
        sequence.first_, total_length, sequence.second_, sequence.third_
    )


@_spatial_call
def generate_nodes_in_grid(
    model_name: str,
    num_nodes: int = 1,
    num_ports: int = 1,
    status_dict: dict | None = None,
    tiles: typing.Set[int] | None = None,
    grid_distribution_mode: str | int = "balanced",
    tile_distribution_mode: str | int = "squeezed",
) -> ll_sapi.SpatialNodeSeq:
    """Create num_nodes nodes of model_name with num_ports receptor ports and
    place them in the tile grid at generated positions. Collective: call it on
    every rank with the same arguments.

    tiles restricts the placement to a set of tile indexes (all tiles when
    empty or None). grid_distribution_mode and tile_distribution_mode name or
    number the distribution modes of the library (see get_parameter_names()).
    status_dict is applied to the local rank's nodes after they are created.
    Returns the population handle, to pass to the other spatial calls. Raises
    ValueError for invalid arguments and for library errors, with the
    library's message."""
    ll_sapi.validate_param(
        "num_nodes",
        num_nodes,
        partial(ll_sapi.is_integer, ctype=ll_sapi.lnix_t, minimum=1),
    )
    ll_sapi.validate_param(
        "num_ports",
        num_ports,
        partial(ll_sapi.is_integer, ctype=ctypes.c_int, minimum=0),
    )
    tiles_arr = ll_sapi.TileIdxArray()
    if tiles is not None and len(tiles) > 0:
        if not all(ll_sapi.is_integer(t, ll_sapi.tix_t, minimum=0) for t in tiles):
            raise ValueError("Invalid tile index in tile set")
        tiles_arr = ll_sapi.num_seq_to_num_arr(ll_sapi.TileIdxArray, tiles)
    c_mname = ll_sapi.str_to_carr(model_name)
    grid_mode = ll_sapi.parse_distribution_mode(
        grid_distribution_mode, _parameter_names()
    )
    tile_mode = ll_sapi.parse_distribution_mode(
        tile_distribution_mode, _parameter_names()
    )
    ret = _nestgpu.generate_nodes_in_grid(
        ctypes.byref(c_mname),
        ll_sapi.lnix_t(num_nodes),
        ctypes.byref(tiles_arr),
        ctypes.c_int(num_ports),
        grid_mode,
        tile_mode,
    )
    _check_error()
    ll_sapi.check_bool(ret.first_)
    return _spatial_node_seq(ret.second_, num_nodes, status_dict)


@_spatial_call
def insert_positions_in_grid(
    model_name: str,
    positions: typing.Any,
    num_ports: int = 1,
    status_dict: dict | None = None,
    point_major: bool | None = None,
) -> typing.Tuple[ll_sapi.SpatialNodeSeq, typing.List[typing.List[float]]]:
    """Create one node of model_name per position and place it in the tile
    grid. Collective: every rank passes the same positions, since each rank
    decides from them which nodes it holds.

    positions has as many coordinates per point as the grid has dimensions,
    given per dimension ([xs, ys(, zs)] or a NumPy array of shape
    (dimensions, points), the layout of get_node_positions) or, with
    point_major=True, point by point ([[x, y(, z)], ...] or shape (points,
    dimensions)). A C-contiguous float64 array of shape
    (dimensions, points) reaches the library without a copy (the library
    reads it during the call, so it must not change meanwhile); other input
    is copied once.

    Without point_major, positions are read per dimension, and an input with
    as many points as dimensions (2 points in 2D, 3 in 3D) raises ValueError:
    [[x1, y1], [x2, y2]] reads as two points either way, so it needs
    point_major=True (point by point) or point_major=False (per dimension).
    An input that fits only point by point raises ValueError too.

    status_dict is applied to the local rank's nodes after they are created.
    Returns the population handle and the leftover positions that got no
    node, as lists in the layout of the input; the population has as many
    nodes as positions minus leftovers. The leftovers are the same on every
    rank: a position is left over when it lies in no tile or in a tile that
    no rank owns, which every rank decides from the whole grid. Raises
    ValueError for an empty position collection, invalid arguments, library
    errors, and when no position could be inserted."""
    if positions is None or len(positions) < 1:
        raise ValueError("Cannot insert empty position collection")
    ll_sapi.validate_param(
        "num_ports",
        num_ports,
        partial(ll_sapi.is_integer, ctype=ctypes.c_int, minimum=0),
    )
    c_mname = ll_sapi.str_to_carr(model_name)
    c_pos = ll_sapi.CoordinatesViewStruct()
    # A copy unless positions is already a matching array
    point_major = c_pos.from_positions(positions, point_major)
    num_positions = c_pos.count_
    if num_positions < 1:
        raise ValueError("Cannot insert empty position collection")
    ret = _nestgpu.insert_positions_in_grid(
        ctypes.byref(c_mname),
        ctypes.byref(c_pos),
        ctypes.c_int(num_ports),
    )  # the library copies the positions and returns the leftovers
    del c_pos
    leftovers = _read_result(
        ret.third_,
        partial(ll_sapi.CoordinatesViewStruct.to_positions, point_major=point_major),
    )
    ll_sapi.check_bool(ret.first_)
    num_leftovers = len(leftovers) if point_major else len(leftovers[0])
    return (
        _spatial_node_seq(ret.second_, num_positions - num_leftovers, status_dict),
        leftovers,
    )


_SYNSPEC_KEYS = ("receptor", "synapse_group")
# NEST's names for the conn_params flags (allow_autapses and allow_multapses of
# its conn_spec), translated before the ctypes mirror reads the dictionary
_CONN_PARAM_ALIASES = {
    "allow_autapses": "allow_self_connections",
    "allow_multapses": "allow_multiplicity",
}


def _translate_conn_param_aliases(conn_params: dict) -> dict:
    """A copy of conn_params with "allow_autapses" and "allow_multapses"
    renamed to allow_self_connections and allow_multiplicity. Raises
    ValueError when a flag is given under both names."""
    translated = dict(conn_params)
    for alias, name in _CONN_PARAM_ALIASES.items():
        if alias in translated:
            if name in translated:
                raise ValueError(f"Give either {alias} or {name}, not both")
            translated[name] = translated.pop(alias)
    return translated


@_spatial_call
def compute_spatial_connections(
    sp_ns_source: ll_sapi.SpatialNodeSeq,
    sp_ns_target: ll_sapi.SpatialNodeSeq,
    mask_params: dict,
    conn_params: dict,
    synspec_params: dict | None = None,
) -> int:
    """Compute the connections from the source to the target population and
    create them in the simulator. Collective: call it on every rank with the
    same arguments; the ranks exchange the connections they compute.

    mask_params and conn_params hold the mask and the connection rule (see
    get_parameter_names()). In conn_params the probability, weight and delay
    are given either as nestgpu.spatial expressions (or real numbers) under
    "p", "weight" and "delay", or as the raw keys prob_*, weight_* and delay_*
    (see spatial.expand_connection_params); not both for the same quantity.
    "allow_autapses" and "allow_multapses" (NEST's names) are alternative
    names of the flags allow_self_connections and allow_multiplicity; not both
    for the same flag.
    synspec_params accepts only "receptor" and "synapse_group" (an int or a
    SynGroup); it sets the global SynSpec after mask_params and conn_params
    were validated. Returns the connection index
    for get_/view_spatial_connections, get_/view_connection_counts and
    clear_spatial_connections. Raises ValueError for invalid arguments and
    for library errors, KeyError for an unknown key in mask_params or
    conn_params, and TypeError for a "p", "weight" or "delay" value that is
    neither a spatial expression nor a real number."""
    synspec_params = synspec_params or {}
    if any(param_name not in _SYNSPEC_KEYS for param_name in synspec_params):
        raise ValueError(
            "Only receptor port or synapse group parameters are possible SynSpec arguments for spatial connections"
        )
    # Validate everything before changing the global SynSpec
    mps = ll_sapi.MPStruct()
    mps.from_dict(mask_params, _parameter_names())
    cps = ll_sapi.CPStruct()
    conn_params = _translate_conn_param_aliases(conn_params)
    cps.from_dict(spatial.expand_connection_params(conn_params), _parameter_names())
    for param_name, val in synspec_params.items():
        if (param_name == "synapse_group") and isinstance(val, SynGroup):
            val = val.i_syn_group
        SetSynSpecIntParam(param_name, val)
    ret = _nestgpu.compute_spatial_connections(
        ctypes.c_size_t(sp_ns_source.spatial_index),
        ctypes.c_size_t(sp_ns_target.spatial_index),
        ctypes.byref(mps),
        ctypes.byref(cps),
    )
    _check_error()
    return ll_sapi.check_optional(ret)


def _view_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None, mask_params: dict | None, as_view: bool
) -> typing.Any:
    """The library call shared by get_ and view_node_positions. With as_view
    the library keeps the result in its view collector and the caller reads it
    with _read_view; otherwise the caller copies it with _read_result, which
    releases it with the rest."""
    c_opt = ll_sapi.OptionalIndex()
    if sp_node_seq is not None:
        c_opt.first_ = True
        c_opt.second_ = sp_node_seq.spatial_index
    mps = ll_sapi.MPStruct()
    if mask_params is not None:
        mps.from_dict(mask_params, _parameter_names())
    return _nestgpu.view_node_positions(c_opt, ctypes.byref(mps), as_view)


@_spatial_call
def get_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None = None, mask_params: dict | None = None
) -> typing.Tuple[
    typing.List[int],
    typing.List[typing.List[float]],
]:
    """The indexes and positions of the nodes the local rank holds, as copies
    (lists). Returns (indexes, coordinates): coordinates has one list per
    dimension (all x, then all y, ...), each as long as indexes, so the
    position of node i is [c[i] for c in coordinates]. When no node
    qualifies, indexes and every list of coordinates are empty; coordinates
    still holds one (empty) list per dimension and is therefore truthy, so
    test indexes (if indexes:) to find whether there are nodes. sp_node_seq
    restricts the result to one population (all populations when None);
    mask_params restricts it to the nodes inside a source mask (see
    get_parameter_names()). Raises ValueError for invalid arguments and for
    library errors, and KeyError for an unknown key in mask_params."""
    return _read_result(
        _view_node_positions(sp_node_seq, mask_params, False),
        ll_sapi.CoordinatesViewStruct.to_tuple,
    )


@_spatial_call
def view_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None = None, mask_params: dict | None = None
) -> tuple:
    """Like get_node_positions, but returns NumPy arrays (indexes, coordinates)
    of shapes (nodes,) and (dimensions, nodes) that are read-only zero-copy
    views of library memory, valid until free_view_gc(); coordinates.T is a
    (nodes, dimensions) view, also without copying. Without nodes,
    coordinates has shape (dimensions, 0): test len(indexes) to find whether
    there are nodes. Raises what get_node_positions raises, and RuntimeError
    without NumPy."""
    return _read_view(
        _view_node_positions(sp_node_seq, mask_params, True),
        ll_sapi.CoordinatesViewStruct.to_np_data,
    )


def _check_conn_index(conn_index: int) -> None:
    """Check the type and width of a connection index; the library rejects
    unknown indexes"""
    ll_sapi.validate_param(
        "conn_index", conn_index, partial(ll_sapi.is_integer, ctype=ctypes.c_size_t)
    )


@_spatial_call
def get_spatial_connections(
    conn_index: int,
) -> typing.Tuple[
    typing.Dict[
        int,
        typing.List[
            typing.Tuple[
                typing.List[int],
                typing.List[int],
                typing.List[float],
                typing.List[float],
            ]
        ],
    ],
    typing.Dict[
        int,
        typing.List[
            typing.Tuple[
                typing.List[int],
                typing.List[int],
                typing.List[float],
                typing.List[float],
            ]
        ],
    ],
]:
    """The connections of conn_index (from compute_spatial_connections) that
    involve the local rank, as copies (lists). Returns (incoming, outgoing),
    each a dict keyed by the source rank for incoming and the target rank for
    outgoing connections (the connections that stay on the local rank are
    incoming, under the local rank's own number; outgoing holds only other
    ranks) to a list of partitions; a partition is a tuple (sources, targets,
    weights, delays) of equally long lists. Raises ValueError for an unknown
    index and for library errors."""
    _check_conn_index(conn_index)
    return _read_result(
        _nestgpu.view_spatial_connections(ctypes.c_size_t(conn_index), False),
        lambda pair: (
            ll_sapi.connections_view_pair_array_to_dict(pair.first_),
            ll_sapi.connections_view_pair_array_to_dict(pair.second_),
        ),
    )


@_spatial_call
def view_spatial_connections(
    conn_index: int,
) -> typing.Tuple[
    typing.Dict[int, typing.List[tuple]],
    typing.Dict[int, typing.List[tuple]],
]:
    """Like get_spatial_connections, but each partition is a tuple of four
    NumPy arrays that are read-only zero-copy views. The data is the
    library's connection storage of conn_index: it stays valid until
    clear_spatial_connections(conn_index) or a reset of the library, and is
    not released by free_view_gc (which releases only the view's index
    tables, kept by the library until then). Raises RuntimeError without
    NumPy."""
    _check_conn_index(conn_index)
    return _read_view(
        _nestgpu.view_spatial_connections(ctypes.c_size_t(conn_index), True),
        lambda pair: (
            ll_sapi.connections_view_pair_array_to_np_dict(pair.first_),
            ll_sapi.connections_view_pair_array_to_np_dict(pair.second_),
        ),
    )


@_spatial_call
def get_connection_counts(
    conn_index: int,
) -> typing.Tuple[
    typing.Tuple[typing.List[int], typing.List[int]],
    typing.Tuple[typing.List[int], typing.List[int]],
]:
    """The number of connections of conn_index the local rank receives, per
    source rank (the local rank included), and sends, per other target rank,
    as copies (lists). Returns ((source_ranks, counts), (target_ranks,
    counts)). Raises ValueError for an unknown index and for library errors."""
    _check_conn_index(conn_index)
    return _read_result(
        _nestgpu.view_connection_counts(ctypes.c_size_t(conn_index), False),
        ll_sapi.ConnectionCountsViewStruct.to_tuple,
    )


@_spatial_call
def view_connection_counts(
    conn_index: int,
) -> typing.Tuple[
    tuple,
    tuple,
]:
    """Like get_connection_counts, but the four arrays are NumPy arrays
    that are read-only zero-copy views of library memory, valid until
    free_view_gc(). Raises RuntimeError without NumPy."""
    _check_conn_index(conn_index)
    return _read_view(
        _nestgpu.view_connection_counts(ctypes.c_size_t(conn_index), True),
        ll_sapi.ConnectionCountsViewStruct.to_np_data,
    )


@_spatial_call
def get_grid_vertices() -> typing.Tuple[
    typing.List[int],
    typing.List[typing.List[typing.List[float]]],
    typing.List[typing.List[typing.List[typing.List[float]]]],
]:
    """The vertices of the local rank's tiles and of their leaves, as copies
    (nested lists). Returns (tile_indexes, tile_vertices, leaf_vertices):
    tile_vertices is indexed [tile][vertex][dimension] and leaf_vertices
    [tile][leaf][vertex][dimension], point by point as polygon plotting takes
    them (get_grid_collections builds Matplotlib collections). In 2D a tile's
    vertices go around it counterclockwise; in 3D the bottom face comes
    first, then the top face in the same order (tile_faces gives the faces).
    Empty lists when there are none. Raises ValueError for library errors,
    e.g. before generate_tile_grid."""
    return _read_result(
        _nestgpu.view_grid_vertices(False), ll_sapi.GridViewStruct.to_tuple
    )


@_spatial_call
def view_grid_vertices() -> tuple:
    """Like get_grid_vertices, but returns NumPy arrays (tile_indexes,
    tile_vertices, leaf_vertices) of shapes (tiles,), (tiles, vertices,
    dimensions) and (tiles, leaves, vertices, dimensions) that are read-only
    zero-copy views of library memory, valid until free_view_gc(). On an
    unsplit grid leaf_vertices views the tile data. Raises RuntimeError
    without NumPy."""
    return _read_view(
        _nestgpu.view_grid_vertices(True), ll_sapi.GridViewStruct.to_np_data
    )


def tile_faces(dimensions: int, num_vertices: int) -> typing.List[typing.List[int]]:
    """The faces of a tile or leaf of the grid views as lists of vertex
    indexes, e.g. for Matplotlib's Poly3DCollection: in 2D the polygon itself;
    in 3D, where every tile is a prism (box, triangular or hexagonal prism)
    whose num_vertices vertices are the bottom face counterclockwise seen
    from above and then the top face in the same order, the bottom face, the
    top face and one quadrilateral per side, each ordered so that its normal
    points outward. Raises ValueError for another dimension, fewer than 3
    vertices in 2D, and an odd or too small vertex count in 3D."""
    if dimensions == 2 and 3 <= num_vertices:
        return [list(range(num_vertices))]
    if dimensions != 3 or num_vertices % 2 or num_vertices < 6:
        raise ValueError(
            f"No tile faces for {num_vertices} vertices in {dimensions} dimensions"
        )
    n = num_vertices // 2
    return [
        list(range(n - 1, -1, -1)),
        list(range(n, num_vertices)),
        *([i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)),
    ]


@cache
def _matplotlib_collections() -> tuple | None:
    """Matplotlib's 2D and 3D collection modules, imported on the first call
    so that importing nestgpu does not import Matplotlib; None without it"""
    try:
        from matplotlib import collections
        from mpl_toolkits.mplot3d import art3d
    except ImportError:
        return None
    return collections, art3d


@_spatial_call
def get_grid_collections(
    tile_kwargs: dict | None = None, leaf_kwargs: dict | None = None
) -> tuple:
    """view_grid_vertices with Matplotlib collections of the local rank's
    tiles and of their leaves, ready for ax.add_collection (2D) or
    ax.add_collection3d (3D). Returns (grid, tile_collection,
    leaf_collection), where grid is what view_grid_vertices returns:
    read-only zero-copy views valid until free_view_gc(). The collections are
    built from owned copies of the tile and leaf vertices, so they stay valid
    after it. In 2D
    the collections are PolyCollections of one polygon per tile or leaf; in
    3D Poly3DCollections of every face of every tile or leaf (tile_faces).
    tile_kwargs and leaf_kwargs are passed to the collections (e.g.
    facecolor, edgecolor, alpha). A rank without tiles gets empty
    collections of the grid's dimension. Raises RuntimeError without
    Matplotlib or NumPy, and ValueError as view_grid_vertices."""
    modules = _matplotlib_collections()
    np = ll_sapi.numpy_module()
    if modules is None or np is None:
        raise RuntimeError(
            "Cannot create grid collections without Matplotlib and NumPy"
        )
    mpl_collections, mpl_art3d = modules
    # The zero-copy views of view_grid_vertices, and the dimension count,
    # which the library sets also for a rank without tiles
    dimensions, grid = _read_view(
        _nestgpu.view_grid_vertices(True),
        lambda view: (view.dimensions_, view.to_np_data()),
    )
    tile_indexes, tile_vertices, leaf_vertices = grid
    tile_polygons = leaf_polygons = np.empty((0, 0, dimensions))
    if tile_indexes.size:
        # Owned copies, since the views end with free_view_gc():
        # (tiles, vertices, dimensions), and every leaf as its own polygon
        tile_polygons = np.array(tile_vertices)
        leaf_polygons = np.array(leaf_vertices).reshape(
            -1, leaf_vertices.shape[-2], dimensions
        )

    def collection(shapes, kwargs):
        if dimensions == 2:
            return mpl_collections.PolyCollection(list(shapes), **(kwargs or {}))
        faces = tile_faces(3, shapes.shape[1]) if len(shapes) else []
        return mpl_art3d.Poly3DCollection(
            [shape[face] for shape in shapes for face in faces], **(kwargs or {})
        )

    return (
        grid,
        collection(tile_polygons, tile_kwargs),
        collection(leaf_polygons, leaf_kwargs),
    )


@_spatial_call
def get_distributed_node_sequences(
    sp_node_seq: ll_sapi.SpatialNodeSeq,
) -> typing.Dict[int, typing.Dict[int, typing.Tuple[int, int]]]:
    """The node sequences of a population by rank and tile: {rank: {tile
    index: (first node index, number of nodes)}}"""
    return _read_result(
        _nestgpu.get_distributed_node_sequences(
            ctypes.c_size_t(sp_node_seq.spatial_index)
        ),
        ll_sapi.tiled_node_sequence_pair_array_to_dict,
    )


@_spatial_call
def get_timer_data() -> typing.Dict[str, float | typing.List[float]]:
    """The recorded times by timer name: a float for the timers of the local rank
    and a list with one entry per thread for the per-thread timers"""
    return _read_result(
        _nestgpu.get_timer_data(),
        lambda pair: (
            ll_sapi.rank_timer_data_pair_array_to_dict(pair.first_)
            | ll_sapi.thread_timer_data_pair_array_to_dict(pair.second_)
        ),
    )


@_spatial_call
def clear_spatial_connections(conn_index: int) -> None:
    """Release the library's connection storage of conn_index, which
    invalidates the views of view_spatial_connections(conn_index). The
    connections already created in the simulator remain. Raises ValueError
    for an unknown index."""
    _check_conn_index(conn_index)
    ret = _nestgpu.clear_spatial_connections(ctypes.c_size_t(conn_index))
    _check_error()
    ll_sapi.check_bool(ret)
