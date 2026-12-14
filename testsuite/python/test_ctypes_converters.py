#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

CTypes conversion bindings test for Spatial API.

Runs without pytest: python test_ctypes_converters.py (exit 0 = all passed).

Authors: JoseJVS.

"""

import ctypes
import gc
import itertools
import math
import subprocess
import sys
import warnings
from functools import reduce
from traceback import print_exc

import nestgpu
from nestgpu import ll_sapi

# Registry names from the library, which the struct converters validate against
PARAMS = nestgpu.get_parameter_names()


def test_array_conversion():
    str_test = "Null"
    carr_test = ll_sapi.str_to_carr(str_test)
    assert ll_sapi.carr_to_str(carr_test) == str_test

    str_seq = ["This", "is", "a", "test"]
    nested_carr = ll_sapi.str_seq_to_nested_carr(str_seq)
    assert ll_sapi.nested_carr_to_str_seq(nested_carr) == str_seq

    flt_seq = [0.1, 1.0 / 10.0, 10.0 / 100.0]
    sta = ll_sapi.num_seq_to_num_arr(ll_sapi.SpaceTArray, flt_seq)
    assert ll_sapi.num_arr_to_num_seq(sta) == flt_seq

    nested_flt_seq = [[2.5, 1.5, 0.5], [0.5, 1.5, 20, 10]]
    nested_sta = ll_sapi.nested_num_seq_to_nested_arr(
        ll_sapi.NestedSpaceTArray, nested_flt_seq
    )
    assert ll_sapi.nested_num_arr_to_nested_num_seq(nested_sta) == nested_flt_seq

    tix_seq = [10, 20, 30, 40, 50]
    tia = ll_sapi.num_seq_to_num_arr(ll_sapi.TileIdxArray, tix_seq)
    assert ll_sapi.num_arr_to_num_seq(tia) == tix_seq

    nested_tix_seq = [[1, 2, 3], [4, 5, 6]]
    nested_tia = ll_sapi.nested_num_seq_to_nested_arr(
        ll_sapi.NestedTileIdxArray, nested_tix_seq
    )
    assert ll_sapi.nested_num_arr_to_nested_num_seq(nested_tia) == nested_tix_seq


def test_mpstruct():
    d = {
        "mask_blueprint_name": "circular",
        "mask_blueprint_params": [1.0],
        "mask_blueprint_offset": [2, 2],
        "source_mask_name": "parallelogram",
        "source_mask_origin": [
            0.1,
            0.1,
        ],
        "source_mask_params": [1.0, 0.0, 0.0, 1.0],
        "source_mask_offset": [1, 1],
        "target_mask_name": "elliptical",
        "target_mask_origin": [
            2.0,
            2.0,
        ],
        "target_mask_params": [0.5, 0.4, 90.0],
        "target_mask_offset": [3, 3, 3],
    }

    mps = ll_sapi.MPStruct()
    mps.from_dict(d, PARAMS)
    assert mps.to_dict() == d and len(d) == len(ll_sapi._MPS_FIELDS)


def test_cpstruct():
    d = {
        "edge_wrap": True,
        "only_neighborhood": True,
        "allow_multiplicity": True,
        "allow_self_connections": True,
        "partition_connections": True,
        "connection_counts": 100,
        "rule": "fixed_indegree",
        "prob_df_name": "constant",
        "prob_df_params": [0.5],
        "weight_df_name": "distance",
        "weight_ufs_names": ["inverse", "max", "min"],
        "weight_ufs_params": [[], [0.0], [10.0]],
        "delay_df_name": "constant",
        "delay_df_params": [1.0],
    }

    cps = ll_sapi.CPStruct()
    cps.from_dict(d, PARAMS)
    nd = cps.to_dict()
    assert len(nd) > len(d) and len(nd) == len(ll_sapi._CPS_FIELDS)
    for k, v in d.items():
        assert nd[k] == v


def test_timer_data():
    d0 = {"": 350, "t1": 0.1, "t2": 0.2}
    d1 = {"1": [0.1, 0.2], "2": [0.3, 0.4]}

    assert (
        ll_sapi.rank_timer_data_pair_array_to_dict(
            ll_sapi.dict_to_rank_timer_data_pair_array(d0)
        )
        == d0
    )

    assert (
        ll_sapi.thread_timer_data_pair_array_to_dict(
            ll_sapi.dict_to_thread_timer_data_pair_array(d1)
        )
        == d1
    )


def node_view(indexes, coordinates):
    """A coordinates view of nodes, as the library sends it: coordinates per
    dimension and node indexes"""
    view = ll_sapi.CoordinatesViewStruct()
    view.from_positions(coordinates, point_major=False)
    view.indexes_ = ll_sapi.filled_array(ll_sapi.nix_t, indexes)
    return view


def test_node_view_round_trip():
    t = ([1, 2, 3], [[0, 12, 3], [123, 567, 132]])
    assert node_view(*t).to_tuple() == t


def test_node_view_arrays():
    t = ([1, 2, 3], [[0, 12, 3], [123, 567, 132]])
    indexes, coordinates = node_view(*t).to_np_data()
    assert indexes.shape == (3,) and coordinates.shape == (2, 3)
    assert indexes.tolist() == t[0] and coordinates.tolist() == t[1]
    # The (points, dimensions) form is a transposed view, not a copy
    assert coordinates.T.shape == (3, 2) and ll_sapi.numpy_module().shares_memory(
        coordinates.T, coordinates
    )


def test_grid_tile_vertices_map():
    grid_gen = lambda x: (
        [x, x + 1],
        [[[x + 2, x + 3], [x + 4, x + 6]], [[x + 7, x + 8], [x + 9, x + 10]]],
        [[[[x + 11, x + 12]]], [[[x + 13, x + 14]]]],
    )

    gvs = ll_sapi.GridViewStruct()
    t = grid_gen(0)
    gvs.from_tuple(2, 2, 1, 2, 1, t)
    t_test = gvs.to_tuple()
    assert t == t_test

    n_test = gvs.to_np_data()
    assert t_test[0] == n_test[0].tolist()
    assert t_test[1] == n_test[1].tolist()
    assert t_test[2] == n_test[2].tolist()


def test_grid_view_extra_values():
    # More coordinates per vertex than the dimension: the values are counted
    # before anything is written, so nothing lands past the arrays
    num_tiles = 2000
    vertices = [[[0.0, 0.0, 0.0]] * 4] * num_tiles
    leaves = [[[[0.0, 0.0, 0.0]] * 4]] * num_tiles
    gvs = ll_sapi.GridViewStruct()
    expect_error(
        ValueError,
        gvs.from_tuple,
        2,
        num_tiles,
        1,
        4,
        4,
        (list(range(num_tiles)), vertices, leaves),
        match="tile vertices",
    )
    assert gvs.num_tiles_ == 0 and not gvs.tile_vertices_
    # Heap corruption from an overflow would surface in later allocations
    junk = [bytearray(64) for _ in range(100_000)]
    gc.collect()
    assert len(junk) == 100_000


def test_dtns():
    d = {0: {0: (0, 1)}, 1: {1: (1, 1), 2: (3, 2)}}

    assert (
        ll_sapi.tiled_node_sequence_pair_array_to_dict(
            ll_sapi.dict_to_tiled_node_sequence_pair_array(d)
        )
        == d
    )


def test_dtns_empty_rank():
    # The container allows a rank without tiles: it round-trips as {}
    d = {0: {}, 1: {2: (3, 4)}, 2: {}}
    assert (
        ll_sapi.tiled_node_sequence_pair_array_to_dict(
            ll_sapi.dict_to_tiled_node_sequence_pair_array(d)
        )
        == d
    )


def test_rcis():
    gen_partition = lambda x: (
        [x, x + 4],
        [x + 1, x + 5],
        [x + 2, x + 6],
        [x + 3, x + 7],
    )
    partition_dict = {r: [gen_partition(i) for i in range(r + 1)] for r in range(10)}
    test_dict = ll_sapi.connections_view_pair_array_to_dict(
        ll_sapi.dict_to_connections_view_pair_array(partition_dict)
    )

    assert partition_dict == test_dict


def test_connections_view():
    rank_view = ll_sapi.ConnectionsViewPairArray()
    rank_view.resize(1)
    rank_view.array_[0].first_ = 10

    view = rank_view.array_[0].second_
    view.num_partitions_ = 2
    view.partition_sizes_ = (ctypes.c_size_t * 2)(2, 3)
    view.sources_ = (ctypes.POINTER(ll_sapi.conn_index_t) * 2)()
    view.targets_ = (ctypes.POINTER(ll_sapi.conn_index_t) * 2)()
    view.weights_ = (ctypes.POINTER(ll_sapi.conn_param_t) * 2)()
    view.delays_ = (ctypes.POINTER(ll_sapi.conn_param_t) * 2)()

    view.sources_[0] = (ll_sapi.conn_index_t * 2)(0, 1)
    view.targets_[0] = (ll_sapi.conn_index_t * 2)(2, 3)
    view.weights_[0] = (ll_sapi.conn_param_t * 2)(4, 5)
    view.delays_[0] = (ll_sapi.conn_param_t * 2)(6, 7)

    view.sources_[1] = (ll_sapi.conn_index_t * 3)(8, 9, 10)
    view.targets_[1] = (ll_sapi.conn_index_t * 3)(11, 12, 13)
    view.weights_[1] = (ll_sapi.conn_param_t * 3)(14, 15, 16)
    view.delays_[1] = (ll_sapi.conn_param_t * 3)(17, 18, 19)

    dict_view = ll_sapi.connections_view_pair_array_to_dict(rank_view)
    assert len(dict_view) == 1 and 10 in dict_view
    np_view = dict_view[10]
    assert len(np_view) == 2 and len(np_view[0]) == 4 and len(np_view[1]) == 4
    assert all(len(np_view[0][i]) == 2 for i in range(4)) and all(
        len(np_view[1][i]) == 3 for i in range(4)
    )

    count = 0
    sizes = (2, 3)
    for partition in range(2):
        for array in range(4):
            for index in range(sizes[partition]):
                assert np_view[partition][array][index] == count
                count += 1


def test_connection_counts():
    gen_c = lambda x, c: ([x + i for i in range(c)], [x + i for i in range(c, 2 * c)])
    t = (gen_c(0, 5), gen_c(10, 3))
    cc_view = ll_sapi.ConnectionCountsViewStruct()
    cc_view.from_tuple(t)
    assert (
        cc_view.source_ranks_
        and cc_view.incoming_counts_
        and cc_view.target_ranks_
        and cc_view.outgoing_counts_
    )

    assert cc_view.to_tuple() == t
    npd = cc_view.to_np_data()

    for direction in range(2):
        for rank_count in range(2):
            assert npd[direction][rank_count].tolist() == t[direction][rank_count]


def test_gpstruct():
    d = {
        "grid_origin": [0.0, 0.0],
        "grid_dimensions": [1, 1],
        "tile_type": "hexagon",
        "tile_side_lengths": [
            1.0,
        ],
        "tile_angular_offsets": [],
        "compute_splits": True,
        "num_splits": 0,
        "expected_total_nodes": 1,
        "expected_nodes_per_leaf": 1,
    }

    gps = ll_sapi.GPStruct()
    gps.from_dict(d, PARAMS)
    nd = gps.to_dict()

    assert d == nd and len(d) == len(ll_sapi._GPS_FIELDS)


def test_factorization():
    for base in range(0, 64, 3):
        for num_factors in range(1, 10):
            product = (1 << base) + 1
            factors = ll_sapi.balanced_factors(product, num_factors)
            assert len(factors) == num_factors and all(0 < i for i in factors)
            assert factors == sorted(factors, reverse=True)
            assert reduce(lambda x, y: x * y, factors, 1) == product


def descending_factorizations(n: int, m: int, largest: int | None = None):
    """Every way to write n as m factors, each at most the one before"""
    largest = n if largest is None else largest
    if m == 1:
        if n <= largest:
            yield [n]
        return
    for first in range(min(n, largest), 0, -1):
        if n % first == 0:
            for rest in descending_factorizations(n // first, m - 1, first):
                yield [first, *rest]


def test_balanced_factors():
    assert ll_sapi.balanced_factors(60, 3) == [5, 4, 3]
    assert ll_sapi.balanced_factors(7, 2) == [7, 1]
    assert ll_sapi.balanced_factors(1, 3) == [1, 1, 1]
    # The smallest largest factor, then the smallest second, and so on: the
    # lexicographically smallest descending factorization
    for n in range(1, 130):
        for m in (1, 2, 3):
            expected = min(descending_factorizations(n, m))
            assert ll_sapi.balanced_factors(n, m) == expected, (n, m)


def test_positions_view():
    # Point by point in, either layout out; per dimension in, the same back
    points = [[float(p), p + 1.0] for p in range(10)]
    per_dimension = [[p[0] for p in points], [p[1] for p in points]]
    c_pos = ll_sapi.CoordinatesViewStruct()
    assert c_pos.from_positions(points, point_major=True)
    assert c_pos.to_positions(point_major=True) == points
    assert c_pos.to_positions() == per_dimension
    assert not c_pos.from_positions(per_dimension)
    assert c_pos.to_positions(point_major=True) == points
    # Positions without node indexes are no view of nodes
    expect_error(ValueError, c_pos.to_tuple, match="Corrupted")
    expect_error(ValueError, c_pos.to_np_data, match="Corrupted")


def expect_error(error: type[Exception], call, *args, match: str = "", **kwargs):
    """Run call and require it to raise error with match in its message"""
    try:
        call(*args, **kwargs)
    except error as e:
        assert match in str(e), f"{match!r} not in {e!r}"
        return
    raise AssertionError(f"{call.__name__} did not raise {error.__name__} ({match})")


def test_non_ascii_strings():
    # size_ counts UTF-8 bytes plus the NUL, not characters
    for string in ("\u00e9\u00e9", "\u03c3\u2208\U0001d53c", "ascii"):
        carr = ll_sapi.str_to_carr(string)
        assert carr.size_ == len(string.encode("utf-8")) + 1, carr.size_
        assert ll_sapi.carr_to_str(carr) == string
    str_seq = ["\u00e9", "", "na\u00efve"]
    nested = ll_sapi.str_seq_to_nested_carr(str_seq)
    assert ll_sapi.nested_carr_to_str_seq(nested) == str_seq
    expect_error(ValueError, ll_sapi.str_to_carr, "a\0b", match="NUL")


def grid_params(**changes):
    d = {
        "grid_origin": [0.0, 0.0],
        "grid_dimensions": [2, 3],
        "tile_type": "rectangle",
        "tile_side_lengths": [1.0],
        "tile_angular_offsets": [],
        "compute_splits": False,
        "num_splits": 0,
        "expected_total_nodes": 0,
        "expected_nodes_per_leaf": 1,
    }
    return d | changes


def test_integer_widths():
    # The signed 32-bit fields reject values that ctypes would wrap negative,
    # and non-integers, bools included
    for name, value in (
        ("grid_dimensions", [2**31 + 5, 3]),
        ("grid_dimensions", [0.5, 3]),
        ("grid_dimensions", [True, 3]),
        ("expected_total_nodes", 2**31),
        ("expected_nodes_per_leaf", 2**31),
        ("expected_total_nodes", 0.5),
        ("num_splits", -1),
    ):
        expect_error(
            ValueError,
            ll_sapi.GPStruct().from_dict,
            grid_params(**{name: value}),
            PARAMS,
            match=name,
        )
    cps = {"rule": "fixed_indegree", "connection_counts": 2**31}
    expect_error(
        ValueError,
        ll_sapi.CPStruct().from_dict,
        cps,
        PARAMS,
        match="connection_counts",
    )
    # The largest values that fit are accepted and read back unchanged
    gps = ll_sapi.GPStruct()
    gps.from_dict(grid_params(expected_total_nodes=2**31 - 1), PARAMS)
    assert gps.to_dict()["expected_total_nodes"] == 2**31 - 1
    # int_range follows each alias' width and signedness
    for ctype in (ll_sapi.vp_t, ll_sapi.nix_t, ll_sapi.tix_t, ll_sapi.count_t):
        bits = 8 * ctypes.sizeof(ctype)
        assert ll_sapi.int_range(ctype) == range(-(1 << (bits - 1)), 1 << (bits - 1))
    for ctype in (ll_sapi.conn_index_t, ll_sapi.rng_seed_t, ctypes.c_size_t):
        assert ll_sapi.int_range(ctype) == range(1 << (8 * ctypes.sizeof(ctype)))


def test_bool_fields():
    for value in (0.5, "x", 1, None):
        expect_error(
            ValueError,
            ll_sapi.CPStruct().from_dict,
            {"rule": "fixed_indegree", "edge_wrap": value},
            PARAMS,
            match="edge_wrap",
        )


def test_parameter_messages():
    # A value of the wrong type names its parameter instead of leaking a
    # TypeError, and an unknown name lists the valid ones
    expect_error(
        ValueError,
        ll_sapi.MPStruct().from_dict,
        {"mask_blueprint_name": "circular", "mask_blueprint_params": 1.0},
        PARAMS,
        match="mask_blueprint_params",
    )
    expect_error(
        ValueError,
        ll_sapi.MPStruct().from_dict,
        {"mask_blueprint_name": "no_such_mask"},
        PARAMS,
        match=PARAMS["mask_shapes"][0],
    )
    expect_error(
        ValueError,
        ll_sapi.CPStruct().from_dict,
        {"rule": "fixed_indegree", "weight_ufs_names": "inverse"},
        PARAMS,
        match="weight_ufs_names",
    )


def test_wrapper_arguments():
    # Rejected before the wrapper's own library call (the first spatial call
    # still runs the ABI check), so no state changes
    for call, args, name in (
        (nestgpu.set_num_threads, (2**31,), "num_threads"),
        (nestgpu.set_num_threads, (0,), "num_threads"),
        (nestgpu.set_rng_seed, (2**32,), "seed"),
        (nestgpu.set_rng_seed, (-1,), "seed"),
        (nestgpu.get_spatial_connections, (-1,), "conn_index"),
        (nestgpu.get_connection_counts, (1.5,), "conn_index"),
        (nestgpu.clear_spatial_connections, (2**64,), "conn_index"),
    ):
        expect_error(ValueError, call, *args, match=name)
    expect_error(
        ValueError, nestgpu.insert_positions_in_grid, "iaf_psc_exp", None, match="empty"
    )


def test_spatial_node_seq():
    seq = ll_sapi.SpatialNodeSeq(1, 10, 0, 5)
    expect_error(AttributeError, setattr, seq, "total_length", 3)
    assert seq == ll_sapi.SpatialNodeSeq(1, 10, 0, 5) and "total_length=10" in repr(seq)


def test_empty_views():
    # Empty views keep their dtypes and shapes, so callers need no special case.
    # The library sets the grid's dimension also in an empty view; only a
    # default struct has dimension 0.
    default = ll_sapi.CoordinatesViewStruct()
    assert default.to_tuple() == ([], [])
    indexes, coordinates = default.to_np_data()
    assert indexes.shape == (0,) and indexes.dtype == ll_sapi.numpy_module().dtype(
        ll_sapi.nix_t
    )
    assert coordinates.shape == (0, 0)
    assert coordinates.dtype == ll_sapi.numpy_module().dtype(ll_sapi.space_t)

    empty = ll_sapi.CoordinatesViewStruct()
    empty.dimensions_ = 3
    assert empty.to_tuple() == ([], [[], [], []])
    assert empty.to_positions(point_major=True) == []
    indexes, coordinates = empty.to_np_data()
    assert indexes.shape == (0,) and coordinates.shape == (3, 0)

    counts = ll_sapi.ConnectionCountsViewStruct()
    assert counts.to_tuple() == (([], []), ([], []))
    for direction in counts.to_np_data():
        ranks, rank_counts = direction
        assert ranks.shape == rank_counts.shape == (0,)
        assert ranks.dtype == ll_sapi.numpy_module().dtype(ll_sapi.vp_t)

    rank_view = ll_sapi.ConnectionsViewPairArray()
    assert ll_sapi.connections_view_pair_array_to_dict(rank_view) == {}


def test_views_read_only():
    nodes = node_view([1, 2], [[0.0, 1.0], [2.0, 3.0]])
    for array in nodes.to_np_data():
        assert not array.flags.writeable
        expect_error(ValueError, array.fill, 0)


def check_from_positions():
    """The checks of from_positions, run with and without NumPy"""
    positions = ll_sapi.CoordinatesViewStruct()

    def empty():
        return positions.count_ == 0 and not positions.coordinates_

    positions.from_positions([[0.0, 1.0, 2.0]] * 4, point_major=True)
    assert positions.count_ == 4 and positions.dimensions_ == 3
    # Point by point in, stored per dimension, in the order the library reads
    points = [[float(p), p + 0.5, p + 0.25] for p in range(5)]
    assert positions.from_positions(points, point_major=True)
    assert positions.coordinates_[:15] == list(itertools.chain(*zip(*points)))
    assert positions.to_positions(point_major=True) == points
    assert not positions.from_positions(list(zip(*points)))
    assert positions.to_positions(point_major=True) == points
    # A square input reads either way: the keyword decides, and without it the
    # call raises instead of reading it transposed
    for square in ([[0.0, 1.0], [2.0, 3.0]], [[0.0, 1.0, 2.0]] * 3):
        expect_error(ValueError, positions.from_positions, square, match="point_major")
        assert empty()
    positions.from_positions([[0.0, 1.0], [2.0, 3.0]], point_major=False)
    assert positions.coordinates_[:4] == [0.0, 1.0, 2.0, 3.0]
    positions.from_positions([[0.0, 1.0], [2.0, 3.0]], point_major=True)
    assert positions.coordinates_[:4] == [0.0, 2.0, 1.0, 3.0]
    # A shape that fits only point by point needs the keyword
    expect_error(
        ValueError,
        positions.from_positions,
        [[0.0, 1.0]] * 5,
        match="point_major=True",
    )
    # 2x3 and 3x2 read per dimension (the library rejects a wrong dimension)
    positions.from_positions([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    assert positions.dimensions_ == 2 and positions.count_ == 3
    # Bad input raises ValueError and leaves the struct empty
    for bad, kwargs in (
        ([[0.0, 1.0], [2.0]], {}),
        ([[0.0, 1.0], [2.0, "x"]], {"point_major": True}),
        ([["0.0", "1.0"], ["2.0", "3.0"]], {"point_major": True}),
        ([[0.0] * 5] * 4, {}),
        ([[0.0] * 4] * 5, {"point_major": True}),
        ([1.0, 2.0], {}),
    ):
        positions.from_positions([[0.0, 1.0]] * 3, point_major=True)
        expect_error(ValueError, positions.from_positions, bad, **kwargs)
        assert empty() and positions._buffer is None, bad
    # No points: dimensions set, no pointer
    positions.from_positions([[], []])
    assert positions.dimensions_ == 2 and empty()
    # Only the mirrored fields exist
    assert not hasattr(positions, "node_count_") and not hasattr(
        positions, "coord_count_"
    )


def test_from_positions():
    check_from_positions()


def test_from_positions_without_numpy():
    saved = ll_sapi.numpy_module, ll_sapi._imported_numpy
    ll_sapi.numpy_module = ll_sapi._imported_numpy = lambda: None
    try:
        check_from_positions()
    finally:
        ll_sapi.numpy_module, ll_sapi._imported_numpy = saved


def test_numpy_imported_on_first_use():
    # A fresh interpreter: this one has imported NumPy already. Exit 3 means
    # NumPy was imported; a failed import of nestgpu exits 1 with its error.
    code = "import sys, nestgpu; sys.exit(3 if 'numpy' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode != 3, "importing nestgpu imported NumPy"
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_from_positions_arrays():
    np = ll_sapi.numpy_module()
    positions = ll_sapi.CoordinatesViewStruct()
    data_address = lambda: ctypes.addressof(positions.coordinates_.contents)
    # A float64, C-contiguous (dimensions, points) array is passed as it is,
    # also a read-only one
    per_dimension = np.arange(21.0).reshape(3, 7)
    positions.from_positions(per_dimension)
    assert positions._buffer is per_dimension
    assert data_address() == per_dimension.ctypes.data
    per_dimension.setflags(write=False)
    positions.from_positions(per_dimension)
    assert data_address() == per_dimension.ctypes.data
    # Anything else is copied once into such an array
    for other, point_major in (
        (np.arange(21.0).reshape(7, 3), True),
        (np.arange(21.0).reshape(3, 7).astype(np.float32), False),
        (np.arange(42.0).reshape(3, 14)[:, ::2], False),
    ):
        positions.from_positions(other, point_major=point_major)
        buffer = positions._buffer
        assert buffer.flags.c_contiguous and buffer.dtype == np.float64
        assert not np.shares_memory(buffer, other)
        assert data_address() == buffer.ctypes.data
        expected = other.T if point_major else other
        assert positions.to_positions() == expected.astype(np.float64).tolist()


def test_abi_layout():
    # Library side: the table the first spatial call checks
    table = nestgpu.nestgpu_api._nestgpu.get_abi_layout()
    try:
        alpa = ll_sapi.safe_ptr_deref(table)
        ll_sapi.check_abi_layout(alpa)
        # Every alias and struct of ll_sapi is in the table, with the same
        # sizes as its ctypes mirror
        layouts = ll_sapi.abi_layout_pair_array_to_dict(alpa)
        for name, ctype in ll_sapi._ABI_MIRRORS.items():
            assert layouts[name][1] == ctypes.sizeof(ctype), name

        class Swapped(ctypes.Structure):
            _fields_ = [
                ("count_", ctypes.c_size_t),
                ("dimensions_", ll_sapi.dim_t),
                ("indexes_", ctypes.POINTER(ll_sapi.nix_t)),
                ("coordinates_", ctypes.POINTER(ll_sapi.space_t)),
            ]

        # A changed alias width or field order on one side is reported by name
        for name, mirror in (
            ("vp_t", ctypes.c_int64),
            ("space_t", ctypes.c_float),
            ("CoordinatesViewStruct", Swapped),
        ):
            original = ll_sapi._ABI_MIRRORS[name]
            ll_sapi._ABI_MIRRORS[name] = mirror
            try:
                expect_error(RuntimeError, ll_sapi.check_abi_layout, alpa, match=name)
            finally:
                ll_sapi._ABI_MIRRORS[name] = original
    finally:
        nestgpu.free_gc()


def test_centered_grid_params():
    # Factors multiply back to the tile count, largest first; the tiles cover
    # the extent; the origin (center of tile 0) is the grid's center moved back
    # by half the grid's span, whatever the rotation
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dimensions, angles in ((2, ()), (2, (37.5,)), (3, ()), (3, (30, -10, 20))):
            for num_tiles in (1, 2, 6, 7, 12, 60, 64):
                extent = 3.0 * num_tiles
                params = nestgpu.centered_grid_params(
                    num_tiles, dimensions, extent, angles
                )
                factors = params["grid_dimensions"]
                assert math.prod(factors) == num_tiles
                assert factors == sorted(factors, reverse=True)
                assert factors == ll_sapi.balanced_factors(num_tiles, dimensions)
                sides = params["tile_side_lengths"]
                assert len(sides) == dimensions
                assert math.isclose(math.prod(sides) * num_tiles, extent)
                half_span = [s * (n - 1) / 2 for s, n in zip(sides, factors)]
                origin = params["grid_origin"]
                assert len(origin) == dimensions
                assert math.isclose(
                    math.hypot(*origin), math.hypot(*half_span), abs_tol=1e-12
                ), (origin, half_span)
                if not angles:
                    for o, h in zip(origin, half_span):
                        assert math.isclose(o, -h, abs_tol=1e-12), (origin, half_span)
    # Clockwise rotation, exact at 90 degrees: the offset (-h0, -h1) turns
    # into (-h1, h0)
    params = nestgpu.centered_grid_params(6, 2, 6.0, (90.0,))
    h0, h1 = (s * (n - 1) / 2 for s, n in zip(params["tile_side_lengths"], [3, 2]))
    assert params["grid_dimensions"] == [3, 2]
    assert params["grid_origin"] == [-h1, h0], (params["grid_origin"], h0, h1)
    # A prime count elongates the tiles, which warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nestgpu.centered_grid_params(7, 2, 1.0)
    assert any("elongated" in str(w.message) for w in caught)
    for args in ((0, 2, 1.0), (4, 4, 1.0), (4, 2, 0.0), (4, 2, float("inf"))):
        expect_error(ValueError, nestgpu.centered_grid_params, *args)
    expect_error(ValueError, nestgpu.centered_grid_params, 4, 2, 1.0, tile_type="box")


# Tile shapes of centered grids that need an even axis, per dimension
EVEN_AXIS_SHAPES = {
    2: ("triangle", "hexagon"),
    3: ("triangular_prism", "hexagonal_prism"),
}


def tile_size_from_lengths(tile_type: str, lengths: list) -> float:
    """The area (2D) or volume (3D) of one tile from the side lengths
    centered_grid_params returns, by the shape's formula: checks the layout's
    arithmetic without building a grid (sapi_unit_test.py measures built tiles)"""
    if tile_type in ("triangle", "triangular_prism"):
        triangle_area = lengths[0] * lengths[1] / 2
        return triangle_area * (lengths[2] if tile_type == "triangular_prism" else 1)
    assert tile_type in ("hexagon", "hexagonal_prism"), tile_type
    hexagon_area = 1.5 * math.sqrt(3) * lengths[0] ** 2
    return hexagon_area * (lengths[1] if tile_type == "hexagonal_prism" else 1)


def lattice_centroid(tile_type: str, lengths: list, position: tuple) -> list:
    """The centroid of the tile at a grid position of a grid at origin 0, not
    turned, from the lattice geometry: triangles pair into rectangles
    centered on their shared origin, the even one's centroid a sixth of the
    rectangle toward (-x, +y); odd hexagon rows are offset by half a column
    of sqrt(3) edge_length, rows are 1.5 edge_length apart; prisms stack
    along z"""
    x, y = position[:2]
    if tile_type in ("triangle", "triangular_prism"):
        x_length, y_length = lengths[:2]
        sign = -1 if x % 2 == 0 else 1
        face = [
            x_length * (x // 2) + sign * x_length / 6,
            y_length * y - sign * y_length / 6,
        ]
    else:
        column = math.sqrt(3) * lengths[0]
        face = [column * x + column / 2 * (y % 2), 1.5 * lengths[0] * y]
    return face + [lengths[-1] * position[2]] if len(position) == 3 else face


def test_centered_grid_shapes():
    # Triangles, hexagons and their prisms: an even axis, tiles covering the
    # extent, the origin minus the mean of the lattice's tile centroids, and
    # the layouts the rules choose
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dimensions, shapes in EVEN_AXIS_SHAPES.items():
            for tile_type in shapes:
                for num_tiles in (1, 2, 6, 12, 48, 64):
                    extent = 2.5 * num_tiles
                    params = nestgpu.centered_grid_params(
                        num_tiles, dimensions, extent, None, tile_type
                    )
                    grid = params["grid_dimensions"]
                    lengths = params["tile_side_lengths"]
                    assert params["tile_type"] == tile_type
                    assert math.prod(grid) == num_tiles, grid
                    even_axis = (
                        0 if tile_type in ("triangle", "triangular_prism") else 1
                    )
                    assert num_tiles == 1 or grid[even_axis] % 2 == 0, grid
                    assert math.isclose(
                        num_tiles * tile_size_from_lengths(tile_type, lengths), extent
                    ), (tile_type, num_tiles, lengths)
                    positions = itertools.product(*(range(n) for n in grid))
                    centroids = [
                        lattice_centroid(tile_type, lengths, p) for p in positions
                    ]
                    mean = [
                        sum(c[d] for c in centroids) / num_tiles
                        for d in range(dimensions)
                    ]
                    scale = extent ** (1 / dimensions)
                    for o, m in zip(params["grid_origin"], mean):
                        assert math.isclose(o, -m, abs_tol=1e-12 * scale), (
                            tile_type,
                            num_tiles,
                            params["grid_origin"],
                            mean,
                        )
                    # Turning the grid turns the origin about 0
                    angles = (37.5,) if dimensions == 2 else (30.0, -10.0, 20.0)
                    turned = nestgpu.centered_grid_params(
                        num_tiles, dimensions, extent, angles, tile_type
                    )
                    assert math.isclose(
                        math.hypot(*turned["grid_origin"]),
                        math.hypot(*params["grid_origin"]),
                        abs_tol=1e-12 * scale,
                    )
    # Clockwise rotation, exact at 90 degrees: (o0, o1) turns into (o1, -o0)
    for tile_type in EVEN_AXIS_SHAPES[2]:
        straight = nestgpu.centered_grid_params(12, 2, 3.0, None, tile_type)
        turned = nestgpu.centered_grid_params(12, 2, 3.0, (90.0,), tile_type)
        o0, o1 = straight["grid_origin"]
        assert turned["grid_origin"] == [o1, -o0], (tile_type, turned, straight)
    # Single tiles are as isotropic as the shape allows
    leg_lengths = nestgpu.centered_grid_params(1, 2, 4.5, None, "triangle")
    assert leg_lengths["tile_side_lengths"] == [3.0, 3.0]
    edge_length, height_length = nestgpu.centered_grid_params(
        1, 3, 4.5, None, "hexagonal_prism"
    )["tile_side_lengths"]
    assert math.isclose(height_length, math.sqrt(3) * edge_length)
    # Odd counts above 1 do not fit an even axis; rectangles and boxes take
    # any count (an elongated grid only warns)
    for dimensions, shapes in EVEN_AXIS_SHAPES.items():
        for tile_type in shapes:
            for num_tiles in (3, 5, 7):
                expect_error(
                    ValueError,
                    nestgpu.centered_grid_params,
                    num_tiles,
                    dimensions,
                    1.0,
                    None,
                    tile_type,
                    match="even",
                )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert nestgpu.centered_grid_params(7, 3, 1.0)["grid_dimensions"] == [7, 1, 1]
    assert any("elongated" in str(w.message) for w in caught)
    expect_error(
        ValueError,
        nestgpu.centered_grid_params,
        4,
        3,
        1.0,
        None,
        "hexagon",
        match="centered grids take",
    )


def test_hexagon_layouts():
    # Brute force over every factorization: the 2D face has the squarest
    # edge-wrap period, the prisms are the most isotropic, then have the
    # squarest face
    def period_aspect(nx, ny):
        ratio = math.sqrt(3) * nx / (1.5 * ny)
        return max(ratio, 1 / ratio)

    def hexagon_faces(face_tiles):
        """Every (nx, ny) with nx * ny = face_tiles and an even ny"""
        return [
            (face_tiles // ny, ny)
            for ny in range(2, face_tiles + 1, 2)
            if face_tiles % ny == 0
        ]

    # Rounded keys: layouts equal up to rounding tie, and the tie rules
    # (smaller ny, then smaller nz) decide
    def rounded(value):
        return round(value, 9)

    side = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for num_tiles in range(2, 130, 2):
            expected_face = min(
                hexagon_faces(num_tiles),
                key=lambda face: (rounded(period_aspect(*face)), face[1]),
            )
            grid = nestgpu.centered_grid_params(num_tiles, 2, 1.0, None, "hexagon")[
                "grid_dimensions"
            ]
            assert grid == list(expected_face), (num_tiles, grid, expected_face)

            layouts = []
            for nz in range(1, num_tiles + 1):
                if num_tiles % nz:
                    continue
                for nx, ny in hexagon_faces(num_tiles // nz):
                    edge_length = side * math.sqrt(2 / (3 * math.sqrt(3) * nx * ny))
                    ratio = (side / nz) / (math.sqrt(3) * edge_length)
                    layouts.append(
                        (
                            rounded(max(ratio, 1 / ratio)),
                            rounded(period_aspect(nx, ny)),
                            ny,
                            nz,
                            nx,
                        )
                    )
            *_, ny, nz, nx = min(layouts)
            params = nestgpu.centered_grid_params(
                num_tiles, 3, side**3, None, "hexagonal_prism"
            )
            assert params["grid_dimensions"] == [nx, ny, nz], (num_tiles, params)
    # Exact ties go to the squarer face, then the smaller y and z counts
    assert nestgpu.centered_grid_params(48, 3, 1.0, None, "hexagonal_prism")[
        "grid_dimensions"
    ] == [4, 4, 3]


def main() -> int:
    tests = [
        (name, test)
        for name, test in globals().items()
        if name.startswith("test_") and callable(test)
    ]
    if not tests:
        print("No converter tests found", file=sys.stderr)
        return 1
    failed = []
    for name, test in tests:
        try:
            test()
        except Exception:
            print(f"FAIL {name}", file=sys.stderr)
            print_exc()
            failed.append(name)
    print(
        f"{len(tests) - len(failed)}/{len(tests)} converter tests passed",
        file=sys.stderr,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
