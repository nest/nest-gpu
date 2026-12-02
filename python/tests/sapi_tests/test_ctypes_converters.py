#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

CTypes conversion bindings test for Spatial API.

Runs without pytest: python test_ctypes_converters.py (exit 0 = all passed).

Authors: JoseJVS.

"""

import ctypes
import sys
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


def test_nested_node_coord_map():
    t = (
        [
            1,
            2,
            3,
        ],
        [[0, 12, 3], [123, 567, 132]],
    )

    ncs = ll_sapi.NodesViewStruct()
    ncs.from_tuple(t)
    assert ncs.to_tuple() == t


def test_nested_node_coord_view():
    t = (
        [
            1,
            2,
            3,
        ],
        [[0, 12, 3], [123, 567, 132]],
    )

    ncs = ll_sapi.NodesViewStruct()
    ncs.from_tuple(t)
    indexes, coordinates = ncs.to_np_data()
    assert indexes.shape == (3,) and coordinates.shape == (2, 3)

    for c in range(3):
        for d in range(2):
            assert coordinates[d][c] == t[1][d][c]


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


def test_dtns():
    d = {0: {0: (0, 1)}, 1: {1: (1, 1), 2: (3, 2)}}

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
    test_dict = ll_sapi.connection_view_pair_array_to_dict(
        ll_sapi.dict_to_connection_view_pair_array(partition_dict)
    )

    assert partition_dict == test_dict


def test_connection_view():
    rank_view = ll_sapi.ConnectionViewPairArray()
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

    dict_view = ll_sapi.connection_view_pair_array_to_dict(rank_view)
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


def test_positions_view():
    gen_t = lambda x: [x, x + 1]
    pos = [gen_t(p) for p in range(10)]
    c_pos = ll_sapi.PositionViewStruct()
    c_pos.from_tuple(pos)
    assert c_pos.to_tuple() == pos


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
