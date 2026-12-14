#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Tests of the spatial functor expressions (nestgpu.spatial).

Runs without pytest and without MPI: python test_spatial.py (exit 0 = all
passed). Besides the converted parameter lists, the tests evaluate the lists
with the library's formulas (including the creators' parameter transforms) and
compare the result with the Python formula of each expression.

Authors: JoseJVS.

"""

import math
import operator
import sys
from traceback import print_exc

import nestgpu
from nestgpu import ll_sapi, spatial

# Registry names from the library, which the converted names must match
PARAMS = nestgpu.get_parameter_names()

# Displacements (dx, dy, dz) at which the semantics are compared; no component
# and no tested function argument is almost zero or at a bound threshold
DISPLACEMENTS = (
    (0.3, -1.7, 2.2),
    (-2.5, 0.4, -0.9),
    (1.1, 2.9, 0.6),
    (-0.7, -0.35, -1.45),
)


def displacement_function(name, params, displacement):
    """The library's DisplacementFunctor for name with params."""
    dx, dy, dz = displacement
    if name == "constant":
        return params[0]
    if name == "distance":
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    if name == "displacement_x":
        return dx
    if name == "displacement_y":
        return dy
    if name == "displacement_z":
        return dz
    if name == "distance_x":
        return abs(dx)
    if name == "distance_y":
        return abs(dy)
    if name == "distance_z":
        return abs(dz)
    raise AssertionError(f"Unknown displacement function {name}")


def unary_function(name, params, x):
    """The library's UnaryFunctor for name, built from the user's params by
    its creator: the exponential stores -1/beta, the Gaussian -mean and
    -1/(2 std^2)."""
    if name == "identity":
        return x
    if name == "min":
        return min(x, params[0])
    if name == "max":
        return max(x, params[0])
    if name == "lower_bound":
        return params[1] if x <= params[0] else x
    if name == "upper_bound":
        return params[1] if x >= params[0] else x
    if name == "inverse":
        return 1 / x
    if name == "factor":
        return x * params[0]
    if name == "offset":
        return x + params[0]
    if name == "exponential":
        return math.exp(x * (-1 / params[0]))
    if name == "gaussian":
        return math.exp((x - params[0]) ** 2 * (-1 / (2 * params[1] ** 2)))
    raise AssertionError(f"Unknown unary function {name}")


def evaluate(functor, displacement):
    """Evaluates the converted parameters of functor at displacement, as the
    library does: the displacement function, then each unary function."""
    params = functor.to_params("f")
    value = displacement_function(
        params["f_df_name"], params["f_df_params"], displacement
    )
    for name, uf_params in zip(params["f_ufs_names"], params["f_ufs_params"]):
        value = unary_function(name, uf_params, value)
    return value


def chain(functor):
    """The converted chain of functor as (df_name, df_params, ufs)."""
    params = functor.to_params("f")
    return (
        params["f_df_name"],
        params["f_df_params"],
        list(zip(params["f_ufs_names"], params["f_ufs_params"])),
    )


def assert_raises(exception, function, *args):
    """Asserts that function(*args) raises exception."""
    try:
        function(*args)
    except exception:
        return
    raise AssertionError(f"{function} did not raise {exception.__name__}")


def test_request_example():
    conn_params = {
        "edge_wrap": False,
        "rule": "pairwise_poisson",
        "p": spatial.exp(x=spatial.distance + 1, beta=-2) * 2,
        "weight": 4 / (1 + spatial.displacement.x * 10),
        "delay": spatial.gaussian(x=10, mean=4, std=5),
    }
    converted = {
        **conn_params["p"].to_params("prob"),
        **conn_params["weight"].to_params("weight"),
        **conn_params["delay"].to_params("delay"),
    }
    assert converted == {
        "prob_df_name": "distance",
        "prob_df_params": [],
        "prob_ufs_names": ["offset", "exponential", "factor"],
        "prob_ufs_params": [[1], [-2], [2]],
        "weight_df_name": "displacement_x",
        "weight_df_params": [],
        "weight_ufs_names": ["factor", "offset", "inverse", "factor"],
        "weight_ufs_params": [[10], [1], [], [4]],
        "delay_df_name": "constant",
        "delay_df_params": [10],
        "delay_ufs_names": ["gaussian"],
        "delay_ufs_params": [[4, 5]],
    }


def test_placeholders():
    cases = (
        (spatial.distance, "distance"),
        (spatial.displacement.x, "displacement_x"),
        (spatial.displacement.y, "displacement_y"),
        (spatial.displacement.z, "displacement_z"),
        (spatial.distance_x, "distance_x"),
        (spatial.distance_y, "distance_y"),
        (spatial.distance_z, "distance_z"),
        (abs(spatial.displacement.x), "distance_x"),
        (abs(spatial.displacement.y), "distance_y"),
        (abs(spatial.displacement.z), "distance_z"),
        (abs(spatial.distance), "distance"),
        (abs(spatial.distance_x), "distance_x"),
    )
    for functor, df_name in cases:
        assert chain(functor) == (df_name, [], []), (functor, df_name)


def test_operators():
    d = spatial.distance
    cases = (
        (d + 2, [("offset", [2])]),
        (2 + d, [("offset", [2])]),
        (d - 2, [("offset", [-2])]),
        (2 - d, [("factor", [-1]), ("offset", [2])]),
        (d * 3, [("factor", [3])]),
        (3 * d, [("factor", [3])]),
        (d / 4, [("factor", [0.25])]),
        (d / 3, [("factor", [1 / 3])]),
        (4 / d, [("inverse", []), ("factor", [4])]),
        (1 / d, [("inverse", [])]),
        (-d, [("factor", [-1])]),
        (d * 2 + 1, [("factor", [2]), ("offset", [1])]),
        ((d + 1) * 2, [("offset", [1]), ("factor", [2])]),
    )
    for functor, ufs in cases:
        assert chain(functor) == ("distance", [], ufs), (functor, ufs)


def test_functions():
    d = spatial.distance
    cases = (
        (spatial.exp(d, 2), [("exponential", [2])]),
        (spatial.gaussian(d, 1, 0.5), [("gaussian", [1, 0.5])]),
        (spatial.min(d, 3), [("min", [3])]),
        (spatial.max(d, 3), [("max", [3])]),
        (spatial.lower_bound(d, 1, 0), [("lower_bound", [1, 0])]),
        (spatial.upper_bound(d, 5, 6), [("upper_bound", [5, 6])]),
        (spatial.inverse(d), [("inverse", [])]),
    )
    for functor, ufs in cases:
        assert chain(functor) == ("distance", [], ufs), (functor, ufs)


def test_positional_and_keyword_arguments():
    d = spatial.distance
    pairs = (
        (spatial.exp(d, 2), spatial.exp(x=d, beta=2)),
        (spatial.gaussian(d, 1, 0.5), spatial.gaussian(x=d, mean=1, std=0.5)),
        (spatial.gaussian(d, 1, 0.5), spatial.gaussian(d, std=0.5, mean=1)),
        (spatial.min(d, 3), spatial.min(x=d, value=3)),
        (spatial.max(d, 3), spatial.max(x=d, value=3)),
        (
            spatial.lower_bound(d, 1, 0),
            spatial.lower_bound(x=d, threshold=1, value=0),
        ),
        (
            spatial.upper_bound(d, 5, 6),
            spatial.upper_bound(x=d, threshold=5, value=6),
        ),
        (spatial.inverse(d), spatial.inverse(x=d)),
    )
    for positional, keyword in pairs:
        assert chain(positional) == chain(keyword), (positional, keyword)


def test_numbers_as_constants():
    assert chain(spatial.exp(3, 1.5)) == ("constant", [3], [("exponential", [1.5])])
    assert chain(spatial.inverse(2.5)) == ("constant", [2.5], [("inverse", [])])
    assert chain(spatial.min(-3, 1) + 1) == (
        "constant",
        [-3],
        [("min", [1]), ("offset", [1])],
    )


def test_semantics():
    d = spatial.distance
    dx = spatial.displacement.x
    dy = spatial.displacement.y
    dz = spatial.displacement.z
    cases = (
        (d + 2, lambda x, y, z: math.dist((x, y, z), (0, 0, 0)) + 2),
        (2 - d, lambda x, y, z: 2 - math.hypot(x, y, z)),
        (2 - 3 * dx, lambda x, y, z: 2 - 3 * x),
        (dy / 4, lambda x, y, z: y / 4),
        (4 / (1 + dx * 10), lambda x, y, z: 4 / (1 + x * 10)),
        (-(dz - 1), lambda x, y, z: -(z - 1)),
        (1 / dy, lambda x, y, z: 1 / y),
        (abs(dx) * 2, lambda x, y, z: abs(x) * 2),
        (spatial.distance_y - 1, lambda x, y, z: abs(y) - 1),
        (
            spatial.exp(d + 1, beta=-2) * 2,
            lambda x, y, z: math.exp((math.hypot(x, y, z) + 1) / 2) * 2,
        ),
        (
            spatial.gaussian(dx, mean=0.5, std=1.5),
            lambda x, y, z: math.exp(-((x - 0.5) ** 2) / (2 * 1.5**2)),
        ),
        (spatial.gaussian(10, mean=4, std=5), lambda x, y, z: math.exp(-36 / 50)),
        (spatial.min(dx, 0.1), lambda x, y, z: min(x, 0.1)),
        (spatial.max(dy * 2, -0.5), lambda x, y, z: max(y * 2, -0.5)),
        (
            spatial.lower_bound(d, 2.0, 0.0),
            lambda x, y, z: 0.0 if math.hypot(x, y, z) <= 2.0 else math.hypot(x, y, z),
        ),
        (
            spatial.upper_bound(abs(dz), 1.0, 1.0),
            lambda x, y, z: 1.0 if abs(z) >= 1.0 else abs(z),
        ),
        (
            3 - 2 / (spatial.exp(abs(dx), 0.5) + 1),
            lambda x, y, z: 3 - 2 / (math.exp(-abs(x) / 0.5) + 1),
        ),
    )
    for functor, formula in cases:
        for displacement in DISPLACEMENTS:
            expected = formula(*displacement)
            value = evaluate(functor, displacement)
            assert math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-300), (
                functor,
                displacement,
                value,
                expected,
            )


def test_names_are_registered():
    d = spatial.distance
    functors = (
        d,
        spatial.displacement.x,
        spatial.displacement.y,
        spatial.displacement.z,
        spatial.distance_x,
        spatial.distance_y,
        spatial.distance_z,
        spatial.exp(1, 1),
        spatial.gaussian(d, 0, 1),
        spatial.min(d, 1),
        spatial.max(d, 1),
        spatial.lower_bound(d, 1, 0),
        spatial.upper_bound(d, 1, 0),
        spatial.inverse(d),
        2 - 3 / d,
    )
    for functor in functors:
        df_name, _, ufs = chain(functor)
        assert df_name in PARAMS["displacement_functions"], df_name
        for name, _ in ufs:
            assert name in PARAMS["unary_functions"], name


def test_combining_functors_raises():
    d = spatial.distance
    dx = spatial.displacement.x
    for operation in (operator.add, operator.sub, operator.mul, operator.truediv):
        assert_raises(TypeError, operation, d, dx)
    assert_raises(TypeError, operator.mul, d + 1, dx + 1)
    assert_raises(TypeError, spatial.exp, d, dx)
    assert_raises(TypeError, spatial.gaussian, d, dx, 1)
    assert_raises(TypeError, spatial.min, d, dx)


def test_invalid_values_raise():
    d = spatial.distance
    for value in (True, False, "2", None, 1j, [1]):
        assert_raises(TypeError, operator.add, d, value)
        assert_raises(TypeError, operator.sub, value, d)
        assert_raises(TypeError, operator.mul, d, value)
        assert_raises(TypeError, operator.truediv, value, d)
        assert_raises(TypeError, spatial.exp, d, value)
        assert_raises(TypeError, spatial.exp, value, 1)
        assert_raises(TypeError, spatial.lower_bound, d, value, 0)
        assert_raises(TypeError, spatial.lower_bound, d, 1, value)
        assert_raises(TypeError, spatial.upper_bound, d, value, 0)
        assert_raises(TypeError, spatial.upper_bound, d, 1, value)
        assert_raises(TypeError, spatial.gaussian, d, value, 1)
        assert_raises(TypeError, spatial.gaussian, d, 0, value)
        assert_raises(TypeError, spatial.min, d, value)
        assert_raises(TypeError, spatial.max, d, value)
        assert_raises(TypeError, spatial.inverse, value)
    assert_raises(ZeroDivisionError, operator.truediv, d, 0)
    assert_raises(ZeroDivisionError, operator.truediv, d, 0.0)
    assert_raises(ValueError, operator.truediv, 0, d)
    assert_raises(TypeError, abs, d + 1)
    assert_raises(TypeError, abs, spatial.exp(d, 1))
    assert_raises(TypeError, operator.pow, d, 2)
    # Wrong argument counts are Python's own TypeError
    assert_raises(TypeError, spatial.exp, d)
    assert_raises(TypeError, spatial.gaussian, d, 1)
    assert_raises(TypeError, spatial.lower_bound, d, 1)


def test_non_finite_values_pass_through():
    # NaN and infinity are rejected by the library's validators, not here
    d = spatial.distance
    assert chain(d + math.inf)[2] == [("offset", [math.inf])]
    assert math.isnan(chain(d * math.nan)[2][0][1][0])


def test_repr():
    d = spatial.distance
    dx = spatial.displacement.x
    cases = (
        (d, "distance"),
        (dx, "displacement.x"),
        (abs(dx), "distance_x"),
        (d + 1, "distance + 1"),
        (1 + d, "1 + distance"),
        (d - 1.5, "distance - 1.5"),
        (2 - d, "2 - distance"),
        (2 - (d + 1), "2 - (distance + 1)"),
        (2 - d * 3, "2 - distance * 3"),
        ((d + 1) * 2, "(distance + 1) * 2"),
        (3 * (d / 2), "3 * distance / 2"),
        (4 / (1 + dx * 10), "4 / (1 + displacement.x * 10)"),
        (4 / (dx * 10), "4 / (displacement.x * 10)"),
        (-d, "-distance"),
        (-(d + 1), "-(distance + 1)"),
        (-(-d), "-(-distance)"),
        (spatial.exp(d + 1, beta=-2) * 2, "exp(distance + 1, beta=-2) * 2"),
        (spatial.gaussian(10, mean=4, std=5), "gaussian(10, mean=4, std=5)"),
        (spatial.min(dx, 3), "min(displacement.x, 3)"),
        (spatial.lower_bound(d, 0.5, 0), "lower_bound(distance, 0.5, 0)"),
        (spatial.inverse(d), "inverse(distance)"),
    )
    for functor, text in cases:
        assert repr(functor) == text, (repr(functor), text)


def test_immutability():
    d = spatial.distance
    shifted = d + 1
    assert chain(d) == ("distance", [], [])
    scaled = shifted * 2
    assert chain(shifted) == ("distance", [], [("offset", [1])])
    assert chain(scaled) == ("distance", [], [("offset", [1]), ("factor", [2])])
    params = scaled.to_params("weight")
    params["weight_ufs_params"][0].append(99)
    params["weight_ufs_names"].append("inverse")
    assert scaled.to_params("weight") == {
        "weight_df_name": "distance",
        "weight_df_params": [],
        "weight_ufs_names": ["offset", "factor"],
        "weight_ufs_params": [[1], [2]],
    }


def test_number_types():
    d = spatial.distance
    assert chain(d + 2)[2] == [("offset", [2])]
    assert isinstance(chain(d + 2)[2][0][1][0], int)
    assert isinstance(chain(d + 2.0)[2][0][1][0], float)
    try:
        import numpy as np
    except ImportError:
        return
    for scalar in (np.float64(2), np.float32(2), np.int64(2), np.int32(2)):
        for functor in (scalar + d, d + scalar, scalar * d, scalar / d, scalar - d):
            assert isinstance(functor, spatial.Functor), (scalar, type(functor))
        assert chain(scalar + d)[2] == [("offset", [2])]
        value = chain(scalar + d)[2][0][1][0]
        assert type(value) in (int, float), type(value)


def test_exports():
    assert "min" not in spatial.__all__ and "max" not in spatial.__all__
    namespace = {}
    exec("from nestgpu.spatial import *", namespace)
    assert namespace["exp"] is spatial.exp
    assert "min" not in namespace and "max" not in namespace
    for name in spatial.__all__:
        assert hasattr(spatial, name), name


def test_expand_request_example():
    conn_params = {
        "edge_wrap": False,
        "rule": "pairwise_poisson",
        "p": spatial.exp(x=spatial.distance + 1, beta=-2) * 2,
        "weight": 4 / (1 + spatial.displacement.x * 10),
        "delay": spatial.gaussian(x=10, mean=4, std=5),
    }
    original = dict(conn_params)
    assert spatial.expand_connection_params(conn_params) == {
        "edge_wrap": False,
        "rule": "pairwise_poisson",
        "prob_df_name": "distance",
        "prob_df_params": [],
        "prob_ufs_names": ["offset", "exponential", "factor"],
        "prob_ufs_params": [[1], [-2], [2]],
        "weight_df_name": "displacement_x",
        "weight_df_params": [],
        "weight_ufs_names": ["factor", "offset", "inverse", "factor"],
        "weight_ufs_params": [[10], [1], [], [4]],
        "delay_df_name": "constant",
        "delay_df_params": [10],
        "delay_ufs_names": ["gaussian"],
        "delay_ufs_params": [[4, 5]],
    }
    # The caller's dict is not modified
    assert conn_params == original


def test_expand_numbers_and_partial_keys():
    assert spatial.expand_connection_params(
        {"weight": 2.5, "rule": "fixed_indegree"}
    ) == {
        "rule": "fixed_indegree",
        "weight_df_name": "constant",
        "weight_df_params": [2.5],
        "weight_ufs_names": [],
        "weight_ufs_params": [],
    }
    assert spatial.expand_connection_params({"delay": spatial.distance}) == {
        "delay_df_name": "distance",
        "delay_df_params": [],
        "delay_ufs_names": [],
        "delay_ufs_params": [],
    }


def test_expand_raw_keys_pass_through():
    raw = {
        "rule": "pairwise_bernoulli",
        "prob_df_name": "constant",
        "prob_df_params": [0.5],
        "weight_df_name": "distance",
        "weight_ufs_names": ["factor"],
        "weight_ufs_params": [[2]],
    }
    assert spatial.expand_connection_params(raw) == raw
    # A wrapper key for one quantity mixes with raw keys of another
    mixed = dict(raw, delay=spatial.distance + 1)
    expanded = spatial.expand_connection_params(mixed)
    assert expanded["prob_df_params"] == [0.5]
    assert expanded["delay_ufs_names"] == ["offset"]
    assert "delay" not in expanded


def test_expand_conflicts_and_bad_values_raise():
    d = spatial.distance
    for key, raw_key in (
        ("p", "prob_df_name"),
        ("p", "prob_ufs_params"),
        ("weight", "weight_df_params"),
        ("delay", "delay_ufs_names"),
    ):
        assert_raises(
            ValueError, spatial.expand_connection_params, {key: d, raw_key: []}
        )
    for value in (True, "distance", None, [1], {"df": "distance"}):
        assert_raises(TypeError, spatial.expand_connection_params, {"weight": value})


def test_expanded_params_fill_the_library_struct():
    # The library's converter accepts the expanded keys and stores the chains
    conn_params = {
        "rule": "pairwise_bernoulli",
        "p": spatial.exp(spatial.distance + 1, beta=2) * 0.5,
        "weight": 4 / (1 + spatial.displacement.x * 10),
        "delay": 1.5,
    }
    expanded = spatial.expand_connection_params(conn_params)
    cps = ll_sapi.CPStruct()
    cps.from_dict(expanded, PARAMS)
    stored = cps.to_dict()
    for key, value in expanded.items():
        stored_value = stored[key]
        if isinstance(value, list):
            stored_value = [
                list(item) if isinstance(item, (list, tuple)) else item
                for item in stored_value
            ]
        assert stored_value == value, (key, stored_value, value)


def test_compute_spatial_connections_expands_before_the_library_call():
    # Errors of the expansion are raised before any node sequence or library
    # state is used, so no population is needed
    d = spatial.distance
    assert_raises(
        ValueError,
        nestgpu.compute_spatial_connections,
        None,
        None,
        {},
        {"rule": "pairwise_bernoulli", "p": d, "prob_df_name": "distance"},
    )
    assert_raises(
        TypeError,
        nestgpu.compute_spatial_connections,
        None,
        None,
        {},
        {"rule": "pairwise_bernoulli", "weight": True},
    )


def main():
    tests = [
        (name, test)
        for name, test in globals().items()
        if name.startswith("test_") and callable(test)
    ]
    if not tests:
        print("No spatial functor tests found", file=sys.stderr)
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
        f"{len(tests) - len(failed)}/{len(tests)} spatial functor tests passed",
        file=sys.stderr,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
