#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Expressions for the probability, weight and delay of spatial connections.

A spatial connection evaluates each of these quantities with a numeric functor:
a displacement function of the source-target displacement (its length, one of
its components, or a constant), followed by unary functions applied in order.
This module builds such functors from Python expressions over placeholders and
converts them into the flat parameters of the library (see to_params):

    from nestgpu import spatial

    conn_params = {
        "rule": "pairwise_poisson",
        "p": spatial.exp(spatial.distance + 1, beta=-2) * 2,
        "weight": 4 / (1 + spatial.displacement.x * 10),
        "delay": spatial.gaussian(10, mean=4, std=5),
    }

Placeholders: distance (Euclidean length), displacement.x, .y and .z (signed
components; z only in 3D) and distance_x, distance_y and distance_z (absolute
components, also written abs(displacement.x)). A real number where a functor
is expected is a constant.

Each operation appends one or two unary functions, so an expression has exactly
one placeholder or constant. With f a functor and c a real number:

    f + c, c + f   offset c          f * c, c * f   factor c
    f - c          offset -c         f / c          factor 1/c
    c - f          factor -1, offset c
    c / f          inverse, factor c (no factor when c is 1)
    -f             factor -1

Two functors cannot be combined (f + g raises TypeError). The functions exp,
gaussian, min, max, lower_bound, upper_bound and inverse append the unary
function of the same name; their parameters reach the library unchanged and are
validated there. Constants are not folded: the library does every operation.

compute_spatial_connections accepts a functor or a real number (a constant)
under the keys "p", "weight" and "delay"; expand_connection_params replaces
them with the raw keys prob_*, weight_* and delay_*, which can still be given
directly (but not together with the wrapper key of the same quantity).

min and max shadow the builtins, so they are not exported by
"from nestgpu.spatial import *"; use spatial.min and spatial.max.

Authors: JoseJVS.

"""

import numbers
import typing

__all__ = [
    "Functor",
    "distance",
    "displacement",
    "distance_x",
    "distance_y",
    "distance_z",
    "exp",
    "gaussian",
    "lower_bound",
    "upper_bound",
    "inverse",
    "expand_connection_params",
]

# Wrapper keys of the connection parameters and the prefix of their raw keys
_FUNCTOR_KEYS = {"p": "prob", "weight": "weight", "delay": "delay"}

# Suffixes of the raw keys of one functor
_RAW_SUFFIXES = ("_df_name", "_df_params", "_ufs_names", "_ufs_params")

# Precedence of the text of a functor, to parenthesize its repr: a function
# call or a placeholder binds tightest, then products, then sums
_ATOM = 3
_PRODUCT = 2
_SUM = 1

# Displacement functions whose absolute value is another displacement function
_ABSOLUTE_DF = {
    "displacement_x": "distance_x",
    "displacement_y": "distance_y",
    "displacement_z": "distance_z",
    "distance": "distance",
    "distance_x": "distance_x",
    "distance_y": "distance_y",
    "distance_z": "distance_z",
}

# Text of the placeholders in a repr
_DF_TEXT = {
    "distance": "distance",
    "displacement_x": "displacement.x",
    "displacement_y": "displacement.y",
    "displacement_z": "displacement.z",
    "distance_x": "distance_x",
    "distance_y": "distance_y",
    "distance_z": "distance_z",
}


def _real(value: typing.Any, name: str) -> int | float:
    """Returns value as a Python int or float. Raises TypeError if it is not a
    real number; bool is rejected, as it is a number only by accident."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    return int(value) if isinstance(value, numbers.Integral) else float(value)


class Functor:
    """A numeric functor of the source-target displacement: a displacement
    function with its parameters, followed by unary functions applied in order.

    Build functors from the placeholders and functions of this module, not with
    the constructor. A functor is immutable: every operation returns a new one.
    """

    __slots__ = ("_df_name", "_df_params", "_ufs", "_text", "_precedence")

    # NumPy scalars on the left (np.float64(2) + f) defer to the reflected
    # operators instead of wrapping the functor in an object array
    __array_ufunc__ = None

    def __init__(
        self,
        df_name: str,
        df_params: tuple = (),
        ufs: tuple = (),
        text: str | None = None,
        precedence: int = _ATOM,
    ) -> None:
        self._df_name = df_name
        self._df_params = tuple(df_params)
        self._ufs = tuple(ufs)
        self._text = _DF_TEXT.get(df_name, df_name) if text is None else text
        self._precedence = precedence

    def _append(self, ufs: tuple, text: str, precedence: int) -> "Functor":
        """Returns a new functor with the unary functions ufs appended."""
        return Functor(
            self._df_name, self._df_params, self._ufs + ufs, text, precedence
        )

    def _operand(self, precedence: int) -> str:
        """The text of the functor as an operand of an operator that binds as
        tightly as precedence, parenthesized if it binds less tightly."""
        return self._text if self._precedence >= precedence else f"({self._text})"

    def to_params(self, prefix: str) -> dict:
        """Returns the flat parameters of the functor under prefix ("prob",
        "weight" or "delay"): the keys <prefix>_df_name, <prefix>_df_params,
        <prefix>_ufs_names and <prefix>_ufs_params, with new lists."""
        return {
            f"{prefix}_df_name": self._df_name,
            f"{prefix}_df_params": list(self._df_params),
            f"{prefix}_ufs_names": [name for name, _ in self._ufs],
            f"{prefix}_ufs_params": [list(params) for _, params in self._ufs],
        }

    def __repr__(self) -> str:
        return self._text

    @staticmethod
    def _functor_operand(other: typing.Any, operator: str) -> None:
        """Raises TypeError if other is a functor: one chain of unary functions
        cannot combine two displacement functions."""
        if isinstance(other, Functor):
            raise TypeError(
                f"cannot combine two spatial functors with '{operator}': a "
                "functor has one placeholder or constant; combine a functor "
                "with real numbers only"
            )

    def __add__(self, other: typing.Any) -> "Functor":
        self._functor_operand(other, "+")
        value = _real(other, "the offset")
        return self._append(
            (("offset", (value,)),), f"{self._operand(_SUM)} + {value!r}", _SUM
        )

    def __radd__(self, other: typing.Any) -> "Functor":
        value = _real(other, "the offset")
        return self._append(
            (("offset", (value,)),), f"{value!r} + {self._operand(_SUM)}", _SUM
        )

    def __sub__(self, other: typing.Any) -> "Functor":
        self._functor_operand(other, "-")
        value = _real(other, "the offset")
        return self._append(
            (("offset", (-value,)),), f"{self._operand(_SUM)} - {value!r}", _SUM
        )

    def __rsub__(self, other: typing.Any) -> "Functor":
        value = _real(other, "the offset")
        return self._append(
            (("factor", (-1,)), ("offset", (value,))),
            f"{value!r} - {self._operand(_PRODUCT)}",
            _SUM,
        )

    def __mul__(self, other: typing.Any) -> "Functor":
        self._functor_operand(other, "*")
        value = _real(other, "the factor")
        return self._append(
            (("factor", (value,)),),
            f"{self._operand(_PRODUCT)} * {value!r}",
            _PRODUCT,
        )

    def __rmul__(self, other: typing.Any) -> "Functor":
        value = _real(other, "the factor")
        return self._append(
            (("factor", (value,)),),
            f"{value!r} * {self._operand(_PRODUCT)}",
            _PRODUCT,
        )

    def __truediv__(self, other: typing.Any) -> "Functor":
        self._functor_operand(other, "/")
        value = _real(other, "the divisor")
        if value == 0:
            raise ZeroDivisionError("spatial functor divided by zero")
        # The library multiplies by the inverse, which can differ from a
        # division in the last bit
        return self._append(
            (("factor", (1 / value,)),),
            f"{self._operand(_PRODUCT)} / {value!r}",
            _PRODUCT,
        )

    def __rtruediv__(self, other: typing.Any) -> "Functor":
        value = _real(other, "the dividend")
        if value == 0:
            # The library's inverse is infinite at an almost-zero x, where
            # 0 * inf would give NaN instead of 0
            raise ValueError(
                "0 / functor is not supported: it is 0 except where the "
                "functor is almost zero, where it is NaN"
            )
        ufs = (
            (("inverse", ()),)
            if value == 1
            else (("inverse", ()), ("factor", (value,)))
        )
        return self._append(ufs, f"{value!r} / {self._operand(_ATOM)}", _PRODUCT)

    def __neg__(self) -> "Functor":
        operand = self._operand(_ATOM)
        if operand.startswith("-"):
            operand = f"({operand})"
        return self._append((("factor", (-1,)),), f"-{operand}", _PRODUCT)

    def __abs__(self) -> "Functor":
        if self._ufs:
            raise TypeError(
                "abs() applies only to a placeholder, not to a functor with "
                f"unary functions ({self._text})"
            )
        return Functor(_ABSOLUTE_DF[self._df_name])


def _functor(x: typing.Any, name: str = "x") -> Functor:
    """Returns x as a functor: a functor unchanged, a real number as a constant.
    Raises TypeError otherwise, naming x as name."""
    if isinstance(x, Functor):
        return x
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise TypeError(
            f"{name} must be a spatial functor or a real number, not {type(x).__name__}"
        )
    value = _real(x, name)
    return Functor("constant", (value,), text=repr(value))


def _call(
    x: typing.Any, name: str, params: tuple, args: str, text_name: str | None = None
) -> Functor:
    """Appends the unary function name with params to the functor of x; args is
    the text of the parameters and text_name the function's Python name in the
    repr (name if None)."""
    functor = _functor(x)
    return functor._append(
        ((name, params),),
        f"{text_name or name}({functor._text}{args})",
        _ATOM,
    )


class _Displacement:
    """The signed components of the displacement: x, y and z (3D only)."""

    __slots__ = ()

    x = Functor("displacement_x")
    y = Functor("displacement_y")
    z = Functor("displacement_z")

    def __repr__(self) -> str:
        return "displacement"


distance = Functor("distance")
"""Euclidean length of the source-target displacement."""

displacement = _Displacement()
"""Signed components of the displacement: displacement.x, .y and .z."""

distance_x = Functor("distance_x")
"""Absolute x component of the displacement."""

distance_y = Functor("distance_y")
"""Absolute y component of the displacement."""

distance_z = Functor("distance_z")
"""Absolute z component of the displacement (3D only)."""


def exp(x: typing.Any, beta: typing.Any) -> Functor:
    """exp(-x / beta), beta not almost zero (checked by the library)."""
    value = _real(beta, "beta")
    return _call(x, "exponential", (value,), f", beta={value!r}", "exp")


def gaussian(x: typing.Any, mean: typing.Any, std: typing.Any) -> Functor:
    """exp(-(x - mean)^2 / (2 std^2)), std squared not almost zero (checked by the
    library)."""
    mean_value = _real(mean, "mean")
    std_value = _real(std, "std")
    return _call(
        x,
        "gaussian",
        (mean_value, std_value),
        f", mean={mean_value!r}, std={std_value!r}",
    )


def _limit(x: typing.Any, name: str, value: typing.Any) -> Functor:
    """Appends the unary function name (min or max) with the bound value."""
    bound = _real(value, "value")
    return _call(x, name, (bound,), f", {bound!r}")


def _threshold(
    x: typing.Any, name: str, threshold: typing.Any, value: typing.Any
) -> Functor:
    """Appends the unary function name (lower_bound or upper_bound) with its
    threshold and replacement value."""
    threshold_value = _real(threshold, "threshold")
    replacement = _real(value, "value")
    return _call(
        x,
        name,
        (threshold_value, replacement),
        f", {threshold_value!r}, {replacement!r}",
    )


def min(x: typing.Any, value: typing.Any) -> Functor:  # noqa: A001
    """min(x, value)."""
    return _limit(x, "min", value)


def max(x: typing.Any, value: typing.Any) -> Functor:  # noqa: A001
    """max(x, value)."""
    return _limit(x, "max", value)


def lower_bound(x: typing.Any, threshold: typing.Any, value: typing.Any) -> Functor:
    """value if x is at most threshold (tolerant comparison), else x."""
    return _threshold(x, "lower_bound", threshold, value)


def upper_bound(x: typing.Any, threshold: typing.Any, value: typing.Any) -> Functor:
    """value if x is at least threshold (tolerant comparison), else x."""
    return _threshold(x, "upper_bound", threshold, value)


def inverse(x: typing.Any) -> Functor:
    """1 / x; infinity with the sign of x if x is almost zero."""
    return _call(x, "inverse", (), "")


def expand_connection_params(conn_params: dict) -> dict:
    """Returns a copy of conn_params with the wrapper keys "p", "weight" and
    "delay" replaced by the raw keys of their functors (prefixes "prob",
    "weight" and "delay"). Each wrapper value is a Functor or a real number,
    which becomes a constant. Other keys are copied unchanged, and conn_params
    itself is not modified.

    Raises ValueError if a wrapper key is given together with a raw key of the
    same functor, and TypeError if a wrapper value is neither a Functor nor a
    real number. Both are raised before any library call, from the arguments
    alone, so every rank raises the same error."""
    expanded = dict(conn_params)
    for key, prefix in _FUNCTOR_KEYS.items():
        if key not in expanded:
            continue
        raw_keys = [
            prefix + suffix for suffix in _RAW_SUFFIXES if prefix + suffix in expanded
        ]
        if raw_keys:
            raise ValueError(
                f'"{key}" and {", ".join(raw_keys)} both set the {prefix} '
                "functor; give either the expression or the raw keys"
            )
        value = expanded.pop(key)
        expanded.update(_functor(value, f'"{key}"').to_params(prefix))
    return expanded
