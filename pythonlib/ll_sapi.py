#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ctypes mirrors of the SAPI C++ types and converters between them and Python
objects, for the spatial wrappers of spatial_api.py.

The scalar aliases (vp_t, space_t, ...) mirror the typedefs of sapi_config.h
and the structures mirror those of api_containers.h. check_abi_layout compares
both with the library's own layout table, so a change on one side only fails
with the names of the mismatched types instead of reading wrong bytes.

The view structures (CoordinatesViewStruct, ConnectionsViewStruct,
ConnectionCountsViewStruct, GridViewStruct) convert in both directions:
from_tuple (from_positions for CoordinatesViewStruct) copies Python data into
ctypes arrays, to_tuple copies library data into lists, and to_np_data returns
read-only NumPy arrays over the library's memory without copying. NumPy is
optional: to_np_data needs it, and from_positions uses it to pass suitable
arrays without copying.

Authors: JoseJVS.

"""

import collections.abc
import ctypes
import dataclasses
import enum
import fractions
import itertools
import math
import numbers
import sys
import types
import typing
import functools


@functools.cache
def numpy_module() -> types.ModuleType | None:
    """NumPy, imported on the first call so that importing nestgpu does not
    import NumPy; None without it"""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _imported_numpy() -> types.ModuleType | None:
    """NumPy if something already imported it, else None, without importing
    it: type checks need no import, since a NumPy value exists only once
    NumPy is imported"""
    return sys.modules.get("numpy")


vp_t: typing.TypeAlias = ctypes.c_int32
nix_t: typing.TypeAlias = ctypes.c_int32
lnix_t: typing.TypeAlias = ctypes.c_int64
tix_t: typing.TypeAlias = ctypes.c_int32
dim_t: typing.TypeAlias = ctypes.c_uint8
split_t: typing.TypeAlias = ctypes.c_uint8
count_t: typing.TypeAlias = ctypes.c_int32
space_t: typing.TypeAlias = ctypes.c_double
conn_index_t: typing.TypeAlias = ctypes.c_uint32
conn_param_t: typing.TypeAlias = ctypes.c_float
rng_seed_t: typing.TypeAlias = ctypes.c_uint32
CData: typing.TypeAlias = ctypes._SimpleCData | ctypes.Structure | ctypes._Pointer


@dataclasses.dataclass(frozen=True, slots=True)
class SpatialNodeSeq:
    """A population of a spatial grid: its index in the spatial manager, its
    total size and the local NodeSeq range (None on ranks without nodes).
    Immutable: assigning a field raises AttributeError."""

    spatial_index: int
    total_length: int
    local_index: int | None = None
    local_length: int | None = None


def np_view(ptr: ctypes._Pointer, shape: typing.Tuple[int, ...]) -> typing.Any:
    """Read-only NumPy array of shape over the C array at ptr, typed as ptr's
    ctypes type, without copying: the library owns the memory, so writes
    would change its results. A shape without elements gives an empty array
    of that type and shape (ptr may then be null)."""
    np = numpy_module()
    if 0 in shape:
        view = np.empty(shape, dtype=np.dtype(ptr._type_))
    else:
        check_ptr(ptr)
        view = np.ctypeslib.as_array(ptr, shape)
    view.setflags(write=False)
    return view


def num_ptr_to_list(ptr: ctypes._Pointer, count: int) -> list:
    """The first count values at ptr (ptr may be null when count is 0)"""
    return ptr[:count] if count else []


def nested_lists(flat: list, shape: typing.Tuple[int, ...]) -> list:
    """flat as nested lists of shape, with flat in row-major order (the last
    index varies fastest), as the library stores its arrays, e.g. a slice of a
    ctypes array for shape (tiles, vertices, dimensions).

    The result equals np.array(flat).reshape(shape).tolist() without needing
    NumPy, and the element types stay unchanged. A zero inner dimension gives
    empty lists. Each nesting level copies its slices, so the cost is about
    (len(shape) - 1) * len(flat) copied values.

    The shape encodes the layout of flat: coordinates are stored per
    dimension, so their shape is (dimensions, points); grid vertices are
    stored point by point, so theirs is (tiles, vertices, dimensions).
    """
    if len(shape) == 1:
        return flat
    step = math.prod(shape[1:])
    return [
        nested_lists(flat[i * step : (i + 1) * step], shape[1:])
        for i in range(shape[0])
    ]


def check_count_ptrs(count: int, ptrs: typing.Sequence[typing.Any], what: str) -> None:
    """Raise unless every pointer is set exactly when count is positive"""
    set_ptrs = [bool(p) for p in ptrs]
    if not (all(set_ptrs) == any(set_ptrs) == (0 < count)):
        raise ValueError(f"Corrupted {what}")


def filled_array(
    ctype: type[CData], values: typing.Iterable[typing.Any]
) -> ctypes.Array:
    """A ctypes array of ctype holding values, filled by one slice assignment
    (faster than the array constructor or an element loop) that converts each
    value as an item assignment would: integers wrap, and a value ctype
    cannot hold raises TypeError. Values that are not an indexable sequence
    (sets, generators) are collected into a tuple first."""
    numpy = _imported_numpy()
    if not isinstance(values, (list, tuple, range)) and not (
        numpy is not None and isinstance(values, numpy.ndarray)
    ):
        values = tuple(values)
    array = (ctype * len(values))()
    array[:] = values
    return array


def filled_array_of(
    ctype: type[CData], values: typing.Iterable[typing.Any], count: int, what: str
) -> ctypes.Array:
    """filled_array, but ValueError naming what unless there are exactly
    count values"""
    array = filled_array(ctype, values)
    if len(array) != count:
        raise ValueError(f"Invalid {what}: {len(array)} values, expected {count}")
    return array


def positions_point_major(
    shape: typing.Tuple[int, int], point_major: bool | None
) -> bool:
    """Whether positions of shape (rows, columns) are read point by point:
    point_major when given, otherwise per dimension. Without point_major,
    raises ValueError for a square shape of 2 or 3 (as many points as
    dimensions, which reads either way, e.g. [[x1, y1], [x2, y2]]) and for a
    shape that fits only point by point."""
    if point_major is not None:
        return bool(point_major)
    rows, columns = shape
    if rows == columns and rows in (2, 3):
        raise ValueError(
            f"Ambiguous positions: {rows} points of {rows} coordinates read the "
            "same per dimension and point by point; pass point_major=True or "
            "point_major=False"
        )
    if rows not in (2, 3) and columns in (2, 3):
        raise ValueError(
            f"Positions of shape ({rows}, {columns}) are point by point; pass "
            "point_major=True"
        )
    return False


class CoordinatesViewStruct(ctypes.Structure):
    """Mirror of the library's coordinates view: positions, with their node
    indexes for nodes. coordinates_ holds dimensions_ * count_ values stored
    per dimension (every x, then every y, then every z), so as an array it
    has shape (dimensions, points); indexes_ is set only for nodes. A view
    without points has count_ 0 and null pointers; the library sets
    dimensions_ also then."""

    _fields_ = [
        ("dimensions_", dim_t),
        ("count_", ctypes.c_size_t),
        ("indexes_", ctypes.POINTER(nix_t)),
        ("coordinates_", ctypes.POINTER(space_t)),
    ]

    def from_positions(
        self, positions: typing.Any, point_major: bool | None = None
    ) -> bool:
        """Fill with positions without node indexes, stored per dimension,
        and return whether they were read point by point.

        positions is a two-dimensional sequence or NumPy array, per dimension
        ([xs, ys(, zs)], shape (dimensions, points)) with point_major False,
        or point by point ([[x, y(, z)], ...], shape (points, dimensions))
        with point_major True. Without point_major (None) it is read per
        dimension, and ValueError is raised for an input that fits only point
        by point and for one with as many points as dimensions (2 points in
        2D, 3 in 3D), which would otherwise be read transposed without any
        error (see positions_point_major).

        With NumPy, a C-contiguous float64 array of shape (dimensions, points)
        is passed without copying; any other input is copied once into such
        an array (by NumPy in C, or by ctypes without NumPy). The struct keeps
        the buffer alive as _buffer, a Python attribute that a copy of the
        struct does not carry: pass the struct itself to the library, which
        copies the positions during the call that reads them. Raises
        ValueError for a ragged, non-numeric or not two-dimensional input and
        for a dimension count other than 2 or 3. On an error the struct is
        left empty.
        """
        self.dimensions_ = 0
        self.count_ = 0
        self.indexes_ = None
        self.coordinates_ = None
        self._buffer = None
        np = numpy_module()
        if np is not None:
            try:
                array = np.asarray(positions)
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid positions: {e}") from e
            # Numbers only, as without NumPy: no strings parsed as numbers
            if array.dtype.kind not in "biuf":
                raise ValueError(f"Invalid positions: values of type {array.dtype}")
            array = np.asarray(array, dtype=np.dtype(space_t))
            if array.ndim != 2:
                raise ValueError(
                    "Invalid positions: expected two dimensions of nesting"
                )
            shape = array.shape
        else:
            try:
                rows = [list(row) for row in positions]
            except TypeError as e:
                raise ValueError(f"Invalid positions: {e}") from e
            if len(rows) < 1 or len({len(row) for row in rows}) != 1:
                raise ValueError("Invalid positions: empty or ragged sequence")
            shape = (len(rows), len(rows[0]))

        point_major = positions_point_major(shape, point_major)
        dimensions, count = reversed(shape) if point_major else shape
        if dimensions not in (2, 3):
            raise ValueError(
                f"Invalid positions: {dimensions} coordinates per point, "
                "expected 2 or 3"
            )

        if np is not None:
            buffer = np.ascontiguousarray(array.T if point_major else array)
            pointer = buffer.ctypes.data_as(ctypes.POINTER(space_t)) if count else None
        else:
            values = itertools.chain.from_iterable(zip(*rows) if point_major else rows)
            try:
                buffer = filled_array_of(
                    space_t, values, dimensions * count, "positions"
                )
            except TypeError as e:
                raise ValueError(f"Invalid positions: {e}") from e
            pointer = buffer if count else None
        self.dimensions_ = dimensions
        self.count_ = count
        self.coordinates_ = pointer
        self._buffer = buffer
        return point_major

    def _check(self, nodes: bool = False) -> None:
        """Raise ValueError unless the struct is consistent, and with nodes
        unless it has node indexes for its points"""
        if (
            (0 < self.count_ and self.dimensions_ not in (2, 3))
            or (bool(self.indexes_) and self.count_ < 1)
            or (nodes and 0 < self.count_ and not self.indexes_)
        ):
            raise ValueError("Corrupted CoordinatesViewStruct")
        check_count_ptrs(self.count_, (self.coordinates_,), "CoordinatesViewStruct")

    def to_positions(
        self, point_major: bool = False
    ) -> typing.List[typing.List[float]]:
        """Copy the coordinates to lists: one list per dimension, each count_
        long, or with point_major one [x, y(, z)] list per point. Without
        points: one empty list per dimension, or []."""
        self._check()
        rows = nested_lists(
            num_ptr_to_list(self.coordinates_, self.dimensions_ * self.count_),
            (self.dimensions_, self.count_),
        )
        return [list(point) for point in zip(*rows)] if point_major else rows

    def to_tuple(
        self,
    ) -> typing.Tuple[
        typing.List[int],
        typing.List[typing.List[float]],
    ]:
        """Copy a view of nodes to (indexes, coordinates) lists: the node
        indexes and the coordinates per dimension, with coordinates[d][i] the
        coordinate d of node i (see to_positions). Raises ValueError for
        points without node indexes."""
        self._check(nodes=True)
        return num_ptr_to_list(self.indexes_, self.count_), self.to_positions()

    def to_np_data(self) -> tuple:
        """Read-only NumPy views (indexes, coordinates) of a view of nodes,
        of shapes (nodes,) and (dimensions, nodes), over the library's memory
        without copying: they are valid as long as the library keeps that
        memory (see the view_ wrappers of spatial_api). Without nodes,
        coordinates has shape (dimensions, 0). The transpose, coordinates.T,
        is a (nodes, dimensions) view, also without copying. Raises
        ValueError for points without node indexes."""
        if numpy_module() is None:
            raise RuntimeError("Cannot create coordinate views without Numpy")
        self._check(nodes=True)
        return np_view(self.indexes_, (self.count_,)), np_view(
            self.coordinates_, (self.dimensions_, self.count_)
        )


class ConnectionsViewStruct(ctypes.Structure):
    """Mirror of the library's connections view: partitions of connections,
    each with equally long source, target, weight and delay arrays
    (partition_sizes_[i] entries). sources_, targets_, weights_ and delays_
    hold one array pointer per partition. A view without partitions has
    num_partitions_ 0 and null pointers."""

    _fields_ = [
        ("num_partitions_", ctypes.c_size_t),
        ("partition_sizes_", ctypes.POINTER(ctypes.c_size_t)),
        ("sources_", ctypes.POINTER(ctypes.POINTER(conn_index_t))),
        ("targets_", ctypes.POINTER(ctypes.POINTER(conn_index_t))),
        ("weights_", ctypes.POINTER(ctypes.POINTER(conn_param_t))),
        ("delays_", ctypes.POINTER(ctypes.POINTER(conn_param_t))),
    ]

    def from_tuple(
        self,
        t: typing.Sequence[
            typing.Tuple[
                typing.Sequence[int],
                typing.Sequence[int],
                typing.Sequence[float],
                typing.Sequence[float],
            ]
        ],
    ) -> None:
        """Fill from a sequence of partitions (sources, targets, weights,
        delays): four equally long, non-empty sequences each, copied into
        ctypes arrays. An empty sequence gives an empty struct; an invalid
        partition raises ValueError, an element ctypes cannot convert raises
        TypeError. The struct is left empty on any error."""
        num_partitions = len(t)
        if num_partitions < 1:
            self.num_partitions_ = 0
            self.partition_sizes_ = None
            self.sources_ = None
            self.targets_ = None
            self.weights_ = None
            self.delays_ = None
            return

        try:
            self.num_partitions_ = num_partitions
            self.partition_sizes_ = (ctypes.c_size_t * num_partitions)()
            self.sources_ = (ctypes.POINTER(conn_index_t) * num_partitions)()
            self.targets_ = (ctypes.POINTER(conn_index_t) * num_partitions)()
            self.weights_ = (ctypes.POINTER(conn_param_t) * num_partitions)()
            self.delays_ = (ctypes.POINTER(conn_param_t) * num_partitions)()

            for i, partition in enumerate(t):
                if len(partition) != 4:
                    raise ValueError("Invalid connection partition sequence")

                partition_size = len(partition[0])
                if partition_size < 1 or any(
                    len(p) != partition_size for p in partition
                ):
                    raise ValueError("Invalid connection partition sequence")

                self.partition_sizes_[i] = partition_size
                p_sources, p_targets, p_weights, p_delays = partition
                self.sources_[i] = filled_array(conn_index_t, p_sources)
                self.targets_[i] = filled_array(conn_index_t, p_targets)
                self.weights_[i] = filled_array(conn_param_t, p_weights)
                self.delays_[i] = filled_array(conn_param_t, p_delays)

        except Exception as e:
            self.num_partitions_ = 0
            self.partition_sizes_ = None
            self.sources_ = None
            self.targets_ = None
            self.weights_ = None
            self.delays_ = None
            raise e

    def _check_pointers(self) -> None:
        check_count_ptrs(
            self.num_partitions_,
            (
                self.partition_sizes_,
                self.sources_,
                self.targets_,
                self.weights_,
                self.delays_,
            ),
            "ConnectionsViewStruct",
        )

    def _partitions(self) -> typing.List[typing.Tuple[int, tuple]]:
        """Each partition's size and its source, target, weight and delay
        pointers, after the consistency checks"""
        self._check_pointers()
        partitions = []
        for i in range(self.num_partitions_):
            arrays = (
                self.sources_[i],
                self.targets_[i],
                self.weights_[i],
                self.delays_[i],
            )
            for array in arrays:
                check_ptr(array)
            if self.partition_sizes_[i] < 1:
                raise ValueError("Corrupted partition size")
            partitions.append((self.partition_sizes_[i], arrays))
        return partitions

    def to_tuple(
        self,
    ) -> typing.List[
        typing.Tuple[
            typing.List[int],
            typing.List[int],
            typing.List[float],
            typing.List[float],
        ]
    ]:
        """Copy to a list with one (sources, targets, weights, delays) tuple
        of lists per partition"""
        return [
            tuple(array[:size] for array in arrays)
            for size, arrays in self._partitions()
        ]

    def to_np_data(self) -> typing.List[tuple]:
        """A list with one (sources, targets, weights, delays) tuple of
        read-only 1-D NumPy views per partition, over the library's memory
        without copying: they are valid as long as the library keeps that
        memory."""
        if numpy_module() is None:
            raise RuntimeError("Cannot create connection views without Numpy")
        return [
            tuple(np_view(array, (size,)) for array in arrays)
            for size, arrays in self._partitions()
        ]


class ConnectionCountsViewStruct(ctypes.Structure):
    """Mirror of the library's connection counts: for each rank the local
    rank receives connections from (source_ranks_, incoming_counts_,
    incoming_ranks_ entries) and for each rank it sends connections to
    (target_ranks_, outgoing_counts_, outgoing_ranks_ entries), the number
    of connections."""

    _fields_ = [
        ("incoming_ranks_", ctypes.c_size_t),
        ("outgoing_ranks_", ctypes.c_size_t),
        ("source_ranks_", ctypes.POINTER(vp_t)),
        ("incoming_counts_", ctypes.POINTER(ctypes.c_size_t)),
        ("target_ranks_", ctypes.POINTER(vp_t)),
        ("outgoing_counts_", ctypes.POINTER(ctypes.c_size_t)),
    ]

    def from_tuple(
        self,
        t: typing.Tuple[
            typing.Tuple[typing.Sequence[int], typing.Sequence[int]],
            typing.Tuple[typing.Sequence[int], typing.Sequence[int]],
        ],
    ) -> None:
        """Fill from ((source_ranks, incoming_counts), (target_ranks,
        outgoing_counts)); each pair holds two equally long sequences, which
        may be empty. A wrong structure raises ValueError, an element ctypes
        cannot convert raises TypeError."""
        if len(t) != 2 or len(t[0]) != 2 or len(t[1]) != 2:
            raise ValueError("Invalid connection count tuple")

        incoming_ranks = len(t[0][0])
        outgoing_ranks = len(t[1][0])
        if len(t[0][1]) != incoming_ranks or len(t[1][1]) != outgoing_ranks:
            raise ValueError("Invalid connection count tuple")

        if 0 < incoming_ranks:
            try:
                self.incoming_ranks_ = incoming_ranks
                self.source_ranks_ = filled_array(vp_t, t[0][0])
                self.incoming_counts_ = filled_array(ctypes.c_size_t, t[0][1])

            except Exception as e:
                self.incoming_ranks_ = 0
                self.source_ranks_ = None
                self.incoming_counts_ = None
                raise e
        else:
            self.incoming_ranks_ = 0
            self.source_ranks_ = None
            self.incoming_counts_ = None

        if 0 < outgoing_ranks:
            try:
                self.outgoing_ranks_ = outgoing_ranks
                self.target_ranks_ = filled_array(vp_t, t[1][0])
                self.outgoing_counts_ = filled_array(ctypes.c_size_t, t[1][1])

            except Exception as e:
                self.outgoing_ranks_ = 0
                self.target_ranks_ = None
                self.outgoing_counts_ = None
                raise e
        else:
            self.outgoing_ranks_ = 0
            self.target_ranks_ = None
            self.outgoing_counts_ = None

    def _check_pointers(self) -> None:
        for count, ptrs in (
            (self.incoming_ranks_, (self.source_ranks_, self.incoming_counts_)),
            (self.outgoing_ranks_, (self.target_ranks_, self.outgoing_counts_)),
        ):
            check_count_ptrs(count, ptrs, "connection count view")

    def to_tuple(
        self,
    ) -> typing.Tuple[
        typing.Tuple[typing.List[int], typing.List[int]],
        typing.Tuple[typing.List[int], typing.List[int]],
    ]:
        """Copy to ((source_ranks, incoming_counts), (target_ranks,
        outgoing_counts)) as lists of ints"""
        self._check_pointers()
        return (
            (
                num_ptr_to_list(self.source_ranks_, self.incoming_ranks_),
                num_ptr_to_list(self.incoming_counts_, self.incoming_ranks_),
            ),
            (
                num_ptr_to_list(self.target_ranks_, self.outgoing_ranks_),
                num_ptr_to_list(self.outgoing_counts_, self.outgoing_ranks_),
            ),
        )

    def to_np_data(self) -> typing.Tuple[tuple, tuple]:
        """The same pairs as to_tuple as read-only 1-D NumPy views over the
        library's memory without copying: they are valid as long as the
        library keeps that memory. Empty ones are empty arrays of the same
        dtypes."""
        if numpy_module() is None:
            raise RuntimeError("Cannot create connection views without Numpy")

        self._check_pointers()
        return (
            (
                np_view(self.source_ranks_, (self.incoming_ranks_,)),
                np_view(self.incoming_counts_, (self.incoming_ranks_,)),
            ),
            (
                np_view(self.target_ranks_, (self.outgoing_ranks_,)),
                np_view(self.outgoing_counts_, (self.outgoing_ranks_,)),
            ),
        )


class GridViewStruct(ctypes.Structure):
    """Mirror of the library's tile grid view: for each of num_tiles_ tiles
    its index, its vertices_per_tile_ vertices and its leaves_per_tile_
    leaves of vertices_per_leaf_ vertices each, with dimensions_ coordinates
    per vertex. tile_vertices_ has shape (tiles, vertices per tile,
    dimensions) and leaf_vertices_ (tiles, leaves per tile, vertices per
    leaf, dimensions), both row-major: point by point, the form polygon
    plotting takes (unlike the per-dimension CoordinatesViewStruct). On an
    unsplit grid every tile is its own only leaf, and leaf_vertices_ points
    at tile_vertices_."""

    _fields_ = [
        ("dimensions_", dim_t),
        ("num_tiles_", ctypes.c_size_t),
        ("leaves_per_tile_", ctypes.c_size_t),
        ("vertices_per_tile_", ctypes.c_size_t),
        ("vertices_per_leaf_", ctypes.c_size_t),
        ("tile_indexes_", ctypes.POINTER(tix_t)),
        ("tile_vertices_", ctypes.POINTER(space_t)),
        ("leaf_vertices_", ctypes.POINTER(space_t)),
    ]

    def from_tuple(
        self,
        dimensions: int,
        num_tiles: int,
        leaves_per_tile: int,
        vertices_per_tile: int,
        vertices_per_leaf: int,
        t: typing.Tuple[
            typing.Sequence[int],
            typing.Sequence[typing.Sequence[typing.Sequence[float]]],
            typing.Sequence[typing.Sequence[typing.Sequence[typing.Sequence[float]]]],
        ],
    ) -> None:
        """Fill from the sizes and (tile_indexes, tile_vertices,
        leaf_vertices), nested as in the shapes of the class docstring, with
        one entry per tile in each. Sizes that are all zero with a non-empty
        tuple (e.g. ([], [], [])) give an empty struct; only some of them
        zero, or a tuple not matching the sizes, raises ValueError. The struct
        is reset only when an error occurs while copying; validation errors
        leave it unchanged."""
        sizes = (
            dimensions,
            num_tiles,
            leaves_per_tile,
            vertices_per_tile,
            vertices_per_leaf,
        )
        if all(s < 1 for s in sizes):
            if len(t) < 1:
                raise ValueError("Invalid grid vertices tuple")
            self.dimensions_ = 0
            self.num_tiles_ = 0
            self.leaves_per_tile_ = 0
            self.vertices_per_tile_ = 0
            self.vertices_per_leaf_ = 0
            self.tile_indexes_ = None
            self.tile_vertices_ = None
            self.leaf_vertices_ = None
            return

        elif any(s < 1 for s in sizes):
            raise ValueError("Invalid sizes for grid vertex conversion")

        elif len(t) != 3:
            raise ValueError("Invalid grid vertices tuple")

        total_tile_size = num_tiles * vertices_per_tile * dimensions
        total_leaf_size = num_tiles * leaves_per_tile * vertices_per_leaf * dimensions

        if (0 < total_leaf_size) != (0 < total_tile_size):
            raise ValueError("Invalid sizes for grid vertex conversion")

        if any(len(t[i]) != num_tiles for i in range(3)):
            raise ValueError("Invalid grid vertices tuple")

        try:
            self.dimensions_ = dimensions
            self.num_tiles_ = num_tiles
            self.leaves_per_tile_ = leaves_per_tile
            self.vertices_per_tile_ = vertices_per_tile
            self.vertices_per_leaf_ = vertices_per_leaf
            flatten = itertools.chain.from_iterable
            self.tile_indexes_ = filled_array_of(tix_t, t[0], num_tiles, "tile indexes")
            self.tile_vertices_ = filled_array_of(
                space_t, flatten(flatten(t[1])), total_tile_size, "tile vertices"
            )
            self.leaf_vertices_ = filled_array_of(
                space_t,
                flatten(flatten(flatten(t[2]))),
                total_leaf_size,
                "leaf vertices",
            )

        except Exception as e:
            self.dimensions_ = 0
            self.num_tiles_ = 0
            self.leaves_per_tile_ = 0
            self.vertices_per_tile_ = 0
            self.vertices_per_leaf_ = 0
            self.tile_indexes_ = None
            self.tile_vertices_ = None
            self.leaf_vertices_ = None
            raise e

    def to_tuple(
        self,
    ) -> typing.Tuple[
        typing.List[int],
        typing.List[typing.List[typing.List[float]]],
        typing.List[typing.List[typing.List[typing.List[float]]]],
    ]:
        """Copy to (tile_indexes, tile_vertices, leaf_vertices) as nested
        lists with the shapes of the class docstring; ([], [], []) if empty"""
        total_tile_size = self.num_tiles_ * self.vertices_per_tile_ * self.dimensions_
        total_leaf_size = (
            self.num_tiles_
            * self.leaves_per_tile_
            * self.vertices_per_leaf_
            * self.dimensions_
        )

        if (0 < total_leaf_size) != (0 < total_tile_size):
            raise ValueError("Corrupted GridViewStruct")

        check_count_ptrs(
            total_tile_size,
            (self.tile_indexes_, self.tile_vertices_, self.leaf_vertices_),
            "GridViewStruct",
        )
        if total_tile_size < 1:
            return [], [], []

        return (
            self.tile_indexes_[: self.num_tiles_],
            nested_lists(
                self.tile_vertices_[:total_tile_size],
                (self.num_tiles_, self.vertices_per_tile_, self.dimensions_),
            ),
            nested_lists(
                self.leaf_vertices_[:total_leaf_size],
                (
                    self.num_tiles_,
                    self.leaves_per_tile_,
                    self.vertices_per_leaf_,
                    self.dimensions_,
                ),
            ),
        )

    def to_np_data(self) -> tuple:
        """Read-only NumPy views (tile_indexes, tile_vertices, leaf_vertices)
        of shapes (tiles,) and those of the class docstring, over the
        library's memory without copying: they are valid as long as the
        library keeps that memory. An empty grid gives empty arrays of the
        same dtypes. tile_vertices goes to Matplotlib's PolyCollection as it
        is."""
        if numpy_module() is None:
            raise RuntimeError("Cannot create grid views without Numpy")

        total_tile_size = self.num_tiles_ * self.vertices_per_tile_ * self.dimensions_
        total_leaf_size = (
            self.num_tiles_
            * self.leaves_per_tile_
            * self.vertices_per_leaf_
            * self.dimensions_
        )

        if (0 < total_leaf_size) != (0 < total_tile_size):
            raise ValueError("Corrupted GridViewStruct")

        check_count_ptrs(
            total_tile_size,
            (self.tile_indexes_, self.tile_vertices_, self.leaf_vertices_),
            "GridViewStruct",
        )

        return (
            np_view(self.tile_indexes_, (self.num_tiles_,)),
            np_view(
                self.tile_vertices_,
                (self.num_tiles_, self.vertices_per_tile_, self.dimensions_),
            ),
            np_view(
                self.leaf_vertices_,
                (
                    self.num_tiles_,
                    self.leaves_per_tile_,
                    self.vertices_per_leaf_,
                    self.dimensions_,
                ),
            ),
        )


def pair_template(t0: type[CData], t1: type[CData]) -> type[ctypes.Structure]:
    """A structure of two fields, first_ and second_, like std::pair"""

    class PairT(ctypes.Structure):
        _fields_ = [("first_", t0), ("second_", t1)]

    return PairT


def triplet_template(
    t0: type[CData],
    t1: type[CData],
    t2: type[CData],
) -> type[ctypes.Structure]:
    """A structure of three fields, first_, second_ and third_"""

    class TripletT(ctypes.Structure):
        _fields_ = [("first_", t0), ("second_", t1), ("third_", t2)]

    return TripletT


def array_template(t: type[CData]) -> type[ctypes.Structure]:
    """A structure of size_ and a pointer array_ to that many elements of t,
    as the library's ArrayT; an empty array has a null array_"""

    class ArrayT(ctypes.Structure):
        _fields_ = [("size_", ctypes.c_size_t), ("array_", ctypes.POINTER(t))]
        array_type: type[CData] = t

        def resize(self, size: int) -> None:
            if size < 0:
                raise ValueError("Incorrect resize size")
            self.size_ = ctypes.c_size_t(size)
            self.array_ = None
            if size > 0:
                self.array_ = (self.array_type * size)()

    return ArrayT


def pair_array_template(k: type[CData], v: type[CData]) -> type[ctypes.Structure]:
    """An array of (first_, second_) pairs of types k and v, i.e. a dict
    in the library's containers"""
    return array_template(pair_template(k, v))


OptionalIndex = pair_template(ctypes.c_bool, ctypes.c_size_t)
SpatialNodeSequence = triplet_template(ctypes.c_size_t, nix_t, nix_t)
CharArray = array_template(ctypes.c_char)
SpaceTArray = array_template(space_t)
TileIdxArray = array_template(tix_t)
NodeIdxArray = array_template(nix_t)

NestedCharArray = array_template(CharArray)
NestedSpaceTArray = array_template(SpaceTArray)
NestedTileIdxArray = array_template(TileIdxArray)

TiledNodeSequencePairArray = pair_array_template(
    vp_t, pair_array_template(tix_t, pair_template(nix_t, nix_t))
)

DoubleArray = array_template(ctypes.c_double)
RankTimerDataPairArray = pair_array_template(CharArray, ctypes.c_double)
ThreadTimerDataPairArray = pair_array_template(CharArray, DoubleArray)
RecordedTimesArrayPair = pair_template(RankTimerDataPairArray, ThreadTimerDataPairArray)

ConnectionsViewPairArray = pair_array_template(
    vp_t,
    ConnectionsViewStruct,
)
RemoteConnectionsViewPair = pair_template(
    ConnectionsViewPairArray, ConnectionsViewPairArray
)

ParameterNamesPairArray = pair_array_template(CharArray, NestedCharArray)

SizeTArray = array_template(ctypes.c_size_t)
NodeGenerationResult = pair_template(ctypes.c_bool, SpatialNodeSequence)
NodeInsertionResult = triplet_template(
    ctypes.c_bool, SpatialNodeSequence, ctypes.POINTER(CoordinatesViewStruct)
)
AbiLayoutPairArray = pair_array_template(CharArray, SizeTArray)


def check_bool(b_val: ctypes.c_bool) -> None:
    """Raise ValueError if a library call returned false"""
    if not b_val:
        raise ValueError("The library call reported a failure")


def check_ptr(ptr: ctypes._Pointer) -> None:
    """Raise ValueError if ptr is null"""
    if not bool(ptr):
        raise ValueError("Unexpected null pointer")


def str_to_carr(string: str) -> ctypes.Structure:
    """UTF-8 bytes plus the terminating NUL, which size_ counts"""
    encoded = string.encode("utf-8", "strict")
    if b"\0" in encoded:
        raise ValueError(f"Strings passed to the library cannot hold NUL: {string!r}")
    ca = CharArray()
    ca.size_ = len(encoded) + 1
    ca.array_ = ctypes.create_string_buffer(encoded)
    return ca


def carr_to_str(carr: ctypes.Structure) -> str:
    """The string of a CharArray (size_ counts the terminating NUL); raises
    ValueError for an inconsistent size and pointer"""
    string = ""
    if 1 < carr.size_:
        check_ptr(carr.array_)
        string = ctypes.string_at(carr.array_, carr.size_ - 1).decode("utf-8", "strict")
    elif (carr.size_ == 1 and (not bool(carr.array_) or carr.array_[0] != b"\0")) or (
        carr.size_ < 1 and bool(carr.array_)
    ):
        raise ValueError("Corrupted CharArray")
    return string


def str_seq_to_nested_carr(str_seq: typing.Sequence[str]) -> ctypes.Structure:
    """A NestedCharArray of the strings, in order"""
    nca = NestedCharArray()
    nca.resize(len(str_seq))
    for i, string in enumerate(str_seq):
        nca.array_[i] = str_to_carr(string)
    return nca


def nested_carr_to_str_seq(nested_carr: ctypes.Structure) -> typing.List[str]:
    """The list of strings of a NestedCharArray"""
    l = []
    if 0 < nested_carr.size_:
        check_ptr(nested_carr.array_)
        l = [carr_to_str(nested_carr.array_[i]) for i in range(nested_carr.size_)]
    elif bool(nested_carr.array_):
        raise ValueError("Corrupted NestedCharray")
    return l


def num_seq_to_num_arr(
    num_arr_type: type[ctypes.Structure],
    num_seq: typing.Sequence[int] | typing.Sequence[float] | typing.Set[int],
) -> ctypes.Structure:
    """A num_arr_type array (e.g. SpaceTArray) of the values, in order. The
    elements are converted by ctypes, which wraps out-of-range integers."""
    arr = num_arr_type()
    if 0 < len(num_seq):
        arr.array_ = filled_array(num_arr_type.array_type, num_seq)
        arr.size_ = len(num_seq)
    return arr


def num_arr_to_num_seq(
    num_arr: ctypes.Structure,
) -> typing.List[int] | typing.List[float]:
    """The list of values of a numerical array"""
    l = []
    if 0 < num_arr.size_:
        check_ptr(num_arr.array_)
        l = num_arr.array_[: num_arr.size_]
    elif bool(num_arr.array_):
        raise ValueError("Corrupted numerical array")
    return l


def nested_num_seq_to_nested_arr(
    nested_num_arr_type: type[ctypes.Structure],
    nested_num_seq: (
        typing.Sequence[typing.Sequence[int]]
        | typing.Sequence[typing.Sequence[float]]
        | typing.Sequence[typing.Set[int]]
    ),
) -> ctypes.Structure:
    """A nested_num_arr_type array (e.g. NestedSpaceTArray) with one inner
    array per sequence, in order"""
    na = nested_num_arr_type()
    na.resize(len(nested_num_seq))
    for i, num_seq in enumerate(nested_num_seq):
        na.array_[i] = num_seq_to_num_arr(na.array_type, num_seq)
    return na


def nested_num_arr_to_nested_num_seq(
    nested_num_arr: ctypes.Structure,
) -> typing.List[typing.List[int] | typing.List[float]]:
    """The list of lists of values of a nested numerical array"""
    l = []
    if 0 < nested_num_arr.size_:
        check_ptr(nested_num_arr.array_)
        l = [
            num_arr_to_num_seq(nested_num_arr.array_[i])
            for i in range(nested_num_arr.size_)
        ]
    elif bool(nested_num_arr.array_):
        raise ValueError("Corrupted nested numerical array")
    return l


_CONVERTERS = {
    ctypes.c_bool: (
        bool,
        ctypes.c_bool,
    ),
    split_t: (
        int,
        split_t,
    ),
    count_t: (
        int,
        count_t,
    ),
    nix_t: (
        int,
        nix_t,
    ),
    CharArray: (carr_to_str, str_to_carr),
    NestedCharArray: (nested_carr_to_str_seq, str_seq_to_nested_carr),
    SpaceTArray: (num_arr_to_num_seq, lambda seq: num_seq_to_num_arr(SpaceTArray, seq)),
    NestedSpaceTArray: (
        nested_num_arr_to_nested_num_seq,
        lambda nested_seq: nested_num_seq_to_nested_arr(NestedSpaceTArray, nested_seq),
    ),
    TileIdxArray: (
        num_arr_to_num_seq,
        lambda seq: num_seq_to_num_arr(TileIdxArray, seq),
    ),
    NestedTileIdxArray: (
        nested_num_arr_to_nested_num_seq,
        lambda nested_seq: nested_num_seq_to_nested_arr(NestedTileIdxArray, nested_seq),
    ),
}

# Field validators check what the library cannot: types, sequence lengths and
# integer widths (ctypes wraps out-of-range integers silently). Value ranges
# (finite, positive, per-shape counts) are checked by the library on every
# rank. Counts keep their minimum of 0 here: the library ignores them where
# they are unused (no splits, probabilistic rules), so a negative one would
# otherwise pass unnoticed.


def int_range(ctype: type[ctypes._SimpleCData]) -> range:
    """The integers ctype holds without wrapping"""
    bits = 8 * ctypes.sizeof(ctype)
    if scalar_abi_kind(ctype) == AbiKind.SIGNED_INTEGER:
        return range(-(1 << (bits - 1)), 1 << (bits - 1))
    return range(1 << bits)


def is_bool(value: typing.Any) -> bool:
    """Whether value is a Python or NumPy bool"""
    numpy = _imported_numpy()
    return isinstance(value, bool) or (
        numpy is not None and isinstance(value, numpy.bool_)
    )


def is_integer(
    value: typing.Any, ctype: type[ctypes._SimpleCData], minimum: int | None = None
) -> bool:
    """Whether value is an integer (not a bool) that ctype holds without
    wrapping and, if given, is at least minimum"""
    return (
        isinstance(value, numbers.Integral)
        and not is_bool(value)
        and int(value) in int_range(ctype)
        and (minimum is None or minimum <= value)
    )


def is_real(value: typing.Any) -> bool:
    """Whether value is a real number (not a bool)"""
    return isinstance(value, numbers.Real) and not is_bool(value)


def is_sequence_of(
    value: typing.Any,
    is_element: typing.Callable[[typing.Any], bool],
    lengths: range = range(sys.maxsize),
) -> bool:
    """An ordered collection (not a string) of a length in lengths whose
    elements all pass is_element"""
    numpy = _imported_numpy()
    if isinstance(value, (str, bytes)) or not (
        isinstance(value, collections.abc.Sequence)
        or (numpy is not None and isinstance(value, numpy.ndarray) and value.ndim > 0)
    ):
        return False
    return len(value) in lengths and all(is_element(v) for v in value)


_REALS = functools.partial(is_sequence_of, is_element=is_real)
_NESTED_REALS = functools.partial(is_sequence_of, is_element=_REALS)
# A 2D or 3D point or displacement
_POINT = functools.partial(is_sequence_of, is_element=is_real, lengths=range(2, 4))

_GPS_FIELDS = (
    ("grid_origin", SpaceTArray, lambda: tuple(), _POINT),
    (
        "grid_dimensions",
        TileIdxArray,
        lambda: tuple(),
        functools.partial(
            is_sequence_of,
            is_element=functools.partial(is_integer, ctype=tix_t),
            lengths=range(2, 4),
        ),
    ),
    ("tile_type", CharArray, lambda: "", "tile_shapes"),
    (
        "tile_side_lengths",
        SpaceTArray,
        lambda: tuple(),
        functools.partial(is_sequence_of, is_element=is_real, lengths=range(1, 4)),
    ),
    (
        "tile_angular_offsets",
        SpaceTArray,
        lambda: tuple(),
        functools.partial(is_sequence_of, is_element=is_real, lengths=range(4)),
    ),
    ("compute_splits", ctypes.c_bool, lambda: False, is_bool),
    ("num_splits", split_t, lambda: 0, functools.partial(is_integer, ctype=split_t)),
    (
        "expected_total_nodes",
        nix_t,
        lambda: 0,
        functools.partial(is_integer, ctype=nix_t, minimum=0),
    ),
    (
        "expected_nodes_per_leaf",
        nix_t,
        lambda: 0,
        functools.partial(is_integer, ctype=nix_t, minimum=0),
    ),
)

_MPS_FIELDS = (
    ("mask_blueprint_name", CharArray, lambda: "", "mask_shapes"),
    ("mask_blueprint_params", SpaceTArray, lambda: tuple(), _REALS),
    ("mask_blueprint_offset", SpaceTArray, lambda: tuple(), _POINT),
    ("source_mask_name", CharArray, lambda: "", "mask_shapes"),
    ("source_mask_origin", SpaceTArray, lambda: tuple(), _POINT),
    ("source_mask_params", SpaceTArray, lambda: tuple(), _REALS),
    ("source_mask_offset", SpaceTArray, lambda: tuple(), _POINT),
    ("target_mask_name", CharArray, lambda: "", "mask_shapes"),
    ("target_mask_origin", SpaceTArray, lambda: tuple(), _POINT),
    ("target_mask_params", SpaceTArray, lambda: tuple(), _REALS),
    ("target_mask_offset", SpaceTArray, lambda: tuple(), _POINT),
)

_CPS_FIELDS = (
    ("edge_wrap", ctypes.c_bool, lambda: False, is_bool),
    ("only_neighborhood", ctypes.c_bool, lambda: False, is_bool),
    ("allow_multiplicity", ctypes.c_bool, lambda: False, is_bool),
    ("allow_self_connections", ctypes.c_bool, lambda: False, is_bool),
    ("partition_connections", ctypes.c_bool, lambda: False, is_bool),
    (
        "connection_counts",
        count_t,
        lambda: 0,
        functools.partial(is_integer, ctype=count_t, minimum=0),
    ),
    ("rule", CharArray, lambda: "", "connection_rules"),
    ("weight_df_name", CharArray, lambda: "", "displacement_functions"),
    ("weight_df_params", SpaceTArray, lambda: tuple(), _REALS),
    ("weight_ufs_names", NestedCharArray, lambda: tuple(), "unary_functions"),
    ("weight_ufs_params", NestedSpaceTArray, lambda: tuple(), _NESTED_REALS),
    ("delay_df_name", CharArray, lambda: "", "displacement_functions"),
    ("delay_df_params", SpaceTArray, lambda: tuple(), _REALS),
    ("delay_ufs_names", NestedCharArray, lambda: tuple(), "unary_functions"),
    ("delay_ufs_params", NestedSpaceTArray, lambda: tuple(), _NESTED_REALS),
    ("prob_df_name", CharArray, lambda: "", "displacement_functions"),
    ("prob_df_params", SpaceTArray, lambda: tuple(), _REALS),
    ("prob_ufs_names", NestedCharArray, lambda: tuple(), "unary_functions"),
    ("prob_ufs_params", NestedSpaceTArray, lambda: tuple(), _NESTED_REALS),
)


def validate_param(
    name: str,
    value: typing.Any,
    test: str | typing.Callable[[typing.Any], bool],
    param_names: typing.Mapping[str, typing.Sequence[str]] | None = None,
    nested: bool = False,
) -> None:
    """Raise ValueError naming the parameter if value fails test: a callable,
    or the key of a registry in param_names whose names value must be one of
    (a sequence of such names if nested)"""
    if callable(test):
        if not test(value):
            raise ValueError(f"Invalid value {value!r} for parameter {name}")
        return
    names = param_names[test]
    if not (
        is_sequence_of(value, lambda v: isinstance(v, str))
        if nested
        else isinstance(value, str)
    ):
        raise ValueError(
            f"Parameter {name} takes {'a sequence of names' if nested else 'a name'}"
            f", not {value!r}"
        )
    for v in value if nested else (value,):
        if v not in names:
            raise ValueError(
                f"Invalid name {v!r} for parameter {name}, valid names: "
                + ", ".join(names)
            )


def io_struct_template(
    field_map,
) -> type[ctypes.Structure]:
    class IOStruct(ctypes.Structure):
        _fields_ = [(field[0], field[1]) for field in field_map]
        _fmp = field_map

        def to_dict(self) -> dict:
            """The fields as a dict of Python values (str, lists, numbers)"""
            res = dict()
            for name, field_type, _, _ in self._fmp:
                try:
                    res[name] = _CONVERTERS[field_type][0](self.__getattribute__(name))
                except KeyError:
                    raise KeyError("Unknown field in structure")
            return res

        def from_dict(
            self, d: dict, param_names: typing.Mapping[str, typing.Sequence[str]]
        ) -> None:
            """Set every field from d, validated by validate_param against
            param_names (the registries of get_parameter_names); fields
            missing from d get their default. Raises ValueError for an
            invalid value and KeyError for a key that is no field."""
            used_keys = []
            for name, field_type, dfg, test in self._fmp:
                if name in d:
                    val = d[name]
                    validate_param(
                        name, val, test, param_names, field_type is NestedCharArray
                    )
                    self.__setattr__(name, _CONVERTERS[field_type][1](val))
                    used_keys.append(name)
                else:
                    self.__setattr__(
                        name,
                        _CONVERTERS[field_type][1](dfg()),
                    )

            for name in d:
                if name not in used_keys:
                    raise KeyError(f"Unknown key {name}")

    return IOStruct


GPStruct = io_struct_template(_GPS_FIELDS)
MPStruct = io_struct_template(_MPS_FIELDS)
CPStruct = io_struct_template(_CPS_FIELDS)


class AbiKind(enum.IntEnum):
    """Mirror of ABI_KIND in sapi/enum_store.h"""

    UNSIGNED_INTEGER = 0
    SIGNED_INTEGER = 1
    FLOATING_POINT = 2
    BOOLEAN = 3
    CHARACTER = 4
    POINTER = 5
    STRUCTURE = 6


# The ctypes mirror of every type the library lists in its ABI layout table,
# keyed by the C++ name (sapi_config.h typedefs and api_containers.h structs)
_ABI_MIRRORS = {
    "vp_t": vp_t,
    "nodeidx_t": nix_t,
    "largenodeidx_t": lnix_t,
    "tileidx_t": tix_t,
    "split_t": split_t,
    "dim_t": dim_t,
    "count_t": count_t,
    "space_t": space_t,
    "conn_index_t": conn_index_t,
    "conn_param_t": conn_param_t,
    "rng_seed_t": rng_seed_t,
    "size_t": ctypes.c_size_t,
    "uint8_t": ctypes.c_uint8,
    "int": ctypes.c_int,
    "CoordinatesViewStruct": CoordinatesViewStruct,
    "ConnectionsViewStruct": ConnectionsViewStruct,
    "ConnectionCountsViewStruct": ConnectionCountsViewStruct,
    "GridViewStruct": GridViewStruct,
    "OptionalIndex": OptionalIndex,
    "SpatialNodeSequence": SpatialNodeSequence,
    "NodeGenerationResult": NodeGenerationResult,
    "NodeInsertionResult": NodeInsertionResult,
    "CharArray": CharArray,
    "SpaceTArray": SpaceTArray,
    "TileIdxArray": TileIdxArray,
    "SizeTArray": SizeTArray,
    "NestedCharArray": NestedCharArray,
    "NestedSpaceTArray": NestedSpaceTArray,
    "NestedTileIdxArray": NestedTileIdxArray,
    "TiledNodeSequencePairArray": TiledNodeSequencePairArray,
    "RankTimerDataPairArray": RankTimerDataPairArray,
    "ThreadTimerDataPairArray": ThreadTimerDataPairArray,
    "RecordedTimesArrayPair": RecordedTimesArrayPair,
    "ConnectionsViewPairArray": ConnectionsViewPairArray,
    "RemoteConnectionsViewPair": RemoteConnectionsViewPair,
    "ParameterNamesPairArray": ParameterNamesPairArray,
    "AbiLayoutPairArray": AbiLayoutPairArray,
    "GPStruct": GPStruct,
    "MPStruct": MPStruct,
    "CPStruct": CPStruct,
}

# Kind per ctypes simple type code: each scalar class has a one-letter _type_
# from the struct module format (lowercase signed, uppercase unsigned; the
# fixed-width names are aliases, e.g. c_int32 is c_int with "i"). Sizes are
# checked separately with ctypes.sizeof.
_SCALAR_KINDS = (
    ("?", AbiKind.BOOLEAN),
    ("c", AbiKind.CHARACTER),
    ("fdg", AbiKind.FLOATING_POINT),
    ("bhilq", AbiKind.SIGNED_INTEGER),
    ("BHILQ", AbiKind.UNSIGNED_INTEGER),
)


def scalar_abi_kind(ctype: type[ctypes._SimpleCData]) -> AbiKind:
    """The ABI kind of a ctypes simple type; TypeError if it has none"""
    for codes, kind in _SCALAR_KINDS:
        if ctype._type_ in codes:
            return kind
    raise TypeError(f"No ABI kind for {ctype.__name__}")


def describe_abi_layout(
    ctype: type[CData],
    path: str,
    label: str,
    layouts: typing.Dict[str, typing.List[int]],
    labels: typing.Dict[str, str],
) -> None:
    """Add the layout of ctype and of everything it contains, under the paths
    the library uses: ".<field index>" per field, "*" per pointer level.
    labels maps each path to the same path with the ll_sapi field names."""
    labels[path] = label
    if issubclass(ctype, ctypes.Structure):
        layouts[path] = [
            AbiKind.STRUCTURE,
            ctypes.sizeof(ctype),
            ctypes.alignment(ctype),
            *(getattr(ctype, name).offset for name, _ in ctype._fields_),
        ]
        for index, (name, field_type) in enumerate(ctype._fields_):
            describe_abi_layout(
                field_type, f"{path}.{index}", f"{label}.{name}", layouts, labels
            )
    elif issubclass(ctype, ctypes._Pointer):
        layouts[path] = [
            AbiKind.POINTER,
            ctypes.sizeof(ctype),
            ctypes.alignment(ctype),
        ]
        describe_abi_layout(ctype._type_, path + "*", label + "*", layouts, labels)
    else:
        layouts[path] = [
            scalar_abi_kind(ctype),
            ctypes.sizeof(ctype),
            ctypes.alignment(ctype),
        ]


def abi_layout_pair_array_to_dict(
    alpa: ctypes.Structure,
) -> typing.Dict[str, typing.List[int]]:
    """The library's layout table, an AbiLayoutPairArray, as a dict from path
    to its list of numbers (kind, size, alignment, field offsets)"""
    check_ptr(alpa.array_)
    return {
        carr_to_str(pair.first_): num_arr_to_num_seq(pair.second_)
        for pair in alpa.array_[: alpa.size_]
    }


def format_abi_layout(layout: typing.List[int] | None) -> str:
    """A layout entry as text for the mismatch message; None is missing"""
    if layout is None:
        return "(missing)"
    text = f"({AbiKind(layout[0]).name}, size {layout[1]}, alignment {layout[2]}"
    if len(layout) > 3:
        text += f", offsets {list(layout[3:])}"
    return text + ")"


def check_abi_layout(alpa: ctypes.Structure) -> None:
    """Compare the library's ABI layout table with the ctypes mirrors of this
    module, so a type or struct changed on one side only fails here instead of
    reading wrong bytes. Raises RuntimeError naming the mismatched paths."""
    library = abi_layout_pair_array_to_dict(alpa)
    mirror: typing.Dict[str, typing.List[int]] = {}
    labels: typing.Dict[str, str] = {}
    for name, ctype in _ABI_MIRRORS.items():
        describe_abi_layout(ctype, name, name, mirror, labels)
    if library == mirror:
        return

    mismatches = [
        f"{labels.get(path, path)}: library {format_abi_layout(library.get(path))}"
        f", ll_sapi {format_abi_layout(mirror.get(path))}"
        for path in list(library) + [p for p in mirror if p not in library]
        if library.get(path) != mirror.get(path)
    ]
    raise RuntimeError(
        f"ll_sapi.py does not match the library ABI, {len(mismatches)} "
        "mismatches:\n  " + "\n  ".join(mismatches[:10])
    )


def dict_to_parameter_name_pair_array(
    d: typing.Mapping[str, typing.Sequence[str]],
) -> ctypes.Structure:
    """A ParameterNamesPairArray from {category: [names]}"""
    pnpa = ParameterNamesPairArray()
    pnpa.resize(len(d))
    for p, (category, names) in enumerate(d.items()):
        entry = pnpa.array_[p]
        entry.first_ = str_to_carr(category)
        entry.second_ = str_seq_to_nested_carr(names)

    return pnpa


def parameter_name_pair_array_to_dict(
    pnpa: ctypes.Structure,  # ParameterNamesPairArray
) -> typing.Dict[str, typing.List[str]]:
    """{category: [names]} from a ParameterNamesPairArray"""
    res = dict()
    if 0 < pnpa.size_:
        check_ptr(pnpa.array_)
        for p in range(pnpa.size_):
            entry = pnpa.array_[p]
            res[carr_to_str(entry.first_)] = nested_carr_to_str_seq(entry.second_)

        if len(res) != pnpa.size_:
            raise ValueError("Corrupted ParameterNamesPairArray")

    elif bool(pnpa.array_):
        raise ValueError("Corrupted ParameterNamesPairArray")

    return res


def dict_to_connections_view_pair_array(
    d: typing.Mapping[
        int,
        typing.Sequence[
            typing.Tuple[
                typing.Sequence[int],
                typing.Sequence[int],
                typing.Sequence[float],
                typing.Sequence[float],
            ]
        ],
    ],
) -> ctypes.Structure:  # ConnectionInfoPairArray
    """A ConnectionsViewPairArray from {rank: partitions}, each partitions a
    sequence of (sources, targets, weights, delays) as in
    ConnectionsViewStruct.from_tuple"""
    cvpa = ConnectionsViewPairArray()
    cvpa.resize(len(d))
    for r, (rank, conn_collection) in enumerate(d.items()):
        rank_conn_parr = cvpa.array_[r]
        rank_conn_parr.first_ = rank
        rank_conn_parr.second_.from_tuple(conn_collection)

    return cvpa


def connections_view_pair_array_to_dict(
    cvpa: ctypes.Structure,  # ConnectionsViewPairArray
) -> typing.Dict[
    int,
    typing.List[
        typing.Tuple[
            typing.List[int],
            typing.List[int],
            typing.List[float],
            typing.List[float],
        ]
    ],
]:
    """{rank: partitions} as lists, each partitions as returned by
    ConnectionsViewStruct.to_tuple"""
    res = dict()
    if 0 < cvpa.size_:
        check_ptr(cvpa.array_)
        for r in range(cvpa.size_):
            rank_cvs = cvpa.array_[r]
            res[rank_cvs.first_] = rank_cvs.second_.to_tuple()

        if len(res) != cvpa.size_:
            raise ValueError("Corrupted connection info pair array")

    elif bool(cvpa.array_):
        raise ValueError("Corrupted connection info pair array")

    return res


def connections_view_pair_array_to_np_dict(
    cvpa: ctypes.Structure,  # ConnectionInfoPairArray
) -> typing.Dict[int, typing.List[tuple]]:
    """{rank: partitions} as returned by ConnectionsViewStruct.to_np_data:
    read-only NumPy views over the library's memory, valid as long as the
    library keeps it"""
    res = dict()
    if 0 < cvpa.size_:
        check_ptr(cvpa.array_)
        for r in range(cvpa.size_):
            rank_cvs = cvpa.array_[r]
            res[rank_cvs.first_] = rank_cvs.second_.to_np_data()

        if len(res) != cvpa.size_:
            raise ValueError("Corrupted connection info pair array")

    elif bool(cvpa.array_):
        raise ValueError("Corrupted connection info pair array")

    return res


def dict_to_tiled_node_sequence_pair_array(
    d: typing.Mapping[
        int,  # MPI rank
        typing.Mapping[
            int,  # Tile index
            typing.Tuple[int, int],  # First node in sequence, length of sequence
        ],
    ],
) -> ctypes.Structure:  # TiledNodeSequencePairArray
    """A TiledNodeSequencePairArray from {rank: {tile index: (first node,
    number of nodes)}}"""
    tnspa = TiledNodeSequencePairArray()
    tnspa.resize(len(d))
    for r, (rank, tix_ns_map) in enumerate(d.items()):
        rank_tns_parr = tnspa.array_[r]
        rank_tns_parr.first_ = rank
        rank_tns_parr.second_.resize(len(tix_ns_map))
        for t, (tix, ns) in enumerate(tix_ns_map.items()):
            tix_ns_pair = rank_tns_parr.second_.array_[t]
            tix_ns_pair.first_ = tix
            tix_ns_pair.second_.first_ = ns[0]
            tix_ns_pair.second_.second_ = ns[1]

    return tnspa


def tiled_node_sequence_pair_array_to_dict(
    tnspa: ctypes.Structure,  # TiledNodeSequencePairArray
) -> typing.Dict[
    int,  # MPI rank
    typing.Dict[
        int,  # Tile index
        typing.Tuple[int, int],  # First node in sequence, length of sequence
    ],
]:
    """{rank: {tile index: (first node, number of nodes)}} from a
    TiledNodeSequencePairArray; a rank with an empty tile map maps to {}"""
    res = dict()
    if 0 < tnspa.size_:
        check_ptr(tnspa.array_)
        for r in range(tnspa.size_):
            rank_tns_parr = tnspa.array_[r]
            rank_dict = res[rank_tns_parr.first_] = dict()
            if 0 < rank_tns_parr.second_.size_:
                check_ptr(rank_tns_parr.second_.array_)
                for t in range(rank_tns_parr.second_.size_):
                    tix_ns_pair = rank_tns_parr.second_.array_[t]
                    rank_dict[tix_ns_pair.first_] = (
                        tix_ns_pair.second_.first_,
                        tix_ns_pair.second_.second_,
                    )

                if len(rank_dict) != rank_tns_parr.second_.size_:
                    raise ValueError("Corrupted tiled node sequence pair array")

            elif bool(rank_tns_parr.second_.array_):
                raise ValueError("Corrupted tiled node sequence pair array")

        if len(res) != tnspa.size_:
            raise ValueError("Corrupted rank tiled node sequence pair array")

    elif bool(tnspa.array_):
        raise ValueError("Corrupted rank tiled node sequence pair array")

    return res


def dict_to_rank_timer_data_pair_array(
    d: typing.Mapping[str, float],  # Timer name : Time
) -> ctypes.Structure:  # RankTimerDataPairArray
    """A RankTimerDataPairArray from {timer name: time}"""
    rtdpa = RankTimerDataPairArray()
    rtdpa.resize(len(d))
    for i, (timer_name, time) in enumerate(d.items()):
        td = rtdpa.array_[i]
        td.first_ = str_to_carr(timer_name)
        td.second_ = time

    return rtdpa


def rank_timer_data_pair_array_to_dict(
    rtdpa: ctypes.Structure,  # RankTimerDataPairArray
) -> typing.Dict[str, float]:  # Timer name : Time
    """{timer name: time} from a RankTimerDataPairArray"""
    res = dict()
    if 0 < rtdpa.size_:
        check_ptr(rtdpa.array_)
        for i in range(rtdpa.size_):
            td = rtdpa.array_[i]
            res[carr_to_str(td.first_)] = td.second_

        if len(res) != rtdpa.size_:
            raise ValueError("Corrupted rank timer data pair array")

    elif bool(rtdpa.array_):
        raise ValueError("Corrupted rank timer data pair array")

    return res


def dict_to_thread_timer_data_pair_array(
    d: typing.Mapping[str, typing.Sequence[float]],  # Timer name : Time
) -> ctypes.Structure:  # TimerDataPairArray
    """A ThreadTimerDataPairArray from {timer name: one time per thread}"""
    ttdpa = ThreadTimerDataPairArray()
    ttdpa.resize(len(d))
    for i, (timer_name, times) in enumerate(d.items()):
        td = ttdpa.array_[i]
        td.first_ = str_to_carr(timer_name)
        td.second_ = num_seq_to_num_arr(DoubleArray, times)

    return ttdpa


def thread_timer_data_pair_array_to_dict(
    rtdpa: ctypes.Structure,  # TimerDataPairArray
) -> typing.Dict[str, typing.List[float]]:  # Timer name : Time
    """{timer name: one time per thread} from a ThreadTimerDataPairArray"""
    res = dict()
    if 0 < rtdpa.size_:
        check_ptr(rtdpa.array_)
        for i in range(rtdpa.size_):
            td = rtdpa.array_[i]
            res[carr_to_str(td.first_)] = num_arr_to_num_seq(td.second_)

        if len(res) != rtdpa.size_:
            raise ValueError("Corrupted thread timer data pair array")

    elif bool(rtdpa.array_):
        raise ValueError("Corrupted thread timer data pair array")

    return res


def check_optional(opt: ctypes.Structure):
    """The index of an OptionalIndex as an int; ValueError if it is unset"""
    check_bool(opt.first_)
    return int(opt.second_)


def safe_ptr_deref(ptr: ctypes._Pointer):
    """The structure ptr points to; ValueError if ptr is null"""
    check_ptr(ptr)
    return ptr.contents


def parse_distribution_mode(
    mode: str | int,
    param_names: typing.Mapping[str, typing.Sequence[str]],
) -> ctypes.c_uint8:
    """The library's index of a distribution mode, given by name or index
    (the registry lists the names in index order)"""
    names = param_names["distribution_modes"]
    if isinstance(mode, str) and mode in names:
        return ctypes.c_uint8(names.index(mode))
    if is_integer(mode, ctypes.c_uint8) and mode < len(names):
        return ctypes.c_uint8(mode)
    raise ValueError(
        f"Invalid distribution mode {mode!r}, valid modes: {', '.join(names)} "
        f"or their indexes 0 to {len(names) - 1}"
    )


def prime_factors(n: int) -> collections.Counter:
    """The prime factorization of n >= 1 (validated by the caller) as prime ->
    multiplicity"""
    factors: collections.Counter = collections.Counter()
    divisor = 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            factors[divisor] += 1
            n //= divisor
        divisor += 1 if divisor == 2 else 2
    if n > 1:
        factors[n] += 1
    return factors


def divisors_with_factors(
    factors: collections.Counter,
) -> typing.List[typing.Tuple[int, collections.Counter]]:
    """Every divisor of the number with prime factors factors, ascending, each
    with its own prime factors"""
    divisors = [(1, collections.Counter())]
    for prime, multiplicity in factors.items():
        divisors = [
            (divisor * prime**power, used + collections.Counter({prime: power}))
            for divisor, used in divisors
            for power in range(multiplicity + 1)
        ]
    return sorted(divisors, key=lambda pair: pair[0])


def balanced_factorization(
    n: int, factors: collections.Counter, m: int
) -> typing.List[int]:
    """balanced_factors of n, given its prime factors"""
    if m == 1:
        return [n]
    if n == 1:
        return [1] * m
    # The largest factor is at least the m-th root of n; the first that leaves
    # a balanced remainder no larger than itself is the smallest possible
    for largest, used in divisors_with_factors(factors):
        if largest**m < n:
            continue
        rest = balanced_factorization(n // largest, factors - used, m - 1)
        if rest[0] <= largest:
            return [largest, *rest]
    raise AssertionError("n itself is always a valid largest factor")


# The problem MPI_Dims_create specifies for process grids: "The dimensions
# are set to be as close to each other as possible", "ordered in
# nonincreasing order":
#   MPI Forum, MPI: A Message-Passing Interface Standard, Version 4.1, 2023,
#   section 9.5.2 "Cartesian Convenience Function: MPI_DIMS_CREATE".
#   https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node225.htm
#   (readable, not openly licensed: copying is permitted with the University
#   of Tennessee's copyright notice)
def balanced_factors(n: int, m: int) -> typing.List[int]:
    """The m factors of n, descending, as equal as possible: the smallest
    possible largest factor, then the smallest second, and so on (60 in 3:
    [5, 4, 3]). Padded with 1s when n has too few prime factors (7 in 2:
    [7, 1]). Grid dimensions for a number of tiles: see centered_grid_params."""
    if not all(
        isinstance(v, numbers.Integral) and not is_bool(v) and 0 < v for v in (n, m)
    ):
        raise ValueError(f"Cannot split {n!r} into {m!r} factors")
    n, m = int(n), int(m)
    return balanced_factorization(n, prime_factors(n), m)


# Tile shapes of centered grids per dimension, the default first
CENTERED_TILE_TYPES = {
    2: ("rectangle", "triangle", "hexagon"),
    3: ("box", "triangular_prism", "hexagonal_prism"),
}


def max_ratio(ratio: fractions.Fraction) -> fractions.Fraction:
    """The larger of ratio and its inverse: how far ratio is from 1"""
    return max(ratio, 1 / ratio)


# Offset-row (pointy-top) hexagon lattice: centers sqrt(3) edge_length apart
# within a row, rows 1.5 edge_length apart, every other row shifted by half
# a column (sections "Coordinate Systems: Offset coordinates" and, for the
# spacings, "Geometry: Spacing"):
#   A. Patel, Hexagonal Grids, Red Blob Games, 2013 (updated 2026).
#   https://www.redblobgames.com/grids/hexagons/ (readable, not openly
#   licensed)
def hexagon_period_aspect2(nx: int, ny: int) -> fractions.Fraction:
    """The squared longer over shorter side of the edge-wrap period of nx by
    ny hexagons, exact: the columns are sqrt(3) edge_length apart and the
    rows 1.5 edge_length, so the squared ratio is
    (sqrt(3) nx / (1.5 ny))^2 = 4 nx^2 / (3 ny^2)"""
    return max_ratio(fractions.Fraction(4 * nx * nx, 3 * ny * ny))


def hexagon_faces(num_tiles: int) -> typing.Iterator[typing.Tuple[int, int]]:
    """The (nx, ny) with nx * ny = num_tiles and ny even (hexagon rows
    alternate), ny ascending"""
    for ny, _ in divisors_with_factors(prime_factors(num_tiles)):
        if ny % 2 == 0:
            yield num_tiles // ny, ny


def hexagon_face(num_tiles: int) -> typing.Tuple[int, int]:
    """The hexagon_faces entry whose edge-wrap period is closest to a square;
    ties go to the smaller ny. num_tiles is even."""
    return min(
        hexagon_faces(num_tiles),
        key=lambda face: (hexagon_period_aspect2(*face), face[1]),
    )


# Regular hexagon of side edge_length: area 3 sqrt(3) / 2 edge_length^2
# (equation 8), width across flats twice the inradius sqrt(3) / 2
# edge_length (equation 2):
#   E. W. Weisstein, "Regular Hexagon", MathWorld--A Wolfram Resource.
#   https://mathworld.wolfram.com/RegularHexagon.html (readable, not openly
#   licensed)
def hexagon_edge_length(face_area: float, face_tiles: int) -> float:
    """The edge length of face_tiles regular hexagons covering face_area: a
    hexagon covers 3 sqrt(3) / 2 edge_length^2"""
    return math.sqrt(2 * face_area / (3 * math.sqrt(3) * face_tiles))


def hexagonal_prism_layout(
    num_tiles: int, region_side_length: float
) -> typing.Tuple[typing.List[int], typing.List[float], float]:
    """(nx, ny, nz), [edge_length, height_length] and the elongation of
    num_tiles hexagonal prisms (num_tiles even) filling a cube of side
    region_side_length: each layer of nx * ny hexagons covers the cube's
    face and height_length = region_side_length / nz.

    The layout has the most isotropic prisms (height_length closest to the
    hexagon width sqrt(3) edge_length), then the squarest face, then the
    smaller ny and nz. The comparisons are exact: with
    edge_length^2 = 2 region_side_length^2 / (3 sqrt(3) nx ny), the squared
    width over height is (sqrt(3) edge_length / height_length)^2
    = width_ratio_key / sqrt(3), where width_ratio_key = 2 nz^2 / (nx ny),
    so the anisotropy to the fourth power is
    max(width_ratio_key^2 / 3, 3 / width_ratio_key^2), a fraction."""
    layouts = []
    for nz, _ in divisors_with_factors(prime_factors(num_tiles)):
        for nx, ny in hexagon_faces(num_tiles // nz):
            width_ratio_key = fractions.Fraction(2 * nz * nz, nx * ny)
            anisotropy4 = max_ratio(width_ratio_key * width_ratio_key / 3)
            layouts.append((anisotropy4, hexagon_period_aspect2(nx, ny), ny, nz, nx))
    anisotropy4, aspect2, ny, nz, nx = min(layouts)
    edge_length = hexagon_edge_length(region_side_length**2, nx * ny)
    return (
        [nx, ny, nz],
        [edge_length, region_side_length / nz],
        max(float(anisotropy4) ** 0.25, math.sqrt(aspect2)),
    )


def centered_grid_layout(
    tile_type: str, num_tiles: int, dimensions: int, extent: float
) -> typing.Tuple[typing.List[int], typing.List[float], float]:
    """The grid dimensions, the tile side lengths (in the order the tile
    type takes them) and the elongation (the longest over the shortest
    length that should match, 1 at best) of a centered grid of num_tiles
    tiles of tile_type whose tiles have a total area (2D) or volume (3D) of
    extent, filling a square or cube of side region_side_length as nearly
    as the factors allow:
    - rectangles and boxes: the balanced factors of num_tiles; the lengths
      [x_length, y_length(, height_length)] are region_side_length divided
      by the factor of their axis;
    - triangles and triangular prisms: pairs of triangles form the
      rectangles or boxes of num_tiles / 2 cells, laid out the same way
      with x doubled; the lengths are those of the cells;
    - hexagons: the face of hexagon_face, [edge_length] from the area;
    - hexagonal prisms: hexagonal_prism_layout, [edge_length, height_length].
    Triangles and hexagons need an even num_tiles (their lattices pair the
    x positions or alternate the rows) or a single tile, else ValueError; a
    single tile is as isotropic as its shape allows."""
    region_side_length = extent ** (1 / dimensions)
    match tile_type:
        case "rectangle" | "box":
            factors = balanced_factors(num_tiles, dimensions)
            return (
                factors,
                [region_side_length / n for n in factors],
                factors[0] / factors[-1],
            )
        case "triangle" | "triangular_prism" | "hexagon" | "hexagonal_prism" if (
            num_tiles % 2 and num_tiles != 1
        ):
            raise ValueError(
                f"A centered {tile_type} grid needs an even number of tiles or a "
                f"single one, not {num_tiles}"
            )
        case "triangle" | "triangular_prism" if num_tiles == 1:
            # Half a square (2D) or of a cube's base (3D): legs of equal
            # length, as long as the prism is high
            leg_length = (2 * extent) ** (1 / dimensions)
            return [1] * dimensions, [leg_length] * dimensions, 1.0
        case "triangle" | "triangular_prism":
            cells = balanced_factors(num_tiles // 2, dimensions)
            return (
                [2 * cells[0], *cells[1:]],
                [region_side_length / n for n in cells],
                cells[0] / cells[-1],
            )
        case "hexagon":
            nx, ny = (1, 1) if num_tiles == 1 else hexagon_face(num_tiles)
            return (
                [nx, ny],
                [hexagon_edge_length(extent, num_tiles)],
                math.sqrt(hexagon_period_aspect2(nx, ny)) if num_tiles > 1 else 1.0,
            )
        case "hexagonal_prism" if num_tiles == 1:
            # height_length = sqrt(3) edge_length, the hexagon width: the
            # volume 3 sqrt(3) / 2 edge_length^2 height_length is
            # 9 / 2 edge_length^3
            edge_length = (2 * extent / 9) ** (1 / 3)
            return [1, 1, 1], [edge_length, math.sqrt(3) * edge_length], 1.0
        case "hexagonal_prism":
            return hexagonal_prism_layout(num_tiles, region_side_length)
        case _:
            raise ValueError(f"No centered grid layout for {tile_type!r} tiles")


def check_rank_tile_ownership(
    rank_tile_ownership: str | typing.Sequence[typing.Iterable[int]],
    grid_dimensions: typing.Sequence[int],
    num_processes: int,
) -> typing.List[typing.List[int]]:
    """The tiles each rank owns: from a directive ("unique": one tile per rank,
    "round_robin" or "shared": every rank owns every tile) or an explicit
    sequence with one collection of tile indexes per rank, returned sorted
    without duplicates. Tiles may be left without an owner. The library
    checks the tile indexes against the grid."""
    total_tiles = math.prod(grid_dimensions)
    if isinstance(rank_tile_ownership, str):
        match rank_tile_ownership.lower():
            case "unique":
                if total_tiles != num_processes:
                    raise ValueError(
                        "Cannot generate an ownership map with a unique tile per rank with given dimensions"
                    )
                return [[i] for i in range(total_tiles)]
            case "round_robin":
                return [
                    list(range(rank, total_tiles, num_processes))
                    for rank in range(num_processes)
                ]
            case "shared":
                return [list(range(total_tiles)) for _ in range(num_processes)]
            case _:
                raise ValueError(
                    "Unknown ownership directive, possible are: unique, round_robin, shared"
                )
    if len(rank_tile_ownership) != num_processes:
        raise ValueError(
            "Ownership map must be equal in length to the number of processes"
        )
    if not all(
        isinstance(tiles, collections.abc.Iterable)
        and not isinstance(tiles, (str, bytes))
        for tiles in rank_tile_ownership
    ):
        raise ValueError("Ownership map entries must be collections of tile indexes")
    # Read each entry once, so one-shot iterables work too
    ownership = [list(tiles) for tiles in rank_tile_ownership]
    is_tile = functools.partial(is_integer, ctype=tix_t)
    if not all(is_tile(t) for tiles in ownership for t in tiles):
        raise ValueError("Ownership map entries must hold integer tile indexes")
    return [sorted(set(tiles)) for tiles in ownership]
