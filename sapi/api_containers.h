/*
 *  api_containers.h
 *
 *  This file is part of NEST GPU.
 *
 *  Copyright (C) 2021 The NEST Initiative
 *
 *  NEST GPU is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  NEST GPU is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#ifndef SAPI_CONTAINERS_H
#define SAPI_CONTAINERS_H

/**
 * @file api_containers.h
 * @brief The plain structures that cross the C boundary: arrays, pairs, the
 * read-only views and the parameter structures.
 *
 * Every structure here has standard layout, so the C layer and Python can read
 * it field by field. Each one is mirrored by a ctypes `Structure` (or ctypes
 * generic) in `pythonlib/ll_sapi.py` and listed in the ABI layout table (see
 * the group `capi`). The typedefs of `sapi_config.h` fix the width of every
 * scalar.
 *
 * Arrays are `ArrayT` (a size and a pointer) whose memory a `GC` owns; the
 * input structures `GPStruct`, `MPStruct` and `CPStruct` hold the arrays that
 * Python filled, and the converters of `api_converters.h` turn them into the
 * manager's parameter structures. The view structures
 * (`CoordinatesViewStruct`, `ConnectionsViewStruct`,
 * `ConnectionCountsViewStruct`, `GridViewStruct`) hold pointers into data they
 * do not own (see the group
 * `capi` for how long it is valid). Where a structure has a count of values
 * and a pointer, a count of 0 goes with a null pointer.
 *
 * @ingroup capi
 */

#include "garbage_collector.h"
#include "sapi_config.h"

namespace sapi {
/**
 * @brief Pair of values with a fixed layout, mirrored by `pair_template` of
 * `ll_sapi.py`.
 *
 * @tparam L type of the first value
 * @tparam R type of the second value
 */
template <typename L, typename R> struct PairT {
  L first_;  /**< First value. */
  R second_; /**< Second value. */
};

/**
 * @brief Triplet of values with a fixed layout, mirrored by
 * `triplet_template` of `ll_sapi.py`.
 *
 * @tparam T0 type of the first value
 * @tparam T1 type of the second value
 * @tparam T2 type of the third value
 */
template <typename T0, typename T1, typename T2> struct TripletT {
  T0 first_;  /**< First value. */
  T1 second_; /**< Second value. */
  T2 third_;  /**< Third value. */
};

/**
 * @brief Array handed across the C boundary: a size and a pointer to as many
 * elements, mirrored by `array_template` of `ll_sapi.py`.
 *
 * The memory belongs to a `GC` (`resize`), which frees it when the collector
 * is freed. An array of size 0 has a null pointer. Nested arrays (`ArrayT` of
 * `ArrayT`) hold one array per element, each sized by its own `resize`.
 * Strings travel as `CharArray` including the terminating null character
 * (`charray_to_string` gives the empty string for size 0, whatever the
 * pointer, and rejects an array of size 1 or more that does not end in
 * `'\0'`).
 *
 * @tparam T type of the elements
 */
template <typename T> struct ArrayT {
  std::size_t size_ = 0; /**< Number of elements. */
  T *array_ = nullptr;   /**< First element; null when `size_` is 0. */

  /**
   * @brief Sets the size and allocates the elements in a collector.
   *
   * The elements are value-initialized. The previous elements stay in their
   * collector until it is freed.
   *
   * @param size number of elements
   * @param[in,out] gc collector that owns the new elements
   */
  void resize(const std::size_t size, GC &gc) {
    size_ = size;
    array_ = gc.make_collected<T>(size);
  }
};

/**
 * @brief Array of pairs, such as a map from keys to values.
 *
 * @tparam K type of the keys
 * @tparam V type of the values
 */
template <typename K, typename V> using PairArrayT = ArrayT<PairT<K, V>>;

extern "C" {
/**
 * @brief Read-only view of positions, with or without node indexes: the
 * positions given to `CAPI::insert_positions_in_grid`, the leftovers it
 * returns, and the nodes of `CAPI::view_node_positions`.
 *
 * Mirrored by `CoordinatesViewStruct` in `ll_sapi.py`. The coordinates are
 * stored per dimension (every x, then every y, then every z), so the
 * coordinate of axis `a` of point `i` is `coordinates_[i + a * count_]` and,
 * as an array, the view has the shape (dimensions, points): NumPy reads each
 * axis as a contiguous row, and the transposed (points, dimensions) view needs
 * no copy either. The library reads and writes it one axis at a time, which
 * costs no more than one point at a time (its insertion copies the positions
 * anyway, and its export gathers them from the leaves). `indexes_` is set only
 * for nodes and is ignored on input. A view without points has `count_` 0 and
 * null pointers; the library sets `dimensions_` also then.
 */
struct CoordinatesViewStruct {
  /** Coordinates per point, 2 or 3 (0 only in an empty default view). */
  dim_t dimensions_ = 0;
  /** Number of points (not values). */
  std::size_t count_ = 0;
  /** Node index of each point, or null for positions without nodes. */
  const nodeidx_t *indexes_ = nullptr;
  /** The coordinates, `dimensions_ * count_` values, per dimension. */
  const space_t *coordinates_ = nullptr;
};

/**
 * @brief Read-only view of the connections that the local rank holds with one
 * partner rank, in partitions.
 *
 * Mirrored by `ConnectionsViewStruct` in `ll_sapi.py`. Partition `i` holds
 * `partition_sizes_[i]` connections as four parallel arrays: connection `j`
 * is the quadruple `sources_[i][j]`, `targets_[i][j]`, `weights_[i][j]` and
 * `delays_[i][j]` (see `ConnectionVectors`). The four arrays of each
 * partition belong to the manager's cached connections; the tables of pointers
 * to them belong to the collector. A view without partitions has
 * `num_partitions_` 0 and null pointers.
 */
struct ConnectionsViewStruct {
  /** Number of partitions. */
  std::size_t num_partitions_ = 0;
  /** Number of connections of each partition. */
  std::size_t *partition_sizes_ = nullptr;
  /** Per partition, the source node index of each connection. */
  const conn_index_t **sources_ = nullptr;
  /** Per partition, the target node index of each connection. */
  const conn_index_t **targets_ = nullptr;
  /** Per partition, the weight of each connection. */
  const conn_param_t **weights_ = nullptr;
  /** Per partition, the delay of each connection. */
  const conn_param_t **delays_ = nullptr;
};

/**
 * @brief Read-only view of the number of connections of a connection call
 * with each partner rank (`CAPI::view_connection_counts`).
 *
 * Mirrored by `ConnectionCountsViewStruct` in `ll_sapi.py`; see
 * `ConnectionCounts`. The two incoming arrays have `incoming_ranks_` entries
 * and the two outgoing ones `outgoing_ranks_`; a count of 0 goes with null
 * pointers.
 */
struct ConnectionCountsViewStruct {
  /** Partner ranks with incoming connections. */
  std::size_t incoming_ranks_ = 0;
  /** Partner ranks with outgoing connections. */
  std::size_t outgoing_ranks_ = 0;
  /** Partner ranks that hold the sources of the incoming connections. */
  const vp_t *source_ranks_ = nullptr;
  /** Number of incoming connections from each of `source_ranks_`. */
  const std::size_t *incoming_counts_ = nullptr;
  /** Partner ranks that hold the targets of the outgoing connections. */
  const vp_t *target_ranks_ = nullptr;
  /** Number of outgoing connections to each of `target_ranks_`. */
  const std::size_t *outgoing_counts_ = nullptr;
};

/**
 * @brief Read-only view of the vertices of the tiles and leaves that the
 * local rank owns (`CAPI::view_grid_vertices`).
 *
 * Mirrored by `GridViewStruct` in `ll_sapi.py`; see `GridVertexMap`. Each
 * vertex stores its `dimensions_` coordinates consecutively (x, y, then z),
 * so as arrays the vertices have the shapes (tiles, vertices, dimensions) and
 * (tiles, leaves, vertices, dimensions). Unlike the per-dimension
 * `CoordinatesViewStruct`, they come in polygons of a fixed vertex count,
 * which plotting libraries take point by point, and point by point is also
 * the cheapest export from the tiles (`GridVertexMap` gives the measurement).
 * On an unsplit grid every tile is its own only leaf, and `leaf_vertices_`
 * equals `tile_vertices_`.
 * The counts per tile and per leaf are those of the first owned tile and its
 * first leaf and apply to every tile. On a rank without tiles every count is 0
 * and the pointers are null; `dimensions_` is still set.
 */
struct GridViewStruct {
  /** Coordinates per vertex, 2 or 3. */
  dim_t dimensions_ = 0;
  /** Number of tiles owned. */
  std::size_t num_tiles_ = 0;
  /** Number of leaves of each tile. */
  std::size_t leaves_per_tile_ = 0;
  /** Number of vertices of a tile. */
  std::size_t vertices_per_tile_ = 0;
  /** Number of vertices of a leaf. */
  std::size_t vertices_per_leaf_ = 0;

  /** Tile index of each tile, ascending. */
  const tileidx_t *tile_indexes_ = nullptr;
  /**
   * Vertices of the tiles: for each tile its vertices in order
   * (`num_tiles_ * vertices_per_tile_ * dimensions_` values).
   */
  const space_t *tile_vertices_ = nullptr;
  /**
   * Vertices of the leaves: for each tile each of its leaves in order, and for
   * each leaf its vertices in order (`num_tiles_ * leaves_per_tile_ *
   * vertices_per_leaf_ * dimensions_` values).
   */
  const space_t *leaf_vertices_ = nullptr;
};

/**
 * @brief An index that may be absent: `first_` tells whether `second_` is set.
 *
 * It carries optional arguments (the population of `CAPI::view_node_positions`,
 * where an unset index means every population) and the results of the C
 * functions that return a number (the local rank, the process and thread
 * counts, the seed, a connection call index), where an unset `first_` means
 * the call failed and the error is held by the error state of the simulator.
 */
typedef PairT<bool, std::size_t> OptionalIndex;

/**
 * @brief A population created by the C layer: its index in the manager and
 * the local rank's node sequence.
 *
 * `first_` is the index of the population (for later manager calls),
 * `second_` the index of the first node of the local rank's sequence and
 * `third_` its node count. The last two are -1 on a rank that holds no
 * nodes of the population.
 */
typedef TripletT<std::size_t, nodeidx_t, nodeidx_t> SpatialNodeSequence;

/** @brief Array of characters; a string includes its terminating null. */
typedef ArrayT<char> CharArray;
/** @brief Array of coordinates or other real parameters. */
typedef ArrayT<space_t> SpaceTArray;
/** @brief Array of tile indexes. */
typedef ArrayT<tileidx_t> TileIdxArray;
/** @brief Array of sizes; the entries of the ABI layout table. */
typedef ArrayT<std::size_t> SizeTArray;

/** @brief Array of strings. */
typedef ArrayT<CharArray> NestedCharArray;
/** @brief Array of arrays of real parameters. */
typedef ArrayT<SpaceTArray> NestedSpaceTArray;
/** @brief Array of arrays of tile indexes, such as one set per rank. */
typedef ArrayT<TileIdxArray> NestedTileIdxArray;

/**
 * @brief Node sequences of a population: for each rank, for each tile with
 * nodes, the first node index and the node count of the local rank's share of
 * it.
 *
 * Copy of a `DistributedTiledNodeSequenceMap`
 * (`CAPI::get_distributed_node_sequences`).
 */
typedef PairArrayT<vp_t, PairArrayT<tileidx_t, PairT<nodeidx_t, nodeidx_t>>>
    TiledNodeSequencePairArray;

/** @brief Recorded time of each timer of the local rank, by timer name. */
typedef PairArrayT<CharArray, double> RankTimerDataPairArray;
/** @brief Recorded times of each timer, one per thread, by timer name. */
typedef PairArrayT<CharArray, ArrayT<double>> ThreadTimerDataPairArray;
/**
 * @brief The recorded times of the pipeline steps: those of the local rank,
 * then those of each thread (copy of `RecordedTimes`).
 */
typedef PairT<RankTimerDataPairArray, ThreadTimerDataPairArray>
    RecordedTimesArrayPair;

/** @brief Connection views by partner rank. */
typedef PairArrayT<vp_t, ConnectionsViewStruct> ConnectionsViewPairArray;
/**
 * @brief The connections of a connection call: the incoming ones (`first_`)
 * and the outgoing ones (`second_`) by partner rank.
 *
 * View of a `DistributedConnectionInfo`, see its two maps.
 */
typedef PairT<ConnectionsViewPairArray, ConnectionsViewPairArray>
    RemoteConnectionsViewPair;

/**
 * @brief The names that each registry accepts: the registry key and the list
 * of its names (`CAPI::get_parameter_names`).
 *
 * The keys are `tile_shapes`, `mask_shapes`, `distribution_modes`,
 * `connection_rules`, `unary_functions`, `displacement_functions` and
 * `random_generators`.
 */
typedef PairArrayT<CharArray, NestedCharArray> ParameterNamesPairArray;

/**
 * @brief Result of the C function that generates a population: whether it
 * succeeded and the population.
 *
 * `first_` false means the call failed and the error is held by the error
 * state of the simulator; `second_` is then unspecified.
 */
typedef PairT<bool, SpatialNodeSequence> NodeGenerationResult;

/**
 * @brief Result of the C function that inserts positions: whether it
 * succeeded, the population and the positions that lie outside the grid.
 *
 * `first_` false means the call failed (also when no position was placed) and
 * `third_` is then null; `second_` is unspecified. The leftover positions are
 * a view in the collector, per dimension and without node indexes.
 */
typedef TripletT<bool, SpatialNodeSequence, CoordinatesViewStruct *>
    NodeInsertionResult;

/**
 * @brief The ABI layout table (`CAPI::get_abi_layout`): the path of each type
 * and its entry.
 *
 * The path is the type name, then `.<field index>` for each structure field in
 * declaration order and `*` for each pointer level. The entry is the
 * `ABI_KIND`, `sizeof` and `alignof` of the type, followed by the field
 * offsets in declaration order for a structure.
 */
typedef PairArrayT<CharArray, SizeTArray> AbiLayoutPairArray;

/**
 * @brief Parameters of the tile grid, as Python fills them
 * (`CAPI::generate_tile_grid`, `CAPI::centered_grid_origin`).
 *
 * Mirrored by `GPStruct` in `ll_sapi.py`; `gpstruct_to_grid_params` turns it
 * into `GridParameters` (`spatial_containers.h`), where each value is
 * validated at its use. The size of `grid_dimensions_` is the dimension of the
 * grid, 2 or 3.
 *
 * The side lengths per tile shape (`validate_tile_parameters_2D` and
 * `validate_tile_parameters_3D`):
 * - 2D: rectangle `{edge_length}` (square) or `{width_length, height_length}`;
 *   triangle `{leg_length}` or `{first_leg_length, second_leg_length}` (the
 *   legs of the right angle); hexagon `{side_length}`;
 * - 3D: the face lengths first, the height last: box `{edge_length}` (cube),
 *   `{edge_length, height_length}` or `{width_length, depth_length,
 *   height_length}`; triangular prism `{leg_length}`, `{leg_length,
 *   height_length}` or `{first_leg_length, second_leg_length,
 *   height_length}`; hexagonal prism `{side_length}` or `{side_length,
 *   height_length}`.
 */
struct GPStruct {
  /** Origin of the grid, one value per dimension. */
  SpaceTArray grid_origin_;
  /** Number of tiles along each dimension. */
  TileIdxArray grid_dimensions_;

  /** Name of the tile shape, one of `tile_shapes` of `get_parameter_names`. */
  CharArray tile_type_;
  /** Side lengths of the tiles; the count and meaning depend on the shape. */
  SpaceTArray tile_side_lengths_;
  /**
   * Angles of the grid in degrees (real-valued), turned clockwise like the
   * tiles and the ellipse mask: one angle in 2D; in 3D up to three `{alpha,
   * beta, gamma}` for `R = Rz(alpha) Ry(beta) Rx(gamma)`, where missing angles
   * are 0.
   */
  SpaceTArray tile_angular_offsets_;

  /**
   * Whether the number of splits is computed from the expected node counts
   * instead of taken from `num_splits_`.
   */
  bool compute_splits_ = false;
  /** Number of splits of every tile, used when `compute_splits_` is false. */
  split_t num_splits_ = 0;
  /** Expected number of nodes in the whole grid, for `compute_splits_`. */
  nodeidx_t expected_total_nodes_ = 0;
  /** Expected number of nodes in a leaf, for `compute_splits_`. */
  nodeidx_t expected_nodes_per_leaf_ = 0;
};

/**
 * @brief Names and parameters of the masks of a call, as Python fills them
 * (`CAPI::compute_spatial_connections`, `CAPI::view_node_positions`).
 *
 * Mirrored by `MPStruct` in `ll_sapi.py`; `mpstruct_to_mask_params` turns it
 * into `MaskParameters` (`spatial_containers.h`), which says which masks a
 * call needs: a mask with an empty name is unset.
 *
 * The parameters by shape:
 * - 2D: circular `{radius}`; elliptical `{semi-axis x, semi-axis y[, rotation
 *   in degrees, clockwise]}`; annular `{inner radius, outer radius}`;
 *   parallelogram `{half-edge e0, half-edge e1}` centered on the anchor
 *   (corners anchor +- e0 +- e1); triangular `{edge vector 0, edge vector 1}`
 *   from the anchor vertex;
 * - 3D: spherical `{radius}`; ellipsoidal `{semi-axes x, y, z[, angles alpha,
 *   beta, gamma in degrees, turned like the tiles]}`; parallelepiped
 *   `{half-edges e0, e1, e2}` centered on the anchor; tetrahedral `{edge
 *   vectors 0, 1, 2}` from the anchor vertex; spherical_shell `{inner radius,
 *   outer radius}`.
 */
struct MPStruct {
  /** Shape name of the blueprint. */
  CharArray mask_blueprint_name_;
  /** Shape parameters of the blueprint. */
  SpaceTArray mask_blueprint_params_;
  /** Offset of the blueprint's anchor from the driver node. */
  SpaceTArray mask_blueprint_offset_;
  /** Shape name of the source mask. */
  CharArray source_mask_name_;
  /** Origin of the source mask. */
  SpaceTArray source_mask_origin_;
  /** Shape parameters of the source mask. */
  SpaceTArray source_mask_params_;
  /** Offset of the source mask's anchor from its origin. */
  SpaceTArray source_mask_offset_;
  /** Shape name of the target mask. */
  CharArray target_mask_name_;
  /** Origin of the target mask. */
  SpaceTArray target_mask_origin_;
  /** Shape parameters of the target mask. */
  SpaceTArray target_mask_params_;
  /** Offset of the target mask's anchor from its origin. */
  SpaceTArray target_mask_offset_;
};

/**
 * @brief Parameters of a connection call, as Python fills them
 * (`CAPI::compute_spatial_connections`).
 *
 * Mirrored by `CPStruct` in `ll_sapi.py`; `cpstruct_to_conn_params` turns it
 * into `ConnectionParameters` (`spatial_containers.h`), which describes each
 * field. The weight, the delay and the probability are each a displacement
 * function and a chain of unary functions, given by registered names and
 * parameter arrays.
 */
struct CPStruct {
  // Control parameters
  /** Whether the grid wraps at its edges. */
  bool edge_wrap_ = false;
  /** Whether to test only the neighborhood. */
  bool only_neighborhood_ = false;
  /** Whether a pair can connect twice. */
  bool allow_multiplicity_ = false;
  /** Whether a node can self-connect. */
  bool allow_self_connections_ = false;
  /** Whether to split into partitions. */
  bool partition_connections_ = false;
  /** Fixed degree of the fixed-degree rules, the cap of the pairwise ones. */
  count_t connection_counts_ = 0;

  /** Name of the connection rule. */
  CharArray rule_;

  /** Name of the displacement function of the weight. */
  CharArray weight_df_name_;
  /** Parameters of the weight's displacement function. */
  SpaceTArray weight_df_params_;
  /** Names of the unary functions of the weight, in application order. */
  NestedCharArray weight_ufs_names_;
  /** Parameters of each unary function of the weight. */
  NestedSpaceTArray weight_ufs_params_;

  /** Name of the displacement function of the delay. */
  CharArray delay_df_name_;
  /** Parameters of the delay's displacement function. */
  SpaceTArray delay_df_params_;
  /** Names of the unary functions of the delay, in application order. */
  NestedCharArray delay_ufs_names_;
  /** Parameters of each unary function of the delay. */
  NestedSpaceTArray delay_ufs_params_;

  /** Name of the displacement function of the probability. */
  CharArray prob_df_name_;
  /** Parameters of the probability's displacement function. */
  SpaceTArray prob_df_params_;
  /** Names of the unary functions of the probability, in application order. */
  NestedCharArray prob_ufs_names_;
  /** Parameters of each unary function of the probability. */
  NestedSpaceTArray prob_ufs_params_;
};
}
} // namespace sapi

#endif
