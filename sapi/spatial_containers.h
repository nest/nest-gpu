/*
 *  spatial_containers.h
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

#ifndef SPATIAL_CONTAINERS_H
#define SPATIAL_CONTAINERS_H

/**
 * @file spatial_containers.h
 * @brief Plain structures of the manager's interface: the grid, mask and
 * connection parameters it takes, and the node positions, grid vertices and
 * connection counts it returns.
 *
 * The parameter structures are filled from the C structures of the CAPI
 * (`gpstruct_to_grid_params`, `mpstruct_to_mask_params` and
 * `cpstruct_to_conn_params` in `api_converters.h`) and hold names of
 * registered creators and their parameter vectors. Each input is validated
 * where it is used (the grid inputs by `construct_gf_collection` and the
 * manager's grid initialization (the number of splits), the masks by
 * `create_mask_collection`, the connection inputs by the manager and the
 * generators). The result structures are exposed as read-only zero-copy CAPI
 * views (`api_converters.h`), valid until the garbage collector frees them.
 * Each structure is documented as a member of the group of its topic: grids,
 * masks, nodes or connections (the connection terms are defined in
 * `connection_containers.h`).
 *
 * @ingroup grids
 * @ingroup masks
 * @ingroup nodes
 * @ingroup connections
 */

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "sapi_config.h"

namespace sapi {
/**
 * @brief Positions as flat arrays stored per dimension, with or without node
 * indexes.
 *
 * `SpatialManager::get_nodes` fills it with the nodes of the local rank's
 * leaves (restricted to those that lie in the source mask when one is set,
 * optionally of one population) and their indexes, with only `dimensions_`
 * set when no node qualifies. `SpatialManager::insert_positions_in_grid`
 * returns its leftover positions in one, without node indexes. The
 * coordinates are stored per dimension: every x, then every y (then every z),
 * so the coordinate of axis `a` of point `i` is `coordinates_[i + a * n]` for
 * `n` points.
 *
 * @ingroup nodes
 */
struct CoordinatesVector {
  /** Creates an empty coordinates vector. */
  CoordinatesVector() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  CoordinatesVector(const CoordinatesVector &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  CoordinatesVector(CoordinatesVector &&) noexcept = default;
  /** Destroys the coordinates vector. */
  ~CoordinatesVector() noexcept = default;
  /** @cond */
  // See the copy constructor
  CoordinatesVector &operator=(const CoordinatesVector &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  CoordinatesVector &operator=(CoordinatesVector &&) noexcept = default;

  /** Number of coordinates of each position, 2 or 3; 0 only by default. */
  dim_t dimensions_ = 0;
  /**
   * Node index of each node (unique per rank across a grid's populations);
   * empty for positions without nodes.
   */
  std::vector<nodeidx_t> indexes_;
  /** The positions, `dimensions_` values per point. */
  std::vector<space_t> coordinates_;
};

/**
 * @brief Vertices of the tiles the local rank owns and of their leaves,
 * exported as flat arrays.
 *
 * `SpatialManager::get_grid_vertices` fills it. Everything but `dimensions_`
 * is zero or empty when the local rank owns no tile. The tiles come in
 * ascending tile index. The vertices are stored point by point (x, y(, z) of
 * each vertex in turn), so as arrays they have the shapes (tiles, vertices,
 * dimensions) and (tiles, leaves, vertices, dimensions). Unlike the
 * per-dimension `CoordinatesVector`, they come in polygons of a fixed vertex
 * count, which plotting libraries take point by point (Matplotlib's
 * `PolyCollection` takes (polygons, vertices, 2)), and the tiles store their
 * vertices point by point too: each vertex is copied with one vector move. A
 * per-dimension export was measured to execute up to 50% more instructions
 * (scalar stores to split the x, y(, z) of each vertex), up to 20% slower on
 * split grids. The counts per tile and per leaf are those of the first owned
 * tile and its first leaf; the export checks that every tile has them.
 *
 * @ingroup grids
 */
struct GridVertexMap {
  /** Creates an empty vertex export. */
  GridVertexMap() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  GridVertexMap(const GridVertexMap &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  GridVertexMap(GridVertexMap &&) noexcept = default;
  /** Destroys the vertex export. */
  ~GridVertexMap() noexcept = default;
  /** @cond */
  // See the copy constructor
  GridVertexMap &operator=(const GridVertexMap &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  GridVertexMap &operator=(GridVertexMap &&) noexcept = default;

  /** Number of coordinates of each vertex, 2 or 3. */
  dim_t dimensions_ = 0;
  /** Number of tiles the local rank owns. */
  std::size_t num_tiles_ = 0;
  /** Number of leaves of each tile. */
  std::size_t leaves_per_tile_ = 0;
  /** Number of vertices of each tile. */
  std::size_t vertices_per_tile_ = 0;
  /** Number of vertices of each leaf. */
  std::size_t vertices_per_leaf_ = 0;

  /** Tile index of each exported tile, ascending. */
  std::vector<tileidx_t> tile_indexes_;
  /**
   * Vertices of the tiles, point by point: coordinate `a` of vertex `v` of
   * tile `t` at `(t * V + v) * D + a` for tiles of `V` vertices of `D`
   * coordinates (`num_tiles_ * vertices_per_tile_ * dimensions_` values).
   */
  std::vector<space_t> tile_vertices_;
  /**
   * Vertices of the leaves, point by point: coordinate `a` of vertex `v` of
   * leaf `l` of tile `t` at `((t * L + l) * W + v) * D + a` for `L` leaves of
   * `W` vertices per tile
   * (`num_tiles_ * leaves_per_tile_ * vertices_per_leaf_ * dimensions_`
   * values), or empty when `leaves_are_tiles_`.
   */
  std::vector<space_t> leaf_vertices_;
  /**
   * Whether every tile is its own only leaf (an unsplit grid). The leaf
   * vertices then equal the tile vertices in the same layout, so they are not
   * copied: `leaf_vertices_` stays empty and the view of the leaves shows
   * `tile_vertices_`.
   */
  bool leaves_are_tiles_ = false;
};

/**
 * @brief Number of connections of a connection call with each partner rank,
 * exported as parallel arrays.
 *
 * `SpatialManager::get_connection_counts` fills it from a
 * `DistributedConnectionInfo` (`connection_containers.h`): an entry for each
 * of its partner ranks, in the unspecified order of its maps, with the number
 * of connections generated for that rank. The two incoming arrays have
 * `incoming_ranks_` entries and the two outgoing ones `outgoing_ranks_`.
 *
 * @ingroup connections
 */
struct ConnectionCounts {
  /** Creates an empty count export. */
  ConnectionCounts() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  ConnectionCounts(const ConnectionCounts &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  ConnectionCounts(ConnectionCounts &&) noexcept = default;
  /** Destroys the count export. */
  ~ConnectionCounts() noexcept = default;
  /** @cond */
  // See the copy constructor
  ConnectionCounts &operator=(const ConnectionCounts &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  ConnectionCounts &operator=(ConnectionCounts &&) noexcept = default;

  /** Number of partner ranks with incoming connections. */
  std::size_t incoming_ranks_ = 0;
  /** Number of partner ranks with outgoing connections. */
  std::size_t outgoing_ranks_ = 0;
  /** Partner ranks that hold the sources of the incoming connections. */
  std::vector<vp_t> source_ranks_;
  /** Number of incoming connections from each of `source_ranks_`. */
  std::vector<std::size_t> incoming_counts_;
  /** Partner ranks that hold the targets of the outgoing connections. */
  std::vector<vp_t> target_ranks_;
  /** Number of outgoing connections to each of `target_ranks_`. */
  std::vector<std::size_t> outgoing_counts_;
};

// ----- Input parameters -----

/**
 * @brief Parameters of the tile grid of a manager: its place, tile shape and
 * size, and the number of splits.
 *
 * Filled from `GPStruct` (`api_containers.h`, which lists the side lengths per
 * shape). `construct_gf_collection` and the manager's grid initialization
 * (the number of splits) validate the grid inputs and `centered_grid_origin`
 * (`grid_centering.h`) ignores `grid_origin_`.
 *
 * @ingroup grids
 */
struct GridParameters {
  /** Creates an empty parameter set. */
  GridParameters() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  GridParameters(const GridParameters &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  GridParameters(GridParameters &&) noexcept = default;
  /** Destroys the parameter set. */
  ~GridParameters() noexcept = default;
  /** @cond */
  // See the copy constructor
  GridParameters &operator=(const GridParameters &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  GridParameters &operator=(GridParameters &&) noexcept = default;

  /** Origin of the grid, one value per dimension. */
  std::vector<space_t> grid_origin_;
  /** Number of tiles along each dimension, all positive. */
  std::vector<tileidx_t> grid_dimensions_;

  /** Name of the tile shape, one of `TILE_SHAPE_NAMES` of the dimension. */
  std::string tile_type_;
  /** Side lengths of the tiles; the count and meaning depend on the shape. */
  std::vector<space_t> tile_side_lengths_;
  /** Angles of the grid in degrees, turned clockwise. */
  std::vector<space_t> tile_angular_offsets_;

  /**
   * Whether the number of splits is computed from the expected node counts
   * (`compute_minimal_splits`) instead of taken from `num_splits_`.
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
 * @brief Names and parameters of the masks of a call: the blueprint and the
 * source and target masks.
 *
 * Filled from `MPStruct` (`api_containers.h`, which lists the parameters per
 * shape) and turned into masks by `create_mask_collection`
 * (`mask_collection.h`). A mask whose name is empty is unset. A connection
 * call requires the blueprint; the node position export requires none and uses
 * the source mask when set.
 *
 * @ingroup masks
 */
struct MaskParameters {
  /** Creates an empty parameter set. */
  MaskParameters() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  MaskParameters(const MaskParameters &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  MaskParameters(MaskParameters &&) noexcept = default;
  /** Destroys the parameter set. */
  ~MaskParameters() noexcept = default;
  /** @cond */
  // See the copy constructor
  MaskParameters &operator=(const MaskParameters &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  MaskParameters &operator=(MaskParameters &&) noexcept = default;

  /** Shape name of the blueprint. */
  std::string mask_blueprint_name_;
  /** Shape parameters of the blueprint. */
  std::vector<space_t> mask_blueprint_params_;
  /** Offset of the blueprint's anchor from the driver node. */
  std::vector<space_t> mask_blueprint_offset_;
  /** Shape name of the source mask. */
  std::string source_mask_name_;
  /** Origin of the source mask. */
  std::vector<space_t> source_mask_origin_;
  /** Shape parameters of the source mask. */
  std::vector<space_t> source_mask_params_;
  /** Offset of the source mask's anchor from its origin. */
  std::vector<space_t> source_mask_offset_;
  /** Shape name of the target mask. */
  std::string target_mask_name_;
  /** Origin of the target mask. */
  std::vector<space_t> target_mask_origin_;
  /** Shape parameters of the target mask. */
  std::vector<space_t> target_mask_params_;
  /** Offset of the target mask's anchor from its origin. */
  std::vector<space_t> target_mask_offset_;
};

/**
 * @brief Parameters of a connection call: the control flags, the connection
 * rule and the numeric functors of the weight, the delay and the probability.
 *
 * Filled from `CPStruct` (`api_containers.h`). Each of the three functors is
 * a displacement function and a chain of unary functions, given by registered
 * names and parameter vectors (`construct_numeric_functor`,
 * `numeric_functors.h`); an empty displacement function name leaves the
 * functor unset. The rule and the functors become a `ConnectionGenerator`
 * (`connection_generator.h`).
 *
 * @ingroup connections
 */
struct ConnectionParameters {
  /** Creates an empty parameter set. */
  ConnectionParameters() noexcept = default;
  /** @cond */
  // Owns its containers: moved, never copied
  ConnectionParameters(const ConnectionParameters &) = delete;
  /** @endcond */
  /** Move constructor, defaulted. */
  ConnectionParameters(ConnectionParameters &&) noexcept = default;
  /** Destroys the parameter set. */
  ~ConnectionParameters() noexcept = default;
  /** @cond */
  // See the copy constructor
  ConnectionParameters &operator=(const ConnectionParameters &) = delete;
  /** @endcond */
  /**
   * @brief Move assignment, defaulted.
   *
   * @return this object
   */
  ConnectionParameters &operator=(ConnectionParameters &&) noexcept = default;

  /** Whether the grid wraps at its edges (`mask_tile_processing.h`). */
  bool edge_wrap_ = false;
  /** Whether to test only the ranks and tiles in the neighborhood. */
  bool only_neighborhood_ = false;
  /** Whether a pair can be connected more than once. */
  bool allow_multiplicity_ = false;
  /** Whether a node can connect to itself. */
  bool allow_self_connections_ = false;
  /** Whether the connections are split into partitions. */
  bool partition_connections_ = false;
  /**
   * Fixed degree of the fixed in-degree and out-degree rules, drawn per rank
   * pair (with several ranks a node gets that many connections from each
   * partner rank). For the pairwise rules, the most connections that one
   * driver node makes within a rank pair, where 0 sets no limit beyond the
   * candidate count.
   */
  count_t connection_counts_ = 0;

  /** Name of the connection rule. */
  std::string rule_;

  /** Name of the displacement function of the weight. */
  std::string weight_df_name_;
  /** Parameters of the weight's displacement function. */
  std::vector<space_t> weight_df_params_;
  /** Names of the unary functions of the weight, in application order. */
  std::vector<std::string> weight_ufs_names_;
  /** Parameters of each unary function of the weight. */
  std::vector<std::vector<space_t>> weight_ufs_params_;

  /** Name of the displacement function of the delay. */
  std::string delay_df_name_;
  /** Parameters of the delay's displacement function. */
  std::vector<space_t> delay_df_params_;
  /** Names of the unary functions of the delay, in application order. */
  std::vector<std::string> delay_ufs_names_;
  /** Parameters of each unary function of the delay. */
  std::vector<std::vector<space_t>> delay_ufs_params_;

  /** Name of the displacement function of the probability. */
  std::string prob_df_name_;
  /** Parameters of the probability's displacement function. */
  std::vector<space_t> prob_df_params_;
  /** Names of the unary functions of the probability, in application order. */
  std::vector<std::string> prob_ufs_names_;
  /** Parameters of each unary function of the probability. */
  std::vector<std::vector<space_t>> prob_ufs_params_;
};
} // namespace sapi

#endif
