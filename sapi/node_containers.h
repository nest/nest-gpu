/*
 *  node_containers.h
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

#ifndef NODE_CONTAINERS_H
#define NODE_CONTAINERS_H

/**
 * @file node_containers.h
 * @brief Containers of node counts, node sequences and node coordinates, and
 * the helpers that join node sequences.
 *
 * Terms used by the node files (`node_creation.h`, `node_insertion.h`,
 * `node_distribution.h`, `node_containers_init.h`, `node_slicing.h`):
 * - A *node index* (`nodeidx_t`) names a node within its rank. SAPI does not
 *   create the simulator's nodes: it decides how many nodes each tile and rank
 *   holds and where they lie, the caller instantiates them in the rank and
 *   passes back their indexes.
 * - A *population* is the set of nodes created in two steps: either by
 *   distributing node counts over the grid and then generating the nodes in
 *   the tiles, or by inserting positions in the grid and then inserting them
 *   in the tiles.
 * - A *node sequence* is a run of consecutive node indexes, stored as the
 *   pair (first index, number of nodes) (`NodeSequence`). A node *interval* is
 *   the same run as the half-open range [first index, end index) of indexes
 *   (`RankNodeIntervals`).
 * - Node indexes are unique per rank across the populations of a grid: the
 *   intervals of two populations of a grid that lie on the same rank never
 *   intersect (`claim_node_sequences` in `node_distribution.h` rejects a
 *   sequence that would). The reason is that a leaf keeps the coordinates of
 *   every population of the grid in one `IndexedCoordCollection`, and a
 *   population is found again in it only by intersecting the index range of
 *   each stored sequence with the population's node sequence
 *   (`join_sequences`), so a reused index would merge two populations in
 *   views and connections. Gaps between the intervals and any order of first
 *   indexes are allowed. The record belongs to one grid.
 * - A *leaf collection* (`LeafNodeCollection`) holds the node coordinates of
 *   one tile: one `IndexedCoordCollection` per leaf of the tile, indexed by
 *   leaf index. The *grid node collection* (`GridNodeCollection`) holds one
 *   leaf collection per tile of the grid, indexed by tile index; only the
 *   tiles the local rank owns are filled. The terms leaf, leaf index and
 *   partition are defined in `tile_geometry.h`.
 * - The *distribution* of a population is how its global node sequence is
 *   spread over the tiles and ranks. The number of nodes of each tile is drawn
 *   at random (`node_distribution.h`, `node_creation.h`) and aggregated by the
 *   ranks that own the tile (`RankTileIdxNodeCountPairs`); the caller
 *   instantiates each rank's nodes and returns one sequence per rank, whose
 *   indexes are then handed to the rank's tiles in turn, as one consecutive
 *   sub-sequence per tile (`DistributedTiledNodeSequenceMap`,
 *   `consolidate_node_sequences_per_tile_per_rank`). Within a tile, the
 *   tile's sequence is cut into consecutive runs, one per leaf that holds
 *   nodes.
 * - A *slice* is the part of a population that the local rank holds and that
 *   lies in a source mask (`node_slicing.h`).
 *
 * @ingroup nodes
 */

#include <algorithm>
#include <deque>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Run of consecutive node indexes: the first index and the number of
 * nodes.
 *
 * The index range is [`first`, `first + second`).
 *
 * @ingroup nodes
 */
typedef std::pair<nodeidx_t, nodeidx_t> NodeSequence;

/**
 * @brief Node sequence held by each tile, by tile index.
 *
 * Only tiles with at least one node of the population appear.
 *
 * @ingroup nodes
 */
typedef std::unordered_map<tileidx_t, NodeSequence> TileIdxNodeSequenceMap;

/**
 * @brief Node sequence instantiated in each MPI rank, by rank.
 *
 * Holds one sequence per rank with nodes and none for a rank without nodes;
 * the caller that instantiates the nodes fills it for every rank
 * (`consolidate_node_sequences_per_tile_per_rank` checks it).
 *
 * @ingroup nodes
 */
typedef std::unordered_map<vp_t, NodeSequence> RankNodeSequenceMap;

/**
 * @brief Node index intervals of the populations of a grid, by MPI rank and
 * first index.
 *
 * Each rank maps the first index of an interval to its end, so the interval is
 * [first, end). The intervals of a rank are disjoint (`claim_node_sequences`).
 *
 * @ingroup nodes
 */
typedef std::unordered_map<vp_t, std::map<nodeidx_t, nodeidx_t>>
    RankNodeIntervals;

/**
 * @brief Node sequences of a population, by MPI rank and then by tile index.
 *
 * The global node sequence of a population is distributed randomly over the
 * tiles of the grid, and each tile holds a sub-sequence of the rank's
 * sequence. A tile can be owned by several ranks, which share its nodes; the
 * tile sequences are aggregated by owning rank, each rank holding its share of
 * the tile. Only ranks with nodes and tiles with at least one node appear.
 * It is built from the node counts of every rank, so each rank holds the
 * sequences of all ranks.
 *
 * @ingroup nodes
 */
typedef std::unordered_map<vp_t, TileIdxNodeSequenceMap>
    DistributedTiledNodeSequenceMap;

/**
 * @brief Node counts indexed by rank or by tile index.
 *
 * Given a number of processes or a number of tiles, the vector holds the
 * number of nodes in each rank or tile; the position of a count is the rank
 * or the tile index.
 *
 * @ingroup nodes
 */
typedef std::vector<nodeidx_t> NodeCountVector;

/**
 * @brief Node counts of the tiles of one rank, each paired with its tile
 * index.
 *
 * The tiles a rank owns need not have contiguous indexes, so each count is
 * paired with its tile index. The queue order fixes which part of the rank's
 * node sequence each tile gets: the sequence is handed out tile by tile in
 * this order (tiles with no node are skipped).
 *
 * @ingroup nodes
 */
typedef std::deque<std::pair<tileidx_t, nodeidx_t>> TileIdxNodeCountPairs;

/**
 * @brief Tiled node counts of every rank, indexed by the owning rank.
 *
 * After the node counts of the tiles are drawn during the assignment of the
 * global node sequence, every rank holds one queue of (tile index, count)
 * pairs per rank, the queue at position `r` holding the tiles owned by rank
 * `r`.
 *
 * @ingroup nodes
 */
typedef std::vector<TileIdxNodeCountPairs> RankTileIdxNodeCountPairs;

/**
 * @brief Node coordinates grouped by the tile (or leaf) they fall in, by
 * index.
 *
 * Built when node positions are inserted into the grid: the bounding box tree
 * of the grid assigns each position to a tile, and within a tile the
 * positions are grouped by leaf index.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using TiledCoordMap = std::unordered_map<tileidx_t, std::deque<CoordT>>;

/**
 * @brief Vector of (node index, coordinate) pairs.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using IndexedCoordinates = std::vector<std::pair<nodeidx_t, CoordT>>;

/**
 * @brief Node coordinates stored in one leaf, one vector per population.
 *
 * Each entry is the vector of (node index, coordinate) pairs of one node
 * sequence placed in the leaf: its indexes are consecutive and ascending, so
 * the vector is sorted by index and its first element holds the first node
 * index of the sequence. Its length is the size of the sequence. A population
 * is found in the collection only by intersecting the index ranges of the
 * entries with the population's node sequence (`join_sequences`), which is why
 * node indexes are unique per rank across the populations of a grid (see the
 * file description).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using IndexedCoordCollection =
    std::deque<std::vector<std::pair<nodeidx_t, CoordT>>>;

/**
 * @brief Node coordinates of the leaves of one tile, indexed by leaf index.
 *
 * Its length is the number of leaves of the tile. When node coordinates are
 * generated or inserted, a leaf is chosen and the sequence of coordinates is
 * appended to the leaf's `IndexedCoordCollection`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using LeafNodeCollection = std::vector<IndexedCoordCollection<CoordT>>;

/**
 * @brief Node coordinates of the tiles of a grid, indexed by tile index.
 *
 * Its length is the number of tiles in the grid, or 0 on a rank that owns no
 * tile. Only the entries of the tiles the local rank owns hold leaves
 * (`initialize_local_grid_node_collection`); the others stay empty.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using GridNodeCollection = std::vector<LeafNodeCollection<CoordT>>;

/**
 * @brief View of one node of a stored coordinate vector.
 *
 * It points into the vector of the stored collection, so it is valid while
 * that collection is not changed.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using IndexedCoordView =
    typename std::vector<std::pair<nodeidx_t, CoordT>>::const_iterator;

/**
 * @brief Views of the nodes that passed a filter (a node sequence or a mask),
 * in index order.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using FilteredIndexedCoordinates = std::vector<IndexedCoordView<CoordT>>;

/**
 * @brief Filtered nodes of a tile, by leaf index; only leaves with a
 * selected node appear.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using FilteredLeafNodeCollection =
    std::unordered_map<tileidx_t, FilteredIndexedCoordinates<CoordT>>;

/**
 * @brief Iterator to one entry (leaf index and its filtered nodes) of a
 * `FilteredLeafNodeCollection`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using FilteredLeafView =
    typename FilteredLeafNodeCollection<CoordT>::const_iterator;

/**
 * @brief Filtered nodes of a grid, by tile index and then by leaf index.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using FilteredTileNodeCollection =
    std::unordered_map<tileidx_t, FilteredLeafNodeCollection<CoordT>>;

/**
 * @brief Counts the nodes a rank holds over all its tiles.
 *
 * Defined in `node_distribution.cpp`.
 *
 * @param dist_tns node sequences of a population, by rank and tile
 * @param rank rank to count the nodes of
 * @return number of nodes of the rank, 0 for a rank without nodes (absent
 * from `dist_tns`)
 *
 * @ingroup nodes
 */
largenodeidx_t count_rank_nodes(const DistributedTiledNodeSequenceMap &dist_tns,
                                vp_t rank);

/**
 * @brief Part of a sequence that another sequence covers, when the other
 * starts `shift` indexes before the first index of the sequence.
 *
 * The result starts at the first index of `origin`; its length is the number
 * of nodes of `target` left after its first `shift` indexes, clamped to the
 * range 0 to the length of `origin`. It is the intersection of the two ranges
 * when `target` starts at `origin.first - shift`.
 *
 * @param origin sequence the result is part of
 * @param target sequence that covers `origin`, starting `shift` indexes before
 * `origin.first`
 * @param shift distance between the first indexes of `target` and `origin`
 * @return the shared run, with length 0 if the ranges are disjoint
 * @pre `shift` is not negative (not checked).
 * @see join_sequences
 *
 * @ingroup nodes
 */
constexpr inline NodeSequence shift_sequence(const NodeSequence &origin,
                                             const NodeSequence &target,
                                             const nodeidx_t shift) {
  return {origin.first,
          std::min<nodeidx_t>(std::max<nodeidx_t>(target.second - shift, 0),
                              origin.second)};
}

/**
 * @brief Intersection of two node sequences.
 *
 * The result is the run of indexes in both ranges, starting at the larger of
 * the two first indexes; its length is 0 if they do not meet. It selects the
 * nodes of a population in a stored coordinate vector.
 *
 * @param left first sequence
 * @param right second sequence
 * @return the shared run (its first index is that of the later-starting
 * sequence, also when the length is 0)
 * @see shift_sequence
 *
 * @ingroup nodes
 */
constexpr inline NodeSequence join_sequences(const NodeSequence &left,
                                             const NodeSequence &right) {
  return (right.first < left.first)
             ? shift_sequence(left, right, left.first - right.first)
             : shift_sequence(right, left, right.first - left.first);
}
} // namespace sapi

#endif
