/*
 *  node_slicing.h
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

#ifndef NODE_SLICING_H
#define NODE_SLICING_H

/**
 * @file node_slicing.h
 * @brief Slicing of the nodes of the local rank by the source mask.
 *
 * `slice_tiled_node_maps` walks the leaves of the tiles of the local rank and
 * selects the nodes that lie in the source mask, as views into the stored
 * coordinates (a slice, as defined in `node_containers.h`). The leaves are
 * grouped into chunk tasks of similar node count and sliced in parallel. It
 * relies on the node sequences and the storage of the coordinates described in
 * `node_containers.h`: a population is found in a leaf by joining the index
 * ranges of the stored vectors with the population's sequence.
 *
 * @ingroup nodes
 */

#include <cassert>
#include <cstddef>
#include <deque>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "grid_neighborhood.h"
#include "node_containers.h"
#include "sapi_forward_declarations.h"
#include "task_helpers.h"

namespace sapi {
/**
 * @brief Queue of views of the nodes selected from one leaf.
 *
 * The views point into the node collection of the grid.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT>
using FilteringCoordQueue = std::deque<IndexedCoordView<CoordT>>;

/**
 * @brief One non-empty leaf to slice into its own output queue.
 *
 * Plain data and copyable; not trivially copyable only because the copy
 * assignment of `std::pair` (`NodeSequence`) is not trivial.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup nodes
 */
template <Coordinate CoordT> struct LeafSliceJob {
  FilteringCoordQueue<CoordT> *leaf_coords_; /**< Output queue of the leaf. */
  const IndexedCoordCollection<CoordT> *coords_; /**< Stored coordinates of
                                                    the leaf. */
  NodeSequence filtering_sequence_; /**< Node sequence of the tile to select;
                                       ignored when slicing without a
                                       filter. */
};

/**
 * @brief Leaves of a tile that can hold nodes of the source mask.
 *
 * With a source mask these are the leaves that overlap it
 * (`MaskCollection::source_overlapping_leafs`), otherwise every leaf of the
 * tile.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param tile tile to list the leaves of
 * @param mask_collection masks of the calling thread
 * @return pointers to the leaves, in the order of the underlying query
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
std::deque<const Tile<CoordT> *> inline get_optional_masked_sub_tiles(
    const Tile<CoordT> &tile,
    const MaskCollection<CoordT> *const mask_collection) {
  std::deque<const Tile<CoordT> *> leaf_sub_tiles;

  if (mask_collection->has_source_mask())
    leaf_sub_tiles = mask_collection->source_overlapping_leafs(tile);
  else
    tile.insert_leaf_sub_tiles(leaf_sub_tiles);

  return leaf_sub_tiles;
}

/**
 * @brief Selects the nodes of a leaf that belong to a node sequence and lie in
 * the source mask, as views.
 *
 * The coordinates of the leaf are stored as one sorted, contiguous vector per
 * node sequence (`indexed_coord_col`). With `filtered`, each vector's index
 * range is joined with `filtering_sequence` (`join_sequences`) and only the
 * nodes of the joint range are taken; without it every node of the leaf is
 * taken and `filtering_sequence` is ignored. The nodes taken are appended as
 * views in storage order (ascending within each stored vector, vectors in the
 * order they were added), if their coordinate is in the mask (all of them if
 * `ignore_mask`). Unlike the overload in `mask_tile_processing.h`, every
 * stored vector that intersects the sequence is used, not at most one.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam ignore_mask `true` to take the nodes without testing the mask
 * @tparam filtered `true` to take only the nodes of `filtering_sequence`
 * @param[out] node_coord_pairs views of the selected nodes
 * @param indexed_coord_col the coordinate vectors of the leaf
 * @param filtering_sequence nodes of the population in the tile
 * @param mask source mask to test the nodes with (`coord_in_mask`)
 * @pre `node_coord_pairs` is empty and `indexed_coord_col` is not (asserted),
 * and each of its vectors is not empty (asserted).
 * @see slice_tiled_node_maps
 *
 * @ingroup nodes
 */
template <Coordinate CoordT, bool ignore_mask, bool filtered>
void check_insert_node_coord_pairs(
    FilteringCoordQueue<CoordT> &node_coord_pairs,
    const IndexedCoordCollection<CoordT> &indexed_coord_col,
    [[maybe_unused]] const NodeSequence &filtering_sequence,
    const Mask<CoordT> &mask) {
  static_assert(std::is_trivially_copyable_v<IndexedCoordView<CoordT>>);
  assert(node_coord_pairs.empty() && !indexed_coord_col.empty());

  if constexpr (filtered) {
    for (const auto &coord_vec : indexed_coord_col) {
      assert(!coord_vec.empty());

      // Taking into account the fact that vectors within
      // the coord_vec are sorted by coord index and contiguous
      // a quick jointure computation can be performed
      const NodeSequence original_sequence{
          coord_vec.cbegin()->first, static_cast<nodeidx_t>(coord_vec.size())};

      const auto jointure =
          join_sequences(original_sequence, filtering_sequence);

      if (jointure.second < 1)
        continue;

      const auto skip = jointure.first - original_sequence.first;
      assert(0 <= skip &&
             std::cmp_less_equal(skip + jointure.second, coord_vec.size()));
      const auto coord_it = coord_vec.begin() + skip;

      if constexpr (ignore_mask) {
        for (nodeidx_t index = 0; index < jointure.second; ++index)
          node_coord_pairs.emplace_back(coord_it + index);
      } else {
        for (nodeidx_t index = 0; index < jointure.second; ++index) {
          if (mask.coord_in_mask((coord_it + index)->second).first)
            node_coord_pairs.emplace_back(coord_it + index);
        }
      }
    }
  } else {
    for (const auto &coord_vec : indexed_coord_col) {
      assert(!coord_vec.empty());

      if constexpr (ignore_mask) {
        for (auto coord_it = coord_vec.cbegin(); coord_it != coord_vec.cend();
             ++coord_it)
          node_coord_pairs.emplace_back(coord_it);
      } else {
        for (auto coord_it = coord_vec.cbegin(); coord_it != coord_vec.cend();
             ++coord_it)
          if (mask.coord_in_mask(coord_it->second).first)
            node_coord_pairs.emplace_back(coord_it);
      }
    }
  }
}

/**
 * @brief Creates the slice jobs of a tile.
 *
 * For each non-empty leaf of the tile that can hold nodes of the source mask
 * (`get_optional_masked_sub_tiles`) it appends one empty output queue to
 * `tiled_coords` and one job that fills it to `jobs`, and the number of the
 * leaf's nodes the job takes to `job_weights`: every stored node without a
 * filter, only those in `filtering_sequence` with one. The queues stay at
 * stable addresses in the deque.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tiled_coords output queues, one appended per job
 * @param[in,out] jobs jobs to run, one appended per non-empty leaf
 * @param[in,out] job_weights number of nodes each job takes
 * @param tile_index index of the tile
 * @param filtering_sequence nodes of the population in the tile, or an empty
 * sequence when slicing without a filter
 * @param tile_grid grid of the tiles
 * @param grid_node_col node coordinates of the grid
 * @param mc_array masks of the threads (the calling thread's is used)
 * @pre `tile_index` is a tile of the local rank (asserted in range for both
 * the grid and the node collection).
 * @see slice_jobs_in_chunks
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
void collect_slice_jobs(std::deque<FilteringCoordQueue<CoordT>> &tiled_coords,
                        std::vector<LeafSliceJob<CoordT>> &jobs,
                        std::vector<nodeidx_t> &job_weights,
                        const tileidx_t tile_index,
                        const NodeSequence filtering_sequence,
                        const TileGrid<CoordT> &tile_grid,
                        const GridNodeCollection<CoordT> &grid_node_col,
                        const TAArray<MaskCollection<CoordT>> &mc_array) {
  const auto tile_nc_it = grid_node_col.cbegin() + tile_index;
  const auto tile_pos_it = tile_grid.positions_.cbegin() + tile_index;
  assert(tile_nc_it != grid_node_col.cend() &&
         tile_pos_it != tile_grid.positions_.cend());

  for (const auto &leaf_ptr : get_optional_masked_sub_tiles(
           tile_pos_it->tile_, mc_array.get_local_thread_item())) {
    const auto coord_map_it = tile_nc_it->cbegin() + leaf_ptr->index_;
    assert(coord_map_it != tile_nc_it->cend());

    if (coord_map_it->empty())
      continue;

    // The job's weight counts the nodes it takes: with a filter, only those
    // of the filtering sequence
    nodeidx_t leaf_node_count = 0;
    for (const auto &coord_vec : *coord_map_it) {
      assert(!coord_vec.empty() &&
             std::cmp_less_equal(coord_vec.size(),
                                 std::numeric_limits<nodeidx_t>::max() -
                                     leaf_node_count));
      const NodeSequence stored_sequence{
          coord_vec.cbegin()->first, static_cast<nodeidx_t>(coord_vec.size())};
      leaf_node_count +=
          filtering_sequence.second < 1
              ? stored_sequence.second
              : join_sequences(stored_sequence, filtering_sequence).second;
    }

    jobs.emplace_back(&tiled_coords.emplace_back(), &*coord_map_it,
                      filtering_sequence);
    job_weights.push_back(leaf_node_count);
  }
}

/**
 * @brief Slices the leaves of the given jobs, each into its own queue.
 *
 * Runs in the calling thread, using that thread's masks: with a source mask
 * the nodes are tested against it, otherwise all are taken.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam filtered `true` to take only the nodes of each job's filtering
 * sequence
 * @param jobs jobs to run
 * @param mc_array masks of the threads (the calling thread's is used)
 * @see check_insert_node_coord_pairs
 *
 * @ingroup nodes
 */
template <Coordinate CoordT, bool filtered>
void slice_leaf_jobs(const std::span<const LeafSliceJob<CoordT>> &jobs,
                     const TAArray<MaskCollection<CoordT>> &mc_array) {
  const auto mask_collection = mc_array.get_local_thread_item();
  for (const auto &job : jobs) {
    if (mask_collection->has_source_mask())
      check_insert_node_coord_pairs<CoordT, false, filtered>(
          *job.leaf_coords_, *job.coords_, job.filtering_sequence_,
          mask_collection->source_mask_);
    else
      check_insert_node_coord_pairs<CoordT, true, filtered>(
          *job.leaf_coords_, *job.coords_, job.filtering_sequence_,
          mask_collection->source_mask_);
  }
}

/**
 * @brief Runs the slice jobs as OpenMP tasks, each task taking a chunk of
 * jobs of similar node count.
 *
 * One task per leaf costs more than the slicing itself when leaves hold few
 * nodes, so the jobs are grouped into consecutive ranges of similar total
 * weight (`chunk_bounds`). The function returns when all tasks have finished.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @tparam filtered `true` to take only the nodes of each job's filtering
 * sequence
 * @param jobs jobs to run
 * @param job_weights number of nodes each job takes, as long as `jobs`
 * @param mc_array masks of the threads (each task uses its thread's)
 * @pre Called by a single thread of a parallel region (the tasks are spawned
 * by it); several threads calling it would each slice all jobs.
 * @see slice_leaf_jobs
 *
 * @ingroup nodes
 */
template <Coordinate CoordT, bool filtered>
void slice_jobs_in_chunks(const std::vector<LeafSliceJob<CoordT>> &jobs,
                          const std::vector<nodeidx_t> &job_weights,
                          const TAArray<MaskCollection<CoordT>> &mc_array) {
  if (jobs.empty())
    return;

  const auto bounds = chunk_bounds(job_weights, get_num_chunks());

#pragma omp taskgroup
  for (std::size_t chunk = 0; chunk + 1 < bounds.size(); ++chunk) {
    assert(0 <= bounds[chunk] && bounds[chunk] <= bounds[chunk + 1]);
    const std::span<const LeafSliceJob<CoordT>> chunk_jobs(
        jobs.data() + bounds[chunk],
        static_cast<std::size_t>(bounds[chunk + 1] - bounds[chunk]));
#pragma omp task default(none) shared(mc_array) firstprivate(chunk_jobs)
    slice_leaf_jobs<CoordT, filtered>(chunk_jobs, mc_array);
  }
}

/**
 * @brief Slices the nodes of the local rank that lie in the source mask.
 *
 * The slice is the nodes of a population (or of the whole grid) held by the
 * local rank's tiles whose coordinate is in the source mask of the calling
 * thread, or all of them if no source mask is set. With `dist_tns` the nodes
 * are restricted to the population: each tile of the local rank gives only its
 * sub-sequence of the node sequence; without it every locally owned tile is
 * sliced in full. The leaves are sliced in OpenMP tasks.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param dist_tns node sequences of the population by rank and tile, or
 * `nullptr` to slice every locally owned tile in full
 * @param tile_grid split grid
 * @param grid_neighborhood tile ownership of the grid
 * @param grid_node_col node coordinates of the grid
 * @param mc_array masks of the threads
 * @return one queue of views per non-empty leaf that can hold nodes of the
 * source mask (a queue is empty if none of its nodes passes), empty when the
 * local rank has no tiles or, with `dist_tns`, no nodes of the population; the
 * views point into `grid_node_col`
 * @pre The grid is split, the tile ownership is set and the masks are
 * initialized (asserted).
 *
 * @ingroup nodes
 */
template <Coordinate CoordT>
std::deque<FilteringCoordQueue<CoordT>>
slice_tiled_node_maps(const DistributedTiledNodeSequenceMap *const dist_tns,
                      const TileGrid<CoordT> &tile_grid,
                      const GridNeighborhood &grid_neighborhood,
                      const GridNodeCollection<CoordT> &grid_node_col,
                      const TAArray<MaskCollection<CoordT>> &mc_array) {
  assert(tile_grid.has_split_ && grid_neighborhood.has_owners_ &&
         mc_array.is_initialized());

  std::deque<FilteringCoordQueue<CoordT>> tiled_coords;
  // A rank without tiles has no nodes to slice
  if (grid_node_col.empty())
    return tiled_coords;
  // Without a filter every locally owned tile is sliced in full
  const TileIdxNodeSequenceMap *local_tns = nullptr;
  if (dist_tns != nullptr) {
    // Also covers an empty population (no rank has nodes)
    auto local_tile_seq_map_it = dist_tns->find(grid_neighborhood.local_rank_);
    if (local_tile_seq_map_it == dist_tns->end())
      return tiled_coords;

    local_tns = &local_tile_seq_map_it->second;
  }

#pragma omp parallel default(none)                                             \
    shared(tile_grid, grid_neighborhood, grid_node_col, mc_array,              \
               tiled_coords, local_tns)
#pragma omp master
  {
    std::vector<LeafSliceJob<CoordT>> jobs;
    std::vector<nodeidx_t> job_weights;

    if (local_tns != nullptr) {
      for (const auto &[tile_index, sequence] : *local_tns)
        collect_slice_jobs(tiled_coords, jobs, job_weights, tile_index,
                           sequence, tile_grid, grid_node_col, mc_array);
      slice_jobs_in_chunks<CoordT, true>(jobs, job_weights, mc_array);
    } else {
      for (const auto tile_index : *grid_neighborhood.locally_owned_tiles_)
        collect_slice_jobs(tiled_coords, jobs, job_weights, tile_index,
                           NodeSequence{}, tile_grid, grid_node_col, mc_array);
      slice_jobs_in_chunks<CoordT, false>(jobs, job_weights, mc_array);
    }
  }

  return tiled_coords;
}
} // namespace sapi

#endif
