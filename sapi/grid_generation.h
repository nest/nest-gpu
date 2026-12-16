/*
 *  grid_generation.h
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

#ifndef GRID_GENERATION_H
#define GRID_GENERATION_H

/**
 * @defgroup grids Grids
 * @brief Tile grids, the grid functors that place tile origins and neighbor
 * shifts in 2D and 3D, centering, and grid generation.
 *
 * A grid is defined by its origin, its dimensions and the three grid functors
 * of its tile shape (`GFCollection`). Generating the grid creates the root tile
 * of every grid position with its neighbors and edge-wrap images, and the tree
 * of bounding boxes over the tiles (`TileGrid`, in the group `tiles`).
 */

/**
 * @file grid_generation.h
 * @brief Generation of the tile grid from the grid functors.
 *
 * Holds `generate_tile_grid`, which creates the `TilePosition` of every grid
 * position in OpenMP tasks and the bounding-box tree over the grid, and the
 * steps it is built from: the position iterator `DimensionalNavigator`, the
 * creation of a position's edge-wrap images (`generate_grid_images`) and
 * neighbors (`insert_neighbor`, `sort_neighborhood`), and the recursive
 * partition of the grid for the bounding-box tree (`partition_dimensions`,
 * `generate_bounding_box_tree`). The terms grid position, parity, tile index,
 * shift, neighbor, edge wrap and image are defined in `grid_containers.h`; the
 * tiles are split afterwards (`split_tiles_in_grid`).
 *
 * @ingroup grids
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <vector>

#include "gf_collection.h"
#include "sapi_forward_declarations.h"
#include "tile_grid.h"

namespace sapi {
// Forward definition to link with coordinate_geometry.h
template <Coordinate CoordT>
std::pair<CoordT, CoordT>
minmax_vertices(const TileVertices<CoordT> &coord_vec);

// Forward definition to link with bounding_box.h
template <Coordinate CoordT>
BoundingBox<CoordT> stack_boxes(std::vector<BoundingBox<CoordT>> &&bbs);

/**
 * @brief Iterator over all positions of a grid, or of a block of positions,
 * given by its dimensions.
 *
 * Visits the positions in index order, the first dimension varying fastest.
 * Used with `initialize` and then `get_pos_and_advance` in a loop that ends
 * when the flag it returns is `false`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct DimensionalNavigator {
  /**
   * @brief Starts the iteration at position 0 of a grid of the given
   * dimensions.
   *
   * @param grid_dimensions number of positions along each dimension
   * @pre Every dimension is positive (asserted; the grid dimensions are
   * checked in `construct_gf_collection`).
   */
  void initialize(const GridPosition<CoordT> &grid_dimensions);

  /**
   * @brief Returns the current position and moves to the next.
   *
   * The position advances along the first dimension and carries into the next
   * ones; the last advance resets it to 0 and ends the iteration.
   *
   * @return the current position and whether it is valid; the flag is `false`
   * once all positions were returned (and before `initialize`)
   */
  std::pair<GridPosition<CoordT>, bool> get_pos_and_advance();

protected:
  /** Whether positions remain; `false` before `initialize` and at the end. */
  bool next_ = false;

  /** Number of positions along each dimension. */
  GridPosition<CoordT> dimensions_;

  /** Position the next call returns. */
  GridPosition<CoordT> current_position_;
};

template <Coordinate CoordT>
inline void DimensionalNavigator<CoordT>::initialize(
    const GridPosition<CoordT> &grid_dimensions) {
  // Grid dimensions are checked in construct_gf_collection
  assert(std::ranges::all_of(grid_dimensions, positiveTix));

  next_ = true;
  dimensions_ = grid_dimensions;

  std::ranges::fill(current_position_, 0);
}

template <Coordinate CoordT>
std::pair<GridPosition<CoordT>, bool>
DimensionalNavigator<CoordT>::get_pos_and_advance() {
  std::pair<GridPosition<CoordT>, bool> res(current_position_, next_);

  if (next_) {
    auto dim_it = dimensions_.cbegin();
    for (auto pos_it = current_position_.begin();
         pos_it != current_position_.end(); ++pos_it)
      if (++(*pos_it) == *dim_it++)
        *pos_it = 0;
      else
        break;

    // Last advance resets all positions back to 0
    next_ = std::ranges::any_of(current_position_, positiveTix);
  }

  return res;
}

/**
 * @brief Fills the edge-wrap image displacements of a tile position.
 *
 * Sets `image_displacements_` to `max_tile_images` entries: the displacement
 * from the tile to each of its images, an image being the tile at the lattice
 * position shifted by `-1`, `0` or `+1` grid periods along each dimension
 * (`IMAGE_SHIFTS`). The displacement is the origin of the shifted position
 * minus the origin of the tile, so only displacements are stored, not tiles.
 * The entries follow the order of the shift combinations (the first dimension
 * varying fastest), except that the identity, the zero displacement, is always
 * in slot 0: the displacement of the first combination moves to the slot of the
 * zero shift. A repeated call gives the same result.
 *
 * The even face dimensions that edge wrap requires make each image a
 * translate of the tile, so only `tile_` is split later and a position has one
 * split tree instead of one per image (27 in 3D, 9 in 2D; on a 5x5x5 box grid
 * at 3 splits, 107 MB resident instead of 1.19 GB).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tile_position position with `position_` and `tile_` set;
 * `image_displacements_` is replaced
 * @param gf_collection grid functors of the grid
 * @ingroup grids
 */
template <Coordinate CoordT>
void generate_grid_images(TilePosition<CoordT> &tile_position,
                          const GFCollection<CoordT> *const gf_collection) {
  constexpr std::size_t possible_shifts = max_tile_images<CoordT>();
  GridPosition<CoordT> shifts_dimensions;
  std::array<std::remove_cv_t<decltype(IMAGE_SHIFTS)>, CoordT::D> shifts_array;

  auto dims_it = shifts_dimensions.begin();
  for (auto &shifts : shifts_array) {
    *dims_it++ = static_cast<tileidx_t>(IMAGE_SHIFTS.size());
    shifts = IMAGE_SHIFTS;
  }

  // Fresh zeros, so that a repeated call leaves the identity (zero) in slot 0
  // again
  tile_position.image_displacements_.assign(possible_shifts, CoordT());
  auto displacement_it = tile_position.image_displacements_.begin();

  DimensionalNavigator<CoordT> navigator;
  navigator.initialize(shifts_dimensions);

  for (auto position_next_pair = navigator.get_pos_and_advance();
       position_next_pair.second;
       position_next_pair = navigator.get_pos_and_advance()) {
    GridPosition<CoordT> shifted_position = tile_position.position_;

    auto shift_pos_it = shifted_position.begin();
    auto shift_index_it = position_next_pair.first.cbegin();
    auto grid_dim_it = gf_collection->grid_dimensions_.cbegin();
    for (const auto &shifts : shifts_array)
      *shift_pos_it++ += shifts[static_cast<std::size_t>(*shift_index_it++)] *
                         (*grid_dim_it++);

    if (shifted_position != tile_position.position_) {
      GridPositionParity<CoordT> shifted_position_parity;
      std::ranges::transform(shifted_position, shifted_position_parity.begin(),
                             evenTix);

      // The image is the tile at the shifted lattice position, which edge
      // wrap's even dimensions make a translate of this tile
      *displacement_it = gf_collection->shift_origin(shifted_position,
                                                     shifted_position_parity) -
                         tile_position.tile_.c_radius_.origin_;
    } else {
      std::iter_swap(displacement_it,
                     tile_position.image_displacements_.begin());
    }

    ++displacement_it;
  }
}

/**
 * @brief Adds the neighbor of a tile position reached by a shift.
 *
 * The shift is applied to the position along each dimension with edge wrap
 * (`edge_wrapped_shift`). The neighbor's tile index is always appended to
 * `wrapped_tile_neighborhood_`, and also to `direct_tile_neighborhood_` when
 * the shift did not cross a grid edge in any dimension. The lists are sorted
 * afterwards by `sort_neighborhood`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] tile_pos position whose neighborhoods are extended, with
 * `position_` set
 * @param grid_shift shift from the position to the neighbor
 * @param gf_collection grid functors of the grid
 * @ingroup grids
 */
template <Coordinate CoordT>
void insert_neighbor(TilePosition<CoordT> &tile_pos,
                     const GridShift<CoordT> &grid_shift,
                     const GFCollection<CoordT> *const gf_collection) {
  GridPosition<CoordT> neighbor_position;

  bool is_wrapped = false;
  auto gp_it = tile_pos.position_.cbegin();
  auto gd_it = gf_collection->grid_dimensions_.cbegin();
  auto np_it = neighbor_position.begin();
  for (const auto &shift : grid_shift) {
    auto ews =
        edge_wrapped_shift(*gp_it++, static_cast<tileidx_t>(shift), *gd_it++);
    *np_it++ = ews.first;
    is_wrapped |= ews.second;
  }

  const auto index = gf_collection->compute_index(neighbor_position);
  if (!is_wrapped)
    tile_pos.direct_tile_neighborhood_.push_back(index);
  tile_pos.wrapped_tile_neighborhood_.push_back(index);
}

/**
 * @brief Sorts a neighbor list and removes duplicates.
 *
 * Small grids can reach one tile through several shifts, so duplicates are
 * removed once all neighbors are inserted.
 *
 * @param[in,out] neighborhood tile indices of the neighbors
 * @ingroup grids
 */
inline void sort_neighborhood(std::vector<tileidx_t> &neighborhood) {
  std::ranges::sort(neighborhood);
  const auto duplicates = std::ranges::unique(neighborhood);
  neighborhood.erase(duplicates.begin(), duplicates.end());
}

/**
 * @brief Creates the tile position of one grid position.
 *
 * Writes the element of `positions` at the tile index of `grid_position`: the
 * grid position, the root tile created at the shifted origin of the position,
 * its edge-wrap images (`generate_grid_images`) and its sorted, duplicate-free
 * direct and wrapped neighborhoods. The neighbors come from the position
 * independent shifts and, for each dimension, from the position dependent
 * shifts selected by the parity of the position along it (`first` for even,
 * `second` for odd). Different positions write different elements, so the
 * calls can run concurrently.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param[in,out] positions positions of the grid, one per tile, sized to the
 * tile count (`TileGrid::prepare`)
 * @param grid_position position of the tile in the grid
 * @param gf_collection grid functors of the grid
 * @pre `grid_position` is inside the grid and `positions` has the tile count of
 * the grid (the index is asserted nonnegative).
 * @ingroup grids
 */
template <Coordinate CoordT>
void generate_tile_position(std::vector<TilePosition<CoordT>> &positions,
                            const GridPosition<CoordT> &grid_position,
                            const GFCollection<CoordT> *const gf_collection) {
  GridPositionParity<CoordT> position_parity;
  std::ranges::transform(grid_position, position_parity.begin(), evenTix);

  const auto tile_index = gf_collection->compute_index(grid_position);
  assert(0 <= tile_index);
  TilePosition<CoordT> &tile_pos =
      positions[static_cast<std::size_t>(tile_index)];
  tile_pos.position_ = grid_position;
  tile_pos.tile_ = gf_collection->create_tile(
      gf_collection->shift_origin(grid_position, position_parity),
      position_parity);

  generate_grid_images(tile_pos, gf_collection);

  for (const auto &shift : gf_collection->gps_.position_independent_shifts_)
    insert_neighbor(tile_pos, shift, gf_collection);

  auto parity_it = position_parity.cbegin();
  for (const auto &dim_shifts : gf_collection->gps_.position_dependent_shifts_)
    for (const auto &shift :
         *parity_it++ ? dim_shifts.first : dim_shifts.second)
      insert_neighbor(tile_pos, shift, gf_collection);

  sort_neighborhood(tile_pos.direct_tile_neighborhood_);
  sort_neighborhood(tile_pos.wrapped_tile_neighborhood_);
}

/**
 * @brief Splits a block of grid positions into halves along every dimension
 * longer than 1.
 *
 * Each dimension of length greater than 1 is cut into a lower part of
 * `length / 2` positions (rounded down) and the rest, so a block cuts into
 * `2^k` sub-blocks for `k` dimensions longer than 1, which is 1 or even, as
 * `stack_boxes` requires. A block of a single position is not cut.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param lower_bound first position of the block
 * @param upper_bound end of the block, exclusive: one past the last position
 * along each dimension
 * @return the sub-blocks as their lower bound and their exclusive upper bound;
 * a single entry with the lower bound and no upper bound when the block is one
 * position
 * @pre `lower_bound` is below `upper_bound` in every dimension (asserted).
 * @ingroup grids
 */
template <Coordinate CoordT>
std::vector<
    std::pair<GridPosition<CoordT>, std::optional<GridPosition<CoordT>>>>
partition_dimensions(const GridPosition<CoordT> &lower_bound,
                     const GridPosition<CoordT> &upper_bound) {
  GridPosition<CoordT> bound_length;
  std::ranges::transform(upper_bound, lower_bound, bound_length.begin(),
                         minusTix);

  bool all_one = true;
  bool some_none = false;
  for (const auto &length : bound_length) {
    all_one &= length == 1;
    some_none |= length < 1;
  }

  assert(!some_none);

  if (all_one)
    return {{lower_bound, std::optional<GridPosition<CoordT>>()}};

  std::size_t possible_combinations = 1;
  GridPosition<CoordT> split_lengths;
  auto sl_it = split_lengths.begin();
  std::array<std::vector<tileidx_t>, CoordT::D> split_combinations;
  auto sc_it = split_combinations.begin();
  for (const auto &length : bound_length) {
    *sc_it = length == 1 ? std::vector<tileidx_t>{0, length}
             : evenTix(length)
                 ? std::vector<tileidx_t>{0, length / 2, length}
                 : std::vector<tileidx_t>{0, (length - 1) / 2, length};

    auto count = (*sc_it++).size();
    possible_combinations *= (count - 1);
    *sl_it++ = static_cast<tileidx_t>(count);
  }

  DimensionalNavigator<CoordT> navigator;
  navigator.initialize(split_lengths);

  std::vector<
      std::pair<GridPosition<CoordT>, std::optional<GridPosition<CoordT>>>>
      dimensional_partitions(possible_combinations);
  auto dim_par = dimensional_partitions.begin();

  for (auto position_next_pair = navigator.get_pos_and_advance();
       position_next_pair.second;
       position_next_pair = navigator.get_pos_and_advance()) {
    GridPosition<CoordT> diagonal_split;
    std::ranges::transform(position_next_pair.first, diagonal_split.begin(),
                           minusOneTix);

    if (std::ranges::any_of(diagonal_split, negativeTix))
      continue;

    dim_par->first = lower_bound;
    dim_par->second.emplace(lower_bound);

    auto anc_it = dim_par->first.begin();
    auto tar_it = dim_par->second->begin();
    auto ds_it = diagonal_split.cbegin();
    auto sp_it = position_next_pair.first.cbegin();
    for (const auto &split_dimension : split_combinations) {
      assert(0 <= *ds_it && 0 <= *sp_it);
      *anc_it++ += split_dimension[static_cast<std::size_t>(*ds_it++)];
      *tar_it++ += split_dimension[static_cast<std::size_t>(*sp_it++)];
    }

    ++dim_par;
  }

  return dimensional_partitions;
}

/**
 * @brief Builds the tree of bounding boxes over a block of the grid.
 *
 * The block is partitioned recursively (`partition_dimensions`) down to single
 * positions. The leaf box of a position encloses the vertices of its root tile
 * and holds the tile index; the boxes of a partition are joined by
 * `stack_boxes` under a parent box that encloses them.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param tile_grid grid whose positions have their root tiles generated
 * @param grid_lower_bound first position of the block
 * @param grid_upper_bound end of the block, exclusive
 * @return the root box of the block
 * @pre The block is nonempty and inside the grid, and its tiles are generated.
 * @ingroup grids
 */
template <Coordinate CoordT>
BoundingBox<CoordT>
generate_bounding_box_tree(const TileGrid<CoordT> &tile_grid,
                           const GridPosition<CoordT> &grid_lower_bound,
                           const GridPosition<CoordT> &grid_upper_bound) {
  const auto partitioned_bounds =
      partition_dimensions<CoordT>(grid_lower_bound, grid_upper_bound);

  assert(!partitioned_bounds.empty());

  bool all_recursive = true;
  bool all_bounded = true;
  for (const auto &bounds : partitioned_bounds) {
    all_recursive &= bounds.second.has_value();
    all_bounded &= !bounds.second.has_value();
  }

  assert(all_bounded != all_recursive);

  std::vector<BoundingBox<CoordT>> vbb(partitioned_bounds.size());
  auto vbb_it = vbb.begin();

  if (all_recursive)
    for (const auto &bounds : partitioned_bounds)
      *vbb_it++ = generate_bounding_box_tree<CoordT>(tile_grid, bounds.first,
                                                     bounds.second.value());
  else {
    for (const auto &bounds : partitioned_bounds) {
      const auto grid_index =
          position_to_index(bounds.first, tile_grid.dimensions_);
      assert(0 <= grid_index);
      *vbb_it++ = BoundingBox<CoordT>(
          minmax_vertices(
              tile_grid.positions_[static_cast<std::size_t>(grid_index)]
                  .tile_.vertices_),
          grid_index);
    }
  }

  return stack_boxes(std::move(vbb));
}

/**
 * @brief Generates the tile grid: the position of every tile and the
 * bounding-box tree over them.
 *
 * Sizes the grid to the dimensions of the collection of the local thread,
 * creates the position of every grid position in OpenMP tasks
 * (`generate_tile_position`), then builds the bounding-box tree over the whole
 * grid. Every rank generates all the tiles of the grid. The root tiles are not
 * split yet. The dimensions were validated when the collection was built, so
 * nothing throws inside the parallel region.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @param gc_array grid functor collection cloned for each thread
 * @return the generated grid
 * @pre `gc_array` is initialized (asserted).
 * @ingroup grids
 */
template <Coordinate CoordT>
TileGrid<CoordT>
generate_tile_grid(const TAArray<GFCollection<CoordT>> &gc_array) {
  assert(gc_array.is_initialized());

  const GridPosition<CoordT> &dimensions =
      gc_array.get_local_thread_item()->grid_dimensions_;

  TileGrid<CoordT> grid;
  grid.prepare(dimensions);
  DimensionalNavigator<CoordT> navigator;
  navigator.initialize(dimensions);

#pragma omp parallel default(none) shared(grid, navigator, gc_array)
#pragma omp master
#pragma omp taskgroup
  for (auto position_next_pair = navigator.get_pos_and_advance();
       position_next_pair.second;
       position_next_pair = navigator.get_pos_and_advance())
#pragma omp task default(none) shared(grid, gc_array)                          \
    firstprivate(position_next_pair)
    generate_tile_position(grid.positions_, position_next_pair.first,
                           gc_array.get_local_thread_item());

  GridPosition<CoordT> origin;
  std::ranges::fill(origin, 0);
  grid.bounding_box_ = generate_bounding_box_tree(grid, origin, dimensions);

  return grid;
}
} // namespace sapi

#endif
