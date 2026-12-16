/*
 *  grid_containers.h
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

#ifndef GRID_CONTAINERS_H
#define GRID_CONTAINERS_H

/**
 * @file grid_containers.h
 * @brief Index, shift and edge-wrap types of the tile grid and the helpers
 * that work on them.
 *
 * Terms used by the grid files:
 * - A *grid position* is the integer index of a tile along each dimension of
 *   the grid, the first dimension being x (`GridPosition`). Its *parity* is,
 *   for each dimension, whether that index is even (`GridPositionParity`);
 *   the triangle and hexagon lattices alternate with it.
 * - The *tile index* of a position is its index into the array of positions
 *   of the grid (`position_to_index`), the first dimension varying fastest.
 * - A *shift* is a relative displacement in grid positions, an integer along
 *   each dimension (`GridShift`). The *neighbors* of a tile are the tiles
 *   reached from its position by the shift tables of its shape
 *   (`GridTargetPositionShifts` in `grid_functors.h`); the tables list the
 *   zero shift, so a tile is among its own neighbors.
 * - *Edge wrap* continues a shift that leaves the grid at the opposite edge
 *   (`edge_wrapped_shift`). An *image* of a tile under edge wrap is the tile
 *   moved by -1, 0 or +1 periods of the grid along each dimension
 *   (`IMAGE_SHIFTS`), so a tile has `max_tile_images` images including
 *   itself; `WrapGeometry` holds the periods and `TilePosition`
 *   (`tile_grid.h`) the images.
 * - The driver and pool tiles, to which the offsets of `WrapGeometry` apply
 *   (see its doc), are defined in `spatial_communication.h`.
 *
 * @ingroup grids
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "coordinates.h"
#include "sapi_config.h"
#include "sapi_forward_declarations.h"

namespace sapi {
/**
 * @brief Relative displacement in a grid: an integer along each dimension.
 *
 * The integers are of the signed type `shift_t`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> using GridShift = std::array<shift_t, CoordT::D>;

/**
 * @brief Collection of relative displacements.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT>
using GridShiftVector = std::vector<GridShift<CoordT>>;

/**
 * @brief Pair of shift collections that depends on the parity of a position.
 *
 * `first` is used for even grid positions and `second` for odd ones.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT>
using GridShiftVectorPair =
    std::pair<GridShiftVector<CoordT>, GridShiftVector<CoordT>>;

/**
 * @brief Position-dependent shifts of all dimensions of the grid.
 *
 * One `GridShiftVectorPair` for each dimension of the grid; the pair of a
 * dimension is selected by the parity of the position along that dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT>
using GridDimensionalShifts =
    std::array<GridShiftVectorPair<CoordT>, CoordT::D>;

/**
 * @brief Position of a tile in the grid, as the tile's index along each
 * dimension.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT>
using GridPosition = std::array<tileidx_t, CoordT::D>;

/**
 * @brief Parity of a grid position: for each dimension, whether the index is
 * even (`true`) or odd (`false`).
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT>
using GridPositionParity = std::array<bool, CoordT::D>;

/**
 * @brief Index of a grid position into the array of tiles, in any number of
 * dimensions.
 *
 * Evaluates `p0 + d0 * (p1 + d1 * (p2 + ...))` from the last dimension, with
 * `p` the position and `d` the grid dimensions, so the first dimension varies
 * fastest. The position is not range checked.
 *
 * @tparam T index type
 * @tparam N number of dimensions, at least 1
 * @param grid_position index of the tile along each dimension
 * @param grid_dimensions number of tiles along each dimension
 * @return the tile index
 * @ingroup grids
 */
template <typename T, std::size_t N>
constexpr T position_to_index(const std::array<T, N> &grid_position,
                              const std::array<T, N> &grid_dimensions) {
  static_assert(0 < N);
  T index = grid_position[N - 1];
  for (std::size_t dim = N - 1; 0 < dim--;)
    index = grid_position[dim] + grid_dimensions[dim] * index;
  return index;
}

/**
 * @brief Number of images of a tile under edge wrap, the tile itself
 * included.
 *
 * The tile shifted by each of the `IMAGE_SHIFTS` along each dimension, so
 * `IMAGE_SHIFTS.size()` to the power `D`: 9 in 2D and 27 in 3D.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @return the number of images
 * @ingroup grids
 */
template <Coordinate CoordT> constexpr std::size_t max_tile_images() {
  std::size_t images = 1;
  for (dim_t dim = 0; dim < CoordT::D; ++dim)
    images *= IMAGE_SHIFTS.size();
  return images;
}

/**
 * @brief Periodicity of a grid under edge wrap, per axis of the grid.
 *
 * The geometry of the images of a tile: an image one period away along an axis
 * is the tile translated by the period vector of that axis. Driver to pool
 * offsets project into `(-(P + stagger), P + stagger)` along an axis of period
 * length `P`.
 *
 * 3D grids stack the periods of their face lattice with a z period of the
 * layer height times the number of layers and no z stagger, because the prisms
 * fill their layers exactly; all periods are turned with the grid's rotation,
 * so they stay mutually orthogonal. Built by `GFCollection::wrap_geometry`.
 *
 * @tparam CoordT coordinate type, `Coord2D` or `Coord3D`
 * @ingroup grids
 */
template <Coordinate CoordT> struct WrapGeometry {
  /**
   * Period vector of each axis: the displacement of the image one period away,
   * turned with the grid.
   */
  std::array<CoordT, CoordT::D> periods_{};

  /**
   * Stagger of each axis: how far the tiles extend beyond one period along it.
   * Half a column along x where the rows of a hexagon grid are offset and half
   * a side along y where the outer points of the hexagons reach into the
   * neighboring rows; 0 otherwise.
   */
  std::array<space_t, CoordT::D> staggers_{};

  /**
   * Whether the images are translations by the periods. It is `false` for
   * single-tile triangle and hexagon faces (also as the face of a prism grid,
   * at any number of layers): their one-tile shift along the axis that sets the
   * parity changes it, since their tiles tile the plane by a different
   * lattice, so edge wrap cannot be used on them.
   */
  bool wraps_ = true;

  /**
   * @brief Largest displacement of an edge-wrap image.
   *
   * An image is shifted by -1, 0 or +1 period along each axis, so its
   * displacement is at most the sum of the period lengths.
   *
   * @return the sum of the lengths of the period vectors
   */
  space_t max_image_displacement() const {
    space_t length = 0;
    for (const CoordT &period : periods_)
      length += std::sqrt(vector_norm2(period));
    return length;
  }
};

/**
 * @brief Shifts a tile index along one dimension, wrapping at the grid edges.
 *
 * The shifted index is brought into `[0, upper_edge)` by the modulo of the
 * dimension, so any shift size wraps correctly.
 *
 * @param origin index of the tile along the dimension
 * @param shift shift along the dimension
 * @param upper_edge number of tiles along the dimension
 * @return the wrapped index and whether the shift crossed a grid edge (the
 * shifted index was outside `[0, upper_edge)`)
 * @pre `0 <= origin < upper_edge` (asserted).
 * @ingroup grids
 */
constexpr inline std::pair<tileidx_t, bool>
edge_wrapped_shift(const tileidx_t origin, const tileidx_t shift,
                   const tileidx_t upper_edge) {
  assert(0 <= origin && origin < upper_edge);

  const auto shifted_origin = origin + shift;
  if (shift < 0) {
    if (shifted_origin < 0) {
      const auto so_mod_u = shifted_origin % upper_edge;
      return {upper_edge * (so_mod_u != 0) + so_mod_u, true};
    } else
      return {shifted_origin, false};
  } else {
    if (upper_edge <= shifted_origin)
      return {shifted_origin % upper_edge, true};
    else
      return {shifted_origin, false};
  }
}
} // namespace sapi

#endif
