/*
 *  mask_geometry.h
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

#ifndef MASK_GEOMETRY_H
#define MASK_GEOMETRY_H

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "coordinate_geometry.h"
#include "coordinates.h"
#include "enum_store.h"
#include "sapi_forward_declarations.h"

namespace sapi {
// Dispatches to the dimension- and shape-aware initializers, which check their
// own parameters
template <Coordinate CoordT>
inline void initialize_mask_helpers(Mask<CoordT> &mask,
                                    const std::vector<space_t> &mask_params) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      initialize_ball_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ELLIPTICAL:
      initialize_elliptical_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::PARALLELOGRAM:
      initialize_parallelogram_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::TRIANGULAR:
      initialize_triangular_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ANNULAR:
      initialize_shell_mask_helpers(mask, mask_params);
      break;

    default:
      throw std::invalid_argument("Invalid mask shape");
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      initialize_ball_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::ELLIPSOIDAL:
      initialize_ellipsoidal_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::PARALLELEPIPED:
      initialize_parallelepiped_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::TETRAHEDRAL:
      initialize_tetrahedral_mask_helpers(mask, mask_params);
      break;

    case MASK_SHAPE::SPHERICAL_SHELL:
      initialize_shell_mask_helpers(mask, mask_params);
      break;

    default:
      throw std::invalid_argument("Invalid mask shape");
    }
  }
}

// Non-convex shapes (the shells), reached through the default case of
// coord_in_mask: its switch keeps one case per convex shape, which GCC
// compiles to a compare chain instead of a jump table in the per-pair loops
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_nonconvex_mask(const CoordT &coord,
                                               const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::ANNULAR:
      return coord_in_shell_mask(coord, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_in_shell_mask(coord, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  }
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_nonconvex_mask(const CoordT &a, const CoordT &b,
                                               const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::ANNULAR:
      return coord_in_shell_mask(a, b, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_in_shell_mask(a, b, mask);

    default:
      assert(false && "Invalid mask shape");
      return {};
    }
  }
}

// The shape-aware functions called below (initialize_*, coord_in_*_mask, the
// tile tests) are declared in the convex and per-dimension files, which mask.h
// includes after defining Mask; the dependent calls find them at
// instantiation.
template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_mask(const CoordT &coord,
                                     const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_in_ball_mask(coord, mask);

    case MASK_SHAPE::ELLIPTICAL:
      return coord_in_ellipsoid_mask(coord, mask);

    case MASK_SHAPE::PARALLELOGRAM:
      return coord_in_parallelotope_mask(coord, mask);

    case MASK_SHAPE::TRIANGULAR:
      return coord_in_simplex_mask(coord, mask);

    default:
      return coord_in_nonconvex_mask(coord, mask);
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_in_ball_mask(coord, mask);

    case MASK_SHAPE::ELLIPSOIDAL:
      return coord_in_ellipsoid_mask(coord, mask);

    case MASK_SHAPE::PARALLELEPIPED:
      return coord_in_parallelotope_mask(coord, mask);

    case MASK_SHAPE::TETRAHEDRAL:
      return coord_in_simplex_mask(coord, mask);

    default:
      return coord_in_nonconvex_mask(coord, mask);
    }
  }
}

template <Coordinate CoordT>
inline OptDisp<CoordT> coord_in_mask(const CoordT &a, const CoordT &b,
                                     const Mask<CoordT> &mask) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_in_ball_mask(a, b, mask);

    case MASK_SHAPE::ELLIPTICAL:
      return coord_in_ellipsoid_mask(a, b, mask);

    case MASK_SHAPE::PARALLELOGRAM:
      return coord_in_parallelotope_mask(a, b, mask);

    case MASK_SHAPE::TRIANGULAR:
      return coord_in_simplex_mask(a, b, mask);

    default:
      return coord_in_nonconvex_mask(a, b, mask);
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_in_ball_mask(a, b, mask);

    case MASK_SHAPE::ELLIPSOIDAL:
      return coord_in_ellipsoid_mask(a, b, mask);

    case MASK_SHAPE::PARALLELEPIPED:
      return coord_in_parallelotope_mask(a, b, mask);

    case MASK_SHAPE::TETRAHEDRAL:
      return coord_in_simplex_mask(a, b, mask);

    default:
      return coord_in_nonconvex_mask(a, b, mask);
    }
  }
}

// Absolute margin of the exact (GJK) tile tests: EXACT_FILTER_REL_TOL times
// the size of the given disks (mask, tiles, nodes) and of their coordinates.
// The rounding of the node tests and of the query grows with all of them, so
// the margin covers it and no pair the node test accepts is rejected; it stays
// far below real gaps.
template <typename... Disks>
inline space_t exact_filter_margin(const Disks &...disks) {
  return EXACT_FILTER_REL_TOL *
         std::sqrt(((disks.radius2_ + vector_norm2(disks.origin_)) + ...));
}

// Overlap of a source/target mask with a tile whose vertices all lie in it
template <Coordinate CoordT>
inline OVERLAP_LEVEL
overlap_with_all_vertices_in_mask(const Mask<CoordT> &mask,
                                  const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return overlap_with_all_vertices_in_convex_mask(mask, tile);

    case MASK_SHAPE::ANNULAR:
      return overlap_with_all_vertices_in_shell_mask(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return OVERLAP_LEVEL::PARTIAL;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return overlap_with_all_vertices_in_convex_mask(mask, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return overlap_with_all_vertices_in_shell_mask(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return OVERLAP_LEVEL::PARTIAL;
    }
  }
}

// Whether a source/target mask meets the tile (the last stage of
// tile_overlap)
template <Coordinate CoordT>
inline bool mask_meets_tile(const Mask<CoordT> &mask,
                            const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return ball_mask_meets_tile(mask, tile);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return mask_support_meets_tile(mask, tile);

    case MASK_SHAPE::ANNULAR:
      return shell_mask_meets_tile(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return ball_mask_meets_tile(mask, tile);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return mask_support_meets_tile(mask, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return shell_mask_meets_tile(mask, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

// Whether the blueprint placed at the node coord meets the tile
template <Coordinate CoordT>
inline bool coord_tile_in_blueprint(const Mask<CoordT> &mask,
                                    const CoordT &coord,
                                    const Tile<CoordT> &tile) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return coord_tile_in_ball_blueprint(mask, coord, tile);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return coord_tile_in_blueprint_support(mask, coord, tile);

    case MASK_SHAPE::ANNULAR:
      return coord_tile_in_shell_blueprint(mask, coord, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return coord_tile_in_ball_blueprint(mask, coord, tile);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return coord_tile_in_blueprint_support(mask, coord, tile);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return coord_tile_in_shell_blueprint(mask, coord, tile);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

// Whether the blueprint holds a displacement b - a of the tiles a and b
template <Coordinate CoordT>
inline bool tile_pair_in_blueprint(const Mask<CoordT> &mask,
                                   const Tile<CoordT> &a,
                                   const Tile<CoordT> &b) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (mask.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return tile_pair_in_ball_blueprint(mask, a, b);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
      return tile_pair_in_blueprint_support(mask, a, b);

    case MASK_SHAPE::ANNULAR:
      return tile_pair_in_shell_blueprint(mask, a, b);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  } else {
    switch (mask.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return tile_pair_in_ball_blueprint(mask, a, b);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
      return tile_pair_in_blueprint_support(mask, a, b);

    case MASK_SHAPE::SPHERICAL_SHELL:
      return tile_pair_in_shell_blueprint(mask, a, b);

    default:
      assert(false && "Invalid mask shape");
      return true;
    }
  }
}

// Edge wrap tests the images of a pool tile shifted by -1, 0 or +1 periods
// along each axis. Along an axis with period vector `period` (length P), over
// which the grid spans P + stagger (stagger > 0 where rows are offset, as in
// hexagon grids), driver-to-pool offsets project into
// (-(P + stagger), P + stagger), so only displacements projecting beyond
// P - stagger can need a shift of two or more periods. A blueprint whose
// bounding disk projects within (-(P - stagger), P - stagger) holds none of
// them, whatever its shape. The limit is lowered by EXACT_FILTER_REL_TOL times
// the period, so the rounding of the node tests and of the node coordinates
// cannot accept an image beyond it.
template <Coordinate CoordT>
inline bool bounding_disk_within_wrap(const Mask<CoordT> &blueprint,
                                      const CoordT &period,
                                      const space_t stagger) {
  const space_t length = std::sqrt(vector_norm2(period));
  return std::isless(
      std::fabs(vector_dot(blueprint.bounding_disk_.origin_, period)) / length +
          std::sqrt(blueprint.bounding_disk_.radius2_),
      length * (1 - EXACT_FILTER_REL_TOL) - stagger);
}

// Whether the -1, 0, +1 period images along the axis of `period` hold the
// closest image of every pair the blueprint holds (bounding_disk_within_wrap
// for every shape; a circle centered closely enough also passes with a radius
// below two periods)
template <Coordinate CoordT>
inline bool blueprint_within_wrap(const Mask<CoordT> &blueprint,
                                  const CoordT &period, const space_t stagger) {
  if constexpr (std::is_same_v<CoordT, Coord2D>) {
    switch (blueprint.shape_) {
    case MASK_SHAPE::CIRCULAR:
      return ball_blueprint_within_wrap(blueprint, period, stagger);

    case MASK_SHAPE::ELLIPTICAL:
    case MASK_SHAPE::PARALLELOGRAM:
    case MASK_SHAPE::TRIANGULAR:
    case MASK_SHAPE::ANNULAR:
      return bounding_disk_within_wrap(blueprint, period, stagger);

    default:
      assert(false && "Invalid mask shape");
      return false;
    }
  } else {
    switch (blueprint.shape_) {
    case MASK_SHAPE::SPHERICAL:
      return ball_blueprint_within_wrap(blueprint, period, stagger);

    case MASK_SHAPE::ELLIPSOIDAL:
    case MASK_SHAPE::PARALLELEPIPED:
    case MASK_SHAPE::TETRAHEDRAL:
    case MASK_SHAPE::SPHERICAL_SHELL:
      return bounding_disk_within_wrap(blueprint, period, stagger);

    default:
      assert(false && "Invalid mask shape");
      return false;
    }
  }
}
} // namespace sapi

#endif
