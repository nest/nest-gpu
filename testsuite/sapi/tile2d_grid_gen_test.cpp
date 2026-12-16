/*
 *  tile2d_grid_gen_test.cpp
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

// Checks generated 2D tile grids for rectangle, triangle and hexagon tiles,
// several rotations, sizes and side lengths down to 1e-7: tile origins match
// the lattice, the eight edge-wrap images sit at the expected positions,
// neighborhoods are reciprocal, and neighbors share the expected number of
// vertices. Grids built at centered_grid_origin have the mean of their tile
// centroids at 0 for every shape, dimensions 1 to 7, random sides and angles.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "coordinate_geometry.h"
#include "creator_registry.h"
#include "thread_aligned_array.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "bounding_box.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "grid_centering.h"
#include "grid_generation.h"

using namespace sapi;

namespace {

constexpr const auto *const rectangle_str = "rectangle";
constexpr const auto *const triangle_str = "triangle";
constexpr const auto *const hexagon_str = "hexagon";

// The edge-wrap image of a tile: the tile translated by the displacement (the
// grid stores the displacements only)
Tile<Coord2D> image_tile(const Tile<Coord2D> &tile,
                         const Coord2D &displacement) {
  TileVertices<Coord2D> vertices;
  for (const auto &v : tile.vertices_)
    vertices.push_back(v + displacement);
  return Tile<Coord2D>(
      tile.shape_,
      construct_circumscribed_radius(tile.c_radius_.origin_ + displacement,
                                     tile.c_radius_.radius2_),
      vertices);
}

// Whether two tile origins are the same lattice point: within a tolerance
// scaled to the side length and the coordinates. Distinct images are at least
// a side length apart, and the library and the test may round the same origin
// differently (FMA contraction at their inlined call sites), so an absolute
// almost_equal near 0 is too strict.
bool same_origin(const Coord2D &a, const Coord2D &b,
                 const space_t side_length) {
  const space_t tolerance = 1e-12 * (side_length + std::sqrt(vector_norm2(a)));
  return distance2(a, b) <= tolerance * tolerance;
}

vertidx_t vertex_matches(const Tile<Coord2D> &source,
                         const Tile<Coord2D> &target) {
  vertidx_t vertex_overlaps = 0;
  assert(source.vertices_.size() < std::numeric_limits<vertidx_t>::max() &&
         target.vertices_.size() < std::numeric_limits<vertidx_t>::max());

  // Test vertex overlaps
  for (const auto &svx : source.vertices_) {
    uint matches = 0;
    for (const auto &tvx : target.vertices_) {
      if (almost_zero(distance2(tvx, svx)))
        ++matches;
    }
    assert(matches <= 1);
    vertex_overlaps += matches;
  }

  return vertex_overlaps;
}

void test_images(const space_t side_length, const space_t tile_rotation,
                 const Tile<Coord2D> &tile,
                 const GridPosition<Coord2D> &tile_position,
                 const std::string &tile_shape, const Coord2D &grid_origin,
                 const bool double_height) {
  const space_t hex_v_displacement = 3 * side_length / 2;
  const space_t hex_h_displacement = std::sqrt(space_t(3)) * side_length;
  const space_t hex_h_offset = hex_h_displacement / 2;
  const bool is_rotated = tile_rotation > 0;
  const Coord2D angular_offset = create_angular_offset(tile_rotation);

  Coord2D displacement;
  if (tile_shape == rectangle_str) {
    displacement.x_ = tile_position[0] * side_length;
    displacement.y_ = tile_position[1] * side_length * (double_height ? 2 : 1);
  } else if (tile_shape == triangle_str) {
    displacement.x_ = (tile_position[0] % 2 == 0 ? tile_position[0] / 2
                                                 : (tile_position[0] - 1) / 2) *
                      side_length;
    displacement.y_ = tile_position[1] * side_length * (double_height ? 2 : 1);
  } else {
    displacement.x_ =
        tile_position[1] % 2 == 0
            ? hex_h_displacement * tile_position[0]
            : std::fma(hex_h_displacement, tile_position[0], hex_h_offset);
    displacement.y_ = hex_v_displacement * tile_position[1];
  }

  if (is_rotated)
    displacement = rotate_displacement(displacement, angular_offset);

  assert(almost_zero(
      distance2(grid_origin + displacement, tile.c_radius_.origin_)));
}

void test_grid(TAArray<GFCollection<Coord2D>> &gc_array,
               const CreatorRegistry<GridTargetPositionShifts<Coord2D>> &gscr,
               const CreatorRegistry<ShiftedOriginCreator<Coord2D>> &socr,
               const CreatorRegistry<CachedTileCreator<Coord2D>> &ctcr,
               const tileidx_t width, const tileidx_t height,
               const std::string tile_shape, const space_t side_length,
               const space_t tile_rotation) {
  for (const bool double_height : {true, false}) {
    if (double_height && tile_shape == hexagon_str)
      continue;

    const auto gc = construct_gf_collection<Coord2D>(
        {0., 0.}, {width, height}, tile_shape,
        double_height ? std::vector<space_t>{side_length, side_length * 2}
                      : std::vector<space_t>{side_length},
        {tile_rotation}, gscr, socr, ctcr);
    gc_array.clone(gc);
    const auto tile_grid = generate_tile_grid(gc_array);

    for (tileidx_t s_pos = 0; s_pos < tile_grid.num_tiles_; ++s_pos) {
      const tileidx_t s_col = s_pos % width;
      const tileidx_t s_row = s_pos / width;
      const bool even_s_col = evenTix(s_col);
      const bool even_s_row = evenTix(s_row);
      assert(s_pos == gc.compute_index({s_col, s_row}));
      const auto s_tile_pos = tile_grid.positions_.cbegin() + s_pos;
      assert(
          s_tile_pos->position_[0] == s_col &&
          s_tile_pos->position_[1] == s_row &&
          same_origin(s_tile_pos->tile_.c_radius_.origin_,
                      gc.shift_origin({s_col, s_row}, {even_s_col, even_s_row}),
                      side_length));

      test_images(side_length, tile_rotation, s_tile_pos->tile_,
                  s_tile_pos->position_, tile_shape, gc.grid_origin_,
                  double_height);

      assert(s_tile_pos->image_displacements_.size() == 9 &&
             s_tile_pos->image_displacements_.cbegin()->is_null());

      auto displacement_it = s_tile_pos->image_displacements_.cbegin() + 1;

      for (shift_t idx = 1; idx < 9; ++idx) {
        // Single-tile triangle and hexagon faces (no edge wrap) can have
        // zero displacements: the shifted position is the partner tile at
        // the same origin
        const auto image = image_tile(s_tile_pos->tile_, *displacement_it);

        shift_t equivalent_images = 0;
        bool found_correct_pos = false;
        GridPosition<Coord2D> image_pos;
        for (const auto &width_shift : {-1, 0, 1}) {
          for (const auto &height_shift : {-1, 0, 1}) {
            if (width_shift == 0 && height_shift == 0)
              continue;

            if (!found_correct_pos) {
              image_pos = {s_tile_pos->position_[0] + width_shift * width,
                           s_tile_pos->position_[1] + height_shift * height};
              const auto test_origin = gc.shift_origin(
                  image_pos, {evenTix(image_pos[0]), evenTix(image_pos[1])});
              found_correct_pos = same_origin(image.c_radius_.origin_,
                                              test_origin, side_length);
              equivalent_images += found_correct_pos;
            } else {
              const auto test_origin = gc.shift_origin(
                  {s_tile_pos->position_[0] + width_shift * width,
                   s_tile_pos->position_[1] + height_shift * height},
                  {evenTix(image_pos[0]), evenTix(image_pos[1])});
              equivalent_images += same_origin(image.c_radius_.origin_,
                                               test_origin, side_length);
            }
          }
        }
        assert(equivalent_images == 1);

        test_images(side_length, tile_rotation, image, image_pos, tile_shape,
                    gc.grid_origin_, double_height);

        ++displacement_it;
      }

      for (const auto test_edge_wrappings : {true, false}) {
        for (const auto &neighbor_index :
             s_tile_pos->get_tile_neighborhood(test_edge_wrappings)) {
          // Test indexing
          const tileidx_t n_col = neighbor_index % width;
          const tileidx_t n_row = neighbor_index / width;
          assert(gc.compute_index({n_col, n_row}) == neighbor_index);
          const auto n_tile_pos =
              tile_grid.positions_.cbegin() + neighbor_index;
          assert(n_tile_pos->position_[0] == n_col &&
                 n_tile_pos->position_[1] == n_row);

          if (neighbor_index == s_pos) {
            assert(*s_tile_pos == *n_tile_pos);
            continue;
          } else
            assert(s_tile_pos->position_ != n_tile_pos->position_);

          // Test  neighborhood reciprocity
          assert(n_tile_pos->in_neighborhood(s_pos, test_edge_wrappings));

          // Test vertex overlap
          vertidx_t max_overlaps = 0;
          if (test_edge_wrappings)
            for (const auto &displacement : n_tile_pos->image_displacements_)
              max_overlaps = std::max(
                  max_overlaps,
                  vertex_matches(s_tile_pos->tile_,
                                 image_tile(n_tile_pos->tile_, displacement)));
          else
            max_overlaps = vertex_matches(s_tile_pos->tile_, n_tile_pos->tile_);

          if (tile_shape == rectangle_str) {
            if (s_col == n_col || s_row == n_row)
              assert(max_overlaps == 2);
            else
              assert(max_overlaps == 1);
          } else if (tile_shape == triangle_str) {
            if (test_edge_wrappings)
              assert(0 < max_overlaps && max_overlaps <= 2);
            else if ((std::abs(s_row - n_row) == 1 &&
                      (even_s_col ? n_col - s_col : s_col - n_col) == 1) ||
                     (s_row == n_row && std::abs(s_col - n_col) == 1))
              assert(max_overlaps == 2);
            else
              assert(max_overlaps == 1);
          } else
            assert(max_overlaps == 2);
        }
      }
    }
  }
}

void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "tile2d_grid_gen_test: %s\n", what.c_str());
    std::abort();
  }
}

// Mean of the tile centroids (vertex means) of a grid built at the centered
// origin, against the grid's extent
void test_centered(
    const CreatorRegistry<GridTargetPositionShifts<Coord2D>> &gscr,
    const CreatorRegistry<ShiftedOriginCreator<Coord2D>> &socr,
    const CreatorRegistry<CachedTileCreator<Coord2D>> &ctcr) {
  std::mt19937 gen(20261216);
  std::uniform_real_distribution<space_t> side(0.2, 3.);
  std::uniform_real_distribution<space_t> angle(-360., 360.);
  const std::array<std::pair<const char *, std::size_t>, 3> shapes{
      {{rectangle_str, 2}, {triangle_str, 2}, {hexagon_str, 1}}};
  long grids = 0;
  for (const auto &[shape, max_sides] : shapes)
    for (tileidx_t nx = 1; nx <= 7; ++nx)
      for (tileidx_t ny = 1; ny <= 7; ++ny) {
        const std::string shape_name = shape;
        if (nx * ny > 1 && ((shape_name == triangle_str && nx % 2) ||
                            (shape_name == hexagon_str && ny % 2)))
          continue;
        GridParameters parameters;
        parameters.grid_dimensions_ = {nx, ny};
        parameters.tile_type_ = shape_name;
        const std::size_t count = 1 + gen() % max_sides;
        for (std::size_t k = 0; k < count; ++k)
          parameters.tile_side_lengths_.push_back(side(gen));
        parameters.tile_angular_offsets_ = {angle(gen)};
        const auto origin = centered_grid_origin<Coord2D>(parameters);
        const auto gfc = construct_gf_collection<Coord2D>(
            origin, parameters.grid_dimensions_, parameters.tile_type_,
            parameters.tile_side_lengths_, parameters.tile_angular_offsets_,
            gscr, socr, ctcr);

        long double sum_x = 0, sum_y = 0, extent = 0;
        for (tileidx_t i = 0; i < nx; ++i)
          for (tileidx_t j = 0; j < ny; ++j) {
            const GridPosition<Coord2D> position{i, j};
            const GridPositionParity<Coord2D> parity{evenTix(i), evenTix(j)};
            const auto tile =
                gfc.create_tile(gfc.shift_origin(position, parity), parity);
            const long double weight = 1.0L / tile.vertices_.size();
            for (const auto &vertex : tile.vertices_) {
              sum_x += weight * vertex.x_;
              sum_y += weight * vertex.y_;
              extent = std::max(
                  extent,
                  std::hypot(static_cast<long double>(vertex.x_), vertex.y_));
            }
          }
        const long double mean_norm = std::hypot(sum_x, sum_y) / (nx * ny);
        char text[160];
        std::snprintf(text, sizeof text,
                      "centered %s grid %ldx%ld: centroid mean %Lg from 0, "
                      "extent %Lg",
                      shape, long(nx), long(ny), mean_norm, extent);
        require(mean_norm <= 1e-14L * (1 + extent), text);
        ++grids;
      }
  require(grids > 70, "too few centered grids checked");
}

} // namespace

int main() {
  init_omp();
  TAArray<GFCollection<Coord2D>> gc_array;
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;

  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  test_centered(gscr, socr, ctcr);

  // Quarter turns (exact), angles the former per-shape rules allowed (30, 45,
  // 180) and others; grid_rotation_test checks every quarter degree
  constexpr std::array<space_t, 10> tile_rotations{0,  1,   30,  37,  45,
                                                   90, 133, 180, 271, 359};

  for (const auto &tile_shape : {rectangle_str, triangle_str, hexagon_str}) {
    for (const space_t tile_rotation : tile_rotations) {
      for (tileidx_t width = 1; width <= 10; ++width) {
        for (tileidx_t height = 1; height <= 10; ++height) {
          if (((((height + width) > 2) && width % 2 != 0) &&
               tile_shape == triangle_str) ||
              ((((height + width) > 2) && height % 2 != 0) &&
               tile_shape == hexagon_str))
            continue;

          // Above 1e-8 tile projection vector magnitudes are almost zero
          for (uint magnitude = 1; magnitude < 1e8; magnitude *= 10) {
            test_grid(gc_array, gscr, socr, ctcr, width, height, tile_shape,
                      1. / magnitude, tile_rotation);
          }
        }
      }
    }
  }

  return 0;
}
