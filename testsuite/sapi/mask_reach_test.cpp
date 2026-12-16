/*
 *  mask_reach_test.cpp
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
// Edge wrap tests each pool tile and its images one period away along every
// axis. A blueprint is accepted when every pair's closest image in it is among
// them: its bounding disk projects within P - stagger along each axis (P the
// period, stagger how far the grid extends beyond it, as with the offset rows
// of hexagon grids), or it is a circle whose center projects within
// P / 2 - stagger and whose radius is below 2 P. Other blueprints are rejected
// on every rank before any parallel region; without edge wrap everything is
// accepted, and the api stays usable after a rejection. The limits are lowered
// by EXACT_FILTER_REL_TOL times the period. Single-tile triangle and hexagon
// grids reject edge wrap outright. The bounding-disk rule is also checked
// directly (bounding_disk_within_wrap) at its margin, in 2D and 3D.

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "api_test_helpers.h"
#include "bounding_box.h"
#include "creator_registry.h"
#include "gf2d_geometry.h"
#include "gf_collection.h"
#include "gf_creators.h"
#include "mask.h"

using namespace sapi;
using sapi::test::ApiTest;

namespace {

constexpr const char *TOO_WIDE =
    "Mask blueprint reaches too far for the edge-wrap period";

// Connections of a population to itself through the given blueprint
std::size_t connect_with(ApiTest &t, const std::size_t population,
                         const std::string &mask,
                         const std::vector<space_t> &params,
                         const std::vector<space_t> &offset,
                         const bool edge_wrap) {
  MPStruct mps;
  copy_to_charray_from_string(mps.mask_blueprint_name_, mask, t.gc);
  copy_to_array_from_collection(mps.mask_blueprint_params_, params, t.gc);
  copy_to_array_from_collection(mps.mask_blueprint_offset_, offset, t.gc);

  CPStruct cps;
  cps.edge_wrap_ = edge_wrap;
  copy_to_charray_from_string(cps.rule_, "pairwise_bernoulli", t.gc);
  copy_to_charray_from_string(cps.prob_df_name_, "constant", t.gc);
  copy_to_array_from_collection(cps.prob_df_params_, std::vector<space_t>{1.},
                                t.gc);
  copy_to_charray_from_string(cps.weight_df_name_, "constant", t.gc);
  copy_to_array_from_collection(cps.weight_df_params_, std::vector<space_t>{1.},
                                t.gc);
  copy_to_charray_from_string(cps.delay_df_name_, "constant", t.gc);
  copy_to_array_from_collection(cps.delay_df_params_, std::vector<space_t>{1.},
                                t.gc);

  return t.capi.compute_spatial_connections(population, population, mps, cps)
      .first;
}

struct Case {
  const char *check;
  const char *mask;
  std::vector<space_t> params;
  std::vector<space_t> offset;
  bool edge_wrap;
  bool accepted;
};

void run_cases(ApiTest &t, const std::vector<tileidx_t> &dimensions,
               const std::vector<space_t> &sides, const std::string &shape,
               const std::vector<Case> &cases) {
  tileidx_t tiles = 1;
  for (const auto dimension : dimensions)
    tiles *= dimension;

  for (const auto &c : cases) {
    t.reset();
    t.generate_grid(t.ownership(tiles), dimensions, sides, shape, 1);
    const auto population = t.generate_nodes(200);
    const auto call = [&] {
      connect_with(t, population, c.mask, c.params, c.offset, c.edge_wrap);
    };
    if (c.accepted)
      t.expect_no_throw(c.check, call);
    else
      t.expect_throw<std::invalid_argument>(c.check, call, TOO_WIDE);
  }
}

// 4 x 2 unit squares: periods 4 (x) and 2 (y), no stagger
void rectangle_grid_test(ApiTest &t) {
  run_cases(
      t, {4, 2}, {1, 1}, "rectangle",
      {{"centered circle within the period", "circular", {1.9}, {}, true, true},
       {"centered circle of one period", "circular", {2.}, {}, true, true},
       // Centered circles below two periods: 2 P = 4 along y
       {"centered circle below two periods", "circular", {3.9}, {}, true, true},
       {"centered circle of two periods", "circular", {4.}, {}, true, false},
       // Within the margin below 2 P = 4 (EXACT_FILTER_REL_TOL is 2^-30)
       {"centered circle within the margin of two periods",
        "circular",
        {4. * (1. - 0x1p-31)},
        {},
        true,
        false},
       {"centered circle of several periods",
        "circular",
        {10.},
        {},
        true,
        false},
       // Disk within 2 - 0 along y: 0.9 + 0.3
       {"offset circle within the period",
        "circular",
        {0.3},
        {0., 0.9},
        true,
        true},
       // Disk beyond the period (0.9 + 1.5), center within 2 / 2
       {"wide circle centered within half a period",
        "circular",
        {1.5},
        {0., 0.9},
        true,
        true},
       // Disk beyond the period (1.1 + 1.5), center beyond 2 / 2
       {"wide circle centered beyond half a period",
        "circular",
        {1.5},
        {0., 1.1},
        true,
        false},
       {"offset circle beyond the period",
        "circular",
        {0.5},
        {0., 1.6},
        true,
        false},
       {"offset circle without edge wrap",
        "circular",
        {0.5},
        {0., 1.6},
        false,
        true},
       // Smallest disk centered at (0.75, 0.75), radius 1.06: 1.81 < 2
       {"triangle within the period",
        "triangular",
        {1.5, 0., 0., 1.5},
        {},
        true,
        true},
       // Smallest disk centered at (0.5, 1), radius 1.12: 2.12 > 2
       {"triangle beyond the period",
        "triangular",
        {0., 2., 1., 0.},
        {},
        true,
        false},
       // Only the circle is exempt when centered: the ellipse and the annulus
       // are judged by their bounding disk
       {"centered ellipse beyond the period",
        "elliptical",
        {2.2, 0.5},
        {},
        true,
        false},
       {"centered annulus beyond the period",
        "annular",
        {1., 2.1},
        {},
        true,
        false},
       {"centered annulus within the period",
        "annular",
        {1., 1.9},
        {},
        true,
        true}});

  t.reset();
  t.generate_grid(t.ownership(8), {4, 2}, {1, 1}, "rectangle", 1);
  const auto population = t.generate_nodes(200);
  t.expect_throw<std::invalid_argument>(
      "rejected before a valid call",
      [&] { connect_with(t, population, "circular", {0.5}, {0., 1.6}, true); },
      TOO_WIDE);
  t.expect_no_throw("valid call after the rejection", [&] {
    t.expect(0 < t.count_incoming(
                     connect_with(t, population, "circular", {0.5}, {}, true)),
             "connections after the rejection");
  });
}

// 4 x 2 triangle positions on 2 x 2 unit squares: periods 2 and 2, no stagger
void triangle_grid_test(ApiTest &t) {
  run_cases(t, {4, 2}, {1}, "triangle",
            {{"triangle grid, offset circle within",
              "circular",
              {0.3},
              {1.6, 0.},
              true,
              true},
             {"triangle grid, offset circle beyond",
              "circular",
              {0.3},
              {1.8, 0.},
              true,
              false}});
}

// 2 x 2 hexagons of side 1: x period 2 sqrt(3) = 3.46 with stagger 0.87 (the
// offset rows), so disks within 2.60 and circle centers within 0.87; y period
// 3 with stagger 0.5
void hexagon_grid_test(ApiTest &t) {
  run_cases(
      t, {2, 2}, {1}, "hexagon",
      {{"hexagon grid, centered circle", "circular", {2.9}, {}, true, true},
       // Half a row period up, where the offset rows reach beyond the x
       // period: within 2 P - W = 2.60 (2.5)
       {"hexagon grid, offset circle within",
        "circular",
        {0.3},
        {2.2, 1.5},
        true,
        true},
       // Within the period (2.7 < 3.46) but beyond 2.60: without the check,
       // 143 of 245478 pairs of 3000 nodes were lost
       {"hexagon grid, offset circle beyond",
        "circular",
        {0.3},
        {2.4, 1.5},
        true,
        false},
       {"hexagon grid, centered ellipse beyond",
        "elliptical",
        {2.7, 0.2},
        {},
        true,
        false}});
}

// The grid functors' wrap geometry (periods and staggers) against the tiles
// themselves, on rotated grids too: each period is the displacement of the
// origin shifted by the grid dimension along its axis, and the stagger how far
// the vertices of all tiles extend beyond it
void wrap_geometry_test(ApiTest &t) {
  struct Grid {
    const char *shape;
    std::vector<tileidx_t> dims;
    std::vector<space_t> sides;
    space_t angle;
  };
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);

  for (const auto &g : std::vector<Grid>{{"rectangle", {3, 2}, {1., 0.5}, 0},
                                         {"rectangle", {3, 2}, {1., 0.5}, 45},
                                         {"triangle", {4, 2}, {1., 2.}, 0},
                                         {"triangle", {4, 2}, {1.}, 180},
                                         {"hexagon", {2, 4}, {1.}, 0},
                                         {"hexagon", {3, 2}, {0.5}, 30}}) {
    const auto gfc = construct_gf_collection<Coord2D>(
        {0.3, -0.2}, g.dims, g.shape, g.sides, {g.angle}, gscr, socr, ctcr);
    const auto reported = gfc.wrap_geometry();
    t.expect(reported.wraps_,
             (std::string(g.shape) + " grid with several tiles wraps").c_str());
    const GridPosition<Coord2D> origin_position{0, 0};
    const auto origin = gfc.shift_origin(
        origin_position, GridPositionParity<Coord2D>{true, true});
    for (std::size_t axis = 0; axis < 2; ++axis) {
      GridPosition<Coord2D> shifted{0, 0};
      shifted[axis] = g.dims[axis];
      GridPositionParity<Coord2D> parity{true, true};
      parity[axis] = evenTix(g.dims[axis]);
      const Coord2D period = gfc.shift_origin(shifted, parity) - origin;
      const space_t length = std::sqrt(vector_norm2(period));

      space_t low = std::numeric_limits<space_t>::infinity();
      space_t high = -low;
      for (tileidx_t i = 0; i < g.dims[0]; ++i)
        for (tileidx_t j = 0; j < g.dims[1]; ++j) {
          const GridPosition<Coord2D> position{i, j};
          const GridPositionParity<Coord2D> position_parity{evenTix(i),
                                                            evenTix(j)};
          for (const auto &vertex :
               gfc.create_tile(gfc.shift_origin(position, position_parity),
                               position_parity)
                   .vertices_) {
            const space_t projection = vector_dot(vertex, period) / length;
            low = std::fmin(low, projection);
            high = std::fmax(high, projection);
          }
        }
      const std::string where = std::string(g.shape) + " grid at " +
                                std::to_string(g.angle) + " degrees, axis " +
                                std::to_string(axis);
      t.expect(std::sqrt(vector_norm2(reported.periods_[axis] - period)) <=
                   1e-12 * length,
               ("period of the " + where).c_str());
      t.expect(std::fabs(reported.staggers_[axis] -
                         std::fmax(high - low - length, 0.)) <= 1e-12 * length,
               ("stagger of the " + where).c_str());
    }
  }
}

// Single-tile triangle and hexagon grids: their one-tile shifts change the
// parity, so the images are no translations by a period and edge wrap is
// rejected for any blueprint; without edge wrap, or on a single rectangle,
// connections work
void single_tile_test(ApiTest &t) {
  constexpr const char *NO_WRAP =
      "Edge wrap is not available on single-tile triangle and hexagon grids";
  for (const std::string shape : {"triangle", "hexagon"}) {
    t.reset();
    t.generate_grid(t.ownership(1), {1, 1}, {1.}, shape, 1);
    const auto population = t.generate_nodes(50);
    t.expect_throw<std::invalid_argument>(
        (shape + " single tile with edge wrap").c_str(),
        [&] { connect_with(t, population, "circular", {0.1}, {}, true); },
        NO_WRAP);
    t.expect_no_throw((shape + " single tile without edge wrap").c_str(), [&] {
      connect_with(t, population, "circular", {0.1}, {}, false);
    });
  }
  t.reset();
  t.generate_grid(t.ownership(1), {1, 1}, {1., 1.}, "rectangle", 1);
  const auto population = t.generate_nodes(50);
  t.expect_no_throw("rectangle single tile with edge wrap", [&] {
    connect_with(t, population, "circular", {0.1}, {}, true);
  });
}

// The bounding-disk rule alone: the projection of the disk center on the
// period plus the radius must stay below the period less the stagger, lowered
// by EXACT_FILTER_REL_TOL times the period; only the projection counts
void bounding_disk_test(ApiTest &t) {
  constexpr space_t PERIOD = 4., STAGGER = 0.5;
  const space_t limit = PERIOD - STAGGER;
  const space_t margin = EXACT_FILTER_REL_TOL * PERIOD;
  // Directions of the period: along x, and along (3, 4) / 5
  for (const auto &direction :
       {construct_coord_2D(1., 0.), construct_coord_2D(0.6, 0.8)}) {
    const Coord2D period = direction * PERIOD;
    const Coord2D normal = construct_coord_2D(-direction.y_, direction.x_);
    for (const space_t side : {1., -1.}) {
      const auto circle = [&](const space_t reach, const space_t across) {
        const space_t radius = 1.;
        const Coord2D center =
            direction * (side * (reach - radius)) + normal * across;
        return construct_mask<Coord2D>(MASK_SHAPE::CIRCULAR, {}, {radius},
                                       {center.x_, center.y_});
      };
      const std::string at =
          std::string("circle, period (") + std::to_string(period.x_) + ", " +
          std::to_string(period.y_) + "), side " + std::to_string(side);
      t.expect(bounding_disk_within_wrap(circle(limit - 2 * margin, 0.), period,
                                         STAGGER),
               ("reach inside the margin accepted: " + at).c_str());
      t.expect(!bounding_disk_within_wrap(circle(limit - margin / 2, 0.),
                                          period, STAGGER),
               ("reach within the margin rejected: " + at).c_str());
      t.expect(
          !bounding_disk_within_wrap(circle(limit + 0.1, 0.), period, STAGGER),
          ("reach beyond the limit rejected: " + at).c_str());
      t.expect(
          bounding_disk_within_wrap(circle(limit - 0.1, 50.), period, STAGGER),
          ("offset across the period ignored: " + at).c_str());
      t.expect(!bounding_disk_within_wrap(circle(limit - 0.1, 0.), period,
                                          STAGGER + 0.2),
               ("larger stagger rejects: " + at).c_str());
    }
  }

  // Ellipses are judged by their bounding disk (the major semi-axis)
  const Coord2D period = construct_coord_2D(PERIOD, 0.);
  t.expect(
      bounding_disk_within_wrap(
          construct_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, {}, {3.4, 0.1}, {}),
          period, STAGGER),
      "ellipse with a major semi-axis below the limit accepted");
  t.expect(bounding_disk_within_wrap(
               construct_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, {},
                                       {3.4, 0.1, 90.}, {}),
               period, STAGGER),
           "turned ellipse with a major semi-axis below the limit accepted");
  t.expect(!bounding_disk_within_wrap(
               construct_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, {},
                                       {3.6, 0.1, 90.}, {}),
               period, STAGGER),
           "ellipse with a major semi-axis beyond the limit rejected, "
           "however it is turned");

  // 3D: a sphere along a tilted period
  const Coord3D direction3 = construct_coord_3D(2. / 3, -2. / 3, 1. / 3);
  const Coord3D period3 = direction3 * PERIOD;
  const auto sphere = [&](const space_t reach) {
    const Coord3D center = direction3 * (reach - 1.);
    return construct_mask<Coord3D>(MASK_SHAPE::SPHERICAL, {}, {1.},
                                   {center.x_, center.y_, center.z_});
  };
  t.expect(
      bounding_disk_within_wrap(sphere(limit - 2 * margin), period3, STAGGER),
      "sphere reach inside the margin accepted");
  t.expect(
      !bounding_disk_within_wrap(sphere(limit - margin / 2), period3, STAGGER),
      "sphere reach within the margin rejected");
}

} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);
  int result = 0;
  {
    ApiTest t;
    wrap_geometry_test(t);
    bounding_disk_test(t);
    single_tile_test(t);
    rectangle_grid_test(t);
    triangle_grid_test(t);
    hexagon_grid_test(t);
    t.reset();
    result = t.result();
  }
  finalize_mpi();
  return result;
}
