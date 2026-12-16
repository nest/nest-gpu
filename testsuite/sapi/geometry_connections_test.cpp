/*
 *  geometry_connections_test.cpp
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

// pairwise_bernoulli with probability 1 connects every node pair whose
// displacement, target - (source + offset), is in the blueprint, for offsets
// and blueprint shapes on every grid shape, with and without edge wrap (then
// for some periodic image of the target). Each rank compares its incoming
// connections with a brute force over the nodes of all ranks. With edge wrap,
// blueprints that could need images two periods away are expected to be
// rejected (Mask::within_wrap, with periods and tiles measured here).
// Grids far from the origin (2e3 and 2e4 tile sizes) with nodes inserted on a
// lattice of step 1/10: every node on a face of a parallelogram or triangular
// blueprint is connected, through the manager's scaling of the blueprint's
// tolerance to the grid's positions (with and without edge wrap).

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "api_converters.h"
#include "bounding_box.h"
#include "c_api.h"
#include "creator_registry.h"
#include "gf2d_geometry.h"
#include "gf_collection.h"
#include "gf_creators.h"
#include "mask.h"
#include "test_helpers.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

using namespace sapi;

namespace {

GC gc;
CAPI capi;

struct GridDef {
  std::string shape;
  std::vector<tileidx_t> dims;
  std::vector<space_t> sides;
  split_t splits;
  std::vector<space_t> origin{0., 0.};
};

struct BlueprintDef {
  std::string name;
  MASK_SHAPE shape;
  std::vector<space_t> params;
  std::vector<space_t> offset;
};

struct Node {
  vp_t rank;
  nodeidx_t index;
  Coord2D coord;
};

void fill(CharArray &c, const std::string &s) {
  if (!s.empty())
    copy_to_charray_from_string(c, s, gc);
}

void fill(SpaceTArray &a, const std::vector<space_t> &v) {
  if (!v.empty())
    copy_to_array_from_collection(a, v, gc);
}

std::size_t setup_population(const largenodeidx_t count, const uint8_t mode,
                             std::vector<nodeidx_t> &next_index) {
  const auto counts = capi.generate_nodes_in_grid(count, TileIdxArray{}, mode);
  RankNodeSequenceMap sequences;
  for (vp_t rank = 0; rank < capi.get_num_processes(); ++rank) {
    if (counts[rank] < 1)
      continue;
    sequences.emplace(rank, NodeSequence(next_index[rank], counts[rank]));
    next_index[rank] += counts[rank];
  }
  return capi.generate_nodes_in_tiles(sequences, mode);
}

// Local nodes of a population (coordinates are planar: all x, then all y)
std::vector<Node> local_nodes(const std::size_t population) {
  const auto *view = capi.view_node_positions({true, population}, {});
  const auto n = view->count_;
  std::vector<Node> nodes;
  for (std::size_t i = 0; i < n; ++i)
    nodes.push_back(
        {capi.get_rank(), view->indexes_[i],
         construct_coord_2D(view->coordinates_[i], view->coordinates_[i + n])});
  capi.free_view_gc();
  return nodes;
}

std::vector<Node> all_nodes(const std::vector<Node> &local) {
  std::vector<double> send;
  for (const auto &node : local) {
    send.push_back(node.rank);
    send.push_back(node.index);
    send.push_back(node.coord.x_);
    send.push_back(node.coord.y_);
  }
  std::vector<double> recv;
  std::vector<int> counts, displacements;
  if (coordinated_all_gatherv_as_ul(send, recv, counts, displacements) == 0)
    recv = send;

  std::vector<Node> nodes;
  for (std::size_t i = 0; i < recv.size(); i += 4)
    nodes.push_back({static_cast<vp_t>(recv[i]),
                     static_cast<nodeidx_t>(recv[i + 1]),
                     construct_coord_2D(recv[i + 2], recv[i + 3])});
  return nodes;
}

GFCollection<Coord2D> grid_functors(const GridDef &g) {
  CreatorRegistry<GridTargetPositionShifts<Coord2D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord2D>> socr;
  CreatorRegistry<CachedTileCreator<Coord2D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  return construct_gf_collection<Coord2D>({0., 0.}, g.dims, g.shape, g.sides,
                                          {0}, gscr, socr, ctcr);
}

// The two periods (x, then y), from the grid functors (as the tile images are)
std::array<Coord2D, 2> periods(const GridDef &g) {
  const auto gfc = grid_functors(g);
  const auto origin = gfc.shift_origin({0, 0}, {true, true});
  return {gfc.shift_origin({g.dims[0], 0}, {evenTix(g.dims[0]), true}) - origin,
          gfc.shift_origin({0, g.dims[1]}, {true, evenTix(g.dims[1])}) -
              origin};
}

// Periodicity measured here: the periods from the shifted origins, the
// stagger from how far the vertices of all tiles extend beyond one period
// along each; the grid functors' own wrap_geometry must agree
WrapGeometry<Coord2D> measured_wrap_geometry(const GridDef &g) {
  const auto gfc = grid_functors(g);
  WrapGeometry<Coord2D> measured{.periods_ = periods(g), .staggers_ = {}};
  const auto reported = gfc.wrap_geometry();
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto &period = measured.periods_[axis];
    const space_t length = std::sqrt(vector_norm2(period));
    space_t low = std::numeric_limits<space_t>::infinity();
    space_t high = -low;
    for (tileidx_t i = 0; i < g.dims[0]; ++i)
      for (tileidx_t j = 0; j < g.dims[1]; ++j) {
        const GridPosition<Coord2D> position{i, j};
        const GridPositionParity<Coord2D> parity{evenTix(i), evenTix(j)};
        for (const auto &vertex :
             gfc.create_tile(gfc.shift_origin(position, parity), parity)
                 .vertices_) {
          const space_t projection = vector_dot(vertex, period) / length;
          low = std::fmin(low, projection);
          high = std::fmax(high, projection);
        }
      }
    measured.staggers_[axis] = std::fmax(high - low - length, 0.);
    if (1e-12 * length <
            std::sqrt(vector_norm2(reported.periods_[axis] - period)) ||
        1e-12 * length <
            std::fabs(reported.staggers_[axis] - measured.staggers_[axis])) {
      std::fprintf(stderr,
                   "geometry_connections_test: %s grid wrap geometry differs "
                   "from the tiles along axis %zu\n",
                   g.shape.c_str(), axis);
      std::abort();
    }
  }
  return measured;
}

// Periodic image shifts up to two periods away: SAPI tests one period away,
// so a blueprint it wrongly accepts as fitting the period shows up as pairs
// the brute force finds and SAPI misses
std::vector<Coord2D> image_shifts(const GridDef &g, const bool edge_wrap) {
  std::vector<Coord2D> shifts{construct_coord_2D(0., 0.)};
  if (!edge_wrap)
    return shifts;

  const auto [px, py] = periods(g);
  for (int i = -2; i <= 2; ++i)
    for (int j = -2; j <= 2; ++j)
      if (i != 0 || j != 0)
        shifts.push_back(px * space_t(i) + py * space_t(j));
  return shifts;
}

// 0: outside, 1: inside, 2: borderline (the verdict flips within 1e-9, only
// checked with edge wrap, whose image shifts are computed independently here)
int blueprint_verdict(const Mask<Coord2D> &blueprint, const Coord2D &source,
                      const Coord2D &target,
                      const std::vector<Coord2D> &shifts) {
  const auto in = [&](const Coord2D &perturbation) {
    bool inside = false;
    for (const auto &shift : shifts)
      inside |=
          blueprint.coord_in_mask(source, target + shift + perturbation).first;
    return inside;
  };
  const bool inside = in(construct_coord_2D(0., 0.));
  if (shifts.size() == 1)
    return inside;
  for (const auto &e :
       {construct_coord_2D(1e-9, 0.), construct_coord_2D(-1e-9, 0.),
        construct_coord_2D(0., 1e-9), construct_coord_2D(0., -1e-9)})
    if (in(e) != inside)
      return 2;
  return inside;
}

// Incoming connections of a call (source rank, source index, local target
// index); clears them
std::set<std::tuple<vp_t, nodeidx_t, nodeidx_t>>
incoming_connections(const std::size_t conn_index) {
  std::set<std::tuple<vp_t, nodeidx_t, nodeidx_t>> connections;
  const auto &incoming = capi.view_spatial_connections(conn_index)->first_;
  for (std::size_t r = 0; r < incoming.size_; ++r) {
    const auto &view = incoming.array_[r].second_;
    for (std::size_t p = 0; p < view.num_partitions_; ++p)
      for (std::size_t c = 0; c < view.partition_sizes_[p]; ++c)
        if (!connections
                 .emplace(incoming.array_[r].first_,
                          static_cast<nodeidx_t>(view.sources_[p][c]),
                          static_cast<nodeidx_t>(view.targets_[p][c]))
                 .second) {
          std::fprintf(stderr,
                       "geometry_connections_test: duplicate connection\n");
          std::abort();
        }
  }
  capi.clear_spatial_connections(conn_index);
  capi.free_view_gc();
  return connections;
}

CPStruct probability_one(const bool edge_wrap, const bool self_connections) {
  CPStruct cps;
  cps.edge_wrap_ = edge_wrap;
  cps.allow_self_connections_ = self_connections;
  fill(cps.rule_, "pairwise_bernoulli");
  fill(cps.prob_df_name_, "constant");
  fill(cps.prob_df_params_, {1.});
  fill(cps.weight_df_name_, "constant");
  fill(cps.weight_df_params_, {1.});
  fill(cps.delay_df_name_, "constant");
  fill(cps.delay_df_params_, {1.});
  return cps;
}

void test_blueprint(const GridDef &g, const std::vector<Node> &sources,
                    const std::size_t source_pop,
                    const std::vector<Node> &local_targets,
                    const std::size_t target_pop, const BlueprintDef &def,
                    const bool edge_wrap, const bool self_connections,
                    const std::optional<bool> &accepted = std::nullopt) {
  MPStruct mps;
  fill(mps.mask_blueprint_name_, def.name);
  fill(mps.mask_blueprint_params_, def.params);
  fill(mps.mask_blueprint_offset_, def.offset);

  const CPStruct cps = probability_one(edge_wrap, self_connections);

  const auto blueprint =
      construct_mask<Coord2D>(def.shape, {}, def.params, def.offset);

  // With edge wrap, a blueprint whose closest image of some pair could need a
  // shift of two periods is rejected instead: as given (computed by hand), or
  // as Mask::within_wrap predicts from the periodicity measured here
  if (edge_wrap &&
      !accepted.value_or(blueprint.within_wrap(measured_wrap_geometry(g)))) {
    bool rejected = false;
    try {
      capi.compute_spatial_connections(source_pop, target_pop, mps, cps);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected) {
      std::fprintf(stderr,
                   "geometry_connections_test: %s blueprint too wide for the "
                   "edge-wrap period was accepted\n",
                   def.name.c_str());
      std::abort();
    }
    return;
  }

  const auto [conn_index, dci] =
      capi.compute_spatial_connections(source_pop, target_pop, mps, cps);
  (void)dci;

  const auto connections = incoming_connections(conn_index);

  const auto shifts = image_shifts(g, edge_wrap);

  std::size_t matched = 0;
  for (const auto &t : local_targets)
    for (const auto &s : sources) {
      // Self connections: the same node is the same population, rank and index
      if (!self_connections && source_pop == target_pop && s.rank == t.rank &&
          s.index == t.index)
        continue;
      const bool connected = connections.count({s.rank, s.index, t.index});
      switch (blueprint_verdict(blueprint, s.coord, t.coord, shifts)) {
      case 0:
        assert(!connected);
        break;
      case 1:
        assert(connected);
        ++matched;
        break;
      default:
        matched += connected;
        break;
      }
    }
  assert(connections.size() == matched);
}

void generate_grid(const GridDef &g) {
  capi.reset();
  gc.free_gc();
  capi.set_rng_seed(4242);

  tileidx_t num_tiles = 1;
  for (const auto d : g.dims)
    num_tiles *= d;
  std::vector<std::set<tileidx_t>> ownership(capi.get_num_processes());
  for (tileidx_t t = 0; t < num_tiles; ++t)
    ownership[t % capi.get_num_processes()].insert(t);

  GPStruct gps;
  copy_to_array_from_collection(gps.grid_origin_, g.origin, gc);
  copy_to_array_from_collection(gps.grid_dimensions_, g.dims, gc);
  copy_to_charray_from_string(gps.tile_type_, g.shape, gc);
  copy_to_array_from_collection(gps.tile_side_lengths_, g.sides, gc);
  gps.compute_splits_ = false;
  gps.num_splits_ = g.splits;
  capi.generate_tile_grid(*nested_collection_to_nested_array(ownership, gc),
                          gps);
}

// Lattice of step 1/10 for the far grids: blueprint faces 2 steps from the
// anchor, so a node's offset from the driver in steps decides its verdict
constexpr long FACE_STEPS = 2;
constexpr long PERIOD_STEPS = 20;

long steps(const space_t length) { return std::lround(length * 10); }

void test_far_blueprints() {
  const space_t face = FACE_STEPS / 10.;
  const std::vector<BlueprintDef> blueprints{
      {"parallelogram", MASK_SHAPE::PARALLELOGRAM, {face, 0, 0, face}, {}},
      {"triangular", MASK_SHAPE::TRIANGULAR, {face, 0, 0, face}, {}}};
  for (const long base : {20000L, 200000L}) {
    // Two by two tiles of side 1 spanning lattice steps base..base + 20 in x
    // and base / 2..base / 2 + 20 in y; tile 0 is centered half a side in
    const GridDef g{
        "rectangle", {2, 2}, {1.}, 1, {base / 10. + 0.5, base / 20. + 0.5}};
    generate_grid(g);

    // Interior lattice points, rounded once; every rank inserts the same
    std::vector<space_t> xy;
    std::vector<space_t> ys;
    for (long i = 1; i < PERIOD_STEPS; ++i)
      for (long j = 1; j < PERIOD_STEPS; ++j) {
        xy.push_back(static_cast<double>(base + i) / 10.);
        ys.push_back(static_cast<double>(base / 2 + j) / 10.);
      }
    xy.insert(xy.end(), ys.begin(), ys.end());
    CoordinatesViewStruct positions;
    positions.dimensions_ = 2;
    positions.count_ = ys.size();
    positions.coordinates_ = xy.data();
    const auto [counts, left] = capi.insert_positions_in_grid(positions);
    if (left->count_ != 0) {
      std::fprintf(stderr,
                   "geometry_connections_test: %zu lattice nodes left over\n",
                   left->count_);
      std::abort();
    }
    RankNodeSequenceMap sequences;
    for (vp_t rank = 0; rank < capi.get_num_processes(); ++rank)
      if (0 < counts[rank])
        sequences.emplace(rank, NodeSequence(0, counts[rank]));
    const auto population = capi.insert_positions_in_tiles(sequences);
    const auto targets = local_nodes(population);
    const auto sources = all_nodes(targets);

    for (const bool edge_wrap : {false, true})
      for (const auto &def : blueprints) {
        MPStruct mps;
        fill(mps.mask_blueprint_name_, def.name);
        fill(mps.mask_blueprint_params_, def.params);
        const auto [conn_index, dci] = capi.compute_spatial_connections(
            population, population, mps, probability_one(edge_wrap, false));
        (void)dci;
        const auto connections = incoming_connections(conn_index);

        std::size_t expected = 0;
        for (const auto &t : targets)
          for (const auto &s : sources) {
            if (s.rank == t.rank && s.index == t.index)
              continue;
            long dx = steps(t.coord.x_) - steps(s.coord.x_);
            long dy = steps(t.coord.y_) - steps(s.coord.y_);
            if (edge_wrap) {
              // Closest image: offsets in [-10, 10)
              dx = (dx % PERIOD_STEPS + 3 * PERIOD_STEPS / 2) % PERIOD_STEPS -
                   PERIOD_STEPS / 2;
              dy = (dy % PERIOD_STEPS + 3 * PERIOD_STEPS / 2) % PERIOD_STEPS -
                   PERIOD_STEPS / 2;
            }
            const bool in =
                def.shape == MASK_SHAPE::PARALLELOGRAM
                    ? std::max(std::labs(dx), std::labs(dy)) <= FACE_STEPS
                    : 0 <= dx && 0 <= dy && dx + dy <= FACE_STEPS;
            const bool connected =
                connections.contains({s.rank, s.index, t.index});
            if (in != connected) {
              std::fprintf(stderr,
                           "geometry_connections_test: %s blueprint %ld "
                           "steps from the origin%s: offset (%ld, %ld) %s\n",
                           def.name.c_str(), base,
                           edge_wrap ? ", edge wrap" : "", dx, dy,
                           in ? "not connected" : "connected");
              std::abort();
            }
            expected += in;
          }
        if (connections.size() != expected) {
          std::fprintf(stderr,
                       "geometry_connections_test: %s blueprint %ld steps "
                       "from the origin: %zu connections, %zu expected\n",
                       def.name.c_str(), base, connections.size(), expected);
          std::abort();
        }
      }
  }
}

} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);

  capi.set_rank(get_mpi_rank());
  capi.set_num_processes(get_num_mpi_processes());
  capi.set_num_threads(2);

  const std::vector<GridDef> grids{{"rectangle", {4, 3}, {1.}, 2},
                                   {"rectangle", {3, 4}, {2., 1.}, 2},
                                   {"triangle", {4, 4}, {1.}, 2},
                                   {"hexagon", {2, 4}, {1.}, 1}};
  const std::vector<BlueprintDef> blueprints{
      {"circular", MASK_SHAPE::CIRCULAR, {0.6}, {}},
      {"circular", MASK_SHAPE::CIRCULAR, {0.3}, {}},
      {"circular", MASK_SHAPE::CIRCULAR, {0.3}, {1., 0.}},
      {"circular", MASK_SHAPE::CIRCULAR, {0.3}, {2., 0.}},
      {"circular", MASK_SHAPE::CIRCULAR, {0.3}, {0., 0.5}},
      {"circular", MASK_SHAPE::CIRCULAR, {0.25}, {-0.2, -0.9}},
      {"elliptical", MASK_SHAPE::ELLIPTICAL, {1.5, 0.15, 45.}, {}},
      {"elliptical", MASK_SHAPE::ELLIPTICAL, {2., 0.2, 45.}, {0.5, 0.5}},
      {"parallelogram",
       MASK_SHAPE::PARALLELOGRAM,
       {0.3, -0.2, 0.5, 0.2},
       {0.5, 0.5}},
      {"triangular", MASK_SHAPE::TRIANGULAR, {0.9, 0., 0., 0.9}, {}}};

  for (const auto &g : grids) {
    generate_grid(g);

    std::vector<nodeidx_t> next_index(capi.get_num_processes(), 0);
    const auto source_pop = setup_population(300, 0, next_index);
    const auto target_pop = setup_population(300, 2, next_index);
    const auto local_sources = local_nodes(source_pop);
    const auto sources = all_nodes(local_sources);
    const auto targets = local_nodes(target_pop);

    for (const bool edge_wrap : {false, true}) {
      for (const auto &def : blueprints)
        test_blueprint(g, sources, source_pop, targets, target_pop, def,
                       edge_wrap, false);
      for (const bool self_connections : {false, true})
        test_blueprint(g, sources, source_pop, local_sources, source_pop,
                       blueprints[0], edge_wrap, self_connections);
    }
  }

  // Edge-wrap limits on a hexagon grid of side 1 (x period 3.46 with the
  // offset rows extending 0.87 beyond it, y period 6 with 0.5), with verdicts
  // computed by hand and enough nodes that a wrongly accepted blueprint loses
  // pairs the two-period brute force finds
  const GridDef hexagons{"hexagon", {2, 4}, {1.}, 1};
  const std::vector<std::pair<BlueprintDef, bool>> limits{
      // Bounding disk within 3.46 - 0.87 = 2.60 along x (2.5)
      {{"circular", MASK_SHAPE::CIRCULAR, {0.3}, {2.2, 1.5}}, true},
      // Within the period (2.7) but beyond 2.60 and not centered
      {{"circular", MASK_SHAPE::CIRCULAR, {0.3}, {2.4, 1.5}}, false},
      // Centered within 3.46 / 2 - 0.87 and below two periods (6.93)
      {{"circular", MASK_SHAPE::CIRCULAR, {3.4}, {}}, true},
      {{"circular", MASK_SHAPE::CIRCULAR, {7.}, {}}, false},
      // Ellipses are judged by their bounding disk only
      {{"elliptical", MASK_SHAPE::ELLIPTICAL, {2.5, 0.2}, {0., 1.5}}, true},
      {{"elliptical", MASK_SHAPE::ELLIPTICAL, {2.7, 0.2}, {0., 1.5}}, false}};
  generate_grid(hexagons);
  std::vector<nodeidx_t> next_index(capi.get_num_processes(), 0);
  const auto source_pop = setup_population(1500, 0, next_index);
  const auto target_pop = setup_population(1500, 2, next_index);
  const auto sources = all_nodes(local_nodes(source_pop));
  const auto targets = local_nodes(target_pop);
  for (const auto &[def, accepted] : limits)
    test_blueprint(hexagons, sources, source_pop, targets, target_pop, def,
                   true, false, accepted);

  test_far_blueprints();

  capi.reset();
  gc.free_gc();
  finalize_mpi();
  return 0;
}
