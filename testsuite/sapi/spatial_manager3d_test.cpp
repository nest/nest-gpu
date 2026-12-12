/*
 *  spatial_manager3d_test.cpp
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

// The 3D spatial manager end to end through the CAPI, on box, triangular-prism
// and hexagonal-prism grids (rotated, off the origin), with any number of
// ranks. Each check is against data gathered from all ranks and an
// independent long double geometry:
//   grid view     3 dimensions, 8/6/12 vertices per tile, every tile owned
//                 once, every leaf vertex inside its tile
//   generation    free, squeezed and balanced, with and without target tiles:
//                 counts, and every node inside a (target) tile
//   insertion     random points, tile vertices and midpoints of tile vertices
//                 (on shared faces, edges and corners): every point inserted
//                 exactly once or returned as a leftover outside every tile
//   views         source masks slicing the node views
//   connections   every 3D blueprint (and an offset one) with probability 1,
//                 with and without edge wrap, against a brute force over the
//                 periodic images; the z displacement and distance kernels
//                 per pair; source/target masks; only_neighborhood; fixed in-
//                 and outdegree; connection counts
//   repeatability the same seed gives the same nodes and connections, another
//                 seed other nodes
//   validation    2D names and positions, and bad shells, are rejected

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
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
#include "gf_collection.h"
#include "gf_creators.h"
#include "mask.h"
#include "test_helpers.h"
#include "type_erasure_helpers.h"
#include "vp_interface.h"

#include "geometry3d_test_helpers.h"
#include "geometry_oracle.h"

using namespace sapi;
using geometry3d_test::real;
using geometry3d_test::V3;
using geometry_test::require;

namespace {
GC gc;
CAPI capi;
// Next node index per rank: node indexes are unique across the populations
// of a grid (simulator node ids)
std::vector<nodeidx_t> next_index;

struct GridDef {
  std::string shape;
  std::vector<space_t> sides;
  std::vector<tileidx_t> dims;
  largenodeidx_t nodes;
  std::size_t vertices_per_tile;
};

struct BlueprintDef {
  MASK_SHAPE shape;
  std::vector<space_t> params;
  std::vector<space_t> offset;
};

struct Node {
  vp_t rank;
  nodeidx_t index;
  std::array<space_t, 3> c;
};

// A tile as the intersection of the half-spaces of its facets (outward unit
// normal n, offset h: n . p <= h inside)
struct Hull {
  tileidx_t index;
  std::vector<V3> vertices;
  std::vector<std::pair<V3, real>> facets;
};

// Incoming connection (source rank, source index, target index) -> (weight,
// delay)
typedef std::map<std::tuple<vp_t, nodeidx_t, nodeidx_t>,
                 std::pair<conn_param_t, conn_param_t>>
    Incoming;

const std::vector<space_t> ORIGIN{0.1, -0.2, 0.3};
const std::vector<space_t> ANGLES{20, -10, 35};
constexpr split_t SPLITS = 2;
// Lengths are of order 1: a fixed tolerance for the hull tests
constexpr real TOL = 1e-9;

V3 point(const Node &node) { return {node.c[0], node.c[1], node.c[2]}; }

V3 cross(const V3 &a, const V3 &b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

std::string name_of(const MASK_SHAPE shape) {
  return MASK_SHAPE_NAMES[uint8_t(shape)];
}

template <typename F> void expect_invalid(const F &f, const std::string &what) {
  bool thrown = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    thrown = true;
  }
  require(thrown, what + " was accepted");
}

void fill(CharArray &c, const std::string &s) {
  if (!s.empty())
    copy_to_charray_from_string(c, s, gc);
}

void fill(SpaceTArray &a, const std::vector<space_t> &v) {
  if (!v.empty())
    copy_to_array_from_collection(a, v, gc);
}

tileidx_t num_tiles(const GridDef &g) {
  tileidx_t n = 1;
  for (const auto d : g.dims)
    n *= d;
  return n;
}

void setup_grid(const GridDef &g, const rng_seed_t seed) {
  capi.reset();
  gc.free_gc();
  capi.set_rng_seed(seed);
  next_index.assign(capi.get_num_processes(), 0);
  std::vector<std::set<tileidx_t>> ownership(capi.get_num_processes());
  for (tileidx_t t = 0; t < num_tiles(g); ++t)
    ownership[t % capi.get_num_processes()].insert(t);
  GPStruct gps;
  copy_to_array_from_collection(gps.grid_origin_, ORIGIN, gc);
  copy_to_array_from_collection(gps.grid_dimensions_, g.dims, gc);
  copy_to_charray_from_string(gps.tile_type_, g.shape, gc);
  copy_to_array_from_collection(gps.tile_side_lengths_, g.sides, gc);
  copy_to_array_from_collection(gps.tile_angular_offsets_, ANGLES, gc);
  gps.compute_splits_ = false;
  gps.num_splits_ = SPLITS;
  capi.generate_tile_grid(*nested_collection_to_nested_array(ownership, gc),
                          gps);
}

// Consecutive node indexes per rank across the populations of a grid
RankNodeSequenceMap sequences_from_counts(const NodeCountVector &counts) {
  RankNodeSequenceMap sequences;
  for (vp_t rank = 0; rank < capi.get_num_processes(); ++rank) {
    if (counts[rank] < 1)
      continue;
    sequences.emplace(rank, NodeSequence(next_index[rank], counts[rank]));
    next_index[rank] += counts[rank];
  }
  return sequences;
}

std::size_t populate(const largenodeidx_t count,
                     const std::vector<tileidx_t> &target_tiles,
                     const uint8_t mode) {
  TileIdxArray target{};
  if (!target_tiles.empty())
    copy_to_array_from_collection(target, target_tiles, gc);
  const auto counts = capi.generate_nodes_in_grid(count, target, mode);
  largenodeidx_t total = 0;
  for (const auto c : counts)
    total += c;
  require(total == count, "node counts per rank do not add up");
  return capi.generate_nodes_in_tiles(sequences_from_counts(counts), mode);
}

// Local nodes of a population (coordinates by dimension: every x, then every
// y, then every z), sliced by the source mask if one is given
std::vector<Node> local_nodes(const std::size_t population,
                              const MPStruct &mask = {}) {
  const auto *view = capi.view_node_positions({true, population}, mask);
  const auto n = view->count_;
  require(n == 0 || view->dimensions_ == 3, "node view is not 3D");
  std::vector<Node> nodes;
  for (std::size_t i = 0; i < n; ++i)
    nodes.push_back({capi.get_rank(),
                     view->indexes_[i],
                     {view->coordinates_[i], view->coordinates_[n + i],
                      view->coordinates_[2 * n + i]}});
  capi.free_view_gc();
  return nodes;
}

std::vector<double> gather(const std::vector<double> &send) {
  std::vector<double> recv;
  std::vector<int> counts, displacements;
  if (coordinated_all_gatherv_as_ul(send, recv, counts, displacements) == 0)
    recv = send;
  return recv;
}

// Sum of one value per rank, on every rank
double sum_over_ranks(const double value) {
  double total = 0;
  for (const auto v : gather({value}))
    total += v;
  return total;
}

std::vector<Node> all_nodes(const std::vector<Node> &local) {
  std::vector<double> send;
  for (const auto &node : local)
    send.insert(send.end(), {double(node.rank), double(node.index), node.c[0],
                             node.c[1], node.c[2]});
  const auto recv = gather(send);
  std::vector<Node> nodes;
  for (std::size_t i = 0; i < recv.size(); i += 5)
    nodes.push_back({static_cast<vp_t>(recv[i]),
                     static_cast<nodeidx_t>(recv[i + 1]),
                     {recv[i + 2], recv[i + 3], recv[i + 4]}});
  return nodes;
}

// Facets of the convex hull of the vertices: the planes through three
// vertices with every vertex on one side
std::vector<std::pair<V3, real>> facets_of(const std::vector<V3> &v) {
  std::vector<std::pair<V3, real>> facets;
  for (std::size_t i = 0; i < v.size(); ++i)
    for (std::size_t j = i + 1; j < v.size(); ++j)
      for (std::size_t k = j + 1; k < v.size(); ++k) {
        const V3 c = cross(v[j] - v[i], v[k] - v[i]);
        const real length = geometry3d_test::norm(c);
        if (length < TOL)
          continue;
        const V3 n = c * (1 / length);
        const real h = geometry3d_test::dot(n, v[i]);
        real low = 0, high = 0;
        for (const auto &w : v) {
          low = std::min(low, geometry3d_test::dot(n, w) - h);
          high = std::max(high, geometry3d_test::dot(n, w) - h);
        }
        if (high < TOL)
          facets.emplace_back(n, h);
        else if (-TOL < low)
          facets.emplace_back(n * -1, -h);
      }
  return facets;
}

// Largest signed distance beyond a facet: negative inside
real excess(const Hull &hull, const V3 &p) {
  real e = -1e300L;
  for (const auto &[n, h] : hull.facets)
    e = std::max(e, geometry3d_test::dot(n, p) - h);
  return e;
}

// Smallest excess over the tiles (of the listed indexes, if any)
real grid_excess(const std::vector<Hull> &hulls, const V3 &p,
                 const std::set<tileidx_t> &only = {}) {
  real e = 1e300L;
  for (const auto &hull : hulls)
    if (only.empty() || only.count(hull.index))
      e = std::min(e, excess(hull, p));
  return e;
}

// The grid view: every tile once over the ranks, with its vertices; the leaf
// vertices of the local tiles inside them
std::vector<Hull> grid_hulls(const GridDef &g) {
  const auto *view = capi.view_grid_vertices();
  require(view->dimensions_ == 3, "grid view is not 3D");
  std::vector<double> send;
  if (0 < view->num_tiles_) {
    require(view->vertices_per_tile_ == g.vertices_per_tile,
            g.shape + ": vertices per tile");
    require(0 < view->leaves_per_tile_ && 0 < view->vertices_per_leaf_,
            g.shape + ": no leaves");
  }
  const std::size_t tile_stride = 3 * view->vertices_per_tile_;
  const std::size_t leaf_stride = 3 * view->vertices_per_leaf_;
  for (std::size_t t = 0; t < view->num_tiles_; ++t) {
    Hull hull{view->tile_indexes_[t], {}, {}};
    send.push_back(view->tile_indexes_[t]);
    for (std::size_t k = 0; k < tile_stride; k += 3) {
      const space_t *c = view->tile_vertices_ + t * tile_stride + k;
      hull.vertices.push_back({c[0], c[1], c[2]});
      send.insert(send.end(), {c[0], c[1], c[2]});
    }
    hull.facets = facets_of(hull.vertices);
    for (std::size_t l = 0; l < view->leaves_per_tile_; ++l)
      for (std::size_t k = 0; k < leaf_stride; k += 3) {
        const space_t *c = view->leaf_vertices_ +
                           (t * view->leaves_per_tile_ + l) * leaf_stride + k;
        require(excess(hull, {c[0], c[1], c[2]}) < TOL,
                g.shape + ": leaf vertex outside its tile");
      }
  }
  capi.free_view_gc();

  const auto recv = gather(send);
  std::vector<Hull> hulls;
  std::set<tileidx_t> seen;
  for (std::size_t i = 0; i < recv.size(); i += 1 + 3 * g.vertices_per_tile) {
    Hull hull{static_cast<tileidx_t>(recv[i]), {}, {}};
    require(seen.insert(hull.index).second, g.shape + ": tile owned twice");
    for (std::size_t k = 0; k < g.vertices_per_tile; ++k)
      hull.vertices.push_back(
          {recv[i + 1 + 3 * k], recv[i + 2 + 3 * k], recv[i + 3 + 3 * k]});
    hull.facets = facets_of(hull.vertices);
    hulls.push_back(std::move(hull));
  }
  require(std::cmp_equal(seen.size(), num_tiles(g)),
          g.shape + ": tiles missing");
  return hulls;
}

void test_generation(const GridDef &g, const std::vector<Hull> &hulls) {
  const std::vector<tileidx_t> targets{0, num_tiles(g) / 2, num_tiles(g) - 1};
  // Target tiles need a mode that fills each tile (not free)
  TileIdxArray target_array{};
  copy_to_array_from_collection(target_array, targets, gc);
  expect_invalid([&] { capi.generate_nodes_in_grid(g.nodes, target_array, 0); },
                 g.shape + ": target tiles in free mode");
  for (const uint8_t mode : {0, 1, 2})
    for (const bool targeted : {false, true}) {
      if (targeted && mode == 0)
        continue;
      const auto pop = populate(
          g.nodes, targeted ? targets : std::vector<tileidx_t>{}, mode);
      const auto nodes = all_nodes(local_nodes(pop));
      require(std::cmp_equal(nodes.size(), g.nodes),
              g.shape + ": generated node count");
      const std::set<tileidx_t> only =
          targeted ? std::set<tileidx_t>(targets.begin(), targets.end())
                   : std::set<tileidx_t>{};
      std::set<std::pair<vp_t, nodeidx_t>> ids;
      for (const auto &node : nodes) {
        require(ids.emplace(node.rank, node.index).second,
                g.shape + ": node index repeated");
        require(grid_excess(hulls, point(node), only) < TOL,
                g.shape + ": generated node outside its tiles");
      }
    }
}

void test_insertion(const GridDef &g, const std::vector<Hull> &hulls) {
  // The same points on every rank: random ones around the grid, then tile
  // vertices and midpoints of tile vertex pairs
  V3 low{1e300L, 1e300L, 1e300L}, high{-1e300L, -1e300L, -1e300L};
  for (const auto &hull : hulls)
    for (const auto &v : hull.vertices) {
      low = {std::min(low.x, v.x), std::min(low.y, v.y), std::min(low.z, v.z)};
      high = {std::max(high.x, v.x), std::max(high.y, v.y),
              std::max(high.z, v.z)};
    }
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> unit(-0.1, 1.1);
  std::vector<space_t> coords;
  for (int i = 0; i < 400; ++i)
    coords.insert(coords.end(), {double(low.x + unit(gen) * (high.x - low.x)),
                                 double(low.y + unit(gen) * (high.y - low.y)),
                                 double(low.z + unit(gen) * (high.z - low.z))});
  for (const auto &hull : hulls)
    for (std::size_t i = 0; i < hull.vertices.size(); ++i)
      for (std::size_t j = i; j < hull.vertices.size(); ++j) {
        const V3 m = (hull.vertices[i] + hull.vertices[j]) * 0.5L;
        coords.insert(coords.end(), {double(m.x), double(m.y), double(m.z)});
      }

  // The library takes the positions per dimension: every x, then every y,
  // then every z
  const std::size_t num_points = coords.size() / 3;
  std::vector<space_t> axes(coords.size());
  for (std::size_t i = 0; i < num_points; ++i)
    for (std::size_t axis = 0; axis < 3; ++axis)
      axes[i + axis * num_points] = coords[3 * i + axis];
  CoordinatesViewStruct positions{3, num_points, nullptr, axes.data()};
  const auto [counts, leftovers] = capi.insert_positions_in_grid(positions);
  std::multiset<std::array<space_t, 3>> remaining;
  for (std::size_t i = 0; i < coords.size(); i += 3)
    remaining.insert({coords[i], coords[i + 1], coords[i + 2]});
  require(leftovers->dimensions_ == 3, "leftovers are not 3D");
  const auto num_left = leftovers->count_;
  for (std::size_t i = 0; i < num_left; ++i) {
    const std::array<space_t, 3> c{leftovers->coordinates_[i],
                                   leftovers->coordinates_[i + num_left],
                                   leftovers->coordinates_[i + 2 * num_left]};
    require(-TOL < grid_excess(hulls, {c[0], c[1], c[2]}),
            g.shape + ": a point inside the grid was left over");
    const auto it = remaining.find(c);
    require(it != remaining.end(), g.shape + ": unknown leftover");
    remaining.erase(it);
  }
  capi.free_view_gc();

  const auto pop =
      capi.insert_positions_in_tiles(sequences_from_counts(counts));
  const auto nodes = all_nodes(local_nodes(pop));
  std::multiset<std::array<space_t, 3>> inserted;
  for (const auto &node : nodes) {
    require(grid_excess(hulls, point(node)) < TOL,
            g.shape + ": inserted node outside the grid");
    inserted.insert(node.c);
  }
  require(inserted == remaining,
          g.shape + ": inserted points differ from the points not left over");

  // 2D positions, and positions of 4 coordinates
  CoordinatesViewStruct planar{2, 2, nullptr, axes.data()};
  expect_invalid([&] { capi.insert_positions_in_grid(planar); },
                 "2D positions in a 3D grid");
  CoordinatesViewStruct four{4, 1, nullptr, axes.data()};
  expect_invalid([&] { capi.insert_positions_in_grid(four); },
                 "positions of 4 coordinates in a 3D grid");
}

// The anchor of the source masks: the mean of the tile vertices
std::vector<space_t> grid_center(const std::vector<Hull> &hulls) {
  V3 sum{0, 0, 0};
  std::size_t n = 0;
  for (const auto &hull : hulls)
    for (const auto &v : hull.vertices) {
      sum = sum + v;
      ++n;
    }
  return {double(sum.x / n), double(sum.y / n), double(sum.z / n)};
}

void test_sliced_views(const GridDef &g, const std::vector<Hull> &hulls) {
  const auto pop = populate(g.nodes, {}, 0);
  const auto nodes = all_nodes(local_nodes(pop));
  const auto center = grid_center(hulls);
  const V3 anchor{center[0], center[1], center[2]};
  for (const auto &[shape, params] :
       {std::pair<MASK_SHAPE, std::vector<space_t>>{
            MASK_SHAPE::ELLIPSOIDAL, {1.2, 0.8, 0.6, 30, -20, 45}},
        {MASK_SHAPE::SPHERICAL_SHELL, {0.5, 1.1}},
        {MASK_SHAPE::TETRAHEDRAL, {1.5, 0, 0, 0.2, 1.2, 0, 0.1, 0.2, 0.9}}}) {
    MPStruct mps;
    fill(mps.source_mask_name_, name_of(shape));
    fill(mps.source_mask_origin_, center);
    fill(mps.source_mask_params_, params);
    std::set<std::pair<vp_t, nodeidx_t>> sliced;
    for (const auto &node : all_nodes(local_nodes(pop, mps)))
      sliced.emplace(node.rank, node.index);
    std::size_t inside = 0;
    for (const auto &node : nodes) {
      const int m =
          geometry3d_test::mask_membership(shape, params, point(node) - anchor);
      const bool in = sliced.count({node.rank, node.index});
      require(m == 0 || in == (m == 1),
              g.shape + ": " + name_of(shape) + " view slicing");
      inside += m == 1;
    }
    require(0 < inside, g.shape + ": " + name_of(shape) + " slices nothing");
  }
}

GFCollection<Coord3D> grid_functors(const GridDef &g) {
  CreatorRegistry<GridTargetPositionShifts<Coord3D>> gscr;
  CreatorRegistry<ShiftedOriginCreator<Coord3D>> socr;
  CreatorRegistry<CachedTileCreator<Coord3D>> ctcr;
  initialize_gsc_registry(gscr);
  initialize_soc_registry(socr);
  initialize_ctc_registry(ctcr);
  return construct_gf_collection<Coord3D>(ORIGIN, g.dims, g.shape, g.sides,
                                          ANGLES, gscr, socr, ctcr);
}

// Image shifts i p0 + j p1 + l p2 with |i|, |j|, |l| <= 1 (only 0 without
// edge wrap); the periods from the grid functors, the brute force itself
// uses no SAPI geometry
std::vector<V3> image_shifts(const GridDef &g, const bool edge_wrap) {
  if (!edge_wrap)
    return {V3{0, 0, 0}};
  const auto periods = grid_functors(g).wrap_geometry().periods_;
  const V3 p0 = geometry3d_test::from(periods[0]);
  const V3 p1 = geometry3d_test::from(periods[1]);
  const V3 p2 = geometry3d_test::from(periods[2]);
  std::vector<V3> shifts;
  for (int i = -1; i <= 1; ++i)
    for (int j = -1; j <= 1; ++j)
      for (int l = -1; l <= 1; ++l)
        shifts.push_back(p0 * real(i) + p1 * real(j) + p2 * real(l));
  return shifts;
}

V3 offset_of(const BlueprintDef &b) {
  return b.offset.empty() ? V3{0, 0, 0}
                          : V3{b.offset[0], b.offset[1], b.offset[2]};
}

// Pair verdict over the images: 1 if some image is robustly inside (then the
// displacement of the closest such image in d, unique tells whether no other
// image is inside or in the band), 0 if one is in the band, -1 otherwise
int pair_verdict(const BlueprintDef &b, const V3 &s, const V3 &t,
                 const std::vector<V3> &shifts, const real reach, V3 &d,
                 bool &unique) {
  const V3 offset = offset_of(b);
  int best = -1, candidates = 0;
  for (const auto &k : shifts) {
    const V3 e = t + k - s - offset;
    if (reach < geometry3d_test::norm(e))
      continue;
    const int m = geometry3d_test::mask_membership(b.shape, b.params, e);
    candidates += m != -1;
    if (m == 1 &&
        (best != 1 || geometry3d_test::norm(e) < geometry3d_test::norm(d)))
      d = e;
    best = std::max(best, m);
  }
  unique = candidates == 1;
  return best;
}

CPStruct connection_parameters(const std::string &rule, const bool edge_wrap,
                               const count_t counts = 0) {
  CPStruct cps;
  cps.edge_wrap_ = edge_wrap;
  cps.connection_counts_ = counts;
  fill(cps.rule_, rule);
  fill(cps.prob_df_name_, "constant");
  fill(cps.prob_df_params_, {1.});
  fill(cps.weight_df_name_, "displacement_z");
  fill(cps.delay_df_name_, "distance");
  return cps;
}

// Incoming connections of the local targets, checked against the counts view
Incoming incoming(const std::size_t index) {
  Incoming connections;
  std::map<vp_t, std::size_t> per_rank;
  const auto &view = capi.view_spatial_connections(index)->first_;
  for (std::size_t r = 0; r < view.size_; ++r) {
    const auto rank = view.array_[r].first_;
    const auto &cv = view.array_[r].second_;
    for (std::size_t p = 0; p < cv.num_partitions_; ++p)
      for (std::size_t c = 0; c < cv.partition_sizes_[p]; ++c) {
        require(
            connections
                .emplace(std::tuple{rank,
                                    static_cast<nodeidx_t>(cv.sources_[p][c]),
                                    static_cast<nodeidx_t>(cv.targets_[p][c])},
                         std::pair{cv.weights_[p][c], cv.delays_[p][c]})
                .second,
            "connection repeated");
        ++per_rank[rank];
      }
  }
  const auto *counts = capi.view_connection_counts(index);
  std::size_t listed = 0;
  for (std::size_t i = 0; i < counts->incoming_ranks_; ++i) {
    const auto it = per_rank.find(counts->source_ranks_[i]);
    require(counts->incoming_counts_[i] ==
                (it == per_rank.end() ? 0 : it->second),
            "incoming connection counts differ from the connections");
    listed += counts->incoming_counts_[i];
  }
  require(listed == connections.size(), "connection counts miss ranks");
  capi.clear_spatial_connections(index);
  capi.free_view_gc();
  return connections;
}

bool close(const real value, const real expected) {
  return std::fabs(value - expected) <= 1e-5L * (1 + std::fabs(expected));
}

// Source and target masks of a connection call (anchors and parameters)
struct NodeMasks {
  std::vector<space_t> source_origin, source_params, target_origin,
      target_params;
};

// -1 outside, 0 in the band, 1 inside a node mask of the given anchor
int node_verdict(const std::vector<space_t> &origin, const MASK_SHAPE shape,
                 const std::vector<space_t> &params, const V3 &p) {
  return geometry3d_test::mask_membership(
      shape, params, p - V3{origin[0], origin[1], origin[2]});
}

// pairwise_bernoulli with probability 1 against the brute force: the robust
// pairs connected with weight the z displacement and delay the distance of
// the closest image, the outside pairs not
void test_blueprint(const GridDef &g, const BlueprintDef &b,
                    const std::vector<Node> &sources, const std::size_t spop,
                    const std::vector<Node> &targets, const std::size_t tpop,
                    const bool edge_wrap, const bool self,
                    const bool only_neighborhood = false,
                    const NodeMasks *masks = nullptr) {
  const std::string what = g.shape + " " + name_of(b.shape) +
                           (edge_wrap ? " wrap" : "") +
                           (masks ? " source/target masks" : "") +
                           (only_neighborhood ? " neighborhood" : "");
  MPStruct mps;
  fill(mps.mask_blueprint_name_, name_of(b.shape));
  fill(mps.mask_blueprint_params_, b.params);
  fill(mps.mask_blueprint_offset_, b.offset);
  if (masks != nullptr) {
    fill(mps.source_mask_name_, "spherical");
    fill(mps.source_mask_origin_, masks->source_origin);
    fill(mps.source_mask_params_, masks->source_params);
    fill(mps.target_mask_name_, "parallelepiped");
    fill(mps.target_mask_origin_, masks->target_origin);
    fill(mps.target_mask_params_, masks->target_params);
  }
  auto cps = connection_parameters("pairwise_bernoulli", edge_wrap);
  cps.allow_self_connections_ = self;
  cps.only_neighborhood_ = only_neighborhood;

  const auto blueprint =
      construct_mask<Coord3D>(b.shape, {}, b.params, b.offset);
  if (edge_wrap && !blueprint.within_wrap(grid_functors(g).wrap_geometry())) {
    expect_invalid(
        [&] { capi.compute_spatial_connections(spop, tpop, mps, cps); },
        what + ": a blueprint too wide for the period");
    return;
  }
  const auto [index, dci] =
      capi.compute_spatial_connections(spop, tpop, mps, cps);
  (void)dci;
  const auto connections = incoming(index);

  const auto shifts = image_shifts(g, edge_wrap);
  const real reach =
      geometry3d_test::mask_extent(b.shape, b.params) * (1 + 1e-6L) +
      geometry3d_test::norm(offset_of(b));
  std::size_t matched = 0, robust = 0;
  for (const auto &t : targets)
    for (const auto &s : sources) {
      if (!self && spop == tpop && s.rank == t.rank && s.index == t.index)
        continue;
      int verdict = 1;
      if (masks != nullptr)
        verdict = std::min(
            node_verdict(masks->source_origin, MASK_SHAPE::SPHERICAL,
                         masks->source_params, point(s)),
            node_verdict(masks->target_origin, MASK_SHAPE::PARALLELEPIPED,
                         masks->target_params, point(t)));
      V3 d{0, 0, 0};
      bool unique = false;
      verdict = std::min(verdict, pair_verdict(b, point(s), point(t), shifts,
                                               reach, d, unique));
      const auto it = connections.find({s.rank, s.index, t.index});
      const bool connected = it != connections.end();
      if (verdict == -1) {
        require(!connected, what + ": a pair outside the mask is connected");
        continue;
      }
      matched += connected;
      if (verdict == 0)
        continue;
      ++robust;
      require(connected, what + ": a pair inside the mask is not connected");
      if (unique)
        require(close(it->second.first, d.z) &&
                    close(it->second.second, geometry3d_test::norm(d)),
                what + ": weight or delay differs from the displacement");
    }
  require(connections.size() == matched,
          what + ": connections to unknown nodes");
  // Some pairs over all ranks, so that the case checks something
  require(0 < sum_over_ranks(double(robust)),
          what + ": no pair inside the mask");
}

const std::vector<BlueprintDef> BLUEPRINTS{
    {MASK_SHAPE::SPHERICAL, {0.5}, {}},
    {MASK_SHAPE::SPHERICAL, {0.3}, {0.4, -0.2, 0.3}},
    {MASK_SHAPE::SPHERICAL_SHELL, {0.25, 0.5}, {}},
    {MASK_SHAPE::ELLIPSOIDAL, {0.6, 0.35, 0.3, 30, -20, 45}, {}},
    {MASK_SHAPE::PARALLELEPIPED,
     {0.3, 0.06, 0, -0.09, 0.35, 0.03, 0, 0.06, 0.3},
     {}},
    {MASK_SHAPE::TETRAHEDRAL, {0.8, 0, 0, 0.1, 0.7, 0, 0.1, 0.1, 0.7}, {}}};

void test_connections(const GridDef &g, const std::vector<Hull> &hulls) {
  const auto spop = populate(g.nodes, {}, 0);
  const auto tpop = populate(g.nodes, {}, 2);
  const auto local_sources = local_nodes(spop);
  const auto sources = all_nodes(local_sources);
  const auto targets = local_nodes(tpop);
  const auto center = grid_center(hulls);
  const NodeMasks masks{center,
                        {1.2},
                        {center[0] + 0.3, center[1], center[2]},
                        {1, 0.2, 0, -0.1, 0.9, 0, 0, 0.1, 0.7}};
  for (const bool edge_wrap : {false, true}) {
    for (const auto &b : BLUEPRINTS)
      test_blueprint(g, b, sources, spop, targets, tpop, edge_wrap, false);
    for (const bool self : {false, true})
      test_blueprint(g, BLUEPRINTS[0], sources, spop, local_sources, spop,
                     edge_wrap, self);
    test_blueprint(g, BLUEPRINTS[0], sources, spop, targets, tpop, edge_wrap,
                   false, false, &masks);
    test_blueprint(g, {MASK_SHAPE::SPHERICAL, {0.3}, {}}, sources, spop,
                   targets, tpop, edge_wrap, false, true);
  }
}

// fixed_indegree and fixed_outdegree: every connection inside the mask, no
// pair twice. The degree is drawn per rank pair (each driver node against the
// candidates of one partner rank), so a driver gets K connections from each
// partner rank where it has K robust candidates and at most K otherwise. The
// partner of an indegree target is the source rank; an outdegree source meets
// the targets of each rank, the local ones here.
void test_fixed_rules(const GridDef &g) {
  constexpr std::size_t K = 4;
  const auto spop = populate(g.nodes, {}, 0);
  const auto tpop = populate(g.nodes, {}, 1);
  const auto sources = all_nodes(local_nodes(spop));
  const auto targets = local_nodes(tpop);
  const auto &b = BLUEPRINTS[0];
  const real reach =
      geometry3d_test::mask_extent(b.shape, b.params) * 1.000001L;
  for (const bool edge_wrap : {false, true}) {
    const auto shifts = image_shifts(g, edge_wrap);
    for (const std::string rule : {"fixed_indegree", "fixed_outdegree"}) {
      const std::string what =
          g.shape + " " + rule + (edge_wrap ? " wrap" : "");
      MPStruct mps;
      fill(mps.mask_blueprint_name_, name_of(b.shape));
      fill(mps.mask_blueprint_params_, b.params);
      const auto [index, dci] = capi.compute_spatial_connections(
          spop, tpop, mps, connection_parameters(rule, edge_wrap, count_t(K)));
      (void)dci;
      const auto connections = incoming(index);
      // Per driver and partner rank: robust candidates, candidates in the
      // band, connections
      std::map<std::tuple<vp_t, nodeidx_t, vp_t>, std::array<std::size_t, 3>>
          drivers;
      const bool in = rule == "fixed_indegree";
      for (const auto &t : targets)
        for (const auto &s : sources) {
          V3 d{0, 0, 0};
          bool unique = false;
          const int verdict =
              pair_verdict(b, point(s), point(t), shifts, reach, d, unique);
          const bool connected =
              connections.count({s.rank, s.index, t.index}) != 0;
          require(verdict != -1 || !connected,
                  what + ": a pair outside the mask is connected");
          auto &driver = in ? drivers[{t.rank, t.index, s.rank}]
                            : drivers[{s.rank, s.index, t.rank}];
          driver[0] += verdict == 1;
          driver[1] += verdict == 0;
          driver[2] += connected;
        }
      std::size_t full = 0;
      for (const auto &[id, c] : drivers) {
        require(c[2] <= K, what + ": more than K connections");
        if (K <= c[0]) {
          require(c[2] == K, what + ": fewer than K connections");
          ++full;
        } else {
          require(c[2] <= c[0] + c[1],
                  what + ": more connections than candidates");
        }
      }
      require(0 < sum_over_ranks(double(full)),
              what + ": no driver with K candidates");
    }
  }
}

// Gathered nodes and connections of one construction, in a canonical order
std::pair<std::vector<double>, std::vector<double>>
construct(const GridDef &g, const rng_seed_t seed) {
  setup_grid(g, seed);
  const auto spop = populate(g.nodes, {}, 0);
  const auto tpop = populate(g.nodes, {}, 2);
  std::vector<double> nodes;
  for (const auto pop : {spop, tpop})
    for (const auto &node : all_nodes(local_nodes(pop)))
      nodes.insert(nodes.end(), {double(node.rank), double(node.index),
                                 node.c[0], node.c[1], node.c[2]});
  std::vector<std::array<double, 6>> rows;
  for (const std::string rule : {"pairwise_bernoulli", "fixed_indegree"}) {
    MPStruct mps;
    fill(mps.mask_blueprint_name_, "spherical");
    fill(mps.mask_blueprint_params_, {0.5});
    auto cps = connection_parameters(rule, true, 3);
    fill(cps.prob_df_params_, {0.5});
    const auto [index, dci] =
        capi.compute_spatial_connections(spop, tpop, mps, cps);
    (void)dci;
    std::vector<double> send;
    for (const auto &[key, wd] : incoming(index))
      send.insert(send.end(),
                  {double(capi.get_rank()), double(std::get<0>(key)),
                   double(std::get<1>(key)), double(std::get<2>(key)),
                   double(wd.first), double(wd.second)});
    const auto recv = gather(send);
    for (std::size_t i = 0; i < recv.size(); i += 6)
      rows.push_back({recv[i], recv[i + 1], recv[i + 2], recv[i + 3],
                      recv[i + 4], recv[i + 5]});
    rows.push_back({-1, -1, -1, -1, -1, -1}); // rule separator
  }
  std::vector<double> connections;
  for (const auto &row : rows)
    connections.insert(connections.end(), row.begin(), row.end());
  return {nodes, connections};
}

void test_repeatability(const GridDef &g) {
  const auto first = construct(g, 4242);
  require(first == construct(g, 4242),
          g.shape + ": the same seed gives other nodes or connections");
  require(first.first != construct(g, 4243).first,
          g.shape + ": another seed gives the same nodes");
}

void test_validation(const GridDef &g) {
  const auto pop = populate(g.nodes, {}, 0);
  for (const auto &[name, params] :
       {std::pair<std::string, std::vector<space_t>>{"circular", {0.5}},
        {"annular", {0.2, 0.5}},
        {"spherical_shell", {0.5, 0.3}},
        {"spherical", {0.5, 0.5}}}) {
    MPStruct mps;
    fill(mps.mask_blueprint_name_, name);
    fill(mps.mask_blueprint_params_, params);
    expect_invalid(
        [&] {
          capi.compute_spatial_connections(
              pop, pop, mps,
              connection_parameters("pairwise_bernoulli", false));
        },
        g.shape + ": blueprint " + name);
  }
  MPStruct planar;
  fill(planar.mask_blueprint_name_, "spherical");
  fill(planar.mask_blueprint_params_, {0.5});
  fill(planar.mask_blueprint_offset_, {0.1, 0.1});
  expect_invalid(
      [&] {
        capi.compute_spatial_connections(
            pop, pop, planar,
            connection_parameters("pairwise_bernoulli", false));
      },
      g.shape + ": 2D blueprint offset");
}
} // namespace

int main(int argc, char **argv) {
  init_mpi(&argc, &argv);
  capi.set_rank(get_mpi_rank());
  capi.set_num_processes(get_num_mpi_processes());
  capi.set_num_threads(2);

  const std::vector<GridDef> grids{
      {"box", {1.}, {3, 3, 2}, 450, 8},
      {"triangular_prism", {1., 1.}, {6, 5, 2}, 600, 6},
      {"hexagonal_prism", {0.6, 1.}, {4, 6, 2}, 800, 12}};
  for (const auto &g : grids) {
    setup_grid(g, 4242);
    const auto hulls = grid_hulls(g);
    test_generation(g, hulls);
    test_insertion(g, hulls);
    test_sliced_views(g, hulls);
    test_connections(g, hulls);
    test_fixed_rules(g);
    test_validation(g);
  }
  test_repeatability(grids[0]);

  capi.reset();
  gc.free_gc();
  if (capi.get_rank() == 0)
    std::fprintf(stderr, "spatial_manager3d_test passed\n");
  finalize_mpi();
  return 0;
}
