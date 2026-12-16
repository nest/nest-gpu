/*
 *  node_test_scale_test.cpp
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

// The node tests of every 2D mask shape are independent of the length scale:
// at every mask size, a point on the boundary moved inward by a relative 1e-12
// is in, and one moved outward by a relative 1e-9 is out, through the one-node
// (source/target mask) and the pair (blueprint) forms. An absolute tolerance
// floor on the squared distances accepted the outer points of small circles,
// ellipses and annuli. Far from the origin, the corner nodes of parallelogram
// and triangular masks pass the bounding-disk prefilter, which the rounding of
// their displacements would otherwise push out of a disk through the corners.
// Blueprints applied far from the origin: once scaled to the positions
// (scale_mask_to_positions), parallelotope and simplex blueprints keep the
// lattice nodes on their faces 10^2 to 10^4 mask sizes from the origin, also
// as an edge-wrap copy moved by a period, reject the nodes one lattice step
// outside, and their tile filters keep small tiles around the face nodes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"
#include "tile.h"

using namespace sapi;

namespace {
constexpr double SCALES[] = {1e-7, 1e-5, 1e-3, 1e-1, 1., 1e3};
constexpr double INWARD = 1e-12;
constexpr double OUTWARD = 1e-9;

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "node_test_scale_test: %s\n", what.c_str());
    std::abort();
  }
}

std::string at(const char *what, const char *shape, const double scale,
               const bool centered) {
  char text[128];
  std::snprintf(text, sizeof text, "%s: %s mask, scale %g, anchor %s", what,
                shape, scale, centered ? "at the origin" : "off the origin");
  return text;
}

// Seen from the anchor, boundary * (1 - INWARD) is inside the boundary and
// boundary * (1 + OUTWARD) outside, through both node test forms; the mask
// holds the inside point for an outer boundary, the outside one for an inner
void check_boundary(const Mask<Coord2D> &mask, const Coord2D &boundary,
                    const bool boundary_is_outer, const char *shape,
                    const double scale) {
  const bool centered = mask.anchor_.x_ == 0 && mask.anchor_.y_ == 0;
  // Pair form: the source node a, the target node b = a + anchor + displacement
  const Coord2D source = construct_coord_2D(5 * scale, -7 * scale);
  for (const double step : {-INWARD, OUTWARD}) {
    const Coord2D point = boundary * (1 + step);
    const bool in = (step < 0) == boundary_is_outer;
    const char *what = in ? "point inside the boundary rejected"
                          : "point outside the boundary accepted";
    require(mask.coord_in_mask(mask.anchor_ + point).first == in,
            at(what, shape, scale, centered));
    require(mask.coord_in_mask(source, source + mask.anchor_ + point).first ==
                in,
            at(what, shape, scale, centered));
  }
}

void check_scale(const double s, const std::vector<space_t> &origin) {
  const auto circle =
      construct_mask<Coord2D>(MASK_SHAPE::CIRCULAR, origin, {s}, {});
  check_boundary(circle, construct_coord_2D(0.6 * s, 0.8 * s), true, "circular",
                 s);

  const auto ellipse =
      construct_mask<Coord2D>(MASK_SHAPE::ELLIPTICAL, origin, {2 * s, s}, {});
  for (const double t : {0.3, 1.1, 2.5})
    check_boundary(ellipse,
                   construct_coord_2D(2 * s * std::cos(t), s * std::sin(t)),
                   true, "elliptical", s);

  const auto annulus =
      construct_mask<Coord2D>(MASK_SHAPE::ANNULAR, origin, {0.5 * s, s}, {});
  check_boundary(annulus, construct_coord_2D(0.6 * s, 0.8 * s), true,
                 "annular (outer edge)", s);
  check_boundary(annulus, construct_coord_2D(0.3 * s, 0.4 * s), false,
                 "annular (inner edge)", s);

  // Half-edges e0, e1: the edge midpoint e0 seen from the center lies on the
  // boundary
  const auto parallelogram =
      construct_mask<Coord2D>(MASK_SHAPE::PARALLELOGRAM, origin,
                              {0.35 * s, -0.15 * s, 0.65 * s, 0.35 * s}, {});
  check_boundary(parallelogram, construct_coord_2D(0.35 * s, -0.15 * s), true,
                 "parallelogram", s);

  // Edge vectors u, v from the anchor vertex: (u + v) / 2 lies on the
  // opposite edge
  const auto triangle = construct_mask<Coord2D>(
      MASK_SHAPE::TRIANGULAR, origin, {s, 0.1 * s, 0.2 * s, 0.9 * s}, {});
  check_boundary(
      triangle,
      construct_coord_2D(0.5 * (s + 0.2 * s), 0.5 * (0.1 * s + 0.9 * s)), true,
      "triangular", s);
}

// Corners seen from the anchor: the parallelogram's are +- e0 +- e1 for its
// half-edges, the triangle's the anchor vertex and the edge vectors.
// Nodes on them are in the mask, with the anchor and the source node 1e5 mask
// sizes from the origin
void check_far_corners(const double s) {
  const std::vector<space_t> origin = {1e5 * s, -0.7e5 * s};
  const Coord2D source = construct_coord_2D(-0.4e5 * s, 0.9e5 * s);
  const Coord2D e0 = construct_coord_2D(0.35 * s, -0.15 * s);
  const Coord2D e1 = construct_coord_2D(0.65 * s, 0.35 * s);
  const auto parallelogram = construct_mask<Coord2D>(
      MASK_SHAPE::PARALLELOGRAM, origin, {e0.x_, e0.y_, e1.x_, e1.y_}, {});
  for (const Coord2D &corner : {e0 + e1, e1 - e0, (e0 + e1) * -1., e0 - e1}) {
    require(parallelogram.coord_in_mask(parallelogram.anchor_ + corner).first,
            at("corner node rejected", "parallelogram", s, false));
    require(parallelogram
                .coord_in_mask(source, source + parallelogram.anchor_ + corner)
                .first,
            at("corner node rejected", "parallelogram", s, false));
  }

  const Coord2D u = construct_coord_2D(s, 0.1 * s);
  const Coord2D v = construct_coord_2D(0.2 * s, 0.9 * s);
  const auto triangle = construct_mask<Coord2D>(MASK_SHAPE::TRIANGULAR, origin,
                                                {u.x_, u.y_, v.x_, v.y_}, {});
  for (const Coord2D &corner : {Coord2D(), u, v}) {
    require(triangle.coord_in_mask(triangle.anchor_ + corner).first,
            at("corner node rejected", "triangular", s, false));
    require(triangle.coord_in_mask(source, source + triangle.anchor_ + corner)
                .first,
            at("corner node rejected", "triangular", s, false));
  }
}

// Lattice of step 1/10 (positions are correctly rounded k/10, as user
// coordinates usually are), blueprint faces on lattice planes 2 steps from
// the anchor; the offsets of a candidate from the driver, in steps, decide
// the intended verdict exactly
constexpr long FACE_STEPS = 2;
constexpr double STEP = 0.1;

// Coordinate k / 10 of integer lattice indices
template <Coordinate CoordT>
CoordT lattice_point(const std::array<long, CoordT::D> &index) {
  std::vector<space_t> values;
  for (const long k : index)
    values.push_back(static_cast<double>(k) / 10.);
  auto it = values.cbegin();
  return CoordT::copy_from_vec(it);
}

// Intended verdict of the offset: in (on a face or inside) or out
bool lattice_offset_in(const MASK_SHAPE shape,
                       const std::array<long, 3> &offset, const dim_t dims) {
  long sum = 0, largest = 0;
  bool negative = false;
  for (dim_t i = 0; i < dims; ++i) {
    sum += offset[i];
    largest = std::max(largest, std::abs(offset[i]));
    negative = negative || offset[i] < 0;
  }
  if (shape == MASK_SHAPE::PARALLELOGRAM || shape == MASK_SHAPE::PARALLELEPIPED)
    return largest <= FACE_STEPS;
  return !negative && sum <= FACE_STEPS;
}

template <Coordinate CoordT>
void check_far_blueprint(const MASK_SHAPE shape, const char *name,
                         const std::vector<space_t> &params,
                         const double distance, const bool wrapped) {
  constexpr dim_t D = CoordT::D;
  Mask<CoordT> blueprint = construct_mask<CoordT>(shape, {}, params, {});
  const long base = std::lround(distance / STEP);
  // Image displacement of an edge-wrap copy: one period of 73 steps per
  // axis, as stored positions round it
  std::array<long, D> period_steps;
  period_steps.fill(wrapped ? 73 : 0);
  const CoordT period = lattice_point<CoordT>(period_steps);

  // Every position is within sqrt(D) (distance + 10) of the origin; twice
  // that, plus the period, as compute_spatial_connections bounds it
  const double position_bound = std::sqrt(double(D)) * (distance + 10.);
  scale_mask_to_positions(blueprint,
                          2 * position_bound + std::sqrt(vector_norm2(period)));
  // The copy that tests an image (shift_blueprints): a candidate one period
  // back stands for its image next to the driver, the blueprint moves back
  // by the period
  Mask<CoordT> tested = blueprint;
  tested.anchor_ = blueprint.anchor_ - period;
  tested.bounding_disk_.origin_ = blueprint.bounding_disk_.origin_ - period;

  const TILE_SHAPE tile_shape =
      D == 2 ? TILE_SHAPE::RECTANGLE : TILE_SHAPE::BOX;
  const std::vector<space_t> tile_angles(D == 2 ? 1 : 3, 0.);
  char text[160];
  for (long driver = 0; driver < 9; ++driver) {
    std::array<long, D> a_index;
    for (dim_t i = 0; i < D; ++i)
      a_index[i] = base + driver * (i + 1) - 4 * i;
    const CoordT a = lattice_point<CoordT>(a_index);
    const Tile<CoordT> a_tile(tile_shape, a, {1e-3}, tile_angles);

    std::array<long, 3> offset{};
    const long span = FACE_STEPS + 1;
    long count = 1;
    for (dim_t i = 0; i < D; ++i)
      count *= 2 * span + 1;
    for (long code = 0; code < count; ++code) {
      long rest = code;
      std::array<long, D> b_index;
      for (dim_t i = 0; i < D; ++i) {
        offset[i] = rest % (2 * span + 1) - span;
        rest /= 2 * span + 1;
        b_index[i] = a_index[i] + offset[i] - period_steps[i];
      }
      const CoordT b = lattice_point<CoordT>(b_index);
      const bool in = lattice_offset_in(shape, offset, D);
      std::snprintf(text, sizeof text,
                    "%s blueprint %g from the origin%s, offset (%ld, %ld, %ld)",
                    name, distance, wrapped ? ", wrapped" : "", offset[0],
                    offset[1], offset[2]);
      require(
          tested.coord_in_mask(a, b).first == in,
          std::string(in ? "face node rejected: " : "outside node accepted: ") +
              text);
      if (!in)
        continue;
      const Tile<CoordT> b_tile(tile_shape, b, {1e-3}, tile_angles);
      require(tested.overlap_with_tile_surface(a, b_tile),
              std::string("tile of a face node filtered out: ") + text);
      require(tested.tiles_within_mask_range(a_tile, b_tile),
              std::string("tile pair of a face node filtered out: ") + text);
    }
  }
}

void check_far_blueprints() {
  const double f = FACE_STEPS * STEP;
  for (const double distance : {20., 200., 2000.})
    for (const bool wrapped : {false, true}) {
      check_far_blueprint<Coord2D>(MASK_SHAPE::PARALLELOGRAM, "parallelogram",
                                   {f, 0, 0, f}, distance, wrapped);
      check_far_blueprint<Coord2D>(MASK_SHAPE::TRIANGULAR, "triangular",
                                   {f, 0, 0, f}, distance, wrapped);
      check_far_blueprint<Coord3D>(MASK_SHAPE::PARALLELEPIPED, "parallelepiped",
                                   {f, 0, 0, 0, f, 0, 0, 0, f}, distance,
                                   wrapped);
      check_far_blueprint<Coord3D>(MASK_SHAPE::TETRAHEDRAL, "tetrahedral",
                                   {f, 0, 0, 0, f, 0, 0, 0, f}, distance,
                                   wrapped);
    }
}

// Nodes on the exact vertices of the leaves of a tile far from the origin, each
// vertex rounded once: every leaf accepts the nodes on its own vertices. The
// exact vertices are the origin B (a double) plus the vertices of the same
// tile built at the coordinate origin, summed in long double; the stored
// vertices of the far tile are rounded with |B|, so its disk must cover them.
template <Coordinate CoordT>
void check_far_tile_vertices(const TILE_SHAPE shape,
                             const std::vector<space_t> &angles,
                             const char *name) {
  constexpr dim_t D = CoordT::D;
  const std::vector<space_t> zero(D, 0.);
  Tile<CoordT> reference(shape, CoordT::copy_from_vec(zero.begin()), {1.},
                         angles);
  reference.split(2, true);
  char text[160];
  for (const long double distance : {1e2L, 2e2L, 5e2L, 1e3L, 1e4L, 1e5L})
    for (const long double jitter : {1.0L, 1.3L, 1.77L})
      for (const long double sign : {1.0L, -1.0L}) {
        // Offsets keep the mantissas generic; the sign mixes the quadrants
        std::vector<space_t> origin(D);
        for (dim_t axis = 0; axis < D; ++axis)
          origin[axis] = static_cast<space_t>(distance * jitter *
                                                  (axis % 2 ? sign : 1.0L) +
                                              0.123456789L * (axis + 1));
        Tile<CoordT> far(shape, CoordT::copy_from_vec(origin.begin()), {1.},
                         angles);
        far.split(2, true);
        require(far.leaf_tiles_.size() == reference.leaf_tiles_.size(),
                "far tile splits differently from its reference");
        for (std::size_t leaf = 0; leaf < far.leaf_tiles_.size(); ++leaf)
          for (const CoordT &vertex : reference.leaf_tiles_[leaf]->vertices_) {
            std::vector<space_t> node(D);
            for (dim_t axis = 0; axis < D; ++axis)
              node[axis] = static_cast<space_t>(
                  static_cast<long double>(origin[axis]) +
                  static_cast<long double>(vertex.component(axis)));
            std::snprintf(text, sizeof text,
                          "%s leaf rejects a node on its exact vertex at "
                          "%Lg tile sizes",
                          name, distance * jitter);
            require(far.leaf_tiles_[leaf]->coord_in_tile(
                        CoordT::copy_from_vec(node.begin())),
                    text);
          }
      }
}

void check_far_tiles() {
  for (const space_t angle : {0., 17.}) {
    check_far_tile_vertices<Coord2D>(TILE_SHAPE::RECTANGLE, {angle},
                                     "rectangle");
    check_far_tile_vertices<Coord2D>(TILE_SHAPE::TRIANGLE, {angle}, "triangle");
    check_far_tile_vertices<Coord2D>(TILE_SHAPE::HEXAGON, {angle}, "hexagon");
  }
  for (const std::vector<space_t> &angles :
       {std::vector<space_t>{0., 0., 0.},
        std::vector<space_t>{17., 29., 41.}}) {
    check_far_tile_vertices<Coord3D>(TILE_SHAPE::BOX, angles, "box");
    check_far_tile_vertices<Coord3D>(TILE_SHAPE::TRIANGULAR_PRISM, angles,
                                     "triangular prism");
    check_far_tile_vertices<Coord3D>(TILE_SHAPE::HEXAGONAL_PRISM, angles,
                                     "hexagonal prism");
  }
}

} // namespace

int main() {
  for (const double s : SCALES) {
    check_scale(s, {});
    check_scale(s, {3 * s, -2 * s});
    check_far_corners(s);
  }
  check_far_blueprints();
  check_far_tiles();
  return 0;
}
