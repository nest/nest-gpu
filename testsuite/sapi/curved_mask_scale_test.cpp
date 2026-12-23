/*
 *  curved_mask_scale_test.cpp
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

// Curved masks (circle, sphere, annulus and spherical shell on both radii,
// ellipse and ellipsoid, plain, turned and thin) at the origin and 10 to 10^5
// sizes from it, and thin turned source ellipses and ellipsoids at axis ratios
// from 10^2 to 10^5. The points are exact boundary points moved by the mask's
// anchor (source masks, scaled as the manager scales them) or by a far driver
// and the blueprint's offset (blueprints, scaled to the positions, also as an
// edge-wrap copy moved by a period), each rounded once. A long-double verdict
// on the stored doubles decides which points are in the closed mask: each of
// them must pass the node test, and its tile (with the driver's tile, for
// blueprints) must pass the tile filters. A point the node test accepts outside
// the mask must lie within a few rounding units of the position scale from the
// boundary.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "mask.h"
#include "tile.h"

using namespace sapi;

namespace {

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "curved_mask_scale_test: %s\n", what.c_str());
    std::abort();
  }
}

using LD = long double;
template <dim_t D> using LV = std::array<LD, D>;

// Points closer to the boundary than this relative amount are not judged:
// the long-double verdict cannot separate them
constexpr LD UNDECIDED = 0x1p-56L;

template <Coordinate CoordT> LV<CoordT::D> to_long(const CoordT &coord) {
  if constexpr (CoordT::D == 2)
    return {coord.x_, coord.y_};
  else
    return {coord.x_, coord.y_, coord.z_};
}

template <Coordinate CoordT> CoordT rounded(const LV<CoordT::D> &v) {
  if constexpr (CoordT::D == 2)
    return construct_coord_2D(static_cast<space_t>(v[0]),
                              static_cast<space_t>(v[1]));
  else
    return construct_coord_3D(static_cast<space_t>(v[0]),
                              static_cast<space_t>(v[1]),
                              static_cast<space_t>(v[2]));
}

template <std::size_t D> LD norm(const std::array<LD, D> &v) {
  LD sum = 0;
  for (const LD component : v)
    sum += component * component;
  return sqrtl(sum);
}

// A curved mask as the user gives it: shape, parameters, and the exact
// geometry the long-double verdict uses
template <dim_t D> struct CurvedCase {
  const char *name;
  MASK_SHAPE shape;
  std::vector<space_t> params;
  LV<D> semi_axes;             // the outer radius for balls and shells
  LD inner_radius = 0;         // shells only
  std::array<LV<D>, D> rows{}; // axes frame = rows * displacement
};

// Rows of the rotation into the axes' frame: in 2D (c dx - s dy, s dx + c dy)
// for an angle in degrees, in 3D R = Rz(alpha) Ry(beta) Rx(gamma)
LV<2> row(const LD a, const LD b) { return {a, b}; }
std::array<LV<2>, 2> rotation_rows(const LD angle) {
  const LD rad = angle * std::numbers::pi_v<LD> / 180;
  return {row(cosl(rad), -sinl(rad)), row(sinl(rad), cosl(rad))};
}
std::array<LV<3>, 3> rotation_rows(const LD alpha, const LD beta,
                                   const LD gamma) {
  const LD rad = std::numbers::pi_v<LD> / 180;
  const LD ca = cosl(alpha * rad), sa = sinl(alpha * rad);
  const LD cb = cosl(beta * rad), sb = sinl(beta * rad);
  const LD cg = cosl(gamma * rad), sg = sinl(gamma * rad);
  return {LV<3>{ca * cb, ca * sb * sg - sa * cg, ca * sb * cg + sa * sg},
          LV<3>{sa * cb, sa * sb * sg + ca * cg, sa * sb * cg - ca * sg},
          LV<3>{-sb, cb * sg, cb * cg}};
}
template <dim_t D> std::array<LV<D>, D> identity_rows() {
  std::array<LV<D>, D> rows{};
  for (dim_t i = 0; i < D; ++i)
    rows[i][i] = 1;
  return rows;
}

template <std::size_t D>
std::array<LD, D> to_axes(const std::array<std::array<LD, D>, D> &rows,
                          const std::array<LD, D> &d) {
  std::array<LD, D> local{};
  for (std::size_t i = 0; i < D; ++i)
    for (std::size_t j = 0; j < D; ++j)
      local[i] += rows[i][j] * d[j];
  return local;
}
template <std::size_t D>
std::array<LD, D> from_axes(const std::array<std::array<LD, D>, D> &rows,
                            const std::array<LD, D> &local) {
  std::array<LD, D> d{};
  for (std::size_t i = 0; i < D; ++i)
    for (std::size_t j = 0; j < D; ++j)
      d[j] += rows[i][j] * local[i];
  return d;
}

// Quadratic form of the outer boundary (1 on it) and, for shells, the squared
// distance over the squared inner radius (1 on the hole's boundary)
template <dim_t D> LD outer_form(const CurvedCase<D> &c, const LV<D> &d) {
  const LV<D> local = to_axes(c.rows, d);
  LD form = 0;
  for (dim_t i = 0; i < D; ++i)
    form += local[i] * local[i] / (c.semi_axes[i] * c.semi_axes[i]);
  return form;
}
template <dim_t D> LD inner_form(const CurvedCase<D> &c, const LV<D> &d) {
  const LD distance = norm(d);
  return distance * distance / (c.inner_radius * c.inner_radius);
}

// Boundary directions: angles in 2D, a Fibonacci sphere in 3D
template <dim_t D> std::vector<LV<D>> directions(const int count) {
  std::vector<LV<D>> result;
  for (int k = 0; k < count; ++k) {
    const LD t = (k + 0.5L) / count;
    if constexpr (D == 2) {
      const LD angle = 2 * std::numbers::pi_v<LD> * t;
      result.push_back({cosl(angle), sinl(angle)});
    } else {
      const LD z = 1 - 2 * t;
      const LD angle = k * std::numbers::pi_v<LD> * (3 - sqrtl(5.L));
      const LD radial = sqrtl(1 - z * z);
      result.push_back({radial * cosl(angle), radial * sinl(angle), z});
    }
  }
  return result;
}

// Exact boundary displacements of the outer boundary and, for shells, of the
// hole; also a relative 1e-6 beyond each boundary, far outside every
// allowance, which the node test must reject
template <dim_t D> std::vector<LV<D>> boundary(const CurvedCase<D> &c) {
  std::vector<LV<D>> points;
  for (const LV<D> &direction : directions<D>(D == 2 ? 360 : 600))
    for (const LD beyond : {0.L, 1e-6L}) {
      LV<D> local;
      for (dim_t i = 0; i < D; ++i)
        local[i] = c.semi_axes[i] * (1 + beyond) * direction[i];
      points.push_back(from_axes(c.rows, local));
      if (0 < c.inner_radius) {
        LV<D> hole;
        for (dim_t i = 0; i < D; ++i)
          hole[i] = c.inner_radius * (1 - beyond) * direction[i];
        points.push_back(hole);
      }
    }
  return points;
}

struct Counts {
  long inside = 0;
  long outside_accepted = 0;
  long outside_rejected = 0;
};

// Judges one point: d is the exact displacement on the stored doubles,
// scale the position scale plus the anchor's norm
template <Coordinate CoordT>
void judge(const CurvedCase<CoordT::D> &c, const LV<CoordT::D> &d,
           const bool accepted, const LD scale, const std::string &where,
           Counts &counts, bool &check_filters) {
  constexpr dim_t D = CoordT::D;
  const LD outer = outer_form<D>(c, d);
  const LD inner = 0 < c.inner_radius ? inner_form<D>(c, d) : 2;
  check_filters = false;
  if (std::fabs(outer - 1) < UNDECIDED || std::fabs(inner - 1) < UNDECIDED)
    return;
  LD longest = 0, shortest = INFINITY;
  for (const LD axis : c.semi_axes) {
    longest = std::max(longest, axis);
    shortest = std::min(shortest, axis);
  }
  const bool inside = outer <= 1 && 1 <= inner;
  if (inside) {
    require(accepted, "node in the mask rejected: " + where);
    ++counts.inside;
    check_filters = true;
    return;
  }
  if (!accepted) {
    ++counts.outside_rejected;
    return;
  }
  // Accepted outside: within the allowance (the rounding of a product of the
  // size and the scale) and the node test's own tolerance, with room to spare
  const LD outer_bound =
      4 * EDGE_PRODUCT_REL_TOL * (longest + scale) / shortest +
      4 * SP_RELATIVE_TOLERANCE;
  require(outer - 1 <= outer_bound,
          "node far outside the outer boundary accepted: " + where);
  if (0 < c.inner_radius) {
    const LD inner_bound =
        4 * EDGE_PRODUCT_REL_TOL * (c.inner_radius + scale) / c.inner_radius;
    require(1 - inner <= inner_bound,
            "node far inside the hole accepted: " + where);
  }
  ++counts.outside_accepted;
}

// The stored rotation matches the rows of the verdict
template <Coordinate CoordT>
void check_rotation(const CurvedCase<CoordT::D> &c, const Mask<CoordT> &mask) {
  if (mask.helper_vectors_.size() < 2)
    return;
  for (dim_t i = 0; i < CoordT::D; ++i) {
    LV<CoordT::D> unit{};
    unit[i] = 1;
    const CoordT stored = inverse_rotate_displacement(rounded<CoordT>(unit),
                                                      ellipsoid_rotation(mask));
    const LV<CoordT::D> expected = to_axes(c.rows, unit);
    LV<CoordT::D> difference;
    const LV<CoordT::D> got = to_long(stored);
    for (dim_t j = 0; j < CoordT::D; ++j)
      difference[j] = got[j] - expected[j];
    require(norm(difference) < 1e-14L,
            std::string("rotation convention differs: ") + c.name);
  }
}

template <Coordinate CoordT> const Tile<CoordT> small_tile(const CoordT &at) {
  constexpr dim_t D = CoordT::D;
  return Tile<CoordT>(D == 2 ? TILE_SHAPE::RECTANGLE : TILE_SHAPE::BOX, at,
                      {1e-3}, std::vector<space_t>(D == 2 ? 1 : 3, 0.));
}

template <Coordinate CoordT> CoordT far_point(const double distance) {
  if constexpr (CoordT::D == 2)
    return construct_coord_2D(0.8 * distance, -0.6 * distance);
  else
    return construct_coord_3D(0.48 * distance, -0.6 * distance,
                              0.64 * distance);
}

// Source mask: the anchor far from the origin, one-node test
template <Coordinate CoordT>
void check_source(const CurvedCase<CoordT::D> &c, const double distance,
                  Counts &counts) {
  const CoordT origin = far_point<CoordT>(distance);
  const LV<CoordT::D> origin_long = to_long(origin);
  const std::vector<space_t> origin_values(origin_long.begin(),
                                           origin_long.end());
  Mask<CoordT> mask =
      construct_mask<CoordT>(c.shape, origin_values, c.params, {});
  check_rotation(c, mask);
  // As initialize_mask_parameters scales a source or target mask
  scale_mask_to_positions(mask, 0.);
  const LD scale = norm(to_long(mask.anchor_));
  const LV<CoordT::D> anchor = to_long(mask.anchor_);
  char where[160];
  for (const LV<CoordT::D> &w : boundary(c)) {
    LV<CoordT::D> exact;
    for (dim_t i = 0; i < CoordT::D; ++i)
      exact[i] = anchor[i] + w[i];
    const CoordT b = rounded<CoordT>(exact);
    LV<CoordT::D> d = to_long(b);
    for (dim_t i = 0; i < CoordT::D; ++i)
      d[i] -= anchor[i];
    std::snprintf(where, sizeof where, "%s source mask %g from the origin",
                  c.name, distance);
    bool filters = false;
    judge<CoordT>(c, d, mask.coord_in_mask(b).first, scale, where, counts,
                  filters);
    if (!filters)
      continue;
    const Tile<CoordT> tile = small_tile(b);
    require(mask.overlap_with_tile_surface(tile),
            std::string("tile of a node in the mask filtered out: ") + where);
    require(mask.tile_overlap(tile) != OVERLAP_LEVEL::NONE,
            std::string("tile of a node in the mask has no overlap: ") + where);
  }
}

// Blueprint: drivers far from the origin, the blueprint scaled to the
// positions, optionally tested as an edge-wrap copy one period back
template <Coordinate CoordT>
void check_blueprint(const CurvedCase<CoordT::D> &c, const double distance,
                     const bool wrapped, Counts &counts) {
  constexpr dim_t D = CoordT::D;
  const std::vector<space_t> offset =
      D == 2 ? std::vector<space_t>{0.05, -0.03}
             : std::vector<space_t>{0.05, -0.03, 0.02};
  Mask<CoordT> blueprint =
      construct_mask<CoordT>(c.shape, {}, c.params, offset);
  check_rotation(c, blueprint);
  LV<D> period_long{};
  if (wrapped)
    period_long.fill(7.3L);
  const CoordT period = rounded<CoordT>(period_long);
  const LV<D> period_stored = to_long(period);
  // Every position is within the driver's distance plus 10 of the origin;
  // twice that, plus the period, as compute_spatial_connections bounds it
  const LD position_scale = 2 * (distance + 10) + norm(period_stored);
  scale_mask_to_positions(blueprint, static_cast<space_t>(position_scale));
  Mask<CoordT> tested = blueprint;
  tested.anchor_ = blueprint.anchor_ - period;
  tested.bounding_disk_.origin_ = blueprint.bounding_disk_.origin_ - period;
  const LV<D> anchor = to_long(blueprint.anchor_);
  const LD scale = position_scale + norm(anchor);

  char where[160];
  for (int driver = 0; driver < 3; ++driver) {
    const CoordT a = far_point<CoordT>(distance * (1 + 0.37 * driver));
    const LV<D> a_long = to_long(a);
    const Tile<CoordT> a_tile = small_tile(a);
    for (const LV<D> &w : boundary(c)) {
      LV<D> exact;
      for (dim_t i = 0; i < D; ++i)
        exact[i] = a_long[i] + anchor[i] + w[i] - period_stored[i];
      const CoordT b = rounded<CoordT>(exact);
      // The image of b next to the driver, relative to the anchor: b - a
      // first, exact by Sterbenz's lemma, then the small terms, which long
      // double adds exactly
      const LV<D> b_long = to_long(b);
      LV<D> d;
      for (dim_t i = 0; i < D; ++i)
        d[i] = (b_long[i] - a_long[i]) + period_stored[i] - anchor[i];
      std::snprintf(where, sizeof where,
                    "%s blueprint %g from the origin%s, driver %d", c.name,
                    distance, wrapped ? ", wrapped" : "", driver);
      bool filters = false;
      judge<CoordT>(c, d, tested.coord_in_mask(a, b).first, scale, where,
                    counts, filters);
      if (!filters)
        continue;
      const Tile<CoordT> b_tile = small_tile(b);
      require(tested.overlap_with_tile_surface(a, b_tile),
              std::string("tile of a node in the mask filtered out: ") + where);
      require(tested.tiles_within_mask_range(a_tile, b_tile),
              std::string("tile pair of a node in the mask filtered out: ") +
                  where);
    }
  }
}

template <Coordinate CoordT> void check_case(const CurvedCase<CoordT::D> &c) {
  Counts counts;
  for (const double distance : {0., 3., 30., 300., 3000., 30000.}) {
    check_source<CoordT>(c, distance, counts);
    for (const bool wrapped : {false, true})
      check_blueprint<CoordT>(c, distance, wrapped, counts);
  }
  require(0 < counts.inside && 0 < counts.outside_accepted &&
              0 < counts.outside_rejected,
          std::string("a kind of node never judged: ") + c.name);
  std::fprintf(stderr,
               "curved_mask_scale_test: %-25s %6ld inside, %6ld accepted "
               "just outside, %6ld rejected outside\n",
               c.name, counts.inside, counts.outside_accepted,
               counts.outside_rejected);
}

// Thin turned source ellipses (2D) and ellipsoids (3D): the rotation into the
// axes' frame moves the quadratic form by about the axis ratio times the
// rounding, beyond the relative tolerance of the node test without the growth
// (measured: exact boundary points lost from ratios of about 3000 for
// ellipsoids and 10^4 for ellipses). Ratios 10^2 to 10^5, 6 per decade, at the
// origin and 3 and 300 from it.
template <Coordinate CoordT> void check_thin_sources() {
  constexpr dim_t D = CoordT::D;
  Counts counts;
  for (int step = 0; step <= 18; ++step) {
    const LD ratio = powl(10.L, 2 + step / 6.L);
    const double shortest = static_cast<double>(0.3L / ratio);
    char name[64];
    std::snprintf(name, sizeof name, "%s, axis ratio %.3Lg",
                  D == 2 ? "elliptical" : "ellipsoidal", ratio);
    CurvedCase<D> c;
    c.name = name;
    if constexpr (D == 2) {
      c.shape = MASK_SHAPE::ELLIPTICAL;
      c.params = {0.3, shortest, 37.};
      c.semi_axes = {LD(0.3), LD(shortest)};
      c.rows = rotation_rows(37.L);
    } else {
      c.shape = MASK_SHAPE::ELLIPSOIDAL;
      c.params = {0.3, 0.2, shortest, 30., -50., 70.};
      c.semi_axes = {LD(0.3), LD(0.2), LD(shortest)};
      c.rows = rotation_rows(30.L, -50.L, 70.L);
    }
    for (const double distance : {0., 3., 300.})
      check_source<CoordT>(c, distance, counts);
  }
  require(0 < counts.inside && 0 < counts.outside_rejected,
          "a kind of thin-mask node never judged");
  std::fprintf(stderr,
               "curved_mask_scale_test: thin %-20s %6ld inside, %6ld accepted "
               "just outside, %6ld rejected outside\n",
               D == 2 ? "ellipses" : "ellipsoids", counts.inside,
               counts.outside_accepted, counts.outside_rejected);
}

} // namespace

int main() {
  const std::vector<CurvedCase<2>> cases2{{"circular",
                                           MASK_SHAPE::CIRCULAR,
                                           {0.3},
                                           {LD(0.3), LD(0.3)},
                                           0,
                                           identity_rows<2>()},
                                          {"annular",
                                           MASK_SHAPE::ANNULAR,
                                           {0.15, 0.3},
                                           {LD(0.3), LD(0.3)},
                                           LD(0.15),
                                           identity_rows<2>()},
                                          {"elliptical",
                                           MASK_SHAPE::ELLIPTICAL,
                                           {0.3, 0.1},
                                           {LD(0.3), LD(0.1)},
                                           0,
                                           identity_rows<2>()},
                                          {"elliptical, turned",
                                           MASK_SHAPE::ELLIPTICAL,
                                           {0.3, 0.1, 37.},
                                           {LD(0.3), LD(0.1)},
                                           0,
                                           rotation_rows(37.L)},
                                          {"elliptical, thin turned",
                                           MASK_SHAPE::ELLIPTICAL,
                                           {0.3, 3e-5, 37.},
                                           {LD(0.3), LD(3e-5)},
                                           0,
                                           rotation_rows(37.L)}};
  for (const auto &c : cases2)
    check_case<Coord2D>(c);
  check_thin_sources<Coord2D>();

  const std::vector<CurvedCase<3>> cases3{{"spherical",
                                           MASK_SHAPE::SPHERICAL,
                                           {0.3},
                                           {LD(0.3), LD(0.3), LD(0.3)},
                                           0,
                                           identity_rows<3>()},
                                          {"spherical shell",
                                           MASK_SHAPE::SPHERICAL_SHELL,
                                           {0.15, 0.3},
                                           {LD(0.3), LD(0.3), LD(0.3)},
                                           LD(0.15),
                                           identity_rows<3>()},
                                          {"ellipsoidal",
                                           MASK_SHAPE::ELLIPSOIDAL,
                                           {0.3, 0.2, 0.1},
                                           {LD(0.3), LD(0.2), LD(0.1)},
                                           0,
                                           identity_rows<3>()},
                                          {"ellipsoidal, turned",
                                           MASK_SHAPE::ELLIPSOIDAL,
                                           {0.3, 0.2, 0.1, 30., -50., 70.},
                                           {LD(0.3), LD(0.2), LD(0.1)},
                                           0,
                                           rotation_rows(30.L, -50.L, 70.L)},
                                          {"ellipsoidal, thin turned",
                                           MASK_SHAPE::ELLIPSOIDAL,
                                           {0.3, 0.2, 3e-5, 30., -50., 70.},
                                           {LD(0.3), LD(0.2), LD(3e-5)},
                                           0,
                                           rotation_rows(30.L, -50.L, 70.L)}};
  for (const auto &c : cases3)
    check_case<Coord3D>(c);
  check_thin_sources<Coord3D>();
  return 0;
}
