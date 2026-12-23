/*
 *  hexagonal_prism_cells_test.cpp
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

// Tall hexagonal prisms (height 10 to 100 times the side), turned and far
// from the origin. An independent oracle (prism definition in long double)
// gives the exact vertices; the points are those vertices, points on the
// edges, the face centers and the center, rounded once. Tile::coord_in_tile
// must accept every point. The three cells of the prism share the height
// edge and the tolerances; a determinant shared with them as well would move
// the top and bottom faces of two cells by about height / side times the
// vertex rounding and reject points of those faces.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "coordinate_geometry.h"
#include "tile.h"

using namespace sapi;

namespace {

// Prints what failed and aborts; independent of NDEBUG
void require(const bool condition, const std::string &what) {
  if (!condition) {
    std::fprintf(stderr, "hexagonal_prism_cells_test: %s\n", what.c_str());
    std::abort();
  }
}

using LD = long double;
using V = std::array<LD, 3>;
using Mat = std::array<V, 3>;

V operator+(const V &a, const V &b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
V operator-(const V &a, const V &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
V operator*(const V &a, const LD factor) {
  return {a[0] * factor, a[1] * factor, a[2] * factor};
}
LD norm(const V &a) { return sqrtl(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// Rows of R = Rz(alpha) Ry(beta) Rx(gamma), angles in degrees, the tile's
// rotation; a direction d of the unrotated prism is turned to R^T d
Mat rotation_rows(const LD alpha, const LD beta, const LD gamma) {
  const LD rad = std::numbers::pi_v<LD> / 180;
  const LD ca = cosl(alpha * rad), sa = sinl(alpha * rad);
  const LD cb = cosl(beta * rad), sb = sinl(beta * rad);
  const LD cg = cosl(gamma * rad), sg = sinl(gamma * rad);
  const Mat rz{V{ca, -sa, 0}, V{sa, ca, 0}, V{0, 0, 1}};
  const Mat ry{V{cb, 0, sb}, V{0, 1, 0}, V{-sb, 0, cb}};
  const Mat rx{V{1, 0, 0}, V{0, cg, -sg}, V{0, sg, cg}};
  const auto product = [](const Mat &left, const Mat &right) {
    Mat result{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        result[i][j] = left[i][0] * right[0][j] + left[i][1] * right[1][j] +
                       left[i][2] * right[2][j];
    return result;
  };
  return product(product(rz, ry), rx);
}

V turn(const Mat &rows, const V &d) {
  return rows[0] * d[0] + rows[1] * d[1] + rows[2] * d[2];
}

Coord3D rounded(const V &v) {
  return construct_coord_3D(static_cast<space_t>(v[0]),
                            static_cast<space_t>(v[1]),
                            static_cast<space_t>(v[2]));
}

// The 12 exact vertices, bottom hexagon first
std::vector<V> exact_vertices(const V &center, const Mat &rows,
                              const LD side_length, const LD height_length) {
  std::vector<V> vertices;
  for (const LD z : {-height_length / 2, height_length / 2})
    for (int k = 0; k < 6; ++k) {
      const LD angle = k * std::numbers::pi_v<LD> / 3;
      vertices.push_back(center + turn(rows, V{side_length * cosl(angle),
                                               side_length * sinl(angle), z}));
    }
  return vertices;
}

// Vertices, points at 1/4 to 3/4 of the 18 edges, the 8 face centers and the
// center, each rounded once
std::vector<Coord3D> boundary_points(const V &center,
                                     const std::vector<V> &exact) {
  std::vector<Coord3D> points{rounded(center)};
  const auto add_edge = [&](const V &from, const V &to) {
    for (const LD t : {0.L, 0.25L, 1.L / 3, 0.5L, 2.L / 3, 0.75L})
      points.push_back(rounded(from + (to - from) * t));
  };
  for (int k = 0; k < 6; ++k) {
    const int next = (k + 1) % 6;
    add_edge(exact[k], exact[next]);
    add_edge(exact[6 + k], exact[6 + next]);
    add_edge(exact[k], exact[6 + k]);
    points.push_back(rounded(
        (exact[k] + exact[next] + exact[6 + k] + exact[6 + next]) * 0.25L));
  }
  for (const int base : {0, 6}) {
    V face_center{0, 0, 0};
    for (int k = 0; k < 6; ++k)
      face_center = face_center + exact[base + k];
    points.push_back(rounded(face_center * (1.L / 6)));
  }
  return points;
}

void test_tall_far_prisms() {
  constexpr int PRISMS = 40000;
  constexpr LD U = 0x1p-53L;
  std::mt19937_64 rng(20261222);
  std::uniform_real_distribution<double> unit(0., 1.);
  long checked = 0;
  for (int prism = 0; prism < PRISMS; ++prism) {
    const double center_norm = std::pow(10., 3 + 3 * unit(rng));
    const V direction{unit(rng) - 0.5, unit(rng) - 0.5, unit(rng) - 0.5};
    const double side_length = std::pow(10., -6 * unit(rng));
    const double height_length = side_length * std::pow(10., 1 + unit(rng));
    std::vector<space_t> angles(3);
    for (space_t &angle : angles)
      angle = prism % 2 ? 360 * unit(rng) : std::floor(360 * unit(rng));
    const Coord3D center = rounded(direction * (center_norm / norm(direction)));
    const Tile<Coord3D> tile(TILE_SHAPE::HEXAGONAL_PRISM, center,
                             {side_length, height_length}, angles);
    const V exact_center{center.x_, center.y_, center.z_};
    const std::vector<V> exact = exact_vertices(
        exact_center, rotation_rows(angles[0], angles[1], angles[2]),
        side_length, height_length);

    // The oracle describes the tile: each stored vertex is a rounding of an
    // exact one (measured within 4.1 u of the scale)
    const LD scale = center_norm + side_length + height_length;
    for (const Coord3D &vertex : tile.vertices_) {
      LD nearest = INFINITY;
      for (const V &exact_vertex : exact)
        nearest = std::min(
            nearest, norm(V{vertex.x_, vertex.y_, vertex.z_} - exact_vertex));
      require(nearest <= 16 * U * scale,
              "stored vertex far from the oracle in prism " +
                  std::to_string(prism));
    }

    for (const Coord3D &point : boundary_points(exact_center, exact)) {
      if (!tile.coord_in_tile(point))
        require(false, "boundary point rejected in prism " +
                           std::to_string(prism) + " (side " +
                           std::to_string(side_length) + ", height " +
                           std::to_string(height_length) + ")");
      ++checked;
    }
  }
  require(0 < checked, "no point checked");
  std::fprintf(stderr, "hexagonal_prism_cells_test: %ld points in %d prisms\n",
               checked, PRISMS);
}

} // namespace

int main() {
  test_tall_far_prisms();
  return 0;
}
