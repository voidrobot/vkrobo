// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/sphere_fit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vkrobo {

namespace {

constexpr double kGeometryEps = 1.0e-12;
constexpr double kBarycentricEps = 1.0e-10;
constexpr std::size_t kMaxGridPoints = 50000000u;

struct Vec3d {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

Vec3d operator+(const Vec3d& a, const Vec3d& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3d operator-(const Vec3d& a, const Vec3d& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3d operator*(double s, const Vec3d& a) { return {s * a.x, s * a.y, s * a.z}; }

double dot(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3d cross(const Vec3d& a, const Vec3d& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

double norm_sq(const Vec3d& a) { return dot(a, a); }

struct Tri {
  Vec3d a;
  Vec3d b;
  Vec3d c;
};

// Exact Voronoi-region point-to-triangle squared distance (matches sphere_fit.cpp:109-163).
double point_triangle_squared_distance(const Vec3d& p, const Tri& tri) {
  const Vec3d ab = tri.b - tri.a;
  const Vec3d ac = tri.c - tri.a;
  const Vec3d ap = p - tri.a;
  const double d1 = dot(ab, ap);
  const double d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) return norm_sq(ap);

  const Vec3d bp = p - tri.b;
  const double d3 = dot(ab, bp);
  const double d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) return norm_sq(bp);

  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double v = d1 / (d1 - d3);
    return norm_sq(p - (tri.a + v * ab));
  }

  const Vec3d cp = p - tri.c;
  const double d5 = dot(ab, cp);
  const double d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) return norm_sq(cp);

  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double w = d2 / (d2 - d6);
    return norm_sq(p - (tri.a + w * ac));
  }

  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return norm_sq(p - (tri.b + w * (tri.c - tri.b)));
  }

  const double denom = 1.0 / (va + vb + vc);
  const double v = vb * denom;
  const double w = vc * denom;
  return norm_sq(p - (tri.a + v * ab + w * ac));
}

// Möller-Trumbore ray-triangle intersection with fixed non-axis-aligned ray.
bool is_inside_mesh(const Vec3d& origin, const std::vector<Tri>& tris) {
  const Vec3d dir{1.0, 0.3713906763541037, 0.1298734321456901};
  std::vector<double> hits;
  hits.reserve(16u);

  for (const auto& tri : tris) {
    const Vec3d e1 = tri.b - tri.a;
    const Vec3d e2 = tri.c - tri.a;
    const Vec3d pvec = cross(dir, e2);
    const double det = dot(e1, pvec);
    if (std::abs(det) <= kGeometryEps) continue;
    const double inv_det = 1.0 / det;
    const Vec3d tvec = origin - tri.a;
    const double u = dot(tvec, pvec) * inv_det;
    if (u < -kBarycentricEps || u > 1.0 + kBarycentricEps) continue;
    const Vec3d qvec = cross(tvec, e1);
    const double v = dot(dir, qvec) * inv_det;
    if (v < -kBarycentricEps || u + v > 1.0 + kBarycentricEps) continue;
    const double t = dot(e2, qvec) * inv_det;
    if (t > kGeometryEps) {
      hits.push_back(t);
    }
  }

  if (hits.empty()) return false;
  std::sort(hits.begin(), hits.end());
  std::size_t unique_hits = 1u;
  double prev = hits[0];
  for (std::size_t i = 1; i < hits.size(); ++i) {
    const double tol = 1.0e-9 * std::max(1.0, std::abs(hits[i]));
    if (hits[i] - prev > tol) {
      ++unique_hits;
      prev = hits[i];
    }
  }
  return (unique_hits % 2u) == 1u;
}

double mesh_clearance(const Vec3d& p, const std::vector<Tri>& tris) {
  double best_sq = std::numeric_limits<double>::infinity();
  for (const auto& tri : tris) {
    const double d2 = point_triangle_squared_distance(p, tri);
    if (d2 < best_sq) best_sq = d2;
  }
  return std::sqrt(std::max(0.0, best_sq));
}

std::uint64_t make_edge_key(std::int32_t a, std::int32_t b) {
  const std::uint32_t lo = static_cast<std::uint32_t>(std::min(a, b));
  const std::uint32_t hi = static_cast<std::uint32_t>(std::max(a, b));
  return (static_cast<std::uint64_t>(lo) << 32u) | static_cast<std::uint64_t>(hi);
}

}  // namespace

SphereFitResult fit_spheres_to_mesh(const Mesh& mesh, const SphereFitConfig& config) {
  if (config.num_spheres <= 0) {
    throw std::invalid_argument("fit_spheres_to_mesh: num_spheres must be > 0");
  }
  if (!std::isfinite(config.minimum_radius) || config.minimum_radius < 0.0f) {
    throw std::invalid_argument("fit_spheres_to_mesh: minimum_radius must be finite >= 0");
  }
  if (mesh.vertices.size() < 4u || mesh.triangles.size() < 4u) {
    throw std::invalid_argument("fit_spheres_to_mesh: mesh must have at least 4 vertices and 4 triangles");
  }

  std::vector<Vec3d> verts(mesh.vertices.size());
  Vec3d lower{
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity()};
  Vec3d upper{
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};

  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    const auto& v = mesh.vertices[i];
    if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
      throw std::invalid_argument("fit_spheres_to_mesh: non-finite mesh vertex");
    }
    verts[i] = {static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])};
    lower.x = std::min(lower.x, verts[i].x);
    lower.y = std::min(lower.y, verts[i].y);
    lower.z = std::min(lower.z, verts[i].z);
    upper.x = std::max(upper.x, verts[i].x);
    upper.y = std::max(upper.y, verts[i].y);
    upper.z = std::max(upper.z, verts[i].z);
  }

  const std::int32_t nv = static_cast<std::int32_t>(verts.size());
  std::vector<Tri> tris;
  tris.reserve(mesh.triangles.size());
  std::unordered_map<std::uint64_t, std::int32_t> edge_counts;
  edge_counts.reserve(mesh.triangles.size() * 2u);

  for (const auto& t : mesh.triangles) {
    if (t[0] < 0 || t[0] >= nv || t[1] < 0 || t[1] >= nv || t[2] < 0 || t[2] >= nv) {
      throw std::invalid_argument("fit_spheres_to_mesh: triangle vertex index out of bounds");
    }
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
      throw std::invalid_argument("fit_spheres_to_mesh: degenerate triangle with duplicate vertices");
    }
    const Tri tri{
        verts[static_cast<std::size_t>(t[0])],
        verts[static_cast<std::size_t>(t[1])],
        verts[static_cast<std::size_t>(t[2])]};
    const Vec3d e1 = tri.b - tri.a;
    const Vec3d e2 = tri.c - tri.a;
    if (norm_sq(cross(e1, e2)) <= kGeometryEps) {
      throw std::invalid_argument("fit_spheres_to_mesh: zero-area triangle");
    }
    tris.push_back(tri);
    ++edge_counts[make_edge_key(t[0], t[1])];
    ++edge_counts[make_edge_key(t[1], t[2])];
    ++edge_counts[make_edge_key(t[2], t[0])];
  }

  for (const auto& kv : edge_counts) {
    if (kv.second != 2) {
      throw std::invalid_argument("fit_spheres_to_mesh: mesh is not watertight");
    }
  }

  const Vec3d ext = upper - lower;
  const double volume = ext.x * ext.y * ext.z;
  if (!(volume > 0.0) || !std::isfinite(volume)) {
    throw std::invalid_argument("fit_spheres_to_mesh: degenerate bounding box volume");
  }

  const double pitch = std::cbrt(volume / static_cast<double>(config.num_spheres));
  if (!(pitch > 0.0) || !std::isfinite(pitch)) {
    throw std::invalid_argument("fit_spheres_to_mesh: invalid voxel pitch");
  }

  const auto axis_count = [&](double e) -> std::size_t {
    const double raw = std::ceil(e / pitch - kGeometryEps);
    if (!std::isfinite(raw) || raw > static_cast<double>(kMaxGridPoints)) {
      throw std::invalid_argument("fit_spheres_to_mesh: grid dimension overflow");
    }
    return static_cast<std::size_t>(std::max(1.0, raw));
  };

  const std::size_t nx = axis_count(ext.x);
  const std::size_t ny = axis_count(ext.y);
  const std::size_t nz = axis_count(ext.z);
  if (nx > kMaxGridPoints / ny || (nx * ny) > kMaxGridPoints / nz) {
    throw std::invalid_argument("fit_spheres_to_mesh: grid points exceed maximum limit");
  }

  const double dx = ext.x / static_cast<double>(nx);
  const double dy = ext.y / static_cast<double>(ny);
  const double dz = ext.z / static_cast<double>(nz);

  SphereFitResult result;
  result.voxel_pitch = static_cast<float>(pitch);

  for (std::size_t ix = 0; ix < nx; ++ix) {
    const double cx = lower.x + (static_cast<double>(ix) + 0.5) * dx;
    for (std::size_t iy = 0; iy < ny; ++iy) {
      const double cy = lower.y + (static_cast<double>(iy) + 0.5) * dy;
      for (std::size_t iz = 0; iz < nz; ++iz) {
        const double cz = lower.z + (static_cast<double>(iz) + 0.5) * dz;
        const Vec3d p{cx, cy, cz};
        if (!is_inside_mesh(p, tris)) continue;
        const float clearance = static_cast<float>(mesh_clearance(p, tris));
        if (clearance > config.minimum_radius) {
          result.spheres.push_back(
              CollisionSphere{{static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)},
                              clearance});
        }
      }
    }
  }

  result.candidate_count = static_cast<std::int32_t>(result.spheres.size());
  if (result.spheres.empty()) {
    throw std::runtime_error("fit_spheres_to_mesh: no interior spheres satisfy minimum_radius");
  }

  std::sort(
      result.spheres.begin(),
      result.spheres.end(),
      [](const CollisionSphere& a, const CollisionSphere& b) {
        if (a.radius != b.radius) return a.radius > b.radius;
        if (a.center[0] != b.center[0]) return a.center[0] < b.center[0];
        if (a.center[1] != b.center[1]) return a.center[1] < b.center[1];
        return a.center[2] < b.center[2];
      });

  if (result.spheres.size() > static_cast<std::size_t>(config.num_spheres)) {
    result.spheres.resize(static_cast<std::size_t>(config.num_spheres));
  }
  return result;
}

}  // namespace vkrobo
