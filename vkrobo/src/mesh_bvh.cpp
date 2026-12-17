// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/mesh_bvh.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace vkrobo {
namespace {

constexpr int kBvhLeafSize = 4;  // Matches WARP_BVH_LEAF_SIZE = 4
constexpr int kSahBins = 12;
constexpr int kMaxBvhStack = 64;
constexpr float kEps = 1.0e-8f;
constexpr float kNormalEps = 1.0e-12f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 operator*(const Vec3& a, float s) noexcept {
  return {a.x * s, a.y * s, a.z * s};
}
inline float dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}
inline float len_sq(const Vec3& v) noexcept { return dot(v, v); }
inline float length(const Vec3& v) noexcept { return std::sqrt(len_sq(v)); }

inline Vec3 normalize_safe(const Vec3& v, const Vec3& fallback = {0.0f, 0.0f, 1.0f}) noexcept {
  const float l2 = len_sq(v);
  if (l2 <= kNormalEps) {
    return fallback;
  }
  const float inv = 1.0f / std::sqrt(l2);
  return {v.x * inv, v.y * inv, v.z * inv};
}

inline float interior_angle(const Vec3& e1, const Vec3& e2) noexcept {
  const float l1 = length(e1);
  const float l2 = length(e2);
  if (l1 <= kEps || l2 <= kEps) {
    return 0.0f;
  }
  const float c = std::clamp(dot(e1, e2) / (l1 * l2), -1.0f, 1.0f);
  return std::acos(c);
}

struct Aabb {
  Vec3 lo = {
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
  };
  Vec3 hi = {
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };

  void expand(const Vec3& p) noexcept {
    lo.x = std::min(lo.x, p.x);
    lo.y = std::min(lo.y, p.y);
    lo.z = std::min(lo.z, p.z);
    hi.x = std::max(hi.x, p.x);
    hi.y = std::max(hi.y, p.y);
    hi.z = std::max(hi.z, p.z);
  }

  void expand(const Aabb& o) noexcept {
    expand(o.lo);
    expand(o.hi);
  }

  float surface_area() const noexcept {
    const float dx = std::max(0.0f, hi.x - lo.x);
    const float dy = std::max(0.0f, hi.y - lo.y);
    const float dz = std::max(0.0f, hi.z - lo.z);
    return 2.0f * (dx * dy + dy * dz + dz * dx);
  }
};

struct QuantKey {
  std::int64_t x = 0;
  std::int64_t y = 0;
  std::int64_t z = 0;
  bool operator==(const QuantKey& o) const noexcept {
    return x == o.x && y == o.y && z == o.z;
  }
};

struct QuantKeyHash {
  std::size_t operator()(const QuantKey& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(k.x) * 73856093ULL;
    h ^= static_cast<std::size_t>(k.y) * 19349663ULL;
    h ^= static_cast<std::size_t>(k.z) * 83492791ULL;
    return h;
  }
};

struct EdgeKey {
  std::uint32_t a = 0;
  std::uint32_t b = 0;
  bool operator==(const EdgeKey& o) const noexcept { return a == o.a && b == o.b; }
};

struct EdgeKeyHash {
  std::size_t operator()(const EdgeKey& k) const noexcept {
    return (static_cast<std::size_t>(k.a) << 32u) ^ static_cast<std::size_t>(k.b);
  }
};

inline EdgeKey make_undirected_edge(std::uint32_t u, std::uint32_t v) noexcept {
  return (u < v) ? EdgeKey{u, v} : EdgeKey{v, u};
}

// Ericson, Real-Time Collision Detection §5.1.5: exact closest point on triangle (a, b, c).
// Returns feature ID: 0=face, 1=v0(a), 2=v1(b), 3=v2(c), 4=e01(ab), 5=e12(bc), 6=e20(ca).
inline Vec3 closest_point_on_triangle(
    const Vec3& p,
    const Vec3& a,
    const Vec3& b,
    const Vec3& c,
    int& feature_out) noexcept {
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    feature_out = 1;
    return a;
  }

  const Vec3 bp = p - b;
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    feature_out = 2;
    return b;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float denom = d1 - d3;
    const float v = (denom > 0.0f) ? (d1 / denom) : 0.0f;
    feature_out = 4;
    return a + ab * v;
  }

  const Vec3 cp = p - c;
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    feature_out = 3;
    return c;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float denom = d2 - d6;
    const float w = (denom > 0.0f) ? (d2 / denom) : 0.0f;
    feature_out = 6;
    return a + ac * w;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float denom = (d4 - d3) + (d5 - d6);
    const float w = (denom > 0.0f) ? ((d4 - d3) / denom) : 0.0f;
    feature_out = 5;
    return b + (c - b) * w;
  }

  const float denom = va + vb + vc;
  if (std::fabs(denom) <= 1.0e-20f) {
    feature_out = 1;
    return a;
  }
  const float inv_denom = 1.0f / denom;
  const float v = vb * inv_denom;
  const float w = vc * inv_denom;
  feature_out = 0;
  return a + ab * v + ac * w;
}

inline float point_aabb_dist_sq(const Vec3& p, const BvhNode& n) noexcept {
  float dx = 0.0f;
  if (p.x < n.min_x) dx = n.min_x - p.x;
  else if (p.x > n.max_x) dx = p.x - n.max_x;
  float dy = 0.0f;
  if (p.y < n.min_y) dy = n.min_y - p.y;
  else if (p.y > n.max_y) dy = p.y - n.max_y;
  float dz = 0.0f;
  if (p.z < n.min_z) dz = n.min_z - p.z;
  else if (p.z > n.max_z) dz = p.z - n.max_z;
  return dx * dx + dy * dy + dz * dz;
}

inline Vec3 fetch_feature_normal(const MeshTriNormals& tn, int feature) noexcept {
  const float* src = tn.n_face;
  switch (feature) {
    case 1: src = tn.n_v0; break;
    case 2: src = tn.n_v1; break;
    case 3: src = tn.n_v2; break;
    case 4: src = tn.n_e01; break;
    case 5: src = tn.n_e12; break;
    case 6: src = tn.n_e20; break;
    default: src = tn.n_face; break;
  }
  return {src[0], src[1], src[2]};
}

}  // namespace

bool MeshBvh::build(
    const std::vector<float>& vertices,
    const std::vector<std::int32_t>& triangles,
    std::string& error_out) {
  nodes_.clear();
  triangles_.clear();
  tri_normals_.clear();
  bounds_min_ = {0.0f, 0.0f, 0.0f};
  bounds_max_ = {0.0f, 0.0f, 0.0f};

  if (vertices.empty() || (vertices.size() % 3u) != 0u) {
    error_out = "MeshBvh::build: vertices must be non-empty and divisible by 3.";
    return false;
  }
  if (triangles.empty() || (triangles.size() % 3u) != 0u) {
    error_out = "MeshBvh::build: triangles must be non-empty and divisible by 3.";
    return false;
  }
  const std::size_t num_verts = vertices.size() / 3u;
  const std::size_t num_tris = triangles.size() / 3u;
  for (float v : vertices) {
    if (!std::isfinite(v)) {
      error_out = "MeshBvh::build: non-finite vertex coordinate.";
      return false;
    }
  }
  for (std::int32_t idx : triangles) {
    if (idx < 0 || static_cast<std::size_t>(idx) >= num_verts) {
      error_out = "MeshBvh::build: triangle vertex index out of range.";
      return false;
    }
  }

  // 1. Spatial vertex welding (1e-6 quantization) so unindexed STL/OBJ meshes
  //    still produce exact angle-weighted vertex and edge pseudo-normals.
  constexpr double kWeldScale = 1.0e6;
  std::unordered_map<QuantKey, std::uint32_t, QuantKeyHash> weld_map;
  weld_map.reserve(num_verts);
  std::vector<std::uint32_t> welded_vert_id(num_verts, 0u);
  std::uint32_t num_welded = 0u;
  for (std::size_t i = 0; i < num_verts; ++i) {
    const QuantKey key{
        static_cast<std::int64_t>(std::llround(static_cast<double>(vertices[i * 3u + 0u]) * kWeldScale)),
        static_cast<std::int64_t>(std::llround(static_cast<double>(vertices[i * 3u + 1u]) * kWeldScale)),
        static_cast<std::int64_t>(std::llround(static_cast<double>(vertices[i * 3u + 2u]) * kWeldScale)),
    };
    auto it = weld_map.find(key);
    if (it == weld_map.end()) {
      welded_vert_id[i] = num_welded;
      weld_map.emplace(key, num_welded);
      ++num_welded;
    } else {
      welded_vert_id[i] = it->second;
    }
  }

  // 2. Accumulate face normals, angle-weighted vertex pseudo-normals, and edge pseudo-normals.
  std::vector<Vec3> face_normals(num_tris);
  std::vector<Vec3> vert_pseudo(num_welded, Vec3{0.0f, 0.0f, 0.0f});
  std::unordered_map<EdgeKey, Vec3, EdgeKeyHash> edge_pseudo;
  edge_pseudo.reserve(num_tris * 2u);

  std::vector<MeshTriangle> src_tris(num_tris);
  std::vector<Aabb> tri_aabbs(num_tris);
  std::vector<Vec3> tri_centroids(num_tris);
  Aabb total_aabb;

  for (std::size_t t = 0; t < num_tris; ++t) {
    const std::size_t i0 = static_cast<std::size_t>(triangles[t * 3u + 0u]);
    const std::size_t i1 = static_cast<std::size_t>(triangles[t * 3u + 1u]);
    const std::size_t i2 = static_cast<std::size_t>(triangles[t * 3u + 2u]);
    const Vec3 v0{vertices[i0 * 3u + 0u], vertices[i0 * 3u + 1u], vertices[i0 * 3u + 2u]};
    const Vec3 v1{vertices[i1 * 3u + 0u], vertices[i1 * 3u + 1u], vertices[i1 * 3u + 2u]};
    const Vec3 v2{vertices[i2 * 3u + 0u], vertices[i2 * 3u + 1u], vertices[i2 * 3u + 2u]};

    src_tris[t].v0_x = v0.x; src_tris[t].v0_y = v0.y; src_tris[t].v0_z = v0.z;
    src_tris[t].v1_x = v1.x; src_tris[t].v1_y = v1.y; src_tris[t].v1_z = v1.z;
    src_tris[t].v2_x = v2.x; src_tris[t].v2_y = v2.y; src_tris[t].v2_z = v2.z;

    Aabb box;
    box.expand(v0);
    box.expand(v1);
    box.expand(v2);
    tri_aabbs[t] = box;
    tri_centroids[t] = {(v0.x + v1.x + v2.x) / 3.0f,
                        (v0.y + v1.y + v2.y) / 3.0f,
                        (v0.z + v1.z + v2.z) / 3.0f};
    total_aabb.expand(box);

    const Vec3 cr = cross(v1 - v0, v2 - v0);
    const Vec3 nf = normalize_safe(cr, {0.0f, 0.0f, 1.0f});
    face_normals[t] = nf;

    if (len_sq(cr) > kNormalEps) {
      const float a0 = interior_angle(v1 - v0, v2 - v0);
      const float a1 = interior_angle(v2 - v1, v0 - v1);
      const float a2 = interior_angle(v0 - v2, v1 - v2);
      const std::uint32_t w0 = welded_vert_id[i0];
      const std::uint32_t w1 = welded_vert_id[i1];
      const std::uint32_t w2 = welded_vert_id[i2];
      vert_pseudo[w0] = vert_pseudo[w0] + nf * a0;
      vert_pseudo[w1] = vert_pseudo[w1] + nf * a1;
      vert_pseudo[w2] = vert_pseudo[w2] + nf * a2;

      auto add_edge = [&](std::uint32_t u, std::uint32_t v) {
        const EdgeKey ek = make_undirected_edge(u, v);
        auto it = edge_pseudo.find(ek);
        if (it == edge_pseudo.end()) {
          edge_pseudo.emplace(ek, nf);
        } else {
          it->second = it->second + nf;
        }
      };
      add_edge(w0, w1);
      add_edge(w1, w2);
      add_edge(w2, w0);
    }
  }

  std::vector<MeshTriNormals> src_normals(num_tris);
  for (std::size_t t = 0; t < num_tris; ++t) {
    const std::size_t i0 = static_cast<std::size_t>(triangles[t * 3u + 0u]);
    const std::size_t i1 = static_cast<std::size_t>(triangles[t * 3u + 1u]);
    const std::size_t i2 = static_cast<std::size_t>(triangles[t * 3u + 2u]);
    const std::uint32_t w0 = welded_vert_id[i0];
    const std::uint32_t w1 = welded_vert_id[i1];
    const std::uint32_t w2 = welded_vert_id[i2];
    const Vec3 nf = face_normals[t];
    const Vec3 nv0 = normalize_safe(vert_pseudo[w0], nf);
    const Vec3 nv1 = normalize_safe(vert_pseudo[w1], nf);
    const Vec3 nv2 = normalize_safe(vert_pseudo[w2], nf);
    auto get_edge = [&](std::uint32_t u, std::uint32_t v) -> Vec3 {
      auto it = edge_pseudo.find(make_undirected_edge(u, v));
      return (it != edge_pseudo.end()) ? normalize_safe(it->second, nf) : nf;
    };
    const Vec3 ne01 = get_edge(w0, w1);
    const Vec3 ne12 = get_edge(w1, w2);
    const Vec3 ne20 = get_edge(w2, w0);

    auto store = [](float dst[4], const Vec3& v) {
      dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = 0.0f;
    };
    store(src_normals[t].n_face, nf);
    store(src_normals[t].n_v0, nv0);
    store(src_normals[t].n_v1, nv1);
    store(src_normals[t].n_v2, nv2);
    store(src_normals[t].n_e01, ne01);
    store(src_normals[t].n_e12, ne12);
    store(src_normals[t].n_e20, ne20);
  }

  bounds_min_ = {total_aabb.lo.x, total_aabb.lo.y, total_aabb.lo.z};
  bounds_max_ = {total_aabb.hi.x, total_aabb.hi.y, total_aabb.hi.z};

  // 3. Top-down binned SAH BVH construction (iterative work queue, depth-bounded).
  std::vector<std::uint32_t> order(num_tris);
  std::iota(order.begin(), order.end(), 0u);
  nodes_.reserve(num_tris * 2u);

  struct BuildTask {
    std::int32_t node_idx;
    std::uint32_t begin;
    std::uint32_t end;
    int depth;
  };
  nodes_.push_back(BvhNode{});
  std::vector<BuildTask> work;
  work.reserve(128u);
  work.push_back({0, 0u, static_cast<std::uint32_t>(num_tris), 0});

  while (!work.empty()) {
    const BuildTask task = work.back();
    work.pop_back();
    const std::uint32_t count = task.end - task.begin;

    Aabb node_box;
    Aabb centroid_box;
    for (std::uint32_t i = task.begin; i < task.end; ++i) {
      const std::uint32_t ti = order[i];
      node_box.expand(tri_aabbs[ti]);
      centroid_box.expand(tri_centroids[ti]);
    }

    BvhNode& node = nodes_[static_cast<std::size_t>(task.node_idx)];
    node.min_x = node_box.lo.x; node.min_y = node_box.lo.y; node.min_z = node_box.lo.z;
    node.max_x = node_box.hi.x; node.max_y = node_box.hi.y; node.max_z = node_box.hi.z;

    if (count <= static_cast<std::uint32_t>(kBvhLeafSize) || task.depth >= kMaxBvhStack - 2) {
      node.left_or_first = -(static_cast<std::int32_t>(task.begin) + 1);
      node.right_or_count = static_cast<std::int32_t>(count);
      continue;
    }

    // Binned SAH across all 3 axes.
    int best_axis = -1;
    int best_split = -1;
    float best_cost = std::numeric_limits<float>::infinity();
    const float c_lo[3] = {centroid_box.lo.x, centroid_box.lo.y, centroid_box.lo.z};
    const float c_hi[3] = {centroid_box.hi.x, centroid_box.hi.y, centroid_box.hi.z};

    for (int axis = 0; axis < 3; ++axis) {
      const float extent = c_hi[axis] - c_lo[axis];
      if (extent <= kEps) {
        continue;
      }
      struct Bin {
        Aabb box;
        std::uint32_t count = 0u;
      };
      Bin bins[kSahBins];
      const float scale = static_cast<float>(kSahBins) / extent;
      for (std::uint32_t i = task.begin; i < task.end; ++i) {
        const std::uint32_t ti = order[i];
        const float cval = (axis == 0) ? tri_centroids[ti].x
                         : (axis == 1) ? tri_centroids[ti].y
                                       : tri_centroids[ti].z;
        int b = static_cast<int>((cval - c_lo[axis]) * scale);
        b = std::clamp(b, 0, kSahBins - 1);
        bins[b].box.expand(tri_aabbs[ti]);
        ++bins[b].count;
      }

      Aabb left_box[kSahBins - 1];
      std::uint32_t left_cnt[kSahBins - 1];
      Aabb cur_l;
      std::uint32_t cur_lc = 0u;
      for (int b = 0; b < kSahBins - 1; ++b) {
        if (bins[b].count > 0u) {
          cur_l.expand(bins[b].box);
          cur_lc += bins[b].count;
        }
        left_box[b] = cur_l;
        left_cnt[b] = cur_lc;
      }

      Aabb cur_r;
      std::uint32_t cur_rc = 0u;
      for (int b = kSahBins - 2; b >= 0; --b) {
        if (bins[b + 1].count > 0u) {
          cur_r.expand(bins[b + 1].box);
          cur_rc += bins[b + 1].count;
        }
        if (left_cnt[b] == 0u || cur_rc == 0u) {
          continue;
        }
        const float cost =
            left_box[b].surface_area() * static_cast<float>(left_cnt[b]) +
            cur_r.surface_area() * static_cast<float>(cur_rc);
        if (cost < best_cost) {
          best_cost = cost;
          best_axis = axis;
          best_split = b;
        }
      }
    }

    std::uint32_t mid = task.begin + count / 2u;
    if (best_axis >= 0) {
      const float extent = c_hi[best_axis] - c_lo[best_axis];
      const float split_pos =
          c_lo[best_axis] + extent * (static_cast<float>(best_split + 1) / static_cast<float>(kSahBins));
      auto it = std::partition(
          order.begin() + static_cast<std::ptrdiff_t>(task.begin),
          order.begin() + static_cast<std::ptrdiff_t>(task.end),
          [&](std::uint32_t ti) {
            const float cval = (best_axis == 0) ? tri_centroids[ti].x
                             : (best_axis == 1) ? tri_centroids[ti].y
                                                : tri_centroids[ti].z;
            return cval < split_pos;
          });
      mid = static_cast<std::uint32_t>(it - order.begin());
      if (mid == task.begin || mid == task.end) {
        mid = task.begin + count / 2u;
      }
    }

    const std::int32_t left_idx = static_cast<std::int32_t>(nodes_.size());
    const std::int32_t right_idx = left_idx + 1;
    nodes_[static_cast<std::size_t>(task.node_idx)].left_or_first = left_idx;
    nodes_[static_cast<std::size_t>(task.node_idx)].right_or_count = right_idx;
    nodes_.push_back(BvhNode{});
    nodes_.push_back(BvhNode{});
    work.push_back({right_idx, mid, task.end, task.depth + 1});
    work.push_back({left_idx, task.begin, mid, task.depth + 1});
  }

  // 4. Reorder triangles and normals into BVH leaf order for coalesced GPU reads.
  triangles_.resize(num_tris);
  tri_normals_.resize(num_tris);
  for (std::size_t i = 0; i < num_tris; ++i) {
    triangles_[i] = src_tris[order[i]];
    tri_normals_[i] = src_normals[order[i]];
  }
  return true;
}

MeshSdfQueryResult query_mesh_bvh_raw(
    const BvhNode* nodes,
    std::uint32_t node_offset,
    std::uint32_t node_count,
    const MeshTriangle* triangles,
    const MeshTriNormals* tri_normals,
    std::uint32_t tri_offset,
    const std::array<float, 3>& local_pt,
    float max_distance) noexcept {
  MeshSdfQueryResult res;
  res.signed_distance = max_distance;
  res.closest_point = local_pt;
  res.grad_outward = {0.0f, 0.0f, 0.0f};
  res.closest_triangle = -1;
  res.hit = false;

  if (nodes == nullptr || triangles == nullptr || tri_normals == nullptr ||
      node_count == 0u || !(max_distance > 0.0f)) {
    return res;
  }

  const Vec3 p{local_pt[0], local_pt[1], local_pt[2]};
  float best_dist_sq = max_distance * max_distance;
  Vec3 best_pt = p;
  int best_tri = -1;
  int best_feature = 0;

  if (point_aabb_dist_sq(p, nodes[node_offset]) > best_dist_sq) {
    return res;
  }

  int stack[kMaxBvhStack];
  int sp = 0;
  stack[sp++] = 0;

  while (sp > 0) {
    const int local_node = stack[--sp];
    const BvhNode& node = nodes[node_offset + static_cast<std::uint32_t>(local_node)];
    if (point_aabb_dist_sq(p, node) > best_dist_sq) {
      continue;
    }

    if (node.left_or_first < 0) {
      const std::uint32_t first = static_cast<std::uint32_t>(-(node.left_or_first + 1));
      const std::uint32_t cnt = static_cast<std::uint32_t>(node.right_or_count);
      for (std::uint32_t i = 0u; i < cnt; ++i) {
        const std::uint32_t ti = tri_offset + first + i;
        const MeshTriangle& tri = triangles[ti];
        int feat = 0;
        const Vec3 cl = closest_point_on_triangle(
            p,
            {tri.v0_x, tri.v0_y, tri.v0_z},
            {tri.v1_x, tri.v1_y, tri.v1_z},
            {tri.v2_x, tri.v2_y, tri.v2_z},
            feat);
        const float d2 = len_sq(p - cl);
        if (d2 < best_dist_sq) {
          best_dist_sq = d2;
          best_pt = cl;
          best_tri = static_cast<int>(ti);
          best_feature = feat;
        }
      }
    } else {
      const int left = node.left_or_first;
      const int right = node.right_or_count;
      const float dl = point_aabb_dist_sq(p, nodes[node_offset + static_cast<std::uint32_t>(left)]);
      const float dr = point_aabb_dist_sq(p, nodes[node_offset + static_cast<std::uint32_t>(right)]);
      // Push farther child first so nearer child is popped first.
      if (dl <= dr) {
        if (dr <= best_dist_sq && sp < kMaxBvhStack) stack[sp++] = right;
        if (dl <= best_dist_sq && sp < kMaxBvhStack) stack[sp++] = left;
      } else {
        if (dl <= best_dist_sq && sp < kMaxBvhStack) stack[sp++] = left;
        if (dr <= best_dist_sq && sp < kMaxBvhStack) stack[sp++] = right;
      }
    }
  }

  if (best_tri < 0) {
    return res;
  }

  const Vec3 delta = p - best_pt;
  const float dist = std::sqrt(best_dist_sq);
  const Vec3 n_pseudo = fetch_feature_normal(tri_normals[static_cast<std::size_t>(best_tri)], best_feature);
  const float sign = (dot(delta, n_pseudo) >= 0.0f) ? 1.0f : -1.0f;

  Vec3 grad_out = n_pseudo;
  if (dist > 1.0e-6f) {
    const float inv = sign / dist;
    grad_out = {delta.x * inv, delta.y * inv, delta.z * inv};
  }

  res.signed_distance = dist * sign;
  res.closest_point = {best_pt.x, best_pt.y, best_pt.z};
  res.grad_outward = {grad_out.x, grad_out.y, grad_out.z};
  res.closest_triangle = best_tri - static_cast<int>(tri_offset);
  res.hit = true;
  return res;
}

MeshSdfQueryResult MeshBvh::query_point_sdf(
    const std::array<float, 3>& point,
    float max_distance) const noexcept {
  return query_mesh_bvh_raw(
      nodes_.data(),
      0u,
      static_cast<std::uint32_t>(nodes_.size()),
      triangles_.data(),
      tri_normals_.data(),
      0u,
      point,
      max_distance);
}

}  // namespace vkrobo
