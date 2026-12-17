// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vkrobo {

// std430-clean 32-byte BVH node.
// Internal node: left_or_first >= 0 (left child index), right_or_count >= 0 (right child index).
// Leaf node:     left_or_first < 0  (-(first_tri + 1)), right_or_count = tri_count.
struct alignas(16) BvhNode {
  float min_x = 0.0f;
  float min_y = 0.0f;
  float min_z = 0.0f;
  std::int32_t left_or_first = -1;
  float max_x = 0.0f;
  float max_y = 0.0f;
  float max_z = 0.0f;
  std::int32_t right_or_count = 0;
};
static_assert(sizeof(BvhNode) == 32u);

// std430-clean 48-byte triangle (reordered in BVH leaf order).
struct alignas(16) MeshTriangle {
  float v0_x = 0.0f;
  float v0_y = 0.0f;
  float v0_z = 0.0f;
  float pad0 = 0.0f;
  float v1_x = 0.0f;
  float v1_y = 0.0f;
  float v1_z = 0.0f;
  float pad1 = 0.0f;
  float v2_x = 0.0f;
  float v2_y = 0.0f;
  float v2_z = 0.0f;
  float pad2 = 0.0f;
};
static_assert(sizeof(MeshTriangle) == 48u);

// std430-clean 112-byte precomputed Bærentzen & Aanæs (2005) angle-weighted pseudo-normals
// for a single triangle, read once after BVH traversal finds the winning triangle/feature.
// Feature IDs: 0=face, 1=v0, 2=v1, 3=v2, 4=e01, 5=e12, 6=e20.
struct alignas(16) MeshTriNormals {
  float n_face[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_v0[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_v1[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_v2[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_e01[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_e12[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  float n_e20[4] = {0.0f, 0.0f, 1.0f, 0.0f};
};
static_assert(sizeof(MeshTriNormals) == 112u);

struct MeshSdfQueryResult {
  float signed_distance = 0.0f;                   // negative inside, positive outside
  std::array<float, 3> closest_point = {0, 0, 0}; // closest point on mesh surface
  std::array<float, 3> grad_outward = {0, 0, 0};  // +grad(SDF), pointing outward
  std::int32_t closest_triangle = -1;
  bool hit = false;
};

struct MeshSdfBatchOutput {
  std::vector<float> signed_distances;  // [N]
  std::vector<float> closest_points;    // [N * 3]
  std::vector<float> grad_outward;      // [N * 3] (+grad(SDF))
};

// CPU SAH BVH + precomputed angle-weighted pseudo-normals for watertight 3D triangle meshes.
// Replaces NVIDIA Warp's WarpMeshBackend without CUDA/Warp dependencies.
class MeshBvh {
 public:
  MeshBvh() = default;

  // vertices: flat [num_vertices * 3], triangles: flat [num_triangles * 3] (0-based vertex indices).
  bool build(
      const std::vector<float>& vertices,
      const std::vector<std::int32_t>& triangles,
      std::string& error_out);

  bool empty() const noexcept { return nodes_.empty() || triangles_.empty(); }
  std::uint32_t node_count() const noexcept { return static_cast<std::uint32_t>(nodes_.size()); }
  std::uint32_t triangle_count() const noexcept { return static_cast<std::uint32_t>(triangles_.size()); }

  const std::vector<BvhNode>& nodes() const noexcept { return nodes_; }
  const std::vector<MeshTriangle>& triangles() const noexcept { return triangles_; }
  const std::vector<MeshTriNormals>& tri_normals() const noexcept { return tri_normals_; }

  const std::array<float, 3>& bounds_min() const noexcept { return bounds_min_; }
  const std::array<float, 3>& bounds_max() const noexcept { return bounds_max_; }
  std::array<float, 3> bbox_size() const noexcept {
    return {
        bounds_max_[0] - bounds_min_[0],
        bounds_max_[1] - bounds_min_[1],
        bounds_max_[2] - bounds_min_[2],
    };
  }

  // Exact point-to-mesh signed distance query (WarpMeshQuery convention: negative inside, positive outside).
  MeshSdfQueryResult query_point_sdf(
      const std::array<float, 3>& point,
      float max_distance = 1.0e6f) const noexcept;

 private:
  std::vector<BvhNode> nodes_;
  std::vector<MeshTriangle> triangles_;
  std::vector<MeshTriNormals> tri_normals_;
  std::array<float, 3> bounds_min_ = {0.0f, 0.0f, 0.0f};
  std::array<float, 3> bounds_max_ = {0.0f, 0.0f, 0.0f};
};

// Low-level traversal operating on concatenated SceneData buffers (node_offset / tri_offset).
MeshSdfQueryResult query_mesh_bvh_raw(
    const BvhNode* nodes,
    std::uint32_t node_offset,
    std::uint32_t node_count,
    const MeshTriangle* triangles,
    const MeshTriNormals* tri_normals,
    std::uint32_t tri_offset,
    const std::array<float, 3>& local_pt,
    float max_distance) noexcept;

}  // namespace vkrobo
