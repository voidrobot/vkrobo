// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "vkrobo/mesh_bvh.h"

namespace vkrobo {

// World-to-local inverse pose in std430-friendly 8-float layout:
// [tx, ty, tz, qw, qx, qy, qz, 0.0f]
struct alignas(16) InvPose {
  float tx = 0.0f;
  float ty = 0.0f;
  float tz = 0.0f;
  float qw = 1.0f;
  float qx = 0.0f;
  float qy = 0.0f;
  float qz = 0.0f;
  float pad = 0.0f;
};
static_assert(sizeof(InvPose) == 32u);

// Computes world-to-local InvPose from world-frame position and unit quaternion (wxyz).
// Matches upstream cpp_runtime/robot/src/scene_runtime.cpp:183-203.
InvPose make_inv_pose_wxyz(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz) noexcept;

struct alignas(16) CuboidObstacle {
  InvPose inv_pose;
  float full_x = 0.0f;
  float full_y = 0.0f;
  float full_z = 0.0f;
  std::uint32_t enabled = 1u;
  std::uint32_t layer_mask = 1u;
  std::uint32_t pad0 = 0u;
  std::uint32_t pad1 = 0u;
  std::uint32_t pad2 = 0u;
};
static_assert(sizeof(CuboidObstacle) == 64u);

struct alignas(16) CapsuleObstacle {
  InvPose inv_pose;
  float base_x = 0.0f;
  float base_y = 0.0f;
  float base_z = 0.0f;
  float segment_length = 0.0f;
  float axis_x = 0.0f;
  float axis_y = 0.0f;
  float axis_z = 1.0f;
  float radius = 0.0f;
  std::uint32_t enabled = 1u;
  std::uint32_t layer_mask = 1u;
  std::uint32_t pad0 = 0u;
  std::uint32_t pad1 = 0u;
};
static_assert(sizeof(CapsuleObstacle) == 80u);

// Helper matching data_capsule.py:146-169 / scene_runtime.cpp:914-946.
CapsuleObstacle make_capsule_obstacle(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& base,
    const std::array<float, 3>& tip,
    float radius,
    bool enabled = true,
    std::uint32_t layer_mask = 1u) noexcept;

struct alignas(16) CylinderObstacle {
  InvPose inv_pose;
  float radius = 0.0f;
  float height = 0.0f;
  std::uint32_t enabled = 1u;
  std::uint32_t layer_mask = 1u;
};
static_assert(sizeof(CylinderObstacle) == 48u);

struct alignas(16) VoxelGridHeader {
  InvPose inv_pose;
  std::int32_t nx = 0;
  std::int32_t ny = 0;
  std::int32_t nz = 0;
  float voxel_size = 0.0f;
  std::uint32_t data_offset = 0u;
  float max_dist = 100.0f;
  std::uint32_t enabled = 1u;
  std::uint32_t layer_mask = 1u;
};
static_assert(sizeof(VoxelGridHeader) == 64u);

struct alignas(16) MeshObstacleHeader {
  InvPose inv_pose;
  float bbox_size_x = 0.0f;
  float bbox_size_y = 0.0f;
  float bbox_size_z = 0.0f;
  float max_distance = 0.0f;  // 0.5 * length(bbox_size)
  float world_center_x = 0.0f;
  float world_center_y = 0.0f;
  float world_center_z = 0.0f;
  float pad0 = 0.0f;
  float world_extent_x = 0.0f;
  float world_extent_y = 0.0f;
  float world_extent_z = 0.0f;
  float pad1 = 0.0f;
  std::uint32_t bvh_node_offset = 0u;
  std::uint32_t bvh_node_count = 0u;
  std::uint32_t tri_offset = 0u;
  std::uint32_t tri_count = 0u;
  std::uint32_t enabled = 1u;
  std::uint32_t layer_mask = 1u;
  std::uint32_t pad2 = 0u;
  std::uint32_t pad3 = 0u;
};
static_assert(sizeof(MeshObstacleHeader) == 112u);

struct SceneData {
  std::vector<CuboidObstacle> cuboids;
  std::vector<CapsuleObstacle> capsules;
  std::vector<CylinderObstacle> cylinders;
  std::vector<VoxelGridHeader> voxel_grids;
  // Flat C-order ESDF values (x * ny * nz + y * nz + z) concatenated across voxel_grids.
  std::vector<float> voxel_esdf_data;
  std::vector<MeshObstacleHeader> meshes;
  std::vector<BvhNode> mesh_bvh_nodes;
  std::vector<MeshTriangle> mesh_triangles;
  std::vector<MeshTriNormals> mesh_tri_normals;
};

enum class ObstacleKind : std::uint32_t {
  kCuboid = 0u,
  kCapsule = 1u,
  kCylinder = 2u,
  kVoxelGrid = 3u,
  kMesh = 4u,
};

struct ObstacleHandle {
  ObstacleKind kind = ObstacleKind::kCuboid;
  std::uint32_t index = 0u;
  bool valid = false;
};

struct SceneConfig {
  std::uint32_t max_cuboids = 64u;
  std::uint32_t max_capsules = 64u;
  std::uint32_t max_cylinders = 32u;
  std::uint32_t max_voxel_grids = 4u;
  std::uint32_t max_meshes = 32u;
  float max_esdf_distance = 100.0f;
};

// Persistent mutable Scene runtime with fixed capacities and monotonic version tracking
// so Vulkan backends upload obstacle buffers only when mutated.
class SceneRuntime {
 public:
  explicit SceneRuntime(const SceneConfig& cfg = SceneConfig{});
  SceneRuntime(const SceneRuntime& other);
  SceneRuntime& operator=(const SceneRuntime& other);
  SceneRuntime(SceneRuntime&& other) noexcept;
  SceneRuntime& operator=(SceneRuntime&& other) noexcept;

  ObstacleHandle add_cuboid(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const std::array<float, 3>& full_extents,
      std::uint32_t layer_mask = 1u);

  // Upstream maps spheres to zero-length capsules (scene_runtime.cpp:563-571).
  ObstacleHandle add_sphere(
      const std::array<float, 3>& position,
      float radius,
      std::uint32_t layer_mask = 1u);

  ObstacleHandle add_capsule(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const std::array<float, 3>& base,
      const std::array<float, 3>& tip,
      float radius,
      std::uint32_t layer_mask = 1u);

  ObstacleHandle add_cylinder(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      float radius,
      float height,
      std::uint32_t layer_mask = 1u);

  ObstacleHandle add_voxel_grid(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      std::int32_t nx,
      std::int32_t ny,
      std::int32_t nz,
      float voxel_size,
      const std::vector<float>& esdf_values,
      std::uint32_t layer_mask = 1u);

  ObstacleHandle add_mesh(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const std::vector<float>& vertices,
      const std::vector<std::int32_t>& triangles,
      std::uint32_t layer_mask = 1u);

  ObstacleHandle add_mesh(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const MeshBvh& bvh,
      std::uint32_t layer_mask = 1u);

  bool update_pose(
      const ObstacleHandle& handle,
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz);

  bool set_enabled(const ObstacleHandle& handle, bool enabled);
  bool set_layers(const ObstacleHandle& handle, std::uint32_t layer_mask);
  void clear();

  std::uint64_t id() const noexcept { return id_; }
  std::uint64_t version() const noexcept { return version_; }
  const SceneConfig& config() const noexcept { return cfg_; }
  const SceneData& data() const noexcept { return data_; }

 private:
  SceneConfig cfg_;
  SceneData data_;
  std::vector<std::array<float, 6>> mesh_local_bounds_;
  std::uint64_t id_ = 0u;
  std::uint64_t version_ = 1u;
};

}  // namespace vkrobo
