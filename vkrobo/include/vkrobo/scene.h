// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <vector>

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
  std::uint32_t enabled = 1u;  // uint32 (Adreno A623: VK_KHR_8bit_storage = NO)
};
static_assert(sizeof(CuboidObstacle) == 48u);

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
  std::uint32_t pad0 = 0u;
  std::uint32_t pad1 = 0u;
  std::uint32_t pad2 = 0u;
};
static_assert(sizeof(CapsuleObstacle) == 80u);

// Helper matching data_capsule.py:146-169 / scene_runtime.cpp:914-946.
CapsuleObstacle make_capsule_obstacle(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& base,
    const std::array<float, 3>& tip,
    float radius,
    bool enabled = true) noexcept;

struct alignas(16) CylinderObstacle {
  InvPose inv_pose;
  float radius = 0.0f;
  float height = 0.0f;
  std::uint32_t enabled = 1u;
  std::uint32_t pad = 0u;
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
  std::uint32_t pad = 0u;
};
static_assert(sizeof(VoxelGridHeader) == 64u);

struct SceneData {
  std::vector<CuboidObstacle> cuboids;
  std::vector<CapsuleObstacle> capsules;
  std::vector<CylinderObstacle> cylinders;
  std::vector<VoxelGridHeader> voxel_grids;
  // Flat C-order ESDF values (x * ny * nz + y * nz + z) concatenated across voxel_grids.
  std::vector<float> voxel_esdf_data;
};

}  // namespace vkrobo
