// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vkrobo {

// Matches upstream curobo/_src/curobolib/kernels/kinematics/kinematics_constants.h:10-29
enum class JointType : std::int32_t {
  kFixed = -1,
  kXPrismatic = 0,
  kYPrismatic = 1,
  kZPrismatic = 2,
  kXRevolute = 3,
  kYRevolute = 4,
  kZRevolute = 5,
};

struct RobotArtifact {
  std::string robot_name;
  std::string base_link;
  std::int32_t num_links = 0;
  std::int32_t num_dof = 0;
  std::int32_t num_tool_frames = 0;
  std::int32_t num_spheres = 0;
  std::int32_t num_self_collision_pairs = 0;

  // All integer maps are normalized to int32 for Adreno A623 (VK_KHR_8bit_storage = NO).
  std::vector<float> fixed_transforms;            // [num_links * 12] row-major 3x4
  std::vector<std::int32_t> joint_map_type;       // [num_links]
  std::vector<std::int32_t> joint_map;            // [num_links]
  std::vector<std::int32_t> link_map;             // [num_links]
  std::vector<std::int32_t> tool_frame_map;       // [num_tool_frames]
  std::vector<float> joint_offset_map;            // [num_links * 2] (scale, bias)
  std::vector<std::int32_t> tool_joint_links_offsets;  // [num_tool_frames * num_dof + 1]
  std::vector<std::int32_t> tool_joint_links_data;     // [nnz]
  std::vector<std::int32_t> link_sphere_map;      // [num_spheres]
  std::vector<float> link_spheres;                // [num_spheres * 4] (x, y, z, r)
  std::vector<std::int32_t> self_collision_pairs; // [num_self_collision_pairs * 2]
  std::vector<float> self_collision_offsets;      // [num_spheres]
};

// Loads a vkrobo_artifact_v1 directory (robot_data_manifest.json + raw .bin tensors).
// Returns false and populates error_out on any missing file, schema mismatch, or byte-size mismatch.
bool load_robot_artifact(
    const std::string& artifact_dir,
    RobotArtifact& out,
    std::string& error_out);

}  // namespace vkrobo
