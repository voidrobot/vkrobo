// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vkrobo/attachment.h"

namespace vkrobo {

enum class CartesianAxis : std::int32_t {
  kX = 0,
  kY = 1,
  kZ = 2,
};

enum class GraspCollisionPhase : std::int32_t {
  kApproach = 0,
  kGrasp = 1,
  kLift = 2,
};

// Matches upstream motion_planner.h:220-241
struct GraspCollisionPolicy {
  bool enabled = false;
  std::uint32_t common_layers = 1u;
  std::uint32_t full_layer = 2u;
  std::uint32_t without_target_layer = 4u;
  std::uint32_t contact_layer = 0u;
  std::vector<std::string> contact_links;
  std::string attachment_link{"attached_object"};
  const float* target_points = nullptr;  // [target_point_count * 3] world-frame xyz
  std::int32_t target_point_count = 0;
  float target_voxel_radius = 0.0f;
};

// Matches upstream motion_planner_cuda.cu:28-70
struct PrepareGraspPosesParams {
  const float* grasp_positions = nullptr;    // [num_tools, num_grasps, 3]
  const float* grasp_quaternions = nullptr;  // [num_tools, num_grasps, 4] (wxyz)
  const std::int32_t* goal_indices = nullptr;  // [num_seeds * num_tools]
  std::int32_t selected_seed = 0;
  std::int32_t num_tools = 1;
  std::int32_t num_grasps = 1;
  CartesianAxis approach_axis = CartesianAxis::kZ;
  float approach_offset = -0.15f;
  bool approach_in_tool_frame = true;
  CartesianAxis lift_axis = CartesianAxis::kZ;
  float lift_offset = -0.15f;
  bool lift_in_tool_frame = true;
};

struct PrepareGraspPosesResult {
  std::vector<float> selected_positions;    // [num_tools * 3]
  std::vector<float> selected_quaternions;  // [num_tools * 4]
  std::vector<float> approach_positions;    // [num_tools * 3]
  std::vector<float> approach_quaternions;  // [num_tools * 4]
  std::vector<float> lift_positions;        // [num_tools * 3]
  std::vector<float> lift_quaternions;      // [num_tools * 4]
  std::int32_t selected_index = -1;
  bool valid = false;
};

PrepareGraspPosesResult prepare_grasp_poses(const PrepareGraspPosesParams& params);

// Fits 32 tool-frame spheres (4x4x2 AABB grid) from world-frame target_points.
// Returns false if tool_position, tool_quaternion_wxyz, or any point is non-finite or |q| == 0.
bool fit_grasp_attachment_spheres(
    const float* target_points,
    std::int32_t count,
    const float* tool_position,
    const float* tool_quaternion_wxyz,
    float voxel_radius,
    std::vector<float>& out_spheres_32x4);

// RAII scope managing layered collision masks and provisional lift attachment
// (matches upstream grasp_collision_runtime.h/.cpp).
class GraspCollisionScope final {
 public:
  GraspCollisionScope(SharedRobotModel& model, const GraspCollisionPolicy& policy);
  ~GraspCollisionScope();

  GraspCollisionScope(const GraspCollisionScope&) = delete;
  GraspCollisionScope& operator=(const GraspCollisionScope&) = delete;

  bool active() const noexcept { return active_; }

  void set_phase(GraspCollisionPhase phase);
  void activate_lift(const float* tool_position, const float* tool_quaternion_wxyz);
  void restore();

 private:
  SharedRobotModel& model_;
  GraspCollisionPolicy policy_;
  bool active_ = false;
  bool restored_ = false;
  std::vector<float> saved_spheres_;
  std::vector<std::uint32_t> saved_masks_;
};

}  // namespace vkrobo
