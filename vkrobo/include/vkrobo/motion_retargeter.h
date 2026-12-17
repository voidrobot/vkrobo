// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/motion/motion_retargeter.py.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"

namespace vkrobo {

struct MotionRetargeterConfig {
  bool use_mpc = false;
  bool self_collision_check = true;
  float optimization_dt = 0.05f;
  std::int32_t num_seeds_global = 32;
  std::int32_t num_seeds_local = 1;
  float position_tolerance = 0.005f;
  float orientation_tolerance = 0.05f;
  float collision_activation_distance = 0.01f;
  std::int32_t steps_per_target = 4;
  bool track_orientation = true;
  float local_ik_cspace_weight = 0.0f;
  std::int32_t mpc_num_seeds = 4;
  float mpc_max_trajectory_dt = 0.025f;
};

struct RetargetFrameTarget {
  // Multi-tool-frame target poses in robot base frame.
  std::vector<float> positions;         // [num_tool_frames * 3]
  std::vector<float> quaternions_wxyz;  // [num_tool_frames * 4]
};

struct RetargetFrameResult {
  bool feasible = false;
  std::vector<float> joint_position;    // [num_dof]
  std::vector<float> joint_velocity;    // [num_dof]
  // Non-empty only when use_mpc == true: [steps_per_target * num_dof]
  std::vector<float> mpc_trajectory;
};

struct RetargetSequenceResult {
  std::int32_t num_frames = 0;
  std::int32_t dof = 0;
  std::vector<std::uint8_t> frame_feasible;  // [num_frames]
  std::vector<float> joint_positions;        // [num_frames * dof]
  // Non-empty only when use_mpc == true: [(num_frames - 1) * steps_per_target * dof]
  std::vector<float> mpc_trajectory;
};

// Multi-tool-frame IK / MPC motion retargeter (1:1 port of cuRobo v0.9.0 MotionRetargeter).
class MotionRetargeter final {
 public:
  MotionRetargeter(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const MotionRetargeterConfig& config = {},
      const SceneRuntime* scene = nullptr);

  void reset();
  RetargetFrameResult solve_frame(const RetargetFrameTarget& target);
  RetargetSequenceResult solve_sequence(const std::vector<RetargetFrameTarget>& frames);

 private:
  RobotArtifact artifact_;
  ComputeBackend& backend_;
  MotionRetargeterConfig config_;
  const SceneRuntime* scene_ = nullptr;

  std::unique_ptr<InverseKinematics> global_ik_;
  std::unique_ptr<InverseKinematics> local_ik_;
  std::unique_ptr<MotionPlanner> planner_;
  std::unique_ptr<MpcController> mpc_;

  bool has_prev_ = false;
  std::vector<float> prev_q_;
  std::vector<float> prev_v_;
  std::vector<float> prev_a_;
  std::vector<float> prev_j_;
  bool mpc_initialized_ = false;
  bool mpc_prev_accepted_ = false;
};

}  // namespace vkrobo
