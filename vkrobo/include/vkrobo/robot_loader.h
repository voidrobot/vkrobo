// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "vkrobo/artifact.h"

namespace vkrobo {

struct UrdfLoadOptions {
  std::string base_link;                    // Empty = auto-detect root link
  std::vector<std::string> tool_frames;     // Empty = auto-select leaf link(s)
  std::vector<std::pair<std::string, float>> locked_joints;
  std::string xrdf_or_yaml_path;            // Optional cuRobo YAML or Isaac XRDF file

  // Configurable fallback limits & dynamics defaults when absent in URDF/XRDF.
  float default_joint_lower = -3.14159265f;
  float default_joint_upper = 3.14159265f;
  float default_velocity_limit = 2.0f;
  float default_acceleration_limit = 10.0f;
  float default_jerk_limit = 100.0f;
  float default_effort_limit = 100.0f;
  std::array<float, 6> gravity{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 9.81f};
  float placeholder_sphere_radius = 0.05f;
};

// Pure C++17 URDF XML (+ optional cuRobo YAML / Isaac XRDF) direct loader into RobotArtifact.
// Zero Python / zero PyTorch dependency.
bool load_robot_from_urdf(
    const std::string& urdf_path,
    const UrdfLoadOptions& options,
    RobotArtifact& out_artifact,
    std::string& error_out);

// Runtime in-place locked-joint update (update_kinematics_config parity):
// Folds specified (dof_idx, locked_angle) pairs into fixed_transforms and compacts active DOFs.
bool lock_robot_joints(
    const RobotArtifact& src,
    const std::vector<std::pair<std::int32_t, float>>& locked_dof_values,
    RobotArtifact& dst,
    std::vector<std::int32_t>& active_to_src_dof,
    std::string& error_out);

struct ReducedKinematics {
  RobotArtifact artifact;
  std::vector<std::int32_t> active_to_src_dof;   // [reduced_dof] -> original dof index
  std::vector<std::int32_t> locked_src_dofs;     // original dof indices locked to default
  std::vector<float> locked_values;              // default joint positions of locked dofs
  std::int32_t original_num_dof = 0;
};

// Matches curobo/_src/robot/kinematics/kinematics_reducer.py
class KinematicsReducer {
 public:
  // Reduce DOF by retaining only joints on ancestor chains of desired_tool_frame_indices.
  static bool reduce_dof(
      const RobotArtifact& original,
      const std::vector<std::int32_t>& desired_tool_frame_indices,
      bool remove_collision_spheres,
      ReducedKinematics& out,
      std::string& error_out);

  // Reconstruct full [B * original_num_dof] joint state from reduced [B * reduced_dof] state.
  static bool reconstruct_joint_state(
      const ReducedKinematics& reduced,
      const std::vector<float>& reduced_q,
      std::int32_t batch_size,
      std::vector<float>& full_q_out,
      std::string& error_out);
};

}  // namespace vkrobo
