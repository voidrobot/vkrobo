// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "vkrobo/spline_layout.h"

namespace vkrobo {

struct BSplineForwardParams {
  std::int32_t batch_size = 0;
  std::int32_t num_knots = 16;
  std::int32_t degree = 3;
  std::int32_t interpolation_steps = 4;
  std::int32_t padded_horizon = 81;  // (num_knots + degree + 1) * interpolation_steps + 1
};

struct BSplineForwardOutput {
  std::vector<float> position;      // [B * padded_horizon * D]
  std::vector<float> velocity;      // [B * padded_horizon * D]
  std::vector<float> acceleration;  // [B * padded_horizon * D]
  std::vector<float> jerk;          // [B * padded_horizon * D]
  std::vector<float> out_dt;        // [B]
};

struct BSplineBackwardParams {
  std::int32_t batch_size = 0;
  std::int32_t num_knots = 16;
  std::int32_t degree = 3;
  std::int32_t interpolation_steps = 4;
  std::int32_t padded_horizon = 81;
  bool use_effort = false;
};

struct BSplineBackwardOutput {
  std::vector<float> grad_knots;  // [B * num_knots * D]
};

struct BSplineTimeScaledDtParams {
  std::int32_t batch_size = 0;
  std::int32_t num_knots = 16;
  std::int32_t degree = 3;
  std::int32_t interpolation_steps = 4;
  std::int32_t padded_horizon = 81;
  float epsilon = 1.0e-3f;
  float minimum_dt = -1.0f;  // negative disables clamp
  float maximum_dt = -1.0f;  // negative disables clamp
};

struct CspaceStateCostParams {
  std::int32_t batch_size = 0;
  std::int32_t horizon = 0;
  std::array<float, 5> bound_weights{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};      // pos, vel, acc, jerk, effort
  std::array<float, 5> reg_weights{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};        // vel, acc, jerk, effort, energy
  std::array<float, 5> activation_distance{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float cspace_target_weight = 0.0f;
  float cspace_non_terminal_weight_factor = 0.0f;
  std::vector<float> cspace_target_dof_weight;  // [D] or empty (all 1.0)
  bool compute_effort = false;
  bool write_state_grad = true;
  bool write_effort_grad = false;
  bool retime_weights = true;
  bool retime_regularization_weights = true;
};

struct CspaceStateCostOutput {
  std::vector<float> cost;       // [B * H * D]
  std::vector<float> grad_pos;   // [B * H * D]
  std::vector<float> grad_vel;   // [B * H * D]
  std::vector<float> grad_acc;   // [B * H * D]
  std::vector<float> grad_jerk;  // [B * H * D]
  std::vector<float> grad_tau;   // [B * H * D]
};

struct RneaOutput {
  std::vector<float> tau;  // [B * D]
};

enum class ToolPathMode : std::int32_t {
  kDisabled = 0,
  kLine = 1,
  kWaypoints = 2,
};

struct ToolPathSettings {
  ToolPathMode mode = ToolPathMode::kDisabled;
  bool track_orientation = true;
  float path_position_tolerance = 0.02f;
  float path_orientation_tolerance = 0.174532925f;
  float final_position_tolerance = 0.005f;
  float final_orientation_tolerance = 0.05f;
  std::array<float, 3> free_position_direction{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame = true;
};

struct LinkInertialUpdate {
  std::string link_name;
  bool has_mass = false;
  float mass = 0.0f;
  bool has_com = false;
  std::array<float, 3> com{0.0f, 0.0f, 0.0f};
  bool has_inertia = false;
  std::array<float, 6> inertia{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // ixx, iyy, izz, ixy, ixz, iyz
};

using LinkInertialUpdates = std::vector<LinkInertialUpdate>;

}  // namespace vkrobo
