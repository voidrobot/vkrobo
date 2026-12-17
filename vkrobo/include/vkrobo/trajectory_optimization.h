// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"
#include "vkrobo/spline_layout.h"
#include "vkrobo/trajectory_timeopt.h"
#include "vkrobo/trajectory_types.h"

namespace vkrobo {

class SharedRobotModel;

struct TrajectoryOptimizationConfig {
  std::int32_t num_seeds = 4;
  std::int32_t max_iterations = 50;
  std::int32_t refinement_iterations = 25;
  std::int32_t finetune_attempts = 1;
  float trajectory_dt = 0.15f;
  float initial_dt_scale = 1.25f;
  float finetune_dt_scale = 0.6f;
  float minimum_dt = 0.005f;
  float maximum_dt = 1.0f;
  float collision_activation_distance = 0.0025f;
  float constraint_tolerance = 0.0f;
  float position_tolerance = 0.005f;
  float orientation_tolerance = 0.05f;
  bool check_self_collision = true;
  bool line_search_backtracking = false;
  bool check_effort_limits = false;
  bool enable_timeopt = true;
  float execution_speed_scale = 1.0f;
  std::int32_t initial_check_interval = 50;
  std::int32_t num_knots = 16;
  std::int32_t interpolation_steps = 4;
  float interpolation_dt = 0.02f;

  // TimeOpt & buffer sizing (matches TrajectoryOptimizationManifest).
  std::int32_t interpolation_buffer_size = 512;
  std::int32_t timeopt_num_intervals = 511;
  std::int32_t timeopt_max_iterations = 10;

  // Cost weights & activation distances (matches TrajectoryOptimizationManifest).
  std::array<float, 5> state_bound_weight{100.0f, 50.0f, 50.0f, 20.0f, 20.0f};
  std::array<float, 5> state_regularization_weight{0.01f, 0.05f, 0.01f, 0.0f, 0.0f};
  std::array<float, 5> state_activation_distance{0.02f, 0.02f, 0.02f, 0.02f, 0.02f};
  float self_collision_weight = 50.0f;
  float world_collision_weight = 200.0f;
  std::array<float, 2> tool_pose_running_weight{80.0f, 20.0f};
  std::array<float, 2> tool_pose_terminal_weight{120.0f, 30.0f};

  // L-BFGS & line search hyperparameters (matches TrajectoryOptimizationManifest).
  std::int32_t lbfgs_history_m = 12;
  float lbfgs_epsilon = 0.1f;
  float lbfgs_initial_step_scale = 0.1f;
  float lbfgs_step_scale = 0.25f;
  bool lbfgs_stable_mode = true;
  bool lbfgs_use_geometric_scaling = true;
  bool lbfgs_scale_step = true;
  LineSearchMode line_search_mode = LineSearchMode::kApproxWolfe;
  float line_search_c1 = 1.0e-4f;
  float line_search_c2 = 0.9f;
  std::vector<float> line_search_scales{0.0f, 0.1f, 0.5f, 1.0f};
  std::int32_t convergence_iteration = 0;
  float cost_delta_threshold = 0.0f;
  float cost_relative_threshold = 0.0f;

  // Seed / path / ranking tuning parameters.
  float default_path_position_tolerance = 0.02f;
  float default_path_orientation_tolerance = 0.174532925f;
  float seed_perturbation_scale = 0.12f;
  float dt_epsilon = 1.0e-3f;
  float moving_start_dt_scale = 1.15f;
  float effort_fd_epsilon = 1.0e-3f;
  std::int32_t rank_horizon_trim = 8;
  float rank_dt_weight = 1000.0f;
  float rank_acc_weight = 0.01f;
  float rank_jerk_weight = 0.001f;
};

struct TimeOptTrajectory {
  const float* position = nullptr;
  const float* velocity = nullptr;
  const float* acceleration = nullptr;
  const float* jerk = nullptr;
  const float* dt = nullptr;
  const float* duration = nullptr;
  const std::int32_t* sample_count = nullptr;
  std::int32_t capacity = 0;
  const float* timing_controls = nullptr;
  std::int32_t num_timing_controls = 0;
  const float* spatial_controls = nullptr;
  std::int32_t num_spatial_controls = 0;
};

struct TrajectoryOptimizationInfo {
  std::int32_t num_dof = 0;
  std::int32_t num_knots = 0;
  std::int32_t trajectory_steps = 0;
  std::int32_t num_tool_frames = 0;
  SplineLayout spline_layout{};
  std::int32_t native_horizon() const noexcept { return spline_layout.native_horizon; }
};

struct TrajectoryOptimizationCandidates {
  const float* knots = nullptr;
  const float* position = nullptr;
  const float* velocity = nullptr;
  const float* acceleration = nullptr;
  const float* jerk = nullptr;
  const float* dt = nullptr;
  const std::uint8_t* success = nullptr;
  const std::int32_t* initial_iterations = nullptr;
};

struct TrajectoryValidationRequest {
  const float* position = nullptr;      // [num_seeds, num_samples, num_dof]
  const float* velocity = nullptr;      // [num_seeds, num_samples, num_dof]
  const float* acceleration = nullptr;  // [num_seeds, num_samples, num_dof]
  const float* jerk = nullptr;          // [num_seeds, num_samples, num_dof]
  std::int32_t num_samples = 0;
};

struct TrajectoryOptimizationRequest {
  const float* start_position = nullptr;           // [num_dof]
  const float* goal_position = nullptr;            // [num_dof]
  const float* seed_knots = nullptr;               // optional [num_seeds, num_knots, num_dof]
  const float* seed_goal_positions = nullptr;      // optional [num_seeds, num_dof]
  float* optimized_knots = nullptr;                // [num_knots, num_dof]
  float* trajectory_position = nullptr;            // [trajectory_steps, num_dof]
  float* trajectory_velocity = nullptr;            // [trajectory_steps, num_dof]
  float* trajectory_acceleration = nullptr;        // [trajectory_steps, num_dof]
  float* trajectory_jerk = nullptr;                // [trajectory_steps, num_dof]
  std::uint8_t* success = nullptr;                 // [1]
  float* cost = nullptr;                           // [1]
  float* collision_cost = nullptr;                 // [1]
  float* trajectory_dt = nullptr;                  // [1]
  std::int32_t* selected_seed = nullptr;           // [1]
  const float* seed_start_positions = nullptr;     // optional [num_seeds, num_dof]
  const std::uint8_t* seed_valid = nullptr;        // optional [num_seeds]
  std::int32_t finetune_attempts = -1;
  float finetune_dt_scale = -1.0f;
  const float* goal_tool_positions = nullptr;      // optional [tools, 3] or [native_horizon, tools, 3]
  const float* goal_tool_quaternions = nullptr;    // optional [tools, 4] or [native_horizon, tools, 4] (wxyz)
  bool constrain_tool_path = false;
  std::array<float, 3> free_position_direction{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame = true;
  float path_position_tolerance = -1.0f;
  float path_orientation_tolerance = -1.0f;
  const float* start_velocity = nullptr;           // optional [num_dof]
  const float* start_acceleration = nullptr;       // optional [num_dof]
  bool track_waypoints = false;
  bool track_orientation = true;
  float final_position_tolerance = -1.0f;
  float final_orientation_tolerance = -1.0f;
  std::int32_t outer_iterations = -1;
};

// Standalone waypoint reference generation and dense tool-path validation
// (mirrors trajectory_waypoints_cuda.cu:81-197 & waypoints_test.cpp).
void build_pose_waypoints_reference(
    const float* waypoint_positions,        // [count, tools, 3] or [tools, 3] if count==0
    const float* waypoint_quaternions_wxyz, // [count, tools, 4] or [tools, 4] if count==0
    std::int32_t count,
    const float* start_tool_positions,      // [tools, 3]
    const float* start_tool_quaternions_wxyz, // [tools, 4]
    std::int32_t num_tools,
    const SplineLayout& layout,
    std::vector<float>& out_positions,      // [native_horizon * tools * 3]
    std::vector<float>& out_quaternions_wxyz); // [native_horizon * tools * 4]

void compute_reference_progress(
    const std::int32_t* counts,
    std::int32_t num_seeds,
    std::int32_t num_samples,
    const SplineLayout& layout,
    std::vector<float>& out_progress);      // [num_seeds * num_samples]

void validate_tool_path(
    const float* positions,                  // [seeds, samples, tools, 3]
    const float* quaternions_wxyz,           // [seeds, samples, tools, 4]
    const float* reference_positions,        // [native_horizon, tools, 3] or [tools, 3]
    const float* reference_quaternions_wxyz, // [native_horizon, tools, 4] or [tools, 4]
    const float* progress,                   // [seeds, samples]
    const std::int32_t* counts,              // [seeds]
    const ToolPathSettings& settings,
    std::int32_t num_seeds,
    std::int32_t num_samples,
    std::int32_t num_tools,
    const SplineLayout& layout,
    std::vector<std::int32_t>& out_violation);  // [num_seeds], 0=valid, 1=violated

class TrajectoryOptimizer final {
 public:
  TrajectoryOptimizer(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const TrajectoryOptimizationConfig& config = {},
      const SceneRuntime* scene = nullptr);

  TrajectoryOptimizer(
      std::shared_ptr<SharedRobotModel> shared_model,
      ComputeBackend& backend,
      const TrajectoryOptimizationConfig& config = {},
      const SceneRuntime* scene = nullptr);

  TrajectoryOptimizationInfo info() const noexcept { return info_; }
  std::int32_t native_horizon() const noexcept { return info_.spline_layout.native_horizon; }
  const TrajectoryOptimizationConfig& config() const noexcept { return config_; }

  void set_link_collision_mask(const std::string& link_name, std::uint32_t layers);
  void set_link_collision_enabled(const std::string& link_name, bool enabled);
  bool update_links_inertial(const LinkInertialUpdates& updates, std::string& error_out);
  void set_execution_speed_scale(float scale);

  bool optimize(const TrajectoryOptimizationRequest& request, std::string& error_out);

  TrajectoryOptimizationCandidates candidates() const noexcept;
  TimeOptTrajectory timeopt_trajectory() const noexcept;

  bool validate(
      const TrajectoryValidationRequest& request,
      std::vector<std::int32_t>& out_flags,
      std::string& error_out) const;

 private:
  bool validate_impl(
      const TrajectoryValidationRequest& request,
      bool check_effort,
      std::vector<std::int32_t>& out_flags,
      std::string& error_out) const;
  const std::vector<std::uint32_t>& active_sphere_collision_mask() const noexcept;
  RobotArtifact artifact_;
  std::shared_ptr<SharedRobotModel> shared_model_;
  ComputeBackend& backend_;
  TrajectoryOptimizationConfig config_;
  const SceneRuntime* scene_ = nullptr;
  TrajectoryOptimizationInfo info_;
  std::vector<std::uint32_t> sphere_collision_mask_;
  std::unique_ptr<TrajectoryTimeOpt> timeopt_;

  // Persistent per-seed candidate buffers
  std::vector<float> cand_knots_;
  std::vector<float> cand_pos_;
  std::vector<float> cand_vel_;
  std::vector<float> cand_acc_;
  std::vector<float> cand_jerk_;
  std::vector<float> cand_dt_;
  std::vector<std::uint8_t> cand_success_;
  std::int32_t initial_iterations_ = 0;

  // Persistent selected timeopt trajectory buffers
  std::int32_t timeopt_capacity_ = 512;
  std::vector<float> to_pos_;
  std::vector<float> to_vel_;
  std::vector<float> to_acc_;
  std::vector<float> to_jerk_;
  float to_dt_ = 0.0f;
  float to_duration_ = 0.0f;
  std::int32_t to_sample_count_ = 0;
  std::vector<float> to_timing_controls_;
  std::vector<float> to_spatial_controls_;
};

}  // namespace vkrobo
