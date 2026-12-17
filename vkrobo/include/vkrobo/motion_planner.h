// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/attachment.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/grasp_collision.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/rrt.h"
#include "vkrobo/scene.h"
#include "vkrobo/spline_layout.h"
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/trajectory_seed_fitter.h"
#include "vkrobo/trajectory_types.h"

namespace vkrobo {

// Matches upstream motion_planner.h:28-39
struct MotionPlanningConfig {
  TrajectoryOptimizationConfig trajectory_optimization{};
  RrtConfig rrt{};
  bool attempt_direct_trajectory_optimization = true;
  InverseKinematicsConfig inverse_kinematics = [] {
    InverseKinematicsConfig cfg;
    cfg.cspace_rank_weight = 5.0f;
    return cfg;
  }();

  // Seed fitter & planning limits (matches MotionPlanningManifest).
  TrajectorySeedFitterConfig seed_fitter{};
  std::int32_t max_waypoints = 256;
  std::int32_t linear_phase_max_attempts = 20;
  std::int32_t linear_phase_outer_iterations = 1;
};

// Matches upstream motion_planner.h:42-50
struct MotionPlanningInfo {
  std::int32_t num_dof = 0;
  std::int32_t num_knots = 0;
  std::int32_t trajectory_steps = 0;
  std::int32_t max_rrt_path_nodes = 0;
  SplineLayout spline_layout{};
  std::int32_t native_horizon() const noexcept { return spline_layout.native_horizon; }
};

// Matches upstream motion_planner.h:67-108
struct MotionPlanningRequest {
  const float* start_position = nullptr;
  const float* goal_position = nullptr;
  const float* seed_goal_positions = nullptr;
  float* optimized_knots = nullptr;
  float* trajectory_position = nullptr;
  float* trajectory_velocity = nullptr;
  float* trajectory_acceleration = nullptr;
  float* trajectory_jerk = nullptr;
  std::uint8_t* success = nullptr;
  float* cost = nullptr;
  float* collision_cost = nullptr;
  float* trajectory_dt = nullptr;
  std::uint8_t* used_rrt = nullptr;
  std::int32_t* rrt_iterations = nullptr;
  const float* seed_start_positions = nullptr;
  const std::uint8_t* seed_valid = nullptr;
  std::int32_t* selected_seed = nullptr;

  bool attempt_direct_trajectory_optimization = true;
  bool allow_rrt = true;
  std::int32_t finetune_attempts = -1;
  float finetune_dt_scale = -1.0f;

  const float* goal_tool_positions = nullptr;
  const float* goal_tool_quaternions = nullptr;
  bool constrain_tool_path = false;
  std::array<float, 3> free_position_direction{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame = true;
  float path_position_tolerance = -1.0f;
  float path_orientation_tolerance = -1.0f;

  const float* start_velocity = nullptr;
  const float* start_acceleration = nullptr;

  bool track_waypoints = false;
  bool track_orientation = true;
  float final_position_tolerance = -1.0f;
  float final_orientation_tolerance = -1.0f;
  std::int32_t outer_iterations = 1;
};

// Matches upstream motion_planner.h:122-159
struct PoseMotionPlanningRequest {
  const float* goal_positions = nullptr;
  const float* goal_quaternions = nullptr;
  const float* current_position = nullptr;
  const float* ik_seed_positions = nullptr;
  float* optimized_knots = nullptr;
  float* trajectory_position = nullptr;
  float* trajectory_velocity = nullptr;
  float* trajectory_acceleration = nullptr;
  float* trajectory_jerk = nullptr;
  std::uint8_t* success = nullptr;
  float* cost = nullptr;
  float* collision_cost = nullptr;
  float* trajectory_dt = nullptr;
  std::uint8_t* used_rrt = nullptr;
  std::int32_t* rrt_iterations = nullptr;

  float* selected_goal_position = nullptr;
  float* position_error = nullptr;
  float* orientation_error = nullptr;
  std::int32_t* selected_seed = nullptr;
  std::int32_t* planning_attempts = nullptr;

  std::int32_t max_attempts = 20;
  std::int32_t enable_graph_attempt = 1;
  std::int32_t finetune_attempts = 1;
  float finetune_dt_scale = 0.6f;

  bool constrain_tool_path = false;
  std::array<float, 3> free_position_direction{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame = true;
  float path_position_tolerance = -1.0f;
  float path_orientation_tolerance = -1.0f;

  const float* current_velocity = nullptr;
  const float* current_acceleration = nullptr;
  std::int32_t outer_iterations = 1;
};

// Matches upstream motion_planner.h:170-182
struct WaypointMotionPlanningRequest {
  PoseMotionPlanningRequest motion{};
  const float* positions = nullptr;
  const float* quaternions = nullptr;
  std::int32_t num_waypoints = 0;
  float path_position_tolerance = 0.05f;
  float path_orientation_tolerance = 0.261799388f;
  float final_position_tolerance = 0.005f;
  float final_orientation_tolerance = 0.05f;
  bool track_orientation = true;
  std::int32_t outer_iterations = 4;
};

// Matches upstream motion_planner.h:188-194
enum class GraspPlanningStatus : std::int32_t {
  kSuccess = 0,
  kGoalsetUnreachable = 1,
  kApproachFailed = 2,
  kGraspFailed = 3,
  kLiftFailed = 4,
};

// Matches upstream motion_planner.h:197-217
struct GraspPhaseOutput {
  float* optimized_knots = nullptr;
  float* trajectory_position = nullptr;
  float* trajectory_velocity = nullptr;
  float* trajectory_acceleration = nullptr;
  float* trajectory_jerk = nullptr;
  std::uint8_t* success = nullptr;
  float* cost = nullptr;
  float* collision_cost = nullptr;
  float* trajectory_dt = nullptr;
  std::uint8_t* used_rrt = nullptr;
  std::int32_t* rrt_iterations = nullptr;
  std::int32_t* selected_seed = nullptr;
  std::int32_t* planning_attempts = nullptr;
  float* spatial_controls = nullptr;
  float* timing_controls = nullptr;
  float* timeopt_duration = nullptr;
};

// Matches upstream motion_planner.h:250-301
struct GraspPlanningRequest {
  GraspCollisionPolicy collision_policy{};
  const float* grasp_positions = nullptr;    // [num_tool_frames, num_grasps, 3]
  const float* grasp_quaternions = nullptr;  // [num_tool_frames, num_grasps, 4] (wxyz)
  const float* current_position = nullptr;   // [num_dof]
  std::int32_t num_grasps = 1;

  GraspPhaseOutput approach{};
  GraspPhaseOutput grasp{};
  GraspPhaseOutput lift{};

  std::uint8_t* success = nullptr;
  std::uint8_t* goalset_success = nullptr;
  std::int32_t* goalset_index = nullptr;
  float* selected_grasp_configuration = nullptr;  // optional [num_dof]
  float* goalset_position_error = nullptr;
  float* goalset_orientation_error = nullptr;
  float* goalset_collision_cost = nullptr;

  CartesianAxis grasp_approach_axis = CartesianAxis::kZ;
  float grasp_approach_offset = -0.15f;
  bool grasp_approach_in_tool_frame = true;
  CartesianAxis grasp_lift_axis = CartesianAxis::kZ;
  float grasp_lift_offset = -0.15f;
  bool grasp_lift_in_tool_frame = true;

  bool plan_approach_to_grasp = true;
  bool plan_grasp_to_lift = true;
  bool use_default_collision_links = true;
  std::vector<std::string> disable_collision_links;
  bool use_trajopt_for_goalset_selection = false;
  bool use_double_pass_trajopt_for_constrained_phases = false;

  const float* current_velocity = nullptr;
  const float* current_acceleration = nullptr;
  std::vector<LinkInertialUpdates> phase_inertial_updates;
  std::vector<float> phase_execution_speed_scales;

  float grasp_path_position_tolerance = 0.02f;
  float grasp_path_orientation_tolerance = 0.174532925f;
  float lift_path_position_tolerance = 0.02f;
  float lift_path_orientation_tolerance = 0.174532925f;
};

// Integrated MotionPlanner combining InverseKinematics, RrtPlanner, TrajectorySeedFitter,
// TrajectoryOptimizer, and GraspCollisionScope over a SharedRobotModel.
class MotionPlanner final {
 public:
  MotionPlanner(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const MotionPlanningConfig& config = {},
      const SceneRuntime* scene = nullptr);

  MotionPlanningInfo info() const noexcept { return info_; }
  std::int32_t native_horizon() const noexcept { return info_.spline_layout.native_horizon; }
  const MotionPlanningConfig& config() const noexcept { return config_; }
  std::shared_ptr<SharedRobotModel> shared_model() const noexcept { return model_; }
  ComputeBackend& backend() const noexcept { return backend_; }
  const SceneRuntime* scene() const noexcept { return scene_; }

  double last_rrt_time() const noexcept { return last_rrt_time_seconds_; }
  double last_ik_time() const noexcept { return last_ik_time_seconds_; }
  std::int32_t last_rrt_calls() const noexcept { return last_rrt_calls_; }

  std::int32_t attachment_sphere_capacity(const std::string& link_name) const;
  void attach_object(const SphereAttachment& attachment);
  void detach_object(const std::string& link_name = "attached_object");
  void set_link_collision_mask(const std::string& link_name, std::uint32_t layers);
  void set_collision_mask(std::uint32_t layers);
  void update_link_inertial(const LinkInertialUpdate& update);
  void update_links_inertial(const LinkInertialUpdates& updates);

  bool plan(const MotionPlanningRequest& request, std::string& error_out) const;
  bool plan_pose(const PoseMotionPlanningRequest& request, std::string& error_out) const;
  bool plan_pose_waypoints(const WaypointMotionPlanningRequest& request, std::string& error_out) const;
  GraspPlanningStatus plan_grasp(const GraspPlanningRequest& request, std::string& error_out) const;

  TrajectoryOptimizationCandidates candidates() const noexcept;
  TimeOptTrajectory timeopt_trajectory() const noexcept;
  void set_execution_speed_scale(float scale);
  bool validate(
      const TrajectoryValidationRequest& request,
      std::vector<std::int32_t>& out_flags,
      std::string& error_out) const;

  std::unique_ptr<InverseKinematics> create_inverse_kinematics(
      const InverseKinematicsConfig& config) const;

 private:
  bool plan_impl(
      const MotionPlanningRequest& request,
      bool activate_repaired_seeds,
      std::string& error_out) const;

  bool plan_pose_impl(
      const PoseMotionPlanningRequest& request,
      const WaypointMotionPlanningRequest* waypoints,
      const std::vector<float>* waypoint_ref_pos,
      const std::vector<float>* waypoint_ref_quat,
      std::string& error_out) const;

  bool plan_linear_phase(
      const float* start_pos,
      const float* start_vel,
      const float* start_acc,
      const float* goal_tool_pos,
      const float* goal_tool_quat,
      float pos_tol,
      float ori_tol,
      std::int32_t finetune_attempts,
      const GraspPhaseOutput& out,
      std::string& error_out) const;

  std::shared_ptr<SharedRobotModel> model_;
  ComputeBackend& backend_;
  MotionPlanningConfig config_;
  const SceneRuntime* scene_ = nullptr;
  MotionPlanningInfo info_{};

  std::unique_ptr<InverseKinematics> ik_;
  std::unique_ptr<InverseKinematics> grasp_ik_;
  std::unique_ptr<RrtPlanner> rrt_;
  std::unique_ptr<TrajectorySeedFitter> seed_fitter_;
  std::unique_ptr<TrajectoryOptimizer> trajopt_;

  mutable double last_rrt_time_seconds_ = 0.0;
  mutable double last_ik_time_seconds_ = 0.0;
  mutable std::int32_t last_rrt_calls_ = 0;
};

}  // namespace vkrobo
