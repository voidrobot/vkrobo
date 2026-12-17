// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 motion_planner_runtime.cpp and kernels/motion.py.
#include "vkrobo/motion_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace vkrobo {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Arc-length polyline resampling (matches kernels/motion.py:42-100).
void resample_rrt_path(
    const float* rrt_path,  // [max_nodes, D]
    std::int32_t count,
    std::int32_t D,
    std::int32_t out_steps,
    float* out_dense) {  // [out_steps, D]
  const std::int32_t n = std::max<std::int32_t>(2, count);
  std::vector<float> cum(static_cast<std::size_t>(n), 0.0f);
  for (std::int32_t i = 1; i < n; ++i) {
    float s2 = 0.0f;
    for (std::int32_t j = 0; j < D; ++j) {
      const float d = rrt_path[static_cast<std::size_t>(i) * D + j] -
                      rrt_path[static_cast<std::size_t>(i - 1) * D + j];
      s2 += d * d;
    }
    cum[static_cast<std::size_t>(i)] = cum[static_cast<std::size_t>(i - 1)] + std::sqrt(s2);
  }
  const float total = cum.back();
  if (!(total > 1.0e-12f)) {
    for (std::int32_t s = 0; s < out_steps; ++s) {
      const float alpha = (out_steps > 1) ? static_cast<float>(s) / static_cast<float>(out_steps - 1) : 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        out_dense[static_cast<std::size_t>(s) * D + j] =
            rrt_path[j] + alpha * (rrt_path[static_cast<std::size_t>(n - 1) * D + j] - rrt_path[j]);
      }
    }
    return;
  }

  for (std::int32_t s = 0; s < out_steps; ++s) {
    const float target =
        (out_steps > 1) ? (static_cast<float>(s) / static_cast<float>(out_steps - 1)) * total : 0.0f;
    std::int32_t seg = 0;
    while (seg + 1 < n - 1 && cum[static_cast<std::size_t>(seg + 1)] < target) {
      ++seg;
    }
    const float seg_len = cum[static_cast<std::size_t>(seg + 1)] - cum[static_cast<std::size_t>(seg)];
    const float t = (seg_len > 1.0e-12f)
                        ? std::clamp((target - cum[static_cast<std::size_t>(seg)]) / seg_len, 0.0f, 1.0f)
                        : 0.0f;
    for (std::int32_t j = 0; j < D; ++j) {
      const float a = rrt_path[static_cast<std::size_t>(seg) * D + j];
      const float b = rrt_path[static_cast<std::size_t>(seg + 1) * D + j];
      out_dense[static_cast<std::size_t>(s) * D + j] = a + t * (b - a);
    }
  }
}

void write_motion_failure(const MotionPlanningRequest& req) {
  if (req.success != nullptr) *req.success = 0u;
  if (req.used_rrt != nullptr) *req.used_rrt = 0u;
  if (req.rrt_iterations != nullptr) *req.rrt_iterations = 0;
  if (req.cost != nullptr) *req.cost = std::numeric_limits<float>::infinity();
  if (req.collision_cost != nullptr) *req.collision_cost = std::numeric_limits<float>::infinity();
  if (req.trajectory_dt != nullptr) *req.trajectory_dt = std::numeric_limits<float>::infinity();
  if (req.selected_seed != nullptr) *req.selected_seed = -1;
}

void write_pose_failure(const PoseMotionPlanningRequest& req, std::int32_t attempts) {
  if (req.success != nullptr) *req.success = 0u;
  if (req.used_rrt != nullptr) *req.used_rrt = 0u;
  if (req.rrt_iterations != nullptr) *req.rrt_iterations = 0;
  if (req.cost != nullptr) *req.cost = std::numeric_limits<float>::infinity();
  if (req.collision_cost != nullptr) *req.collision_cost = std::numeric_limits<float>::infinity();
  if (req.trajectory_dt != nullptr) *req.trajectory_dt = std::numeric_limits<float>::infinity();
  if (req.position_error != nullptr) *req.position_error = std::numeric_limits<float>::infinity();
  if (req.orientation_error != nullptr) *req.orientation_error = std::numeric_limits<float>::infinity();
  if (req.selected_seed != nullptr) *req.selected_seed = -1;
  if (req.planning_attempts != nullptr) *req.planning_attempts = attempts;
}

bool validate_phase_output_ptrs(const GraspPhaseOutput& out, std::string& err) {
  if (out.optimized_knots == nullptr || out.trajectory_position == nullptr ||
      out.trajectory_velocity == nullptr || out.trajectory_acceleration == nullptr ||
      out.trajectory_jerk == nullptr || out.success == nullptr || out.cost == nullptr ||
      out.collision_cost == nullptr || out.trajectory_dt == nullptr || out.used_rrt == nullptr ||
      out.rrt_iterations == nullptr) {
    err = "MotionPlanner::plan_grasp: null required pointer in GraspPhaseOutput";
    return false;
  }
  return true;
}

void zero_phase_output(const GraspPhaseOutput& out, std::int32_t num_knots, std::int32_t num_dof) {
  if (out.success != nullptr) *out.success = 0u;
  if (out.used_rrt != nullptr) *out.used_rrt = 0u;
  if (out.rrt_iterations != nullptr) *out.rrt_iterations = 0;
  if (out.selected_seed != nullptr) *out.selected_seed = -1;
  if (out.planning_attempts != nullptr) *out.planning_attempts = 0;
  if (out.cost != nullptr) *out.cost = std::numeric_limits<float>::infinity();
  if (out.collision_cost != nullptr) *out.collision_cost = std::numeric_limits<float>::infinity();
  if (out.trajectory_dt != nullptr) *out.trajectory_dt = std::numeric_limits<float>::infinity();
  if (out.spatial_controls != nullptr) {
    std::fill_n(out.spatial_controls, static_cast<std::size_t>(num_knots + 6) * num_dof, 0.0f);
  }
  if (out.timing_controls != nullptr) {
    std::fill_n(out.timing_controls, static_cast<std::size_t>(kTimeOptControlCount), 0.0f);
  }
  if (out.timeopt_duration != nullptr) *out.timeopt_duration = 0.0f;
}

void copy_timeopt_to_phase(
    const TimeOptTrajectory& to,
    const GraspPhaseOutput& out,
    std::int32_t num_knots,
    std::int32_t num_dof) {
  if (out.spatial_controls != nullptr && to.spatial_controls != nullptr) {
    std::copy_n(to.spatial_controls, static_cast<std::size_t>(num_knots + 6) * num_dof, out.spatial_controls);
  }
  if (out.timing_controls != nullptr && to.timing_controls != nullptr) {
    std::copy_n(to.timing_controls, static_cast<std::size_t>(to.num_timing_controls), out.timing_controls);
  }
  if (out.timeopt_duration != nullptr && to.duration != nullptr) {
    *out.timeopt_duration = *to.duration;
  }
}

}  // namespace

MotionPlanner::MotionPlanner(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const MotionPlanningConfig& config,
    const SceneRuntime* scene)
    : model_(std::make_shared<SharedRobotModel>(artifact, &backend)),
      backend_(backend),
      config_(config),
      scene_(scene) {
  if (config_.trajectory_optimization.num_seeds <= 0) {
    throw std::invalid_argument("MotionPlanner: trajectory_optimization.num_seeds must be > 0");
  }
  if (config_.rrt.max_plans < config_.trajectory_optimization.num_seeds) {
    throw std::invalid_argument("MotionPlanner: rrt.max_plans must be >= trajectory_optimization.num_seeds");
  }
  if (config_.inverse_kinematics.num_seeds < config_.trajectory_optimization.num_seeds) {
    throw std::invalid_argument(
        "MotionPlanner: inverse_kinematics.num_seeds must be >= trajectory_optimization.num_seeds");
  }

  ik_ = std::make_unique<InverseKinematics>(model_, backend_, config_.inverse_kinematics, scene_);
  grasp_ik_ = std::make_unique<InverseKinematics>(model_, backend_, config_.inverse_kinematics, scene_);
  rrt_ = std::make_unique<RrtPlanner>(model_, backend_, config_.rrt, scene_);
  trajopt_ = std::make_unique<TrajectoryOptimizer>(
      model_, backend_, config_.trajectory_optimization, scene_);

  const auto to_info = trajopt_->info();
  TrajectorySeedFitterConfig sf_cfg = config_.seed_fitter;
  sf_cfg.num_seeds = config_.trajectory_optimization.num_seeds;
  sf_cfg.num_knots = to_info.num_knots;
  sf_cfg.degree = to_info.spline_layout.degree;
  sf_cfg.interpolation_steps = config_.trajectory_optimization.interpolation_steps;
  sf_cfg.trajectory_dt = config_.trajectory_optimization.trajectory_dt;
  seed_fitter_ = std::make_unique<TrajectorySeedFitter>(model_->artifact(), backend_, sf_cfg);

  info_.num_dof = to_info.num_dof;
  info_.num_knots = to_info.num_knots;
  info_.trajectory_steps = to_info.trajectory_steps;
  info_.max_rrt_path_nodes = rrt_->info().max_path_nodes;
  info_.spline_layout = to_info.spline_layout;
}

std::int32_t MotionPlanner::attachment_sphere_capacity(const std::string& link_name) const {
  return model_->attachment_sphere_capacity(link_name);
}

void MotionPlanner::attach_object(const SphereAttachment& attachment) {
  model_->attach_object(attachment);
}

void MotionPlanner::detach_object(const std::string& link_name) {
  model_->detach_object(link_name);
}

void MotionPlanner::set_link_collision_mask(const std::string& link_name, std::uint32_t layers) {
  model_->set_link_collision_mask(link_name, layers);
}

void MotionPlanner::set_collision_mask(std::uint32_t layers) {
  model_->set_collision_mask(layers);
}

void MotionPlanner::update_link_inertial(const LinkInertialUpdate& update) {
  update_links_inertial(LinkInertialUpdates{update});
}

void MotionPlanner::update_links_inertial(const LinkInertialUpdates& updates) {
  model_->update_links_inertial(updates);
  std::string err;
  if (!trajopt_->update_links_inertial(updates, err)) {
    throw std::runtime_error(err);
  }
}

TrajectoryOptimizationCandidates MotionPlanner::candidates() const noexcept {
  return trajopt_->candidates();
}

TimeOptTrajectory MotionPlanner::timeopt_trajectory() const noexcept {
  return trajopt_->timeopt_trajectory();
}

void MotionPlanner::set_execution_speed_scale(float scale) {
  trajopt_->set_execution_speed_scale(scale);
  config_.trajectory_optimization.execution_speed_scale = scale;
}

bool MotionPlanner::validate(
    const TrajectoryValidationRequest& request,
    std::vector<std::int32_t>& out_flags,
    std::string& error_out) const {
  return trajopt_->validate(request, out_flags, error_out);
}

std::unique_ptr<InverseKinematics> MotionPlanner::create_inverse_kinematics(
    const InverseKinematicsConfig& cfg) const {
  return std::make_unique<InverseKinematics>(model_, backend_, cfg, scene_);
}

bool MotionPlanner::plan(const MotionPlanningRequest& request, std::string& error_out) const {
  if (request.outer_iterations <= 0) {
    error_out = "MotionPlanner::plan: outer_iterations must be > 0";
    return false;
  }
  if (request.start_position == nullptr || request.goal_position == nullptr ||
      request.optimized_knots == nullptr || request.trajectory_position == nullptr ||
      request.trajectory_velocity == nullptr || request.trajectory_acceleration == nullptr ||
      request.trajectory_jerk == nullptr || request.success == nullptr ||
      request.cost == nullptr || request.collision_cost == nullptr ||
      request.trajectory_dt == nullptr || request.used_rrt == nullptr ||
      request.rrt_iterations == nullptr) {
    error_out = "MotionPlanner::plan: null required pointer";
    return false;
  }
  last_ik_time_seconds_ = 0.0;
  last_rrt_time_seconds_ = 0.0;
  last_rrt_calls_ = 0;
  rrt_->reset_seed();

  return plan_impl(request, /*activate_repaired_seeds=*/false, error_out);
}

bool MotionPlanner::plan_impl(
    const MotionPlanningRequest& req,
    bool activate_repaired_seeds,
    std::string& error_out) const {
  const std::int32_t S = config_.trajectory_optimization.num_seeds;
  const std::int32_t D = info_.num_dof;
  const std::int32_t K = info_.num_knots;
  const std::int32_t H = info_.trajectory_steps;
  const std::int32_t N_rrt = info_.max_rrt_path_nodes;

  // Resolve per-seed starts and goals
  std::vector<float> seed_starts(static_cast<std::size_t>(S) * D, 0.0f);
  std::vector<float> seed_goals(static_cast<std::size_t>(S) * D, 0.0f);
  for (std::int32_t s = 0; s < S; ++s) {
    const bool valid = (req.seed_valid == nullptr || req.seed_valid[s] != 0u);
    const float* sp = (valid && req.seed_start_positions != nullptr)
                          ? (req.seed_start_positions + static_cast<std::size_t>(s) * D)
                          : req.start_position;
    const float* gp = (valid && req.seed_goal_positions != nullptr)
                          ? (req.seed_goal_positions + static_cast<std::size_t>(s) * D)
                          : req.goal_position;
    std::copy_n(sp, D, seed_starts.data() + static_cast<std::size_t>(s) * D);
    std::copy_n(gp, D, seed_goals.data() + static_cast<std::size_t>(s) * D);
  }

  std::vector<float> start_vel(static_cast<std::size_t>(S) * D, 0.0f);
  std::vector<float> start_acc(static_cast<std::size_t>(S) * D, 0.0f);
  if (req.start_velocity != nullptr) {
    for (std::int32_t s = 0; s < S; ++s) {
      std::copy_n(req.start_velocity, D, start_vel.data() + static_cast<std::size_t>(s) * D);
    }
  }
  if (req.start_acceleration != nullptr) {
    for (std::int32_t s = 0; s < S; ++s) {
      std::copy_n(req.start_acceleration, D, start_acc.data() + static_cast<std::size_t>(s) * D);
    }
  }

  auto fit_dense_seeds = [&](const std::vector<float>& dense_paths,
                             std::vector<float>& fitted_knots,
                             std::vector<float>& fitted_dt) -> bool {
    fitted_knots.assign(static_cast<std::size_t>(S) * K * D, 0.0f);
    fitted_dt.assign(static_cast<std::size_t>(S), config_.trajectory_optimization.trajectory_dt);
    TrajectorySeedFitterRequest sf_req{};
    sf_req.target_position = dense_paths.data();
    sf_req.start_position = seed_starts.data();
    sf_req.start_velocity = start_vel.data();
    sf_req.start_acceleration = start_acc.data();
    sf_req.goal_position = seed_goals.data();
    sf_req.fitted_knots = fitted_knots.data();
    sf_req.required_dt = fitted_dt.data();
    return seed_fitter_->fit(sf_req, error_out);
  };

  auto run_trajopt = [&](const std::vector<float>& seed_knots,
                         std::int32_t& out_sel_seed) -> bool {
    TrajectoryOptimizationRequest to_req{};
    to_req.start_position = req.start_position;
    to_req.goal_position = req.goal_position;
    to_req.seed_knots = seed_knots.data();
    to_req.seed_start_positions = seed_starts.data();
    to_req.seed_goal_positions = seed_goals.data();
    to_req.seed_valid = activate_repaired_seeds ? nullptr : req.seed_valid;
    to_req.optimized_knots = req.optimized_knots;
    to_req.trajectory_position = req.trajectory_position;
    to_req.trajectory_velocity = req.trajectory_velocity;
    to_req.trajectory_acceleration = req.trajectory_acceleration;
    to_req.trajectory_jerk = req.trajectory_jerk;
    to_req.success = req.success;
    to_req.cost = req.cost;
    to_req.collision_cost = req.collision_cost;
    to_req.trajectory_dt = req.trajectory_dt;
    to_req.selected_seed = &out_sel_seed;
    to_req.finetune_attempts = req.finetune_attempts;
    to_req.finetune_dt_scale = req.finetune_dt_scale;
    to_req.goal_tool_positions = req.goal_tool_positions;
    to_req.goal_tool_quaternions = req.goal_tool_quaternions;
    to_req.constrain_tool_path = req.constrain_tool_path;
    to_req.free_position_direction = req.free_position_direction;
    to_req.direction_in_goal_frame = req.direction_in_goal_frame;
    to_req.path_position_tolerance = req.path_position_tolerance;
    to_req.path_orientation_tolerance = req.path_orientation_tolerance;
    to_req.start_velocity = req.start_velocity;
    to_req.start_acceleration = req.start_acceleration;
    to_req.track_waypoints = req.track_waypoints;
    to_req.track_orientation = req.track_orientation;
    to_req.final_position_tolerance = req.final_position_tolerance;
    to_req.final_orientation_tolerance = req.final_orientation_tolerance;
    to_req.outer_iterations = req.outer_iterations;
    return trajopt_->optimize(to_req, error_out);
  };

  // Build linear dense paths for direct attempt (and fallback for failed RRT seeds)
  std::vector<float> linear_dense(static_cast<std::size_t>(S) * H * D, 0.0f);
  for (std::int32_t s = 0; s < S; ++s) {
    const float* sp = seed_starts.data() + static_cast<std::size_t>(s) * D;
    const float* gp = seed_goals.data() + static_cast<std::size_t>(s) * D;
    for (std::int32_t t = 0; t < H; ++t) {
      const float alpha = (H > 1) ? static_cast<float>(t) / static_cast<float>(H - 1) : 0.0f;
      float* dst = linear_dense.data() + (static_cast<std::size_t>(s) * H + t) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        dst[j] = sp[j] + alpha * (gp[j] - sp[j]);
      }
    }
  }

  // Step A & B: Direct TrajOpt
  if (config_.attempt_direct_trajectory_optimization && req.attempt_direct_trajectory_optimization) {
    std::vector<float> fitted_knots, fitted_dt;
    if (!fit_dense_seeds(linear_dense, fitted_knots, fitted_dt)) return false;
    std::int32_t sel_seed = -1;
    if (!run_trajopt(fitted_knots, sel_seed)) return false;
    if (req.selected_seed != nullptr) *req.selected_seed = sel_seed;
    if (*req.success != 0u) {
      *req.used_rrt = 0u;
      *req.rrt_iterations = 0;
      return true;
    }
  }

  // Step C: RRT Gate
  if (!req.allow_rrt) {
    write_motion_failure(req);
    return true;
  }

  // Step D: RRT Fallback
  std::vector<float> rrt_paths(static_cast<std::size_t>(S) * N_rrt * D, 0.0f);
  std::vector<std::int32_t> rrt_counts(static_cast<std::size_t>(S), 0);
  std::vector<std::uint8_t> rrt_success(static_cast<std::size_t>(S), 0u);
  std::vector<std::int32_t> rrt_iters(static_cast<std::size_t>(S), 0);

  RrtRequest rrt_req{};
  rrt_req.start_position = seed_starts.data();
  rrt_req.goal_position = seed_goals.data();
  rrt_req.path = rrt_paths.data();
  rrt_req.path_count = rrt_counts.data();
  rrt_req.success = rrt_success.data();
  rrt_req.iterations = rrt_iters.data();
  rrt_req.num_plans = S;
  rrt_req.plan_valid = req.seed_valid;

  const auto t0 = std::chrono::steady_clock::now();
  const bool rrt_ok = rrt_->plan(rrt_req, error_out);
  const auto t1 = std::chrono::steady_clock::now();
  last_rrt_time_seconds_ += std::chrono::duration<double>(t1 - t0).count();
  ++last_rrt_calls_;
  if (!rrt_ok) return false;

  const bool any_rrt = std::any_of(rrt_success.begin(), rrt_success.end(), [](std::uint8_t v) { return v != 0u; });
  if (!any_rrt) {
    write_motion_failure(req);
    return true;
  }

  // Step E: Arc-length resample RRT paths -> fit B-Spline seed knots
  std::vector<float> rrt_dense = linear_dense;
  for (std::int32_t s = 0; s < S; ++s) {
    if (rrt_success[static_cast<std::size_t>(s)] != 0u && rrt_counts[static_cast<std::size_t>(s)] >= 2) {
      resample_rrt_path(
          rrt_paths.data() + static_cast<std::size_t>(s) * N_rrt * D,
          rrt_counts[static_cast<std::size_t>(s)],
          D,
          H,
          rrt_dense.data() + static_cast<std::size_t>(s) * H * D);
    }
  }

  std::vector<float> rrt_knots, rrt_dt;
  if (!fit_dense_seeds(rrt_dense, rrt_knots, rrt_dt)) return false;

  // Step F: RRT-seeded TrajOpt
  std::int32_t sel_seed = -1;
  if (!run_trajopt(rrt_knots, sel_seed)) return false;
  if (req.selected_seed != nullptr) *req.selected_seed = sel_seed;
  if (sel_seed >= 0 && sel_seed < S) {
    *req.used_rrt = rrt_success[static_cast<std::size_t>(sel_seed)];
    *req.rrt_iterations = rrt_iters[static_cast<std::size_t>(sel_seed)];
  } else {
    *req.used_rrt = 0u;
    *req.rrt_iterations = 0;
  }
  return true;
}

bool MotionPlanner::plan_pose(const PoseMotionPlanningRequest& request, std::string& error_out) const {
  return plan_pose_impl(request, nullptr, nullptr, nullptr, error_out);
}

bool MotionPlanner::plan_pose_impl(
    const PoseMotionPlanningRequest& req,
    const WaypointMotionPlanningRequest* waypoints,
    const std::vector<float>* waypoint_ref_pos,
    const std::vector<float>* waypoint_ref_quat,
    std::string& error_out) const {
  if (req.outer_iterations <= 0 || req.max_attempts <= 0 || req.enable_graph_attempt < 0 ||
      req.finetune_attempts < 0 || !(req.finetune_dt_scale > 0.0f && req.finetune_dt_scale <= 1.0f)) {
    error_out = "MotionPlanner::plan_pose: invalid attempt/finetune parameters";
    return false;
  }
  if (req.goal_positions == nullptr || req.goal_quaternions == nullptr ||
      req.current_position == nullptr || req.optimized_knots == nullptr ||
      req.trajectory_position == nullptr || req.trajectory_velocity == nullptr ||
      req.trajectory_acceleration == nullptr || req.trajectory_jerk == nullptr ||
      req.success == nullptr || req.cost == nullptr || req.collision_cost == nullptr ||
      req.trajectory_dt == nullptr || req.used_rrt == nullptr || req.rrt_iterations == nullptr) {
    error_out = "MotionPlanner::plan_pose: null required pointer";
    return false;
  }

  last_ik_time_seconds_ = 0.0;
  last_rrt_time_seconds_ = 0.0;
  last_rrt_calls_ = 0;
  rrt_->reset_seed();

  const std::int32_t S = config_.trajectory_optimization.num_seeds;
  const std::int32_t D = info_.num_dof;
  const std::int32_t T = model_->artifact().num_tool_frames;
  const std::int32_t lm_seeds =
      (config_.inverse_kinematics.lm_num_seeds > 0)
          ? config_.inverse_kinematics.lm_num_seeds
          : config_.inverse_kinematics.num_seeds;

  IkSolveResult ik_res{};
  std::vector<std::uint8_t> ik_valid(static_cast<std::size_t>(S), 0u);
  bool has_reusable_ik = false;
  std::int32_t ik_solve_index = 0;
  std::int32_t completed_attempts = 0;

  for (std::int32_t attempt = 0; attempt < req.max_attempts; ++attempt) {
    completed_attempts = attempt + 1;
    const bool reuse_ik = (attempt == req.enable_graph_attempt && has_reusable_ik);

    if (!reuse_ik) {
      IkSolveRequest ik_req{};
      ik_req.goal_positions.assign(req.goal_positions, req.goal_positions + static_cast<std::size_t>(T) * 3u);
      ik_req.goal_quaternions_wxyz.assign(
          req.goal_quaternions, req.goal_quaternions + static_cast<std::size_t>(T) * 4u);
      ik_req.current_positions.assign(req.current_position, req.current_position + D);
      if (req.ik_seed_positions != nullptr) {
        ik_req.seed_positions.assign(
            req.ik_seed_positions, req.ik_seed_positions + static_cast<std::size_t>(lm_seeds) * D);
      }
      ik_req.batch_size = 1;
      ik_req.num_goalset = 1;
      ik_req.num_solutions = S;
      ik_req.track_orientation = (waypoints == nullptr || waypoints->track_orientation);
      ik_req.seed_offset =
          (req.ik_seed_positions == nullptr) ? ik_solve_index * std::max<std::int32_t>(1, lm_seeds - 1) : 0;
      ++ik_solve_index;

      const auto t0 = std::chrono::steady_clock::now();
      const bool ik_ok = ik_->solve(ik_req, scene_, ik_res, error_out);
      const auto t1 = std::chrono::steady_clock::now();
      last_ik_time_seconds_ += std::chrono::duration<double>(t1 - t0).count();
      if (!ik_ok) return false;

      // Apply waypoint terminal filter (chord/quaternion error convention: 2*sin(tol/2))
      ik_valid = ik_res.success;
      if (waypoints != nullptr) {
        const float ori_chord_tol = 2.0f * std::sin(0.5f * waypoints->final_orientation_tolerance);
        for (std::int32_t s = 0; s < S; ++s) {
          if (ik_valid[static_cast<std::size_t>(s)] == 0u) continue;
          const float pe = ik_res.position_errors[static_cast<std::size_t>(s)];
          const float oe = ik_res.orientation_errors[static_cast<std::size_t>(s)];
          if (!std::isfinite(pe) || pe > waypoints->final_position_tolerance ||
              (waypoints->track_orientation && (!std::isfinite(oe) || oe > ori_chord_tol))) {
            ik_valid[static_cast<std::size_t>(s)] = 0u;
          }
        }
      }

      std::int32_t first_valid = -1;
      for (std::int32_t s = 0; s < S; ++s) {
        if (ik_valid[static_cast<std::size_t>(s)] != 0u) {
          first_valid = s;
          break;
        }
      }
      if (first_valid < 0) {
        has_reusable_ik = false;
        continue;
      }

      // Repair failed seeds from first_valid (motion_planner_runtime.cpp:1700-1719)
      for (std::int32_t s = 0; s < S; ++s) {
        if (ik_valid[static_cast<std::size_t>(s)] != 0u) continue;
        std::copy_n(
            ik_res.solutions.data() + static_cast<std::size_t>(first_valid) * D,
            D,
            ik_res.solutions.data() + static_cast<std::size_t>(s) * D);
        ik_res.position_errors[static_cast<std::size_t>(s)] =
            ik_res.position_errors[static_cast<std::size_t>(first_valid)];
        ik_res.orientation_errors[static_cast<std::size_t>(s)] =
            ik_res.orientation_errors[static_cast<std::size_t>(first_valid)];
        ik_res.collision_costs[static_cast<std::size_t>(s)] =
            ik_res.collision_costs[static_cast<std::size_t>(first_valid)];
      }
      has_reusable_ik = (attempt + 1 == req.enable_graph_attempt);
    }

    std::int32_t first_valid = 0;
    for (std::int32_t s = 0; s < S; ++s) {
      if (ik_valid[static_cast<std::size_t>(s)] != 0u) {
        first_valid = s;
        break;
      }
    }

    MotionPlanningRequest mreq{};
    mreq.start_position = req.current_position;
    mreq.goal_position = ik_res.solutions.data() + static_cast<std::size_t>(first_valid) * D;
    mreq.seed_goal_positions = ik_res.solutions.data();
    mreq.seed_valid = ik_valid.data();
    mreq.optimized_knots = req.optimized_knots;
    mreq.trajectory_position = req.trajectory_position;
    mreq.trajectory_velocity = req.trajectory_velocity;
    mreq.trajectory_acceleration = req.trajectory_acceleration;
    mreq.trajectory_jerk = req.trajectory_jerk;
    mreq.success = req.success;
    mreq.cost = req.cost;
    mreq.collision_cost = req.collision_cost;
    mreq.trajectory_dt = req.trajectory_dt;
    mreq.used_rrt = req.used_rrt;
    mreq.rrt_iterations = req.rrt_iterations;
    std::int32_t sel_seed = -1;
    mreq.selected_seed = &sel_seed;
    mreq.attempt_direct_trajectory_optimization = (attempt < req.enable_graph_attempt);
    mreq.allow_rrt = (attempt >= req.enable_graph_attempt);
    mreq.finetune_attempts = req.finetune_attempts;
    mreq.finetune_dt_scale = req.finetune_dt_scale;
    mreq.goal_tool_positions = req.goal_positions;
    mreq.goal_tool_quaternions = req.goal_quaternions;
    mreq.constrain_tool_path = req.constrain_tool_path;
    mreq.free_position_direction = req.free_position_direction;
    mreq.direction_in_goal_frame = req.direction_in_goal_frame;
    mreq.path_position_tolerance = req.path_position_tolerance;
    mreq.path_orientation_tolerance = req.path_orientation_tolerance;
    mreq.start_velocity = req.current_velocity;
    mreq.start_acceleration = req.current_acceleration;
    mreq.outer_iterations = req.outer_iterations;

    if (waypoints != nullptr && waypoint_ref_pos != nullptr && waypoint_ref_quat != nullptr) {
      mreq.track_waypoints = true;
      mreq.track_orientation = waypoints->track_orientation;
      mreq.goal_tool_positions = waypoint_ref_pos->data();
      mreq.goal_tool_quaternions = waypoint_ref_quat->data();
      mreq.path_position_tolerance = waypoints->path_position_tolerance;
      mreq.path_orientation_tolerance = waypoints->path_orientation_tolerance;
      mreq.final_position_tolerance = waypoints->final_position_tolerance;
      mreq.final_orientation_tolerance = waypoints->final_orientation_tolerance;
      mreq.allow_rrt = false;
    }

    if (!plan_impl(mreq, /*activate_repaired_seeds=*/true, error_out)) return false;

    if (*req.success != 0u && sel_seed >= 0 && sel_seed < S) {
      if (req.selected_seed != nullptr) *req.selected_seed = sel_seed;
      if (req.planning_attempts != nullptr) *req.planning_attempts = completed_attempts;
      if (req.position_error != nullptr) {
        *req.position_error = ik_res.position_errors[static_cast<std::size_t>(sel_seed)];
      }
      if (req.orientation_error != nullptr) {
        *req.orientation_error = ik_res.orientation_errors[static_cast<std::size_t>(sel_seed)];
      }
      if (req.selected_goal_position != nullptr) {
        std::copy_n(
            ik_res.solutions.data() + static_cast<std::size_t>(sel_seed) * D,
            D,
            req.selected_goal_position);
      }
      return true;
    }
  }

  write_pose_failure(req, completed_attempts);
  return true;
}

bool MotionPlanner::plan_pose_waypoints(
    const WaypointMotionPlanningRequest& request,
    std::string& error_out) const {
  if (!config_.attempt_direct_trajectory_optimization) {
    error_out = "MotionPlanner::plan_pose_waypoints: requires attempt_direct_trajectory_optimization";
    return false;
  }
  const std::int32_t max_wp = std::min(std::max<std::int32_t>(1, config_.max_waypoints), info_.spline_layout.reference_intervals);
  if (request.num_waypoints < 1 || request.num_waypoints > max_wp ||
      request.positions == nullptr || request.quaternions == nullptr ||
      request.motion.current_position == nullptr || request.outer_iterations <= 0) {
    error_out = "MotionPlanner::plan_pose_waypoints: invalid waypoint count or null pointer";
    return false;
  }
  if (!std::isfinite(request.path_position_tolerance) || request.path_position_tolerance <= 0.0f ||
      !std::isfinite(request.path_orientation_tolerance) || request.path_orientation_tolerance <= 0.0f ||
      request.path_orientation_tolerance > kPi ||
      !std::isfinite(request.final_position_tolerance) || request.final_position_tolerance <= 0.0f ||
      !std::isfinite(request.final_orientation_tolerance) || request.final_orientation_tolerance <= 0.0f ||
      request.final_orientation_tolerance > kPi) {
    error_out = "MotionPlanner::plan_pose_waypoints: invalid tolerances";
    return false;
  }

  const std::int32_t D = info_.num_dof;
  const std::int32_t T = model_->artifact().num_tool_frames;
  for (std::int32_t j = 0; j < D; ++j) {
    if (!std::isfinite(request.motion.current_position[j])) {
      error_out = "MotionPlanner::plan_pose_waypoints: non-finite current_position";
      return false;
    }
    if (request.motion.current_velocity != nullptr && request.motion.current_velocity[j] != 0.0f) {
      error_out = "MotionPlanner::plan_pose_waypoints: requires stationary start velocity";
      return false;
    }
    if (request.motion.current_acceleration != nullptr && request.motion.current_acceleration[j] != 0.0f) {
      error_out = "MotionPlanner::plan_pose_waypoints: requires stationary start acceleration";
      return false;
    }
  }
  for (std::int32_t w = 0; w < request.num_waypoints * T; ++w) {
    const float* p = request.positions + static_cast<std::size_t>(w) * 3u;
    const float* q = request.quaternions + static_cast<std::size_t>(w) * 4u;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
      error_out = "MotionPlanner::plan_pose_waypoints: non-finite waypoint position";
      return false;
    }
    const float qn2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!std::isfinite(qn2) || !(qn2 > 0.0f)) {
      error_out = "MotionPlanner::plan_pose_waypoints: invalid waypoint quaternion";
      return false;
    }
  }

  // Compute start FK
  std::vector<float> q0(request.motion.current_position, request.motion.current_position + D);
  KinematicsOutput fk{};
  if (!backend_.compute_kinematics(q0, 1, fk, error_out)) return false;

  std::vector<float> ref_pos, ref_quat;
  build_pose_waypoints_reference(
      request.positions,
      request.quaternions,
      request.num_waypoints,
      fk.tool_positions.data(),
      fk.tool_quaternions_wxyz.data(),
      T,
      info_.spline_layout,
      ref_pos,
      ref_quat);

  PoseMotionPlanningRequest pose_req = request.motion;
  pose_req.outer_iterations = request.outer_iterations;
  pose_req.enable_graph_attempt = pose_req.max_attempts;
  const std::size_t last_step = static_cast<std::size_t>(info_.spline_layout.native_horizon - 1);
  pose_req.goal_positions = ref_pos.data() + last_step * static_cast<std::size_t>(T) * 3u;
  pose_req.goal_quaternions = ref_quat.data() + last_step * static_cast<std::size_t>(T) * 4u;

  return plan_pose_impl(pose_req, &request, &ref_pos, &ref_quat, error_out);
}

bool MotionPlanner::plan_linear_phase(
    const float* start_pos,
    const float* start_vel,
    const float* start_acc,
    const float* goal_tool_pos,
    const float* goal_tool_quat,
    float pos_tol,
    float ori_tol,
    std::int32_t finetune_attempts,
    const GraspPhaseOutput& out,
    std::string& error_out) const {
  const std::int32_t D = info_.num_dof;
  const std::int32_t T = model_->artifact().num_tool_frames;

  std::vector<float> q0(start_pos, start_pos + D);
  KinematicsOutput fk{};
  if (!backend_.compute_kinematics(q0, 1, fk, error_out)) return false;

  std::vector<float> ref_pos, ref_quat;
  build_pose_waypoints_reference(
      goal_tool_pos,
      goal_tool_quat,
      /*count=*/1,
      fk.tool_positions.data(),
      fk.tool_quaternions_wxyz.data(),
      T,
      info_.spline_layout,
      ref_pos,
      ref_quat);

  WaypointMotionPlanningRequest wp{};
  wp.motion.goal_positions = goal_tool_pos;
  wp.motion.goal_quaternions = goal_tool_quat;
  wp.motion.current_position = start_pos;
  wp.motion.current_velocity = start_vel;
  wp.motion.current_acceleration = start_acc;
  wp.motion.optimized_knots = out.optimized_knots;
  wp.motion.trajectory_position = out.trajectory_position;
  wp.motion.trajectory_velocity = out.trajectory_velocity;
  wp.motion.trajectory_acceleration = out.trajectory_acceleration;
  wp.motion.trajectory_jerk = out.trajectory_jerk;
  wp.motion.success = out.success;
  wp.motion.cost = out.cost;
  wp.motion.collision_cost = out.collision_cost;
  wp.motion.trajectory_dt = out.trajectory_dt;
  wp.motion.used_rrt = out.used_rrt;
  wp.motion.rrt_iterations = out.rrt_iterations;
  wp.motion.selected_seed = out.selected_seed;
  wp.motion.planning_attempts = out.planning_attempts;
  wp.motion.max_attempts = std::max<std::int32_t>(1, config_.linear_phase_max_attempts);
  wp.motion.enable_graph_attempt = std::max<std::int32_t>(1, config_.linear_phase_max_attempts);
  wp.motion.finetune_attempts = finetune_attempts;
  wp.motion.finetune_dt_scale = config_.trajectory_optimization.finetune_dt_scale;
  wp.motion.outer_iterations = std::max<std::int32_t>(1, config_.linear_phase_outer_iterations);
  wp.positions = goal_tool_pos;
  wp.quaternions = goal_tool_quat;
  wp.num_waypoints = 1;
  wp.path_position_tolerance = pos_tol;
  wp.path_orientation_tolerance = ori_tol;
  wp.final_position_tolerance = config_.trajectory_optimization.position_tolerance;
  wp.final_orientation_tolerance = config_.trajectory_optimization.orientation_tolerance;
  wp.track_orientation = true;
  wp.outer_iterations = std::max<std::int32_t>(1, config_.linear_phase_outer_iterations);

  if (!plan_pose_impl(wp.motion, &wp, &ref_pos, &ref_quat, error_out)) return false;
  if (*out.success != 0u) {
    copy_timeopt_to_phase(timeopt_trajectory(), out, info_.num_knots, D);
  }
  return true;
}

GraspPlanningStatus MotionPlanner::plan_grasp(
    const GraspPlanningRequest& req,
    std::string& error_out) const {
  if (req.plan_approach_to_grasp && !config_.attempt_direct_trajectory_optimization) {
    throw std::invalid_argument(
        "MotionPlanner::plan_grasp: plan_approach_to_grasp requires attempt_direct_trajectory_optimization");
  }
  if (req.grasp_positions == nullptr || req.grasp_quaternions == nullptr ||
      req.current_position == nullptr || req.success == nullptr ||
      req.goalset_index == nullptr || req.num_grasps <= 0) {
    throw std::invalid_argument("MotionPlanner::plan_grasp: null required pointer or invalid num_grasps");
  }
  if (!std::isfinite(req.grasp_approach_offset) || !std::isfinite(req.grasp_lift_offset) ||
      !std::isfinite(req.grasp_path_position_tolerance) || req.grasp_path_position_tolerance <= 0.0f ||
      !std::isfinite(req.grasp_path_orientation_tolerance) || req.grasp_path_orientation_tolerance <= 0.0f ||
      req.grasp_path_orientation_tolerance > kPi ||
      !std::isfinite(req.lift_path_position_tolerance) || req.lift_path_position_tolerance <= 0.0f ||
      !std::isfinite(req.lift_path_orientation_tolerance) || req.lift_path_orientation_tolerance > kPi ||
      req.lift_path_orientation_tolerance <= 0.0f) {
    throw std::invalid_argument("MotionPlanner::plan_grasp: invalid offset or tolerance");
  }
  for (const float sc : req.phase_execution_speed_scales) {
    if (!std::isfinite(sc) || sc < 0.0f || sc > 1.0f) {
      throw std::invalid_argument("MotionPlanner::plan_grasp: phase_execution_speed_scales must be in [0, 1]");
    }
  }
  if (!validate_phase_output_ptrs(req.approach, error_out)) {
    throw std::invalid_argument(error_out);
  }
  if (req.plan_approach_to_grasp && !validate_phase_output_ptrs(req.grasp, error_out)) {
    throw std::invalid_argument(error_out);
  }
  if (req.plan_approach_to_grasp && req.plan_grasp_to_lift &&
      !validate_phase_output_ptrs(req.lift, error_out)) {
    throw std::invalid_argument(error_out);
  }

  const std::int32_t T = model_->artifact().num_tool_frames;
  const std::int32_t D = info_.num_dof;
  const std::int32_t S = config_.trajectory_optimization.num_seeds;
  const std::int32_t H = info_.trajectory_steps;

  if (req.collision_policy.enabled && (T != 1 || req.use_trajopt_for_goalset_selection)) {
    throw std::invalid_argument(
        "MotionPlanner::plan_grasp: collision_policy requires single tool frame and !use_trajopt_for_goalset_selection");
  }

  // Zero outputs
  *req.success = 0u;
  if (req.goalset_success != nullptr) *req.goalset_success = 0u;
  *req.goalset_index = -1;
  if (req.goalset_position_error != nullptr) *req.goalset_position_error = std::numeric_limits<float>::infinity();
  if (req.goalset_orientation_error != nullptr) *req.goalset_orientation_error = std::numeric_limits<float>::infinity();
  if (req.goalset_collision_cost != nullptr) *req.goalset_collision_cost = std::numeric_limits<float>::infinity();
  zero_phase_output(req.approach, info_.num_knots, D);
  if (req.plan_approach_to_grasp) zero_phase_output(req.grasp, info_.num_knots, D);
  if (req.plan_approach_to_grasp && req.plan_grasp_to_lift) zero_phase_output(req.lift, info_.num_knots, D);

  // Deduplicate disable_collision_links (disabled when layered policy is enabled)
  std::vector<std::string> unique_links;
  if (!req.collision_policy.enabled) {
    std::set<std::string> seen;
    for (const auto& ln : req.disable_collision_links) {
      if (seen.insert(ln).second) {
        (void)model_->link_sphere_slots(ln);
        unique_links.push_back(ln);
      }
    }
  }

  const float saved_speed_scale = trajopt_->config().execution_speed_scale;
  auto apply_phase_speed = [&](std::size_t idx) {
    if (config_.trajectory_optimization.enable_timeopt) {
      const float target_scale =
          (idx < req.phase_execution_speed_scales.size() && req.phase_execution_speed_scales[idx] > 0.0f)
              ? req.phase_execution_speed_scales[idx]
              : saved_speed_scale;
      trajopt_->set_execution_speed_scale(target_scale);
    }
  };
  auto apply_phase_inertial = [&](std::size_t idx) {
    if (idx < req.phase_inertial_updates.size() && !req.phase_inertial_updates[idx].empty()) {
      model_->update_links_inertial(req.phase_inertial_updates[idx]);
      std::string ierr;
      if (!trajopt_->update_links_inertial(req.phase_inertial_updates[idx], ierr)) {
        throw std::runtime_error(ierr);
      }
    }
  };
  auto set_links_enabled = [&](bool enabled) {
    for (const auto& ln : unique_links) {
      model_->set_link_collision_enabled(ln, enabled);
    }
  };

  GraspCollisionScope collision_scope(*model_, req.collision_policy);

  // RAII guard guarantees disabled collision links & execution_speed_scale are always restored,
  // including when phase_inertial_updates or inner calls throw.
  struct GraspStateGuard {
    decltype(set_links_enabled)& restore_links;
    TrajectoryOptimizer& trajopt;
    bool enable_timeopt;
    float saved_scale;
    ~GraspStateGuard() {
      try {
        restore_links(true);
      } catch (...) {
      }
      if (enable_timeopt) {
        try {
          trajopt.set_execution_speed_scale(saved_scale);
        } catch (...) {
        }
      }
    }
  } state_guard{
      set_links_enabled,
      *trajopt_,
      config_.trajectory_optimization.enable_timeopt,
      saved_speed_scale};

  auto finish = [&](GraspPlanningStatus st) -> GraspPlanningStatus {
    set_links_enabled(true);
    if (config_.trajectory_optimization.enable_timeopt) {
      trajopt_->set_execution_speed_scale(saved_speed_scale);
    }
    collision_scope.restore();
    return st;
  };

  // --- Stage 1: Goalset Selection ---
  apply_phase_speed(0u);
  apply_phase_inertial(0u);
  collision_scope.set_phase(GraspCollisionPhase::kGrasp);
  set_links_enabled(false);

  IkSolveRequest gik_req{};
  gik_req.goal_positions.assign(
      req.grasp_positions, req.grasp_positions + static_cast<std::size_t>(T) * req.num_grasps * 3u);
  gik_req.goal_quaternions_wxyz.assign(
      req.grasp_quaternions, req.grasp_quaternions + static_cast<std::size_t>(T) * req.num_grasps * 4u);
  gik_req.current_positions.assign(req.current_position, req.current_position + D);
  gik_req.batch_size = 1;
  gik_req.num_goalset = req.num_grasps;
  gik_req.num_solutions = req.use_trajopt_for_goalset_selection ? S : 1;
  gik_req.track_orientation = true;

  IkSolveResult gik_res{};
  const auto ik_t0 = std::chrono::steady_clock::now();
  const bool gik_ok = grasp_ik_->solve(gik_req, scene_, gik_res, error_out);
  const auto ik_t1 = std::chrono::steady_clock::now();
  last_ik_time_seconds_ = std::chrono::duration<double>(ik_t1 - ik_t0).count();
  if (!gik_ok) return finish(GraspPlanningStatus::kGoalsetUnreachable);

  std::int32_t first_valid = -1;
  for (std::int32_t i = 0; i < gik_req.num_solutions; ++i) {
    if (gik_res.success[static_cast<std::size_t>(i)] != 0u) {
      first_valid = i;
      break;
    }
  }
  if (first_valid < 0) return finish(GraspPlanningStatus::kGoalsetUnreachable);

  std::int32_t chosen_seed = first_valid;
  if (req.use_trajopt_for_goalset_selection) {
    // Repair failed seeds & run TrajOpt (with RRT allowed) to select best reachable grasp seed
    for (std::int32_t s = 0; s < S; ++s) {
      if (gik_res.success[static_cast<std::size_t>(s)] != 0u) continue;
      std::copy_n(
          gik_res.solutions.data() + static_cast<std::size_t>(first_valid) * D,
          D,
          gik_res.solutions.data() + static_cast<std::size_t>(s) * D);
      for (std::int32_t l = 0; l < T; ++l) {
        gik_res.goalset_indices[static_cast<std::size_t>(s) * T + l] =
            gik_res.goalset_indices[static_cast<std::size_t>(first_valid) * T + l];
      }
      gik_res.position_errors[static_cast<std::size_t>(s)] =
          gik_res.position_errors[static_cast<std::size_t>(first_valid)];
      gik_res.orientation_errors[static_cast<std::size_t>(s)] =
          gik_res.orientation_errors[static_cast<std::size_t>(first_valid)];
      gik_res.collision_costs[static_cast<std::size_t>(s)] =
          gik_res.collision_costs[static_cast<std::size_t>(first_valid)];
    }
    std::vector<float> tmp_knots(static_cast<std::size_t>(info_.num_knots) * D, 0.0f);
    std::vector<float> tmp_pos(static_cast<std::size_t>(H) * D, 0.0f);
    std::vector<float> tmp_vel(static_cast<std::size_t>(H) * D, 0.0f);
    std::vector<float> tmp_acc(static_cast<std::size_t>(H) * D, 0.0f);
    std::vector<float> tmp_jerk(static_cast<std::size_t>(H) * D, 0.0f);
    std::uint8_t tmp_ok = 0u, tmp_rrt = 0u;
    std::int32_t tmp_rrt_it = 0, tmp_sel = -1;
    float tmp_cost = 0.0f, tmp_cc = 0.0f, tmp_dt = 0.0f;

    MotionPlanningRequest sel_req{};
    sel_req.start_position = req.current_position;
    sel_req.start_velocity = req.current_velocity;
    sel_req.start_acceleration = req.current_acceleration;
    sel_req.goal_position = gik_res.solutions.data() + static_cast<std::size_t>(first_valid) * D;
    sel_req.seed_goal_positions = gik_res.solutions.data();
    sel_req.seed_valid = gik_res.success.data();
    sel_req.optimized_knots = tmp_knots.data();
    sel_req.trajectory_position = tmp_pos.data();
    sel_req.trajectory_velocity = tmp_vel.data();
    sel_req.trajectory_acceleration = tmp_acc.data();
    sel_req.trajectory_jerk = tmp_jerk.data();
    sel_req.success = &tmp_ok;
    sel_req.cost = &tmp_cost;
    sel_req.collision_cost = &tmp_cc;
    sel_req.trajectory_dt = &tmp_dt;
    sel_req.used_rrt = &tmp_rrt;
    sel_req.rrt_iterations = &tmp_rrt_it;
    sel_req.selected_seed = &tmp_sel;
    sel_req.finetune_attempts = config_.trajectory_optimization.finetune_attempts;
    sel_req.allow_rrt = true;
    if (!plan_impl(sel_req, /*activate_repaired_seeds=*/true, error_out) ||
        tmp_ok == 0u || tmp_sel < 0 || tmp_sel >= S) {
      return finish(GraspPlanningStatus::kGoalsetUnreachable);
    }
    chosen_seed = tmp_sel;
  }

  PrepareGraspPosesParams pp{};
  pp.grasp_positions = req.grasp_positions;
  pp.grasp_quaternions = req.grasp_quaternions;
  pp.goal_indices = gik_res.goalset_indices.data();
  pp.selected_seed = chosen_seed;
  pp.num_tools = T;
  pp.num_grasps = req.num_grasps;
  pp.approach_axis = req.grasp_approach_axis;
  pp.approach_offset = req.grasp_approach_offset;
  pp.approach_in_tool_frame = req.grasp_approach_in_tool_frame;
  pp.lift_axis = req.grasp_lift_axis;
  pp.lift_offset = req.grasp_lift_offset;
  pp.lift_in_tool_frame = req.grasp_lift_in_tool_frame;

  const auto poses = prepare_grasp_poses(pp);
  set_links_enabled(true);
  if (!poses.valid) return finish(GraspPlanningStatus::kGoalsetUnreachable);

  if (req.goalset_success != nullptr) *req.goalset_success = 1u;
  *req.goalset_index = poses.selected_index;
  if (req.selected_grasp_configuration != nullptr) {
    std::copy_n(
        gik_res.solutions.data() + static_cast<std::size_t>(chosen_seed) * D,
        D,
        req.selected_grasp_configuration);
  }
  if (req.goalset_position_error != nullptr) {
    *req.goalset_position_error = gik_res.position_errors[static_cast<std::size_t>(chosen_seed)];
  }
  if (req.goalset_orientation_error != nullptr) {
    *req.goalset_orientation_error = gik_res.orientation_errors[static_cast<std::size_t>(chosen_seed)];
  }
  if (req.goalset_collision_cost != nullptr) {
    *req.goalset_collision_cost = gik_res.collision_costs[static_cast<std::size_t>(chosen_seed)];
  }

  // --- Stage 2: Approach ---
  collision_scope.set_phase(GraspCollisionPhase::kApproach);
  PoseMotionPlanningRequest app_req{};
  app_req.goal_positions = poses.approach_positions.data();
  app_req.goal_quaternions = poses.approach_quaternions.data();
  app_req.current_position = req.current_position;
  app_req.current_velocity = req.current_velocity;
  app_req.current_acceleration = req.current_acceleration;
  app_req.optimized_knots = req.approach.optimized_knots;
  app_req.trajectory_position = req.approach.trajectory_position;
  app_req.trajectory_velocity = req.approach.trajectory_velocity;
  app_req.trajectory_acceleration = req.approach.trajectory_acceleration;
  app_req.trajectory_jerk = req.approach.trajectory_jerk;
  app_req.success = req.approach.success;
  app_req.cost = req.approach.cost;
  app_req.collision_cost = req.approach.collision_cost;
  app_req.trajectory_dt = req.approach.trajectory_dt;
  app_req.used_rrt = req.approach.used_rrt;
  app_req.rrt_iterations = req.approach.rrt_iterations;
  app_req.selected_seed = req.approach.selected_seed;
  app_req.planning_attempts = req.approach.planning_attempts;

  if (!plan_pose_impl(app_req, nullptr, nullptr, nullptr, error_out) || *req.approach.success == 0u) {
    return finish(GraspPlanningStatus::kApproachFailed);
  }
  copy_timeopt_to_phase(timeopt_trajectory(), req.approach, info_.num_knots, D);

  if (!req.plan_approach_to_grasp) {
    *req.success = 1u;
    return finish(GraspPlanningStatus::kSuccess);
  }

  // --- Stage 3: Insertion (Approach -> Grasp) ---
  const std::size_t last_off = static_cast<std::size_t>(H - 1) * D;
  const std::int32_t constrained_ft = req.use_double_pass_trajopt_for_constrained_phases ? 1 : 0;

  collision_scope.set_phase(GraspCollisionPhase::kGrasp);
  set_links_enabled(false);
  apply_phase_inertial(1u);
  apply_phase_speed(1u);

  if (!plan_linear_phase(
          req.approach.trajectory_position + last_off,
          req.approach.trajectory_velocity + last_off,
          req.approach.trajectory_acceleration + last_off,
          poses.selected_positions.data(),
          poses.selected_quaternions.data(),
          req.grasp_path_position_tolerance,
          req.grasp_path_orientation_tolerance,
          constrained_ft,
          req.grasp,
          error_out) ||
      *req.grasp.success == 0u) {
    return finish(GraspPlanningStatus::kGraspFailed);
  }

  if (!req.plan_grasp_to_lift) {
    *req.success = 1u;
    return finish(GraspPlanningStatus::kSuccess);
  }

  // --- Stage 4: Lift (Grasp -> Lift) ---
  collision_scope.set_phase(GraspCollisionPhase::kLift);
  apply_phase_inertial(2u);
  apply_phase_speed(2u);

  if (!plan_linear_phase(
          req.grasp.trajectory_position + last_off,
          req.grasp.trajectory_velocity + last_off,
          req.grasp.trajectory_acceleration + last_off,
          poses.lift_positions.data(),
          poses.lift_quaternions.data(),
          req.lift_path_position_tolerance,
          req.lift_path_orientation_tolerance,
          constrained_ft,
          req.lift,
          error_out) ||
      *req.lift.success == 0u) {
    return finish(GraspPlanningStatus::kLiftFailed);
  }

  *req.success = 1u;
  return finish(GraspPlanningStatus::kSuccess);
}

}  // namespace vkrobo
