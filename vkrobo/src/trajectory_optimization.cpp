// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 TrajectoryOptimizerRuntime, trajectory_waypoints_cuda.cu,
// wp_tool_pose.py, wp_pose_metric.py, and trajopt.py.
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/target_limits.h"
#include "vkrobo/attachment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vkrobo {
namespace {

constexpr float kPi = 3.14159265358979323846f;

std::array<float, 4> norm_quat_wxyz(const float* q) {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(n > 0.0f) || !std::isfinite(n)) return {1.0f, 0.0f, 0.0f, 0.0f};
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

std::array<float, 4> slerp_wxyz(std::array<float, 4> a, std::array<float, 4> b, float t) {
  float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (dot < 0.0f) {
    for (int i = 0; i < 4; ++i) b[i] = -b[i];
    dot = -dot;
  }
  float u = 1.0f - t;
  float v = t;
  if (dot < 0.9999999f) {
    const float angle = std::acos(std::min(1.0f, dot));
    const float s = std::sin(angle);
    if (s > 1.0e-7f) {
      u = std::sin((1.0f - t) * angle) / s;
      v = std::sin(t * angle) / s;
    }
  }
  std::array<float, 4> q{
      u * a[0] + v * b[0],
      u * a[1] + v * b[1],
      u * a[2] + v * b[2],
      u * a[3] + v * b[3]};
  return norm_quat_wxyz(q.data());
}

std::array<float, 3> rotate_vec_by_quat_wxyz(const std::array<float, 4>& q, const std::array<float, 3>& v) {
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float cx = 2.0f * (y * v[2] - z * v[1]);
  const float cy = 2.0f * (z * v[0] - x * v[2]);
  const float cz = 2.0f * (x * v[1] - y * v[0]);
  return {
      v[0] + w * cx + y * cz - z * cy,
      v[1] + w * cy + z * cx - x * cz,
      v[2] + w * cz + x * cy - y * cx};
}

std::array<float, 4> quat_mul_wxyz(const std::array<float, 4>& a, const std::array<float, 4>& b) {
  return {
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

// Compute pose cost & gradients w.r.t. tool pos/quat for a trajectory batch [B, H, T]
// (mirrors wp_tool_pose.py & wp_pose_metric.py).
void eval_trajectory_pose_cost(
    const std::vector<float>& tool_pos,       // [B * H * T * 3]
    const std::vector<float>& tool_quat,      // [B * H * T * 4] (wxyz)
    const std::vector<float>& ref_pos,        // [H * T * 3]
    const std::vector<float>& ref_quat,       // [H * T * 4] (wxyz)
    const ToolPathSettings& settings,
    std::int32_t B,
    std::int32_t H,
    std::int32_t T,
    float w_pos_run,
    float w_rot_run,
    float w_pos_term,
    float w_rot_term,
    std::vector<float>& out_pos_cost,         // [B * H * T]
    std::vector<float>& out_rot_cost,         // [B * H * T]
    std::vector<float>& out_grad_pos,         // [B * H * T * 3]
    std::vector<float>& out_grad_quat) {      // [B * H * T * 4] (wxyz)
  const std::size_t n = static_cast<std::size_t>(B) * H * T;
  out_pos_cost.assign(n, 0.0f);
  out_rot_cost.assign(n, 0.0f);
  out_grad_pos.assign(n * 3u, 0.0f);
  out_grad_quat.assign(n * 4u, 0.0f);
  if (settings.mode == ToolPathMode::kDisabled) return;

  std::array<float, 3> free_dir = settings.free_position_direction;
  const float dn = std::sqrt(free_dir[0] * free_dir[0] + free_dir[1] * free_dir[1] + free_dir[2] * free_dir[2]);
  if (dn > 1.0e-8f) {
    free_dir[0] /= dn;
    free_dir[1] /= dn;
    free_dir[2] /= dn;
  }

  const float run_pos_tol = (settings.mode == ToolPathMode::kLine) ? settings.path_position_tolerance : 0.0f;
  const float run_rot_tol = (settings.mode == ToolPathMode::kLine)
      ? 2.0f * std::sin(0.5f * settings.path_orientation_tolerance) : 0.0f;

  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t h = 0; h < H; ++h) {
      const bool terminal = (h == H - 1);
      const float wp = terminal ? w_pos_term : w_pos_run;
      const float wr = settings.track_orientation ? (terminal ? w_rot_term : w_rot_run) : 0.0f;
      const float ptol = terminal ? 0.0f : run_pos_tol;
      const float rtol = terminal ? 0.0f : run_rot_tol;

      for (std::int32_t l = 0; l < T; ++l) {
        const std::size_t idx = (static_cast<std::size_t>(b) * H + h) * T + l;
        const std::size_t ridx = static_cast<std::size_t>(h) * T + l;
        const float* pc = &tool_pos[idx * 3u];
        const float* pr = &ref_pos[ridx * 3u];
        const std::array<float, 4> qc = norm_quat_wxyz(&tool_quat[idx * 4u]);
        const std::array<float, 4> qr = norm_quat_wxyz(&ref_quat[ridx * 4u]);

        std::array<float, 3> dp{pc[0] - pr[0], pc[1] - pr[1], pc[2] - pr[2]};
        if (settings.mode == ToolPathMode::kLine && !terminal) {
          std::array<float, 3> d_world = settings.direction_in_goal_frame
              ? rotate_vec_by_quat_wxyz(qr, free_dir)
              : free_dir;
          const float along = dp[0] * d_world[0] + dp[1] * d_world[1] + dp[2] * d_world[2];
          dp[0] -= along * d_world[0];
          dp[1] -= along * d_world[1];
          dp[2] -= along * d_world[2];
        }
        const float dist_p = std::sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]);
        if (wp > 0.0f && dist_p > ptol) {
          out_pos_cost[idx] = 0.5f * wp * dist_p * dist_p;
          out_grad_pos[idx * 3u + 0] = wp * dp[0];
          out_grad_pos[idx * 3u + 1] = wp * dp[1];
          out_grad_pos[idx * 3u + 2] = wp * dp[2];
        }

        if (wr > 0.0f) {
          const std::array<float, 4> qr_inv{qr[0], -qr[1], -qr[2], -qr[3]};
          std::array<float, 4> qe = quat_mul_wxyz(qc, qr_inv);
          if (qe[0] < 0.0f) {
            for (int i = 0; i < 4; ++i) qe[i] = -qe[i];
          }
          const std::array<float, 3> er{2.0f * qe[1], 2.0f * qe[2], 2.0f * qe[3]};
          const float dist_r = std::sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);
          if (dist_r > rtol) {
            out_rot_cost[idx] = wr * dist_r * dist_r;
            // g_omega = L^T * (2 * wr * er), where L = s*I + [v]_x^T
            const float s = qe[0], vx = qe[1], vy = qe[2], vz = qe[3];
            const float gx = 2.0f * wr * er[0];
            const float gy = 2.0f * wr * er[1];
            const float gz = 2.0f * wr * er[2];
            const std::array<float, 3> g_omega{
                s * gx - vz * gy + vy * gz,
                vz * gx + s * gy - vx * gz,
                -vy * gx + vx * gy + s * gz};
            // Angular-to-quaternion cotangent in wxyz: g_q = 2 * [0, g_omega] * q_c
            const std::array<float, 4> gw{0.0f, g_omega[0], g_omega[1], g_omega[2]};
            const std::array<float, 4> gq = quat_mul_wxyz(gw, qc);
            out_grad_quat[idx * 4u + 0] = 2.0f * gq[0];
            out_grad_quat[idx * 4u + 1] = 2.0f * gq[1];
            out_grad_quat[idx * 4u + 2] = 2.0f * gq[2];
            out_grad_quat[idx * 4u + 3] = 2.0f * gq[3];
          }
        }
      }
    }
  }
}

}  // namespace

void build_pose_waypoints_reference(
    const float* waypoint_positions,
    const float* waypoint_quaternions_wxyz,
    std::int32_t count,
    const float* start_tool_positions,
    const float* start_tool_quaternions_wxyz,
    std::int32_t num_tools,
    const SplineLayout& layout,
    std::vector<float>& out_positions,
    std::vector<float>& out_quaternions_wxyz) {
  const std::int32_t H = layout.native_horizon;
  out_positions.assign(static_cast<std::size_t>(H) * num_tools * 3u, 0.0f);
  out_quaternions_wxyz.assign(static_cast<std::size_t>(H) * num_tools * 4u, 0.0f);
  for (std::int32_t step = 0; step < H; ++step) {
    std::int32_t segment = 0;
    float fraction = 0.0f;
    if (count > 0) {
      const std::int32_t active = layout.reference_intervals;
      const std::int32_t query = std::max<std::int32_t>(0, std::min<std::int32_t>(active, step - layout.padding));
      while (segment < count - 1 &&
             static_cast<std::int32_t>(std::nearbyint(static_cast<float>(active * (segment + 1)) / static_cast<float>(count))) < query) {
        ++segment;
      }
      const std::int32_t left = static_cast<std::int32_t>(
          std::nearbyint(static_cast<float>(active * segment) / static_cast<float>(count)));
      const std::int32_t right = static_cast<std::int32_t>(
          std::nearbyint(static_cast<float>(active * (segment + 1)) / static_cast<float>(count)));
      fraction = (right > left) ? (static_cast<float>(query - left) / static_cast<float>(right - left)) : 0.0f;
    }
    for (std::int32_t tool = 0; tool < num_tools; ++tool) {
      const std::int32_t idx = step * num_tools + tool;
      const std::int32_t first = std::max<std::int32_t>(0, segment - 1) * num_tools + tool;
      const std::int32_t last = segment * num_tools + tool;
      const float* p = (count == 0)
          ? (waypoint_positions + tool * 3)
          : (segment == 0 ? (start_tool_positions + tool * 3) : (waypoint_positions + first * 3));
      const float* q = (count == 0)
          ? (waypoint_quaternions_wxyz + tool * 4)
          : (segment == 0 ? (start_tool_quaternions_wxyz + tool * 4) : (waypoint_quaternions_wxyz + first * 4));
      const float* end_p = (count == 0) ? p : (waypoint_positions + last * 3);
      const float* end_q = (count == 0) ? q : (waypoint_quaternions_wxyz + last * 4);
      for (int axis = 0; axis < 3; ++axis) {
        out_positions[idx * 3 + axis] = (1.0f - fraction) * p[axis] + fraction * end_p[axis];
      }
      const auto qval = slerp_wxyz(norm_quat_wxyz(q), norm_quat_wxyz(end_q), fraction);
      for (int i = 0; i < 4; ++i) out_quaternions_wxyz[idx * 4 + i] = qval[i];
    }
  }
}

void compute_reference_progress(
    const std::int32_t* counts,
    std::int32_t num_seeds,
    std::int32_t num_samples,
    const SplineLayout& layout,
    std::vector<float>& out_progress) {
  out_progress.assign(static_cast<std::size_t>(num_seeds) * num_samples, 0.0f);
  for (std::int32_t seed = 0; seed < num_seeds; ++seed) {
    const float denom = static_cast<float>(std::max<std::int32_t>(1, counts[seed] - 1));
    for (std::int32_t s = 0; s < num_samples; ++s) {
      const float native_idx = static_cast<float>(s) * static_cast<float>(layout.native_horizon - 1) / denom;
      const float p = (native_idx - static_cast<float>(layout.padding)) / static_cast<float>(layout.reference_intervals);
      out_progress[static_cast<std::size_t>(seed) * num_samples + s] = std::min(1.0f, std::max(0.0f, p));
    }
  }
}

void validate_tool_path(
    const float* positions,
    const float* quaternions_wxyz,
    const float* reference_positions,
    const float* reference_quaternions_wxyz,
    const float* progress,
    const std::int32_t* counts,
    const ToolPathSettings& settings,
    std::int32_t num_seeds,
    std::int32_t num_samples,
    std::int32_t num_tools,
    const SplineLayout& layout,
    std::vector<std::int32_t>& out_violation) {
  out_violation.assign(static_cast<std::size_t>(num_seeds), 0);
  if (settings.mode == ToolPathMode::kDisabled) return;

  std::array<float, 3> free_dir = settings.free_position_direction;
  const float dn = std::sqrt(free_dir[0] * free_dir[0] + free_dir[1] * free_dir[1] + free_dir[2] * free_dir[2]);
  if (dn > 1.0e-8f) {
    free_dir[0] /= dn;
    free_dir[1] /= dn;
    free_dir[2] /= dn;
  }

  for (std::int32_t seed = 0; seed < num_seeds; ++seed) {
    if (counts[seed] < 1 || counts[seed] > num_samples) {
      out_violation[seed] = 1;
      continue;
    }
    for (std::int32_t sample = 0; sample < counts[seed]; ++sample) {
      const float s = progress[static_cast<std::size_t>(seed) * num_samples + sample];
      if (!std::isfinite(s) || s < 0.0f || s > 1.0f) {
        out_violation[seed] = 1;
        break;
      }
      const bool temporal = (settings.mode == ToolPathMode::kWaypoints);
      const float coord = temporal ? (s * static_cast<float>(layout.reference_intervals)) : 0.0f;
      const std::int32_t interval = temporal
          ? std::min<std::int32_t>(static_cast<std::int32_t>(coord), layout.reference_intervals - 1)
          : 0;
      const float t = coord - static_cast<float>(interval);
      const bool terminal = (sample == counts[seed] - 1);

      for (std::int32_t tool = 0; tool < num_tools; ++tool) {
        const std::size_t idx = (static_cast<std::size_t>(seed) * num_samples + sample) * num_tools + tool;
        const std::int32_t first = temporal ? ((interval + layout.padding) * num_tools + tool) : tool;
        const std::int32_t last = temporal ? (first + num_tools) : first;

        std::array<float, 3> err{0.0f, 0.0f, 0.0f};
        for (int axis = 0; axis < 3; ++axis) {
          err[axis] = positions[idx * 3u + axis] -
                      (1.0f - t) * reference_positions[first * 3 + axis] -
                      t * reference_positions[last * 3 + axis];
        }
        const auto target = slerp_wxyz(
            norm_quat_wxyz(reference_quaternions_wxyz + first * 4),
            norm_quat_wxyz(reference_quaternions_wxyz + last * 4),
            t);
        const auto current = norm_quat_wxyz(quaternions_wxyz + idx * 4u);

        if (settings.mode == ToolPathMode::kLine && !terminal) {
          std::array<float, 3> dir = settings.direction_in_goal_frame
              ? rotate_vec_by_quat_wxyz(target, free_dir)
              : free_dir;
          const float along = err[0] * dir[0] + err[1] * dir[1] + err[2] * dir[2];
          err[0] -= along * dir[0];
          err[1] -= along * dir[1];
          err[2] -= along * dir[2];
        }

        const float p_err = std::sqrt(err[0] * err[0] + err[1] * err[1] + err[2] * err[2]);
        const float dot = std::fabs(
            current[0] * target[0] + current[1] * target[1] +
            current[2] * target[2] + current[3] * target[3]);
        const float rx = target[0] * current[1] - target[1] * current[0] - target[2] * current[3] + target[3] * current[2];
        const float ry = target[0] * current[2] + target[1] * current[3] - target[2] * current[0] - target[3] * current[1];
        const float rz = target[0] * current[3] - target[1] * current[2] + target[2] * current[1] - target[3] * current[0];
        const float r_err = 2.0f * std::atan2(std::sqrt(rx * rx + ry * ry + rz * rz), dot);

        const float ptol = terminal ? settings.final_position_tolerance : settings.path_position_tolerance;
        const float rtol = terminal ? settings.final_orientation_tolerance : settings.path_orientation_tolerance;
        if (!std::isfinite(p_err) || !std::isfinite(r_err) || p_err > ptol ||
            (settings.track_orientation && r_err > rtol)) {
          out_violation[seed] = 1;
          break;
        }
      }
      if (out_violation[seed] != 0) break;
    }
  }
}

TrajectoryOptimizer::TrajectoryOptimizer(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const TrajectoryOptimizationConfig& config,
    const SceneRuntime* scene)
    : artifact_(artifact), backend_(backend), config_(config), scene_(scene) {
  auto is_finite_nonneg = [](float v) { return std::isfinite(v) && v >= 0.0f; };
  auto is_finite_pos = [](float v) { return std::isfinite(v) && v > 0.0f; };
  bool arrays_ok = true;
  for (float v : config_.state_bound_weight) arrays_ok = arrays_ok && is_finite_nonneg(v);
  for (float v : config_.state_regularization_weight) arrays_ok = arrays_ok && is_finite_nonneg(v);
  for (float v : config_.state_activation_distance) arrays_ok = arrays_ok && is_finite_nonneg(v);
  for (float v : config_.tool_pose_running_weight) arrays_ok = arrays_ok && is_finite_nonneg(v);
  for (float v : config_.tool_pose_terminal_weight) arrays_ok = arrays_ok && is_finite_nonneg(v);
  for (float v : config_.line_search_scales) arrays_ok = arrays_ok && is_finite_nonneg(v);

  if (config_.num_seeds <= 0 || config_.num_knots < 12 || config_.num_knots > 1024 ||
      config_.interpolation_steps <= 0 ||
      config_.max_iterations <= 0 || config_.initial_check_interval <= 0 ||
      !is_finite_pos(config_.trajectory_dt) ||
      !is_finite_pos(config_.minimum_dt) || !is_finite_pos(config_.maximum_dt) ||
      config_.minimum_dt > config_.maximum_dt ||
      !(std::isfinite(config_.execution_speed_scale) &&
        config_.execution_speed_scale > 0.0f && config_.execution_speed_scale <= 1.0f) ||
      config_.interpolation_buffer_size <= 0 || config_.timeopt_num_intervals <= 0 ||
      config_.timeopt_max_iterations <= 0 ||
      config_.lbfgs_history_m <= 0 || config_.lbfgs_history_m > TargetLimits::kMaxLbfgsHistory ||
      config_.line_search_scales.empty() ||
      config_.line_search_scales.size() > static_cast<std::size_t>(TargetLimits::kMaxLineSearchProbes) ||
      !is_finite_pos(config_.lbfgs_epsilon) ||
      !is_finite_pos(config_.lbfgs_step_scale) ||
      !is_finite_pos(config_.lbfgs_initial_step_scale) ||
      !is_finite_nonneg(config_.line_search_c1) || !is_finite_nonneg(config_.line_search_c2) ||
      config_.convergence_iteration < 0 ||
      !is_finite_nonneg(config_.cost_delta_threshold) ||
      !is_finite_nonneg(config_.cost_relative_threshold) ||
      !is_finite_nonneg(config_.self_collision_weight) ||
      !is_finite_nonneg(config_.world_collision_weight) ||
      !is_finite_pos(config_.default_path_position_tolerance) ||
      !is_finite_pos(config_.default_path_orientation_tolerance) ||
      !std::isfinite(config_.seed_perturbation_scale) ||
      !is_finite_pos(config_.dt_epsilon) ||
      !is_finite_pos(config_.moving_start_dt_scale) ||
      !is_finite_pos(config_.effort_fd_epsilon) ||
      config_.rank_horizon_trim < 0 ||
      !is_finite_nonneg(config_.rank_dt_weight) ||
      !is_finite_nonneg(config_.rank_acc_weight) ||
      !is_finite_nonneg(config_.rank_jerk_weight) ||
      !arrays_ok) {
    throw std::invalid_argument("TrajectoryOptimizer: invalid configuration");
  }
  if (artifact_.num_dof <= 0 || !artifact_.has_dynamics) {
    throw std::invalid_argument("TrajectoryOptimizer: artifact must have dynamics/limits loaded");
  }

  timeopt_capacity_ = config_.interpolation_buffer_size;

  info_.num_dof = artifact_.num_dof;
  info_.num_knots = config_.num_knots;
  info_.num_tool_frames = artifact_.num_tool_frames;
  info_.spline_layout = make_spline_layout(config_.num_knots, 3, config_.interpolation_steps);
  info_.trajectory_steps = info_.spline_layout.native_horizon;

  sphere_collision_mask_.assign(static_cast<std::size_t>(artifact_.num_spheres), 0xFFFFFFFFu);

  if (config_.enable_timeopt) {
    TrajectoryTimeOptConfig to_cfg;
    to_cfg.num_seeds = config_.num_seeds;
    to_cfg.num_knots = config_.num_knots;
    to_cfg.num_intervals = config_.timeopt_num_intervals;
    to_cfg.max_iterations = config_.timeopt_max_iterations;
    to_cfg.sample_count = timeopt_capacity_;
    to_cfg.reference_timing = true;
    timeopt_ = std::make_unique<TrajectoryTimeOpt>(artifact_, backend_, to_cfg);
  }

  const std::size_t B = static_cast<std::size_t>(config_.num_seeds);
  const std::size_t K = static_cast<std::size_t>(config_.num_knots);
  const std::size_t H = static_cast<std::size_t>(info_.trajectory_steps);
  const std::size_t D = static_cast<std::size_t>(info_.num_dof);
  cand_knots_.assign(B * K * D, 0.0f);
  cand_pos_.assign(B * H * D, 0.0f);
  cand_vel_.assign(B * H * D, 0.0f);
  cand_acc_.assign(B * H * D, 0.0f);
  cand_jerk_.assign(B * H * D, 0.0f);
  cand_dt_.assign(B, config_.trajectory_dt);
  cand_success_.assign(B, 0u);

  to_pos_.assign(static_cast<std::size_t>(timeopt_capacity_) * D, 0.0f);
  to_vel_.assign(static_cast<std::size_t>(timeopt_capacity_) * D, 0.0f);
  to_acc_.assign(static_cast<std::size_t>(timeopt_capacity_) * D, 0.0f);
  to_jerk_.assign(static_cast<std::size_t>(timeopt_capacity_) * D, 0.0f);
  to_timing_controls_.assign(static_cast<std::size_t>(kTimeOptControlCount), 0.0f);
  to_spatial_controls_.assign((K + 6u) * D, 0.0f);
}

TrajectoryOptimizer::TrajectoryOptimizer(
    std::shared_ptr<SharedRobotModel> shared_model,
    ComputeBackend& backend,
    const TrajectoryOptimizationConfig& config,
    const SceneRuntime* scene)
    : TrajectoryOptimizer(
          shared_model != nullptr
              ? shared_model->artifact()
              : throw std::invalid_argument("TrajectoryOptimizer: shared_model must not be null"),
          backend,
          config,
          scene) {
  shared_model_ = std::move(shared_model);
}

const std::vector<std::uint32_t>& TrajectoryOptimizer::active_sphere_collision_mask() const noexcept {
  return shared_model_ != nullptr ? shared_model_->sphere_collision_mask() : sphere_collision_mask_;
}

void TrajectoryOptimizer::set_link_collision_mask(const std::string& link_name, std::uint32_t layers) {
  if (shared_model_ != nullptr) {
    shared_model_->set_link_collision_mask(link_name, layers);
    return;
  }
  std::int32_t link_idx = -1;
  for (std::int32_t k = 0; k < artifact_.num_links; ++k) {
    if (artifact_.link_names[k] == link_name) {
      link_idx = k;
      break;
    }
  }
  if (link_idx < 0) return;
  for (std::int32_t s = 0; s < artifact_.num_spheres; ++s) {
    if (artifact_.link_sphere_map[s] == link_idx) {
      sphere_collision_mask_[s] = layers;
    }
  }
}

void TrajectoryOptimizer::set_link_collision_enabled(const std::string& link_name, bool enabled) {
  if (shared_model_ != nullptr) {
    shared_model_->set_link_collision_enabled(link_name, enabled);
    return;
  }
  set_link_collision_mask(link_name, enabled ? 0xFFFFFFFFu : 0u);
}

bool TrajectoryOptimizer::update_links_inertial(const LinkInertialUpdates& updates, std::string& error_out) {
  if (shared_model_ != nullptr) {
    artifact_.link_masses_com = shared_model_->artifact().link_masses_com;
    artifact_.link_inertias = shared_model_->artifact().link_inertias;
  }
  for (const auto& u : updates) {
    std::int32_t link_idx = -1;
    for (std::int32_t k = 0; k < artifact_.num_links; ++k) {
      if (artifact_.link_names[k] == u.link_name) {
        link_idx = k;
        break;
      }
    }
    if (link_idx < 0) {
      error_out = "TrajectoryOptimizer::update_links_inertial: unknown link " + u.link_name;
      return false;
    }
    if (u.has_mass) artifact_.link_masses_com[link_idx * 4 + 3] = u.mass;
    if (u.has_com) {
      artifact_.link_masses_com[link_idx * 4 + 0] = u.com[0];
      artifact_.link_masses_com[link_idx * 4 + 1] = u.com[1];
      artifact_.link_masses_com[link_idx * 4 + 2] = u.com[2];
    }
    if (u.has_inertia) {
      for (int i = 0; i < 6; ++i) artifact_.link_inertias[link_idx * 8 + i] = u.inertia[i];
    }
  }
  if (shared_model_ != nullptr) {
    try {
      shared_model_->update_links_inertial(updates);
    } catch (const std::exception& e) {
      error_out = e.what();
      return false;
    }
    if (timeopt_) {
      if (!timeopt_->update_links_inertial(updates, error_out)) return false;
    }
    return true;
  }
  if (timeopt_) {
    if (!timeopt_->update_links_inertial(updates, error_out)) return false;
  } else {
    if (!backend_.update_dynamics_inertial(artifact_.link_masses_com, artifact_.link_inertias, error_out)) {
      return false;
    }
  }
  return true;
}

void TrajectoryOptimizer::set_execution_speed_scale(float scale) {
  if (!timeopt_ || !std::isfinite(scale) || scale <= 0.0f || scale > 1.0f) {
    throw std::invalid_argument("TrajectoryOptimizer::set_execution_speed_scale: requires enable_timeopt and scale in (0, 1]");
  }
  config_.execution_speed_scale = scale;
}

TrajectoryOptimizationCandidates TrajectoryOptimizer::candidates() const noexcept {
  TrajectoryOptimizationCandidates c;
  c.knots = cand_knots_.data();
  c.position = cand_pos_.data();
  c.velocity = cand_vel_.data();
  c.acceleration = cand_acc_.data();
  c.jerk = cand_jerk_.data();
  c.dt = cand_dt_.data();
  c.success = cand_success_.data();
  c.initial_iterations = &initial_iterations_;
  return c;
}

TimeOptTrajectory TrajectoryOptimizer::timeopt_trajectory() const noexcept {
  TimeOptTrajectory t;
  if (!config_.enable_timeopt) return t;
  t.position = to_pos_.data();
  t.velocity = to_vel_.data();
  t.acceleration = to_acc_.data();
  t.jerk = to_jerk_.data();
  t.dt = &to_dt_;
  t.duration = &to_duration_;
  t.sample_count = &to_sample_count_;
  t.capacity = timeopt_capacity_;
  t.timing_controls = to_timing_controls_.data();
  t.num_timing_controls = 32;
  t.spatial_controls = to_spatial_controls_.data();
  t.num_spatial_controls = config_.num_knots + 6;
  return t;
}

bool TrajectoryOptimizer::validate(
    const TrajectoryValidationRequest& req,
    std::vector<std::int32_t>& out_flags,
    std::string& error_out) const {
  return validate_impl(req, config_.check_effort_limits, out_flags, error_out);
}

bool TrajectoryOptimizer::validate_impl(
    const TrajectoryValidationRequest& req,
    bool check_effort,
    std::vector<std::int32_t>& out_flags,
    std::string& error_out) const {
  if (req.position == nullptr || req.velocity == nullptr ||
      req.acceleration == nullptr || req.jerk == nullptr || req.num_samples <= 0) {
    error_out = "TrajectoryOptimizer::validate: invalid request";
    return false;
  }
  const std::int32_t B = config_.num_seeds;
  const std::int32_t S = req.num_samples;
  const std::int32_t D = info_.num_dof;
  const std::int32_t BS = B * S;
  const std::size_t elems = static_cast<std::size_t>(BS) * D;

  std::vector<float> q(req.position, req.position + elems);
  std::vector<float> qd(req.velocity, req.velocity + elems);
  std::vector<float> qdd(req.acceleration, req.acceleration + elems);
  std::vector<float> qddd(req.jerk, req.jerk + elems);

  out_flags.assign(static_cast<std::size_t>(B), 0);
  const float tol = config_.constraint_tolerance;

  // Check finiteness & joint limits
  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t s = 0; s < S && out_flags[b] == 0; ++s) {
      for (std::int32_t d = 0; d < D; ++d) {
        const std::size_t i = (static_cast<std::size_t>(b) * S + s) * D + d;
        if (!std::isfinite(q[i]) || !std::isfinite(qd[i]) || !std::isfinite(qdd[i]) || !std::isfinite(qddd[i]) ||
            q[i] < artifact_.joint_position_bounds[d] - tol || q[i] > artifact_.joint_position_bounds[D + d] + tol ||
            qd[i] < artifact_.joint_velocity_bounds[d] - tol || qd[i] > artifact_.joint_velocity_bounds[D + d] + tol ||
            qdd[i] < artifact_.joint_acceleration_bounds[d] - tol || qdd[i] > artifact_.joint_acceleration_bounds[D + d] + tol ||
            qddd[i] < artifact_.joint_jerk_bounds[d] - tol || qddd[i] > artifact_.joint_jerk_bounds[D + d] + tol) {
          out_flags[b] = 1;
          break;
        }
      }
    }
  }

  // Collision check via FK + discrete world & self collision
  KinematicsOutput fk;
  if (!backend_.compute_kinematics(q, BS, fk, error_out)) return false;

  if (config_.check_self_collision) {
    SelfCollisionOutput sc;
    if (!backend_.compute_self_collision(fk.robot_spheres, BS, 1.0f, SelfCollisionMode::kSum, sc, error_out)) {
      return false;
    }
    for (std::int32_t b = 0; b < B; ++b) {
      for (std::int32_t s = 0; s < S; ++s) {
        if (sc.distances[b * S + s] > tol) out_flags[b] = 1;
      }
    }
  }

  auto scene_has_obs = [](const SceneRuntime* s) {
    if (s == nullptr) return false;
    const auto& d = s->data();
    return !d.cuboids.empty() || !d.capsules.empty() || !d.cylinders.empty() ||
           !d.voxel_grids.empty() || !d.meshes.empty();
  };
  if (scene_has_obs(scene_)) {
    SceneCollisionOptions opt;
    opt.sum_distance = true;
    opt.accumulate = false;
    opt.sphere_collision_mask = active_sphere_collision_mask();
    SceneCollisionOutput wc;
    if (!backend_.compute_scene_collision(fk.robot_spheres, BS, *scene_, 1.0f, 0.0f, opt, wc, error_out)) {
      return false;
    }
    for (std::int32_t b = 0; b < B; ++b) {
      for (std::int32_t s = 0; s < S; ++s) {
        if (wc.distances[b * S + s] > tol) out_flags[b] = 1;
      }
    }
  }

  if (check_effort) {
    RneaOutput rnea;
    if (!backend_.compute_rnea_forward(q, qd, qdd, BS, false, nullptr, rnea, error_out)) return false;
    for (std::int32_t b = 0; b < B; ++b) {
      for (std::int32_t s = 0; s < S && out_flags[b] == 0; ++s) {
        for (std::int32_t d = 0; d < D; ++d) {
          const float tau = rnea.tau[(static_cast<std::size_t>(b) * S + s) * D + d];
          if (!std::isfinite(tau) ||
              tau < artifact_.joint_effort_bounds[d] - tol ||
              tau > artifact_.joint_effort_bounds[D + d] + tol) {
            out_flags[b] = 1;
            break;
          }
        }
      }
    }
  }
  return true;
}

bool TrajectoryOptimizer::optimize(const TrajectoryOptimizationRequest& req, std::string& error_out) {
  // 1. Validate request (trajectory_optimizer_runtime.cpp:2613-2675)
  if (req.start_position == nullptr || req.goal_position == nullptr ||
      req.optimized_knots == nullptr || req.trajectory_position == nullptr ||
      req.trajectory_velocity == nullptr || req.trajectory_acceleration == nullptr ||
      req.trajectory_jerk == nullptr || req.success == nullptr || req.cost == nullptr ||
      req.collision_cost == nullptr || req.trajectory_dt == nullptr || req.selected_seed == nullptr) {
    error_out = "TrajectoryOptimizer::optimize: null required pointer";
    return false;
  }
  if (req.outer_iterations != -1 && req.outer_iterations <= 0) {
    error_out = "TrajectoryOptimizer::optimize: outer_iterations must be -1 or > 0";
    return false;
  }
  const float ft_scale = (req.finetune_dt_scale > 0.0f) ? req.finetune_dt_scale : config_.finetune_dt_scale;
  if (!(ft_scale > 0.0f && ft_scale <= 1.0f)) {
    error_out = "TrajectoryOptimizer::optimize: finetune_dt_scale out of (0, 1]";
    return false;
  }
  const float path_ori_tol =
      (req.path_orientation_tolerance > 0.0f) ? req.path_orientation_tolerance
                                              : config_.default_path_orientation_tolerance;
  const float final_ori_tol = (req.final_orientation_tolerance > 0.0f) ? req.final_orientation_tolerance : config_.orientation_tolerance;
  if (path_ori_tol > kPi || final_ori_tol > kPi) {
    error_out = "TrajectoryOptimizer::optimize: orientation tolerance exceeds pi";
    return false;
  }
  if ((req.track_waypoints || req.constrain_tool_path) &&
      (req.goal_tool_positions == nullptr || req.goal_tool_quaternions == nullptr)) {
    error_out = "TrajectoryOptimizer::optimize: tool path/waypoints require goal_tool_positions and goal_tool_quaternions";
    return false;
  }
  if (req.constrain_tool_path) {
    const float dn = std::sqrt(
        req.free_position_direction[0] * req.free_position_direction[0] +
        req.free_position_direction[1] * req.free_position_direction[1] +
        req.free_position_direction[2] * req.free_position_direction[2]);
    if (!(dn > 1.0e-8f)) {
      error_out = "TrajectoryOptimizer::optimize: free_position_direction must be non-zero";
      return false;
    }
  }

  const std::int32_t B = config_.num_seeds;
  const std::int32_t K = config_.num_knots;
  const std::int32_t H = info_.trajectory_steps;
  const std::int32_t D = info_.num_dof;
  const std::int32_t T = info_.num_tool_frames;
  const std::int32_t opt_dim = K * D;

  // Prepare tool path settings & reference
  ToolPathSettings path_settings;
  if (req.track_waypoints) path_settings.mode = ToolPathMode::kWaypoints;
  else if (req.constrain_tool_path) path_settings.mode = ToolPathMode::kLine;
  else path_settings.mode = ToolPathMode::kDisabled;
  path_settings.track_orientation = req.track_orientation;
  path_settings.path_position_tolerance =
      (req.path_position_tolerance > 0.0f) ? req.path_position_tolerance
                                           : config_.default_path_position_tolerance;
  path_settings.path_orientation_tolerance = path_ori_tol;
  path_settings.final_position_tolerance = (req.final_position_tolerance > 0.0f) ? req.final_position_tolerance : config_.position_tolerance;
  path_settings.final_orientation_tolerance = final_ori_tol;
  path_settings.free_position_direction = req.free_position_direction;
  path_settings.direction_in_goal_frame = req.direction_in_goal_frame;

  std::vector<float> ref_tool_pos;
  std::vector<float> ref_tool_quat;
  if (path_settings.mode == ToolPathMode::kWaypoints) {
    ref_tool_pos.assign(req.goal_tool_positions, req.goal_tool_positions + static_cast<std::size_t>(H) * T * 3u);
    ref_tool_quat.assign(req.goal_tool_quaternions, req.goal_tool_quaternions + static_cast<std::size_t>(H) * T * 4u);
  } else if (path_settings.mode == ToolPathMode::kLine) {
    build_pose_waypoints_reference(
        req.goal_tool_positions, req.goal_tool_quaternions, 0,
        nullptr, nullptr, T, info_.spline_layout, ref_tool_pos, ref_tool_quat);
  }

  // 2. Prepare per-seed boundaries, masks & initial seeds
  std::vector<float> start_pos(static_cast<std::size_t>(B) * D);
  std::vector<float> goal_pos(static_cast<std::size_t>(B) * D);
  std::vector<float> start_vel(static_cast<std::size_t>(B) * D, 0.0f);
  std::vector<float> start_acc(static_cast<std::size_t>(B) * D, 0.0f);
  std::vector<float> zero_bd(static_cast<std::size_t>(B) * D, 0.0f);
  std::vector<std::uint8_t> seed_valid(static_cast<std::size_t>(B), 1u);
  for (std::int32_t b = 0; b < B; ++b) {
    if (req.seed_valid != nullptr) seed_valid[b] = req.seed_valid[b];
    const bool valid_b = (seed_valid[b] != 0u);
    const float* sp = (valid_b && req.seed_start_positions != nullptr)
        ? (req.seed_start_positions + b * D) : req.start_position;
    const float* gp = (valid_b && req.seed_goal_positions != nullptr)
        ? (req.seed_goal_positions + b * D) : req.goal_position;
    std::copy_n(sp, D, start_pos.data() + b * D);
    std::copy_n(gp, D, goal_pos.data() + b * D);
    if (req.start_velocity != nullptr) std::copy_n(req.start_velocity, D, start_vel.data() + b * D);
    if (req.start_acceleration != nullptr) std::copy_n(req.start_acceleration, D, start_acc.data() + b * D);
  }

  std::vector<float> seed_actions(static_cast<std::size_t>(B) * opt_dim, 0.0f);
  for (std::int32_t b = 0; b < B; ++b) {
    if (req.seed_knots != nullptr && seed_valid[b] != 0u) {
      std::copy_n(req.seed_knots + b * opt_dim, opt_dim, seed_actions.data() + b * opt_dim);
    } else {
      for (std::int32_t k = 0; k < K; ++k) {
        const float alpha = static_cast<float>(k) / static_cast<float>(K - 1);
        for (std::int32_t d = 0; d < D; ++d) {
          const float s0 = start_pos[b * D + d];
          const float g0 = goal_pos[b * D + d];
          // Add slight deterministic seed diversity for b > 0 so multi-seed explores around obstacles
          float offset = 0.0f;
          if (b > 0 && req.seed_knots == nullptr) {
            const float sign = ((b + d) % 2 == 0) ? 1.0f : -1.0f;
            offset = sign * config_.seed_perturbation_scale * static_cast<float>(b) * std::sin(kPi * alpha);
          }
          const float qv = s0 + alpha * (g0 - s0) + offset;
          seed_actions[b * opt_dim + k * D + d] = std::min(
              std::max(qv, artifact_.joint_position_bounds[d]),
              artifact_.joint_position_bounds[D + d]);
        }
      }
    }
  }

  std::vector<float> max_v(static_cast<std::size_t>(D));
  std::vector<float> max_a(static_cast<std::size_t>(D));
  std::vector<float> max_j(static_cast<std::size_t>(D));
  for (std::int32_t d = 0; d < D; ++d) {
    max_v[d] = std::min(-artifact_.joint_velocity_bounds[d], artifact_.joint_velocity_bounds[D + d]);
    max_a[d] = std::min(-artifact_.joint_acceleration_bounds[d], artifact_.joint_acceleration_bounds[D + d]);
    max_j[d] = std::min(-artifact_.joint_jerk_bounds[d], artifact_.joint_jerk_bounds[D + d]);
  }

  std::vector<std::int32_t> idxs(static_cast<std::size_t>(B));
  for (std::int32_t b = 0; b < B; ++b) idxs[b] = b;
  std::vector<std::uint32_t> impl_vec(static_cast<std::size_t>(B), 1u);
  std::vector<float> traj_dt(static_cast<std::size_t>(B), config_.trajectory_dt);

  auto compute_required_dt_batch = [&](const std::vector<float>& knots, float dt_scale, std::vector<float>& dt_io) -> bool {
    BSplineTimeScaledDtParams dtp;
    dtp.batch_size = B;
    dtp.num_knots = K;
    dtp.degree = 3;
    dtp.interpolation_steps = config_.interpolation_steps;
    dtp.padded_horizon = H;
    dtp.epsilon = config_.dt_epsilon;
    dtp.minimum_dt = config_.minimum_dt;
    dtp.maximum_dt = config_.maximum_dt;
    std::vector<float> per_step;
    if (!backend_.compute_bspline_time_scaled_dt(
            knots, start_pos, start_vel, start_acc, zero_bd,
            goal_pos, zero_bd, zero_bd, zero_bd,
            idxs, idxs, dt_io, impl_vec, max_v, max_a, max_j, dtp, per_step, error_out)) {
      return false;
    }
    for (std::int32_t b = 0; b < B; ++b) {
      float m = config_.minimum_dt;
      for (std::int32_t h = 0; h < H; ++h) m = std::max(m, per_step[b * H + h]);
      dt_io[b] = std::min(std::max(m * dt_scale, config_.minimum_dt), config_.maximum_dt);
    }
    return true;
  };

  if (!compute_required_dt_batch(seed_actions, config_.initial_dt_scale, traj_dt)) return false;
  // Moving start margin (mirrors trajectory_waypoints_cuda.cu:12-23)
  if (req.start_velocity != nullptr || req.start_acceleration != nullptr) {
    for (std::int32_t b = 0; b < B; ++b) {
      bool moving = false;
      for (std::int32_t d = 0; d < D; ++d) {
        if (start_vel[b * D + d] != 0.0f || start_acc[b * D + d] != 0.0f) {
          moving = true;
          break;
        }
      }
      if (moving) traj_dt[b] = std::min(config_.maximum_dt, std::max(traj_dt[b] * config_.moving_start_dt_scale, config_.trajectory_dt));
    }
  }

  // Rollout evaluation helper: evaluates batch of size M (where each item maps to seed_map[m] in [0..B-1])
  auto evaluate_batch = [&](
      const std::vector<float>& knots_in,
      const std::vector<std::int32_t>& seed_map,
      const std::vector<float>& dt_per_seed,
      bool need_grad,
      float world_eta,
      std::vector<float>& out_total_cost,
      std::vector<float>& out_grad_knots,
      std::vector<float>* out_coll_sum,
      BSplineForwardOutput* out_bspline,
      KinematicsOutput* out_fk) -> bool {
    const std::int32_t M = static_cast<std::int32_t>(seed_map.size());
    BSplineForwardParams fp;
    fp.batch_size = M;
    fp.num_knots = K;
    fp.degree = 3;
    fp.interpolation_steps = config_.interpolation_steps;
    fp.padded_horizon = H;
    BSplineForwardOutput bs;
    if (!backend_.compute_bspline_forward(
            knots_in, start_pos, start_vel, start_acc, zero_bd,
            goal_pos, zero_bd, zero_bd, zero_bd,
            seed_map, seed_map, dt_per_seed, impl_vec, fp, bs, error_out)) {
      return false;
    }

    std::vector<float> state_dt_m(static_cast<std::size_t>(M));
    for (std::int32_t m = 0; m < M; ++m) state_dt_m[m] = dt_per_seed[seed_map[m]];

    // C-Space state cost & gradients
    CspaceStateCostParams csp;
    csp.batch_size = M;
    csp.horizon = H;
    csp.bound_weights = {
        config_.state_bound_weight[0], config_.state_bound_weight[1], config_.state_bound_weight[2],
        config_.state_bound_weight[3], config_.check_effort_limits ? config_.state_bound_weight[4] : 0.0f};
    csp.reg_weights = config_.state_regularization_weight;
    csp.activation_distance = config_.state_activation_distance;
    csp.compute_effort = config_.check_effort_limits;
    csp.write_state_grad = need_grad;
    csp.write_effort_grad = (need_grad && config_.check_effort_limits);
    csp.retime_weights = true;
    csp.retime_regularization_weights = true;

    std::vector<float> effort_buf;
    if (config_.check_effort_limits) {
      RneaOutput rnea;
      if (!backend_.compute_rnea_forward(bs.position, bs.velocity, bs.acceleration, M * H, false, nullptr, rnea, error_out)) {
        return false;
      }
      effort_buf = std::move(rnea.tau);
    }
    CspaceStateCostOutput cs_out;
    if (!backend_.compute_cspace_state_cost(
            bs.position, bs.velocity, bs.acceleration, bs.jerk, effort_buf,
            state_dt_m, goal_pos, seed_map, csp, cs_out, error_out)) {
      return false;
    }

    // Fused FK + Self/World Collision (+ Kinematics Backward when !use_pose && need_grad)
    auto scene_has_obs = [](const SceneRuntime* s) {
      if (s == nullptr) return false;
      const auto& d = s->data();
      return !d.cuboids.empty() || !d.capsules.empty() || !d.cylinders.empty() || !d.voxel_grids.empty() || !d.meshes.empty();
    };
    const bool use_pose = (path_settings.mode != ToolPathMode::kDisabled);
    ComputeBackend::FusedFkCollisionParams fkp;
    fkp.batch_size = M * H;
    fkp.horizon = 1;
    fkp.swept = false;
    fkp.check_self_collision = config_.check_self_collision;
    fkp.self_collision_weight = config_.self_collision_weight / static_cast<float>(config_.interpolation_steps);
    fkp.self_collision_mode = SelfCollisionMode::kSum;
    fkp.check_world_collision = scene_has_obs(scene_);
    fkp.world_collision_weight = config_.world_collision_weight;
    fkp.world_activation_distance = world_eta;
    fkp.sphere_collision_mask = active_sphere_collision_mask();
    fkp.run_kinematics_backward = (need_grad && !use_pose);
    fkp.export_fk = (use_pose || out_fk != nullptr);
    fkp.export_grad_spheres = (need_grad && use_pose);

    ComputeBackend::FusedFkCollisionOutput fk_fused;
    if (!backend_.compute_fk_collision_fused(bs.position, scene_, fkp, fk_fused, error_out)) {
      return false;
    }
    const std::vector<float>& self_coll_cost = fk_fused.self_distances;
    const std::vector<float>& world_coll_cost = fk_fused.world_distances;

    std::vector<float> pose_pos_cost, pose_rot_cost, grad_tool_pos, grad_tool_quat;
    if (use_pose) {
      eval_trajectory_pose_cost(
          fk_fused.fk.tool_positions, fk_fused.fk.tool_quaternions_wxyz,
          ref_tool_pos, ref_tool_quat, path_settings,
          M, H, T,
          config_.tool_pose_running_weight[0], config_.tool_pose_running_weight[1],
          config_.tool_pose_terminal_weight[0], config_.tool_pose_terminal_weight[1],
          pose_pos_cost, pose_rot_cost, grad_tool_pos, grad_tool_quat);
    }

    if (!backend_.compute_trajopt_cost_reduce(
            cs_out.cost, world_coll_cost, self_coll_cost,
            pose_pos_cost, pose_rot_cost, M, H, T, use_pose, out_total_cost, error_out)) {
      return false;
    }

    if (out_coll_sum != nullptr) {
      out_coll_sum->assign(static_cast<std::size_t>(M), 0.0f);
      for (std::int32_t m = 0; m < M; ++m) {
        float s = 0.0f;
        for (std::int32_t h = 0; h < H; ++h) s += world_coll_cost[m * H + h] + self_coll_cost[m * H + h];
        (*out_coll_sum)[m] = s;
      }
    }

    if (need_grad) {
      KinematicsBackwardOutput kb;
      if (use_pose) {
        if (!backend_.compute_kinematics_backward(
                fk_fused.fk.cumul_transforms, fk_fused.grad_spheres, grad_tool_pos, grad_tool_quat, M * H, kb, error_out)) {
          return false;
        }
      } else {
        kb.grad_q = std::move(fk_fused.grad_q);
      }

      // Compute effort gradient backpropagation (∂tau/∂q, ∂tau/∂qd, ∂tau/∂qdd)^T * grad_tau
      // for any active timesteps where grad_tau != 0 so L-BFGS gradient matches effort cost.
      std::vector<float> eff_gp, eff_gv, eff_ga;
      bool use_effort_bwd = false;
      if (config_.check_effort_limits && !cs_out.grad_tau.empty()) {
        std::vector<std::int32_t> active_steps;
        for (std::int32_t s = 0; s < M * H; ++s) {
          bool nz = false;
          for (std::int32_t d = 0; d < D; ++d) {
            if (cs_out.grad_tau[static_cast<std::size_t>(s) * D + d] != 0.0f) {
              nz = true;
              break;
            }
          }
          if (nz) active_steps.push_back(s);
        }
        if (!active_steps.empty()) {
          use_effort_bwd = true;
          const std::size_t state_sz = static_cast<std::size_t>(M) * H * D;
          eff_gp.assign(state_sz, 0.0f);
          eff_gv.assign(state_sz, 0.0f);
          eff_ga.assign(state_sz, 0.0f);
          const float eps = config_.effort_fd_epsilon;
          const std::int32_t N_act = static_cast<std::int32_t>(active_steps.size());
          // 3 * D perturbed evaluations per active step (q+eps, qd+eps, qdd+eps)
          const std::int32_t pert_batch = N_act * 3 * D;
          std::vector<float> pq(static_cast<std::size_t>(pert_batch) * D);
          std::vector<float> pqd(static_cast<std::size_t>(pert_batch) * D);
          std::vector<float> pqdd(static_cast<std::size_t>(pert_batch) * D);
          for (std::int32_t ai = 0; ai < N_act; ++ai) {
            const std::size_t s_off = static_cast<std::size_t>(active_steps[ai]) * D;
            for (std::int32_t d = 0; d < D; ++d) {
              for (int kind = 0; kind < 3; ++kind) {
                const std::size_t row = (static_cast<std::size_t>(ai) * 3 * D + kind * D + d) * D;
                std::copy_n(bs.position.data() + s_off, D, pq.data() + row);
                std::copy_n(bs.velocity.data() + s_off, D, pqd.data() + row);
                std::copy_n(bs.acceleration.data() + s_off, D, pqdd.data() + row);
                if (kind == 0) pq[row + d] += eps;
                else if (kind == 1) pqd[row + d] += eps;
                else pqdd[row + d] += eps;
              }
            }
          }
          RneaOutput rnea_p;
          if (!backend_.compute_rnea_forward(pq, pqd, pqdd, pert_batch, false, nullptr, rnea_p, error_out)) {
            return false;
          }
          const float inv_eps = 1.0f / eps;
          for (std::int32_t ai = 0; ai < N_act; ++ai) {
            const std::size_t s_off = static_cast<std::size_t>(active_steps[ai]) * D;
            for (std::int32_t d = 0; d < D; ++d) {
              float g_q = 0.0f, g_qd = 0.0f, g_qdd = 0.0f;
              const std::size_t r0 = (static_cast<std::size_t>(ai) * 3 * D + 0 * D + d) * D;
              const std::size_t r1 = (static_cast<std::size_t>(ai) * 3 * D + 1 * D + d) * D;
              const std::size_t r2 = (static_cast<std::size_t>(ai) * 3 * D + 2 * D + d) * D;
              for (std::int32_t j = 0; j < D; ++j) {
                const float gt = cs_out.grad_tau[s_off + j];
                const float t0 = effort_buf[s_off + j];
                g_q += gt * (rnea_p.tau[r0 + j] - t0) * inv_eps;
                g_qd += gt * (rnea_p.tau[r1 + j] - t0) * inv_eps;
                g_qdd += gt * (rnea_p.tau[r2 + j] - t0) * inv_eps;
              }
              eff_gp[s_off + d] = g_q;
              eff_gv[s_off + d] = g_qd;
              eff_ga[s_off + d] = g_qdd;
            }
          }
        }
      }

      BSplineBackwardParams bp;
      bp.batch_size = M;
      bp.num_knots = K;
      bp.degree = 3;
      bp.interpolation_steps = config_.interpolation_steps;
      bp.padded_horizon = H;
      bp.use_effort = use_effort_bwd;
      BSplineBackwardOutput bwd;
      if (!backend_.compute_bspline_backward(
              cs_out.grad_pos, cs_out.grad_vel, cs_out.grad_acc, cs_out.grad_jerk,
              kb.grad_q, eff_gp, eff_gv, eff_ga, dt_per_seed, seed_map, impl_vec, bp, bwd, error_out)) {
        return false;
      }
      out_grad_knots = std::move(bwd.grad_knots);
    }

    if (out_bspline != nullptr) *out_bspline = std::move(bs);
    if (out_fk != nullptr) *out_fk = std::move(fk_fused.fk);
    return true;
  };

  // L-BFGS state across passes
  const std::int32_t history_m = config_.lbfgs_history_m;
  const std::vector<float>& ls_scales = config_.line_search_scales;
  const std::int32_t ls_k = static_cast<std::int32_t>(ls_scales.size());
  std::vector<float> step_max(static_cast<std::size_t>(opt_dim), 0.5f);
  for (std::int32_t k = 0; k < K; ++k) {
    for (std::int32_t d = 0; d < D; ++d) {
      step_max[k * D + d] =
          config_.lbfgs_step_scale * (artifact_.joint_position_bounds[D + d] - artifact_.joint_position_bounds[d]);
    }
  }

  LineSearchParams ls_params;
  ls_params.scales = ls_scales;
  ls_params.c_1 = config_.line_search_c1;
  ls_params.c_2 = config_.line_search_c2;
  ls_params.mode = config_.line_search_mode;
  ls_params.backtracking = config_.line_search_backtracking;
  ls_params.convergence_iteration = config_.convergence_iteration;
  ls_params.cost_delta_threshold = config_.cost_delta_threshold;
  ls_params.cost_relative_threshold = config_.cost_relative_threshold;

  LbfgsParams lbfgs_params;
  lbfgs_params.history_m = history_m;
  lbfgs_params.epsilon = config_.lbfgs_epsilon;
  lbfgs_params.stable_mode = config_.lbfgs_stable_mode;
  lbfgs_params.use_geometric_scaling = config_.lbfgs_use_geometric_scaling;
  lbfgs_params.scale_step = config_.lbfgs_scale_step;
  lbfgs_params.step_max = step_max;
  lbfgs_params.candidate_scales = ls_scales;

  const bool can_use_gpu_loop =
      backend_.supports_gpu_trajopt_loop() &&
      (path_settings.mode == ToolPathMode::kDisabled) &&
      !config_.check_effort_limits;
  bool gpu_loop_pending_init = false;
  bool gpu_loop_pending_clear = true;
  std::vector<float> gpu_loop_init_actions;

  LineSearchState ls_state;
  LbfgsState lbfgs_state;
  auto init_lbfgs_from_actions = [&](const std::vector<float>& actions, const std::vector<float>& dt_cur, bool clear_history) -> bool {
    if (can_use_gpu_loop) {
      gpu_loop_pending_init = true;
      gpu_loop_pending_clear = clear_history;
      gpu_loop_init_actions = actions;
      ls_state.best_action = actions;
      return true;
    }
    std::vector<float> c0, g0;
    if (!evaluate_batch(actions, idxs, dt_cur, true, config_.collision_activation_distance, c0, g0, nullptr, nullptr, nullptr)) {
      return false;
    }
    ls_state.best_cost = c0;
    ls_state.best_action = actions;
    ls_state.exploration_cost = c0;
    ls_state.exploration_action = actions;
    ls_state.exploration_gradient = g0;
    ls_state.selected_cost = c0;
    ls_state.selected_action = actions;
    ls_state.selected_gradient = g0;
    ls_state.beta.assign(static_cast<std::size_t>(B), 1.0f);
    ls_state.best_iteration.assign(static_cast<std::size_t>(B), 1);
    ls_state.current_iteration.assign(static_cast<std::size_t>(B), 1);
    ls_state.converged.assign(static_cast<std::size_t>(B), 0u);
    ls_state.curvature_update_valid.assign(static_cast<std::size_t>(B), 0u);
    ls_state.line_search_status.assign(static_cast<std::size_t>(B), 0);
    ls_state.line_search_index.assign(static_cast<std::size_t>(B), 0);

    lbfgs_state.x_0 = actions;
    lbfgs_state.grad_0 = g0;
    lbfgs_state.step_direction.assign(static_cast<std::size_t>(B) * opt_dim, 0.0f);
    for (std::int32_t b = 0; b < B; ++b) {
      float max_ratio = 1.0f;
      for (std::int32_t i = 0; i < opt_dim; ++i) {
        const float raw = -config_.lbfgs_initial_step_scale * g0[b * opt_dim + i];
        max_ratio = std::max(max_ratio, std::fabs(raw) / std::max(step_max[i], 1.0e-6f));
      }
      for (std::int32_t i = 0; i < opt_dim; ++i) {
        lbfgs_state.step_direction[b * opt_dim + i] = (-config_.lbfgs_initial_step_scale * g0[b * opt_dim + i]) / max_ratio;
      }
    }
    if (clear_history || lbfgs_state.rho_buffer.empty()) {
      lbfgs_state.rho_buffer.assign(static_cast<std::size_t>(history_m) * B, 0.0f);
      lbfgs_state.y_buffer.assign(static_cast<std::size_t>(history_m) * B * opt_dim, 0.0f);
      lbfgs_state.s_buffer.assign(static_cast<std::size_t>(history_m) * B * opt_dim, 0.0f);
      lbfgs_state.history_head.assign(static_cast<std::size_t>(B), 0);
      lbfgs_state.history_count.assign(static_cast<std::size_t>(B), 0);
    }
    lbfgs_state.candidates.assign(static_cast<std::size_t>(B) * ls_k * opt_dim, 0.0f);
    for (std::int32_t b = 0; b < B; ++b) {
      for (std::int32_t k = 0; k < ls_k; ++k) {
        const float alpha = ls_state.beta[b] * ls_scales[k];
        for (std::int32_t i = 0; i < opt_dim; ++i) {
          lbfgs_state.candidates[(b * ls_k + k) * opt_dim + i] =
              actions[b * opt_dim + i] + alpha * lbfgs_state.step_direction[b * opt_dim + i];
        }
      }
    }
    return true;
  };

  std::vector<std::int32_t> cand_seed_map(static_cast<std::size_t>(B) * ls_k);
  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t k = 0; k < ls_k; ++k) cand_seed_map[b * ls_k + k] = b;
  }

  auto run_lbfgs_iterations = [&](std::int32_t iterations, const std::vector<float>& dt_cur) -> bool {
    if (can_use_gpu_loop) {
      ComputeBackend::TrajOptLbfgsLoopParams lp;
      lp.batch_size = B;
      lp.num_knots = K;
      lp.padded_horizon = H;
      lp.interpolation_steps = config_.interpolation_steps;
      lp.iterations = iterations;
      lp.init_from_actions = gpu_loop_pending_init;
      lp.clear_history = gpu_loop_pending_clear;
      lp.use_exploration_for_lbfgs = false;
      lp.skip_last_lbfgs_step = false;
      lp.start_pos = start_pos;
      lp.start_vel = start_vel;
      lp.start_acc = start_acc;
      lp.start_jerk = zero_bd;
      lp.goal_pos = goal_pos;
      lp.traj_dt = dt_cur;
      lp.implicit_goal = impl_vec;

      lp.cspace_params.batch_size = B;
      lp.cspace_params.horizon = H;
      lp.cspace_params.bound_weights = {
          config_.state_bound_weight[0], config_.state_bound_weight[1], config_.state_bound_weight[2],
          config_.state_bound_weight[3], 0.0f};
      lp.cspace_params.reg_weights = config_.state_regularization_weight;
      lp.cspace_params.activation_distance = config_.state_activation_distance;
      lp.cspace_params.compute_effort = false;
      lp.cspace_params.write_state_grad = true;
      lp.cspace_params.write_effort_grad = false;
      lp.cspace_params.retime_weights = true;
      lp.cspace_params.retime_regularization_weights = true;

      lp.swept = false;
      lp.enable_speed_metric = false;
      lp.check_self_collision = config_.check_self_collision;
      lp.self_collision_weight = config_.self_collision_weight / static_cast<float>(config_.interpolation_steps);
      lp.self_collision_mode = SelfCollisionMode::kSum;
      lp.check_world_collision = (scene_ != nullptr);
      lp.world_collision_weight = config_.world_collision_weight;
      lp.world_activation_distance = config_.collision_activation_distance;
      lp.sphere_collision_mask = active_sphere_collision_mask();

      lp.lbfgs_initial_step_scale = config_.lbfgs_initial_step_scale;
      lp.ls_params = ls_params;
      lp.lbfgs_params = lbfgs_params;

      ComputeBackend::TrajOptLbfgsLoopOutput lout;
      if (!backend_.solve_trajopt_lbfgs_loop(gpu_loop_init_actions, scene_, lp, lout, error_out)) {
        return false;
      }
      gpu_loop_pending_init = false;
      ls_state.best_action = std::move(lout.best_action);
      ls_state.best_cost = std::move(lout.best_cost);
      return true;
    }
    for (std::int32_t it = 0; it < iterations; ++it) {
      std::vector<float> cand_cost, cand_grad;
      if (!evaluate_batch(lbfgs_state.candidates, cand_seed_map, dt_cur, true,
                          config_.collision_activation_distance, cand_cost, cand_grad, nullptr, nullptr, nullptr)) {
        return false;
      }
      if (!backend_.compute_line_search_step(
              cand_cost, lbfgs_state.candidates, cand_grad, lbfgs_state.step_direction,
              B, opt_dim, ls_params, ls_state, error_out)) {
        return false;
      }
      if (!backend_.compute_lbfgs_step(
              ls_state.selected_action, ls_state.selected_gradient,
              ls_state.curvature_update_valid, ls_state.line_search_status, ls_state.beta,
              B, opt_dim, lbfgs_params, lbfgs_state, error_out)) {
        return false;
      }
    }
    return true;
  };

  // Validate & retain helper
  std::vector<float> retained_knots = seed_actions;
  std::vector<float> retained_dt = traj_dt;
  std::vector<float> retained_cost(static_cast<std::size_t>(B), std::numeric_limits<float>::infinity());
  std::vector<float> retained_coll(static_cast<std::size_t>(B), 0.0f);
  std::vector<float> retained_rank(static_cast<std::size_t>(B), std::numeric_limits<float>::infinity());
  std::vector<std::uint8_t> retained_success(static_cast<std::size_t>(B), 0u);
  BSplineForwardOutput retained_bs;

  auto evaluate_and_retain = [&](std::vector<float>& dt_cur, bool first_pass) -> bool {
    // Run compute_required_dt twice when moving start / timeopt is active so boundary knots & dt converge
    if (!compute_required_dt_batch(ls_state.best_action, 1.0f, dt_cur)) return false;
    if (config_.enable_timeopt || req.start_velocity != nullptr || req.start_acceleration != nullptr) {
      if (!compute_required_dt_batch(ls_state.best_action, 1.0f, dt_cur)) return false;
    }
    std::vector<float> c_eval, unused_grad, coll_eval;
    BSplineForwardOutput bs_eval;
    KinematicsOutput fk_eval;
    if (!evaluate_batch(ls_state.best_action, idxs, dt_cur, false, 0.0f,
                        c_eval, unused_grad, &coll_eval, &bs_eval, &fk_eval)) {
      return false;
    }
    // Validate native trajectory (bounds, collision, effort)
    TrajectoryValidationRequest vreq;
    vreq.position = bs_eval.position.data();
    vreq.velocity = bs_eval.velocity.data();
    vreq.acceleration = bs_eval.acceleration.data();
    vreq.jerk = bs_eval.jerk.data();
    vreq.num_samples = H;
    std::vector<std::int32_t> val_flags;
    if (!validate(vreq, val_flags, error_out)) return false;

    // Validate tool path if constrained
    std::vector<std::int32_t> path_viol(static_cast<std::size_t>(B), 0);
    if (path_settings.mode != ToolPathMode::kDisabled) {
      std::vector<std::int32_t> counts(static_cast<std::size_t>(B), H);
      std::vector<float> prog;
      compute_reference_progress(counts.data(), B, H, info_.spline_layout, prog);
      validate_tool_path(
          fk_eval.tool_positions.data(), fk_eval.tool_quaternions_wxyz.data(),
          ref_tool_pos.data(), ref_tool_quat.data(), prog.data(), counts.data(),
          path_settings, B, H, T, info_.spline_layout, path_viol);
    }

    if (first_pass) retained_bs = bs_eval;
    for (std::int32_t b = 0; b < B; ++b) {
      const bool feasible = (seed_valid[b] != 0u) && (val_flags[b] == 0) && (path_viol[b] == 0) &&
                            (coll_eval[b] <= config_.constraint_tolerance);
      float rank = c_eval[b];
      if (feasible) {
        float acc_sum = 0.0f, jerk_sum = 0.0f;
        const std::int32_t trim = std::max<std::int32_t>(0, config_.rank_horizon_trim);
        const std::int32_t h_lo = std::min<std::int32_t>(trim, std::max<std::int32_t>(0, H - 1));
        const std::int32_t h_hi = std::min<std::int32_t>(H, std::max<std::int32_t>(h_lo + 1, H - trim));
        for (std::int32_t h = h_lo; h < h_hi; ++h) {
          for (std::int32_t d = 0; d < D; ++d) {
            const std::size_t idx = (static_cast<std::size_t>(b) * H + h) * D + d;
            acc_sum += std::fabs(bs_eval.acceleration[idx]);
            jerk_sum += std::fabs(bs_eval.jerk[idx]);
          }
        }
        const float denom = static_cast<float>(std::max<std::int32_t>(1, (h_hi - h_lo) * D));
        rank = dt_cur[b] * config_.rank_dt_weight +
               (acc_sum / denom) * config_.rank_acc_weight +
               (jerk_sum / denom) * config_.rank_jerk_weight;
      }

      const bool take = first_pass ||
          (feasible && (retained_success[b] == 0u || dt_cur[b] <= retained_dt[b])) ||
          (retained_success[b] == 0u && !feasible && c_eval[b] <= retained_cost[b]);
      if (take) {
        retained_success[b] = feasible ? 1u : 0u;
        retained_dt[b] = dt_cur[b];
        retained_cost[b] = c_eval[b];
        retained_coll[b] = coll_eval[b];
        retained_rank[b] = rank;
        std::copy_n(ls_state.best_action.data() + b * opt_dim, opt_dim, retained_knots.data() + b * opt_dim);
        const std::size_t off = static_cast<std::size_t>(b) * H * D;
        std::copy_n(bs_eval.position.data() + off, H * D, retained_bs.position.data() + off);
        std::copy_n(bs_eval.velocity.data() + off, H * D, retained_bs.velocity.data() + off);
        std::copy_n(bs_eval.acceleration.data() + off, H * D, retained_bs.acceleration.data() + off);
        std::copy_n(bs_eval.jerk.data() + off, H * D, retained_bs.jerk.data() + off);
      }
    }
    return true;
  };

  auto any_retained_success = [&]() -> bool {
    for (std::uint8_t s : retained_success) if (s != 0u) return true;
    return false;
  };

  // 3. Initial optimization pass + optional outer_iterations continuation
  const std::int32_t initial_budget = (req.outer_iterations > 0)
      ? (req.outer_iterations * config_.initial_check_interval)
      : config_.max_iterations;
  initial_iterations_ = 0;
  std::vector<float> opt_dt = traj_dt;

  const std::int32_t first_iters = std::min(initial_budget, config_.initial_check_interval);
  if (!init_lbfgs_from_actions(seed_actions, opt_dt, true)) return false;
  if (!run_lbfgs_iterations(first_iters, opt_dt)) return false;
  initial_iterations_ += first_iters;
  if (!evaluate_and_retain(traj_dt, true)) return false;

  while (initial_iterations_ < initial_budget && !any_retained_success()) {
    const std::int32_t chunk = std::min(config_.initial_check_interval, initial_budget - initial_iterations_);
    traj_dt = opt_dt;
    if (!run_lbfgs_iterations(chunk, opt_dt)) return false;
    initial_iterations_ += chunk;
    if (!evaluate_and_retain(traj_dt, false)) return false;
  }

  // 4. Finetune passes (fallback runs AFTER TimeOpt, matching trajectory_optimizer_runtime.cpp:3047-3072)
  const bool base_succeeded = any_retained_success();
  const std::int32_t ft_attempts = (req.finetune_attempts >= 0) ? req.finetune_attempts : config_.finetune_attempts;
  const std::vector<float> saved_knots = retained_knots;
  const std::vector<float> saved_dt = retained_dt;
  const std::vector<float> saved_cost = retained_cost;
  const std::vector<float> saved_coll = retained_coll;
  const std::vector<float> saved_rank = retained_rank;
  const std::vector<std::uint8_t> saved_success = retained_success;
  const BSplineForwardOutput saved_bs = retained_bs;

  if (base_succeeded && ft_attempts > 0) {
    for (std::int32_t attempt = 0; attempt < ft_attempts; ++attempt) {
      std::vector<float> ft_dt = retained_dt;
      if (!compute_required_dt_batch(retained_knots, ft_scale, ft_dt)) return false;
      if (!init_lbfgs_from_actions(retained_knots, ft_dt, false)) return false;
      if (!run_lbfgs_iterations(config_.refinement_iterations, ft_dt)) return false;
      if (!evaluate_and_retain(ft_dt, false)) return false;
    }
  }

  // 5. Optional integrated TimeOpt + dense validation + final selection (with post-TimeOpt fallback)
  std::int32_t best_seed = -1;
  bool any_seed_valid = false;
  for (std::uint8_t sv : seed_valid) if (sv != 0u) any_seed_valid = true;

  auto finish_with_timeopt = [&]() -> bool {
    best_seed = -1;
    std::fill(to_pos_.begin(), to_pos_.end(), 0.0f);
    std::fill(to_vel_.begin(), to_vel_.end(), 0.0f);
    std::fill(to_acc_.begin(), to_acc_.end(), 0.0f);
    std::fill(to_jerk_.begin(), to_jerk_.end(), 0.0f);
    to_dt_ = 0.0f;
    to_duration_ = 0.0f;
    to_sample_count_ = 0;
    std::fill(to_timing_controls_.begin(), to_timing_controls_.end(), 0.0f);
    std::fill(to_spatial_controls_.begin(), to_spatial_controls_.end(), 0.0f);

    if (config_.enable_timeopt && timeopt_) {
      std::vector<std::uint8_t> to_valid(static_cast<std::size_t>(B), 0u);
      if (any_seed_valid) {
        std::vector<float> knot_dt_vec(static_cast<std::size_t>(B));
        for (std::int32_t b = 0; b < B; ++b) {
          knot_dt_vec[b] = retained_dt[b] * static_cast<float>(config_.interpolation_steps);
        }
        TrajectoryTimeOptRequest to_req;
        to_req.knots = retained_knots.data();
        to_req.start_position = start_pos.data();
        to_req.goal_position = goal_pos.data();
        to_req.knot_dt = knot_dt_vec.data();
        to_req.start_velocity = req.start_velocity ? start_vel.data() : nullptr;
        to_req.start_acceleration = req.start_acceleration ? start_acc.data() : nullptr;
        const auto to_res = timeopt_->timeopt(to_req);

        std::vector<float> sample_times(static_cast<std::size_t>(B) * timeopt_capacity_, 0.0f);
        std::vector<float> sample_dt_b(static_cast<std::size_t>(B), 0.0f);
        std::vector<std::int32_t> counts_b(static_cast<std::size_t>(B), 0);
        for (std::int32_t b = 0; b < B; ++b) {
          if (seed_valid[b] != 0u && to_res.success[b] != 0u && std::isfinite(to_res.duration[b])) {
            const std::int32_t intervals = std::max<std::int32_t>(
                1, static_cast<std::int32_t>(std::ceil(to_res.duration[b] / config_.interpolation_dt)));
            if (intervals < timeopt_capacity_) {
              counts_b[b] = intervals + 1;
              sample_dt_b[b] = to_res.duration[b] / static_cast<float>(intervals);
              for (std::int32_t i = 0; i < timeopt_capacity_; ++i) {
                sample_times[b * timeopt_capacity_ + i] =
                    (i < counts_b[b]) ? (sample_dt_b[b] * static_cast<float>(i)) : to_res.duration[b];
              }
            }
          }
        }
        const auto to_samp = timeopt_->sample(sample_times.data(), timeopt_capacity_);

        const std::size_t dense_elems = static_cast<std::size_t>(B) * timeopt_capacity_ * D;
        std::vector<float> scaled_pos(to_samp.position, to_samp.position + dense_elems);
        std::vector<float> scaled_vel(to_samp.velocity, to_samp.velocity + dense_elems);
        std::vector<float> scaled_acc(to_samp.acceleration, to_samp.acceleration + dense_elems);
        std::vector<float> scaled_jerk(to_samp.jerk, to_samp.jerk + dense_elems);
        if (config_.execution_speed_scale != 1.0f) {
          scale_trajectory_derivatives(
              scaled_vel.data(), scaled_acc.data(), scaled_jerk.data(),
              static_cast<std::int32_t>(dense_elems), config_.execution_speed_scale);
        }
        for (std::int32_t b = 0; b < B; ++b) {
          if (counts_b[b] <= 0) {
            const std::size_t boff = static_cast<std::size_t>(b) * timeopt_capacity_ * D;
            for (std::int32_t i = 0; i < timeopt_capacity_; ++i) {
              for (std::int32_t d = 0; d < D; ++d) {
                scaled_pos[boff + i * D + d] = start_pos[b * D + d];
                scaled_vel[boff + i * D + d] = 0.0f;
                scaled_acc[boff + i * D + d] = 0.0f;
                scaled_jerk[boff + i * D + d] = 0.0f;
              }
            }
          }
        }

        // Always enforce effort limits on TimeOpt dense validation (trajectory_optimizer_runtime.cpp:2227-2229, 2972)
        TrajectoryValidationRequest dense_vreq;
        dense_vreq.position = scaled_pos.data();
        dense_vreq.velocity = scaled_vel.data();
        dense_vreq.acceleration = scaled_acc.data();
        dense_vreq.jerk = scaled_jerk.data();
        dense_vreq.num_samples = timeopt_capacity_;
        std::vector<std::int32_t> dense_val_flags;
        if (!validate_impl(dense_vreq, true, dense_val_flags, error_out)) return false;

        std::vector<std::int32_t> dense_path_viol(static_cast<std::size_t>(B), 0);
        if (path_settings.mode != ToolPathMode::kDisabled) {
          KinematicsOutput dense_fk;
          if (!backend_.compute_kinematics(scaled_pos, B * timeopt_capacity_, dense_fk, error_out)) {
            return false;
          }
          validate_tool_path(
              dense_fk.tool_positions.data(), dense_fk.tool_quaternions_wxyz.data(),
              ref_tool_pos.data(), ref_tool_quat.data(), to_samp.progress, counts_b.data(),
              path_settings, B, timeopt_capacity_, T, info_.spline_layout, dense_path_viol);
        }

        float best_dur = std::numeric_limits<float>::infinity();
        for (std::int32_t b = 0; b < B; ++b) {
          const bool ok_b = (seed_valid[b] != 0u && to_res.success[b] != 0u && counts_b[b] > 0 &&
                             std::isfinite(to_res.duration[b]) && dense_val_flags[b] == 0 && dense_path_viol[b] == 0);
          to_valid[b] = ok_b ? 1u : 0u;
          // Unconditionally overwrite retained_success[b] with TimeOpt validity (rank_timeopt parity)
          retained_success[b] = to_valid[b];
          if (ok_b && to_res.duration[b] < best_dur) {
            best_dur = to_res.duration[b];
            best_seed = b;
          }
        }
        if (best_seed >= 0) {
          gather_timeopt_output(
              to_samp.position, to_samp.velocity, to_samp.acceleration, to_samp.jerk,
              sample_dt_b.data(), to_res.duration, counts_b.data(), to_res.timing_controls,
              to_valid.data(), best_seed, B, timeopt_capacity_, D,
              to_pos_.data(), to_vel_.data(), to_acc_.data(), to_jerk_.data(),
              &to_dt_, &to_duration_, &to_sample_count_, to_timing_controls_.data());
          gather_timeopt_spatial_controls(
              retained_knots.data(), start_pos.data(),
              req.start_velocity ? start_vel.data() : nullptr,
              req.start_acceleration ? start_acc.data() : nullptr,
              goal_pos.data(), knot_dt_vec.data(),
              to_valid.data(), best_seed, B, K, D, to_spatial_controls_.data());
        }
      } else {
        std::fill(retained_success.begin(), retained_success.end(), 0u);
      }
    }

    const bool any_feas = any_retained_success();
    if (best_seed < 0) {
      float best_rank = std::numeric_limits<float>::infinity();
      for (std::int32_t b = 0; b < B; ++b) {
        if (any_feas && retained_success[b] == 0u) continue;
        if (retained_rank[b] < best_rank) {
          best_rank = retained_rank[b];
          best_seed = b;
        }
      }
    }
    return true;
  };

  if (!finish_with_timeopt()) return false;
  if (base_succeeded && ft_attempts > 0 && !any_retained_success()) {
    retained_knots = saved_knots;
    retained_dt = saved_dt;
    retained_cost = saved_cost;
    retained_coll = saved_coll;
    retained_rank = saved_rank;
    retained_success = saved_success;
    retained_bs = saved_bs;
    if (!finish_with_timeopt()) return false;
  }

  // Populate persistent candidate buffers
  cand_knots_ = retained_knots;
  cand_pos_ = retained_bs.position;
  cand_vel_ = retained_bs.velocity;
  cand_acc_ = retained_bs.acceleration;
  cand_jerk_ = retained_bs.jerk;
  cand_dt_ = retained_dt;
  cand_success_ = retained_success;

  // Populate request outputs
  const bool final_ok = (best_seed >= 0 && retained_success[best_seed] != 0u);
  const std::int32_t copy_seed = (best_seed >= 0) ? best_seed : 0;
  std::copy_n(retained_knots.data() + copy_seed * opt_dim, opt_dim, req.optimized_knots);
  const std::size_t off = static_cast<std::size_t>(copy_seed) * H * D;
  std::copy_n(retained_bs.position.data() + off, H * D, req.trajectory_position);
  std::copy_n(retained_bs.velocity.data() + off, H * D, req.trajectory_velocity);
  std::copy_n(retained_bs.acceleration.data() + off, H * D, req.trajectory_acceleration);
  std::copy_n(retained_bs.jerk.data() + off, H * D, req.trajectory_jerk);
  *req.success = final_ok ? 1u : 0u;
  *req.cost = retained_cost[copy_seed];
  *req.collision_cost = retained_coll[copy_seed];
  *req.trajectory_dt = retained_dt[copy_seed];
  *req.selected_seed = final_ok ? best_seed : -1;
  return true;
}

}  // namespace vkrobo
