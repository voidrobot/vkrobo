// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 cpp_runtime/robot/src/mpc.cpp and mpc_cuda.cu.
#include "vkrobo/mpc.h"
#include "vkrobo/target_limits.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "vkrobo/attachment.h"

namespace vkrobo {
namespace {

constexpr int kCandidates = MpcConfig::TIMING_CANDIDATES;
constexpr float kInf = std::numeric_limits<float>::infinity();

std::array<float, 4> norm_quat_wxyz(const float* q) noexcept {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(n > 0.0f) || !std::isfinite(n)) return {1.0f, 0.0f, 0.0f, 0.0f};
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

std::array<float, 3> rotate_vec_by_quat_wxyz(const std::array<float, 4>& q, const std::array<float, 3>& v) noexcept {
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float tx = 2.0f * (y * v[2] - z * v[1]);
  const float ty = 2.0f * (z * v[0] - x * v[2]);
  const float tz = 2.0f * (x * v[1] - y * v[0]);
  return {
      v[0] + w * tx + y * tz - z * ty,
      v[1] + w * ty + z * tx - x * tz,
      v[2] + w * tz + x * ty - y * tx};
}

std::array<float, 4> quat_mul_wxyz(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
  return {
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

// Evaluates MPC Cartesian pose cost, gradients, and orientation distances [B, H, T].
// Matches upstream mpc.cpp:352-373 (continuous tracking, zero deadband,
// terminal metric = I_3, non-terminal pos metric = I_3 - (1 - along_w) * d * d^T).
void eval_mpc_pose_cost(
    const std::vector<float>& tool_pos,       // [B * H * T * 3]
    const std::vector<float>& tool_quat,      // [B * H * T * 4]
    const std::vector<float>& goal_pos,       // [T * 3]
    const std::vector<float>& goal_quat,      // [T * 4]
    const std::array<float, 3>& norm_dir,
    bool direction_in_goal_frame,
    float along_direction_weight,
    const std::array<float, 2>& pose_weight,
    std::int32_t B,
    std::int32_t H,
    std::int32_t T,
    std::vector<float>& out_pos_cost,         // [B * H * T]
    std::vector<float>& out_rot_cost,         // [B * H * T]
    std::vector<float>& out_grad_pos,         // [B * H * T * 3]
    std::vector<float>& out_grad_quat,        // [B * H * T * 4]
    std::vector<float>& out_ori_dist) {       // [B * H * T]
  const std::size_t n = static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * static_cast<std::size_t>(T);
  out_pos_cost.assign(n, 0.0f);
  out_rot_cost.assign(n, 0.0f);
  out_grad_pos.assign(n * 3u, 0.0f);
  out_grad_quat.assign(n * 4u, 0.0f);
  out_ori_dist.assign(n, 0.0f);

  const float wp = pose_weight[0];
  const float wr = pose_weight[1];
  const float drop = 1.0f - along_direction_weight;

  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t h = 0; h < H; ++h) {
      const bool terminal = (h == H - 1);
      for (std::int32_t t = 0; t < T; ++t) {
        const std::size_t idx = (static_cast<std::size_t>(b) * static_cast<std::size_t>(H) +
                                 static_cast<std::size_t>(h)) * static_cast<std::size_t>(T) +
                                static_cast<std::size_t>(t);
        const float* pc = &tool_pos[idx * 3u];
        const float* pg = &goal_pos[static_cast<std::size_t>(t) * 3u];
        const std::array<float, 4> qc = norm_quat_wxyz(&tool_quat[idx * 4u]);
        const std::array<float, 4> qg = norm_quat_wxyz(&goal_quat[static_cast<std::size_t>(t) * 4u]);

        const std::array<float, 3> ep{pc[0] - pg[0], pc[1] - pg[1], pc[2] - pg[2]};
        std::array<float, 3> rp = ep;
        if (!terminal && drop > 0.0f) {
          const std::array<float, 3> d_w = direction_in_goal_frame
              ? rotate_vec_by_quat_wxyz(qg, norm_dir)
              : norm_dir;
          const float dot_d = ep[0] * d_w[0] + ep[1] * d_w[1] + ep[2] * d_w[2];
          rp = {ep[0] - drop * dot_d * d_w[0],
                ep[1] - drop * dot_d * d_w[1],
                ep[2] - drop * dot_d * d_w[2]};
        }
        if (wp > 0.0f) {
          // Matches upstream wp_pose_metric.py:201-205:
          // position_cost = 0.5 * wp * dot(e, M * e), position_gradient = wp * (M * e)
          const float dist_sq = std::max(0.0f, ep[0] * rp[0] + ep[1] * rp[1] + ep[2] * rp[2]);
          out_pos_cost[idx] = 0.5f * wp * dist_sq;
          out_grad_pos[idx * 3u + 0u] = wp * rp[0];
          out_grad_pos[idx * 3u + 1u] = wp * rp[1];
          out_grad_pos[idx * 3u + 2u] = wp * rp[2];
        }

        const std::array<float, 4> qg_inv{qg[0], -qg[1], -qg[2], -qg[3]};
        std::array<float, 4> qe = quat_mul_wxyz(qc, qg_inv);
        if (qe[0] < 0.0f) {
          for (int i = 0; i < 4; ++i) qe[i] = -qe[i];
        }
        const std::array<float, 3> er{2.0f * qe[1], 2.0f * qe[2], 2.0f * qe[3]};
        // Matches upstream wp_pose_metric.py:218-223: 2 * ||v|| = 2 * sin(theta/2)
        out_ori_dist[idx] = std::sqrt(er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);

        if (wr > 0.0f) {
          out_rot_cost[idx] = wr * (er[0] * er[0] + er[1] * er[1] + er[2] * er[2]);
          const float s = qe[0], vx = qe[1], vy = qe[2], vz = qe[3];
          const float gx = 2.0f * wr * er[0];
          const float gy = 2.0f * wr * er[1];
          const float gz = 2.0f * wr * er[2];
          const std::array<float, 3> g_omega{
              s * gx - vz * gy + vy * gz,
              vz * gx + s * gy - vx * gz,
              -vy * gx + vx * gy + s * gz};
          const std::array<float, 4> gw{0.0f, g_omega[0], g_omega[1], g_omega[2]};
          const std::array<float, 4> gq = quat_mul_wxyz(gw, qc);
          out_grad_quat[idx * 4u + 0u] = 2.0f * gq[0];
          out_grad_quat[idx * 4u + 1u] = 2.0f * gq[1];
          out_grad_quat[idx * 4u + 2u] = 2.0f * gq[2];
          out_grad_quat[idx * 4u + 3u] = 2.0f * gq[3];
        }
      }
    }
  }
}

}  // namespace

MpcWeights default_mpc_weights() noexcept { return MpcWeights{}; }

MpcWeights load_mpc_weights_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::array<float, 19> values{};
  if (!file.read(reinterpret_cast<char*>(values.data()), sizeof(values)) || file.peek() != EOF) {
    throw std::runtime_error("Export MPC weights with tools/export_mpc_weights.py --out ARTIFACT");
  }
  for (float v : values) {
    if (!std::isfinite(v) || v < 0.0f) {
      throw std::runtime_error("Invalid MPC weights");
    }
  }
  MpcWeights w;
  for (int i = 0; i < 5; ++i) {
    w.state_bound_weight[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(i)];
    w.state_activation_distance[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(5 + i)];
    w.state_regularization_weight[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(10 + i)];
  }
  w.cspace_target_weight = values[15];
  w.cspace_non_terminal_weight = values[16];
  w.world_collision_weight = values[17];
  w.self_collision_weight = values[18];
  return w;
}

// --- Low-level MPC helper operations (1:1 port of mpc_cuda.cu:10-112) ---

void mpc_pose_acceptance(
    float* position,
    float* rotation,
    const float* tool_position,
    const float* goal_position,
    const float* goal_quaternion_wxyz,
    const float* direction,
    const std::int32_t* error_frame,
    std::uint8_t constrain_path,
    int steps,
    int tools) {
  const int total = steps * tools;
  for (int index = 0; index < total; ++index) {
    if (!constrain_path) {
      position[index] = 0.0f;
      rotation[index] = 0.0f;
      continue;
    }
    const int tool = index % tools;
    float dx = direction[0], dy = direction[1], dz = direction[2];
    if (error_frame[tool] != 0) {
      const float* q = goal_quaternion_wxyz + 4 * tool;
      const float tx = 2.0f * (q[2] * dz - q[3] * dy);
      const float ty = 2.0f * (q[3] * dx - q[1] * dz);
      const float tz = 2.0f * (q[1] * dy - q[2] * dx);
      dx += q[0] * tx + q[2] * tz - q[3] * ty;
      dy += q[0] * ty + q[3] * tx - q[1] * tz;
      dz += q[0] * tz + q[1] * ty - q[2] * tx;
    }
    const float ex = tool_position[3 * index + 0] - goal_position[3 * tool + 0];
    const float ey = tool_position[3 * index + 1] - goal_position[3 * tool + 1];
    const float ez = tool_position[3 * index + 2] - goal_position[3 * tool + 2];
    const float cx = ey * dz - ez * dy;
    const float cy = ez * dx - ex * dz;
    const float cz = ex * dy - ey * dx;
    const float distance = std::sqrt(cx * cx + cy * cy + cz * cz);
    position[index] = std::isfinite(distance) ? distance : kInf;
    if (!std::isfinite(rotation[index])) rotation[index] = kInf;
  }
}

void mpc_tail(
    const float* seed,
    float* goal,
    std::uint8_t implicit_goal,
    int knots,
    int dof) {
  if (implicit_goal != 0u) return;
  for (int j = 0; j < dof; ++j) {
    goal[j] = seed[(knots - 1) * dof + j];
  }
}

void mpc_shift(
    const float* input,
    float* output,
    const float* goal,
    int shift,
    int rows,
    int knots,
    int dof) {
  const int dimension = knots * dof;
  const int clamped = std::min(std::max(shift, 0), knots);
  for (int row = 0; row < rows; ++row) {
    for (int knot = 0; knot < knots; ++knot) {
      const int source = knot + clamped;
      for (int joint = 0; joint < dof; ++joint) {
        const int idx = row * dimension + knot * dof + joint;
        const float tail = (goal == nullptr) ? 0.0f : goal[joint];
        output[idx] = (source < knots) ? input[row * dimension + source * dof + joint] : tail;
      }
    }
  }
}

void mpc_broadcast(
    const float* input,
    float* output,
    int values,
    int rows) {
  for (int r = 0; r < rows; ++r) {
    std::copy_n(input, values, output + r * values);
  }
}

void mpc_rank(
    std::uint8_t* success,
    const float* cost,
    const float* dt,
    float* rank,
    int candidates) {
  for (int i = 0; i < candidates; ++i) {
    if (!std::isfinite(cost[i]) || !std::isfinite(dt[i])) success[i] = 0u;
    rank[i] = (success[i] != 0u) ? dt[i] : kInf;
  }
}

void mpc_validate(
    const float* q,
    const float* v,
    const float* a,
    const float* j,
    const float* q_bounds,
    const float* v_bounds,
    const float* a_bounds,
    const float* j_bounds,
    const float* world,
    const float* self,
    const float* spheres,
    int num_spheres,
    float max_sphere_step,
    int* violation,
    int steps,
    int dof,
    int batches) {
  const float max_step_sq = max_sphere_step * max_sphere_step;
  for (int batch = 0; batch < batches; ++batch) {
    int flags = violation[batch];
    for (int step = 0; step < steps; ++step) {
      const int state = batch * steps + step;
      for (int joint = 0; joint < dof; ++joint) {
        const int index = state * dof + joint;
        const float values[4]{q[index], v[index], a[index], j[index]};
        const float* bounds[4]{q_bounds, v_bounds, a_bounds, j_bounds};
        for (int term = 0; term < 4; ++term) {
          if (!std::isfinite(values[term]) || values[term] < bounds[term][joint] ||
              values[term] > bounds[term][dof + joint]) {
            flags |= (1 << term);
          }
        }
      }
      if (!std::isfinite(world[state]) || world[state] > 0.0f) flags |= 16;
      if (!std::isfinite(self[state]) || self[state] > 0.0f) flags |= 32;
      if (step > 0) {
        for (int sphere = 0; sphere < num_spheres; ++sphere) {
          const int i = (state * num_spheres + sphere) * 4;
          if (spheres[i + 3] <= 0.0f) continue;
          const float dx = spheres[i + 0] - spheres[i - 4 * num_spheres + 0];
          const float dy = spheres[i + 1] - spheres[i - 4 * num_spheres + 1];
          const float dz = spheres[i + 2] - spheres[i - 4 * num_spheres + 2];
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (!std::isfinite(d2) || d2 > max_step_sq) flags |= 64;
        }
      }
    }
    violation[batch] = flags;
  }
}

// --- MpcController::Impl ---

struct MpcController::Impl final {
  Impl(const MotionPlanner& planner, const MpcConfig& config)
      : model_(planner.shared_model()),
        backend_(planner.backend()),
        scene_(planner.scene()),
        config_(config) {
    if (!model_ || config.iterations <= 0 ||
        !std::isfinite(config.trajectory_dt) || config.trajectory_dt <= 0.0f ||
        !std::isfinite(config.collision_activation_distance) ||
        config.collision_activation_distance <= 0.0f ||
        config.interpolation_buffer_size <= 0) {
      throw std::invalid_argument("Invalid MPC configuration");
    }
    for (float w : config.tool_pose_weight) {
      if (!std::isfinite(w) || w <= 0.0f) {
        throw std::invalid_argument("MPC pose weights must be finite and positive");
      }
    }
    bool ls_ok = !config.line_search_scales.empty() &&
                 config.line_search_scales.size() <= static_cast<std::size_t>(TargetLimits::kMaxLineSearchProbes);
    for (float s : config.line_search_scales) {
      if (!std::isfinite(s) || s < 0.0f) ls_ok = false;
    }
    if (config.lbfgs_history_m <= 0 || config.lbfgs_history_m > TargetLimits::kMaxLbfgsHistory ||
        !ls_ok ||
        !std::isfinite(config.minimum_dt) || config.minimum_dt <= 0.0f ||
        !std::isfinite(config.validation_interpolation_dt) || config.validation_interpolation_dt <= 0.0f ||
        !std::isfinite(config.max_sphere_step_scale) || config.max_sphere_step_scale <= 0.0f ||
        !std::isfinite(config.lbfgs_epsilon) || config.lbfgs_epsilon <= 0.0f ||
        !std::isfinite(config.lbfgs_step_scale) || config.lbfgs_step_scale <= 0.0f ||
        !std::isfinite(config.lbfgs_step_max_min) || config.lbfgs_step_max_min <= 0.0f ||
        !std::isfinite(config.lbfgs_initial_step_scale) || config.lbfgs_initial_step_scale <= 0.0f ||
        !std::isfinite(config.line_search_c1) || config.line_search_c1 < 0.0f ||
        !std::isfinite(config.line_search_c2) || config.line_search_c2 < 0.0f ||
        config.convergence_iteration < 0 ||
        !std::isfinite(config.cost_delta_threshold) || config.cost_delta_threshold < 0.0f ||
        !std::isfinite(config.cost_relative_threshold) || config.cost_relative_threshold < 0.0f) {
      throw std::invalid_argument("MPC optimizer/timing config parameters invalid");
    }
    weights_ = config.weights_file.empty()
                   ? default_mpc_weights()
                   : load_mpc_weights_file(config.weights_file);

    const auto& planner_cfg = planner.config().trajectory_optimization;
    minimum_dt_ = std::min(planner_cfg.minimum_dt, config_.minimum_dt);
    maximum_dt_ = planner_cfg.maximum_dt;
    position_tolerance_ = planner_cfg.position_tolerance;
    orientation_tolerance_ = planner_cfg.orientation_tolerance;
    interpolation_dt_ = std::min(planner_cfg.interpolation_dt, config_.validation_interpolation_dt);

    const auto& art = model_->artifact();
    info_.num_dof = art.num_dof;
    info_.num_knots = planner_cfg.num_knots;
    info_.num_tool_frames = art.num_tool_frames;
    info_.spline_layout = make_spline_layout(info_.num_knots, 3, planner_cfg.interpolation_steps);
    info_.trajectory_steps = info_.spline_layout.native_horizon;

    if (info_.spline_layout.degree != 3) {
      throw std::invalid_argument("MPC currently requires the cubic B-spline artifact");
    }

    candidate_dts_ = make_candidate_dts(config_.trajectory_dt);

    const std::size_t D = static_cast<std::size_t>(info_.num_dof);
    const std::size_t K = static_cast<std::size_t>(info_.num_knots);
    const std::size_t H = static_cast<std::size_t>(info_.trajectory_steps);
    const std::size_t T = static_cast<std::size_t>(info_.num_tool_frames);

    goal_.assign(D, 0.0f);
    seed_.assign(K * D, 0.0f);
    shifted_seed_.assign(K * D, 0.0f);
    optimized_knots_.assign(K * D, 0.0f);
    tool_positions_.assign(T * 3u, 0.0f);
    tool_quaternions_.assign(T * 4u, 0.0f);
    for (std::size_t t = 0; t < T; ++t) tool_quaternions_[t * 4u] = 1.0f;
    error_frame_.assign(T, 0);

    output_position_.assign(H * D, 0.0f);
    output_velocity_.assign(H * D, 0.0f);
    output_acceleration_.assign(H * D, 0.0f);
    output_jerk_.assign(H * D, 0.0f);
  }

  std::array<float, kCandidates> make_candidate_dts(float initial_dt) const {
    const int intervals = info_.num_knots + info_.spline_layout.degree + 1;
    const int samples_per_knot = (info_.trajectory_steps - 1) / intervals;
    if (!std::isfinite(initial_dt) || initial_dt <= 0.0f) {
      throw std::invalid_argument("MPC initial dt must be finite and positive");
    }
    const float first = std::max(initial_dt, MpcConfig::MINIMUM_KNOT_DT / static_cast<float>(samples_per_knot));
    const float maximum = std::max(
        MpcConfig::DEFAULT_MAXIMUM_KNOT_DT / static_cast<float>(samples_per_knot),
        MpcConfig::MAXIMUM_DT_SCALE * first);
    std::array<float, kCandidates> result{};
    for (int i = 0; i < kCandidates; ++i) {
      result[static_cast<std::size_t>(i)] =
          (i == kCandidates - 1)
              ? maximum
              : first * std::pow(maximum / first, static_cast<float>(i) / static_cast<float>(kCandidates - 1));
      validate_dt(result[static_cast<std::size_t>(i)]);
    }
    return result;
  }

  void validate_dt(float dt) const {
    if (!std::isfinite(dt) || dt <= 0.0f || dt < minimum_dt_ || dt > maximum_dt_) {
      throw std::invalid_argument("MPC dt is outside artifact limits");
    }
    const int intervals = info_.num_knots + info_.spline_layout.degree + 1;
    const int samples = (info_.trajectory_steps - 1) / intervals;
    const float dense_steps = (dt * static_cast<float>(samples) + interpolation_dt_) / interpolation_dt_;
    if (static_cast<int>(std::floor(dense_steps)) * intervals + 1 > config_.interpolation_buffer_size) {
      throw std::invalid_argument("MPC horizon exceeds the artifact's 4 ms validation buffer");
    }
  }

  void update_dt(float dt) {
    const auto timings = make_candidate_dts(dt);
    if (dt == config_.trajectory_dt) return;
    config_.trajectory_dt = dt;
    candidate_dts_ = timings;
    initialized_ = false;
    pending_ = false;
  }

  void set_objective(bool cartesian, const MpcCartesianConfig& cfg) {
    float len2 = 0.0f;
    for (float v : cfg.direction) len2 += v * v;
    if (!std::isfinite(len2) || len2 < 1.0e-12f ||
        !std::isfinite(cfg.along_direction_weight) ||
        cfg.along_direction_weight < 0.0f || cfg.along_direction_weight > 1.0f) {
      throw std::invalid_argument("Invalid Cartesian MPC direction/weight");
    }
    const float inv_len = 1.0f / std::sqrt(len2);
    path_direction_ = {cfg.direction[0] * inv_len, cfg.direction[1] * inv_len, cfg.direction[2] * inv_len};
    direction_in_goal_frame_ = cfg.direction_in_goal_frame;
    along_direction_weight_ = cfg.along_direction_weight;
    error_frame_.assign(static_cast<std::size_t>(info_.num_tool_frames), direction_in_goal_frame_ ? 1 : 0);
    constrain_path_ = cartesian && cfg.constrain_path;
    implicit_goal_ = !cartesian;
    cartesian_ = cartesian;
  }

  void reset(const float* goal, const float* seed) {
    if (goal == nullptr || seed == nullptr) {
      throw std::invalid_argument("MPC reset needs goal and seed");
    }
    set_objective(false, {});
    std::copy_n(goal, goal_.size(), goal_.data());
    std::copy_n(seed, seed_.size(), seed_.data());
    initialized_ = true;
    pending_ = false;
  }

  void reset_cartesian(
      const float* positions,
      const float* quaternions_wxyz,
      const float* seed,
      const MpcCartesianConfig& cfg) {
    if (positions == nullptr || quaternions_wxyz == nullptr || seed == nullptr) {
      throw std::invalid_argument("Cartesian MPC needs targets and seed");
    }
    set_objective(true, cfg);
    std::copy_n(positions, tool_positions_.size(), tool_positions_.data());
    std::copy_n(quaternions_wxyz, tool_quaternions_.size(), tool_quaternions_.data());
    std::copy_n(seed, seed_.size(), seed_.data());
    initialized_ = true;
    pending_ = false;
  }

  void update_cartesian_target(const float* positions, const float* quaternions_wxyz) {
    if (!initialized_ || !cartesian_) throw std::logic_error("Reset Cartesian MPC first");
    if (positions == nullptr || quaternions_wxyz == nullptr) {
      throw std::invalid_argument("Missing Cartesian targets");
    }
    std::copy_n(positions, tool_positions_.size(), tool_positions_.data());
    std::copy_n(quaternions_wxyz, tool_quaternions_.size(), tool_quaternions_.data());
  }

  // Evaluates batch [B] of candidate knot vectors for L-BFGS cost & gradient.
  bool evaluate_batch(
      const std::vector<float>& knots_batch,
      const std::vector<float>& traj_dt_batch,
      const std::vector<float>& start_q,
      const std::vector<float>& start_v,
      const std::vector<float>& start_a,
      const std::vector<float>& start_j,
      int B,
      std::vector<float>& out_total_cost,
      std::vector<float>& out_grad_knots,
      std::string& err) {
    const int D = info_.num_dof;
    const int K = info_.num_knots;
    const int H = info_.trajectory_steps;
    const int T = info_.num_tool_frames;
    const int total_states = B * H;

    BSplineForwardParams fparams;
    fparams.batch_size = B;
    fparams.num_knots = K;
    fparams.degree = info_.spline_layout.degree;
    fparams.interpolation_steps = info_.spline_layout.interpolation_steps;
    fparams.padded_horizon = H;

    std::vector<float> zero_bd(static_cast<std::size_t>(B * D), 0.0f);
    std::vector<float> goal_batch(static_cast<std::size_t>(B * D));
    mpc_broadcast(goal_.data(), goal_batch.data(), D, B);
    std::vector<std::int32_t> zero_idx(static_cast<std::size_t>(B), 0);
    std::vector<std::int32_t> seq_idx(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) seq_idx[static_cast<std::size_t>(b)] = b;
    std::vector<std::uint32_t> imp_flag(static_cast<std::size_t>(B), implicit_goal_ ? 1u : 0u);

    BSplineForwardOutput bs_out;
    if (!backend_.compute_bspline_forward(
            knots_batch, start_q, start_v, start_a, start_j,
            goal_batch, zero_bd, zero_bd, zero_bd,
            zero_idx, seq_idx, traj_dt_batch, imp_flag, fparams, bs_out, err)) {
      return false;
    }

    // 1. C-Space state cost (retime_weights = false, retime_regularization_weights = true)
    CspaceStateCostParams cparams;
    cparams.batch_size = B;
    cparams.horizon = H;
    cparams.bound_weights = weights_.state_bound_weight;
    cparams.reg_weights = weights_.state_regularization_weight;
    cparams.activation_distance = weights_.state_activation_distance;
    cparams.cspace_target_weight = cartesian_ ? 0.0f : weights_.cspace_target_weight;
    cparams.cspace_non_terminal_weight_factor = weights_.cspace_non_terminal_weight;
    cparams.compute_effort = false;
    cparams.write_state_grad = true;
    cparams.write_effort_grad = false;
    cparams.retime_weights = false;
    cparams.retime_regularization_weights = true;

    std::vector<float> zero_effort(static_cast<std::size_t>(total_states) * static_cast<std::size_t>(D), 0.0f);
    CspaceStateCostOutput c_out;
    if (!backend_.compute_cspace_state_cost(
            bs_out.position, bs_out.velocity, bs_out.acceleration, bs_out.jerk, zero_effort,
            traj_dt_batch, goal_, zero_idx, cparams, c_out, err)) {
      return false;
    }

    // 2~5. Fused FK + Swept World Collision + Self Collision (+ Kinematics Backward for C-space)
    ComputeBackend::FusedFkCollisionParams fkp;
    fkp.batch_size = B;
    fkp.horizon = H;
    fkp.swept = true;
    fkp.enable_speed_metric = true;
    fkp.speed_dt = traj_dt_batch;
    fkp.check_self_collision = (weights_.self_collision_weight > 0.0f);
    fkp.self_collision_weight = weights_.self_collision_weight;
    fkp.self_collision_mode = SelfCollisionMode::kMax;
    const bool scene_has_obs = (scene_ != nullptr) &&
        (!scene_->data().cuboids.empty() || !scene_->data().capsules.empty() ||
         !scene_->data().cylinders.empty() || !scene_->data().voxel_grids.empty() ||
         !scene_->data().meshes.empty());
    fkp.check_world_collision = (scene_has_obs && weights_.world_collision_weight > 0.0f);
    fkp.world_collision_weight = weights_.world_collision_weight;
    fkp.world_activation_distance = config_.collision_activation_distance;
    fkp.sphere_collision_mask = model_->sphere_collision_mask();
    fkp.run_kinematics_backward = !cartesian_;
    fkp.export_fk = cartesian_;
    fkp.export_grad_spheres = cartesian_;

    ComputeBackend::FusedFkCollisionOutput fk_fused;
    if (!backend_.compute_fk_collision_fused(bs_out.position, scene_, fkp, fk_fused, err)) {
      return false;
    }

    std::vector<float> pose_pos_cost;
    std::vector<float> pose_rot_cost;
    std::vector<float> grad_q;
    if (cartesian_) {
      std::vector<float> grad_tool_pos(static_cast<std::size_t>(total_states) * static_cast<std::size_t>(T) * 3u, 0.0f);
      std::vector<float> grad_tool_quat(static_cast<std::size_t>(total_states) * static_cast<std::size_t>(T) * 4u, 0.0f);
      std::vector<float> ori_dist;
      eval_mpc_pose_cost(
          fk_fused.fk.tool_positions, fk_fused.fk.tool_quaternions_wxyz,
          tool_positions_, tool_quaternions_,
          path_direction_, direction_in_goal_frame_, along_direction_weight_,
          config_.tool_pose_weight, B, H, T,
          pose_pos_cost, pose_rot_cost, grad_tool_pos, grad_tool_quat, ori_dist);

      KinematicsBackwardOutput kb_out;
      if (!backend_.compute_kinematics_backward(
              fk_fused.fk.cumul_transforms, fk_fused.grad_spheres, grad_tool_pos, grad_tool_quat,
              total_states, kb_out, err)) {
        return false;
      }
      grad_q = std::move(kb_out.grad_q);
    } else {
      grad_q = std::move(fk_fused.grad_q);
    }

    // 6. B-Spline Backward
    BSplineBackwardParams bparams;
    bparams.batch_size = B;
    bparams.num_knots = K;
    bparams.degree = info_.spline_layout.degree;
    bparams.interpolation_steps = info_.spline_layout.interpolation_steps;
    bparams.padded_horizon = H;
    bparams.use_effort = false;

    std::vector<std::int32_t> dt_idx(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) dt_idx[static_cast<std::size_t>(b)] = b;
    std::vector<float> empty_f;
    BSplineBackwardOutput bsb_out;
    if (!backend_.compute_bspline_backward(
            c_out.grad_pos, c_out.grad_vel, c_out.grad_acc, c_out.grad_jerk,
            grad_q, empty_f, empty_f, empty_f,
            traj_dt_batch, dt_idx, imp_flag, bparams, bsb_out, err)) {
      return false;
    }
    out_grad_knots = std::move(bsb_out.grad_knots);

    // 7. Total Cost Reduction
    if (!backend_.compute_trajopt_cost_reduce(
            c_out.cost, fk_fused.world_distances, fk_fused.self_distances, pose_pos_cost, pose_rot_cost,
            B, H, T, cartesian_, out_total_cost, err)) {
      return false;
    }
    return true;
  }

  MpcResult step(
      const float* position,
      const float* velocity,
      const float* acceleration,
      const float* jerk,
      int executed_knots) {
    if (!initialized_) throw std::logic_error("Call MPC reset before step");
    pending_ = false;
    if (position == nullptr || velocity == nullptr || acceleration == nullptr || jerk == nullptr ||
        executed_knots < 0 || executed_knots > info_.num_knots) {
      throw std::invalid_argument("MPC needs q/v/a/jerk and an in-range whole-knot shift");
    }

    if (captures_ == 0) captures_ = 1;

    const int D = info_.num_dof;
    const int K = info_.num_knots;
    const int H = info_.trajectory_steps;
    const int T = info_.num_tool_frames;
    const int S = model_->artifact().num_spheres;
    const int opt_dim = K * D;

    std::vector<float> start_q(position, position + D);
    std::vector<float> start_v(velocity, velocity + D);
    std::vector<float> start_a(acceleration, acceleration + D);
    std::vector<float> start_j(jerk, jerk + D);

    // 1. Tail + Shift + 1-shot consumption of accepted seed (even if solve fails!)
    mpc_tail(seed_.data(), goal_.data(), implicit_goal_ ? 1u : 0u, K, D);
    mpc_shift(seed_.data(), shifted_seed_.data(), goal_.data(), executed_knots, 1, K, D);
    seed_ = shifted_seed_;

    // Check input finiteness immediately
    bool inputs_finite = true;
    for (int d = 0; d < D; ++d) {
      if (!std::isfinite(start_q[static_cast<std::size_t>(d)]) ||
          !std::isfinite(start_v[static_cast<std::size_t>(d)]) ||
          !std::isfinite(start_a[static_cast<std::size_t>(d)]) ||
          !std::isfinite(start_j[static_cast<std::size_t>(d)])) {
        inputs_finite = false;
        break;
      }
    }
    if (!inputs_finite) {
      MpcResult res;
      res.feasible = false;
      res.selected_candidate = -1;
      res.position = output_position_.data();
      res.velocity = output_velocity_.data();
      res.acceleration = output_acceleration_.data();
      res.jerk = output_jerk_.data();
      return res;
    }

    // 2. Broadcast shifted seed to 4 timing candidates
    std::vector<float> x_cand(static_cast<std::size_t>(kCandidates * opt_dim));
    mpc_broadcast(shifted_seed_.data(), x_cand.data(), opt_dim, kCandidates);
    std::vector<float> dt_cand(candidate_dts_.begin(), candidate_dts_.end());

    // 3. L-BFGS optimization loop with approx-Wolfe line search (4 candidates in parallel)
    const std::vector<float>& ls_scales = config_.line_search_scales;
    const int num_alphas = static_cast<int>(ls_scales.size());
    const auto& art_bounds = model_->artifact().joint_position_bounds;
    std::vector<float> step_max(static_cast<std::size_t>(opt_dim), 1.0f);
    for (int k = 0; k < K; ++k) {
      for (int d = 0; d < D; ++d) {
        const float span = art_bounds[static_cast<std::size_t>(D + d)] - art_bounds[static_cast<std::size_t>(d)];
        step_max[static_cast<std::size_t>(k * D + d)] =
            std::max(config_.lbfgs_step_max_min, 0.5f * config_.lbfgs_step_scale * span);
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
    lbfgs_params.history_m = config_.lbfgs_history_m;
    lbfgs_params.epsilon = config_.lbfgs_epsilon;
    lbfgs_params.stable_mode = config_.lbfgs_stable_mode;
    lbfgs_params.use_geometric_scaling = config_.lbfgs_use_geometric_scaling;
    lbfgs_params.scale_step = config_.lbfgs_scale_step;
    lbfgs_params.step_max = step_max;
    lbfgs_params.candidate_scales = ls_scales;

    std::string err;
    std::vector<float> best_x;
    std::vector<float> best_cost;
    if (backend_.supports_gpu_trajopt_loop() && !cartesian_) {
      ComputeBackend::TrajOptLbfgsLoopParams lp;
      lp.batch_size = kCandidates;
      lp.num_knots = K;
      lp.padded_horizon = H;
      lp.interpolation_steps = info_.spline_layout.interpolation_steps;
      lp.iterations = config_.iterations;
      lp.init_from_actions = true;
      lp.clear_history = true;
      lp.use_exploration_for_lbfgs = true;
      lp.skip_last_lbfgs_step = true;

      lp.start_pos.resize(static_cast<std::size_t>(kCandidates * D));
      lp.start_vel.resize(static_cast<std::size_t>(kCandidates * D));
      lp.start_acc.resize(static_cast<std::size_t>(kCandidates * D));
      lp.start_jerk.resize(static_cast<std::size_t>(kCandidates * D));
      lp.goal_pos.resize(static_cast<std::size_t>(kCandidates * D));
      mpc_broadcast(start_q.data(), lp.start_pos.data(), D, kCandidates);
      mpc_broadcast(start_v.data(), lp.start_vel.data(), D, kCandidates);
      mpc_broadcast(start_a.data(), lp.start_acc.data(), D, kCandidates);
      mpc_broadcast(start_j.data(), lp.start_jerk.data(), D, kCandidates);
      mpc_broadcast(goal_.data(), lp.goal_pos.data(), D, kCandidates);
      lp.traj_dt = dt_cand;
      lp.implicit_goal.assign(static_cast<std::size_t>(kCandidates), implicit_goal_ ? 1u : 0u);

      lp.cspace_params.batch_size = kCandidates;
      lp.cspace_params.horizon = H;
      lp.cspace_params.bound_weights = weights_.state_bound_weight;
      lp.cspace_params.reg_weights = weights_.state_regularization_weight;
      lp.cspace_params.activation_distance = weights_.state_activation_distance;
      lp.cspace_params.cspace_target_weight = weights_.cspace_target_weight;
      lp.cspace_params.cspace_non_terminal_weight_factor = weights_.cspace_non_terminal_weight;
      lp.cspace_params.compute_effort = false;
      lp.cspace_params.write_state_grad = true;
      lp.cspace_params.write_effort_grad = false;
      lp.cspace_params.retime_weights = false;
      lp.cspace_params.retime_regularization_weights = true;

      lp.swept = true;
      lp.enable_speed_metric = true;
      lp.check_self_collision = (weights_.self_collision_weight > 0.0f);
      lp.self_collision_weight = weights_.self_collision_weight;
      lp.self_collision_mode = SelfCollisionMode::kMax;
      lp.check_world_collision = (scene_ != nullptr && weights_.world_collision_weight > 0.0f);
      lp.world_collision_weight = weights_.world_collision_weight;
      lp.world_activation_distance = config_.collision_activation_distance;
      lp.sphere_collision_mask = model_->sphere_collision_mask();

      lp.lbfgs_initial_step_scale = config_.lbfgs_initial_step_scale;
      lp.ls_params = ls_params;
      lp.lbfgs_params = lbfgs_params;

      ComputeBackend::TrajOptLbfgsLoopOutput lout;
      if (!backend_.solve_trajopt_lbfgs_loop(x_cand, scene_, lp, lout, err)) {
        throw std::runtime_error("MPC GPU L-BFGS loop failed: " + err);
      }
      best_x = std::move(lout.best_action);
      best_cost = std::move(lout.best_cost);
    } else {
      std::vector<float> cur_cost, cur_grad;
      if (!evaluate_batch(x_cand, dt_cand, start_q, start_v, start_a, start_j,
                          kCandidates, cur_cost, cur_grad, err)) {
        throw std::runtime_error("MPC initial evaluation failed: " + err);
      }

      LineSearchState ls_state;
      ls_state.best_cost = cur_cost;
      ls_state.best_action = x_cand;
      ls_state.exploration_cost = cur_cost;
      ls_state.exploration_action = x_cand;
      ls_state.exploration_gradient = cur_grad;
      ls_state.selected_cost = cur_cost;
      ls_state.selected_action = x_cand;
      ls_state.selected_gradient = cur_grad;
      ls_state.beta.assign(static_cast<std::size_t>(kCandidates), 1.0f);
      ls_state.best_iteration.assign(static_cast<std::size_t>(kCandidates), 1);
      ls_state.current_iteration.assign(static_cast<std::size_t>(kCandidates), 1);
      ls_state.converged.assign(static_cast<std::size_t>(kCandidates), 0u);
      ls_state.curvature_update_valid.assign(static_cast<std::size_t>(kCandidates), 0u);
      ls_state.line_search_status.assign(static_cast<std::size_t>(kCandidates), 0);
      ls_state.line_search_index.assign(static_cast<std::size_t>(kCandidates), 0);

      LbfgsState lbfgs_state;
      lbfgs_state.x_0 = x_cand;
      lbfgs_state.grad_0 = cur_grad;
      lbfgs_state.step_direction.assign(static_cast<std::size_t>(kCandidates * opt_dim), 0.0f);
      for (int c = 0; c < kCandidates; ++c) {
        float max_ratio = 1.0f;
        for (int i = 0; i < opt_dim; ++i) {
          const float raw = -config_.lbfgs_initial_step_scale * cur_grad[static_cast<std::size_t>(c * opt_dim + i)];
          max_ratio = std::max(max_ratio, std::fabs(raw) / std::max(step_max[static_cast<std::size_t>(i)], 1.0e-6f));
        }
        for (int i = 0; i < opt_dim; ++i) {
          lbfgs_state.step_direction[static_cast<std::size_t>(c * opt_dim + i)] =
              (-config_.lbfgs_initial_step_scale * cur_grad[static_cast<std::size_t>(c * opt_dim + i)]) / max_ratio;
        }
      }
      lbfgs_state.candidates.assign(static_cast<std::size_t>(kCandidates * num_alphas * opt_dim), 0.0f);
      for (int c = 0; c < kCandidates; ++c) {
        for (int a = 0; a < num_alphas; ++a) {
          const float alpha = ls_state.beta[static_cast<std::size_t>(c)] * ls_scales[static_cast<std::size_t>(a)];
          for (int i = 0; i < opt_dim; ++i) {
            lbfgs_state.candidates[static_cast<std::size_t>((c * num_alphas + a) * opt_dim + i)] =
                x_cand[static_cast<std::size_t>(c * opt_dim + i)] +
                alpha * lbfgs_state.step_direction[static_cast<std::size_t>(c * opt_dim + i)];
          }
        }
      }
      lbfgs_state.rho_buffer.assign(static_cast<std::size_t>(lbfgs_params.history_m * kCandidates), 0.0f);
      lbfgs_state.y_buffer.assign(static_cast<std::size_t>(lbfgs_params.history_m * kCandidates * opt_dim), 0.0f);
      lbfgs_state.s_buffer.assign(static_cast<std::size_t>(lbfgs_params.history_m * kCandidates * opt_dim), 0.0f);
      lbfgs_state.history_count.assign(static_cast<std::size_t>(kCandidates), 0);
      lbfgs_state.history_head.assign(static_cast<std::size_t>(kCandidates), 0);

      std::vector<float> probe_dt(static_cast<std::size_t>(kCandidates * num_alphas));
      for (int c = 0; c < kCandidates; ++c) {
        for (int a = 0; a < num_alphas; ++a) {
          probe_dt[static_cast<std::size_t>(c * num_alphas + a)] = dt_cand[static_cast<std::size_t>(c)];
        }
      }

      for (int iter = 0; iter < config_.iterations; ++iter) {
        std::vector<float> probe_cost, probe_grad;
        if (!evaluate_batch(lbfgs_state.candidates, probe_dt, start_q, start_v, start_a, start_j,
                            kCandidates * num_alphas, probe_cost, probe_grad, err)) {
          throw std::runtime_error("MPC line-search evaluation failed: " + err);
        }

        if (!backend_.compute_line_search_step(
                probe_cost, lbfgs_state.candidates, probe_grad, lbfgs_state.step_direction,
                kCandidates, opt_dim, ls_params, ls_state, err)) {
          throw std::runtime_error("MPC line-search step failed: " + err);
        }

        if (iter + 1 < config_.iterations) {
          if (!backend_.compute_lbfgs_step(
                  ls_state.exploration_action, ls_state.exploration_gradient,
                  ls_state.curvature_update_valid, ls_state.line_search_status, ls_state.beta,
                  kCandidates, opt_dim, lbfgs_params, lbfgs_state, err)) {
            throw std::runtime_error("MPC L-BFGS step failed: " + err);
          }
        }
      }
      best_x = std::move(ls_state.best_action);
      best_cost = std::move(ls_state.best_cost);
    }

    // 4. Final candidate evaluation, swept + dense validation, pose path acceptance, ranking
    BSplineForwardParams fparams;
    fparams.batch_size = kCandidates;
    fparams.num_knots = K;
    fparams.degree = info_.spline_layout.degree;
    fparams.interpolation_steps = info_.spline_layout.interpolation_steps;
    fparams.padded_horizon = H;

    std::vector<float> zero_d(static_cast<std::size_t>(D), 0.0f);
    std::vector<float> zero_cd(static_cast<std::size_t>(kCandidates * D), 0.0f);
    std::vector<float> goal_cand(static_cast<std::size_t>(kCandidates * D));
    mpc_broadcast(goal_.data(), goal_cand.data(), D, kCandidates);
    std::vector<std::int32_t> zero_idx(static_cast<std::size_t>(kCandidates), 0);
    std::vector<std::int32_t> seq_cand(static_cast<std::size_t>(kCandidates));
    for (int c = 0; c < kCandidates; ++c) seq_cand[static_cast<std::size_t>(c)] = c;
    std::vector<std::uint32_t> imp_flag(static_cast<std::size_t>(kCandidates), implicit_goal_ ? 1u : 0u);

    BSplineForwardOutput final_bs;
    if (!backend_.compute_bspline_forward(
            best_x, start_q, start_v, start_a, start_j,
            goal_cand, zero_cd, zero_cd, zero_cd,
            zero_idx, seq_cand, dt_cand, imp_flag, fparams, final_bs, err)) {
      throw std::runtime_error("MPC final B-spline forward failed: " + err);
    }

    const int total_states = kCandidates * H;
    const bool val_scene_has_obs = (scene_ != nullptr) &&
        (!scene_->data().cuboids.empty() || !scene_->data().capsules.empty() ||
         !scene_->data().cylinders.empty() || !scene_->data().voxel_grids.empty() ||
         !scene_->data().meshes.empty());
    ComputeBackend::FusedFkCollisionParams fv_p;
    fv_p.batch_size = kCandidates;
    fv_p.horizon = H;
    fv_p.swept = true;
    fv_p.enable_speed_metric = false;
    fv_p.check_self_collision = true;
    fv_p.self_collision_weight = 1.0f;
    fv_p.self_collision_mode = SelfCollisionMode::kMax;
    fv_p.check_world_collision = val_scene_has_obs;
    fv_p.world_collision_weight = weights_.world_collision_weight;
    fv_p.world_activation_distance = config_.collision_activation_distance;
    fv_p.sphere_collision_mask = model_->sphere_collision_mask();
    fv_p.run_kinematics_backward = false;
    fv_p.export_fk = true;
    fv_p.export_grad_spheres = false;
    ComputeBackend::FusedFkCollisionOutput fv_out;
    if (!backend_.compute_fk_collision_fused(final_bs.position, scene_, fv_p, fv_out, err)) {
      throw std::runtime_error("MPC final fused FK/collision failed: " + err);
    }
    KinematicsOutput final_kin = std::move(fv_out.fk);
    std::vector<float> swept_world = std::move(fv_out.world_distances);
    std::vector<float> final_self = std::move(fv_out.self_distances);

    // Pose path acceptance (perpendicular distance + orientation; terminal convergence NOT required)
    std::vector<float> pose_pos_dist(static_cast<std::size_t>(total_states * T), 0.0f);
    std::vector<float> pose_ori_dist(static_cast<std::size_t>(total_states * T), 0.0f);
    if (constrain_path_) {
      std::vector<float> dummy_pc, dummy_rc, dummy_gp, dummy_gq;
      eval_mpc_pose_cost(
          final_kin.tool_positions, final_kin.tool_quaternions_wxyz,
          tool_positions_, tool_quaternions_,
          path_direction_, direction_in_goal_frame_, along_direction_weight_,
          config_.tool_pose_weight, kCandidates, H, T,
          dummy_pc, dummy_rc, dummy_gp, dummy_gq, pose_ori_dist);
      mpc_pose_acceptance(
          pose_pos_dist.data(), pose_ori_dist.data(),
          final_kin.tool_positions.data(), tool_positions_.data(), tool_quaternions_.data(),
          path_direction_.data(), error_frame_.data(), 1u, total_states, T);
    }

    const auto& art = model_->artifact();
    std::array<std::uint8_t, kCandidates> cand_success{};
    std::array<float, kCandidates> cand_coll_cost{};
    std::array<float, kCandidates> cand_rank{};

    const int intervals = K + info_.spline_layout.degree + 1;
    const int samples_per_knot = (H - 1) / intervals;

    for (int c = 0; c < kCandidates; ++c) {
      int native_viol = 0;
      // Native trajectory checks q/v/a/j bounds + swept world + self collision.
      // The 2*activation_distance sphere-step density guard applies only to the
      // <=4ms dense validation buffer below (matches upstream mpc.cpp:462-473).
      mpc_validate(
          final_bs.position.data() + c * H * D,
          final_bs.velocity.data() + c * H * D,
          final_bs.acceleration.data() + c * H * D,
          final_bs.jerk.data() + c * H * D,
          art.joint_position_bounds.data(),
          art.joint_velocity_bounds.data(),
          art.joint_acceleration_bounds.data(),
          art.joint_jerk_bounds.data(),
          swept_world.data() + c * H,
          final_self.data() + c * H,
          final_kin.robot_spheres.data() + c * H * S * 4,
          S,
          kInf,
          &native_viol,
          H, D, 1);

      float coll_sum = 0.0f;
      for (int h = 0; h < H; ++h) {
        coll_sum += swept_world[static_cast<std::size_t>(c * H + h)] +
                    final_self[static_cast<std::size_t>(c * H + h)];
      }
      cand_coll_cost[static_cast<std::size_t>(c)] = coll_sum;

      // Path pose check
      bool pose_ok = true;
      if (constrain_path_) {
        for (int h = 0; h < H && pose_ok; ++h) {
          for (int t = 0; t < T; ++t) {
            const std::size_t pidx = static_cast<std::size_t>((c * H + h) * T + t);
            if (!std::isfinite(pose_pos_dist[pidx]) || pose_pos_dist[pidx] > position_tolerance_ ||
                !std::isfinite(pose_ori_dist[pidx]) || pose_ori_dist[pidx] > orientation_tolerance_) {
              pose_ok = false;
              break;
            }
          }
        }
      }

      // Dense <= 4ms validation (only if native passed to save compute when already violated)
      int dense_viol = native_viol;
      if (dense_viol == 0 && pose_ok) {
        const float dt_c = dt_cand[static_cast<std::size_t>(c)];
        const float knot_dt = dt_c * static_cast<float>(samples_per_knot);
        const int sub_steps = std::max(1, static_cast<int>(std::floor((knot_dt + interpolation_dt_) / interpolation_dt_)));
        const int dense_n = intervals * sub_steps + 1;

        std::vector<float> single_knots(
            best_x.data() + c * opt_dim, best_x.data() + (c + 1) * opt_dim);
        BSplineForwardParams dfp;
        dfp.batch_size = 1;
        dfp.num_knots = K;
        dfp.degree = info_.spline_layout.degree;
        dfp.interpolation_steps = sub_steps;
        dfp.padded_horizon = dense_n;
        std::vector<std::int32_t> z1{0};
        std::vector<float> dense_dt_vec{knot_dt / static_cast<float>(sub_steps)};
        std::vector<std::uint32_t> imp1{implicit_goal_ ? 1u : 0u};
        BSplineForwardOutput dbs;
        if (!backend_.compute_bspline_forward(
                single_knots, start_q, start_v, start_a, start_j,
                goal_, zero_d, zero_d, zero_d, z1, z1, dense_dt_vec, imp1, dfp, dbs, err)) {
          throw std::runtime_error("MPC dense validation B-spline forward failed: " + err);
        }

        ComputeBackend::FusedFkCollisionParams dv_p;
        dv_p.batch_size = dense_n;
        dv_p.horizon = 1;
        dv_p.swept = false;
        dv_p.check_self_collision = true;
        dv_p.self_collision_weight = 1.0f;
        dv_p.self_collision_mode = SelfCollisionMode::kMax;
        dv_p.check_world_collision = val_scene_has_obs;
        dv_p.world_collision_weight = 1.0f;
        dv_p.world_activation_distance = 0.0f;
        dv_p.sphere_collision_mask = model_->sphere_collision_mask();
        dv_p.run_kinematics_backward = false;
        dv_p.export_fk = true;
        dv_p.export_grad_spheres = false;
        ComputeBackend::FusedFkCollisionOutput dv_out;
        if (!backend_.compute_fk_collision_fused(dbs.position, scene_, dv_p, dv_out, err)) {
          throw std::runtime_error("MPC dense validation fused FK/collision failed: " + err);
        }
        KinematicsOutput dkin = std::move(dv_out.fk);
        std::vector<float> dworld = std::move(dv_out.world_distances);
        std::vector<float> dself = std::move(dv_out.self_distances);
        mpc_validate(
            dbs.position.data(), dbs.velocity.data(), dbs.acceleration.data(), dbs.jerk.data(),
            art.joint_position_bounds.data(),
            art.joint_velocity_bounds.data(),
            art.joint_acceleration_bounds.data(),
            art.joint_jerk_bounds.data(),
            dworld.data(), dself.data(), dkin.robot_spheres.data(),
            S, config_.collision_activation_distance * config_.max_sphere_step_scale,
            &dense_viol, dense_n, D, 1);
      }

      cand_success[static_cast<std::size_t>(c)] = (dense_viol == 0 && pose_ok) ? 1u : 0u;
    }

    mpc_rank(cand_success.data(), best_cost.data(), dt_cand.data(), cand_rank.data(), kCandidates);

    int selected = -1;
    float best_rank = kInf;
    for (int c = 0; c < kCandidates; ++c) {
      if (cand_success[static_cast<std::size_t>(c)] != 0u &&
          cand_rank[static_cast<std::size_t>(c)] < best_rank) {
        best_rank = cand_rank[static_cast<std::size_t>(c)];
        selected = c;
      }
    }

    MpcResult result;
    result.position = output_position_.data();
    result.velocity = output_velocity_.data();
    result.acceleration = output_acceleration_.data();
    result.jerk = output_jerk_.data();

    if (selected >= 0) {
      result.selected_candidate = selected;
      result.cost = best_cost[static_cast<std::size_t>(selected)];
      result.collision_cost = cand_coll_cost[static_cast<std::size_t>(selected)];
      result.trajectory_dt = dt_cand[static_cast<std::size_t>(selected)];
      result.feasible = std::isfinite(result.cost) && std::isfinite(result.collision_cost);

      std::copy_n(best_x.data() + selected * opt_dim, opt_dim, optimized_knots_.data());
      std::copy_n(final_bs.position.data() + selected * H * D, H * D, output_position_.data());
      std::copy_n(final_bs.velocity.data() + selected * H * D, H * D, output_velocity_.data());
      std::copy_n(final_bs.acceleration.data() + selected * H * D, H * D, output_acceleration_.data());
      std::copy_n(final_bs.jerk.data() + selected * H * D, H * D, output_jerk_.data());
    } else {
      result.selected_candidate = -1;
      result.feasible = false;
      result.cost = best_cost[0];
      result.collision_cost = cand_coll_cost[0];
      result.trajectory_dt = 0.0f;
    }

    pending_ = result.feasible;
    return result;
  }

  void accept() {
    if (!pending_) throw std::logic_error("No feasible MPC proposal to accept");
    seed_ = optimized_knots_;
    pending_ = false;
  }

  bool validate_trajectory(
      const float* q,
      const float* v,
      const float* a,
      const float* j,
      float sample_dt) {
    if (q == nullptr || v == nullptr || a == nullptr || j == nullptr ||
        !std::isfinite(sample_dt) || sample_dt <= 0.0f) {
      throw std::invalid_argument("Trajectory validation requires q/v/a/jerk and positive dt");
    }
    const int H = info_.trajectory_steps;
    const int D = info_.num_dof;
    const int S = model_->artifact().num_spheres;
    const std::size_t n = static_cast<std::size_t>(H * D);

    std::vector<float> q_vec(q, q + n);
    // Reject non-finite inputs before invoking FK/collision
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(q[i]) || !std::isfinite(v[i]) || !std::isfinite(a[i]) || !std::isfinite(j[i])) {
        return false;
      }
    }

    std::string err;
    KinematicsOutput kin_out;
    if (!backend_.compute_kinematics(q_vec, H, kin_out, err)) {
      throw std::runtime_error("MPC validate_trajectory FK failed: " + err);
    }

    std::vector<float> world_dist(static_cast<std::size_t>(H), 0.0f);
    if (scene_ != nullptr) {
      SweptSceneCollisionOptions sw_opts;
      sw_opts.sum_distance = true;
      sw_opts.accumulate = false;
      sw_opts.enable_speed_metric = false;
      sw_opts.sphere_collision_mask = model_->sphere_collision_mask();
      SceneCollisionOutput sc_out;
      if (!backend_.compute_scene_collision_swept(
              kin_out.robot_spheres, 1, H, *scene_,
              1.0f, config_.collision_activation_distance, sw_opts, sc_out, err)) {
        throw std::runtime_error("MPC validate_trajectory swept collision failed: " + err);
      }
      world_dist = std::move(sc_out.distances);
    }

    SelfCollisionOutput self_out;
    if (!backend_.compute_self_collision(
            kin_out.robot_spheres, H, 1.0f, SelfCollisionMode::kMax, self_out, err)) {
      throw std::runtime_error("MPC validate_trajectory self collision failed: " + err);
    }

    const auto& art = model_->artifact();
    int violation = 0;
    mpc_validate(
        q, v, a, j,
        art.joint_position_bounds.data(),
        art.joint_velocity_bounds.data(),
        art.joint_acceleration_bounds.data(),
        art.joint_jerk_bounds.data(),
        world_dist.data(),
        self_out.distances.data(),
        kin_out.robot_spheres.data(),
        S,
        config_.collision_activation_distance * config_.max_sphere_step_scale,
        &violation,
        H, D, 1);
    return violation == 0;
  }

  std::shared_ptr<SharedRobotModel> model_;
  ComputeBackend& backend_;
  const SceneRuntime* scene_ = nullptr;
  MpcConfig config_;
  MpcWeights weights_;
  TrajectoryOptimizationInfo info_{};

  float minimum_dt_ = 0.005f;
  float maximum_dt_ = 1.0f;
  float position_tolerance_ = 0.005f;
  float orientation_tolerance_ = 0.05f;
  float interpolation_dt_ = 0.004f;

  std::array<float, kCandidates> candidate_dts_{};
  std::vector<float> goal_;
  std::vector<float> seed_;
  std::vector<float> shifted_seed_;
  std::vector<float> optimized_knots_;
  std::vector<float> tool_positions_;
  std::vector<float> tool_quaternions_;
  std::vector<std::int32_t> error_frame_;
  std::array<float, 3> path_direction_{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame_ = false;
  float along_direction_weight_ = 1.0f;
  bool constrain_path_ = false;
  bool implicit_goal_ = true;
  bool cartesian_ = false;

  std::vector<float> output_position_;
  std::vector<float> output_velocity_;
  std::vector<float> output_acceleration_;
  std::vector<float> output_jerk_;

  bool initialized_ = false;
  bool pending_ = false;
  int captures_ = 0;
};

MpcController::MpcController(const MotionPlanner& planner, const MpcConfig& config)
    : impl_(std::make_unique<Impl>(planner, config)) {}

MpcController::~MpcController() = default;

TrajectoryOptimizationInfo MpcController::info() const { return impl_->info_; }

void MpcController::update_dt(float trajectory_dt) { impl_->update_dt(trajectory_dt); }

std::array<float, MpcConfig::TIMING_CANDIDATES> MpcController::candidate_dts() const {
  return impl_->candidate_dts_;
}

void MpcController::reset(const float* goal, const float* seed_knots) {
  impl_->reset(goal, seed_knots);
}

void MpcController::reset_cartesian(
    const float* positions,
    const float* quaternions_wxyz,
    const float* seed_knots,
    const MpcCartesianConfig& config) {
  impl_->reset_cartesian(positions, quaternions_wxyz, seed_knots, config);
}

void MpcController::update_cartesian_target(const float* positions, const float* quaternions_wxyz) {
  impl_->update_cartesian_target(positions, quaternions_wxyz);
}

MpcResult MpcController::step(
    const float* position,
    const float* velocity,
    const float* acceleration,
    const float* jerk,
    int executed_knots) {
  return impl_->step(position, velocity, acceleration, jerk, executed_knots);
}

void MpcController::accept() { impl_->accept(); }

bool MpcController::validate_trajectory(
    const float* position,
    const float* velocity,
    const float* acceleration,
    const float* jerk,
    float sample_dt) {
  return impl_->validate_trajectory(position, velocity, acceleration, jerk, sample_dt);
}

int MpcController::graph_capture_count() const { return impl_->captures_; }

}  // namespace vkrobo
