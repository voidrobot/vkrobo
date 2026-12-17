// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0

#include "vkrobo/inverse_kinematics.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "vkrobo/attachment.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/halton_utils.h"

namespace vkrobo {
namespace {

// Cholesky factorization & solve for small SPD system A * x = b (row-major D x D).
bool cholesky_solve(const std::vector<float>& A, const std::vector<float>& b, int D, std::vector<float>& x) {
  std::vector<float> L(static_cast<std::size_t>(D) * D, 0.0f);
  for (int i = 0; i < D; ++i) {
    for (int j = 0; j <= i; ++j) {
      float sum = A[static_cast<std::size_t>(i) * D + j];
      for (int k = 0; k < j; ++k) {
        sum -= L[static_cast<std::size_t>(i) * D + k] * L[static_cast<std::size_t>(j) * D + k];
      }
      if (i == j) {
        if (!(sum > 0.0f) || !std::isfinite(sum)) return false;
        L[static_cast<std::size_t>(i) * D + j] = std::sqrt(sum);
      } else {
        L[static_cast<std::size_t>(i) * D + j] = sum / L[static_cast<std::size_t>(j) * D + j];
      }
    }
  }
  std::vector<float> y(static_cast<std::size_t>(D), 0.0f);
  for (int i = 0; i < D; ++i) {
    float sum = b[static_cast<std::size_t>(i)];
    for (int k = 0; k < i; ++k) sum -= L[static_cast<std::size_t>(i) * D + k] * y[static_cast<std::size_t>(k)];
    y[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i) * D + i];
  }
  x.assign(static_cast<std::size_t>(D), 0.0f);
  for (int i = D - 1; i >= 0; --i) {
    float sum = y[static_cast<std::size_t>(i)];
    for (int k = i + 1; k < D; ++k) sum -= L[static_cast<std::size_t>(k) * D + i] * x[static_cast<std::size_t>(k)];
    x[static_cast<std::size_t>(i)] = sum / L[static_cast<std::size_t>(i) * D + i];
  }
  return true;
}

}  // namespace

InverseKinematics::InverseKinematics(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const InverseKinematicsConfig& config)
    : artifact_ptr_(&artifact), backend_(backend), config_(config) {
  init_halton_seeds();
}

InverseKinematics::InverseKinematics(
    std::shared_ptr<SharedRobotModel> shared_model,
    ComputeBackend& backend,
    const InverseKinematicsConfig& config,
    const SceneRuntime* default_scene)
    : shared_model_(std::move(shared_model)),
      backend_(backend),
      config_(config),
      default_scene_(default_scene) {
  if (shared_model_ == nullptr) {
    throw std::invalid_argument("InverseKinematics: shared_model must not be null");
  }
  init_halton_seeds();
}

const RobotArtifact& InverseKinematics::active_artifact() const noexcept {
  return shared_model_ != nullptr ? shared_model_->artifact() : *artifact_ptr_;
}

void InverseKinematics::init_halton_seeds() {
  if (config_.num_seed_samples <= 0 || config_.num_seed_samples > 1000000) {
    throw std::invalid_argument("InverseKinematics: num_seed_samples must be in [1, 1000000]");
  }
  if (config_.convergence_iteration < 0 ||
      !std::isfinite(config_.cost_delta_threshold) || config_.cost_delta_threshold < 0.0f ||
      !std::isfinite(config_.cost_relative_threshold) || config_.cost_relative_threshold < 0.0f) {
    throw std::invalid_argument("InverseKinematics: invalid convergence_iteration or cost thresholds");
  }
  const RobotArtifact& art = active_artifact();
  const int D = art.num_dof;
  if (!config_.cspace_target_dof_weight.empty()) {
    if (config_.cspace_target_dof_weight.size() != static_cast<std::size_t>(D)) {
      throw std::invalid_argument("InverseKinematics: cspace_target_dof_weight size must match num_dof");
    }
    for (float w : config_.cspace_target_dof_weight) {
      if (!std::isfinite(w) || w < 0.0f) {
        throw std::invalid_argument("InverseKinematics: cspace_target_dof_weight must be finite >= 0");
      }
    }
  }
  if (!config_.cspace_rank_dof_weight.empty()) {
    if (config_.cspace_rank_dof_weight.size() != static_cast<std::size_t>(D)) {
      throw std::invalid_argument("InverseKinematics: cspace_rank_dof_weight size must match num_dof");
    }
    for (float w : config_.cspace_rank_dof_weight) {
      if (!std::isfinite(w) || w < 0.0f) {
        throw std::invalid_argument("InverseKinematics: cspace_rank_dof_weight must be finite >= 0");
      }
    }
  }
  const int seed_count = config_.num_seed_samples;
  halton_template_seeds_.resize(static_cast<std::size_t>(seed_count) * D, 0.0f);
  if (D > 0 && art.joint_position_bounds.size() == static_cast<std::size_t>(2 * D)) {
    const std::vector<int> primes = generate_primes(D);
    const float* lo = art.joint_position_bounds.data();
    const float* hi = art.joint_position_bounds.data() + D;
    for (int s = 0; s < seed_count; ++s) {
      for (int j = 0; j < D; ++j) {
        const float u = halton_radical_inverse(s + 1, primes[static_cast<std::size_t>(j)]);
        halton_template_seeds_[static_cast<std::size_t>(s) * D + j] = lo[j] + u * (hi[j] - lo[j]);
      }
    }
  }
}

bool InverseKinematics::solve(
    const IkSolveRequest& request,
    const SceneRuntime* scene,
    IkSolveResult& result,
    std::string& error_out) {
  const RobotArtifact& artifact_ = active_artifact();
  const int B = request.batch_size;
  const int S = config_.num_seeds;
  const int S_lm = (config_.lm_num_seeds > 0) ? config_.lm_num_seeds : S;
  const int G = request.num_goalset;
  const int N_sol = request.num_solutions;
  const int T = artifact_.num_tool_frames;
  const int D = artifact_.num_dof;
  if (B <= 0 || S <= 0 || S_lm < S || G <= 0 || N_sol <= 0 || N_sol > S || request.seed_offset < 0) {
    error_out = "Invalid IK solve request dimensions";
    return false;
  }
  if (!std::isfinite(config_.damping_factor) || config_.damping_factor <= 1.0f ||
      !std::isfinite(config_.minimum_damping) || !std::isfinite(config_.maximum_damping) ||
      config_.minimum_damping <= 0.0f || config_.minimum_damping > config_.maximum_damping ||
      !std::isfinite(config_.position_tolerance) || config_.position_tolerance < 0.0f ||
      !std::isfinite(config_.orientation_tolerance) || config_.orientation_tolerance < 0.0f) {
    error_out = "Invalid IK config scalar bounds or tolerances";
    return false;
  }
  if (D <= 0 || T <= 0 || artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
    error_out = "RobotArtifact missing DOF/tool_frames/joint_position_bounds";
    return false;
  }
  if (config_.check_effort_limits &&
      (!artifact_.has_dynamics ||
       artifact_.joint_effort_bounds.size() != static_cast<std::size_t>(2 * D))) {
    error_out = "InverseKinematics check_effort_limits requires dynamics and effort bounds";
    return false;
  }
  if (request.goal_positions.size() != static_cast<std::size_t>(B) * T * G * 3u ||
      request.goal_quaternions_wxyz.size() != static_cast<std::size_t>(B) * T * G * 4u) {
    error_out = "Goal pose buffer size mismatch in IkSolveRequest";
    return false;
  }
  const int P = B * S;
  const int P_lm = B * S_lm;
  if (!request.seed_positions.empty() &&
      request.seed_positions.size() != static_cast<std::size_t>(P_lm) * D &&
      request.seed_positions.size() != static_cast<std::size_t>(P) * D) {
    error_out = "seed_positions size mismatch in IkSolveRequest";
    return false;
  }
  const std::vector<std::uint32_t>& eff_mask =
      (!request.sphere_collision_mask.empty())
          ? request.sphere_collision_mask
          : (shared_model_ != nullptr ? shared_model_->sphere_collision_mask()
                                      : request.sphere_collision_mask);
  if (!request.current_positions.empty() &&
      request.current_positions.size() != static_cast<std::size_t>(B) * D) {
    error_out = "current_positions size mismatch in IkSolveRequest";
    return false;
  }

  // 1. Initialize seeds (cpp_runtime/robot/kernels/ik.py:71-87)
  std::vector<float> q_lm_seeds(static_cast<std::size_t>(P_lm) * D, 0.0f);
  const bool use_req_seeds = !request.seed_positions.empty();
  const bool use_cur_pos = !request.current_positions.empty();
  if (use_req_seeds && request.seed_positions.size() == static_cast<std::size_t>(P_lm) * D) {
    q_lm_seeds = request.seed_positions;
  } else {
    for (int p = 0; p < P_lm; ++p) {
      const int seed_idx = p % S_lm;
      const int batch_idx = p / S_lm;
      if (use_req_seeds && seed_idx < S) {
        const std::size_t src = (static_cast<std::size_t>(batch_idx) * S + seed_idx) * D;
        std::copy_n(request.seed_positions.data() + src, D, q_lm_seeds.data() + static_cast<std::size_t>(p) * D);
        continue;
      }
      int tmpl_idx = seed_idx;
      if (use_cur_pos && seed_idx > 0) tmpl_idx = seed_idx - 1;
      const int seed_pool = std::max(1, config_.num_seed_samples);
      const int seed_off = request.seed_offset % seed_pool;
      tmpl_idx = (tmpl_idx % seed_pool + seed_off) % seed_pool;
      for (int j = 0; j < D; ++j) {
        float val = halton_template_seeds_[static_cast<std::size_t>(tmpl_idx) * D + j];
        if (use_cur_pos && seed_idx == 0) {
          val = request.current_positions[static_cast<std::size_t>(batch_idx) * D + j];
        } else if (!use_cur_pos && seed_idx == S_lm - 1 &&
                   artifact_.default_joint_position.size() == static_cast<std::size_t>(D)) {
          val = artifact_.default_joint_position[static_cast<std::size_t>(j)];
        }
        q_lm_seeds[static_cast<std::size_t>(p) * D + j] = val;
      }
    }
  }

  const float* lo = artifact_.joint_position_bounds.data();
  const float* hi = artifact_.joint_position_bounds.data() + D;

  // Helper: finalize & rank candidates (kernels/ik.py:396-556)
  auto finalize_and_rank = [&](const std::vector<float>& q_cand, bool& all_batches_succeeded) -> bool {
    KinematicsOutput kin{};
    if (!backend_.compute_kinematics(q_cand, P, kin, error_out)) return false;

    PoseCostParams pose_p{};
    pose_p.position_weight = config_.position_weight;
    pose_p.orientation_weight = config_.orientation_weight;
    pose_p.track_orientation = request.track_orientation;
    pose_p.num_goalset = G;
    pose_p.num_seeds = S;
    PoseCostOutput pose_o{};
    if (!backend_.compute_pose_cost(
            kin.tool_positions, kin.tool_quaternions_wxyz, kin.tool_jacobians,
            request.goal_positions, request.goal_quaternions_wxyz, P, pose_p, pose_o, error_out)) {
      return false;
    }

    std::vector<float> self_col(static_cast<std::size_t>(P), 0.0f);
    if (config_.check_self_collision) {
      SelfCollisionOutput sc_o{};
      if (!backend_.compute_self_collision(kin.robot_spheres, P, 1.0f, SelfCollisionMode::kMax, sc_o, error_out)) {
        return false;
      }
      self_col = std::move(sc_o.distances);
    }

    std::vector<float> world_col(static_cast<std::size_t>(P), 0.0f);
    if (scene != nullptr) {
      SceneCollisionOptions s_opts{};
      s_opts.sum_distance = true;
      s_opts.accumulate = false;
      s_opts.sphere_collision_mask = eff_mask;
      SceneCollisionOutput scene_o{};
      if (!backend_.compute_scene_collision(
              kin.robot_spheres, P, *scene, 1.0f, config_.collision_activation_distance, s_opts, scene_o, error_out)) {
        return false;
      }
      world_col = std::move(scene_o.distances);
    }

    std::vector<std::uint8_t> effort_ok(static_cast<std::size_t>(P), 1u);
    if (config_.check_effort_limits) {
      std::vector<float> zeros(static_cast<std::size_t>(P) * D, 0.0f);
      RneaOutput rnea_o{};
      if (!backend_.compute_rnea_forward(q_cand, zeros, zeros, P, false, nullptr, rnea_o, error_out)) {
        return false;
      }
      const float* elo = artifact_.joint_effort_bounds.data();
      const float* ehi = artifact_.joint_effort_bounds.data() + D;
      for (int p = 0; p < P; ++p) {
        for (int j = 0; j < D; ++j) {
          const float tau = rnea_o.tau[static_cast<std::size_t>(p) * D + j];
          if (!std::isfinite(tau) || tau < elo[j] || tau > ehi[j]) {
            effort_ok[static_cast<std::size_t>(p)] = 0u;
            break;
          }
        }
      }
    }

    std::vector<std::uint8_t> rank_success(static_cast<std::size_t>(P), 0u);
    std::vector<float> rank_score(static_cast<std::size_t>(P), 0.0f);
    for (int p = 0; p < P; ++p) {
      const int batch_idx = p / S;
      const float pe = pose_o.position_errors[static_cast<std::size_t>(p)];
      const float oe = pose_o.orientation_errors[static_cast<std::size_t>(p)];
      const bool pose_ok = (pe < config_.position_tolerance) && (oe < config_.orientation_tolerance);
      bool bounds_ok = true;
      for (int j = 0; j < D; ++j) {
        const float v = q_cand[static_cast<std::size_t>(p) * D + j];
        if (!std::isfinite(v) || v < lo[j] || v > hi[j]) {
          bounds_ok = false;
          break;
        }
      }
      const float col = world_col[static_cast<std::size_t>(p)] + self_col[static_cast<std::size_t>(p)];
      rank_success[static_cast<std::size_t>(p)] =
          (pose_ok && bounds_ok && col <= 0.0f && effort_ok[static_cast<std::size_t>(p)] != 0u) ? 1u : 0u;

      float cspace = 0.0f;
      if (use_cur_pos) {
        const bool has_rank_w = config_.cspace_rank_dof_weight.size() == static_cast<std::size_t>(D);
        for (int j = 0; j < D; ++j) {
          const float delta = q_cand[static_cast<std::size_t>(p) * D + j] -
                              request.current_positions[static_cast<std::size_t>(batch_idx) * D + j];
          const float dw = has_rank_w ? config_.cspace_rank_dof_weight[static_cast<std::size_t>(j)] : 1.0f;
          cspace += dw * delta * delta;
        }
      }
      float score =
          config_.position_rank_weight * pe + config_.orientation_rank_weight * oe + config_.cspace_rank_weight * cspace;
      if (!std::isfinite(score)) score = std::numeric_limits<float>::infinity();
      rank_score[static_cast<std::size_t>(p)] = score;
    }

    result.solutions.assign(static_cast<std::size_t>(B) * N_sol * D, 0.0f);
    result.success.assign(static_cast<std::size_t>(B) * N_sol, 0u);
    result.position_errors.assign(static_cast<std::size_t>(B) * N_sol, 0.0f);
    result.orientation_errors.assign(static_cast<std::size_t>(B) * N_sol, 0.0f);
    result.collision_costs.assign(static_cast<std::size_t>(B) * N_sol, 0.0f);
    result.goalset_indices.assign(static_cast<std::size_t>(B) * N_sol * T, 0);

    all_batches_succeeded = true;
    std::vector<int> order(static_cast<std::size_t>(S));
    for (int b = 0; b < B; ++b) {
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int sa, int sb) {
        const int pa = b * S + sa;
        const int pb = b * S + sb;
        if (rank_success[pa] != rank_success[pb]) return rank_success[pa] > rank_success[pb];
        if (rank_score[pa] != rank_score[pb]) return rank_score[pa] < rank_score[pb];
        return sa < sb;
      });
      bool batch_has_success = false;
      for (int s_out = 0; s_out < N_sol; ++s_out) {
        const int best_p = b * S + order[static_cast<std::size_t>(s_out)];
        const std::size_t out_idx = static_cast<std::size_t>(b) * N_sol + s_out;
        for (int j = 0; j < D; ++j) {
          result.solutions[out_idx * D + j] = q_cand[static_cast<std::size_t>(best_p) * D + j];
        }
        for (int l = 0; l < T; ++l) {
          result.goalset_indices[out_idx * T + l] =
              pose_o.selected_goalset_indices[static_cast<std::size_t>(best_p) * T + l];
        }
        result.success[out_idx] = rank_success[static_cast<std::size_t>(best_p)];
        result.position_errors[out_idx] = pose_o.position_errors[static_cast<std::size_t>(best_p)];
        result.orientation_errors[out_idx] = pose_o.orientation_errors[static_cast<std::size_t>(best_p)];
        result.collision_costs[out_idx] =
            world_col[static_cast<std::size_t>(best_p)] + self_col[static_cast<std::size_t>(best_p)];
        if (result.success[out_idx] != 0u) batch_has_success = true;
      }
      if (!batch_has_success) all_batches_succeeded = false;
    }
    return true;
  };

  // 2. Stage 1: Optional Pose-only Levenberg-Marquardt seed refinement (kernels/ik.py:18-33,305-361)
  std::vector<float> q_seeds(static_cast<std::size_t>(P) * D, 0.0f);
  if (config_.lm_iterations > 0) {
    PoseCostParams lm_pose_p{};
    lm_pose_p.position_weight = config_.lm_position_weight;
    lm_pose_p.orientation_weight = config_.lm_orientation_weight;
    lm_pose_p.track_orientation = request.track_orientation;
    lm_pose_p.num_goalset = G;
    lm_pose_p.num_seeds = S_lm;

    const float sqrt_wp = std::sqrt(std::max(config_.lm_position_weight, 0.0f));
    const float sqrt_2wr =
        request.track_orientation ? std::sqrt(std::max(2.0f * config_.lm_orientation_weight, 0.0f)) : 0.0f;
    const float w_lim = config_.lm_joint_limit_weight;

    auto eval_lm = [&](const std::vector<float>& q_in, KinematicsOutput& kin_o, PoseCostOutput& pose_o,
                       std::vector<float>& err_tot, std::vector<float>& grad_tot) -> bool {
      if (!backend_.compute_kinematics(q_in, P_lm, kin_o, error_out)) return false;
      if (!backend_.compute_pose_cost(
              kin_o.tool_positions, kin_o.tool_quaternions_wxyz, kin_o.tool_jacobians,
              request.goal_positions, request.goal_quaternions_wxyz, P_lm, lm_pose_p, pose_o, error_out)) {
        return false;
      }
      err_tot = pose_o.costs;
      grad_tot = pose_o.grad_q;
      for (int p = 0; p < P_lm; ++p) {
        for (int j = 0; j < D; ++j) {
          const float v = q_in[static_cast<std::size_t>(p) * D + j];
          const float le = std::max(lo[j] - v, 0.0f);
          const float ue = std::max(v - hi[j], 0.0f);
          const float lim_e = w_lim * (le + ue);
          float lim_j = 0.0f;
          if (le > 0.0f) lim_j -= w_lim;
          if (ue > 0.0f) lim_j += w_lim;
          grad_tot[static_cast<std::size_t>(p) * D + j] += lim_j * lim_e;
          err_tot[static_cast<std::size_t>(p)] += 0.5f * lim_e * lim_e;
        }
      }
      return true;
    };

    KinematicsOutput cur_kin{};
    PoseCostOutput cur_pose{};
    std::vector<float> cur_err, cur_grad;
    if (!eval_lm(q_lm_seeds, cur_kin, cur_pose, cur_err, cur_grad)) return false;

    std::vector<float> damping(static_cast<std::size_t>(P_lm), config_.initial_damping);
    std::vector<float> q_cand(static_cast<std::size_t>(P_lm) * D, 0.0f);
    std::vector<float> pred_red(static_cast<std::size_t>(P_lm), 0.0f);
    std::vector<float> A(static_cast<std::size_t>(D) * D, 0.0f);
    std::vector<float> neg_g(static_cast<std::size_t>(D), 0.0f);
    std::vector<float> dq(static_cast<std::size_t>(D), 0.0f);

    for (int it = 0; it < config_.lm_iterations; ++it) {
      for (int p = 0; p < P_lm; ++p) {
        std::fill(A.begin(), A.end(), 0.0f);
        for (int l = 0; l < T; ++l) {
          const float* jac = cur_kin.tool_jacobians.data() + (static_cast<std::size_t>(p) * T + l) * 6u * D;
          for (int r = 0; r < 6; ++r) {
            const float sc = (r < 3) ? sqrt_wp : sqrt_2wr;
            if (sc == 0.0f) continue;
            const float sc2 = sc * sc;
            for (int c1 = 0; c1 < D; ++c1) {
              const float v1 = jac[r * D + c1] * sc2;
              for (int c2 = 0; c2 < D; ++c2) {
                A[static_cast<std::size_t>(c1) * D + c2] += v1 * jac[r * D + c2];
              }
            }
          }
        }
        const float lam = damping[static_cast<std::size_t>(p)];
        for (int j = 0; j < D; ++j) {
          const float v = q_lm_seeds[static_cast<std::size_t>(p) * D + j];
          float lim_j = 0.0f;
          if (v < lo[j]) lim_j -= w_lim;
          if (v > hi[j]) lim_j += w_lim;
          A[static_cast<std::size_t>(j) * D + j] += lim_j * lim_j + lam;
          neg_g[static_cast<std::size_t>(j)] = -cur_grad[static_cast<std::size_t>(p) * D + j];
        }
        if (cholesky_solve(A, neg_g, D, dq)) {
          float pr = 0.0f;
          for (int j = 0; j < D; ++j) {
            const float gj = cur_grad[static_cast<std::size_t>(p) * D + j];
            pr += 0.5f * dq[static_cast<std::size_t>(j)] * (lam * dq[static_cast<std::size_t>(j)] - gj);
            q_cand[static_cast<std::size_t>(p) * D + j] =
                q_lm_seeds[static_cast<std::size_t>(p) * D + j] + dq[static_cast<std::size_t>(j)];
          }
          pred_red[static_cast<std::size_t>(p)] = pr;
        } else {
          pred_red[static_cast<std::size_t>(p)] = 0.0f;
          for (int j = 0; j < D; ++j) {
            q_cand[static_cast<std::size_t>(p) * D + j] = q_lm_seeds[static_cast<std::size_t>(p) * D + j];
          }
        }
      }

      KinematicsOutput cand_kin{};
      PoseCostOutput cand_pose{};
      std::vector<float> cand_err, cand_grad;
      if (!eval_lm(q_cand, cand_kin, cand_pose, cand_err, cand_grad)) return false;

      for (int p = 0; p < P_lm; ++p) {
        const float act_red = cur_err[static_cast<std::size_t>(p)] - cand_err[static_cast<std::size_t>(p)];
        const float pr = pred_red[static_cast<std::size_t>(p)];
        const float rho = act_red / (pr + 1.0e-8f);
        const bool accept = (pr > 0.0f) && std::isfinite(pr) && std::isfinite(rho) && (act_red >= 0.0f) &&
                            (rho >= config_.minimum_trust_ratio);
        if (accept) {
          for (int j = 0; j < D; ++j) {
            q_lm_seeds[static_cast<std::size_t>(p) * D + j] = q_cand[static_cast<std::size_t>(p) * D + j];
            cur_grad[static_cast<std::size_t>(p) * D + j] = cand_grad[static_cast<std::size_t>(p) * D + j];
          }
          for (int l = 0; l < T; ++l) {
            const std::size_t j_off = (static_cast<std::size_t>(p) * T + l) * 6u * D;
            std::copy_n(cand_kin.tool_jacobians.data() + j_off, 6u * D, cur_kin.tool_jacobians.data() + j_off);
          }
          cur_err[static_cast<std::size_t>(p)] = cand_err[static_cast<std::size_t>(p)];
          damping[static_cast<std::size_t>(p)] = std::clamp(
              damping[static_cast<std::size_t>(p)] / config_.damping_factor, config_.minimum_damping,
              config_.maximum_damping);
        } else {
          damping[static_cast<std::size_t>(p)] = std::clamp(
              damping[static_cast<std::size_t>(p)] * config_.damping_factor, config_.minimum_damping,
              config_.maximum_damping);
        }
      }
    }

    if (S_lm == S) {
      q_seeds = q_lm_seeds;
    } else {
      std::vector<int> lm_order(static_cast<std::size_t>(S_lm));
      for (int b = 0; b < B; ++b) {
        std::iota(lm_order.begin(), lm_order.end(), 0);
        std::stable_sort(lm_order.begin(), lm_order.end(), [&](int a, int c) {
          const float ea = cur_err[static_cast<std::size_t>(b) * S_lm + a];
          const float ec = cur_err[static_cast<std::size_t>(b) * S_lm + c];
          const bool fa = std::isfinite(ea);
          const bool fc = std::isfinite(ec);
          if (fa != fc) return fa;
          if (ea != ec) return ea < ec;
          return a < c;
        });
        for (int s = 0; s < S; ++s) {
          const std::size_t src = (static_cast<std::size_t>(b) * S_lm + lm_order[static_cast<std::size_t>(s)]) * D;
          const std::size_t dst = (static_cast<std::size_t>(b) * S + s) * D;
          std::copy_n(q_lm_seeds.data() + src, D, q_seeds.data() + dst);
        }
      }
    }

    if (config_.exit_early) {
      bool all_ok = false;
      if (!finalize_and_rank(q_seeds, all_ok)) return false;
      if (all_ok) return true;
    }
  } else {
    for (int b = 0; b < B; ++b) {
      for (int s = 0; s < S; ++s) {
        const std::size_t src = (static_cast<std::size_t>(b) * S_lm + s) * D;
        const std::size_t dst = (static_cast<std::size_t>(b) * S + s) * D;
        std::copy_n(q_lm_seeds.data() + src, D, q_seeds.data() + dst);
      }
    }
  }

  // 3. Stage 2: Collision-aware L-BFGS (GPU-chained on Vulkan, native loop on CPU)
  IkLbfgsLoopOutput lbfgs_out{};
  if (!backend_.solve_ik_lbfgs_loop(
          q_seeds, request.goal_positions, request.goal_quaternions_wxyz, B, S, G, request.track_orientation, scene,
          eff_mask, config_, lbfgs_out, error_out)) {
    return false;
  }

  bool all_ok = false;
  return finalize_and_rank(lbfgs_out.best_action, all_ok);
}

}  // namespace vkrobo
