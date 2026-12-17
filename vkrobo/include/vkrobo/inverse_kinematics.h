// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/scene.h"

namespace vkrobo {

class ComputeBackend;
class SharedRobotModel;

// Matches line_search_kernel.cuh:15-17
enum class LineSearchMode : std::uint32_t {
  kWolfe = 0u,
  kStrongWolfe = 1u,
  kApproxWolfe = 2u,
};

// Matches line_search_kernel.cuh:196-199 and line_search_helpers.cuh:14
enum class LineSearchStatus : std::int32_t {
  kBaseline = 0,
  kWolfe = 1,
  kArmijo = 2,
  kFallback = 4,
  kBacktrack = 5,
};

struct PoseCostParams {
  float position_weight = 10000.0f;
  float orientation_weight = 500.0f;
  float position_tolerance = 0.0f;
  float orientation_tolerance = 0.0f;
  bool track_orientation = true;
  std::int32_t num_goalset = 1;
  // Number of seeds sharing each batch goal (goal_idx = problem_idx / num_seeds).
  std::int32_t num_seeds = 1;
};

struct PoseCostOutput {
  std::vector<float> costs;                              // [P]
  std::vector<float> position_errors;                    // [P]
  std::vector<float> orientation_errors;                 // [P]
  std::vector<std::int32_t> selected_goalset_indices;    // [P * num_tool_frames]
  std::vector<float> grad_q;                             // [P * num_dof]
};

struct BoundCostParams {
  float bound_weight = 5000.0f;
  float activation_distance = 0.01f;
  float cspace_target_weight = 0.0f;
  std::vector<float> retract_q;                 // [num_dof] (empty -> artifact default_joint_position)
  std::vector<float> cspace_target_dof_weight;  // [num_dof] (empty -> all 1.0f)
};

struct BoundCostOutput {
  std::vector<float> costs;   // [B]
  std::vector<float> grad_q;  // [B * num_dof]
};

struct LineSearchParams {
  LineSearchMode mode = LineSearchMode::kApproxWolfe;
  bool backtracking = false;
  float c_1 = 1.0e-5f;
  float c_2 = 0.9f;
  std::int32_t convergence_iteration = 10;
  float cost_delta_threshold = 0.0f;
  float cost_relative_threshold = 0.0f;
  std::vector<float> scales = {0.1f, 0.5f, 1.0f};  // [K], 1 <= K <= 32
};

struct LineSearchState {
  std::vector<float> best_cost;                    // [B]
  std::vector<float> best_action;                  // [B * D]
  std::vector<std::int32_t> best_iteration;        // [B]
  std::vector<std::int32_t> current_iteration;     // [B]
  std::vector<std::uint32_t> converged;            // [B] (0 or 1)
  std::vector<float> exploration_cost;             // [B]
  std::vector<float> exploration_action;           // [B * D]
  std::vector<float> exploration_gradient;         // [B * D]
  std::vector<float> selected_cost;                // [B]
  std::vector<float> selected_action;              // [B * D]
  std::vector<float> selected_gradient;            // [B * D]
  std::vector<std::int32_t> line_search_index;     // [B]
  std::vector<std::int32_t> line_search_status;    // [B]
  std::vector<std::uint32_t> curvature_update_valid;  // [B] (0 or 1)
  std::vector<float> beta;                         // [B]
};

struct LbfgsParams {
  std::int32_t history_m = 8;
  float epsilon = 0.01f;
  bool stable_mode = true;
  bool use_geometric_scaling = true;
  bool scale_step = true;
  std::vector<float> step_max;          // [D]
  std::vector<float> candidate_scales;  // [K]
};

struct LbfgsState {
  std::vector<float> step_direction;         // [B * D]
  std::vector<float> candidates;             // [B * K * D]
  std::vector<float> rho_buffer;             // [M * B]
  std::vector<float> y_buffer;               // [M * B * D]
  std::vector<float> s_buffer;               // [M * B * D]
  std::vector<float> x_0;                    // [B * D]
  std::vector<float> grad_0;                 // [B * D]
  std::vector<std::int32_t> history_head;    // [B]
  std::vector<std::int32_t> history_count;   // [B]
};

// Matches upstream InverseKinematicsConfig (inverse_kinematics.h:26-64) + lbfgs_ik.yml defaults.
struct InverseKinematicsConfig {
  std::int32_t num_seeds = 32;
  std::int32_t lm_num_seeds = 0;  // 0 -> use num_seeds; > num_seeds -> larger LM pool staged down to num_seeds
  std::int32_t lm_iterations = 16;
  std::int32_t lbfgs_iterations = 80;
  bool exit_early = true;
  bool check_effort_limits = false;

  float position_tolerance = 0.005f;
  float orientation_tolerance = 0.05f;

  // Stage 1 (Pose-only LM) weights & damping
  float lm_position_weight = 1.0f;
  float lm_orientation_weight = 1.0f;
  float lm_joint_limit_weight = 1.0f;
  float initial_damping = 1.0f;
  float damping_factor = 2.0f;
  float minimum_damping = 1.0e-5f;
  float maximum_damping = 1.0e10f;
  float minimum_trust_ratio = 1.0e-5f;

  // Stage 2 (Collision-aware L-BFGS) weights & optimizer settings
  float position_weight = 10000.0f;
  float orientation_weight = 500.0f;
  float bound_weight = 5000.0f;
  float bound_activation_distance = 0.01f;
  float cspace_target_weight = 0.0f;
  float self_collision_weight = 5000.0f;
  float scene_collision_weight = 5000.0f;
  float optimizer_collision_activation_distance = 0.0f;
  float collision_activation_distance = 0.0f;
  bool check_self_collision = true;

  std::int32_t lbfgs_history_m = 8;
  float lbfgs_epsilon = 0.01f;
  float lbfgs_initial_step_scale = 0.00025f;
  float lbfgs_step_scale = 0.98f;
  bool lbfgs_stable_mode = true;
  bool lbfgs_use_geometric_scaling = true;
  bool lbfgs_scale_step = true;

  LineSearchMode line_search_mode = LineSearchMode::kApproxWolfe;
  bool line_search_backtracking = false;
  float line_search_c1 = 1.0e-5f;
  float line_search_c2 = 0.9f;
  std::int32_t convergence_iteration = 10;
  float cost_delta_threshold = 0.0f;
  float cost_relative_threshold = 0.0f;
  std::vector<float> line_search_scales = {0.1f, 0.5f, 1.0f};

  // Halton seed pool size (matches IkManifest::num_seed_samples).
  std::int32_t num_seed_samples = 256;
  // Optional per-DOF weights [num_dof]; empty uses uniform 1.0f.
  std::vector<float> cspace_target_dof_weight;
  std::vector<float> cspace_rank_dof_weight;

  // Ranking weights
  float position_rank_weight = 200.0f;
  float orientation_rank_weight = 20.0f;
  float cspace_rank_weight = 1.0f;
};

struct IkSolveRequest {
  // [batch_size * num_tool_frames * num_goalset * 3]
  std::vector<float> goal_positions;
  // [batch_size * num_tool_frames * num_goalset * 4] (wxyz)
  std::vector<float> goal_quaternions_wxyz;
  // Optional fixed seeds: [batch_size * num_seeds * num_dof]. Empty -> deterministic Halton seeds.
  std::vector<float> seed_positions;
  // Optional current joint state: [batch_size * num_dof].
  std::vector<float> current_positions;
  // Optional per-sphere collision bitmask: [num_spheres]. Empty -> all 0xFFFFFFFFu.
  std::vector<std::uint32_t> sphere_collision_mask;

  std::int32_t batch_size = 1;
  std::int32_t num_goalset = 1;
  std::int32_t num_solutions = 1;
  std::int32_t seed_offset = 0;
  bool track_orientation = true;
};

struct IkSolveResult {
  std::vector<float> solutions;                    // [batch_size * num_solutions * num_dof]
  std::vector<std::uint8_t> success;               // [batch_size * num_solutions]
  std::vector<float> position_errors;              // [batch_size * num_solutions]
  std::vector<float> orientation_errors;           // [batch_size * num_solutions]
  std::vector<float> collision_costs;              // [batch_size * num_solutions]
  std::vector<std::int32_t> goalset_indices;       // [batch_size * num_solutions * num_tool_frames]
};

// Output of backend-executed multi-iteration L-BFGS loop over P = batch_size * num_seeds problems.
struct IkLbfgsLoopOutput {
  std::vector<float> best_action;  // [P * num_dof]
  std::vector<float> best_cost;    // [P]
};

class InverseKinematics final {
 public:
  InverseKinematics(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const InverseKinematicsConfig& config = {});

  InverseKinematics(
      std::shared_ptr<SharedRobotModel> shared_model,
      ComputeBackend& backend,
      const InverseKinematicsConfig& config = {},
      const SceneRuntime* default_scene = nullptr);

  const InverseKinematicsConfig& config() const noexcept { return config_; }

  bool solve(
      const IkSolveRequest& request,
      const SceneRuntime* scene,
      IkSolveResult& result,
      std::string& error_out);

  bool solve(
      const IkSolveRequest& request,
      IkSolveResult& result,
      std::string& error_out) {
    return solve(request, default_scene_, result, error_out);
  }

 private:
  void init_halton_seeds();
  const RobotArtifact& active_artifact() const noexcept;

  const RobotArtifact* artifact_ptr_ = nullptr;
  std::shared_ptr<SharedRobotModel> shared_model_;
  ComputeBackend& backend_;
  InverseKinematicsConfig config_;
  const SceneRuntime* default_scene_ = nullptr;
  std::vector<float> halton_template_seeds_;  // [num_seed_samples * num_dof]
};

}  // namespace vkrobo
