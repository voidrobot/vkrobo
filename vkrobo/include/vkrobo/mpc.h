// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 cpp_runtime/robot/include/curobo_robot_runtime/mpc.h
// and src/mpc_cuda.h.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/motion_planner.h"
#include "vkrobo/trajectory_optimization.h"

namespace vkrobo {

// Matches upstream mpc.h:17-30
struct MpcConfig {
  static constexpr int TIMING_CANDIDATES = 4;
  static constexpr float MINIMUM_KNOT_DT = 0.01f;
  static constexpr float DEFAULT_MAXIMUM_KNOT_DT = 0.1f;
  static constexpr float MAXIMUM_DT_SCALE = 2.0f;

  int iterations = 50;
  bool line_search_backtracking = true;
  float trajectory_dt = 0.025f;
  float collision_activation_distance = 0.005f;
  // Position/orientation weights from lbfgs_mpc.yml.
  std::array<float, 2> tool_pose_weight{5000.0f, 200.0f};
  // Dense validation buffer cap matching upstream Franka artifact (2000 samples).
  std::int32_t interpolation_buffer_size = 2000;
  // Optional path to mpc_cost_weights.f32; empty uses lbfgs_mpc.yml defaults.
  std::string weights_file;

  // Timing & validation overrides.
  float minimum_dt = 0.001f;
  float validation_interpolation_dt = 0.004f;
  float max_sphere_step_scale = 2.0f;

  // L-BFGS & line search hyperparameters (defaults match lbfgs_mpc.yml).
  std::int32_t lbfgs_history_m = 27;
  float lbfgs_epsilon = 0.01f;
  float lbfgs_initial_step_scale = 0.01f;
  float lbfgs_step_scale = 0.98f;
  float lbfgs_step_max_min = 0.05f;
  bool lbfgs_stable_mode = true;
  bool lbfgs_use_geometric_scaling = true;
  bool lbfgs_scale_step = true;
  LineSearchMode line_search_mode = LineSearchMode::kApproxWolfe;
  float line_search_c1 = 1.0e-3f;
  float line_search_c2 = 0.98f;
  std::vector<float> line_search_scales{0.01f, 0.1f, 0.5f, 1.0f};
  std::int32_t convergence_iteration = 0;
  float cost_delta_threshold = 0.0f;
  float cost_relative_threshold = 0.0f;
};

// Matches upstream mpc.h:33-41
struct MpcCartesianConfig {
  std::array<float, 3> direction{0.0f, 0.0f, 1.0f};
  bool direction_in_goal_frame = false;
  float along_direction_weight = 1.0f;
  bool constrain_path = true;
};

// Matches upstream mpc.h:44-55
struct MpcResult {
  bool feasible = false;
  float cost = 0.0f;
  float collision_cost = 0.0f;
  float trajectory_dt = 0.0f;
  int selected_candidate = -1;
  const float* position = nullptr;
  const float* velocity = nullptr;
  const float* acceleration = nullptr;
  const float* jerk = nullptr;
};

// 19-float MPC weight layout matching export_mpc_weights.py (schema v2) & lbfgs_mpc.yml.
struct MpcWeights {
  std::array<float, 5> state_bound_weight{1000.0f, 1000.0f, 1000.0f, 100.0f, 0.0f};
  std::array<float, 5> state_activation_distance{0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
  std::array<float, 5> state_regularization_weight{0.01f, 10000.0f, 10.0f, 0.0f, 0.0f};
  float cspace_target_weight = 1000.0f;
  float cspace_non_terminal_weight = 0.0f;
  float world_collision_weight = 10000.0f;
  float self_collision_weight = 100000.0f;
};

MpcWeights default_mpc_weights() noexcept;
MpcWeights load_mpc_weights_file(const std::string& path);

// Low-level MPC helper operations (1:1 port of mpc_cuda.cu:10-112).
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
    int tools);

void mpc_tail(
    const float* seed,
    float* goal,
    std::uint8_t implicit_goal,
    int knots,
    int dof);

void mpc_shift(
    const float* input,
    float* output,
    const float* goal,
    int shift,
    int rows,
    int knots,
    int dof);

void mpc_broadcast(
    const float* input,
    float* output,
    int values,
    int rows);

void mpc_rank(
    std::uint8_t* success,
    const float* cost,
    const float* dt,
    float* rank,
    int candidates);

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
    int batches = 1);

// Persistent c-space / Cartesian MPC controller sharing MotionPlanner's model, backend, and scene.
class MpcController final {
 public:
  explicit MpcController(const MotionPlanner& planner, const MpcConfig& config = {});
  ~MpcController();
  MpcController(const MpcController&) = delete;
  MpcController& operator=(const MpcController&) = delete;

  TrajectoryOptimizationInfo info() const;
  void update_dt(float trajectory_dt);
  std::array<float, MpcConfig::TIMING_CANDIDATES> candidate_dts() const;

  void reset(const float* goal, const float* seed_knots);
  void reset_cartesian(
      const float* positions,
      const float* quaternions_wxyz,
      const float* seed_knots,
      const MpcCartesianConfig& config = {});
  void update_cartesian_target(const float* positions, const float* quaternions_wxyz);

  MpcResult step(
      const float* position,
      const float* velocity,
      const float* acceleration,
      const float* jerk,
      int executed_knots);

  void accept();

  bool validate_trajectory(
      const float* position,
      const float* velocity,
      const float* acceleration,
      const float* jerk,
      float sample_dt);

  int graph_capture_count() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vkrobo
