// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/spline_layout.h"

namespace vkrobo {

struct TrajectorySeedFitterConfig {
  std::int32_t num_seeds = 4;
  std::int32_t num_knots = 16;
  std::int32_t degree = 3;
  std::int32_t interpolation_steps = 4;
  std::int32_t irls_iterations = 2;
  float regularization = 1.0e-6f;
  float acceleration_regularization = 0.5f;
  float trajectory_dt = 1.0f;
  float timing_regularization = 10.0f;
  float trust_region_regularization = 0.05f;
  float irls_epsilon = 1.0e-6f;
  float dt_epsilon = 1.0e-3f;
};

struct TrajectorySeedFitterInfo {
  std::int32_t num_dof = 0;
  std::int32_t num_knots = 0;
  std::int32_t trajectory_steps = 0;
  std::int32_t irls_iterations = 0;
  std::int32_t native_horizon() const noexcept { return trajectory_steps; }
};

struct TrajectorySeedFitterRequest {
  const float* target_position = nullptr;      // [num_seeds, trajectory_steps, num_dof]
  const float* start_position = nullptr;       // [num_seeds, num_dof]
  const float* start_velocity = nullptr;       // optional [num_seeds, num_dof]
  const float* start_acceleration = nullptr;   // optional [num_seeds, num_dof]
  const float* start_jerk = nullptr;           // optional [num_seeds, num_dof]
  const float* goal_position = nullptr;        // [num_seeds, num_dof]
  float* fitted_knots = nullptr;               // [num_seeds, num_knots, num_dof]
  float* required_dt = nullptr;                // [num_seeds]
};

// Standalone kernel-level IRLS helpers exposed for manufactured-solution parity tests
// (mirrors trajectory_seed_fitter_kernel_test.cpp across K in [2..1024]).
void seed_fitter_derivative_scale(
    const float* current_velocity,
    const float* current_acceleration,
    const float* max_velocity,
    const float* max_acceleration,
    const float* max_jerk,
    const float* basis_velocity,
    const float* basis_acceleration,
    const float* basis_jerk,
    std::int32_t seeds,
    std::int32_t steps,
    std::int32_t dof,
    std::int32_t free_knots,
    std::int32_t interpolation_steps,
    float path_normal_trace,
    float timing_regularization,
    float irls_epsilon,
    float* derivative_scale_out);

void seed_fitter_solve_irls(
    const float* position_residual,
    const float* boundary_velocity,
    const float* boundary_acceleration,
    const float* boundary_jerk,
    const float* current_velocity,
    const float* current_acceleration,
    const float* current_knots,
    const float* goal_position,
    const float* max_velocity,
    const float* max_acceleration,
    const float* max_jerk,
    const float* basis_position,
    const float* basis_velocity,
    const float* basis_acceleration,
    const float* basis_jerk,
    const float* path_normal,
    const float* derivative_scale,
    std::int32_t seeds,
    std::int32_t steps,
    std::int32_t dof,
    std::int32_t knots,
    std::int32_t interpolation_steps,
    float regularization,
    float trust_region_regularization,
    float path_diagonal_scale,
    float irls_epsilon,
    float* candidate_knots_out);

class TrajectorySeedFitter final {
 public:
  TrajectorySeedFitter(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const TrajectorySeedFitterConfig& config = {});

  TrajectorySeedFitterInfo info() const noexcept { return info_; }
  std::int32_t native_horizon() const noexcept { return info_.trajectory_steps; }
  const TrajectorySeedFitterConfig& config() const noexcept { return config_; }

  bool fit(const TrajectorySeedFitterRequest& request, std::string& error_out) const;

 private:
  void precompute_bases();

  const RobotArtifact& artifact_;
  ComputeBackend& backend_;
  TrajectorySeedFitterConfig config_;
  TrajectorySeedFitterInfo info_;
  SplineLayout layout_;

  std::vector<float> max_velocity_;
  std::vector<float> max_acceleration_;
  std::vector<float> max_jerk_;

  // Precomputed B-spline design matrices and boundary coefficients
  std::vector<float> arc_progress_;            // [T]
  std::vector<float> basis_position_;          // [T * K_f]
  std::vector<float> basis_velocity_;          // [T * K_f]
  std::vector<float> basis_acceleration_;      // [T * K_f]
  std::vector<float> basis_jerk_;              // [T * K_f]
  std::vector<float> path_normal_;             // [K_f * K_f]
  std::vector<float> fit_matrix_;              // [K_f * T]
  std::vector<float> start_pos_coeff_;         // [K_f]
  std::vector<float> start_vel_coeff_;         // [K_f]
  std::vector<float> start_acc_coeff_;         // [K_f]
  std::vector<float> start_jerk_coeff_;        // [K_f]
  std::vector<float> goal_pos_coeff_;          // [K_f]
  float path_normal_trace_ = 0.0f;
  float path_diagonal_scale_ = 0.0f;
};

}  // namespace vkrobo
