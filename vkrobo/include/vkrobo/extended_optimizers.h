// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"

namespace vkrobo {

class ComputeBackend;

// Cost-only rollout callback for particle optimizers (MPPI / ES):
// actions: [num_particles * horizon * action_dim] -> costs_out: [num_particles]
using ParticleCostFn = std::function<bool(
    const std::vector<float>& actions,
    std::int32_t num_particles,
    std::vector<float>& costs_out,
    std::string& error_out)>;

// Value + gradient callback for first-order optimizers (CG / GD):
// x: [dim] -> cost_out, grad_out [dim]
using ValueGradFn = std::function<bool(
    const std::vector<float>& x,
    float& cost_out,
    std::vector<float>& grad_out,
    std::string& error_out)>;

// --- 1. STOMP Particle Processor (processor_stomp.py parity) ---
class StompParticleProcessor {
 public:
  StompParticleProcessor(std::int32_t horizon, std::int32_t action_dim, double regularization = 1.0e-4);

  // Transform Gaussian samples [batch * horizon * action_dim] in-place into smooth STOMP trajectories.
  bool process_samples(std::vector<float>& samples, std::int32_t batch_size, std::string& error_out) const;

  const std::vector<float>& scale_tril() const noexcept { return scale_tril_; }
  std::int32_t horizon() const noexcept { return horizon_; }
  std::int32_t action_dim() const noexcept { return action_dim_; }

 private:
  std::int32_t horizon_ = 0;
  std::int32_t action_dim_ = 0;
  std::vector<float> scale_tril_;  // [horizon * horizon] row-major lower triangular
};

// --- 2. MPPI Optimizer (mppi.py parity) ---
struct MppiConfig {
  std::int32_t horizon = 1;
  std::int32_t action_dim = 7;
  std::int32_t num_particles = 64;
  std::int32_t num_iters = 20;
  float beta = 0.1f;            // Softmax temperature
  float step_size_mean = 0.9f;
  float step_size_cov = 0.7f;
  float init_cov = 0.25f;
  float min_cov = 1.0e-3f;
  float max_cov = 1.0f;
  bool update_cov = true;
  bool use_stomp = false;
  std::uint32_t seed = 1234u;
  std::vector<float> action_min;  // Optional [action_dim]
  std::vector<float> action_max;  // Optional [action_dim]
};

struct OptimizerResult {
  std::vector<float> best_action;  // [horizon * action_dim]
  float best_cost = 0.0f;
  std::int32_t iterations = 0;
  bool success = false;
  std::string error;
};

class MppiOptimizer {
 public:
  explicit MppiOptimizer(MppiConfig config);
  void reset(const std::vector<float>& init_mean);
  void shift(std::int32_t shift_steps = 1);
  OptimizerResult optimize(const std::vector<float>& seed_action, const ParticleCostFn& cost_fn);
  const std::vector<float>& mean() const noexcept { return mean_; }
  const std::vector<float>& cov() const noexcept { return cov_; }

 private:
  MppiConfig cfg_;
  std::vector<float> mean_;
  std::vector<float> cov_;
  std::unique_ptr<StompParticleProcessor> stomp_;
};

// --- 3. Evolution Strategies Optimizer (evolution_strategies.py parity) ---
struct EvolutionStrategiesConfig {
  std::int32_t horizon = 1;
  std::int32_t action_dim = 7;
  std::int32_t num_particles = 64;
  std::int32_t num_iters = 20;
  float learning_rate = 0.2f;
  float step_size_mean = 0.9f;
  float step_size_cov = 0.5f;
  float init_cov = 0.2f;
  float min_cov = 1.0e-3f;
  float max_cov = 1.0f;
  bool update_cov = true;
  bool use_stomp = false;
  std::uint32_t seed = 1234u;
  std::vector<float> action_min;
  std::vector<float> action_max;
};

class EvolutionStrategiesOptimizer {
 public:
  explicit EvolutionStrategiesOptimizer(EvolutionStrategiesConfig config);
  void reset(const std::vector<float>& init_mean);
  void shift(std::int32_t shift_steps = 1);
  OptimizerResult optimize(const std::vector<float>& seed_action, const ParticleCostFn& cost_fn);
  const std::vector<float>& mean() const noexcept { return mean_; }

 private:
  EvolutionStrategiesConfig cfg_;
  std::vector<float> mean_;
  std::vector<float> cov_;
  std::unique_ptr<StompParticleProcessor> stomp_;
};

// --- 4. Nonlinear Conjugate Gradient Optimizer (conjugate_gradient.py parity) ---
enum class CgBetaMethod : std::uint32_t {
  kFletcherReeves = 0u,
  kPolakRibiere = 1u,
  kDaiYuan = 2u,
};

struct ConjugateGradientConfig {
  std::int32_t num_iters = 50;
  CgBetaMethod method = CgBetaMethod::kPolakRibiere;
  float max_beta = 10.0f;
  float initial_step = 1.0f;
  float armijo_c1 = 1.0e-4f;
  float backtrack_rho = 0.5f;
  int max_line_search = 12;
  float grad_tol = 1.0e-6f;
  std::vector<float> action_min;
  std::vector<float> action_max;
};

class ConjugateGradientOptimizer {
 public:
  explicit ConjugateGradientOptimizer(ConjugateGradientConfig config = {});
  OptimizerResult optimize(const std::vector<float>& seed_action, const ValueGradFn& fn);

 private:
  ConjugateGradientConfig cfg_;
};

// --- 5. Gradient Descent Optimizer (gradient_descent.py parity) ---
struct GradientDescentConfig {
  std::int32_t num_iters = 50;
  float learning_rate = 0.1f;
  float momentum = 0.0f;
  bool use_line_search = true;
  float armijo_c1 = 1.0e-4f;
  float backtrack_rho = 0.5f;
  int max_line_search = 10;
  float grad_tol = 1.0e-6f;
  std::vector<float> action_min;
  std::vector<float> action_max;
};

class GradientDescentOptimizer {
 public:
  explicit GradientDescentOptimizer(GradientDescentConfig config = {});
  OptimizerResult optimize(const std::vector<float>& seed_action, const ValueGradFn& fn);

 private:
  GradientDescentConfig cfg_;
};

// --- 6. MultiStageOptimizer (multi_stage_optimizer.py parity) ---
using StageSolveFn = std::function<OptimizerResult(const std::vector<float>& seed_action)>;

class MultiStageOptimizer {
 public:
  void add_stage(StageSolveFn stage);
  OptimizerResult optimize(const std::vector<float>& seed_action) const;

 private:
  std::vector<StageSolveFn> stages_;
};

// --- 7. SeedIKSolver (seed_ik_solver.py: Cholesky / QR / SVD LM Jacobian IK) ---
enum class LmSolverMethod : std::uint32_t {
  kCholesky = 0u,
  kQr = 1u,
  kSvd = 2u,
};

struct SeedIKConfig {
  LmSolverMethod method = LmSolverMethod::kCholesky;
  std::int32_t num_seeds = 16;
  std::int32_t max_iterations = 40;
  float pos_weight = 1.0f;
  float ori_weight = 1.0f;
  float joint_limit_weight = 1.0f;
  float lambda_initial = 1.0e-2f;
  float lambda_factor = 5.0f;
  float lambda_min = 1.0e-6f;
  float lambda_max = 1.0e6f;
  float rho_min = 0.1f;
  float pos_tolerance = 5.0e-3f;
  float ori_tolerance = 5.0e-2f;
  float max_step_size = 0.5f;
  std::uint32_t seed = 123u;
};

struct SeedIKResult {
  std::vector<float> best_q;            // [num_dof]
  std::vector<float> seed_solutions_q;  // [num_seeds * num_dof]
  float best_pos_error = 0.0f;
  float best_ori_error = 0.0f;
  bool success = false;
  std::string error;
};

class SeedIKSolver {
 public:
  SeedIKSolver(const RobotArtifact& artifact, ComputeBackend& backend, SeedIKConfig config = {});

  // Solve IK for a single goal pose (tool_frame 0, position [3], quat_wxyz [4]).
  SeedIKResult solve(
      const std::array<float, 3>& goal_pos,
      const std::array<float, 4>& goal_quat_wxyz,
      const std::vector<float>* initial_seeds = nullptr);

 private:
  RobotArtifact artifact_;
  ComputeBackend& backend_;
  SeedIKConfig cfg_;
};

}  // namespace vkrobo
