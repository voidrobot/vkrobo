// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/extended_optimizers.h"

namespace {

bool test_optimizers() {
  const std::vector<float> target{0.5f, -0.4f, 0.3f, -0.2f};
  auto quad_cost = [&](const std::vector<float>& actions, std::int32_t P,
                       std::vector<float>& costs, std::string&) -> bool {
    costs.assign(static_cast<std::size_t>(P), 0.0f);
    for (int p = 0; p < P; ++p) {
      float c = 0.0f;
      for (int d = 0; d < 4; ++d) {
        const float e = actions[p * 4 + d] - target[d];
        c += e * e;
      }
      costs[p] = c;
    }
    return true;
  };
  auto quad_vg = [&](const std::vector<float>& x, float& c, std::vector<float>& g, std::string&) -> bool {
    c = 0.0f;
    g.resize(4);
    for (int d = 0; d < 4; ++d) {
      const float e = x[d] - target[d];
      c += 0.5f * e * e;
      g[d] = e;
    }
    return true;
  };

  // 1. STOMP boundary conditions & smoothness
  vkrobo::StompParticleProcessor stomp(12, 4);
  std::vector<float> samples(2 * 12 * 4, 1.0f);
  std::string err;
  if (!stomp.process_samples(samples, 2, err)) { std::cerr << err << "\n"; return false; }
  for (int b = 0; b < 2; ++b) {
    for (int d = 0; d < 4; ++d) {
      if (std::fabs(samples[(b * 12 + 0) * 4 + d]) > 1e-6f ||
          std::fabs(samples[(b * 12 + 10) * 4 + d]) > 1e-6f ||
          std::fabs(samples[(b * 12 + 11) * 4 + d]) > 1e-6f) {
        std::cerr << "FAIL: STOMP boundary zeros violated\n";
        return false;
      }
    }
  }

  // 2. MPPI
  vkrobo::MppiConfig mcfg;
  mcfg.horizon = 1; mcfg.action_dim = 4; mcfg.num_particles = 128; mcfg.num_iters = 30; mcfg.beta = 0.05f;
  vkrobo::MppiOptimizer mppi(mcfg);
  const auto mr = mppi.optimize({0, 0, 0, 0}, quad_cost);
  std::cout << "[MPPI] best_cost=" << mr.best_cost << "\n";
  if (!mr.success || mr.best_cost > 1.0e-2f) return false;

  // 3. Evolution Strategies
  vkrobo::EvolutionStrategiesConfig ecfg;
  ecfg.horizon = 1; ecfg.action_dim = 4; ecfg.num_particles = 128; ecfg.num_iters = 40; ecfg.learning_rate = 0.3f;
  vkrobo::EvolutionStrategiesOptimizer es(ecfg);
  const auto er = es.optimize({0, 0, 0, 0}, quad_cost);
  std::cout << "[ES] best_cost=" << er.best_cost << "\n";
  if (!er.success || er.best_cost > 1.0e-2f) return false;

  // 4. Conjugate Gradient (FR, PR, DY) & Gradient Descent
  for (auto m : {vkrobo::CgBetaMethod::kFletcherReeves, vkrobo::CgBetaMethod::kPolakRibiere, vkrobo::CgBetaMethod::kDaiYuan}) {
    vkrobo::ConjugateGradientConfig ccfg;
    ccfg.method = m; ccfg.num_iters = 20;
    vkrobo::ConjugateGradientOptimizer cg(ccfg);
    const auto cr = cg.optimize({-1.0f, 1.0f, -0.5f, 0.8f}, quad_vg);
    if (!cr.success || cr.best_cost > 1.0e-6f) return false;
  }
  vkrobo::GradientDescentConfig gd_cfg;
  gd_cfg.learning_rate = 0.5f;
  vkrobo::GradientDescentOptimizer gd(gd_cfg);
  const auto gr = gd.optimize({-1.0f, 1.0f, -0.5f, 0.8f}, quad_vg);
  std::cout << "[GD] best_cost=" << gr.best_cost << "\n";
  if (!gr.success || gr.best_cost > 1.0e-5f) return false;

  // 5. MultiStageOptimizer (MPPI -> CG)
  vkrobo::MultiStageOptimizer ms;
  ms.add_stage([&](const std::vector<float>& s) { return mppi.optimize(s, quad_cost); });
  ms.add_stage([&](const std::vector<float>& s) {
    vkrobo::ConjugateGradientOptimizer cg;
    return cg.optimize(s, quad_vg);
  });
  const auto msr = ms.optimize({-1.0f, 1.0f, -1.0f, 1.0f});
  std::cout << "[MultiStage MPPI->CG] best_cost=" << msr.best_cost << "\n";
  if (!msr.success || msr.best_cost > 1.0e-6f) return false;
  return true;
}

bool test_seed_ik(const char* name, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  // Generate reachable goal pose via FK of a known valid Franka joint state
  const std::vector<float> q_ref{0.3f, -0.5f, 0.2f, -2.1f, 0.15f, 1.6f, 0.4f};
  vkrobo::KinematicsOutput ko;
  std::string err;
  if (!backend.compute_kinematics(q_ref, 1, ko, err)) return false;
  const std::array<float, 3> gpos{ko.tool_positions[0], ko.tool_positions[1], ko.tool_positions[2]};
  const std::array<float, 4> gquat{
      ko.tool_quaternions_wxyz[0], ko.tool_quaternions_wxyz[1],
      ko.tool_quaternions_wxyz[2], ko.tool_quaternions_wxyz[3]};

  for (auto method : {vkrobo::LmSolverMethod::kCholesky, vkrobo::LmSolverMethod::kQr, vkrobo::LmSolverMethod::kSvd}) {
    vkrobo::SeedIKConfig cfg;
    cfg.method = method;
    cfg.num_seeds = 12;
    cfg.max_iterations = 35;
    vkrobo::SeedIKSolver solver(art, backend, cfg);
    const auto r = solver.solve(gpos, gquat);
    std::cout << "[" << name << "] SeedIK(method=" << static_cast<int>(method)
              << "): success=" << r.success
              << " pos_err=" << r.best_pos_error << "m ori_err=" << r.best_ori_error << "rad\n";
    if (!r.success || r.best_pos_error > 5.0e-3f || r.best_ori_error > 5.0e-2f) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5e_golden_test <franka_artifact> <spirv_dir>\n";
    return 2;
  }
  if (!test_optimizers()) return 1;

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], art, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }
  auto cpu = vkrobo::create_cpu_backend(art);
  if (!test_seed_ik("CPU", art, *cpu)) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(art, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) { std::cerr << "create_vulkan_backend failed: " << err << "\n"; return 1; }
  if (!test_seed_ik("Vulkan", art, *vk)) return 1;
  if (vk->validation_error_count() != 0u) return 1;
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  std::cout << "PASS: Phase 5-E Extended Optimizers & SeedIK Test\n";
  return 0;
}
