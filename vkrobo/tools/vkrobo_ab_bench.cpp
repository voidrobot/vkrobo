// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Host Live A/B Benchmark Runner for libvkrobo (CPU vs Vulkan, validation OFF).
// Outputs JSON metrics for FK, Swept World Collision, Multi-seed IK, TrajOpt, and MPC.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double measure_ms(int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  const auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) fn();
  const auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

struct BenchResult {
  std::vector<float> fk_tool_pos;
  std::vector<float> swept_dist;
};

BenchResult run_backend_bench(
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    const std::string& label,
    const BenchResult* ref,
    bool trailing_comma) {
  const int D = art.num_dof;
  const int B = 4, H = 81;
  std::string err;

  // 1. FK [B*H = 324 states]
  std::vector<float> q_batch(static_cast<std::size_t>(B * H * D));
  for (int s = 0; s < B * H; ++s) {
    std::copy_n(art.default_joint_position.data(), D, q_batch.data() + s * D);
  }
  vkrobo::KinematicsOutput kout;
  const double fk_ms = measure_ms(3, 20, [&] {
    if (!backend.compute_kinematics(q_batch, B * H, kout, err)) {
      throw std::runtime_error("FK failed: " + err);
    }
  });

  // 2. Swept World Collision [B=4, H=81, speed metric ON]
  vkrobo::SceneRuntime scene;
  scene.add_cuboid({0.3f, 0.0f, 0.5f}, {1, 0, 0, 0}, {0.12f, 0.12f, 0.12f});
  vkrobo::SweptSceneCollisionOptions sw_opts;
  sw_opts.sum_distance = true;
  sw_opts.enable_speed_metric = true;
  sw_opts.speed_dt = {0.025f, 0.025f, 0.025f, 0.025f};
  vkrobo::SceneCollisionOutput scout;
  const double swept_ms = measure_ms(3, 20, [&] {
    if (!backend.compute_scene_collision_swept(kout.robot_spheres, B, H, scene, 10000.0f, 0.005f, sw_opts, scout, err)) {
      throw std::runtime_error("Swept failed: " + err);
    }
  });

  // 3. Multi-seed IK (32 seeds)
  std::vector<float> q_goal = art.default_joint_position;
  if (D > 0) q_goal[0] += 0.35f;
  if (D > 1) q_goal[1] += 0.25f;
  if (D > 3) q_goal[3] += 0.30f;
  vkrobo::KinematicsOutput gk;
  backend.compute_kinematics(q_goal, 1, gk, err);

  vkrobo::InverseKinematicsConfig ik_cfg;
  ik_cfg.num_seeds = 32;
  vkrobo::InverseKinematics ik(art, backend, ik_cfg);
  vkrobo::IkSolveRequest ik_req;
  ik_req.batch_size = 1;
  ik_req.num_goalset = 1;
  ik_req.goal_positions = gk.tool_positions;
  ik_req.goal_quaternions_wxyz = gk.tool_quaternions_wxyz;
  vkrobo::IkSolveResult ik_res;
  const double ik_ms = measure_ms(1, 5, [&] {
    if (!ik.solve(ik_req, ik_res, err)) throw std::runtime_error("IK failed: " + err);
  });

  // 4. TrajOpt (4 seeds)
  vkrobo::MotionPlanningConfig mp_cfg;
  mp_cfg.trajectory_optimization.num_seeds = 4;
  mp_cfg.trajectory_optimization.finetune_attempts = 0;
  mp_cfg.trajectory_optimization.enable_timeopt = false;
  mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
  vkrobo::MotionPlanner planner(art, backend, mp_cfg);
  const auto pinfo = planner.info();
  std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * D));
  std::vector<float> tq(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> tv(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> ta(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> tj(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::uint8_t succ = 0, used_rrt = 0;
  float cost = 0, ccost = 0, dt = 0.025f;
  std::int32_t rrt_it = 0, sel = -1;
  vkrobo::MotionPlanningRequest mreq;
  mreq.start_position = art.default_joint_position.data();
  mreq.goal_position = q_goal.data();
  mreq.optimized_knots = knots.data();
  mreq.trajectory_position = tq.data();
  mreq.trajectory_velocity = tv.data();
  mreq.trajectory_acceleration = ta.data();
  mreq.trajectory_jerk = tj.data();
  mreq.success = &succ;
  mreq.cost = &cost;
  mreq.collision_cost = &ccost;
  mreq.trajectory_dt = &dt;
  mreq.used_rrt = &used_rrt;
  mreq.rrt_iterations = &rrt_it;
  mreq.selected_seed = &sel;
  const double trajopt_ms = measure_ms(1, 3, [&] {
    if (!planner.plan(mreq, err)) throw std::runtime_error("Plan failed: " + err);
  });

  // 5. MPC 1-step (4 timing candidates, 50 L-BFGS iters; reset outside timed region)
  vkrobo::MpcConfig mcfg;
  mcfg.trajectory_dt = std::min(dt, 0.025f);
  vkrobo::MpcController mpc(planner, mcfg);
  std::vector<float> zd(static_cast<std::size_t>(D), 0.0f);
  mpc.reset(q_goal.data(), knots.data());
  vkrobo::MpcResult mres;
  const double mpc_ms = measure_ms(1, 3, [&] {
    mres = mpc.step(art.default_joint_position.data(), zd.data(), zd.data(), zd.data(), 0);
  });

  const bool ik_ok = !ik_res.success.empty() && ik_res.success[0] != 0u;
  const float ik_err = !ik_res.position_errors.empty() ? ik_res.position_errors[0] : -1.0f;
  double fk_ref_diff = 0.0;
  double swept_ref_diff = 0.0;
  if (ref != nullptr) {
    const std::size_t nf = std::min(ref->fk_tool_pos.size(), kout.tool_positions.size());
    for (std::size_t i = 0; i < nf; ++i) {
      fk_ref_diff = std::max(fk_ref_diff, static_cast<double>(std::abs(ref->fk_tool_pos[i] - kout.tool_positions[i])));
    }
    const std::size_t ns = std::min(ref->swept_dist.size(), scout.distances.size());
    for (std::size_t i = 0; i < ns; ++i) {
      swept_ref_diff = std::max(swept_ref_diff, static_cast<double>(std::abs(ref->swept_dist[i] - scout.distances[i])));
    }
  }

  std::cout << std::fixed << std::setprecision(3)
            << "  \"" << label << "\": {\n"
            << "    \"device\": \"" << backend.device_name() << "\",\n"
            << "    \"fk_324_ms\": " << fk_ms << ",\n"
            << "    \"swept_324_ms\": " << swept_ms << ",\n"
            << "    \"ik_32seed_ms\": " << ik_ms << ",\n"
            << "    \"ik_success\": " << (ik_ok ? "true" : "false") << ",\n"
            << "    \"ik_pos_err_m\": " << std::setprecision(6) << ik_err << ",\n"
            << "    \"trajopt_4seed_ms\": " << std::setprecision(3) << trajopt_ms << ",\n"
            << "    \"trajopt_success\": " << (succ ? "true" : "false") << ",\n"
            << "    \"mpc_1step_ms\": " << mpc_ms << ",\n"
            << "    \"mpc_feasible\": " << (mres.feasible ? "true" : "false") << ",\n"
            << "    \"mpc_hz\": " << (1000.0 / std::max(mpc_ms, 1e-3)) << ",\n"
            << "    \"fk_vs_cpu_max_err_m\": " << std::scientific << fk_ref_diff << ",\n"
            << "    \"swept_vs_cpu_max_err\": " << swept_ref_diff << "\n"
            << std::fixed
            << "  }" << (trailing_comma ? "," : "") << "\n";
  return BenchResult{kout.tool_positions, scout.distances};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <artifact_dir> <dynamics_dir> <spirv_dir>\n";
    return 1;
  }
  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], art, err) ||
      !vkrobo::load_robot_dynamics_extension(argv[2], art, err)) {
    std::cerr << "Artifact load failed: " << err << "\n";
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(art);
  auto vk = vkrobo::create_vulkan_backend(art, argv[3], false, err);  // validation OFF for real perf
  if (!vk) {
    std::cerr << "Vulkan init failed: " << err << "\n";
    return 1;
  }

  std::cout << "{\n";
  const BenchResult cpu_res = run_backend_bench(art, *cpu, "vkrobo_cpu", nullptr, true);
  run_backend_bench(art, *vk, "vkrobo_vulkan", &cpu_res, false);
  std::cout << "}\n";
  return 0;
}
