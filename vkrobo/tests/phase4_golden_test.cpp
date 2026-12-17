// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Phase 4 Golden Verification:
// Compares CPU & Vulkan Compute backends against upstream cuRobo v0.9.0 CUDA golden dumps:
//   1. MPC 19-float weight binary (mpc_cost_weights.f32)
//   2. MPC 4-candidate B-Spline forward + C-Space state cost (retime_weights=false) + backward grad_knots
//   3. Swept World Collision (speed_metric=false and speed_metric=true) distances & sphere gradients
#include <cmath>
#include "test_vulkan_env.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"

namespace {

template <typename T>
std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open golden file: " + path);
  const auto sz = f.tellg();
  f.seekg(0);
  std::vector<T> out(static_cast<std::size_t>(sz) / sizeof(T));
  if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
    throw std::runtime_error("Failed to read golden file: " + path);
  }
  return out;
}

void compute_err(
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    float& max_abs,
    float& max_rel) {
  max_abs = 0.0f;
  max_rel = 0.0f;
  if (actual.size() != expected.size()) {
    throw std::runtime_error("Size mismatch: " + std::to_string(actual.size()) +
                             " vs " + std::to_string(expected.size()));
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
      throw std::runtime_error("Non-finite value at index " + std::to_string(i));
    }
    const float diff = std::abs(actual[i] - expected[i]);
    if (diff > max_abs) max_abs = diff;
    const float denom = std::max(1.0f, std::abs(expected[i]));
    const float rel = diff / denom;
    if (rel > max_rel) max_rel = rel;
  }
}

bool run_backend_golden(
    vkrobo::ComputeBackend& backend,
    const vkrobo::RobotArtifact& art,
    const std::string& gdir,
    const std::string& tag) {
  std::cout << "\n=== Phase 4 Golden [" << tag << ": " << backend.device_name() << "] ===\n";

  // 1. Weights binary verification
  const auto w = vkrobo::load_mpc_weights_file(gdir + "/mpc_cost_weights.f32");
  const auto dw = vkrobo::default_mpc_weights();
  for (int i = 0; i < 5; ++i) {
    if (w.state_bound_weight[i] != dw.state_bound_weight[i] ||
        w.state_activation_distance[i] != dw.state_activation_distance[i] ||
        w.state_regularization_weight[i] != dw.state_regularization_weight[i]) {
      std::cerr << "[FAIL] default_mpc_weights mismatch at index " << i << "\n";
      return false;
    }
  }
  if (w.cspace_target_weight != dw.cspace_target_weight ||
      w.cspace_non_terminal_weight != dw.cspace_non_terminal_weight ||
      w.world_collision_weight != dw.world_collision_weight ||
      w.self_collision_weight != dw.self_collision_weight) {
    std::cerr << "[FAIL] default_mpc_weights scalar mismatch\n";
    return false;
  }
  std::cout << "  [PASS] mpc_cost_weights.f32 exact match with default_mpc_weights()\n";

  // 2. MPC 4-candidate B-Spline + C-Space State Cost (retime_weights=false) + Backward
  const int B = 4, K = 16, H = 81, D = art.num_dof;
  const auto u_knots = load_bin<float>(gdir + "/mpc_u_knots.bin");
  const auto q_start = load_bin<float>(gdir + "/mpc_q_start.bin");
  const auto v_start = load_bin<float>(gdir + "/mpc_v_start.bin");
  const auto a_start = load_bin<float>(gdir + "/mpc_a_start.bin");
  const auto j_start = load_bin<float>(gdir + "/mpc_j_start.bin");
  const auto q_goal = load_bin<float>(gdir + "/mpc_q_goal.bin");
  const auto cand_dts = load_bin<float>(gdir + "/mpc_cand_dts.bin");
  const auto exp_pos = load_bin<float>(gdir + "/mpc_bspline_pos.bin");
  const auto exp_vel = load_bin<float>(gdir + "/mpc_bspline_vel.bin");
  const auto exp_acc = load_bin<float>(gdir + "/mpc_bspline_acc.bin");
  const auto exp_jerk = load_bin<float>(gdir + "/mpc_bspline_jerk.bin");
  const auto exp_cost = load_bin<float>(gdir + "/mpc_cspace_cost.bin");
  const auto exp_gk = load_bin<float>(gdir + "/mpc_cspace_grad_knots.bin");

  std::string err;
  vkrobo::BSplineForwardParams fparams;
  fparams.batch_size = B;
  fparams.num_knots = K;
  fparams.degree = 3;
  fparams.interpolation_steps = 4;
  fparams.padded_horizon = H;

  std::vector<float> zero_d(static_cast<std::size_t>(D), 0.0f);
  std::vector<std::int32_t> zero_idx(static_cast<std::size_t>(B), 0);
  std::vector<std::uint32_t> imp(static_cast<std::size_t>(B), 1u);
  vkrobo::BSplineForwardOutput bs_out;
  if (!backend.compute_bspline_forward(
          u_knots, q_start, v_start, a_start, j_start,
          q_goal, zero_d, zero_d, zero_d, zero_idx, zero_idx, cand_dts, imp,
          fparams, bs_out, err)) {
    std::cerr << "[FAIL] compute_bspline_forward: " << err << "\n";
    return false;
  }

  float ma = 0.0f, mr = 0.0f;
  compute_err(bs_out.position, exp_pos, ma, mr);
  std::cout << "  bspline_pos: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (ma > 1.0e-5f) return false;
  compute_err(bs_out.velocity, exp_vel, ma, mr);
  std::cout << "  bspline_vel: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (ma > 1.0e-4f) return false;
  compute_err(bs_out.acceleration, exp_acc, ma, mr);
  std::cout << "  bspline_acc: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (ma > 1.0e-3f) return false;
  compute_err(bs_out.jerk, exp_jerk, ma, mr);
  std::cout << "  bspline_jerk: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (mr > 1.0e-3f) return false;

  vkrobo::CspaceStateCostParams cparams;
  cparams.batch_size = B;
  cparams.horizon = H;
  cparams.bound_weights = w.state_bound_weight;
  cparams.reg_weights = w.state_regularization_weight;
  cparams.activation_distance = w.state_activation_distance;
  cparams.cspace_target_weight = w.cspace_target_weight;
  cparams.cspace_non_terminal_weight_factor = w.cspace_non_terminal_weight;
  cparams.compute_effort = false;
  cparams.write_state_grad = true;
  cparams.write_effort_grad = false;
  cparams.retime_weights = false;
  cparams.retime_regularization_weights = true;

  std::vector<float> zero_eff(static_cast<std::size_t>(B * H * D), 0.0f);
  vkrobo::CspaceStateCostOutput c_out;
  if (!backend.compute_cspace_state_cost(
          bs_out.position, bs_out.velocity, bs_out.acceleration, bs_out.jerk, zero_eff,
          cand_dts, q_goal, zero_idx, cparams, c_out, err)) {
    std::cerr << "[FAIL] compute_cspace_state_cost: " << err << "\n";
    return false;
  }
  compute_err(c_out.cost, exp_cost, ma, mr);
  std::cout << "  mpc_cspace_cost: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (mr > 1.0e-4f) return false;

  vkrobo::BSplineBackwardParams bparams;
  bparams.batch_size = B;
  bparams.num_knots = K;
  bparams.degree = 3;
  bparams.interpolation_steps = 4;
  bparams.padded_horizon = H;
  bparams.use_effort = false;
  std::vector<std::int32_t> dt_idx{0, 1, 2, 3};
  std::vector<float> zero_coll(static_cast<std::size_t>(B * H * D), 0.0f);
  std::vector<float> empty_f;
  vkrobo::BSplineBackwardOutput bsb_out;
  if (!backend.compute_bspline_backward(
          c_out.grad_pos, c_out.grad_vel, c_out.grad_acc, c_out.grad_jerk,
          zero_coll, empty_f, empty_f, empty_f,
          cand_dts, dt_idx, imp, bparams, bsb_out, err)) {
    std::cerr << "[FAIL] compute_bspline_backward: " << err << "\n";
    return false;
  }
  compute_err(bsb_out.grad_knots, exp_gk, ma, mr);
  std::cout << "  mpc_cspace_grad_knots: max_abs=" << ma << " max_rel=" << mr << "\n";
  if (ma > 0.05f || mr > 5.0e-3f) return false;

  // 3. Swept World Collision (speed OFF & speed ON)
  const int B_sw = 2;
  const auto sw_spheres = load_bin<float>(gdir + "/swept_spheres.bin");
  const auto sw_dt = load_bin<float>(gdir + "/swept_speed_dt.bin");
  const auto exp_ns_d = load_bin<float>(gdir + "/swept_nospeed_dist.bin");
  const auto exp_ns_g = load_bin<float>(gdir + "/swept_nospeed_grad.bin");
  const auto exp_sp_d = load_bin<float>(gdir + "/swept_speed_dist.bin");
  const auto exp_sp_g = load_bin<float>(gdir + "/swept_speed_grad.bin");

  // Reconstruct the exact two cuboids from manifest (mid_s = spheres[0, H/2, S-1, :3])
  const int S = art.num_spheres;
  const std::size_t mid_idx = (static_cast<std::size_t>(H / 2) * static_cast<std::size_t>(S) +
                               static_cast<std::size_t>(S - 1)) * 4u;
  const float mx = sw_spheres[mid_idx + 0u];
  const float my = sw_spheres[mid_idx + 1u];
  const float mz = sw_spheres[mid_idx + 2u];

  vkrobo::SceneRuntime scene;
  scene.add_cuboid({mx, my, mz}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.12f, 0.12f, 0.12f});
  scene.add_cuboid({mx + 0.08f, my - 0.06f, mz + 0.05f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.10f, 0.14f, 0.08f});

  for (int mode = 0; mode < 2; ++mode) {
    const bool enable_speed = (mode == 1);
    vkrobo::SweptSceneCollisionOptions sw_opts;
    sw_opts.sum_distance = true;
    sw_opts.accumulate = false;
    sw_opts.enable_speed_metric = enable_speed;
    sw_opts.speed_dt = sw_dt;
    vkrobo::SceneCollisionOutput sc_out;
    if (!backend.compute_scene_collision_swept(
            sw_spheres, B_sw, H, scene, w.world_collision_weight, 0.005f, sw_opts, sc_out, err)) {
      std::cerr << "[FAIL] compute_scene_collision_swept: " << err << "\n";
      return false;
    }
    const auto& ed = enable_speed ? exp_sp_d : exp_ns_d;
    const auto& eg = enable_speed ? exp_sp_g : exp_ns_g;
    compute_err(sc_out.distances, ed, ma, mr);
    std::cout << "  swept(" << (enable_speed ? "speed" : "nospeed") << ") dist: max_abs=" << ma << " max_rel=" << mr << "\n";
    if (mr > 1.0e-3f) return false;
    compute_err(sc_out.sphere_gradients, eg, ma, mr);
    std::cout << "  swept(" << (enable_speed ? "speed" : "nospeed") << ") grad: max_abs=" << ma << " max_rel=" << mr << "\n";
    if (mr > 1.0e-3f) return false;
  }

  if (backend.validation_error_count() != 0u) {
    std::cerr << "[FAIL] Vulkan validation errors: " << backend.validation_error_count() << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <robot_artifact_dir> <phase4_golden_dir> <spirv_dir>\n";
    return 1;
  }
  const std::string art_dir = argv[1];
  const std::string gdir = argv[2];
  const std::string spirv_dir = argv[3];

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(art_dir, art, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }
  // Load full joint bounds from Phase 3-A golden (same artifact used in Phase 3-A/3-B)
  const std::string p3a_dir = gdir.substr(0, gdir.find_last_of('/')) + "/phase3a_trajopt_franka_v090";
  art.joint_position_bounds = load_bin<float>(p3a_dir + "/joint_position_bounds.bin");
  art.joint_velocity_bounds = load_bin<float>(p3a_dir + "/joint_velocity_bounds.bin");
  art.joint_acceleration_bounds = load_bin<float>(p3a_dir + "/joint_acceleration_bounds.bin");
  art.joint_jerk_bounds = load_bin<float>(p3a_dir + "/joint_jerk_bounds.bin");
  art.joint_effort_bounds = load_bin<float>(p3a_dir + "/joint_effort_bounds.bin");
  art.link_masses_com = load_bin<float>(p3a_dir + "/link_masses_com.bin");
  art.link_inertias = load_bin<float>(p3a_dir + "/link_inertias.bin");
  art.has_dynamics = true;

  auto cpu = vkrobo::create_cpu_backend(art);
  if (!run_backend_golden(*cpu, art, gdir, "CPU")) {
    std::cerr << "[FAIL] Phase 4 CPU golden test failed\n";
    return 1;
  }

  auto vk = vkrobo::create_vulkan_backend(art, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!run_backend_golden(*vk, art, gdir, "Vulkan")) {
    std::cerr << "[FAIL] Phase 4 Vulkan golden test failed\n";
    return 1;
  }

  std::cout << "\n[PASS] Phase 4 Golden Verification PASSED (CPU + Vulkan, 0 validation errors).\n";
  return 0;
}
