// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"

namespace {

bool load_f32_bin(const std::string& path, std::vector<float>& out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "Failed to open golden file: %s\n", path.c_str());
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 0 || (sz % 4) != 0) return false;
  out.resize(static_cast<std::size_t>(sz) / 4u);
  ifs.seekg(0, std::ios::beg);
  return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e9f;
  float max_d = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) return 1.0e9f;
    if (d > max_d) max_d = d;
  }
  return max_d;
}

float max_quat_dot_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || (a.size() % 4u) != 0u) return 1.0e9f;
  float max_err = 0.0f;
  for (std::size_t i = 0; i < a.size(); i += 4u) {
    const float dot = std::fabs(
        a[i + 0] * b[i + 0] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3]);
    const float err = std::fabs(1.0f - dot);
    if (!std::isfinite(err)) return 1.0e9f;
    if (err > max_err) max_err = err;
  }
  return max_err;
}

bool check_metric(const char* backend_tag, const char* name, float err, float tol) {
  const bool ok = (err <= tol);
  std::printf("  [%s] %-28s max_err=%.3e (tol=%.1e) -> %s\n",
              backend_tag, name, err, tol, ok ? "PASS" : "FAIL");
  return ok;
}

bool run_backend_suite(
    vkrobo::ComputeBackend& backend,
    const vkrobo::RobotArtifact& artifact,
    const std::string& golden_dir,
    vkrobo::RolloutStepOutput& rollout_out) {
  const char* tag = (backend.kind() == vkrobo::BackendKind::kCpu) ? "CPU" : "VK ";
  std::printf("=== Running Phase 1-B Golden Suite on %s (%s) ===\n", tag, backend.device_name().c_str());

  std::vector<float> q_in, exp_pos, exp_quat, exp_jac, exp_sph;
  std::vector<float> bwd_gs, bwd_gp, bwd_gq, exp_grad_q;
  std::vector<float> exp_sc_max_d, exp_sc_max_g, exp_sc_sum_d, exp_sc_sum_g;
  std::vector<float> exp_sc_psm_d, exp_sc_psm_g;
  std::vector<float> exp_cub_d, exp_cub_g, exp_cap_d, exp_cap_g, exp_cyl_d, exp_cyl_g;
  std::vector<float> exp_vox_d, exp_vox_g, vox_esdf_in;

  if (!load_f32_bin(golden_dir + "/q_input.bin", q_in) ||
      !load_f32_bin(golden_dir + "/fk_tool_position.bin", exp_pos) ||
      !load_f32_bin(golden_dir + "/fk_tool_quaternion_wxyz.bin", exp_quat) ||
      !load_f32_bin(golden_dir + "/fk_jacobian.bin", exp_jac) ||
      !load_f32_bin(golden_dir + "/fk_robot_spheres.bin", exp_sph) ||
      !load_f32_bin(golden_dir + "/bwd_grad_spheres_in.bin", bwd_gs) ||
      !load_f32_bin(golden_dir + "/bwd_grad_tool_pos_in.bin", bwd_gp) ||
      !load_f32_bin(golden_dir + "/bwd_grad_tool_quat_in.bin", bwd_gq) ||
      !load_f32_bin(golden_dir + "/bwd_grad_q_out.bin", exp_grad_q) ||
      !load_f32_bin(golden_dir + "/self_coll_dist_max.bin", exp_sc_max_d) ||
      !load_f32_bin(golden_dir + "/self_coll_grad_max.bin", exp_sc_max_g) ||
      !load_f32_bin(golden_dir + "/self_coll_dist_sum.bin", exp_sc_sum_d) ||
      !load_f32_bin(golden_dir + "/self_coll_grad_sum.bin", exp_sc_sum_g) ||
      !load_f32_bin(golden_dir + "/self_coll_dist_psm.bin", exp_sc_psm_d) ||
      !load_f32_bin(golden_dir + "/self_coll_grad_psm.bin", exp_sc_psm_g) ||
      !load_f32_bin(golden_dir + "/scene_cuboid_dist.bin", exp_cub_d) ||
      !load_f32_bin(golden_dir + "/scene_cuboid_grad.bin", exp_cub_g) ||
      !load_f32_bin(golden_dir + "/scene_capsule_dist.bin", exp_cap_d) ||
      !load_f32_bin(golden_dir + "/scene_capsule_grad.bin", exp_cap_g) ||
      !load_f32_bin(golden_dir + "/scene_cylinder_dist.bin", exp_cyl_d) ||
      !load_f32_bin(golden_dir + "/scene_cylinder_grad.bin", exp_cyl_g) ||
      !load_f32_bin(golden_dir + "/scene_voxel_dist.bin", exp_vox_d) ||
      !load_f32_bin(golden_dir + "/scene_voxel_grad.bin", exp_vox_g) ||
      !load_f32_bin(golden_dir + "/scene_voxel_esdf_input.bin", vox_esdf_in)) {
    return false;
  }

  constexpr int kBatch = 5;
  bool all_ok = true;
  std::string err;

  // 1. Kinematics Forward + Jacobian + Spheres + CumulTransforms
  vkrobo::KinematicsOutput kin_out;
  if (!backend.compute_kinematics(q_in, kBatch, kin_out, err)) {
    std::fprintf(stderr, "[%s] compute_kinematics failed: %s\n", tag, err.c_str());
    return false;
  }
  all_ok &= check_metric(tag, "fk_tool_position", max_abs_diff(kin_out.tool_positions, exp_pos), 1.0e-5f);
  all_ok &= check_metric(tag, "fk_tool_quat_dot", max_quat_dot_err(kin_out.tool_quaternions_wxyz, exp_quat), 1.0e-5f);
  all_ok &= check_metric(tag, "fk_tool_quat_abs", max_abs_diff(kin_out.tool_quaternions_wxyz, exp_quat), 1.0e-5f);
  all_ok &= check_metric(tag, "fk_jacobian", max_abs_diff(kin_out.tool_jacobians, exp_jac), 1.0e-5f);
  all_ok &= check_metric(tag, "fk_robot_spheres", max_abs_diff(kin_out.robot_spheres, exp_sph), 1.0e-5f);

  // 1b. Kinematics Backward (VJP -> grad_q) against upstream CUDA autograd golden
  vkrobo::KinematicsBackwardOutput bwd_out;
  if (!backend.compute_kinematics_backward(kin_out.cumul_transforms, bwd_gs, bwd_gp, bwd_gq, kBatch, bwd_out, err)) {
    std::fprintf(stderr, "[%s] compute_kinematics_backward failed: %s\n", tag, err.c_str());
    return false;
  }
  all_ok &= check_metric(tag, "kin_backward_grad_q", max_abs_diff(bwd_out.grad_q, exp_grad_q), 1.0e-4f);

  // 2. Self-Collision (MAX, SUM, PER_SPHERE_MAX — all 3 against upstream CUDA golden!)
  vkrobo::SelfCollisionOutput sc_max, sc_sum, sc_psm;
  if (!backend.compute_self_collision(exp_sph, kBatch, 10.0f, vkrobo::SelfCollisionMode::kMax, sc_max, err) ||
      !backend.compute_self_collision(exp_sph, kBatch, 10.0f, vkrobo::SelfCollisionMode::kSum, sc_sum, err) ||
      !backend.compute_self_collision(exp_sph, kBatch, 10.0f, vkrobo::SelfCollisionMode::kPerSphereMax, sc_psm, err)) {
    std::fprintf(stderr, "[%s] compute_self_collision failed: %s\n", tag, err.c_str());
    return false;
  }
  all_ok &= check_metric(tag, "self_coll_max_dist", max_abs_diff(sc_max.distances, exp_sc_max_d), 1.0e-4f);
  all_ok &= check_metric(tag, "self_coll_max_grad", max_abs_diff(sc_max.sphere_gradients, exp_sc_max_g), 1.0e-4f);
  all_ok &= check_metric(tag, "self_coll_sum_dist", max_abs_diff(sc_sum.distances, exp_sc_sum_d), 1.0e-4f);
  all_ok &= check_metric(tag, "self_coll_sum_grad", max_abs_diff(sc_sum.sphere_gradients, exp_sc_sum_g), 1.0e-4f);
  all_ok &= check_metric(tag, "self_coll_psm_dist", max_abs_diff(sc_psm.distances, exp_sc_psm_d), 1.0e-4f);
  all_ok &= check_metric(tag, "self_coll_psm_grad", max_abs_diff(sc_psm.sphere_gradients, exp_sc_psm_g), 1.0e-4f);

  // 3. Persistent Mutable SceneRuntime (Cuboid, Capsule, Cylinder, Voxel ESDF + layer mask + sum_distance)
  constexpr float kWeight = 5.0f;
  constexpr float kEta = 0.05f;
  vkrobo::SceneCollisionOptions default_opts{};

  vkrobo::SceneRuntime cuboid_scene;
  const auto h_c0 = cuboid_scene.add_cuboid({0.35f, 0.05f, 0.45f}, {0.9238795f, 0.0f, 0.0f, 0.3826834f}, {0.36f, 0.40f, 0.24f}, 1u);
  const auto h_c1 = cuboid_scene.add_cuboid({0.15f, -0.05f, 0.65f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.18f, 0.18f, 0.30f}, 2u);
  if (!h_c0.valid || !h_c1.valid) return false;

  vkrobo::SceneCollisionOutput cub_out;
  if (!backend.compute_scene_collision(exp_sph, kBatch, cuboid_scene, kWeight, kEta, default_opts, cub_out, err)) {
    std::fprintf(stderr, "[%s] cuboid collision failed: %s\n", tag, err.c_str());
    return false;
  }
  all_ok &= check_metric(tag, "scene_cuboid_dist", max_abs_diff(cub_out.distances, exp_cub_d), 1.0e-4f);
  all_ok &= check_metric(tag, "scene_cuboid_grad", max_abs_diff(cub_out.sphere_gradients, exp_cub_g), 1.0e-4f);

  // Layer mask + sum_distance test: mask=0u must yield exact 0.0 distance & gradient
  vkrobo::SceneCollisionOptions mask_zero_opts{};
  mask_zero_opts.sum_distance = true;
  mask_zero_opts.sphere_collision_mask.assign(static_cast<std::size_t>(artifact.num_spheres), 0u);
  vkrobo::SceneCollisionOutput masked_out;
  if (!backend.compute_scene_collision(exp_sph, kBatch, cuboid_scene, kWeight, kEta, mask_zero_opts, masked_out, err)) {
    return false;
  }
  const std::vector<float> zero_b(kBatch, 0.0f);
  all_ok &= check_metric(tag, "scene_layer_mask_zero", max_abs_diff(masked_out.distances, zero_b), 0.0f);

  // Capsule
  vkrobo::SceneRuntime capsule_scene;
  capsule_scene.add_capsule(
      {0.22f, 0.0f, 0.58f}, {0.9659258f, 0.0f, 0.2588190f, 0.0f},
      {0.0f, -0.15f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.09f);
  vkrobo::SceneCollisionOutput cap_out;
  if (!backend.compute_scene_collision(exp_sph, kBatch, capsule_scene, kWeight, kEta, default_opts, cap_out, err)) {
    return false;
  }
  all_ok &= check_metric(tag, "scene_capsule_dist", max_abs_diff(cap_out.distances, exp_cap_d), 1.0e-4f);
  all_ok &= check_metric(tag, "scene_capsule_grad", max_abs_diff(cap_out.sphere_gradients, exp_cap_g), 1.0e-4f);

  // Cylinder
  vkrobo::SceneRuntime cyl_scene;
  cyl_scene.add_cylinder({0.28f, 0.08f, 0.50f}, {0.9659258f, 0.2588190f, 0.0f, 0.0f}, 0.10f, 0.40f);
  vkrobo::SceneCollisionOutput cyl_out;
  if (!backend.compute_scene_collision(exp_sph, kBatch, cyl_scene, kWeight, kEta, default_opts, cyl_out, err)) {
    return false;
  }
  all_ok &= check_metric(tag, "scene_cylinder_dist", max_abs_diff(cyl_out.distances, exp_cyl_d), 1.0e-4f);
  all_ok &= check_metric(tag, "scene_cylinder_grad", max_abs_diff(cyl_out.sphere_gradients, exp_cyl_g), 1.0e-4f);

  // Voxel ESDF
  vkrobo::SceneRuntime vox_scene;
  vox_scene.add_voxel_grid({0.20f, 0.0f, 0.55f}, {1.0f, 0.0f, 0.0f, 0.0f}, 8, 8, 8, 0.12f, vox_esdf_in);
  vkrobo::SceneCollisionOutput vox_out;
  if (!backend.compute_scene_collision(exp_sph, kBatch, vox_scene, kWeight, kEta, default_opts, vox_out, err)) {
    return false;
  }
  all_ok &= check_metric(tag, "scene_voxel_dist", max_abs_diff(vox_out.distances, exp_vox_d), 1.0e-4f);
  all_ok &= check_metric(tag, "scene_voxel_grad", max_abs_diff(vox_out.sphere_gradients, exp_vox_g), 1.0e-4f);

  // 4. Fused 4-kernel GPU-chained rollout step (FK -> SelfColl -> SceneColl(accumulate) -> KinBackward)
  if (!backend.compute_rollout_step(
          q_in, kBatch, cuboid_scene,
          10.0f, vkrobo::SelfCollisionMode::kSum,
          kWeight, kEta,
          bwd_gp, bwd_gq, {}, rollout_out, err)) {
    std::fprintf(stderr, "[%s] compute_rollout_step failed: %s\n", tag, err.c_str());
    return false;
  }

  if (backend.validation_error_count() != 0u) {
    std::fprintf(stderr, "[%s] Vulkan Validation Layer reported %u error(s)!\n",
                 tag, backend.validation_error_count());
    all_ok = false;
  } else if (backend.kind() == vkrobo::BackendKind::kVulkan) {
    std::printf("  [%s] validation_errors            count=0 -> PASS\n", tag);
  }
  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <golden_dir> <spirv_dir>\n", argv[0]);
    return 2;
  }
  const std::string golden_dir = argv[1];
  const std::string spirv_dir = argv[2];

  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(golden_dir + "/robot_artifact", artifact, err)) {
    std::fprintf(stderr, "Failed to load robot artifact: %s\n", err.c_str());
    return 1;
  }
  std::printf("Loaded vkrobo_artifact_v1: %s (links=%d, dof=%d, tools=%d, spheres=%d, sc_pairs=%d, inf_words=%d)\n",
              artifact.robot_name.c_str(), artifact.num_links, artifact.num_dof,
              artifact.num_tool_frames, artifact.num_spheres,
              artifact.num_self_collision_pairs, artifact.influence_word_count);

  vkrobo::RolloutStepOutput cpu_rollout, vk_rollout;
  auto cpu = vkrobo::create_cpu_backend(artifact);
  bool ok = run_backend_suite(*cpu, artifact, golden_dir, cpu_rollout);

#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::fprintf(stderr, "Failed to initialize Vulkan backend: %s\n", err.c_str());
    return 1;
  }
  ok &= run_backend_suite(*vk, artifact, golden_dir, vk_rollout);
  ok &= check_metric("A/B", "rollout_sc_dist_cpu_vk", max_abs_diff(cpu_rollout.self_collision_distances, vk_rollout.self_collision_distances), 1.0e-5f);
  ok &= check_metric("A/B", "rollout_scene_dist_cpu_vk", max_abs_diff(cpu_rollout.scene_collision_distances, vk_rollout.scene_collision_distances), 1.0e-5f);
  ok &= check_metric("A/B", "rollout_grad_q_cpu_vk", max_abs_diff(cpu_rollout.grad_q, vk_rollout.grad_q), 1.0e-4f);
#endif

  return ok ? 0 : 1;
}
