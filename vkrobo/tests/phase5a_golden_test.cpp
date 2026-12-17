// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/mesh_bvh.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_optimization.h"

namespace {

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::cerr << "Failed to open golden file: " << path << "\n";
    std::exit(2);
  }
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> out(static_cast<std::size_t>(bytes) / sizeof(T));
  if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
    std::cerr << "Failed to read golden file: " << path << "\n";
    std::exit(2);
  }
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e9f;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

bool run_backend_checks(
    const char* name,
    vkrobo::ComputeBackend& backend,
    const vkrobo::RobotArtifact& artifact,
    const std::string& golden_dir) {
  auto check_mesh_sdf = [&](const std::string& prefix) -> bool {
    const auto verts = read_bin<float>(golden_dir + "/" + prefix + "_verts.bin");
    const auto faces = read_bin<std::int32_t>(golden_dir + "/" + prefix + "_faces.bin");
    const auto pts = read_bin<float>(golden_dir + "/" + prefix + "_query_pts.bin");
    const auto ref_sdf = read_bin<float>(golden_dir + "/" + prefix + "_sdf.bin");
    const auto ref_grad = read_bin<float>(golden_dir + "/" + prefix + "_grad_outward.bin");
    const auto ref_closest = read_bin<float>(golden_dir + "/" + prefix + "_closest.bin");

    vkrobo::MeshBvh bvh;
    std::string err;
    if (!bvh.build(verts, faces, err)) {
      std::cerr << "[" << name << "] MeshBvh::build failed (" << prefix << "): " << err << "\n";
      return false;
    }

    vkrobo::MeshSdfBatchOutput out;
    if (!backend.compute_mesh_sdf(bvh, pts, 10.0f, out, err)) {
      std::cerr << "[" << name << "] compute_mesh_sdf failed (" << prefix << "): " << err << "\n";
      return false;
    }

    const float sdf_err = max_abs_diff(out.signed_distances, ref_sdf);
    // Check |p - closest| == |ref_sdf| on ALL points (even medial-axis ties like box center [0,0,0]),
    // and check elementwise closest/grad away from exact symmetry/medial-axis points.
    float cl_dist_err = 0.0f;
    float cl_err = 0.0f;
    float grad_err = 0.0f;
    const std::size_t skip_medial = (prefix == "box") ? 1u : 5u;
    for (std::size_t i = 0; i < ref_sdf.size(); ++i) {
      const float dx = pts[i * 3u + 0u] - out.closest_points[i * 3u + 0u];
      const float dy = pts[i * 3u + 1u] - out.closest_points[i * 3u + 1u];
      const float dz = pts[i * 3u + 2u] - out.closest_points[i * 3u + 2u];
      const float d_est = std::sqrt(dx * dx + dy * dy + dz * dz);
      cl_dist_err = std::max(cl_dist_err, std::fabs(d_est - std::fabs(ref_sdf[i])));
      if (i >= skip_medial && std::fabs(ref_sdf[i]) > 1.0e-3f) {
        for (int k = 0; k < 3; ++k) {
          cl_err = std::max(cl_err, std::fabs(out.closest_points[i * 3u + k] - ref_closest[i * 3u + k]));
          grad_err = std::max(grad_err, std::fabs(out.grad_outward[i * 3u + k] - ref_grad[i * 3u + k]));
        }
      }
    }
    std::cout << "[" << name << "] " << prefix << " MeshBvh SDF: max_sdf=" << sdf_err
              << " max_cl_dist=" << cl_dist_err
              << " max_closest=" << cl_err << " max_grad=" << grad_err << "\n";
    if (sdf_err > 1.0e-4f || cl_dist_err > 1.0e-4f || cl_err > 1.0e-4f || grad_err > 2.0e-3f) {
      std::cerr << "[" << name << "] FAIL: " << prefix << " MeshBvh SDF exceeded tolerance\n";
      return false;
    }

    // Verify unindexed STL-style duplicate vertices produce identical SDF via spatial welding
    std::vector<float> unindexed_verts;
    std::vector<std::int32_t> unindexed_faces;
    unindexed_verts.reserve(faces.size() * 3u);
    unindexed_faces.reserve(faces.size());
    for (std::size_t i = 0; i < faces.size(); ++i) {
      const std::size_t vi = static_cast<std::size_t>(faces[i]);
      unindexed_verts.push_back(verts[vi * 3u + 0u]);
      unindexed_verts.push_back(verts[vi * 3u + 1u]);
      unindexed_verts.push_back(verts[vi * 3u + 2u]);
      unindexed_faces.push_back(static_cast<std::int32_t>(i));
    }
    vkrobo::MeshBvh bvh_u;
    if (!bvh_u.build(unindexed_verts, unindexed_faces, err)) {
      std::cerr << "[" << name << "] unindexed MeshBvh::build failed: " << err << "\n";
      return false;
    }
    vkrobo::MeshSdfBatchOutput out_u;
    if (!backend.compute_mesh_sdf(bvh_u, pts, 10.0f, out_u, err)) {
      std::cerr << "[" << name << "] unindexed compute_mesh_sdf failed: " << err << "\n";
      return false;
    }
    const float weld_err = max_abs_diff(out_u.signed_distances, ref_sdf);
    if (weld_err > 1.0e-4f) {
      std::cerr << "[" << name << "] FAIL: unindexed welded SDF error=" << weld_err << "\n";
      return false;
    }
    return true;
  };

  if (!check_mesh_sdf("box")) return false;
  if (!check_mesh_sdf("torus")) return false;

  // Static & Swept Scene Mesh Collision against v0.9.0 golden
  const auto box_verts = read_bin<float>(golden_dir + "/box_verts.bin");
  const auto box_faces = read_bin<std::int32_t>(golden_dir + "/box_faces.bin");
  const auto static_sph_raw = read_bin<float>(golden_dir + "/static_spheres.bin");
  const auto ref_static_mesh_dist = read_bin<float>(golden_dir + "/static_mesh_dist.bin");
  const auto ref_static_cuboid_grad = read_bin<float>(golden_dir + "/static_cuboid_grad.bin");
  const auto swept_sph_raw = read_bin<float>(golden_dir + "/swept_spheres.bin");
  const auto ref_swept_mesh_dist = read_bin<float>(golden_dir + "/swept_mesh_dist.bin");
  const auto ref_swept_cuboid_grad = read_bin<float>(golden_dir + "/swept_cuboid_grad.bin");

  // Pad spheres to artifact.num_spheres (65) with disabled spheres (r = -100)
  const int S = 65;
  const std::array<float, 3> pose_pos{0.15f, -0.08f, 0.25f};
  const std::array<float, 4> pose_quat{0.9238795f, 0.0f, 0.0f, 0.3826834f};
  const float eta = 0.015f;
  const float weight = 2.0f;

  vkrobo::SceneRuntime scene;
  const auto handle = scene.add_mesh(pose_pos, pose_quat, box_verts, box_faces, 1u);
  if (!handle.valid) {
    std::cerr << "[" << name << "] SceneRuntime::add_mesh failed\n";
    return false;
  }

  // Static check: B = 2, active spheres = 8
  std::vector<float> static_spheres(static_cast<std::size_t>(2 * S * 4), 0.0f);
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < S; ++s) {
      if (s < 8) {
        for (int k = 0; k < 4; ++k) {
          static_spheres[(b * S + s) * 4 + k] = static_sph_raw[(b * 8 + s) * 4 + k];
        }
      } else {
        static_spheres[(b * S + s) * 4 + 3] = -100.0f;
      }
    }
  }
  vkrobo::SceneCollisionOptions sc_opts;
  sc_opts.sum_distance = false;
  sc_opts.accumulate = false;
  vkrobo::SceneCollisionOutput sc_out;
  std::string err;
  if (!backend.compute_scene_collision(static_spheres, 2, scene, weight, eta, sc_opts, sc_out, err)) {
    std::cerr << "[" << name << "] compute_scene_collision failed: " << err << "\n";
    return false;
  }

  float max_st_dist = 0.0f;
  float max_st_grad = 0.0f;
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < 8; ++s) {
      const float d = std::fabs(sc_out.distances[b * S + s] - ref_static_mesh_dist[b * 8 + s]);
      if (d > max_st_dist) max_st_dist = d;
      if (b == 0 && s == 0) {
        // Sphere (0, 0) lies at the exact box center (medial axis: +z and -z faces are equidistant).
        // Verify componentwise |g_k| matches |r_k| while allowing +/-z tie-breaking across x86/ARM64 FMA.
        for (int k = 0; k < 3; ++k) {
          const float gv = std::fabs(sc_out.sphere_gradients[(b * S + s) * 4 + k]);
          const float rv = std::fabs(ref_static_cuboid_grad[(b * 8 + s) * 4 + k]);
          max_st_grad = std::max(max_st_grad, std::fabs(gv - rv));
        }
      } else {
        for (int k = 0; k < 3; ++k) {
          const float g = std::fabs(
              sc_out.sphere_gradients[(b * S + s) * 4 + k] -
              ref_static_cuboid_grad[(b * 8 + s) * 4 + k]);
          if (g > max_st_grad) max_st_grad = g;
        }
      }
    }
  }
  std::cout << "[" << name << "] Static Mesh Scene: max_dist_vs_v090=" << max_st_dist
            << " max_grad_vs_cuboid=" << max_st_grad << "\n";
  if (max_st_dist > 1.0e-4f || max_st_grad > 2.0e-3f) {
    std::cerr << "[" << name << "] FAIL: Static Mesh Scene exceeded tolerance\n";
    return false;
  }

  // Swept check: B = 1, H = 5, active spheres = 2, enable_speed_metric = true
  std::vector<float> swept_spheres(static_cast<std::size_t>(5 * S * 4), 0.0f);
  for (int h = 0; h < 5; ++h) {
    for (int s = 0; s < S; ++s) {
      if (s < 2) {
        for (int k = 0; k < 4; ++k) {
          swept_spheres[(h * S + s) * 4 + k] = swept_sph_raw[(h * 2 + s) * 4 + k];
        }
      } else {
        swept_spheres[(h * S + s) * 4 + 3] = -100.0f;
      }
    }
  }
  vkrobo::SweptSceneCollisionOptions sw_opts;
  sw_opts.sum_distance = false;
  sw_opts.accumulate = false;
  sw_opts.enable_speed_metric = true;
  sw_opts.speed_dt = {0.1f};
  vkrobo::SceneCollisionOutput sw_out;
  if (!backend.compute_scene_collision_swept(swept_spheres, 1, 5, scene, weight, eta, sw_opts, sw_out, err)) {
    std::cerr << "[" << name << "] compute_scene_collision_swept failed: " << err << "\n";
    return false;
  }
  float max_sw_dist = 0.0f;
  float max_sw_grad = 0.0f;
  for (int h = 0; h < 5; ++h) {
    for (int s = 0; s < 2; ++s) {
      const float d = std::fabs(sw_out.distances[h * S + s] - ref_swept_mesh_dist[h * 2 + s]);
      if (d > max_sw_dist) max_sw_dist = d;
      if (h == 2) {
        // At h == 2 both spheres pass through the exact box center [0.15, -0.08, 0.25] (medial axis).
        // Verify componentwise |g_k| matches |r_k| while allowing +/-z tie-breaking across x86/ARM64 FMA.
        for (int k = 0; k < 3; ++k) {
          const float gv = std::fabs(sw_out.sphere_gradients[(h * S + s) * 4 + k]);
          const float rv = std::fabs(ref_swept_cuboid_grad[(h * 2 + s) * 4 + k]);
          max_sw_grad = std::max(max_sw_grad, std::fabs(gv - rv));
        }
      } else {
        for (int k = 0; k < 3; ++k) {
          const float g = std::fabs(
              sw_out.sphere_gradients[(h * S + s) * 4 + k] -
              ref_swept_cuboid_grad[(h * 2 + s) * 4 + k]);
          if (g > max_sw_grad) max_sw_grad = g;
        }
      }
    }
  }
  std::cout << "[" << name << "] Swept Mesh Scene: max_dist_vs_v090=" << max_sw_dist
            << " max_grad_vs_cuboid=" << max_sw_grad << "\n";
  if (max_sw_dist > 5.0e-4f || max_sw_grad > 5.0e-3f) {
    std::cerr << "[" << name << "] FAIL: Swept Mesh Scene exceeded tolerance\n";
    return false;
  }

  // Dynamic mutation checks: update_pose, set_enabled, set_layers
  if (!scene.update_pose(handle, {10.0f, 10.0f, 10.0f}, {1.0f, 0.0f, 0.0f, 0.0f})) return false;
  if (!backend.compute_scene_collision(static_spheres, 2, scene, weight, eta, sc_opts, sc_out, err)) return false;
  for (float v : sc_out.distances) {
    if (v > 1.0e-6f) {
      std::cerr << "[" << name << "] FAIL: moved mesh still collided (" << v << ")\n";
      return false;
    }
  }
  if (!scene.update_pose(handle, pose_pos, pose_quat)) return false;
  if (!scene.set_enabled(handle, false)) return false;
  if (!backend.compute_scene_collision(static_spheres, 2, scene, weight, eta, sc_opts, sc_out, err)) return false;
  for (float v : sc_out.distances) {
    if (v > 1.0e-6f) {
      std::cerr << "[" << name << "] FAIL: disabled mesh still collided\n";
      return false;
    }
  }
  if (!scene.set_enabled(handle, true)) return false;
  if (!scene.set_layers(handle, 0u)) return false;
  if (!backend.compute_scene_collision(static_spheres, 2, scene, weight, eta, sc_opts, sc_out, err)) return false;
  for (float v : sc_out.distances) {
    if (v > 1.0e-6f) {
      std::cerr << "[" << name << "] FAIL: layer-masked mesh still collided\n";
      return false;
    }
  }

  // Regression check: TrajectoryOptimization::validate must detect mesh-only scene collisions.
  if (!scene.set_layers(handle, 0xFFFFFFFFu)) return false;
  const int D = artifact.num_dof;
  const std::vector<float> q_home = artifact.default_joint_position.size() == static_cast<std::size_t>(D)
      ? artifact.default_joint_position
      : std::vector<float>(static_cast<std::size_t>(D), 0.0f);
  vkrobo::KinematicsOutput fk_home;
  if (!backend.compute_kinematics(q_home, 1, fk_home, err)) return false;
  const std::array<float, 3> sphere0_pos = {
      fk_home.robot_spheres[0], fk_home.robot_spheres[1], fk_home.robot_spheres[2]};
  if (!scene.update_pose(handle, sphere0_pos, {1.0f, 0.0f, 0.0f, 0.0f})) return false;
  vkrobo::RobotArtifact val_art = artifact;
  val_art.has_dynamics = true;
  if (val_art.joint_velocity_bounds.size() != static_cast<std::size_t>(2 * D)) {
    val_art.joint_velocity_bounds.assign(static_cast<std::size_t>(2 * D), 2.0f);
    for (int j = 0; j < D; ++j) val_art.joint_velocity_bounds[static_cast<std::size_t>(j)] = -2.0f;
  }
  if (val_art.joint_acceleration_bounds.size() != static_cast<std::size_t>(2 * D)) {
    val_art.joint_acceleration_bounds.assign(static_cast<std::size_t>(2 * D), 10.0f);
    for (int j = 0; j < D; ++j) val_art.joint_acceleration_bounds[static_cast<std::size_t>(j)] = -10.0f;
  }
  if (val_art.joint_jerk_bounds.size() != static_cast<std::size_t>(2 * D)) {
    val_art.joint_jerk_bounds.assign(static_cast<std::size_t>(2 * D), 500.0f);
    for (int j = 0; j < D; ++j) val_art.joint_jerk_bounds[static_cast<std::size_t>(j)] = -500.0f;
  }
  if (val_art.joint_effort_bounds.size() != static_cast<std::size_t>(2 * D)) {
    val_art.joint_effort_bounds.assign(static_cast<std::size_t>(2 * D), 100.0f);
    for (int j = 0; j < D; ++j) val_art.joint_effort_bounds[static_cast<std::size_t>(j)] = -100.0f;
  }
  vkrobo::TrajectoryOptimizationConfig to_cfg;
  to_cfg.num_seeds = 1;
  to_cfg.check_self_collision = false;
  vkrobo::TrajectoryOptimizer traj_opt(val_art, backend, to_cfg, &scene);
  const std::vector<float> zero_dof(static_cast<std::size_t>(D), 0.0f);
  vkrobo::TrajectoryValidationRequest val_req;
  val_req.position = q_home.data();
  val_req.velocity = zero_dof.data();
  val_req.acceleration = zero_dof.data();
  val_req.jerk = zero_dof.data();
  val_req.num_samples = 1;
  std::vector<std::int32_t> val_flags;
  if (!traj_opt.validate(val_req, val_flags, err)) {
    std::cerr << "[" << name << "] FAIL: TrajectoryOptimizer::validate failed: " << err << "\n";
    return false;
  }
  if (val_flags.size() != 1u || val_flags[0] == 0) {
    std::cerr << "[" << name << "] FAIL: TrajectoryOptimizer::validate missed mesh-only collision\n";
    return false;
  }

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: phase5a_golden_test <robot_artifact_dir> <golden_dir> <spirv_dir>\n";
    return 2;
  }
  const std::string artifact_dir = argv[1];
  const std::string golden_dir = argv[2];
  const std::string spirv_dir = argv[3];

  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(artifact_dir, artifact, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(artifact);
  if (!run_backend_checks("CPU", *cpu, artifact, golden_dir)) {
    return 1;
  }

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!run_backend_checks("Vulkan", *vk, artifact, golden_dir)) {
    return 1;
  }
  if (vk->validation_error_count() != 0u) {
    std::cerr << "FAIL: Vulkan validation errors = " << vk->validation_error_count() << "\n";
    return 1;
  }
  std::cout << "[Vulkan] validation_error_count = 0 (device: " << vk->device_name() << ")\n";
#endif

  std::cout << "PASS: Phase 5-A Mesh BVH Golden Test (CPU + Vulkan)\n";
  return 0;
}
