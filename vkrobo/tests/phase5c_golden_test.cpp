// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/pose_calibration.h"

namespace {

// Asymmetric L-shaped composite box mesh (breaks 180-deg rotational symmetry).
vkrobo::CalibrationMesh make_asymmetric_mesh() {
  vkrobo::CalibrationMesh m;
  auto add_box = [&](float cx, float cy, float cz, float sx, float sy, float sz) {
    const int base = static_cast<int>(m.vertices.size());
    const float hx = 0.5f * sx, hy = 0.5f * sy, hz = 0.5f * sz;
    const std::array<std::array<float, 3>, 8> v = {{
        {cx - hx, cy - hy, cz - hz}, {cx + hx, cy - hy, cz - hz},
        {cx + hx, cy + hy, cz - hz}, {cx - hx, cy + hy, cz - hz},
        {cx - hx, cy - hy, cz + hz}, {cx + hx, cy - hy, cz + hz},
        {cx + hx, cy + hy, cz + hz}, {cx - hx, cy + hy, cz + hz},
    }};
    for (const auto& p : v) m.vertices.push_back(p);
    const std::array<std::array<int, 3>, 12> tris = {{
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
        {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
        {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5},
    }};
    for (const auto& t : tris) m.triangles.push_back({base + t[0], base + t[1], base + t[2]});
  };
  add_box(0.0f, 0.0f, 0.0f, 0.24f, 0.14f, 0.08f);
  add_box(0.08f, 0.06f, 0.07f, 0.08f, 0.06f, 0.08f);
  return m;
}

std::array<float, 16> make_pose(float rx, float ry, float rz, float tx, float ty, float tz) {
  const float cx = std::cos(rx), sx = std::sin(rx);
  const float cy = std::cos(ry), sy = std::sin(ry);
  const float cz = std::cos(rz), sz = std::sin(rz);
  return {
      cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz, tx,
      cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx, ty,
      -sy,     cy * sx,                cx * cy,                tz,
      0.0f,    0.0f,                   0.0f,                   1.0f,
  };
}

float rot_err_rad(const std::array<float, 16>& A, const std::array<float, 16>& B) {
  float tr = 0.0f;
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 3; ++k) tr += A[r * 4 + k] * B[r * 4 + k];
  }
  const float c = std::clamp(0.5f * (tr - 1.0f), -1.0f, 1.0f);
  return std::acos(c);
}

bool run_test(const char* name, vkrobo::ComputeBackend* backend) {
  const auto mesh = make_asymmetric_mesh();
  const auto T_true = make_pose(0.25f, -0.35f, 0.45f, 0.18f, -0.12f, 0.85f);

  // Sample synthetic camera-frame observed point cloud from the true pose
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.0005f);
  std::vector<std::array<float, 3>> obs;
  obs.reserve(1200u);
  for (int i = 0; i < 1200; ++i) {
    const auto& f = mesh.triangles[static_cast<std::size_t>(i) % mesh.triangles.size()];
    float u = uni(rng), v = uni(rng);
    if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
    const auto& a = mesh.vertices[static_cast<std::size_t>(f[0])];
    const auto& b = mesh.vertices[static_cast<std::size_t>(f[1])];
    const auto& c = mesh.vertices[static_cast<std::size_t>(f[2])];
    const float bx = a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]);
    const float by = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]);
    const float bz = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
    obs.push_back({
        T_true[0] * bx + T_true[1] * by + T_true[2] * bz + T_true[3] + noise(rng),
        T_true[4] * bx + T_true[5] * by + T_true[6] * bz + T_true[7] + noise(rng),
        T_true[8] * bx + T_true[9] * by + T_true[10] * bz + T_true[11] + noise(rng),
    });
  }

  vkrobo::PoseCalibrationConfig cfg;
  cfg.coarse_mesh_points = 400;
  cfg.fine_mesh_points = 1000;
  cfg.coarse_observed_points = 600;
  cfg.fine_observed_points = 1200;
  cfg.surface_points = 800;
  cfg.coarse_iterations = 35;
  cfg.fine_iterations = 35;
  cfg.surface_iterations = 12;
  cfg.fine_distance = 0.05f;
  cfg.random_seed = 7u;

  vkrobo::PoseCalibration calib(cfg, backend);
  // Seeded test: perturbed by ~0.12 rad & ~0.04 m
  const auto T_seed = make_pose(0.35f, -0.25f, 0.55f, 0.21f, -0.15f, 0.88f);
  const auto res = calib.detect(mesh, obs, T_seed);
  const float pos_err = std::sqrt(
      std::pow(res.camera_from_base[3] - T_true[3], 2.0f) +
      std::pow(res.camera_from_base[7] - T_true[7], 2.0f) +
      std::pow(res.camera_from_base[11] - T_true[11], 2.0f));
  const float ori_err = rot_err_rad(res.camera_from_base, T_true);

  std::cout << "[" << name << "] PoseCalibration (seeded): success=" << res.success
            << " pos_err=" << pos_err << "m ori_err=" << ori_err
            << "rad surface_rms=" << res.surface_rms << "m\n";
  if (!res.success || pos_err > 0.005f || ori_err > 0.03f) {
    std::cerr << "[" << name << "] FAIL: seeded PoseCalibration did not converge (" << res.error << ")\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5c_golden_test <robot_artifact_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], artifact, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }
  if (!run_test("CPU", nullptr)) return 1;
#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!run_test("Vulkan", vk.get())) return 1;
  if (vk->validation_error_count() != 0u) {
    std::cerr << "FAIL: Vulkan validation errors = " << vk->validation_error_count() << "\n";
    return 1;
  }
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif
  std::cout << "PASS: Phase 5-C PoseCalibration Test\n";
  return 0;
}
