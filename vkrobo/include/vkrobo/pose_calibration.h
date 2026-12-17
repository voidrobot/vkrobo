// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vkrobo {

class ComputeBackend;

// Matches reference/curobo/cpp_runtime/robot/include/curobo_robot_runtime/pose_calibration.h:14-32
struct PoseCalibrationConfig {
  int rotation_samples = 32;
  int coarse_mesh_points = 500;
  int fine_mesh_points = 2000;
  int coarse_observed_points = 2000;
  int fine_observed_points = 10000;
  int coarse_iterations = 50;
  int fine_iterations = 50;
  float coarse_distance = 0.5f;
  float fine_distance = 0.01f;
  float icp_huber_delta = 0.02f;
  bool refine_surface = true;
  int surface_points = 5000;
  int surface_iterations = 10;
  float surface_distance = 0.2f;
  float surface_huber_delta = 0.1f;
  float minimum_valid_ratio = 0.1f;
  unsigned int random_seed = 0u;

  // Solver damping & convergence tolerances.
  float icp_damping = 1.0e-4f;
  float icp_step_tolerance = 1.0e-5f;
  float surface_lambda_initial = 1.0e-3f;
  float surface_lambda_factor = 10.0f;
  float surface_lambda_min = 1.0e-7f;
  float surface_lambda_max = 1.0e7f;
};

struct CalibrationMesh {
  std::vector<std::array<float, 3>> vertices;
  std::vector<std::array<int, 3>> triangles;
};

struct PoseCalibrationResult {
  // Row-major T_camera_base: p_camera = R * p_base + t.
  std::array<float, 16> camera_from_base = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
  };
  bool success = false;
  std::string error;
  float icp_mean_distance = 0.0f;
  float surface_rms = 0.0f;
  float valid_ratio = 0.0f;
  int fine_iterations = 0;
  int surface_iterations = 0;
  int best_hypothesis = -1;
};

// Coarse-to-fine Point-to-Plane ICP + Unsigned Mesh-SDF LM 6D Pose Calibration.
// Replaces Warp/CUDA PoseCalibration using Phase 5-A MeshBvh (CPU or Vulkan ComputeBackend).
class PoseCalibration {
 public:
  explicit PoseCalibration(PoseCalibrationConfig config = {}, ComputeBackend* backend = nullptr);

  PoseCalibrationResult detect(
      const CalibrationMesh& mesh,
      const std::vector<std::array<float, 3>>& observed_points,
      const std::optional<std::array<float, 16>>& camera_from_base_seed = std::nullopt) const;

 private:
  PoseCalibrationConfig config_;
  ComputeBackend* backend_ = nullptr;
};

}  // namespace vkrobo
