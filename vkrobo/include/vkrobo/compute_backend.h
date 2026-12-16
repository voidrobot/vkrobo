// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/scene.h"

namespace vkrobo {

enum class BackendKind : std::uint32_t {
  kCpu = 0u,
  kVulkan = 1u,
};

// Matches self_collision_kernel.cuh:17-19
enum class SelfCollisionMode : std::uint32_t {
  kMax = 0u,
  kSum = 1u,
  kPerSphereMax = 2u,
};

struct KinematicsOutput {
  std::vector<float> tool_positions;         // [B * num_tool_frames * 3]
  std::vector<float> tool_quaternions_wxyz;  // [B * num_tool_frames * 4]
  std::vector<float> tool_jacobians;         // [B * num_tool_frames * 6 * num_dof]
  std::vector<float> robot_spheres;          // [B * num_spheres * 4]
};

struct SelfCollisionOutput {
  std::vector<float> distances;         // [B]
  std::vector<float> sphere_gradients;  // [B * num_spheres * 4]
};

struct SceneCollisionOutput {
  std::vector<float> distances;         // [B * num_spheres]
  std::vector<float> sphere_gradients;  // [B * num_spheres * 4]
};

class ComputeBackend {
 public:
  virtual ~ComputeBackend() = default;

  virtual BackendKind kind() const noexcept = 0;
  virtual std::string device_name() const = 0;
  virtual std::uint32_t validation_error_count() const noexcept { return 0u; }

  virtual bool compute_kinematics(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      KinematicsOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_self_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      float weight,
      SelfCollisionMode mode,
      SelfCollisionOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_scene_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      const SceneData& scene,
      float weight,
      float activation_distance,
      SceneCollisionOutput& out,
      std::string& error_out) = 0;
};

std::unique_ptr<ComputeBackend> create_cpu_backend(const RobotArtifact& artifact);

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact& artifact,
    const std::string& spirv_dir,
    bool enable_validation,
    std::string& error_out);

}  // namespace vkrobo
