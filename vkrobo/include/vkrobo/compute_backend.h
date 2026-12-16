// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/inverse_kinematics.h"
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
  std::vector<float> cumul_transforms;       // [B * num_links * 12] row-major 3x4
};

struct KinematicsBackwardOutput {
  std::vector<float> grad_q;  // [B * num_dof]
};

struct SelfCollisionOutput {
  std::vector<float> distances;         // [B]
  std::vector<float> sphere_gradients;  // [B * num_spheres * 4]
};

struct SceneCollisionOptions {
  bool sum_distance = false;  // true -> [B] state-summed distances; false -> [B * num_spheres]
  bool accumulate = false;    // true -> add into existing out.distances / out.sphere_gradients
  // Per-sphere bitmask [num_spheres]. Empty means all spheres use 0xFFFFFFFFu.
  std::vector<std::uint32_t> sphere_collision_mask;
};

struct SceneCollisionOutput {
  std::vector<float> distances;         // [B] if sum_distance else [B * num_spheres]
  std::vector<float> sphere_gradients;  // [B * num_spheres * 4]
};

// Fused GPU-chained rollout evaluation (FK -> SelfColl -> SceneColl(accumulate) -> KinBackward)
// executed in a single command buffer submission on Vulkan with persistent pooled buffers.
struct RolloutStepOutput {
  KinematicsOutput kinematics;
  std::vector<float> self_collision_distances;   // [B]
  std::vector<float> scene_collision_distances;  // [B]
  std::vector<float> grad_q;                     // [B * num_dof]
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

  virtual bool compute_kinematics_backward(
      const std::vector<float>& cumul_transforms,
      const std::vector<float>& grad_spheres,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      std::int32_t batch_size,
      KinematicsBackwardOutput& out,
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
      const SceneRuntime& scene,
      float weight,
      float activation_distance,
      const SceneCollisionOptions& options,
      SceneCollisionOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_rollout_step(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const SceneRuntime& scene,
      float self_coll_weight,
      SelfCollisionMode self_coll_mode,
      float scene_weight,
      float scene_eta,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      const std::vector<std::uint32_t>& sphere_collision_mask,
      RolloutStepOutput& out,
      std::string& error_out) = 0;

  // --- Phase 2: Pose Cost, Bound Cost, Line Search, L-BFGS & Chained IK Loop ---

  virtual bool compute_pose_cost(
      const std::vector<float>& tool_positions,
      const std::vector<float>& tool_quaternions_wxyz,
      const std::vector<float>& tool_jacobians,
      const std::vector<float>& goal_positions,
      const std::vector<float>& goal_quaternions_wxyz,
      std::int32_t num_problems,
      const PoseCostParams& params,
      PoseCostOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_bound_cost(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const BoundCostParams& params,
      BoundCostOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_line_search_step(
      const std::vector<float>& search_cost,
      const std::vector<float>& search_action,
      const std::vector<float>& search_gradient,
      const std::vector<float>& step_direction,
      std::int32_t batch_size,
      std::int32_t opt_dim,
      const LineSearchParams& params,
      LineSearchState& state,
      std::string& error_out) = 0;

  virtual bool compute_lbfgs_step(
      const std::vector<float>& q,
      const std::vector<float>& grad_q,
      const std::vector<std::uint32_t>& curvature_update_allowed,
      const std::vector<std::int32_t>& line_search_status,
      const std::vector<float>& beta,
      std::int32_t batch_size,
      std::int32_t opt_dim,
      const LbfgsParams& params,
      LbfgsState& state,
      std::string& error_out) = 0;

  virtual bool solve_ik_lbfgs_loop(
      const std::vector<float>& seed_q,
      const std::vector<float>& goal_positions,
      const std::vector<float>& goal_quaternions_wxyz,
      std::int32_t batch_size,
      std::int32_t num_seeds,
      std::int32_t num_goalset,
      bool track_orientation,
      const SceneRuntime* scene,
      const std::vector<std::uint32_t>& sphere_collision_mask,
      const InverseKinematicsConfig& config,
      IkLbfgsLoopOutput& out,
      std::string& error_out) = 0;
};

std::unique_ptr<ComputeBackend> create_cpu_backend(const RobotArtifact& artifact);

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact& artifact,
    const std::string& spirv_dir,
    bool enable_validation,
    std::string& error_out);

}  // namespace vkrobo
