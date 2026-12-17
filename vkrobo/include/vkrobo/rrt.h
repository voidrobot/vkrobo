// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/attachment.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_types.h"

namespace vkrobo {

// Matches upstream rrt.h:24-33 + RrtManifest / BiRRTConfig parameters.
struct RrtConfig {
  std::int32_t max_iterations = 32;
  std::int32_t max_plans = 32;
  bool check_self_collision = true;
  bool check_effort_limits = false;
  float collision_activation_distance = 0.0f;

  // RrtManifest / BiRRTConfig tunable parameters (defaults match cuRobo v0.9.0).
  std::int32_t samples_per_iteration = 24;
  std::int32_t max_nodes_per_tree = 1024;
  std::int32_t max_path_nodes = 1024;
  std::int32_t fixed_steer_steps = 64;
  std::int32_t direct_steer_steps = 256;
  std::int32_t shortcut_path_capacity = 16;
  std::int32_t shortcut_state_capacity = 2048;
  std::int32_t sample_buffer_size = 4096;
  float cspace_resolution = 0.02f;
  // If <= 0, auto-derived as (fixed_steer_steps - 2) * cspace_resolution.
  float max_extension_distance = 0.0f;
  float similarity_threshold = 1.0e-4f;
  // Optional per-DOF distance weight [num_dof]; empty uses all 1.0f.
  std::vector<float> distance_weight;
};

// Matches upstream rrt.h:36-43
struct RrtInfo {
  std::int32_t num_dof = 0;
  std::int32_t samples_per_iteration = 24;
  std::int32_t max_iterations = 32;
  std::int32_t max_nodes_per_tree = 1024;
  std::int32_t max_path_nodes = 1024;
  std::int32_t max_plans = 32;
};

// Matches upstream rrt.h:56-66
struct RrtRequest {
  const float* start_position = nullptr;   // [num_plans, num_dof]
  const float* goal_position = nullptr;    // [num_plans, num_dof]
  float* path = nullptr;                   // [num_plans, max_path_nodes, num_dof]
  std::int32_t* path_count = nullptr;      // [num_plans]
  std::uint8_t* success = nullptr;         // [num_plans]
  std::int32_t* iterations = nullptr;      // [num_plans]
  std::int32_t num_plans = 1;
  const std::uint8_t* plan_valid = nullptr;  // optional [num_plans]
};

// Bounded bidirectional RRT with deterministic Halton sampling, batched ComputeBackend
// collision/RNEA evaluation, and Visibility-DAG path shortcutting.
class RrtPlanner final {
 public:
  RrtPlanner(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const RrtConfig& config = {},
      const SceneRuntime* scene = nullptr);

  RrtPlanner(
      std::shared_ptr<SharedRobotModel> shared_model,
      ComputeBackend& backend,
      const RrtConfig& config = {},
      const SceneRuntime* scene = nullptr);

  RrtInfo info() const noexcept { return info_; }
  const RrtConfig& config() const noexcept { return config_; }
  std::shared_ptr<SharedRobotModel> shared_model() const noexcept { return model_; }

  void reset_seed() noexcept;

  std::int32_t attachment_sphere_capacity(const std::string& link_name) const;
  void attach_object(const SphereAttachment& attachment);
  void detach_object(const std::string& link_name = "attached_object");
  void set_link_collision_mask(const std::string& link_name, std::uint32_t layers);
  void set_link_collision_enabled(const std::string& link_name, bool enabled);
  void update_link_inertial(const LinkInertialUpdate& update);
  void update_links_inertial(const LinkInertialUpdates& updates);

  bool plan(const RrtRequest& request, std::string& error_out) const;

 private:
  void init_sampler_and_validate();
  bool evaluate_states(
      const std::vector<float>& positions,
      std::int32_t count,
      std::vector<std::uint8_t>& feasible_out,
      std::string& error_out) const;

  std::shared_ptr<SharedRobotModel> model_;
  ComputeBackend& backend_;
  RrtConfig config_;
  const SceneRuntime* scene_ = nullptr;
  RrtInfo info_{};

  std::vector<float> distance_weight_;  // [num_dof], default 1.0f
  std::vector<float> halton_samples_;   // [storage_rows * num_dof]
  std::int32_t sample_buffer_size_ = 4096;
  std::int32_t storage_rows_ = 8192;
  float max_extension_distance_ = 1.24f;
  mutable std::int32_t sample_cursor_ = 0;
  mutable std::int32_t large_sample_cursor_ = 0;
};

}  // namespace vkrobo
