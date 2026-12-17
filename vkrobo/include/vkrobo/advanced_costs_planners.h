// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/scene.h"

namespace vkrobo {

class ComputeBackend;

// --- 1. ToolPoseCriteria (tool_pose_criteria.py parity) ---
enum class PoseErrorFrame : std::int32_t {
  kWorld = 0,
  kGoal = 1,
};

struct ToolPoseCriteria {
  PoseErrorFrame error_frame = PoseErrorFrame::kWorld;
  std::array<float, 9> position_projector = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<float, 9> rotation_projector = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<float, 3> position_axis_scale = {1.0f, 1.0f, 1.0f};
  std::array<float, 3> rotation_axis_scale = {1.0f, 1.0f, 1.0f};
  float pos_tolerance = 0.0f;
  float ori_tolerance = 0.0f;
  float pos_weight = 1.0f;
  float ori_weight = 1.0f;

  // Helper: I - u u^T projector orthogonal to nonzero direction (e.g., {0,0,1} for free yaw).
  static std::array<float, 9> orthogonal_to_direction(const std::array<float, 3>& dir);
  bool validate(std::string& error_out) const;
};

struct ToolPoseCriteriaResult {
  float total_cost = 0.0f;
  float pos_distance = 0.0f;
  float ori_distance = 0.0f;
  std::array<float, 3> grad_pos = {0, 0, 0};      // d(cost)/d(cur_pos) in world frame
  std::array<float, 3> grad_ang = {0, 0, 0};      // d(cost)/d(theta_world) angular tangent
};

ToolPoseCriteriaResult evaluate_tool_pose_criteria(
    const std::array<float, 3>& cur_pos,
    const std::array<float, 4>& cur_quat_wxyz,
    const std::array<float, 3>& goal_pos,
    const std::array<float, 4>& goal_quat_wxyz,
    const ToolPoseCriteria& criteria);

// --- 2. ToolRelativeTransformCost (cost_tool_relative_transform.py parity) ---
struct ToolRelativeTransformResult {
  float total_cost = 0.0f;
  float pos_distance = 0.0f;
  float ori_distance = 0.0f;
  std::array<float, 3> grad_tool_pos = {0, 0, 0};
  std::array<float, 3> grad_tool_ang = {0, 0, 0};
  std::array<float, 3> grad_ref_pos = {0, 0, 0};
  std::array<float, 3> grad_ref_ang = {0, 0, 0};
};

ToolRelativeTransformResult evaluate_tool_relative_transform_cost(
    const std::array<float, 3>& ref_pos,
    const std::array<float, 4>& ref_quat_wxyz,
    const std::array<float, 3>& tool_pos,
    const std::array<float, 4>& tool_quat_wxyz,
    const std::array<float, 3>& target_rel_pos,
    const std::array<float, 4>& target_rel_quat_wxyz,
    const ToolPoseCriteria& criteria);

// --- 3. ToolVelocityLimitCost (cost_tool_velocity_limit.py parity) ---
struct ToolVelocityLimitCriteria {
  std::array<float, 9> linear_projector = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<float, 9> angular_projector = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<float, 3> linear_axis_scale = {1.0f, 1.0f, 1.0f};
  std::array<float, 3> angular_axis_scale = {1.0f, 1.0f, 1.0f};
  float max_linear_speed = 1.0f;
  float max_angular_speed = 1.0f;
  float linear_weight = 1.0f;
  float angular_weight = 1.0f;
};

struct ToolVelocityLimitResult {
  float linear_cost = 0.0f;
  float angular_cost = 0.0f;
  float linear_violation = 0.0f;
  float angular_violation = 0.0f;
  std::vector<float> grad_qd;  // [num_dof]
};

// tool_jacobian: row-major [6 * num_dof] (rows 0..2 linear, 3..5 angular).
ToolVelocityLimitResult evaluate_tool_velocity_limit_cost(
    const std::vector<float>& qd,
    const std::vector<float>& tool_jacobian,
    std::int32_t num_dof,
    const ToolVelocityLimitCriteria& criteria);

// --- 4. CostSupportPolygon (cost_support_polygon.py parity) ---
struct SupportPolygonConfig {
  float padding = 0.0f;             // Inward shrink margin [m]
  float inside_cost_weight = 0.0f;  // > 0 adds linear margin cost inside hull
  float margin_target = 0.1f;       // Matches cost_support_polygon.py:95
  float weight = 1.0f;
};

struct SupportPolygonResult {
  float signed_distance = 0.0f;  // negative inside, positive outside
  float cost = 0.0f;
  std::array<float, 2> grad_com_xy = {0.0f, 0.0f};
};

class SupportPolygon2D {
 public:
  // Build CCW 2D convex hull from foot contact points [(x, y), ...].
  bool build_convex_hull(const std::vector<std::array<float, 2>>& points_xy, float padding = 0.0f);
  const std::vector<std::array<float, 2>>& hull() const noexcept { return hull_; }

  SupportPolygonResult evaluate(
      const std::array<float, 2>& com_xy,
      const SupportPolygonConfig& cfg = {}) const noexcept;

 private:
  std::vector<std::array<float, 2>> hull_;
};

// --- 5. PRMGraphPlanner (graph_planner_prm.py parity) ---
struct PrmConfig {
  std::int32_t num_roadmap_nodes = 150;
  std::int32_t k_neighbors = 10;
  float max_edge_length = 2.0f;
  float edge_check_step = 0.1f;
  float collision_eta = 0.01f;
  float collision_tolerance = 1.0e-5f;
  std::int32_t max_sampling_attempt_multiplier = 6;
  std::int32_t query_neighbor_multiplier = 2;
  std::uint32_t seed = 2026u;
};

struct PrmPlanResult {
  std::vector<std::vector<float>> waypoints;
  float path_length = 0.0f;
  bool success = false;
  std::string error;
};

class PrmGraphPlanner {
 public:
  PrmGraphPlanner(const RobotArtifact& artifact, ComputeBackend& backend, PrmConfig config = {});

  // Build reusable collision-free roadmap in C-space for the given SceneRuntime.
  bool build_roadmap(const SceneRuntime& scene, std::string& error_out);
  std::size_t node_count() const noexcept { return nodes_.size(); }

  // Multi-query planning on the prebuilt roadmap (connects start/goal -> Dijkstra -> shortcut pruning).
  PrmPlanResult query(
      const std::vector<float>& q_start,
      const std::vector<float>& q_goal,
      const SceneRuntime& scene) const;

 private:
  bool is_state_valid(const std::vector<float>& q, const SceneRuntime& scene) const;
  bool is_edge_valid(const std::vector<float>& qa, const std::vector<float>& qb, const SceneRuntime& scene) const;

  RobotArtifact artifact_;
  ComputeBackend& backend_;
  PrmConfig cfg_;
  std::vector<std::vector<float>> nodes_;
  std::vector<std::vector<std::pair<int, float>>> adj_;
};

// --- 6. RRTSampleProjector (rrt_projection_sample.py parity) ---
struct RrtProjectorConfig {
  std::int32_t max_iterations = 25;
  float damping = 1.0e-2f;
  float tolerance = 1.0e-3f;
  float max_step = 0.3f;
};

class RrtSampleProjector {
 public:
  RrtSampleProjector(const RobotArtifact& artifact, ComputeBackend& backend, RrtProjectorConfig config = {});

  // Project batch of C-space samples [B * num_dof] onto the pose constraint manifold.
  bool project_samples(
      std::vector<float>& q_batch,
      std::int32_t batch_size,
      const std::array<float, 3>& goal_pos,
      const std::array<float, 4>& goal_quat_wxyz,
      const ToolPoseCriteria& criteria,
      std::vector<bool>& converged_out,
      std::string& error_out) const;

 private:
  RobotArtifact artifact_;
  ComputeBackend& backend_;
  RrtProjectorConfig cfg_;
};

}  // namespace vkrobo
