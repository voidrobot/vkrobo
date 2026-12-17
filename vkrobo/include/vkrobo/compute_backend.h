// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_types.h"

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

struct SweptSceneCollisionOptions {
  bool sum_distance = true;         // true -> [B * H] state-summed; false -> [B * H * num_spheres]
  bool accumulate = false;          // true -> add into existing out.distances / out.sphere_gradients
  bool enable_speed_metric = false; // true -> apply cuRobo wp_sweep_collision_kernel speed/curvature metric
  std::vector<std::uint32_t> sphere_collision_mask;
  std::vector<float> speed_dt;      // [B], required when enable_speed_metric == true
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

  virtual bool compute_scene_collision_swept(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      std::int32_t horizon,
      const SceneRuntime& scene,
      float weight,
      float activation_distance,
      const SweptSceneCollisionOptions& options,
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

  // --- Phase 3-A: B-Spline, C-Space State Cost, RNEA Dynamics, Cost Reduction ---

  virtual bool compute_bspline_forward(
      const std::vector<float>& u_knots,
      const std::vector<float>& start_pos,
      const std::vector<float>& start_vel,
      const std::vector<float>& start_acc,
      const std::vector<float>& start_jerk,
      const std::vector<float>& goal_pos,
      const std::vector<float>& goal_vel,
      const std::vector<float>& goal_acc,
      const std::vector<float>& goal_jerk,
      const std::vector<std::int32_t>& start_idx,
      const std::vector<std::int32_t>& goal_idx,
      const std::vector<float>& traj_dt,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const BSplineForwardParams& params,
      BSplineForwardOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_bspline_backward(
      const std::vector<float>& grad_pos,
      const std::vector<float>& grad_vel,
      const std::vector<float>& grad_acc,
      const std::vector<float>& grad_jerk,
      const std::vector<float>& coll_joint_grad,
      const std::vector<float>& effort_grad_pos,
      const std::vector<float>& effort_grad_vel,
      const std::vector<float>& effort_grad_acc,
      const std::vector<float>& traj_dt,
      const std::vector<std::int32_t>& dt_idx,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const BSplineBackwardParams& params,
      BSplineBackwardOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_bspline_time_scaled_dt(
      const std::vector<float>& u_knots,
      const std::vector<float>& start_pos,
      const std::vector<float>& start_vel,
      const std::vector<float>& start_acc,
      const std::vector<float>& start_jerk,
      const std::vector<float>& goal_pos,
      const std::vector<float>& goal_vel,
      const std::vector<float>& goal_acc,
      const std::vector<float>& goal_jerk,
      const std::vector<std::int32_t>& start_idx,
      const std::vector<std::int32_t>& goal_idx,
      const std::vector<float>& traj_dt,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const std::vector<float>& max_velocity,
      const std::vector<float>& max_acceleration,
      const std::vector<float>& max_jerk,
      const BSplineTimeScaledDtParams& params,
      std::vector<float>& out_dt_per_step,
      std::string& error_out) = 0;

  virtual bool compute_cspace_state_cost(
      const std::vector<float>& pos,
      const std::vector<float>& vel,
      const std::vector<float>& acc,
      const std::vector<float>& jerk,
      const std::vector<float>& effort,
      const std::vector<float>& state_dt,
      const std::vector<float>& target_joint_pos,
      const std::vector<std::int32_t>& target_idx,
      const CspaceStateCostParams& params,
      CspaceStateCostOutput& out,
      std::string& error_out) = 0;

  virtual bool compute_rnea_forward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& qdd,
      std::int32_t batch_size,
      bool save_for_backward,
      std::vector<float>* forward_cache_out,
      RneaOutput& out,
      std::string& error_out) = 0;

  virtual bool update_dynamics_inertial(
      const std::vector<float>& link_masses_com,
      const std::vector<float>& link_inertias,
      std::string& error_out) = 0;

  // In-place update of robot link-local collision spheres [num_spheres * 4] (x, y, z, r).
  // Negative radius (e.g., -100.0f) disables a sphere in collision checks.
  virtual bool update_link_spheres(
      const std::vector<float>& link_spheres,
      std::string& error_out) = 0;

  virtual bool compute_trajopt_cost_reduce(
      const std::vector<float>& cspace_cost,
      const std::vector<float>& world_coll_cost,
      const std::vector<float>& self_coll_cost,
      const std::vector<float>& pose_pos_cost,
      const std::vector<float>& pose_rot_cost,
      std::int32_t batch_size,
      std::int32_t horizon,
      std::int32_t num_tool_frames,
      bool use_pose,
      std::vector<float>& out_total_cost,
      std::string& error_out) = 0;

  // --- Phase 5-A: Batched 3D Triangle Mesh BVH SDF Query ---
  virtual bool compute_mesh_sdf(
      const MeshBvh& bvh,
      const std::vector<float>& query_points_xyz,
      float max_distance,
      MeshSdfBatchOutput& out,
      std::string& error_out) = 0;

  // --- Phase 5-B: Exact PBA3D Euclidean Distance Transform & Fused FilterDepth ---
  // occupancy: C-order [nx * ny * nz] (non-zero = occupied site). nx, ny, nz in [1, 1023].
  // out_nearest_flat: C-order [nx * ny * nz] flat index (x*ny*nz + y*nz + z) of nearest site, or -1 if empty.
  // out_dist: C-order [nx * ny * nz] Euclidean distance in meters (voxel_size * L2_voxels), or +inf if empty.
  virtual bool compute_pba3d(
      const std::vector<std::uint32_t>& occupancy,
      std::int32_t nx,
      std::int32_t ny,
      std::int32_t nz,
      float voxel_size,
      std::vector<std::int32_t>& out_nearest_flat,
      std::vector<float>& out_dist,
      std::string& error_out) = 0;

  // depth_in: [batch_size * height * width] float32 meters.
  // valid_mask_out: [batch_size * height * width] uint32 (0 or 1).
  virtual bool compute_filter_depth(
      const std::vector<float>& depth_in,
      std::int32_t batch_size,
      std::int32_t height,
      std::int32_t width,
      const FilterDepthParams& params,
      std::vector<float>& depth_out,
      std::vector<std::uint32_t>& valid_mask_out,
      std::string& error_out) = 0;

  // --- Phase 5-D: CRBA Forward/Backward & RNEA Backward Dynamics ---
  virtual bool compute_crba_forward(
      const std::vector<float>& q,
      std::int32_t batch_size,
      std::vector<float>& out_mass_matrix,  // [batch_size * num_dof * num_dof]
      std::string& error_out) = 0;

  virtual bool compute_crba_backward(
      const std::vector<float>& q,
      const std::vector<float>& grad_mass_matrix,  // [batch_size * num_dof * num_dof]
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,              // [batch_size * num_dof]
      std::string& error_out) = 0;

  virtual bool compute_rnea_backward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& forward_cache,     // [batch_size * num_links * 20]
      const std::vector<float>& grad_tau,          // [batch_size * num_dof]
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,              // [batch_size * num_dof]
      std::vector<float>& out_grad_qd,             // [batch_size * num_dof]
      std::vector<float>& out_grad_qdd,            // [batch_size * num_dof]
      std::string& error_out) = 0;

  // --- Phase 6: GPU-Resident Fused FK + Self/Scene(Static or Swept) Collision (+ Optional Kinematics Backward) ---
  struct FusedFkCollisionParams {
    std::int32_t batch_size = 1;       // Number of trajectories (B) when swept, or total states when !swept
    std::int32_t horizon = 1;          // Horizon (H) when swept, 1 when !swept
    bool swept = false;
    bool enable_speed_metric = false;
    std::vector<float> speed_dt;       // [B] when swept && enable_speed_metric
    bool check_self_collision = false;
    float self_collision_weight = 0.0f;
    SelfCollisionMode self_collision_mode = SelfCollisionMode::kSum;
    bool check_world_collision = false;
    float world_collision_weight = 0.0f;
    float world_activation_distance = 0.0f;
    std::vector<std::uint32_t> sphere_collision_mask;
    bool run_kinematics_backward = false;  // When true, fuses kinematics_backward (zero tool pose grads)
    bool export_fk = false;                // When true, populates out.fk (needed for pose cost or final output)
    bool export_grad_spheres = false;      // When true, populates out.grad_spheres (needed when pose cost runs on CPU)
  };

  struct FusedFkCollisionOutput {
    std::vector<float> self_distances;     // [total_states]
    std::vector<float> world_distances;    // [total_states]
    std::vector<float> grad_spheres;       // [total_states * S * 4] when export_grad_spheres
    std::vector<float> grad_q;             // [total_states * D] when run_kinematics_backward
    KinematicsOutput fk;                   // populated when export_fk
  };

  virtual bool compute_fk_collision_fused(
      const std::vector<float>& q_batch,
      const SceneRuntime* scene_rt,
      const FusedFkCollisionParams& params,
      FusedFkCollisionOutput& out,
      std::string& error_out) {
    if (params.batch_size <= 0 || params.horizon <= 0) {
      error_out = "Invalid batch_size or horizon for compute_fk_collision_fused";
      return false;
    }
    const std::int32_t total_states = params.swept ? (params.batch_size * params.horizon) : params.batch_size;
    KinematicsOutput fk_local;
    KinematicsOutput& fk = params.export_fk ? out.fk : fk_local;
    if (!compute_kinematics(q_batch, total_states, fk, error_out)) return false;

    const std::size_t ts = static_cast<std::size_t>(total_states);
    out.self_distances.assign(ts, 0.0f);
    out.world_distances.assign(ts, 0.0f);
    const std::size_t sph_grad_sz = fk.robot_spheres.size();
    std::vector<float> gs_local;
    std::vector<float>& gs = params.export_grad_spheres ? out.grad_spheres : gs_local;
    const bool need_gs = params.run_kinematics_backward || params.export_grad_spheres;
    if (need_gs) gs.assign(sph_grad_sz, 0.0f);

    if (params.check_self_collision && params.self_collision_weight > 0.0f) {
      SelfCollisionOutput sc;
      if (!compute_self_collision(fk.robot_spheres, total_states, params.self_collision_weight,
                                  params.self_collision_mode, sc, error_out)) {
        return false;
      }
      out.self_distances = std::move(sc.distances);
      if (need_gs) {
        for (std::size_t i = 0; i < sph_grad_sz; ++i) gs[i] += sc.sphere_gradients[i];
      }
    }

    if (params.check_world_collision && scene_rt != nullptr && params.world_collision_weight > 0.0f) {
      SceneCollisionOutput wc;
      if (params.swept) {
        SweptSceneCollisionOptions opt;
        opt.sum_distance = true;
        opt.accumulate = false;
        opt.enable_speed_metric = params.enable_speed_metric;
        opt.sphere_collision_mask = params.sphere_collision_mask;
        opt.speed_dt = params.speed_dt;
        if (!compute_scene_collision_swept(fk.robot_spheres, params.batch_size, params.horizon, *scene_rt,
                                           params.world_collision_weight, params.world_activation_distance,
                                           opt, wc, error_out)) {
          return false;
        }
      } else {
        SceneCollisionOptions opt;
        opt.sum_distance = true;
        opt.accumulate = false;
        opt.sphere_collision_mask = params.sphere_collision_mask;
        if (!compute_scene_collision(fk.robot_spheres, total_states, *scene_rt,
                                     params.world_collision_weight, params.world_activation_distance,
                                     opt, wc, error_out)) {
          return false;
        }
      }
      out.world_distances = std::move(wc.distances);
      if (need_gs) {
        for (std::size_t i = 0; i < sph_grad_sz; ++i) gs[i] += wc.sphere_gradients[i];
      }
    }

    if (params.run_kinematics_backward) {
      const std::size_t T = fk.tool_positions.size() / (ts * 3u);
      std::vector<float> zero_tp(ts * T * 3u, 0.0f);
      std::vector<float> zero_tq(ts * T * 4u, 0.0f);
      KinematicsBackwardOutput kb;
      if (!compute_kinematics_backward(fk.cumul_transforms, gs, zero_tp, zero_tq, total_states, kb, error_out)) {
        return false;
      }
      out.grad_q = std::move(kb.grad_q);
    }
    return true;
  }

  // --- Phase 7: GPU-Resident Full TrajOpt / MPC L-BFGS Loop ---
  struct TrajOptLbfgsLoopParams {
    std::int32_t batch_size = 1;       // B (seeds or timing candidates)
    std::int32_t num_knots = 16;       // K
    std::int32_t padded_horizon = 81;  // H
    std::int32_t interpolation_steps = 4;
    std::int32_t iterations = 25;

    bool init_from_actions = true;     // true: evaluate init_actions + lbfgs_prepare; false: resume GPU state
    bool clear_history = true;         // false: preserve rho/y/s/hist_head/hist_count across finetune passes
    bool use_exploration_for_lbfgs = false;  // false: TrajOpt (selected_*); true: MPC (exploration_*)
    bool skip_last_lbfgs_step = false;       // true: MPC (skip lbfgs_step on final iter)

    // B-Spline boundaries [B * D]
    std::vector<float> start_pos;
    std::vector<float> start_vel;
    std::vector<float> start_acc;
    std::vector<float> start_jerk;
    std::vector<float> goal_pos;
    std::vector<float> traj_dt;                // [B]
    std::vector<std::uint32_t> implicit_goal;  // [B]

    // C-Space cost params (batch_size/horizon filled internally)
    CspaceStateCostParams cspace_params;

    // Collision params
    bool swept = false;
    bool enable_speed_metric = false;
    bool check_self_collision = true;
    float self_collision_weight = 0.0f;
    SelfCollisionMode self_collision_mode = SelfCollisionMode::kSum;
    bool check_world_collision = false;
    float world_collision_weight = 0.0f;
    float world_activation_distance = 0.0f;
    std::vector<std::uint32_t> sphere_collision_mask;

    // L-BFGS + Line Search params
    float lbfgs_initial_step_scale = 0.01f;
    LineSearchParams ls_params;
    LbfgsParams lbfgs_params;
  };

  struct TrajOptLbfgsLoopOutput {
    std::vector<float> best_action;  // [B * K * D]
    std::vector<float> best_cost;    // [B]
  };

  virtual bool supports_gpu_trajopt_loop() const noexcept { return false; }

  virtual bool solve_trajopt_lbfgs_loop(
      const std::vector<float>& init_actions,  // [B * K * D] (ignored when !init_from_actions)
      const SceneRuntime* scene_rt,
      const TrajOptLbfgsLoopParams& params,
      TrajOptLbfgsLoopOutput& out,
      std::string& error_out) {
    (void)init_actions;
    (void)scene_rt;
    (void)params;
    (void)out;
    error_out = "solve_trajopt_lbfgs_loop not implemented on this backend";
    return false;
  }
};

std::unique_ptr<ComputeBackend> create_cpu_backend(const RobotArtifact& artifact);

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact& artifact,
    const std::string& spirv_dir,
    bool enable_validation,
    std::string& error_out);

}  // namespace vkrobo
