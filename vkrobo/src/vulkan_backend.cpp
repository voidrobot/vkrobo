// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/compute_backend.h"
#include "vkrobo/target_limits.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace vkrobo {

#if !defined(VKROBO_HAS_VULKAN) || !VKROBO_HAS_VULKAN

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact&,
    const std::string&,
    bool,
    std::string& error_out) {
  error_out = "vkrobo was built without Vulkan support (VKROBO_HAS_VULKAN=0)";
  return nullptr;
}

#else

namespace {

struct VkBufferHandle {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

struct ComputePipelineHandle {
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorSet dset = VK_NULL_HANDLE;
};

struct KinematicsPushConstants {
  std::int32_t batch_size;
  std::int32_t num_links;
  std::int32_t num_dof;
  std::int32_t num_tool_frames;
  std::int32_t num_spheres;
};
static_assert(sizeof(KinematicsPushConstants) == 20u);

struct KinematicsBackwardPushConstants {
  std::int32_t batch_size;
  std::int32_t num_links;
  std::int32_t num_dof;
  std::int32_t num_tool_frames;
  std::int32_t num_spheres;
  std::int32_t influence_word_count;
};
static_assert(sizeof(KinematicsBackwardPushConstants) == 24u);

struct SelfCollisionPushConstants {
  std::int32_t batch_size;
  std::int32_t num_spheres;
  std::int32_t num_pairs;
  std::uint32_t mode;
  float weight;
};
static_assert(sizeof(SelfCollisionPushConstants) == 20u);

struct SceneCollisionPushConstants {
  std::int32_t batch_size;
  std::int32_t num_spheres;
  std::int32_t num_cuboids;
  std::int32_t num_capsules;
  std::int32_t num_cylinders;
  std::int32_t num_voxel_grids;
  std::uint32_t flags;
  float weight;
  float eta;
};
static_assert(sizeof(SceneCollisionPushConstants) == 36u);

struct SceneCollisionSweptPushConstants {
  std::int32_t batch_size;
  std::int32_t horizon;
  std::int32_t num_spheres;
  std::int32_t num_cuboids;
  std::int32_t num_capsules;
  std::int32_t num_cylinders;
  std::int32_t num_voxel_grids;
  std::uint32_t flags;
  float weight;
  float eta;
};
static_assert(sizeof(SceneCollisionSweptPushConstants) == 40u);

struct MeshSdfQueryPushConstants {
  std::int32_t num_points;
  std::int32_t node_count;
  float max_distance;
  std::uint32_t pad0;
};
static_assert(sizeof(MeshSdfQueryPushConstants) == 16u);

struct SceneMeshCollisionPushConstants {
  std::int32_t batch_size;
  std::int32_t num_spheres;
  std::int32_t num_meshes;
  std::uint32_t flags;
  float weight;
  float eta;
};
static_assert(sizeof(SceneMeshCollisionPushConstants) == 24u);

struct SceneMeshCollisionSweptPushConstants {
  std::int32_t batch_size;
  std::int32_t horizon;
  std::int32_t num_spheres;
  std::int32_t num_meshes;
  std::uint32_t flags;
  float weight;
  float eta;
};
static_assert(sizeof(SceneMeshCollisionSweptPushConstants) == 28u);

struct Pba3dPushConstants {
  std::int32_t sx;
  std::int32_t sy;
  std::int32_t sz;
  std::int32_t pad0;
};
static_assert(sizeof(Pba3dPushConstants) == 16u);

struct FilterDepthPushConstants {
  std::int32_t batch_size;
  std::int32_t height;
  std::int32_t width;
  std::int32_t enable_flying;
  std::int32_t enable_bilateral;
  std::int32_t bilateral_radius;
  float depth_min;
  float depth_max;
  float flying_tolerance;
  float sigma_spatial_sq2;
  float sigma_depth_sq2;
};
static_assert(sizeof(FilterDepthPushConstants) == 44u);

struct DynamicsPushConstants {
  std::int32_t batch_size;
  std::int32_t num_links;
  std::int32_t num_dof;
  std::int32_t pad0;
};
static_assert(sizeof(DynamicsPushConstants) == 16u);

struct PoseCostPushConstants {
  std::int32_t num_problems;
  std::int32_t num_tool_frames;
  std::int32_t num_dof;
  std::int32_t num_goalset;
  std::int32_t num_seeds;
  std::int32_t track_orientation;
  float pos_weight;
  float ori_weight;
  float pos_tol;
  float ori_tol;
};
static_assert(sizeof(PoseCostPushConstants) == 40u);

struct BoundCostPushConstants {
  std::int32_t batch_size;
  std::int32_t num_dof;
  std::int32_t combine_rollout;
  float bound_weight;
  float activation_distance;
  float cspace_target_weight;
};
static_assert(sizeof(BoundCostPushConstants) == 24u);

struct LbfgsPreparePushConstants {
  std::int32_t batch_size;
  std::int32_t opt_dim;
  std::int32_t n_linesearch;
  float initial_step_scale;
};
static_assert(sizeof(LbfgsPreparePushConstants) == 16u);

struct LineSearchPushConstants {
  std::int32_t batch_size;
  std::int32_t opt_dim;
  std::int32_t n_linesearch;
  std::int32_t mode;
  std::int32_t backtracking;
  std::int32_t convergence_iter;
  float c_1;
  float c_2;
  float cost_delta_thr;
  float cost_rel_thr;
};
static_assert(sizeof(LineSearchPushConstants) == 40u);

struct LbfgsStepPushConstants {
  std::int32_t batch_size;
  std::int32_t history_m;
  std::int32_t opt_dim;
  std::int32_t n_linesearch;
  std::int32_t stable_mode;
  std::int32_t use_geometric_scaling;
  std::int32_t scale_step;
  float epsilon;
};
static_assert(sizeof(LbfgsStepPushConstants) == 32u);

struct BSplineFwdPushConstants {
  std::int32_t batch_size;
  std::int32_t padded_horizon;
  std::int32_t dof;
  std::int32_t n_knots;
};
static_assert(sizeof(BSplineFwdPushConstants) == 16u);

struct BSplineBwdPushConstants {
  std::int32_t batch_size;
  std::int32_t horizon;
  std::int32_t dof;
  std::int32_t n_knots;
  std::uint32_t use_coll_grad;
  std::uint32_t use_effort;
};
static_assert(sizeof(BSplineBwdPushConstants) == 24u);

struct BSplineDtPushConstants {
  std::int32_t batch_size;
  std::int32_t padded_horizon;
  std::int32_t dof;
  std::int32_t n_knots;
  float epsilon;
  float minimum_dt;
  float maximum_dt;
};
static_assert(sizeof(BSplineDtPushConstants) == 28u);

struct CspaceParamsGpu {
  float bound_weights_0123[4];
  float bound_w4_reg_012[4];
  float reg_34_act_01[4];
  float act_234_target_w[4];
  float non_term_flags[4];
  std::int32_t dims_flags[4];
};
static_assert(sizeof(CspaceParamsGpu) == 96u);

struct RneaFwdPushConstants {
  std::int32_t batch_size;
  std::int32_t num_links;
  std::int32_t num_dof;
  std::uint32_t save_for_backward;
};
static_assert(sizeof(RneaFwdPushConstants) == 16u);

struct CostReducePushConstants {
  std::int32_t batch_size;
  std::int32_t horizon;
  std::int32_t dof;
  std::int32_t num_tool_frames;
  std::uint32_t use_world_coll;
  std::uint32_t use_self_coll;
  std::uint32_t use_pose;
};
static_assert(sizeof(CostReducePushConstants) == 28u);

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
  if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
    auto* counter = static_cast<std::atomic<std::uint32_t>*>(user_data);
    counter->fetch_add(1u, std::memory_order_relaxed);
    std::fprintf(stderr, "[Vulkan Validation ERROR] %s\n", data->pMessage);
  } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
    std::fprintf(stderr, "[Vulkan Validation WARN] %s\n", data->pMessage);
  }
  return VK_FALSE;
}

bool read_spirv(const std::string& path, std::vector<std::uint32_t>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    err = "Failed to open SPIR-V shader: " + path;
    return false;
  }
  const std::streamsize byte_size = ifs.tellg();
  if (byte_size <= 0 || (byte_size % 4) != 0) {
    err = "Invalid SPIR-V byte size: " + path;
    return false;
  }
  out.resize(static_cast<std::size_t>(byte_size) / 4u);
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(out.data()), byte_size)) {
    err = "Failed to read SPIR-V file: " + path;
    return false;
  }
  return true;
}

int score_device_type(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
    default: return 0;
  }
}

void cmd_compute_barrier(VkCommandBuffer cmd, VkAccessFlags dst_access) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = dst_access;
  vkCmdPipelineBarrier(
      cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0,
      1, &barrier,
      0, nullptr,
      0, nullptr);
}

void cmd_transfer_to_compute_barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(
      cmd,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0,
      1, &barrier,
      0, nullptr,
      0, nullptr);
}

void cmd_compute_to_transfer_barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(
      cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      0,
      1, &barrier,
      0, nullptr,
      0, nullptr);
}

class VulkanBackend final : public ComputeBackend {
 public:
  explicit VulkanBackend(const RobotArtifact& artifact) : artifact_(artifact) {}

  ~VulkanBackend() override { cleanup(); }

  bool init(const std::string& spirv_dir, bool enable_validation, std::string& err) {
    if (artifact_.num_links > TargetLimits::kMaxKinematicsLinks) {
      err = "num_links exceeds shader register array limit (64)";
      return false;
    }
    if (!create_instance(enable_validation, err)) return false;
    if (!select_device_and_queue(err)) return false;
    if (!create_pools_and_sync(err)) return false;
    if (!upload_static_artifact(err)) return false;
    if (!create_pipeline(spirv_dir + "/kinematics_forward.comp.spv", 16u, sizeof(KinematicsPushConstants), kin_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/kinematics_backward.comp.spv", 13u, sizeof(KinematicsBackwardPushConstants), kin_bwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/self_collision.comp.spv", 7u, sizeof(SelfCollisionPushConstants), sc_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_collision.comp.spv", 9u, sizeof(SceneCollisionPushConstants), scene_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_collision_swept.comp.spv", 10u, sizeof(SceneCollisionSweptPushConstants), scene_swept_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/mesh_sdf_query.comp.spv", 7u, sizeof(MeshSdfQueryPushConstants), mesh_sdf_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_mesh_collision.comp.spv", 8u, sizeof(SceneMeshCollisionPushConstants), scene_mesh_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_mesh_collision_swept.comp.spv", 9u, sizeof(SceneMeshCollisionSweptPushConstants), scene_mesh_swept_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/pba3d_flood_z.comp.spv", 2u, sizeof(Pba3dPushConstants), pba3d_flood_z_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/pba3d_maurer_axis.comp.spv", 2u, sizeof(Pba3dPushConstants), pba3d_maurer_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/pba3d_color_axis.comp.spv", 2u, sizeof(Pba3dPushConstants), pba3d_color_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/filter_depth.comp.spv", 3u, sizeof(FilterDepthPushConstants), filter_depth_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/crba_forward.comp.spv", 9u, sizeof(DynamicsPushConstants), crba_fwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/crba_backward.comp.spv", 10u, sizeof(DynamicsPushConstants), crba_bwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/rnea_backward.comp.spv", 15u, sizeof(DynamicsPushConstants), rnea_bwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/pose_cost.comp.spv", 10u, sizeof(PoseCostPushConstants), pose_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/bound_cost.comp.spv", 9u, sizeof(BoundCostPushConstants), bound_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/lbfgs_prepare.comp.spv", 16u, sizeof(LbfgsPreparePushConstants), lbfgs_prep_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/line_search.comp.spv", 15u, sizeof(LineSearchPushConstants), ls_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/lbfgs_step.comp.spv", 13u, sizeof(LbfgsStepPushConstants), lbfgs_step_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/bspline_forward.comp.spv", 18u, sizeof(BSplineFwdPushConstants), bspline_fwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/bspline_backward.comp.spv", 12u, sizeof(BSplineBwdPushConstants), bspline_bwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/bspline_time_scaled_dt.comp.spv", 17u, sizeof(BSplineDtPushConstants), bspline_dt_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/cspace_state_cost.comp.spv", 21u, 0u, cspace_cost_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/rnea_forward.comp.spv", 13u, sizeof(RneaFwdPushConstants), rnea_fwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/trajopt_cost_reduce.comp.spv", 6u, sizeof(CostReducePushConstants), cost_reduce_pipe_, err)) return false;
    if (!create_storage_buffer(16u, nullptr, p3_dummy_, err)) return false;
    if (!upload_dynamics_buffers(err)) return false;
    // Pre-allocate minimum scene & workspace buffers so steady-state dispatches do zero allocations.
    if (!ensure_scene_buffers(1u, 1u, 1u, 1u, 4u, 1u, 1u, 1u, 1u, err)) return false;
    if (!ensure_batch_workspace(1, err)) return false;
    if (!ensure_ik_workspace(1, 1, std::max(artifact_.num_dof, 1), 1, 1, err)) return false;
    // Auto CPU/Vulkan hybrid dispatch policy for small control/rollout batches.
    // Defaults to auto (65536 elements) for real-time embedded SoC deployment.
    // Set VKROBO_EXEC_POLICY=gpu_only or VKROBO_HYBRID_MIN_ELEMENTS=0 to force 100% pure GPU shaders.
    hybrid_min_elements_ = 65536u;
    if (const char* env_policy = std::getenv("VKROBO_EXEC_POLICY")) {
      const std::string policy(env_policy);
      if (policy == "gpu_only" || policy == "gpu") {
        hybrid_min_elements_ = 0u;
      }
    }
    if (const char* env_h = std::getenv("VKROBO_HYBRID_MIN_ELEMENTS")) {
      const long v = std::strtol(env_h, nullptr, 10);
      hybrid_min_elements_ = (v > 0) ? static_cast<std::size_t>(v) : 0u;
    }
    if (hybrid_min_elements_ > 0u) {
      cpu_hybrid_ = create_cpu_backend(artifact_);
    }
    return true;
  }

  BackendKind kind() const noexcept override { return BackendKind::kVulkan; }
  std::string device_name() const override { return device_name_; }
  std::uint32_t validation_error_count() const noexcept override {
    return validation_errors_.load(std::memory_order_relaxed);
  }

  bool compute_fk_collision_fused(
      const std::vector<float>& q_batch,
      const SceneRuntime* scene_rt,
      const FusedFkCollisionParams& params,
      FusedFkCollisionOutput& out,
      std::string& err) override {
    if (params.batch_size <= 0 || params.horizon <= 0) {
      err = "Invalid q_batch or batch/horizon for Vulkan compute_fk_collision_fused";
      return false;
    }
    const std::int64_t total_states_64 = params.swept
        ? (static_cast<std::int64_t>(params.batch_size) * params.horizon)
        : static_cast<std::int64_t>(params.batch_size);
    if (total_states_64 <= 0 || total_states_64 > std::numeric_limits<std::int32_t>::max()) {
      err = "Invalid q_batch or batch/horizon for Vulkan compute_fk_collision_fused";
      return false;
    }
    const std::int32_t total_states = static_cast<std::int32_t>(total_states_64);
    const std::size_t ts = static_cast<std::size_t>(total_states);
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    const std::size_t D = static_cast<std::size_t>(artifact_.num_dof);
    const std::size_t T = static_cast<std::size_t>(artifact_.num_tool_frames);
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (q_batch.size() != ts * D) {
      err = "Invalid q_batch or batch/horizon for Vulkan compute_fk_collision_fused";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ && ts * S < hybrid_min_elements_) {
      return cpu_hybrid_->compute_fk_collision_fused(q_batch, scene_rt, params, out, err);
    }

    const bool do_self = params.check_self_collision && params.self_collision_weight > 0.0f;
    const bool do_world = params.check_world_collision && scene_rt != nullptr && params.world_collision_weight > 0.0f;
    if (do_self && artifact_.num_spheres > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds shader shared memory limit (256) in compute_fk_collision_fused";
      return false;
    }
    if (do_world) {
      if (!std::isfinite(params.world_activation_distance) || params.world_activation_distance < 0.0f) {
        err = "Invalid world_activation_distance in compute_fk_collision_fused";
        return false;
      }
      if (!params.sphere_collision_mask.empty() && params.sphere_collision_mask.size() != S) {
        err = "sphere_collision_mask size mismatch in compute_fk_collision_fused";
        return false;
      }
      if (params.swept && params.enable_speed_metric &&
          (params.speed_dt.empty() || !std::isfinite(params.speed_dt[0]) || params.speed_dt[0] <= 0.0f)) {
        err = "finite positive speed_dt required when swept && enable_speed_metric";
        return false;
      }
    }

    if (!ensure_batch_workspace(total_states, err)) return false;
    if (do_world) {
      if (!sync_scene(*scene_rt, err)) return false;
      upload_sphere_mask(params.sphere_collision_mask);
      if (params.swept) {
        const float dt0 = params.enable_speed_metric ? params.speed_dt[0] : 1.0f;
        safe_memcpy(ws_swept_speed_dt_.mapped, &dt0, sizeof(float));
      }
    }

    safe_memcpy(ws_q_.mapped, q_batch.data(), q_batch.size() * sizeof(float));
    if (do_world && do_self) {
      // Scene collision will accumulate onto ws_grad_spheres_ (populated by self_collision)
      // and onto ws_scene_dist_ (must start at zero).
      std::memset(ws_scene_dist_.mapped, 0, ts * sizeof(float));
    } else if (!do_self && !do_world && (params.run_kinematics_backward || params.export_grad_spheres)) {
      std::memset(ws_grad_spheres_.mapped, 0, ts * S * 4u * sizeof(float));
    }
    if (params.run_kinematics_backward) {
      std::memset(ws_grad_tool_pos_.mapped, 0, ts * T * 3u * sizeof(float));
      std::memset(ws_grad_tool_quat_.mapped, 0, ts * T * 4u * sizeof(float));
    }

    if (!begin_cmd(err)) return false;

    // 1. Forward Kinematics
    {
      const KinematicsPushConstants pc{
          total_states, artifact_.num_links, artifact_.num_dof, artifact_.num_tool_frames, artifact_.num_spheres};
      const std::uint32_t gx =
          (static_cast<std::uint32_t>(total_states) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.layout, 0, 1, &kin_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, kin_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vkCmdDispatch(cmd_, gx, 1, 1);
    }

    // 2. Self Collision (writes ws_sc_dist_ and initializes ws_grad_spheres_)
    if (do_self) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const SelfCollisionPushConstants pc{
          total_states, artifact_.num_spheres, artifact_.num_self_collision_pairs,
          static_cast<std::uint32_t>(params.self_collision_mode), params.self_collision_weight};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.layout, 0, 1, &sc_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, sc_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
    }

    // 3. Scene Collision (Static or Swept; accumulates onto ws_grad_spheres_ if do_self)
    if (do_world) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const SceneData& sc = scene_rt->data();
      const std::uint32_t acc_flag = do_self ? 1u : 0u;
      if (params.swept) {
        const std::uint32_t flags = acc_flag | 2u | (params.enable_speed_metric ? 4u : 0u);
        const SceneCollisionSweptPushConstants pc{
            params.batch_size, params.horizon, artifact_.num_spheres,
            static_cast<std::int32_t>(sc.cuboids.size()),
            static_cast<std::int32_t>(sc.capsules.size()),
            static_cast<std::int32_t>(sc.cylinders.size()),
            static_cast<std::int32_t>(sc.voxel_grids.size()),
            flags, params.world_collision_weight, params.world_activation_distance};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.layout, 0, 1, &scene_swept_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, scene_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
        if (!sc.meshes.empty()) {
          cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          const SceneMeshCollisionSweptPushConstants mpc{
              params.batch_size, params.horizon, artifact_.num_spheres,
              static_cast<std::int32_t>(sc.meshes.size()),
              flags | 1u, params.world_collision_weight, params.world_activation_distance};
          vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.pipeline);
          vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.layout, 0, 1, &scene_mesh_swept_pipe_.dset, 0, nullptr);
          vkCmdPushConstants(cmd_, scene_mesh_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
          vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
        }
      } else {
        const std::uint32_t flags = acc_flag | 2u;
        const SceneCollisionPushConstants pc{
            total_states, artifact_.num_spheres,
            static_cast<std::int32_t>(sc.cuboids.size()),
            static_cast<std::int32_t>(sc.capsules.size()),
            static_cast<std::int32_t>(sc.cylinders.size()),
            static_cast<std::int32_t>(sc.voxel_grids.size()),
            flags, params.world_collision_weight, params.world_activation_distance};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
        if (!sc.meshes.empty()) {
          cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          const SceneMeshCollisionPushConstants mpc{
              total_states, artifact_.num_spheres,
              static_cast<std::int32_t>(sc.meshes.size()),
              flags | 1u, params.world_collision_weight, params.world_activation_distance};
          vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.pipeline);
          vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.layout, 0, 1, &scene_mesh_pipe_.dset, 0, nullptr);
          vkCmdPushConstants(cmd_, scene_mesh_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
          vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
        }
      }
    }

    // 4. Optional Kinematics Backward (reads GPU-resident ws_cumul_ and ws_grad_spheres_)
    if (params.run_kinematics_backward) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const KinematicsBackwardPushConstants pc{
          total_states, artifact_.num_links, artifact_.num_dof,
          artifact_.num_tool_frames, artifact_.num_spheres, artifact_.influence_word_count};
      const std::uint32_t gx =
          (static_cast<std::uint32_t>(total_states) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.layout, 0, 1, &kin_bwd_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, kin_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      vkCmdDispatch(cmd_, gx, 1, 1);
    }

    if (!submit_and_wait(err)) return false;

    out.self_distances.assign(ts, 0.0f);
    if (do_self) safe_memcpy(out.self_distances.data(), ws_sc_dist_.mapped, ts * sizeof(float));
    out.world_distances.assign(ts, 0.0f);
    if (do_world) safe_memcpy(out.world_distances.data(), ws_scene_dist_.mapped, ts * sizeof(float));
    if (params.export_grad_spheres) {
      out.grad_spheres.resize(ts * S * 4u);
      safe_memcpy(out.grad_spheres.data(), ws_grad_spheres_.mapped, out.grad_spheres.size() * sizeof(float));
    }
    if (params.run_kinematics_backward) {
      out.grad_q.resize(ts * D);
      safe_memcpy(out.grad_q.data(), ws_grad_q_.mapped, out.grad_q.size() * sizeof(float));
    }
    if (params.export_fk) {
      out.fk.tool_positions.resize(ts * T * 3u);
      out.fk.tool_quaternions_wxyz.resize(ts * T * 4u);
      out.fk.tool_jacobians.resize(ts * T * 6u * D);
      out.fk.robot_spheres.resize(ts * S * 4u);
      out.fk.cumul_transforms.resize(ts * L * 12u);
      safe_memcpy(out.fk.tool_positions.data(), ws_tool_pos_.mapped, out.fk.tool_positions.size() * sizeof(float));
      safe_memcpy(out.fk.tool_quaternions_wxyz.data(), ws_tool_quat_.mapped, out.fk.tool_quaternions_wxyz.size() * sizeof(float));
      safe_memcpy(out.fk.tool_jacobians.data(), ws_jac_.mapped, out.fk.tool_jacobians.size() * sizeof(float));
      safe_memcpy(out.fk.robot_spheres.data(), ws_spheres_.mapped, out.fk.robot_spheres.size() * sizeof(float));
      safe_memcpy(out.fk.cumul_transforms.data(), ws_cumul_.mapped, out.fk.cumul_transforms.size() * sizeof(float));
    }
    return true;
  }

  bool compute_kinematics(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      KinematicsOutput& out,
      std::string& err) override {
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    const std::size_t D = static_cast<std::size_t>(artifact_.num_dof);
    const std::size_t T = static_cast<std::size_t>(artifact_.num_tool_frames);
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (batch_size <= 0 || static_cast<std::size_t>(batch_size) * D != q_batch.size()) {
      err = "Invalid q_batch size for Vulkan compute_kinematics";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * S < hybrid_min_elements_) {
      return cpu_hybrid_->compute_kinematics(q_batch, batch_size, out, err);
    }
    if (!ensure_batch_workspace(batch_size, err)) return false;

    std::memcpy(ws_q_.mapped, q_batch.data(), q_batch.size() * sizeof(float));

    const KinematicsPushConstants pc{
        batch_size, artifact_.num_links, artifact_.num_dof, artifact_.num_tool_frames, artifact_.num_spheres};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.layout, 0, 1, &kin_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, kin_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    const std::size_t B = static_cast<std::size_t>(batch_size);
    out.tool_positions.resize(B * T * 3u);
    out.tool_quaternions_wxyz.resize(B * T * 4u);
    out.tool_jacobians.resize(B * T * 6u * D);
    out.robot_spheres.resize(B * S * 4u);
    out.cumul_transforms.resize(B * L * 12u);

    safe_memcpy(out.tool_positions.data(), ws_tool_pos_.mapped, out.tool_positions.size() * sizeof(float));
    safe_memcpy(out.tool_quaternions_wxyz.data(), ws_tool_quat_.mapped, out.tool_quaternions_wxyz.size() * sizeof(float));
    safe_memcpy(out.tool_jacobians.data(), ws_jac_.mapped, out.tool_jacobians.size() * sizeof(float));
    safe_memcpy(out.robot_spheres.data(), ws_spheres_.mapped, out.robot_spheres.size() * sizeof(float));
    safe_memcpy(out.cumul_transforms.data(), ws_cumul_.mapped, out.cumul_transforms.size() * sizeof(float));
    return true;
  }

  bool compute_kinematics_backward(
      const std::vector<float>& cumul_transforms,
      const std::vector<float>& grad_spheres,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      std::int32_t batch_size,
      KinematicsBackwardOutput& out,
      std::string& err) override {
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    const std::size_t D = static_cast<std::size_t>(artifact_.num_dof);
    const std::size_t T = static_cast<std::size_t>(artifact_.num_tool_frames);
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (batch_size <= 0 ||
        cumul_transforms.size() != B * L * 12u ||
        grad_spheres.size() != B * S * 4u ||
        grad_tool_pos.size() != B * T * 3u ||
        grad_tool_quat_wxyz.size() != B * T * 4u) {
      err = "Invalid tensor size for Vulkan compute_kinematics_backward";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ && B * S < hybrid_min_elements_) {
      return cpu_hybrid_->compute_kinematics_backward(
          cumul_transforms, grad_spheres, grad_tool_pos, grad_tool_quat_wxyz, batch_size, out, err);
    }
    if (!ensure_batch_workspace(batch_size, err)) return false;

    safe_memcpy(ws_cumul_.mapped, cumul_transforms.data(), cumul_transforms.size() * sizeof(float));
    safe_memcpy(ws_grad_spheres_.mapped, grad_spheres.data(), grad_spheres.size() * sizeof(float));
    safe_memcpy(ws_grad_tool_pos_.mapped, grad_tool_pos.data(), grad_tool_pos.size() * sizeof(float));
    safe_memcpy(ws_grad_tool_quat_.mapped, grad_tool_quat_wxyz.data(), grad_tool_quat_wxyz.size() * sizeof(float));

    const KinematicsBackwardPushConstants pc{
        batch_size, artifact_.num_links, artifact_.num_dof,
        artifact_.num_tool_frames, artifact_.num_spheres, artifact_.influence_word_count};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.layout, 0, 1, &kin_bwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, kin_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.grad_q.resize(B * D);
    std::memcpy(out.grad_q.data(), ws_grad_q_.mapped, out.grad_q.size() * sizeof(float));
    return true;
  }

  bool compute_self_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      float weight,
      SelfCollisionMode mode,
      SelfCollisionOutput& out,
      std::string& err) override {
    const int S = artifact_.num_spheres;
    const int P = artifact_.num_self_collision_pairs;
    if (S > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds TargetLimits::kMaxSelfCollisionSpheres (256)";
      return false;
    }
    const std::size_t B = static_cast<std::size_t>(batch_size);
    if (batch_size <= 0 || B * static_cast<std::size_t>(S) * 4u != robot_spheres.size()) {
      err = "Invalid robot_spheres size for Vulkan compute_self_collision";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        B * static_cast<std::size_t>(S) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_self_collision(robot_spheres, batch_size, weight, mode, out, err);
    }
    if (!ensure_batch_workspace(batch_size, err)) return false;

    safe_memcpy(ws_spheres_.mapped, robot_spheres.data(), robot_spheres.size() * sizeof(float));

    const SelfCollisionPushConstants pc{batch_size, S, P, static_cast<std::uint32_t>(mode), weight};
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.layout, 0, 1, &sc_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, sc_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!submit_and_wait(err)) return false;

    out.distances.resize(B);
    out.sphere_gradients.resize(B * static_cast<std::size_t>(S) * 4u);
    safe_memcpy(out.distances.data(), ws_sc_dist_.mapped, out.distances.size() * sizeof(float));
    safe_memcpy(out.sphere_gradients.data(), ws_grad_spheres_.mapped, out.sphere_gradients.size() * sizeof(float));
    return true;
  }

  bool compute_scene_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      const SceneRuntime& scene_rt,
      float weight,
      float activation_distance,
      const SceneCollisionOptions& options,
      SceneCollisionOutput& out,
      std::string& err) override {
    const int S = artifact_.num_spheres;
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t total = B * static_cast<std::size_t>(S);
    if (batch_size <= 0 || total * 4u != robot_spheres.size()) {
      err = "Invalid robot_spheres size for Vulkan compute_scene_collision";
      return false;
    }
    if (!std::isfinite(activation_distance) || activation_distance < 0.0f) {
      err = "Invalid activation_distance (must be finite and >= 0)";
      return false;
    }
    if (!options.sphere_collision_mask.empty() &&
        options.sphere_collision_mask.size() != static_cast<std::size_t>(S)) {
      err = "sphere_collision_mask size mismatch";
      return false;
    }
    const std::size_t dist_size = options.sum_distance ? B : total;
    if (options.accumulate && (out.distances.size() != dist_size || out.sphere_gradients.size() != total * 4u)) {
      err = "Pre-sized output buffers required when accumulate=true";
      return false;
    }
    const bool sc_has_voxel = !scene_rt.data().voxel_grids.empty();
    const bool sc_has_mesh = !scene_rt.data().meshes.empty();
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ && !sc_has_voxel &&
        ((!sc_has_mesh && total < hybrid_min_elements_) || (sc_has_mesh && total <= 8192u))) {
      return cpu_hybrid_->compute_scene_collision(
          robot_spheres, batch_size, scene_rt, weight, activation_distance, options, out, err);
    }

    if (!ensure_batch_workspace(batch_size, err)) return false;
    if (!sync_scene(scene_rt, err)) return false;
    upload_sphere_mask(options.sphere_collision_mask);

    safe_memcpy(ws_spheres_.mapped, robot_spheres.data(), robot_spheres.size() * sizeof(float));
    if (options.accumulate) {
      safe_memcpy(ws_scene_dist_.mapped, out.distances.data(), dist_size * sizeof(float));
      safe_memcpy(ws_grad_spheres_.mapped, out.sphere_gradients.data(), total * 4u * sizeof(float));
    }

    const SceneData& sc = scene_rt.data();
    const std::uint32_t flags = (options.accumulate ? 1u : 0u) | (options.sum_distance ? 2u : 0u);
    const SceneCollisionPushConstants pc{
        batch_size,
        S,
        static_cast<std::int32_t>(sc.cuboids.size()),
        static_cast<std::int32_t>(sc.capsules.size()),
        static_cast<std::int32_t>(sc.cylinders.size()),
        static_cast<std::int32_t>(sc.voxel_grids.size()),
        flags,
        weight,
        activation_distance,
    };

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!sc.meshes.empty()) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const SceneMeshCollisionPushConstants mpc{
          batch_size, S, static_cast<std::int32_t>(sc.meshes.size()),
          flags | 1u, weight, activation_distance};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.layout, 0, 1, &scene_mesh_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, scene_mesh_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    }
    if (!submit_and_wait(err)) return false;

    out.distances.resize(dist_size);
    out.sphere_gradients.resize(total * 4u);
    safe_memcpy(out.distances.data(), ws_scene_dist_.mapped, dist_size * sizeof(float));
    safe_memcpy(out.sphere_gradients.data(), ws_grad_spheres_.mapped, total * 4u * sizeof(float));
    return true;
  }

  bool compute_scene_collision_swept(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      std::int32_t horizon,
      const SceneRuntime& scene_rt,
      float weight,
      float activation_distance,
      const SweptSceneCollisionOptions& options,
      SceneCollisionOutput& out,
      std::string& err) override {
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 || horizon <= 0) {
      err = "Invalid batch_size or horizon for Vulkan compute_scene_collision_swept";
      return false;
    }
    const std::size_t total_states = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(horizon);
    const std::size_t total = total_states * static_cast<std::size_t>(S);
    if (total * 4u != robot_spheres.size()) {
      err = "Invalid robot_spheres size for Vulkan compute_scene_collision_swept";
      return false;
    }
    if (!std::isfinite(activation_distance) || activation_distance < 0.0f) {
      err = "Invalid activation_distance (must be finite and >= 0)";
      return false;
    }
    if (!options.sphere_collision_mask.empty() &&
        options.sphere_collision_mask.size() != static_cast<std::size_t>(S)) {
      err = "sphere_collision_mask size mismatch";
      return false;
    }
    if (options.enable_speed_metric &&
        (options.speed_dt.empty() || !std::isfinite(options.speed_dt[0]) || options.speed_dt[0] <= 0.0f)) {
      err = "finite positive speed_dt required when enable_speed_metric is true";
      return false;
    }
    if (total_states > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      err = "batch_size * horizon exceeds int32 workspace limit";
      return false;
    }
    const std::size_t dist_size = options.sum_distance ? total_states : total;
    if (options.accumulate && (out.distances.size() != dist_size || out.sphere_gradients.size() != total * 4u)) {
      err = "Pre-sized output buffers required when accumulate=true";
      return false;
    }
    const bool sw_has_dense = !scene_rt.data().voxel_grids.empty() || !scene_rt.data().meshes.empty();
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ && !sw_has_dense && total < hybrid_min_elements_) {
      return cpu_hybrid_->compute_scene_collision_swept(
          robot_spheres, batch_size, horizon, scene_rt, weight, activation_distance, options, out, err);
    }

    if (!ensure_batch_workspace(static_cast<std::int32_t>(total_states), err)) return false;
    if (!sync_scene(scene_rt, err)) return false;
    upload_sphere_mask(options.sphere_collision_mask);

    safe_memcpy(ws_spheres_.mapped, robot_spheres.data(), robot_spheres.size() * sizeof(float));
    float dt0 = options.enable_speed_metric ? options.speed_dt[0] : 1.0f;
    safe_memcpy(ws_swept_speed_dt_.mapped, &dt0, sizeof(float));
    if (options.accumulate) {
      safe_memcpy(ws_scene_dist_.mapped, out.distances.data(), dist_size * sizeof(float));
      safe_memcpy(ws_grad_spheres_.mapped, out.sphere_gradients.data(), total * 4u * sizeof(float));
    }

    const SceneData& sc = scene_rt.data();
    const std::uint32_t flags =
        (options.accumulate ? 1u : 0u) |
        (options.sum_distance ? 2u : 0u) |
        (options.enable_speed_metric ? 4u : 0u);
    const SceneCollisionSweptPushConstants pc{
        batch_size,
        horizon,
        S,
        static_cast<std::int32_t>(sc.cuboids.size()),
        static_cast<std::int32_t>(sc.capsules.size()),
        static_cast<std::int32_t>(sc.cylinders.size()),
        static_cast<std::int32_t>(sc.voxel_grids.size()),
        flags,
        weight,
        activation_distance,
    };

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.layout, 0, 1, &scene_swept_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, scene_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
    if (!sc.meshes.empty()) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const SceneMeshCollisionSweptPushConstants mpc{
          batch_size, horizon, S, static_cast<std::int32_t>(sc.meshes.size()),
          flags | 1u, weight, activation_distance};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.layout, 0, 1, &scene_mesh_swept_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, scene_mesh_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
    }
    if (!submit_and_wait(err)) return false;

    out.distances.resize(dist_size);
    out.sphere_gradients.resize(total * 4u);
    safe_memcpy(out.distances.data(), ws_scene_dist_.mapped, dist_size * sizeof(float));
    safe_memcpy(out.sphere_gradients.data(), ws_grad_spheres_.mapped, total * 4u * sizeof(float));
    return true;
  }

  bool compute_rollout_step(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const SceneRuntime& scene_rt,
      float self_coll_weight,
      SelfCollisionMode self_coll_mode,
      float scene_weight,
      float scene_eta,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      const std::vector<std::uint32_t>& sphere_collision_mask,
      RolloutStepOutput& out,
      std::string& err) override {
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    const std::size_t D = static_cast<std::size_t>(artifact_.num_dof);
    const std::size_t T = static_cast<std::size_t>(artifact_.num_tool_frames);
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (artifact_.num_spheres > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds TargetLimits::kMaxSelfCollisionSpheres (256)";
      return false;
    }
    if (batch_size <= 0 || q_batch.size() != B * D ||
        grad_tool_pos.size() != B * T * 3u || grad_tool_quat_wxyz.size() != B * T * 4u ||
        !std::isfinite(scene_eta) || scene_eta < 0.0f) {
      err = "Invalid input dimensions or scene_eta for Vulkan compute_rollout_step";
      return false;
    }
    if (!sphere_collision_mask.empty() && sphere_collision_mask.size() != S) {
      err = "sphere_collision_mask size mismatch";
      return false;
    }

    if (!ensure_batch_workspace(batch_size, err)) return false;
    if (!sync_scene(scene_rt, err)) return false;
    upload_sphere_mask(sphere_collision_mask);

    // Upload only inputs once; all intermediate tensors stay GPU-resident across the 4-kernel chain!
    std::memcpy(ws_q_.mapped, q_batch.data(), q_batch.size() * sizeof(float));
    std::memcpy(ws_grad_tool_pos_.mapped, grad_tool_pos.data(), grad_tool_pos.size() * sizeof(float));
    std::memcpy(ws_grad_tool_quat_.mapped, grad_tool_quat_wxyz.data(), grad_tool_quat_wxyz.size() * sizeof(float));
    std::memset(ws_scene_dist_.mapped, 0, B * sizeof(float));

    const std::uint32_t batch_groups =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    const KinematicsPushConstants kin_pc{
        batch_size, artifact_.num_links, artifact_.num_dof, artifact_.num_tool_frames, artifact_.num_spheres};
    const SelfCollisionPushConstants sc_pc{
        batch_size, artifact_.num_spheres, artifact_.num_self_collision_pairs,
        static_cast<std::uint32_t>(self_coll_mode), self_coll_weight};
    const SceneData& sc = scene_rt.data();
    const SceneCollisionPushConstants scene_pc{
        batch_size, artifact_.num_spheres,
        static_cast<std::int32_t>(sc.cuboids.size()),
        static_cast<std::int32_t>(sc.capsules.size()),
        static_cast<std::int32_t>(sc.cylinders.size()),
        static_cast<std::int32_t>(sc.voxel_grids.size()),
        1u | 2u,  // accumulate=true (adds onto self-collision grad_spheres), sum_distance=true
        scene_weight,
        scene_eta,
    };
    const KinematicsBackwardPushConstants bwd_pc{
        batch_size, artifact_.num_links, artifact_.num_dof,
        artifact_.num_tool_frames, artifact_.num_spheres, artifact_.influence_word_count};

    // Single command buffer recording: FK -> Barrier -> SelfColl -> Barrier -> SceneColl -> Barrier -> KinBwd
    if (!begin_cmd(err)) return false;

    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.layout, 0, 1, &kin_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, kin_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kin_pc), &kin_pc);
    vkCmdDispatch(cmd_, batch_groups, 1, 1);

    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.layout, 0, 1, &sc_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, sc_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc_pc), &sc_pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);

    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scene_pc), &scene_pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!sc.meshes.empty()) {
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const SceneMeshCollisionPushConstants mpc{
          batch_size, artifact_.num_spheres, static_cast<std::int32_t>(sc.meshes.size()),
          scene_pc.flags | 1u, scene_pc.weight, scene_pc.eta};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.layout, 0, 1, &scene_mesh_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, scene_mesh_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    }

    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.layout, 0, 1, &kin_bwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, kin_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bwd_pc), &bwd_pc);
    vkCmdDispatch(cmd_, batch_groups, 1, 1);

    if (!submit_and_wait(err)) return false;

    out.kinematics.tool_positions.resize(B * T * 3u);
    out.kinematics.tool_quaternions_wxyz.resize(B * T * 4u);
    out.kinematics.tool_jacobians.resize(B * T * 6u * D);
    out.kinematics.robot_spheres.resize(B * S * 4u);
    out.kinematics.cumul_transforms.resize(B * L * 12u);
    out.self_collision_distances.resize(B);
    out.scene_collision_distances.resize(B);
    out.grad_q.resize(B * D);

    safe_memcpy(out.kinematics.tool_positions.data(), ws_tool_pos_.mapped, out.kinematics.tool_positions.size() * sizeof(float));
    safe_memcpy(out.kinematics.tool_quaternions_wxyz.data(), ws_tool_quat_.mapped, out.kinematics.tool_quaternions_wxyz.size() * sizeof(float));
    safe_memcpy(out.kinematics.tool_jacobians.data(), ws_jac_.mapped, out.kinematics.tool_jacobians.size() * sizeof(float));
    safe_memcpy(out.kinematics.robot_spheres.data(), ws_spheres_.mapped, out.kinematics.robot_spheres.size() * sizeof(float));
    safe_memcpy(out.kinematics.cumul_transforms.data(), ws_cumul_.mapped, out.kinematics.cumul_transforms.size() * sizeof(float));
    safe_memcpy(out.self_collision_distances.data(), ws_sc_dist_.mapped, B * sizeof(float));
    safe_memcpy(out.scene_collision_distances.data(), ws_scene_dist_.mapped, B * sizeof(float));
    safe_memcpy(out.grad_q.data(), ws_grad_q_.mapped, out.grad_q.size() * sizeof(float));
    return true;
  }

  // --- Phase 2: Pose Cost, Bound Cost, Line Search, L-BFGS & GPU-Chained IK Loop ---

  bool compute_pose_cost(
      const std::vector<float>& tool_positions,
      const std::vector<float>& tool_quaternions_wxyz,
      const std::vector<float>& tool_jacobians,
      const std::vector<float>& goal_positions,
      const std::vector<float>& goal_quaternions_wxyz,
      std::int32_t num_problems,
      const PoseCostParams& params,
      PoseCostOutput& out,
      std::string& err) override {
    const int T = artifact_.num_tool_frames;
    const int D = artifact_.num_dof;
    const int G = params.num_goalset;
    const int S_seeds = params.num_seeds;
    if (num_problems <= 0 || G <= 0 || S_seeds <= 0 || (num_problems % S_seeds) != 0) {
      err = "Invalid problem/goalset/num_seeds dimensions for Vulkan compute_pose_cost";
      return false;
    }
    const int num_batches = num_problems / S_seeds;
    const std::size_t P = static_cast<std::size_t>(num_problems);
    const std::size_t n_goal_poses = static_cast<std::size_t>(num_batches) * T * G;
    if (tool_positions.size() != P * T * 3u ||
        tool_quaternions_wxyz.size() != P * T * 4u ||
        tool_jacobians.size() != P * T * 6u * D ||
        goal_positions.size() != n_goal_poses * 3u ||
        goal_quaternions_wxyz.size() != n_goal_poses * 4u) {
      err = "Buffer size mismatch in Vulkan compute_pose_cost";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        P * static_cast<std::size_t>(T * G) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_pose_cost(
          tool_positions, tool_quaternions_wxyz, tool_jacobians, goal_positions, goal_quaternions_wxyz,
          num_problems, params, out, err);
    }
    if (!ensure_batch_workspace(num_problems, err)) return false;
    if (!ensure_ik_workspace(num_problems, static_cast<std::int32_t>(n_goal_poses), D, 1, 1, err)) return false;

    safe_memcpy(ws_tool_pos_.mapped, tool_positions.data(), tool_positions.size() * sizeof(float));
    safe_memcpy(ws_tool_quat_.mapped, tool_quaternions_wxyz.data(), tool_quaternions_wxyz.size() * sizeof(float));
    safe_memcpy(ws_jac_.mapped, tool_jacobians.data(), tool_jacobians.size() * sizeof(float));
    safe_memcpy(ik_goal_pos_.mapped, goal_positions.data(), goal_positions.size() * sizeof(float));
    safe_memcpy(ik_goal_quat_.mapped, goal_quaternions_wxyz.data(), goal_quaternions_wxyz.size() * sizeof(float));

    const PoseCostPushConstants pc{
        num_problems, T, D, G, S_seeds, params.track_orientation ? 1 : 0,
        params.position_weight, params.orientation_weight, params.position_tolerance, params.orientation_tolerance};

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pose_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pose_pipe_.layout, 0, 1, &pose_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pose_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(num_problems), 1, 1);
    if (!submit_and_wait(err)) return false;

    out.costs.resize(P);
    out.position_errors.resize(P);
    out.orientation_errors.resize(P);
    out.selected_goalset_indices.resize(P * T);
    out.grad_q.resize(P * D);
    safe_memcpy(out.costs.data(), ik_pose_cost_.mapped, P * sizeof(float));
    safe_memcpy(out.position_errors.data(), ik_pos_err_.mapped, P * sizeof(float));
    safe_memcpy(out.orientation_errors.data(), ik_ori_err_.mapped, P * sizeof(float));
    safe_memcpy(out.selected_goalset_indices.data(), ik_goal_idx_.mapped, P * T * sizeof(std::int32_t));
    safe_memcpy(out.grad_q.data(), ik_pose_grad_q_.mapped, P * D * sizeof(float));
    return true;
  }

  bool compute_bound_cost(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const BoundCostParams& params,
      BoundCostOutput& out,
      std::string& err) override {
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || q_batch.size() != static_cast<std::size_t>(batch_size) * D) {
      err = "Invalid q_batch size for Vulkan compute_bound_cost";
      return false;
    }
    if (!params.retract_q.empty() && params.retract_q.size() != static_cast<std::size_t>(D)) {
      err = "Invalid retract_q size for Vulkan compute_bound_cost";
      return false;
    }
    if (params.retract_q.empty() && params.cspace_target_weight > 0.0f &&
        artifact_.default_joint_position.size() != static_cast<std::size_t>(D)) {
      err = "Artifact missing default_joint_position for cspace_target_weight > 0";
      return false;
    }
    if (!params.cspace_target_dof_weight.empty() &&
        params.cspace_target_dof_weight.size() != static_cast<std::size_t>(D)) {
      err = "Invalid cspace_target_dof_weight size for Vulkan compute_bound_cost";
      return false;
    }
    if (artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
      err = "Artifact missing joint_position_bounds";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(D) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_bound_cost(q_batch, batch_size, params, out, err);
    }
    if (!ensure_batch_workspace(batch_size, err)) return false;
    if (!ensure_ik_workspace(batch_size, 1, D, 1, 1, err)) return false;

    safe_memcpy(ws_q_.mapped, q_batch.data(), q_batch.size() * sizeof(float));
    const std::vector<float> zero_retract(static_cast<std::size_t>(D), 0.0f);
    const float* ret_ptr = !params.retract_q.empty()
                               ? params.retract_q.data()
                               : (artifact_.default_joint_position.size() == static_cast<std::size_t>(D)
                                      ? artifact_.default_joint_position.data()
                                      : zero_retract.data());
    safe_memcpy(ik_retract_q_.mapped, ret_ptr, static_cast<std::size_t>(D) * sizeof(float));
    std::vector<float> dof_w(static_cast<std::size_t>(D), 1.0f);
    if (!params.cspace_target_dof_weight.empty()) dof_w = params.cspace_target_dof_weight;
    safe_memcpy(ik_dof_w_.mapped, dof_w.data(), static_cast<std::size_t>(D) * sizeof(float));

    const BoundCostPushConstants pc{
        batch_size, D, 0, params.bound_weight, params.activation_distance, params.cspace_target_weight};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipe_.layout, 0, 1, &bound_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, bound_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    const std::size_t B = static_cast<std::size_t>(batch_size);
    out.costs.resize(B);
    out.grad_q.resize(B * D);
    safe_memcpy(out.costs.data(), ik_pose_cost_.mapped, B * sizeof(float));
    safe_memcpy(out.grad_q.data(), ik_pose_grad_q_.mapped, B * D * sizeof(float));
    return true;
  }

  bool compute_line_search_step(
      const std::vector<float>& search_cost,
      const std::vector<float>& search_action,
      const std::vector<float>& search_gradient,
      const std::vector<float>& step_direction,
      std::int32_t batch_size,
      std::int32_t opt_dim,
      const LineSearchParams& params,
      LineSearchState& state,
      std::string& err) override {
    const int K = static_cast<int>(params.scales.size());
    if (batch_size <= 0 || opt_dim <= 0 || K <= 0 || K > TargetLimits::kMaxLineSearchProbes) {
      err = "Invalid dimensions for Vulkan compute_line_search_step";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(opt_dim) * static_cast<std::size_t>(K) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_line_search_step(
          search_cost, search_action, search_gradient, step_direction, batch_size, opt_dim, params, state, err);
    }
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t D = static_cast<std::size_t>(opt_dim);
    const std::size_t BK = B * static_cast<std::size_t>(K);
    if (search_cost.size() != BK || search_action.size() != BK * D || search_gradient.size() != BK * D ||
        step_direction.size() != B * D || state.best_cost.size() != B || state.best_action.size() != B * D ||
        state.best_iteration.size() != B || state.current_iteration.size() != B || state.converged.size() != B ||
        state.exploration_cost.size() != B || state.exploration_action.size() != B * D ||
        state.exploration_gradient.size() != B * D || state.beta.size() != B) {
      err = "Buffer size mismatch in Vulkan compute_line_search_step";
      return false;
    }
    if (!ensure_batch_workspace(batch_size * K, err)) return false;
    if (!ensure_ik_workspace(batch_size, 1, opt_dim, K, 1, err)) return false;

    safe_memcpy(ik_best_cost_.mapped, state.best_cost.data(), B * sizeof(float));
    safe_memcpy(ik_best_action_.mapped, state.best_action.data(), B * D * sizeof(float));
    safe_memcpy(ik_exp_cost_.mapped, state.exploration_cost.data(), B * sizeof(float));
    safe_memcpy(ik_exp_action_.mapped, state.exploration_action.data(), B * D * sizeof(float));
    safe_memcpy(ik_exp_grad_.mapped, state.exploration_gradient.data(), B * D * sizeof(float));
    safe_memcpy(ik_pose_cost_.mapped, search_cost.data(), BK * sizeof(float));
    safe_memcpy(ik_candidates_.mapped, search_action.data(), BK * D * sizeof(float));
    safe_memcpy(ik_pose_grad_q_.mapped, search_gradient.data(), BK * D * sizeof(float));
    safe_memcpy(ik_step_dir_.mapped, step_direction.data(), B * D * sizeof(float));
    safe_memcpy(ik_scales_.mapped, params.scales.data(), static_cast<std::size_t>(K) * sizeof(float));
    safe_memcpy(ik_beta_.mapped, state.beta.data(), B * sizeof(float));

    auto* ist = static_cast<std::int32_t*>(ik_int_state_.mapped);
    for (std::size_t b = 0; b < B; ++b) {
      ist[0 * B + b] = state.best_iteration[b];
      ist[1 * B + b] = state.current_iteration[b];
      ist[2 * B + b] = static_cast<std::int32_t>(state.converged[b]);
      ist[3 * B + b] = -1;
      ist[4 * B + b] = 0;
      ist[5 * B + b] = 0;
    }

    const LineSearchPushConstants pc{
        batch_size, opt_dim, K, static_cast<std::int32_t>(params.mode),
        params.backtracking ? 1 : 0, params.convergence_iteration,
        params.c_1, params.c_2, params.cost_delta_threshold, params.cost_relative_threshold};

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.layout, 0, 1, &ls_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, ls_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!submit_and_wait(err)) return false;

    state.selected_cost.resize(B);
    state.selected_action.resize(B * D);
    state.selected_gradient.resize(B * D);
    state.line_search_index.resize(B);
    state.line_search_status.resize(B);
    state.curvature_update_valid.resize(B);

    safe_memcpy(state.best_cost.data(), ik_best_cost_.mapped, B * sizeof(float));
    safe_memcpy(state.best_action.data(), ik_best_action_.mapped, B * D * sizeof(float));
    safe_memcpy(state.exploration_cost.data(), ik_exp_cost_.mapped, B * sizeof(float));
    safe_memcpy(state.exploration_action.data(), ik_exp_action_.mapped, B * D * sizeof(float));
    safe_memcpy(state.exploration_gradient.data(), ik_exp_grad_.mapped, B * D * sizeof(float));
    safe_memcpy(state.selected_cost.data(), ik_sel_cost_.mapped, B * sizeof(float));
    safe_memcpy(state.selected_action.data(), ik_sel_action_.mapped, B * D * sizeof(float));
    safe_memcpy(state.selected_gradient.data(), ik_sel_grad_.mapped, B * D * sizeof(float));
    safe_memcpy(state.beta.data(), ik_beta_.mapped, B * sizeof(float));

    for (std::size_t b = 0; b < B; ++b) {
      state.best_iteration[b] = ist[0 * B + b];
      state.current_iteration[b] = ist[1 * B + b];
      state.converged[b] = static_cast<std::uint32_t>(ist[2 * B + b]);
      state.line_search_index[b] = ist[3 * B + b];
      state.line_search_status[b] = ist[4 * B + b];
      state.curvature_update_valid[b] = static_cast<std::uint32_t>(ist[5 * B + b]);
    }
    return true;
  }

  bool compute_lbfgs_step(
      const std::vector<float>& q,
      const std::vector<float>& grad_q,
      const std::vector<std::uint32_t>& curvature_update_allowed,
      const std::vector<std::int32_t>& line_search_status,
      const std::vector<float>& beta,
      std::int32_t batch_size,
      std::int32_t opt_dim,
      const LbfgsParams& params,
      LbfgsState& state,
      std::string& err) override {
    const int M = params.history_m;
    const int K = static_cast<int>(params.candidate_scales.size());
    if (batch_size <= 0 || opt_dim <= 0 || M <= 0 || M > TargetLimits::kMaxLbfgsHistory ||
        K <= 0 || K > TargetLimits::kMaxLineSearchProbes) {
      err = "Invalid dimensions for Vulkan compute_lbfgs_step";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(opt_dim) * static_cast<std::size_t>(M) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_lbfgs_step(
          q, grad_q, curvature_update_allowed, line_search_status, beta, batch_size, opt_dim, params, state, err);
    }
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t D = static_cast<std::size_t>(opt_dim);
    if (q.size() != B * D || grad_q.size() != B * D || curvature_update_allowed.size() != B ||
        line_search_status.size() != B || beta.size() != B ||
        state.rho_buffer.size() != static_cast<std::size_t>(M) * B ||
        state.y_buffer.size() != static_cast<std::size_t>(M) * B * D ||
        state.s_buffer.size() != static_cast<std::size_t>(M) * B * D || state.x_0.size() != B * D ||
        state.grad_0.size() != B * D || state.history_head.size() != B || state.history_count.size() != B ||
        (params.scale_step && params.step_max.size() != D)) {
      err = "Buffer size mismatch in Vulkan compute_lbfgs_step";
      return false;
    }
    for (std::size_t b = 0; b < B; ++b) {
      if (state.history_head[b] < 0 || state.history_head[b] >= M ||
          state.history_count[b] < 0 || state.history_count[b] > M) {
        err = "Invalid history_head or history_count in Vulkan compute_lbfgs_step";
        return false;
      }
    }
    if (!ensure_batch_workspace(batch_size * K, err)) return false;
    if (!ensure_ik_workspace(batch_size, 1, opt_dim, K, M, err)) return false;

    state.step_direction.resize(B * D);
    state.candidates.resize(B * static_cast<std::size_t>(K) * D);

    safe_memcpy(ik_step_dir_.mapped, state.step_direction.data(), B * D * sizeof(float));
    safe_memcpy(ik_rho_.mapped, state.rho_buffer.data(), static_cast<std::size_t>(M) * B * sizeof(float));
    safe_memcpy(ik_y_.mapped, state.y_buffer.data(), static_cast<std::size_t>(M) * B * D * sizeof(float));
    safe_memcpy(ik_s_.mapped, state.s_buffer.data(), static_cast<std::size_t>(M) * B * D * sizeof(float));
    safe_memcpy(ik_exp_action_.mapped, q.data(), B * D * sizeof(float));
    safe_memcpy(ik_exp_grad_.mapped, grad_q.data(), B * D * sizeof(float));
    safe_memcpy(ik_x0_.mapped, state.x_0.data(), B * D * sizeof(float));
    safe_memcpy(ik_grad0_.mapped, state.grad_0.data(), B * D * sizeof(float));
    if (params.scale_step) {
      safe_memcpy(ik_step_max_.mapped, params.step_max.data(), D * sizeof(float));
    }
    safe_memcpy(ik_scales_.mapped, params.candidate_scales.data(), static_cast<std::size_t>(K) * sizeof(float));
    safe_memcpy(ik_beta_.mapped, beta.data(), B * sizeof(float));

    auto* ist = static_cast<std::int32_t*>(ik_int_state_.mapped);
    for (std::size_t b = 0; b < B; ++b) {
      ist[4 * B + b] = line_search_status[b];
      ist[5 * B + b] = static_cast<std::int32_t>(curvature_update_allowed[b]);
      ist[6 * B + b] = state.history_head[b];
      ist[7 * B + b] = state.history_count[b];
    }

    const LbfgsStepPushConstants pc{
        batch_size, M, opt_dim, K, params.stable_mode ? 1 : 0,
        params.use_geometric_scaling ? 1 : 0, params.scale_step ? 1 : 0, params.epsilon};

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.layout, 0, 1, &lbfgs_step_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, lbfgs_step_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!submit_and_wait(err)) return false;

    safe_memcpy(state.step_direction.data(), ik_step_dir_.mapped, B * D * sizeof(float));
    safe_memcpy(state.candidates.data(), ik_candidates_.mapped, B * static_cast<std::size_t>(K) * D * sizeof(float));
    safe_memcpy(state.rho_buffer.data(), ik_rho_.mapped, static_cast<std::size_t>(M) * B * sizeof(float));
    safe_memcpy(state.y_buffer.data(), ik_y_.mapped, static_cast<std::size_t>(M) * B * D * sizeof(float));
    safe_memcpy(state.s_buffer.data(), ik_s_.mapped, static_cast<std::size_t>(M) * B * D * sizeof(float));
    safe_memcpy(state.x_0.data(), ik_x0_.mapped, B * D * sizeof(float));
    safe_memcpy(state.grad_0.data(), ik_grad0_.mapped, B * D * sizeof(float));
    for (std::size_t b = 0; b < B; ++b) {
      state.history_head[b] = ist[6 * B + b];
      state.history_count[b] = ist[7 * B + b];
    }
    return true;
  }

  bool solve_ik_lbfgs_loop(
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
      std::string& err) override {
    const int D = artifact_.num_dof;
    const int T = artifact_.num_tool_frames;
    const int K = static_cast<int>(config.line_search_scales.size());
    const int M = config.lbfgs_history_m;
    if (batch_size <= 0 || num_seeds <= 0 || num_goalset <= 0 || D <= 0 || T <= 0 ||
        K <= 0 || K > TargetLimits::kMaxLineSearchProbes || M <= 0 || M > TargetLimits::kMaxLbfgsHistory ||
        config.lbfgs_iterations < 0) {
      err = "Invalid parameters for Vulkan solve_ik_lbfgs_loop";
      return false;
    }
    const int P = batch_size * num_seeds;
    if (seed_q.size() != static_cast<std::size_t>(P) * D ||
        goal_positions.size() != static_cast<std::size_t>(batch_size) * T * num_goalset * 3u ||
        goal_quaternions_wxyz.size() != static_cast<std::size_t>(batch_size) * T * num_goalset * 4u ||
        artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
      err = "Input buffer or artifact bounds size mismatch in Vulkan solve_ik_lbfgs_loop";
      return false;
    }
    if (!sphere_collision_mask.empty() &&
        sphere_collision_mask.size() != static_cast<std::size_t>(artifact_.num_spheres)) {
      err = "sphere_collision_mask size mismatch in Vulkan solve_ik_lbfgs_loop";
      return false;
    }
    if (config.cspace_target_weight > 0.0f &&
        artifact_.default_joint_position.size() != static_cast<std::size_t>(D)) {
      err = "Artifact missing default_joint_position for cspace_target_weight > 0";
      return false;
    }
    if (!std::isfinite(config.optimizer_collision_activation_distance) ||
        config.optimizer_collision_activation_distance < 0.0f) {
      err = "Invalid optimizer_collision_activation_distance in Vulkan solve_ik_lbfgs_loop";
      return false;
    }
    if (artifact_.num_spheres > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds TargetLimits::kMaxSelfCollisionSpheres (256)";
      return false;
    }
    const int PK = P * K;
    const bool ik_has_dense = (scene != nullptr) &&
        (!scene->data().voxel_grids.empty() || !scene->data().meshes.empty());
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ && !ik_has_dense &&
        static_cast<std::size_t>(PK) * static_cast<std::size_t>(artifact_.num_spheres) < hybrid_min_elements_) {
      return cpu_hybrid_->solve_ik_lbfgs_loop(
          seed_q, goal_positions, goal_quaternions_wxyz, batch_size, num_seeds, num_goalset,
          track_orientation, scene, sphere_collision_mask, config, out, err);
    }
    const int n_goal_poses = batch_size * T * num_goalset;
    if (!ensure_batch_workspace(PK, err)) return false;
    if (!ensure_ik_workspace(P, n_goal_poses, D, K, M, err)) return false;
    rebind_ik_descriptors();

    SceneRuntime empty_scene;
    const SceneRuntime& active_scene = (scene != nullptr) ? *scene : empty_scene;
    if (!sync_scene(active_scene, err)) return false;
    upload_sphere_mask(sphere_collision_mask);

    // Upload static-per-solve inputs once
    safe_memcpy(ws_q_.mapped, seed_q.data(), static_cast<std::size_t>(P) * D * sizeof(float));
    std::memset(ws_grad_tool_pos_.mapped, 0, static_cast<std::size_t>(PK) * T * 3u * sizeof(float));
    std::memset(ws_grad_tool_quat_.mapped, 0, static_cast<std::size_t>(PK) * T * 4u * sizeof(float));
    safe_memcpy(ik_goal_pos_.mapped, goal_positions.data(), goal_positions.size() * sizeof(float));
    safe_memcpy(ik_goal_quat_.mapped, goal_quaternions_wxyz.data(), goal_quaternions_wxyz.size() * sizeof(float));
    const std::vector<float> zero_retract(static_cast<std::size_t>(D), 0.0f);
    const float* ret_ptr = (artifact_.default_joint_position.size() == static_cast<std::size_t>(D))
                               ? artifact_.default_joint_position.data()
                               : zero_retract.data();
    safe_memcpy(ik_retract_q_.mapped, ret_ptr, static_cast<std::size_t>(D) * sizeof(float));
    std::vector<float> dof_w(static_cast<std::size_t>(D), 1.0f);
    if (!config.cspace_target_dof_weight.empty()) {
      if (config.cspace_target_dof_weight.size() != static_cast<std::size_t>(D)) {
        err = "Invalid cspace_target_dof_weight size for Vulkan solve_ik_lbfgs_loop";
        return false;
      }
      dof_w = config.cspace_target_dof_weight;
    }
    safe_memcpy(ik_dof_w_.mapped, dof_w.data(), static_cast<std::size_t>(D) * sizeof(float));
    std::vector<float> step_max(static_cast<std::size_t>(D), 0.0f);
    for (int j = 0; j < D; ++j) {
      const float range = std::fabs(artifact_.joint_position_bounds[D + j] - artifact_.joint_position_bounds[j]);
      step_max[static_cast<std::size_t>(j)] = config.lbfgs_step_scale * range;
    }
    safe_memcpy(ik_step_max_.mapped, step_max.data(), static_cast<std::size_t>(D) * sizeof(float));
    safe_memcpy(ik_scales_.mapped, config.line_search_scales.data(), static_cast<std::size_t>(K) * sizeof(float));

    const SceneData& sc = active_scene.data();
    const bool ik_scene_has_obs =
        !sc.cuboids.empty() || !sc.capsules.empty() || !sc.cylinders.empty() ||
        !sc.voxel_grids.empty() || !sc.meshes.empty();
    const bool ik_do_world = ik_scene_has_obs && config.scene_collision_weight > 0.0f;
    const float sc_w = config.check_self_collision ? config.self_collision_weight : 0.0f;
    if (!ik_do_world) {
      std::memset(ws_scene_dist_.mapped, 0, static_cast<std::size_t>(PK) * sizeof(float));
    }

    auto record_rollout = [&](std::int32_t n_eval, std::int32_t seeds_per_goal) {
      const std::uint32_t groups =
          (static_cast<std::uint32_t>(n_eval) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;
      const KinematicsPushConstants kin_pc{
          n_eval, artifact_.num_links, D, T, artifact_.num_spheres};
      const PoseCostPushConstants pose_pc{
          n_eval, T, D, num_goalset, seeds_per_goal, track_orientation ? 1 : 0,
          config.position_weight, config.orientation_weight, 0.0f, 0.0f};
      const SelfCollisionPushConstants sc_pc{
          n_eval, artifact_.num_spheres, artifact_.num_self_collision_pairs,
          static_cast<std::uint32_t>(SelfCollisionMode::kMax), sc_w};
      const SceneCollisionPushConstants scene_pc{
          n_eval, artifact_.num_spheres,
          static_cast<std::int32_t>(sc.cuboids.size()),
          static_cast<std::int32_t>(sc.capsules.size()),
          static_cast<std::int32_t>(sc.cylinders.size()),
          static_cast<std::int32_t>(sc.voxel_grids.size()),
          1u | 2u,  // accumulate=true, sum_distance=true
          config.scene_collision_weight,
          config.optimizer_collision_activation_distance};
      const KinematicsBackwardPushConstants bwd_pc{
          n_eval, artifact_.num_links, D, T, artifact_.num_spheres, artifact_.influence_word_count};
      const BoundCostPushConstants bound_pc{
          n_eval, D, 1, config.bound_weight, config.bound_activation_distance, config.cspace_target_weight};

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.layout, 0, 1, &kin_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, kin_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kin_pc), &kin_pc);
      vkCmdDispatch(cmd_, groups, 1, 1);

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pose_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pose_pipe_.layout, 0, 1, &pose_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, pose_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pose_pc), &pose_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(n_eval), 1, 1);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.layout, 0, 1, &sc_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, sc_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc_pc), &sc_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(n_eval), 1, 1);

      if (ik_do_world) {
        cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scene_pc), &scene_pc);
        vkCmdDispatch(cmd_, static_cast<std::uint32_t>(n_eval), 1, 1);
        if (!active_scene.data().meshes.empty()) {
          cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          const SceneMeshCollisionPushConstants mpc{
              n_eval, artifact_.num_spheres, static_cast<std::int32_t>(active_scene.data().meshes.size()),
              scene_pc.flags | 1u, scene_pc.weight, scene_pc.eta};
          vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.pipeline);
          vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.layout, 0, 1, &scene_mesh_pipe_.dset, 0, nullptr);
          vkCmdPushConstants(cmd_, scene_mesh_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
          vkCmdDispatch(cmd_, static_cast<std::uint32_t>(n_eval), 1, 1);
        }
      }

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.layout, 0, 1, &kin_bwd_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, kin_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bwd_pc), &bwd_pc);
      vkCmdDispatch(cmd_, groups, 1, 1);

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipe_.layout, 0, 1, &bound_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, bound_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bound_pc), &bound_pc);
      vkCmdDispatch(cmd_, groups, 1, 1);
    };

    // Single command buffer recording for the entire L-BFGS optimization!
    if (!begin_cmd(err)) return false;

    vkCmdFillBuffer(cmd_, ws_scene_dist_.buffer, 0, static_cast<VkDeviceSize>(P) * sizeof(float), 0u);
    cmd_transfer_to_compute_barrier(cmd_);

    // 1. Initial rollout at seed_q
    record_rollout(P, num_seeds);
    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

    // 2. Prepare initial L-BFGS state & initial search candidates
    const LbfgsPreparePushConstants prep_pc{P, D, K, config.lbfgs_initial_step_scale};
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_prep_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_prep_pipe_.layout, 0, 1, &lbfgs_prep_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, lbfgs_prep_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep_pc), &prep_pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(P), 1, 1);

    const LineSearchPushConstants ls_pc{
        P, D, K, static_cast<std::int32_t>(config.line_search_mode),
        config.line_search_backtracking ? 1 : 0, config.convergence_iteration,
        config.line_search_c1, config.line_search_c2,
        config.cost_delta_threshold, config.cost_relative_threshold};
    const LbfgsStepPushConstants step_pc{
        P, M, D, K, config.lbfgs_stable_mode ? 1 : 0,
        config.lbfgs_use_geometric_scaling ? 1 : 0, config.lbfgs_scale_step ? 1 : 0,
        config.lbfgs_epsilon};

    // 3. Main L-BFGS loop (fully GPU-resident, single submit for minimal Turnip overhead)
    for (int iter = 0; iter < config.lbfgs_iterations; ++iter) {
      cmd_compute_to_transfer_barrier(cmd_);
      VkBufferCopy copy_region{};
      copy_region.size = static_cast<VkDeviceSize>(PK) * D * sizeof(float);
      vkCmdCopyBuffer(cmd_, ik_candidates_.buffer, ws_q_.buffer, 1, &copy_region);
      if (ik_do_world) {
        vkCmdFillBuffer(cmd_, ws_scene_dist_.buffer, 0, static_cast<VkDeviceSize>(PK) * sizeof(float), 0u);
      }
      cmd_transfer_to_compute_barrier(cmd_);

      record_rollout(PK, num_seeds * K);
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.layout, 0, 1, &ls_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, ls_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ls_pc), &ls_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(P), 1, 1);

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.layout, 0, 1, &lbfgs_step_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, lbfgs_step_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(step_pc), &step_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(P), 1, 1);
    }

    if (!submit_and_wait(err)) return false;

    out.best_action.resize(static_cast<std::size_t>(P) * D);
    out.best_cost.resize(static_cast<std::size_t>(P));
    safe_memcpy(out.best_action.data(), ik_best_action_.mapped, static_cast<std::size_t>(P) * D * sizeof(float));
    safe_memcpy(out.best_cost.data(), ik_best_cost_.mapped, static_cast<std::size_t>(P) * sizeof(float));
    return true;
  }

  bool supports_gpu_trajopt_loop() const noexcept override { return true; }

  bool solve_trajopt_lbfgs_loop(
      const std::vector<float>& init_actions,
      const SceneRuntime* scene_rt,
      const TrajOptLbfgsLoopParams& params,
      TrajOptLbfgsLoopOutput& out,
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K_knots = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    const std::int32_t T = artifact_.num_tool_frames;
    const std::int32_t S = artifact_.num_spheres;
    const std::int32_t opt_dim = K_knots * D;
    const std::int32_t K_ls = static_cast<std::int32_t>(params.ls_params.scales.size());
    const std::int32_t M_hist = params.lbfgs_params.history_m;

    if (B <= 0 || K_knots <= 0 || H <= 1 || D <= 0 || opt_dim <= 0 ||
        K_ls <= 0 || K_ls > TargetLimits::kMaxLineSearchProbes ||
        M_hist <= 0 || M_hist > TargetLimits::kMaxLbfgsHistory ||
        params.iterations < 0) {
      err = "Invalid dimensions for Vulkan solve_trajopt_lbfgs_loop";
      return false;
    }
    if (!artifact_.has_dynamics) {
      err = "Vulkan solve_trajopt_lbfgs_loop requires dynamics/bounds artifact extension";
      return false;
    }
    const std::size_t BD = static_cast<std::size_t>(B) * static_cast<std::size_t>(D);
    if (params.start_pos.size() != BD || params.start_vel.size() != BD ||
        params.start_acc.size() != BD || params.start_jerk.size() != BD ||
        params.goal_pos.size() != BD || params.traj_dt.size() != static_cast<std::size_t>(B) ||
        params.implicit_goal.size() != static_cast<std::size_t>(B) ||
        params.lbfgs_params.step_max.size() != static_cast<std::size_t>(opt_dim)) {
      err = "Boundary/step_max buffer size mismatch in Vulkan solve_trajopt_lbfgs_loop";
      return false;
    }
    if (params.init_from_actions &&
        init_actions.size() != static_cast<std::size_t>(B) * static_cast<std::size_t>(opt_dim)) {
      err = "init_actions size mismatch in Vulkan solve_trajopt_lbfgs_loop";
      return false;
    }

    const bool do_self = params.check_self_collision && params.self_collision_weight > 0.0f;
    const bool scene_has_obs = (scene_rt != nullptr) &&
        (!scene_rt->data().cuboids.empty() || !scene_rt->data().capsules.empty() ||
         !scene_rt->data().cylinders.empty() || !scene_rt->data().voxel_grids.empty() ||
         !scene_rt->data().meshes.empty());
    const bool do_world = params.check_world_collision && scene_has_obs && params.world_collision_weight > 0.0f;

    if (do_self && S > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds shader shared memory limit (256) in solve_trajopt_lbfgs_loop";
      return false;
    }
    if (do_world) {
      if (!std::isfinite(params.world_activation_distance) || params.world_activation_distance < 0.0f) {
        err = "Invalid world_activation_distance in solve_trajopt_lbfgs_loop";
        return false;
      }
      if (!params.sphere_collision_mask.empty() &&
          params.sphere_collision_mask.size() != static_cast<std::size_t>(S)) {
        err = "sphere_collision_mask size mismatch in solve_trajopt_lbfgs_loop";
        return false;
      }
    }

    const bool scene_has_dense = (scene_rt != nullptr) &&
        (!scene_rt->data().voxel_grids.empty() || !scene_rt->data().meshes.empty());
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ && !scene_has_dense &&
        static_cast<std::size_t>(B) * static_cast<std::size_t>(K_ls) * static_cast<std::size_t>(H) < hybrid_min_elements_) {
      return cpu_hybrid_->solve_trajopt_lbfgs_loop(init_actions, scene_rt, params, out, err);
    }

    const std::int32_t BK = B * K_ls;
    const std::int32_t max_states = BK * H;
    const std::size_t max_state_dof = static_cast<std::size_t>(max_states) * static_cast<std::size_t>(D);

    if (!ensure_batch_workspace(max_states, err)) return false;
    if (!ensure_ik_workspace(B, 1, opt_dim, K_ls, M_hist, err)) return false;
    if (do_world) {
      if (!sync_scene(*scene_rt, err)) return false;
    }

    // Upload sphere collision mask & zero tool gradients once
    if (do_world) {
      std::vector<std::uint32_t> mask(static_cast<std::size_t>(S), 0xFFFFFFFFu);
      if (!params.sphere_collision_mask.empty()) mask = params.sphere_collision_mask;
      safe_memcpy(ws_sphere_mask_.mapped, mask.data(), static_cast<std::size_t>(S) * sizeof(std::uint32_t));
    }
    if (do_self || do_world) {
      std::memset(ws_grad_tool_pos_.mapped, 0, static_cast<std::size_t>(max_states) * T * 3u * sizeof(float));
      std::memset(ws_grad_tool_quat_.mapped, 0, static_cast<std::size_t>(max_states) * T * 4u * sizeof(float));
    }

    // Upload constant B-spline boundaries & L-BFGS static vectors
    std::vector<float> zero_bd(BD, 0.0f);
    std::vector<float> dof_w = params.cspace_params.cspace_target_dof_weight;
    if (dof_w.empty()) dof_w.assign(static_cast<std::size_t>(D), 1.0f);
    if (dof_w.size() != static_cast<std::size_t>(D)) {
      err = "cspace_target_dof_weight size mismatch in solve_trajopt_lbfgs_loop";
      return false;
    }
    safe_memcpy(ik_dof_w_.mapped, dof_w.data(), static_cast<std::size_t>(D) * sizeof(float));
    safe_memcpy(ik_step_max_.mapped, params.lbfgs_params.step_max.data(), static_cast<std::size_t>(opt_dim) * sizeof(float));
    safe_memcpy(ik_scales_.mapped, params.ls_params.scales.data(), static_cast<std::size_t>(K_ls) * sizeof(float));

    if (!ensure_p3_buf(0, static_cast<std::size_t>(B) * opt_dim * sizeof(float), err) ||
        !upload_p3_vec(1, params.start_pos, err) ||
        !upload_p3_vec(2, params.start_vel, err) ||
        !upload_p3_vec(3, params.start_acc, err) ||
        !upload_p3_vec(4, params.start_jerk, err) ||
        !upload_p3_vec(5, params.goal_pos, err) ||
        !upload_p3_vec(6, zero_bd, err) ||
        !ensure_p3_buf(7, static_cast<std::size_t>(BK) * sizeof(std::int32_t), err) ||
        !upload_p3_vec(8, params.traj_dt, err) ||
        !upload_p3_vec(9, params.implicit_goal, err) ||
        !ensure_p3_buf(10, static_cast<std::size_t>(BK) * sizeof(float), err) ||
        !ensure_p3_buf(11, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(12, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(13, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(14, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(15, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(16, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(17, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(18, max_state_dof * sizeof(float), err) ||
        !ensure_p3_buf(19, sizeof(CspaceParamsGpu), err) ||
        !ensure_p3_buf(20, static_cast<std::size_t>(BK) * sizeof(float), err)) {
      return false;
    }

    // Prepare CspaceParamsGpu template
    const auto& csp = params.cspace_params;
    CspaceParamsGpu gpu_p{};
    gpu_p.bound_weights_0123[0] = csp.bound_weights[0];
    gpu_p.bound_weights_0123[1] = csp.bound_weights[1];
    gpu_p.bound_weights_0123[2] = csp.bound_weights[2];
    gpu_p.bound_weights_0123[3] = csp.bound_weights[3];
    gpu_p.bound_w4_reg_012[0] = csp.bound_weights[4];
    gpu_p.bound_w4_reg_012[1] = csp.reg_weights[0];
    gpu_p.bound_w4_reg_012[2] = csp.reg_weights[1];
    gpu_p.bound_w4_reg_012[3] = csp.reg_weights[2];
    gpu_p.reg_34_act_01[0] = csp.reg_weights[3];
    gpu_p.reg_34_act_01[1] = csp.reg_weights[4];
    gpu_p.reg_34_act_01[2] = csp.activation_distance[0];
    gpu_p.reg_34_act_01[3] = csp.activation_distance[1];
    gpu_p.act_234_target_w[0] = csp.activation_distance[2];
    gpu_p.act_234_target_w[1] = csp.activation_distance[3];
    gpu_p.act_234_target_w[2] = csp.activation_distance[4];
    gpu_p.act_234_target_w[3] = csp.cspace_target_weight;
    gpu_p.non_term_flags[0] = csp.cspace_non_terminal_weight_factor;
    gpu_p.non_term_flags[1] = 0.0f;  // compute_effort = false
    gpu_p.non_term_flags[2] = 1.0f;  // write_state_grad = true
    gpu_p.non_term_flags[3] = 0.0f;  // write_effort_grad = false
    gpu_p.dims_flags[1] = H;
    gpu_p.dims_flags[2] = D;
    gpu_p.dims_flags[3] = (csp.retime_weights ? 1 : 0) | (csp.retime_regularization_weights ? 2 : 0);

    // Helper to bind & record 1 full trajectory rollout (M trajectories of horizon H)
    auto bind_rollout_dsets = [&](VkBufferHandle* knots_buf) {
      update_dset(bspline_fwd_pipe_.dset, {
          knots_buf, &p3_buf_[1], &p3_buf_[2], &p3_buf_[3], &p3_buf_[4],
          &p3_buf_[5], &p3_buf_[6], &p3_buf_[6], &p3_buf_[6],
          &p3_buf_[7], &p3_buf_[7], &p3_buf_[8], &p3_buf_[9],
          &ws_q_, &p3_buf_[11], &p3_buf_[12], &p3_buf_[13], &p3_buf_[10],
      });
      update_dset(cspace_cost_pipe_.dset, {
          &ws_q_, &p3_buf_[11], &p3_buf_[12], &p3_buf_[13], &p3_dummy_,
          &p3_buf_[20], &p3_buf_[5], &p3_buf_[7],
          &buf_joint_bounds_, &p3_vel_bounds_, &p3_acc_bounds_, &p3_jerk_bounds_, &p3_effort_bounds_,
          &ik_dof_w_,
          &p3_buf_[14], &p3_buf_[15], &p3_buf_[16], &p3_buf_[17], &p3_buf_[18], &p3_dummy_,
          &p3_buf_[19],
      });
      update_dset(bspline_bwd_pipe_.dset, {
          &p3_buf_[15], &p3_buf_[16], &p3_buf_[17], &p3_buf_[18],
          (do_self || do_world) ? &ws_grad_q_ : &p3_dummy_,
          &p3_dummy_, &p3_dummy_, &p3_dummy_,
          &p3_buf_[8], &p3_buf_[7], &p3_buf_[9], &ik_pose_grad_q_,
      });
      update_dset(cost_reduce_pipe_.dset, {
          &p3_buf_[14],
          do_world ? &ws_scene_dist_ : &p3_dummy_,
          do_self ? &ws_sc_dist_ : &p3_dummy_,
          &p3_dummy_, &p3_dummy_,
          &ik_pose_cost_,
      });
    };

    auto record_rollout = [&](std::int32_t M) {
      const std::int32_t total_states = M * H;
      const std::size_t state_dof = static_cast<std::size_t>(total_states) * static_cast<std::size_t>(D);
      const std::uint32_t bs_groups =
          (static_cast<std::uint32_t>(state_dof) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;
      const std::uint32_t state_groups =
          (static_cast<std::uint32_t>(total_states) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;
      const std::uint32_t bwd_knot_groups =
          (static_cast<std::uint32_t>(M * opt_dim) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
          TargetLimits::kPreferredWorkGroupSizeX;

      // 1. B-Spline Forward -> ws_q_, p3_buf_[11..13]
      const BSplineFwdPushConstants fwd_pc{M, H, D, K_knots};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_fwd_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_fwd_pipe_.layout, 0, 1, &bspline_fwd_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, bspline_fwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fwd_pc), &fwd_pc);
      vkCmdDispatch(cmd_, bs_groups, 1, 1);

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

      // 2. C-Space State Cost & Gradients
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cspace_cost_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cspace_cost_pipe_.layout, 0, 1, &cspace_cost_pipe_.dset, 0, nullptr);
      vkCmdDispatch(cmd_, bs_groups, 1, 1);

      // 3. FK + Self/World Collision + Kinematics Backward (only if collision active)
      if (do_self || do_world) {
        const KinematicsPushConstants kin_pc{total_states, artifact_.num_links, D, T, S};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_pipe_.layout, 0, 1, &kin_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, kin_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kin_pc), &kin_pc);
        vkCmdDispatch(cmd_, state_groups, 1, 1);

        cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        if (do_self) {
          const SelfCollisionPushConstants sc_pc{
              total_states, S, artifact_.num_self_collision_pairs,
              static_cast<std::uint32_t>(params.self_collision_mode), params.self_collision_weight};
          vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.pipeline);
          vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, sc_pipe_.layout, 0, 1, &sc_pipe_.dset, 0, nullptr);
          vkCmdPushConstants(cmd_, sc_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc_pc), &sc_pc);
          vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
          if (do_world) {
            cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          }
        }

        if (do_world) {
          const SceneData& sc = scene_rt->data();
          const std::uint32_t base_flags = (do_self ? 1u : 0u) | 2u;  // accumulate=do_self, sum_distance=true
          if (params.swept) {
            const std::uint32_t sw_flags = base_flags | (params.enable_speed_metric ? 4u : 0u);
            const SceneCollisionSweptPushConstants spc{
                M, H, S,
                static_cast<std::int32_t>(sc.cuboids.size()),
                static_cast<std::int32_t>(sc.capsules.size()),
                static_cast<std::int32_t>(sc.cylinders.size()),
                static_cast<std::int32_t>(sc.voxel_grids.size()),
                sw_flags, params.world_collision_weight, params.world_activation_distance};
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.pipeline);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_swept_pipe_.layout, 0, 1, &scene_swept_pipe_.dset, 0, nullptr);
            vkCmdPushConstants(cmd_, scene_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
            if (!sc.meshes.empty()) {
              cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
              const SceneMeshCollisionSweptPushConstants mpc{
                  M, H, S, static_cast<std::int32_t>(sc.meshes.size()),
                  sw_flags | 1u, params.world_collision_weight, params.world_activation_distance};
              vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.pipeline);
              vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_swept_pipe_.layout, 0, 1, &scene_mesh_swept_pipe_.dset, 0, nullptr);
              vkCmdPushConstants(cmd_, scene_mesh_swept_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
              vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
            }
          } else {
            const SceneCollisionPushConstants spc{
                total_states, S,
                static_cast<std::int32_t>(sc.cuboids.size()),
                static_cast<std::int32_t>(sc.capsules.size()),
                static_cast<std::int32_t>(sc.cylinders.size()),
                static_cast<std::int32_t>(sc.voxel_grids.size()),
                base_flags, params.world_collision_weight, params.world_activation_distance};
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
            vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
            if (!sc.meshes.empty()) {
              cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
              const SceneMeshCollisionPushConstants mpc{
                  total_states, S, static_cast<std::int32_t>(sc.meshes.size()),
                  base_flags | 1u, params.world_collision_weight, params.world_activation_distance};
              vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.pipeline);
              vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_mesh_pipe_.layout, 0, 1, &scene_mesh_pipe_.dset, 0, nullptr);
              vkCmdPushConstants(cmd_, scene_mesh_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
              vkCmdDispatch(cmd_, static_cast<std::uint32_t>(total_states), 1, 1);
            }
          }
        }

        cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

        const KinematicsBackwardPushConstants bwd_pc{
            total_states, artifact_.num_links, D, T, S, artifact_.influence_word_count};
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, kin_bwd_pipe_.layout, 0, 1, &kin_bwd_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, kin_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bwd_pc), &bwd_pc);
        vkCmdDispatch(cmd_, state_groups, 1, 1);
      }

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

      // 4. B-Spline Backward -> ik_pose_grad_q_
      const BSplineBwdPushConstants bsb_pc{
          M, H - 1, D, K_knots, (do_self || do_world) ? 1u : 0u, 0u};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_bwd_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_bwd_pipe_.layout, 0, 1, &bspline_bwd_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, bspline_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bsb_pc), &bsb_pc);
      vkCmdDispatch(cmd_, bwd_knot_groups, 1, 1);

      // 5. TrajOpt Cost Reduce -> ik_pose_cost_
      const CostReducePushConstants cr_pc{
          M, H, D, T, do_world ? 1u : 0u, do_self ? 1u : 0u, 0u};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cost_reduce_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cost_reduce_pipe_.layout, 0, 1, &cost_reduce_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, cost_reduce_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cr_pc), &cr_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(M), 1, 1);
    };

    // --- Submit #1: Optional init_actions evaluation + lbfgs_prepare ---
    if (params.init_from_actions) {
      std::vector<std::int32_t> saved_hist_head, saved_hist_count;
      if (!params.clear_history) {
        saved_hist_head.resize(static_cast<std::size_t>(B));
        saved_hist_count.resize(static_cast<std::size_t>(B));
        const auto* ist = static_cast<const std::int32_t*>(ik_int_state_.mapped);
        for (std::int32_t b = 0; b < B; ++b) {
          saved_hist_head[static_cast<std::size_t>(b)] = ist[6 * B + b];
          saved_hist_count[static_cast<std::size_t>(b)] = ist[7 * B + b];
        }
      } else {
        std::memset(ik_rho_.mapped, 0, static_cast<std::size_t>(M_hist) * B * sizeof(float));
        std::memset(ik_y_.mapped, 0, static_cast<std::size_t>(M_hist) * B * opt_dim * sizeof(float));
        std::memset(ik_s_.mapped, 0, static_cast<std::size_t>(M_hist) * B * opt_dim * sizeof(float));
      }

      safe_memcpy(p3_buf_[0].mapped, init_actions.data(), static_cast<std::size_t>(B) * opt_dim * sizeof(float));
      std::vector<std::int32_t> init_map(static_cast<std::size_t>(B));
      for (std::int32_t b = 0; b < B; ++b) init_map[static_cast<std::size_t>(b)] = b;
      safe_memcpy(p3_buf_[7].mapped, init_map.data(), static_cast<std::size_t>(B) * sizeof(std::int32_t));
      safe_memcpy(p3_buf_[20].mapped, params.traj_dt.data(), static_cast<std::size_t>(B) * sizeof(float));
      if (do_world && params.swept && params.enable_speed_metric) {
        safe_memcpy(ws_swept_speed_dt_.mapped, params.traj_dt.data(), static_cast<std::size_t>(B) * sizeof(float));
      }
      gpu_p.dims_flags[0] = B;
      std::memcpy(p3_buf_[19].mapped, &gpu_p, sizeof(CspaceParamsGpu));

      bind_rollout_dsets(&p3_buf_[0]);
      update_dset(lbfgs_prep_pipe_.dset, {
          &p3_buf_[0], &ik_pose_cost_, &ik_pose_grad_q_, &ik_step_max_, &ik_scales_,
          &ik_best_cost_, &ik_best_action_, &ik_exp_cost_, &ik_exp_action_, &ik_exp_grad_,
          &ik_x0_, &ik_grad0_, &ik_step_dir_, &ik_candidates_, &ik_int_state_, &ik_beta_,
      });

      if (!begin_cmd(err)) return false;
      if (do_world) {
        vkCmdFillBuffer(cmd_, ws_scene_dist_.buffer, 0, static_cast<VkDeviceSize>(B) * H * sizeof(float), 0u);
        cmd_transfer_to_compute_barrier(cmd_);
      }
      record_rollout(B);
      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT);

      const LbfgsPreparePushConstants prep_pc{B, opt_dim, K_ls, params.lbfgs_initial_step_scale};
      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_prep_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_prep_pipe_.layout, 0, 1, &lbfgs_prep_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, lbfgs_prep_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep_pc), &prep_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(B), 1, 1);
      if (!submit_and_wait(err)) return false;

      if (!params.clear_history) {
        auto* ist = static_cast<std::int32_t*>(ik_int_state_.mapped);
        for (std::int32_t b = 0; b < B; ++b) {
          ist[6 * B + b] = saved_hist_head[static_cast<std::size_t>(b)];
          ist[7 * B + b] = saved_hist_count[static_cast<std::size_t>(b)];
        }
      }
    }

    // --- Submit #2: ALL L-BFGS iterations in ONE GPU-resident Command Buffer ---
    if (params.iterations > 0) {
      std::vector<std::int32_t> cand_map(static_cast<std::size_t>(BK));
      std::vector<float> cand_dt(static_cast<std::size_t>(BK));
      for (std::int32_t b = 0; b < B; ++b) {
        for (std::int32_t k = 0; k < K_ls; ++k) {
          const std::size_t idx = static_cast<std::size_t>(b * K_ls + k);
          cand_map[idx] = b;
          cand_dt[idx] = params.traj_dt[static_cast<std::size_t>(b)];
        }
      }
      safe_memcpy(p3_buf_[7].mapped, cand_map.data(), static_cast<std::size_t>(BK) * sizeof(std::int32_t));
      safe_memcpy(p3_buf_[20].mapped, cand_dt.data(), static_cast<std::size_t>(BK) * sizeof(float));
      if (do_world && params.swept && params.enable_speed_metric) {
        safe_memcpy(ws_swept_speed_dt_.mapped, cand_dt.data(), static_cast<std::size_t>(BK) * sizeof(float));
      }
      gpu_p.dims_flags[0] = BK;
      std::memcpy(p3_buf_[19].mapped, &gpu_p, sizeof(CspaceParamsGpu));

      bind_rollout_dsets(&ik_candidates_);
      update_dset(ls_pipe_.dset, {
          &ik_best_cost_, &ik_best_action_, &ik_exp_cost_, &ik_exp_action_, &ik_exp_grad_,
          &ik_sel_cost_, &ik_sel_action_, &ik_sel_grad_,
          &ik_pose_cost_, &ik_candidates_, &ik_pose_grad_q_,
          &ik_step_dir_, &ik_scales_, &ik_int_state_, &ik_beta_,
      });
      VkBufferHandle* lbfgs_act = params.use_exploration_for_lbfgs ? &ik_exp_action_ : &ik_sel_action_;
      VkBufferHandle* lbfgs_grd = params.use_exploration_for_lbfgs ? &ik_exp_grad_ : &ik_sel_grad_;
      update_dset(lbfgs_step_pipe_.dset, {
          &ik_step_dir_, &ik_rho_, &ik_y_, &ik_s_,
          lbfgs_act, lbfgs_grd, &ik_x0_, &ik_grad0_,
          &ik_step_max_, &ik_int_state_, &ik_scales_, &ik_beta_, &ik_candidates_,
      });

      const LineSearchPushConstants ls_pc{
          B, opt_dim, K_ls, static_cast<std::int32_t>(params.ls_params.mode),
          params.ls_params.backtracking ? 1 : 0, params.ls_params.convergence_iteration,
          params.ls_params.c_1, params.ls_params.c_2,
          params.ls_params.cost_delta_threshold, params.ls_params.cost_relative_threshold};
      const LbfgsStepPushConstants step_pc{
          B, M_hist, opt_dim, K_ls, params.lbfgs_params.stable_mode ? 1 : 0,
          params.lbfgs_params.use_geometric_scaling ? 1 : 0, params.lbfgs_params.scale_step ? 1 : 0,
          params.lbfgs_params.epsilon};

      if (!begin_cmd(err)) return false;
      for (std::int32_t iter = 0; iter < params.iterations; ++iter) {
        if (do_world) {
          if (iter > 0) {
            cmd_compute_to_transfer_barrier(cmd_);
          }
          vkCmdFillBuffer(cmd_, ws_scene_dist_.buffer, 0, static_cast<VkDeviceSize>(BK) * H * sizeof(float), 0u);
          cmd_transfer_to_compute_barrier(cmd_);
        } else if (iter > 0) {
          cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        record_rollout(BK);
        cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.pipeline);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, ls_pipe_.layout, 0, 1, &ls_pipe_.dset, 0, nullptr);
        vkCmdPushConstants(cmd_, ls_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ls_pc), &ls_pc);
        vkCmdDispatch(cmd_, static_cast<std::uint32_t>(B), 1, 1);

        if (!(params.skip_last_lbfgs_step && (iter + 1 == params.iterations))) {
          cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

          vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.pipeline);
          vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, lbfgs_step_pipe_.layout, 0, 1, &lbfgs_step_pipe_.dset, 0, nullptr);
          vkCmdPushConstants(cmd_, lbfgs_step_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(step_pc), &step_pc);
          vkCmdDispatch(cmd_, static_cast<std::uint32_t>(B), 1, 1);
        }
      }
      if (!submit_and_wait(err)) return false;
    }

    out.best_action.resize(static_cast<std::size_t>(B) * opt_dim);
    out.best_cost.resize(static_cast<std::size_t>(B));
    safe_memcpy(out.best_action.data(), ik_best_action_.mapped, static_cast<std::size_t>(B) * opt_dim * sizeof(float));
    safe_memcpy(out.best_cost.data(), ik_best_cost_.mapped, static_cast<std::size_t>(B) * sizeof(float));
    return true;
  }

  bool compute_bspline_forward(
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
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    if (params.degree != 3 || B <= 0 || K <= 0 || H <= 1 || D <= 0) {
      err = "Vulkan compute_bspline_forward: invalid dimensions or unsupported degree";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ &&
        static_cast<std::size_t>(B) * static_cast<std::size_t>(H) * static_cast<std::size_t>(D) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_bspline_forward(
          u_knots, start_pos, start_vel, start_acc, start_jerk,
          goal_pos, goal_vel, goal_acc, goal_jerk, start_idx, goal_idx, traj_dt, use_implicit_goal, params, out, err);
    }
    const std::size_t expected_u = static_cast<std::size_t>(B) * K * D;
    if (u_knots.size() != expected_u || start_idx.size() != static_cast<std::size_t>(B) ||
        goal_idx.size() != static_cast<std::size_t>(B) ||
        start_pos.size() < static_cast<std::size_t>(D) ||
        goal_pos.size() < static_cast<std::size_t>(D) ||
        traj_dt.empty() || use_implicit_goal.empty()) {
      err = "Vulkan compute_bspline_forward: input buffer size mismatch";
      return false;
    }
    if ((!start_vel.empty() && start_vel.size() != start_pos.size()) ||
        (!start_acc.empty() && start_acc.size() != start_pos.size()) ||
        (!start_jerk.empty() && start_jerk.size() != start_pos.size()) ||
        (!goal_vel.empty() && goal_vel.size() != goal_pos.size()) ||
        (!goal_acc.empty() && goal_acc.size() != goal_pos.size()) ||
        (!goal_jerk.empty() && goal_jerk.size() != goal_pos.size())) {
      err = "Vulkan compute_bspline_forward: boundary derivative size mismatch";
      return false;
    }
    for (std::int32_t b = 0; b < B; ++b) {
      if (start_idx[b] < 0 || static_cast<std::size_t>((start_idx[b] + 1) * D) > start_pos.size() ||
          goal_idx[b] < 0 || static_cast<std::size_t>((goal_idx[b] + 1) * D) > goal_pos.size() ||
          static_cast<std::size_t>(goal_idx[b]) >= traj_dt.size() ||
          static_cast<std::size_t>(goal_idx[b]) >= use_implicit_goal.size()) {
        err = "Vulkan compute_bspline_forward: start_idx/goal_idx out of bounds";
        return false;
      }
    }
    const std::size_t zero_state_sz = start_pos.size();
    std::vector<float> zero_s;
    const auto& sv = start_vel.empty() ? (zero_s.assign(zero_state_sz, 0.0f), zero_s) : start_vel;
    const auto& sa = start_acc.empty() ? (zero_s.assign(zero_state_sz, 0.0f), zero_s) : start_acc;
    const auto& sj = start_jerk.empty() ? (zero_s.assign(zero_state_sz, 0.0f), zero_s) : start_jerk;
    std::vector<float> zero_g;
    const auto& gv = goal_vel.empty() ? (zero_g.assign(goal_pos.size(), 0.0f), zero_g) : goal_vel;
    const auto& ga = goal_acc.empty() ? (zero_g.assign(goal_pos.size(), 0.0f), zero_g) : goal_acc;
    const auto& gj = goal_jerk.empty() ? (zero_g.assign(goal_pos.size(), 0.0f), zero_g) : goal_jerk;

    const std::size_t out_sz = static_cast<std::size_t>(B) * H * D;
    if (!upload_p3_vec(0, u_knots, err) ||
        !upload_p3_vec(1, start_pos, err) ||
        !upload_p3_vec(2, sv, err) ||
        !upload_p3_vec(3, sa, err) ||
        !upload_p3_vec(4, sj, err) ||
        !upload_p3_vec(5, goal_pos, err) ||
        !upload_p3_vec(6, gv, err) ||
        !upload_p3_vec(7, ga, err) ||
        !upload_p3_vec(8, gj, err) ||
        !upload_p3_vec(9, start_idx, err) ||
        !upload_p3_vec(10, goal_idx, err) ||
        !upload_p3_vec(11, traj_dt, err) ||
        !upload_p3_vec(12, use_implicit_goal, err) ||
        !ensure_p3_buf(13, out_sz * sizeof(float), err) ||
        !ensure_p3_buf(14, out_sz * sizeof(float), err) ||
        !ensure_p3_buf(15, out_sz * sizeof(float), err) ||
        !ensure_p3_buf(16, out_sz * sizeof(float), err) ||
        !ensure_p3_buf(17, static_cast<std::size_t>(B) * sizeof(float), err)) {
      return false;
    }

    update_dset(bspline_fwd_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3], &p3_buf_[4],
        &p3_buf_[5], &p3_buf_[6], &p3_buf_[7], &p3_buf_[8], &p3_buf_[9],
        &p3_buf_[10], &p3_buf_[11], &p3_buf_[12], &p3_buf_[13], &p3_buf_[14],
        &p3_buf_[15], &p3_buf_[16], &p3_buf_[17],
    });

    const BSplineFwdPushConstants pc{B, H, D, K};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(out_sz) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_fwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_fwd_pipe_.layout, 0, 1, &bspline_fwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, bspline_fwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.position.resize(out_sz);
    out.velocity.resize(out_sz);
    out.acceleration.resize(out_sz);
    out.jerk.resize(out_sz);
    out.out_dt.resize(static_cast<std::size_t>(B));
    safe_memcpy(out.position.data(), p3_buf_[13].mapped, out_sz * sizeof(float));
    safe_memcpy(out.velocity.data(), p3_buf_[14].mapped, out_sz * sizeof(float));
    safe_memcpy(out.acceleration.data(), p3_buf_[15].mapped, out_sz * sizeof(float));
    safe_memcpy(out.jerk.data(), p3_buf_[16].mapped, out_sz * sizeof(float));
    safe_memcpy(out.out_dt.data(), p3_buf_[17].mapped, static_cast<std::size_t>(B) * sizeof(float));
    return true;
  }

  bool compute_bspline_backward(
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
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    const std::size_t state_sz = static_cast<std::size_t>(B) * H * D;
    if (params.degree != 3 || B <= 0 || K <= 0 || H <= 1 || D <= 0 ||
        grad_pos.size() != state_sz || grad_vel.size() != state_sz ||
        grad_acc.size() != state_sz || grad_jerk.size() != state_sz ||
        dt_idx.size() != static_cast<std::size_t>(B) ||
        traj_dt.empty() || use_implicit_goal.empty()) {
      err = "Vulkan compute_bspline_backward: invalid dimensions";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ && state_sz < hybrid_min_elements_) {
      return cpu_hybrid_->compute_bspline_backward(
          grad_pos, grad_vel, grad_acc, grad_jerk, coll_joint_grad,
          effort_grad_pos, effort_grad_vel, effort_grad_acc, traj_dt, dt_idx, use_implicit_goal, params, out, err);
    }
    for (std::int32_t b = 0; b < B; ++b) {
      if (dt_idx[b] < 0 || static_cast<std::size_t>(dt_idx[b]) >= traj_dt.size() ||
          static_cast<std::size_t>(dt_idx[b]) >= use_implicit_goal.size()) {
        err = "Vulkan compute_bspline_backward: dt_idx out of bounds";
        return false;
      }
    }
    const bool use_coll = !coll_joint_grad.empty();
    if (use_coll && coll_joint_grad.size() != state_sz) {
      err = "Vulkan compute_bspline_backward: coll_joint_grad size mismatch";
      return false;
    }
    if (params.use_effort &&
        (effort_grad_pos.size() != state_sz || effort_grad_vel.size() != state_sz ||
         effort_grad_acc.size() != state_sz)) {
      err = "Vulkan compute_bspline_backward: effort grad size mismatch";
      return false;
    }

    const std::size_t out_sz = static_cast<std::size_t>(B) * K * D;
    if (!upload_p3_vec(0, grad_pos, err) ||
        !upload_p3_vec(1, grad_vel, err) ||
        !upload_p3_vec(2, grad_acc, err) ||
        !upload_p3_vec(3, grad_jerk, err) ||
        !upload_p3_vec(8, traj_dt, err) ||
        !upload_p3_vec(9, dt_idx, err) ||
        !upload_p3_vec(10, use_implicit_goal, err) ||
        !ensure_p3_buf(11, out_sz * sizeof(float), err)) {
      return false;
    }
    if (use_coll && !upload_p3_vec(4, coll_joint_grad, err)) return false;
    if (params.use_effort) {
      if (!upload_p3_vec(5, effort_grad_pos, err) ||
          !upload_p3_vec(6, effort_grad_vel, err) ||
          !upload_p3_vec(7, effort_grad_acc, err)) {
        return false;
      }
    }

    update_dset(bspline_bwd_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3],
        use_coll ? &p3_buf_[4] : &p3_dummy_,
        params.use_effort ? &p3_buf_[5] : &p3_dummy_,
        params.use_effort ? &p3_buf_[6] : &p3_dummy_,
        params.use_effort ? &p3_buf_[7] : &p3_dummy_,
        &p3_buf_[8], &p3_buf_[9], &p3_buf_[10], &p3_buf_[11],
    });

    const BSplineBwdPushConstants pc{
        B, H - 1, D, K, use_coll ? 1u : 0u, params.use_effort ? 1u : 0u};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(out_sz) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_bwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_bwd_pipe_.layout, 0, 1, &bspline_bwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, bspline_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.grad_knots.resize(out_sz);
    safe_memcpy(out.grad_knots.data(), p3_buf_[11].mapped, out_sz * sizeof(float));
    return true;
  }

  bool compute_bspline_time_scaled_dt(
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
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    if (params.degree != 3 || B <= 0 || K <= 0 || H <= 1 || D <= 0 ||
        u_knots.size() != static_cast<std::size_t>(B) * K * D ||
        start_idx.size() != static_cast<std::size_t>(B) ||
        goal_idx.size() != static_cast<std::size_t>(B) ||
        start_pos.size() < static_cast<std::size_t>(D) ||
        goal_pos.size() < static_cast<std::size_t>(D) ||
        traj_dt.empty() || use_implicit_goal.empty() ||
        max_velocity.size() != static_cast<std::size_t>(D) ||
        max_acceleration.size() != static_cast<std::size_t>(D) ||
        max_jerk.size() != static_cast<std::size_t>(D)) {
      err = "Vulkan compute_bspline_time_scaled_dt: invalid dimensions";
      return false;
    }
    if ((!start_vel.empty() && start_vel.size() != start_pos.size()) ||
        (!start_acc.empty() && start_acc.size() != start_pos.size()) ||
        (!start_jerk.empty() && start_jerk.size() != start_pos.size()) ||
        (!goal_vel.empty() && goal_vel.size() != goal_pos.size()) ||
        (!goal_acc.empty() && goal_acc.size() != goal_pos.size()) ||
        (!goal_jerk.empty() && goal_jerk.size() != goal_pos.size())) {
      err = "Vulkan compute_bspline_time_scaled_dt: boundary derivative size mismatch";
      return false;
    }
    for (std::int32_t b = 0; b < B; ++b) {
      if (start_idx[b] < 0 || static_cast<std::size_t>((start_idx[b] + 1) * D) > start_pos.size() ||
          goal_idx[b] < 0 || static_cast<std::size_t>((goal_idx[b] + 1) * D) > goal_pos.size() ||
          static_cast<std::size_t>(goal_idx[b]) >= traj_dt.size() ||
          static_cast<std::size_t>(goal_idx[b]) >= use_implicit_goal.size()) {
        err = "Vulkan compute_bspline_time_scaled_dt: start_idx/goal_idx out of bounds";
        return false;
      }
    }
    std::vector<float> zero_s(start_pos.size(), 0.0f);
    std::vector<float> zero_g(goal_pos.size(), 0.0f);
    const std::size_t out_sz = static_cast<std::size_t>(B) * H;
    if (!upload_p3_vec(0, u_knots, err) ||
        !upload_p3_vec(1, start_pos, err) ||
        !upload_p3_vec(2, start_vel.empty() ? zero_s : start_vel, err) ||
        !upload_p3_vec(3, start_acc.empty() ? zero_s : start_acc, err) ||
        !upload_p3_vec(4, start_jerk.empty() ? zero_s : start_jerk, err) ||
        !upload_p3_vec(5, goal_pos, err) ||
        !upload_p3_vec(6, goal_vel.empty() ? zero_g : goal_vel, err) ||
        !upload_p3_vec(7, goal_acc.empty() ? zero_g : goal_acc, err) ||
        !upload_p3_vec(8, goal_jerk.empty() ? zero_g : goal_jerk, err) ||
        !upload_p3_vec(9, start_idx, err) ||
        !upload_p3_vec(10, goal_idx, err) ||
        !upload_p3_vec(11, traj_dt, err) ||
        !upload_p3_vec(12, use_implicit_goal, err) ||
        !upload_p3_vec(13, max_velocity, err) ||
        !upload_p3_vec(14, max_acceleration, err) ||
        !upload_p3_vec(15, max_jerk, err) ||
        !ensure_p3_buf(16, out_sz * sizeof(float), err)) {
      return false;
    }

    update_dset(bspline_dt_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3], &p3_buf_[4],
        &p3_buf_[5], &p3_buf_[6], &p3_buf_[7], &p3_buf_[8], &p3_buf_[9],
        &p3_buf_[10], &p3_buf_[11], &p3_buf_[12], &p3_buf_[13], &p3_buf_[14],
        &p3_buf_[15], &p3_buf_[16],
    });

    const BSplineDtPushConstants pc{B, H, D, K, params.epsilon, params.minimum_dt, params.maximum_dt};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(out_sz) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_dt_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, bspline_dt_pipe_.layout, 0, 1, &bspline_dt_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, bspline_dt_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out_dt_per_step.resize(out_sz);
    safe_memcpy(out_dt_per_step.data(), p3_buf_[16].mapped, out_sz * sizeof(float));
    return true;
  }

  bool compute_cspace_state_cost(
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
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t H = params.horizon;
    const std::int32_t D = artifact_.num_dof;
    const std::size_t total = static_cast<std::size_t>(B) * H * D;
    if (B <= 0 || H <= 0 || D <= 0 || pos.size() != total || vel.size() != total ||
        acc.size() != total || jerk.size() != total || state_dt.size() != static_cast<std::size_t>(B)) {
      err = "Vulkan compute_cspace_state_cost: invalid dimensions";
      return false;
    }
    if (!artifact_.has_dynamics) {
      err = "Vulkan compute_cspace_state_cost: artifact missing dynamics/bounds extension";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ && total < hybrid_min_elements_) {
      return cpu_hybrid_->compute_cspace_state_cost(
          pos, vel, acc, jerk, effort, state_dt, target_joint_pos, target_idx, params, out, err);
    }
    if (params.compute_effort && effort.size() != total) {
      err = "Vulkan compute_cspace_state_cost: effort buffer size mismatch";
      return false;
    }
    if (!params.cspace_target_dof_weight.empty() &&
        params.cspace_target_dof_weight.size() != static_cast<std::size_t>(D)) {
      err = "Vulkan compute_cspace_state_cost: cspace_target_dof_weight size mismatch";
      return false;
    }
    if (!target_idx.empty() && target_idx.size() != static_cast<std::size_t>(B)) {
      err = "Vulkan compute_cspace_state_cost: target_idx size mismatch";
      return false;
    }
    if (!target_joint_pos.empty() && target_joint_pos.size() < static_cast<std::size_t>(D)) {
      err = "Vulkan compute_cspace_state_cost: target_joint_pos size too small";
      return false;
    }
    if (!target_joint_pos.empty() && !target_idx.empty()) {
      for (std::int32_t b = 0; b < B; ++b) {
        if (target_idx[b] < 0 || static_cast<std::size_t>((target_idx[b] + 1) * D) > target_joint_pos.size()) {
          err = "Vulkan compute_cspace_state_cost: target_idx out of bounds";
          return false;
        }
      }
    }

    std::vector<float> dof_w = params.cspace_target_dof_weight;
    if (dof_w.empty()) dof_w.assign(static_cast<std::size_t>(D), 1.0f);
    std::vector<float> dummy_target(static_cast<std::size_t>(D), 0.0f);
    std::vector<std::int32_t> dummy_tidx(static_cast<std::size_t>(B), 0);

    CspaceParamsGpu gpu_p{};
    gpu_p.bound_weights_0123[0] = params.bound_weights[0];
    gpu_p.bound_weights_0123[1] = params.bound_weights[1];
    gpu_p.bound_weights_0123[2] = params.bound_weights[2];
    gpu_p.bound_weights_0123[3] = params.bound_weights[3];
    gpu_p.bound_w4_reg_012[0] = params.bound_weights[4];
    gpu_p.bound_w4_reg_012[1] = params.reg_weights[0];
    gpu_p.bound_w4_reg_012[2] = params.reg_weights[1];
    gpu_p.bound_w4_reg_012[3] = params.reg_weights[2];
    gpu_p.reg_34_act_01[0] = params.reg_weights[3];
    gpu_p.reg_34_act_01[1] = params.reg_weights[4];
    gpu_p.reg_34_act_01[2] = params.activation_distance[0];
    gpu_p.reg_34_act_01[3] = params.activation_distance[1];
    gpu_p.act_234_target_w[0] = params.activation_distance[2];
    gpu_p.act_234_target_w[1] = params.activation_distance[3];
    gpu_p.act_234_target_w[2] = params.activation_distance[4];
    const bool has_cspace_target =
        params.cspace_target_weight > 0.0f && !target_joint_pos.empty() && !target_idx.empty();
    gpu_p.act_234_target_w[3] = has_cspace_target ? params.cspace_target_weight : 0.0f;
    gpu_p.non_term_flags[0] = params.cspace_non_terminal_weight_factor;
    gpu_p.non_term_flags[1] = params.compute_effort ? 1.0f : 0.0f;
    gpu_p.non_term_flags[2] = params.write_state_grad ? 1.0f : 0.0f;
    gpu_p.non_term_flags[3] = params.write_effort_grad ? 1.0f : 0.0f;
    gpu_p.dims_flags[0] = B;
    gpu_p.dims_flags[1] = H;
    gpu_p.dims_flags[2] = D;
    gpu_p.dims_flags[3] = (params.retime_weights ? 1 : 0) | (params.retime_regularization_weights ? 2 : 0);

    if (!upload_p3_vec(0, pos, err) ||
        !upload_p3_vec(1, vel, err) ||
        !upload_p3_vec(2, acc, err) ||
        !upload_p3_vec(3, jerk, err) ||
        !upload_p3_vec(5, state_dt, err) ||
        !upload_p3_vec(6, has_cspace_target ? target_joint_pos : dummy_target, err) ||
        !upload_p3_vec(7, has_cspace_target ? target_idx : dummy_tidx, err) ||
        !upload_p3_vec(13, dof_w, err) ||
        !ensure_p3_buf(14, total * sizeof(float), err) ||
        !ensure_p3_buf(15, params.write_state_grad ? total * sizeof(float) : 16u, err) ||
        !ensure_p3_buf(16, params.write_state_grad ? total * sizeof(float) : 16u, err) ||
        !ensure_p3_buf(17, params.write_state_grad ? total * sizeof(float) : 16u, err) ||
        !ensure_p3_buf(18, params.write_state_grad ? total * sizeof(float) : 16u, err) ||
        !ensure_p3_buf(19, params.write_effort_grad ? total * sizeof(float) : 16u, err) ||
        !ensure_p3_buf(20, sizeof(CspaceParamsGpu), err)) {
      return false;
    }
    if (params.compute_effort && !upload_p3_vec(4, effort, err)) return false;
    std::memcpy(p3_buf_[20].mapped, &gpu_p, sizeof(CspaceParamsGpu));

    update_dset(cspace_cost_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3],
        params.compute_effort ? &p3_buf_[4] : &p3_dummy_,
        &p3_buf_[5], &p3_buf_[6], &p3_buf_[7],
        &buf_joint_bounds_, &p3_vel_bounds_, &p3_acc_bounds_, &p3_jerk_bounds_, &p3_effort_bounds_,
        &p3_buf_[13], &p3_buf_[14], &p3_buf_[15], &p3_buf_[16], &p3_buf_[17], &p3_buf_[18], &p3_buf_[19],
        &p3_buf_[20],
    });

    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(total) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cspace_cost_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cspace_cost_pipe_.layout, 0, 1, &cspace_cost_pipe_.dset, 0, nullptr);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.cost.resize(total);
    safe_memcpy(out.cost.data(), p3_buf_[14].mapped, total * sizeof(float));
    if (params.write_state_grad) {
      out.grad_pos.resize(total);
      out.grad_vel.resize(total);
      out.grad_acc.resize(total);
      out.grad_jerk.resize(total);
      safe_memcpy(out.grad_pos.data(), p3_buf_[15].mapped, total * sizeof(float));
      safe_memcpy(out.grad_vel.data(), p3_buf_[16].mapped, total * sizeof(float));
      safe_memcpy(out.grad_acc.data(), p3_buf_[17].mapped, total * sizeof(float));
      safe_memcpy(out.grad_jerk.data(), p3_buf_[18].mapped, total * sizeof(float));
    }
    if (params.write_effort_grad) {
      out.grad_tau.resize(total);
      safe_memcpy(out.grad_tau.data(), p3_buf_[19].mapped, total * sizeof(float));
    }
    return true;
  }

  bool compute_rnea_forward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& qdd,
      std::int32_t batch_size,
      bool save_for_backward,
      std::vector<float>* forward_cache_out,
      RneaOutput& out,
      std::string& err) override {
    if (!artifact_.has_dynamics) {
      err = "Vulkan compute_rnea_forward: artifact has no dynamics tensors loaded";
      return false;
    }
    const std::int32_t D = artifact_.num_dof;
    const std::int32_t L = artifact_.num_links;
    if (batch_size <= 0 || L > TargetLimits::kMaxDynamicsLinks ||
        q.size() != static_cast<std::size_t>(batch_size) * D ||
        qd.size() != static_cast<std::size_t>(batch_size) * D ||
        qdd.size() != static_cast<std::size_t>(batch_size) * D) {
      err = "Vulkan compute_rnea_forward: invalid dimensions";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(L) < std::max<std::size_t>(hybrid_min_elements_, 262144u)) {
      return cpu_hybrid_->compute_rnea_forward(
          q, qd, qdd, batch_size, save_for_backward, forward_cache_out, out, err);
    }
    const std::size_t out_sz = static_cast<std::size_t>(batch_size) * D;
    const std::size_t cache_sz = save_for_backward ? static_cast<std::size_t>(batch_size) * L * 20u : 4u;
    if (!upload_p3_vec(0, q, err) ||
        !upload_p3_vec(1, qd, err) ||
        !upload_p3_vec(2, qdd, err) ||
        !ensure_p3_buf(11, out_sz * sizeof(float), err) ||
        !ensure_p3_buf(12, cache_sz * sizeof(float), err)) {
      return false;
    }

    update_dset(rnea_fwd_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2],
        &buf_fixed_transforms_, &p3_link_masses_com_, &p3_link_inertias_,
        &buf_joint_map_type_, &buf_joint_map_, &buf_link_map_, &buf_joint_offset_map_,
        &p3_gravity_, &p3_buf_[11], &p3_buf_[12],
    });

    const RneaFwdPushConstants pc{batch_size, L, D, save_for_backward ? 1u : 0u};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rnea_fwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rnea_fwd_pipe_.layout, 0, 1, &rnea_fwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, rnea_fwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.tau.resize(out_sz);
    safe_memcpy(out.tau.data(), p3_buf_[11].mapped, out_sz * sizeof(float));
    if (save_for_backward && forward_cache_out != nullptr) {
      forward_cache_out->resize(cache_sz);
      safe_memcpy(forward_cache_out->data(), p3_buf_[12].mapped, cache_sz * sizeof(float));
    }
    return true;
  }

  bool update_dynamics_inertial(
      const std::vector<float>& link_masses_com,
      const std::vector<float>& link_inertias,
      std::string& err) override {
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    if (link_masses_com.size() != L * 4u || link_inertias.size() != L * 8u) {
      err = "Vulkan update_dynamics_inertial: size mismatch";
      return false;
    }
    artifact_.link_masses_com = link_masses_com;
    artifact_.link_inertias = link_inertias;
    artifact_.has_dynamics = true;
    if (p3_link_masses_com_.mapped == nullptr || p3_link_inertias_.mapped == nullptr) {
      if (!upload_dynamics_buffers(err)) return false;
    } else {
      std::memcpy(p3_link_masses_com_.mapped, link_masses_com.data(), link_masses_com.size() * sizeof(float));
      std::memcpy(p3_link_inertias_.mapped, link_inertias.data(), link_inertias.size() * sizeof(float));
    }
    if (cpu_hybrid_) {
      if (!cpu_hybrid_->update_dynamics_inertial(link_masses_com, link_inertias, err)) return false;
    }
    return true;
  }

  bool update_link_spheres(
      const std::vector<float>& link_spheres,
      std::string& err) override {
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (link_spheres.size() != S * 4u) {
      err = "Vulkan update_link_spheres: size mismatch";
      return false;
    }
    artifact_.link_spheres = link_spheres;
    if (!link_spheres.empty()) {
      if (buf_link_spheres_.mapped == nullptr) {
        err = "Vulkan update_link_spheres: link spheres buffer not mapped";
        return false;
      }
      std::memcpy(buf_link_spheres_.mapped, link_spheres.data(), link_spheres.size() * sizeof(float));
    }
    if (cpu_hybrid_) {
      if (!cpu_hybrid_->update_link_spheres(link_spheres, err)) return false;
    }
    return true;
  }

  bool compute_trajopt_cost_reduce(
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
      std::string& err) override {
    const std::int32_t D = artifact_.num_dof;
    if (batch_size <= 0 || horizon <= 0 ||
        cspace_cost.size() != static_cast<std::size_t>(batch_size) * horizon * D) {
      err = "Vulkan compute_trajopt_cost_reduce: invalid dimensions";
      return false;
    }
    if (hybrid_min_elements_ > 0 && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(horizon) * static_cast<std::size_t>(D) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_trajopt_cost_reduce(
          cspace_cost, world_coll_cost, self_coll_cost, pose_pos_cost, pose_rot_cost,
          batch_size, horizon, num_tool_frames, use_pose, out_total_cost, err);
    }
    const bool use_world = !world_coll_cost.empty();
    const bool use_self = !self_coll_cost.empty();
    if (use_world && world_coll_cost.size() != static_cast<std::size_t>(batch_size) * horizon) {
      err = "Vulkan compute_trajopt_cost_reduce: world_coll_cost size mismatch";
      return false;
    }
    if (use_self && self_coll_cost.size() != static_cast<std::size_t>(batch_size) * horizon) {
      err = "Vulkan compute_trajopt_cost_reduce: self_coll_cost size mismatch";
      return false;
    }
    if (use_pose &&
        (num_tool_frames <= 0 ||
         pose_pos_cost.size() != static_cast<std::size_t>(batch_size) * horizon * num_tool_frames ||
         pose_rot_cost.size() != static_cast<std::size_t>(batch_size) * horizon * num_tool_frames)) {
      err = "Vulkan compute_trajopt_cost_reduce: pose cost size mismatch";
      return false;
    }
    if (!upload_p3_vec(0, cspace_cost, err) ||
        !ensure_p3_buf(5, static_cast<std::size_t>(batch_size) * sizeof(float), err)) {
      return false;
    }
    if (use_world && !upload_p3_vec(1, world_coll_cost, err)) return false;
    if (use_self && !upload_p3_vec(2, self_coll_cost, err)) return false;
    if (use_pose) {
      if (!upload_p3_vec(3, pose_pos_cost, err) || !upload_p3_vec(4, pose_rot_cost, err)) return false;
    }

    update_dset(cost_reduce_pipe_.dset, {
        &p3_buf_[0],
        use_world ? &p3_buf_[1] : &p3_dummy_,
        use_self ? &p3_buf_[2] : &p3_dummy_,
        use_pose ? &p3_buf_[3] : &p3_dummy_,
        use_pose ? &p3_buf_[4] : &p3_dummy_,
        &p3_buf_[5],
    });

    const CostReducePushConstants pc{
        batch_size, horizon, D, num_tool_frames,
        use_world ? 1u : 0u, use_self ? 1u : 0u, use_pose ? 1u : 0u};
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cost_reduce_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, cost_reduce_pipe_.layout, 0, 1, &cost_reduce_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, cost_reduce_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>(batch_size), 1, 1);
    if (!submit_and_wait(err)) return false;

    out_total_cost.resize(static_cast<std::size_t>(batch_size));
    safe_memcpy(out_total_cost.data(), p3_buf_[5].mapped, static_cast<std::size_t>(batch_size) * sizeof(float));
    return true;
  }

  bool compute_mesh_sdf(
      const MeshBvh& bvh,
      const std::vector<float>& query_points_xyz,
      float max_distance,
      MeshSdfBatchOutput& out,
      std::string& err) override {
    if (bvh.empty()) {
      err = "Vulkan compute_mesh_sdf: MeshBvh is empty";
      return false;
    }
    if ((query_points_xyz.size() % 3u) != 0u) {
      err = "Vulkan compute_mesh_sdf: query_points_xyz size must be divisible by 3";
      return false;
    }
    if (!std::isfinite(max_distance) || !(max_distance > 0.0f)) {
      err = "Vulkan compute_mesh_sdf: max_distance must be finite and > 0";
      return false;
    }
    const std::size_t n = query_points_xyz.size() / 3u;
    if (n == 0u) {
      out.signed_distances.clear();
      out.closest_points.clear();
      out.grad_outward.clear();
      return true;
    }
    std::vector<float> pts4(n * 4u, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
      pts4[i * 4u + 0u] = query_points_xyz[i * 3u + 0u];
      pts4[i * 4u + 1u] = query_points_xyz[i * 3u + 1u];
      pts4[i * 4u + 2u] = query_points_xyz[i * 3u + 2u];
    }
    if (!ensure_p3_buf(0, pts4.size() * sizeof(float), err) ||
        !ensure_p3_buf(1, bvh.nodes().size() * sizeof(BvhNode), err) ||
        !ensure_p3_buf(2, bvh.triangles().size() * sizeof(MeshTriangle), err) ||
        !ensure_p3_buf(3, bvh.tri_normals().size() * sizeof(MeshTriNormals), err) ||
        !ensure_p3_buf(4, n * sizeof(float), err) ||
        !ensure_p3_buf(5, n * 4u * sizeof(float), err) ||
        !ensure_p3_buf(6, n * 4u * sizeof(float), err)) {
      return false;
    }
    safe_memcpy(p3_buf_[0].mapped, pts4.data(), pts4.size() * sizeof(float));
    safe_memcpy(p3_buf_[1].mapped, bvh.nodes().data(), bvh.nodes().size() * sizeof(BvhNode));
    safe_memcpy(p3_buf_[2].mapped, bvh.triangles().data(), bvh.triangles().size() * sizeof(MeshTriangle));
    safe_memcpy(p3_buf_[3].mapped, bvh.tri_normals().data(), bvh.tri_normals().size() * sizeof(MeshTriNormals));

    update_dset(mesh_sdf_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3],
        &p3_buf_[4], &p3_buf_[5], &p3_buf_[6],
    });
    const MeshSdfQueryPushConstants pc{
        static_cast<std::int32_t>(n),
        static_cast<std::int32_t>(bvh.node_count()),
        max_distance,
        0u,
    };
    const std::uint32_t groups = static_cast<std::uint32_t>((n + 127u) / 128u);
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_sdf_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_sdf_pipe_.layout, 0, 1, &mesh_sdf_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, mesh_sdf_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups, 1, 1);
    if (!submit_and_wait(err)) return false;

    out.signed_distances.resize(n);
    out.closest_points.resize(n * 3u);
    out.grad_outward.resize(n * 3u);
    safe_memcpy(out.signed_distances.data(), p3_buf_[4].mapped, n * sizeof(float));
    const auto* cl4 = static_cast<const float*>(p3_buf_[5].mapped);
    const auto* gr4 = static_cast<const float*>(p3_buf_[6].mapped);
    for (std::size_t i = 0; i < n; ++i) {
      out.closest_points[i * 3u + 0u] = cl4[i * 4u + 0u];
      out.closest_points[i * 3u + 1u] = cl4[i * 4u + 1u];
      out.closest_points[i * 3u + 2u] = cl4[i * 4u + 2u];
      out.grad_outward[i * 3u + 0u] = gr4[i * 4u + 0u];
      out.grad_outward[i * 3u + 1u] = gr4[i * 4u + 1u];
      out.grad_outward[i * 3u + 2u] = gr4[i * 4u + 2u];
    }
    return true;
  }

  bool compute_pba3d(
      const std::vector<std::uint32_t>& occupancy,
      std::int32_t nx,
      std::int32_t ny,
      std::int32_t nz,
      float voxel_size,
      std::vector<std::int32_t>& out_nearest_flat,
      std::vector<float>& out_dist,
      std::string& err) override {
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx > 1023 || ny > 1023 || nz > 1023 ||
        !(voxel_size > 0.0f) || !std::isfinite(voxel_size)) {
      err = "Vulkan compute_pba3d: grid dims must be in [1, 1023] and voxel_size > 0";
      return false;
    }
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    if (occupancy.size() != total) {
      err = "Vulkan compute_pba3d: occupancy size mismatch";
      return false;
    }
    const std::size_t bytes = total * sizeof(std::int32_t);
    if (!ensure_p3_buf(0, bytes, err) ||
        !ensure_p3_buf(1, bytes, err) ||
        !ensure_p3_buf(2, bytes, err)) {
      return false;
    }

    constexpr std::int32_t kMask = 0x3FF;
    auto encode = [](std::int32_t x, std::int32_t y, std::int32_t z, int empty) noexcept -> std::int32_t {
      return static_cast<std::int32_t>(
          (static_cast<std::uint32_t>(x & kMask) << 20u) |
          (static_cast<std::uint32_t>(y & kMask) << 10u) |
          static_cast<std::uint32_t>(z & kMask) |
          (static_cast<std::uint32_t>(empty & 1) << 31u));
    };
    auto* in_ptr = static_cast<std::int32_t*>(p3_buf_[0].mapped);
    for (int x = 0; x < nx; ++x) {
      for (int y = 0; y < ny; ++y) {
        for (int z = 0; z < nz; ++z) {
          const std::size_t flat = (static_cast<std::size_t>(x) * ny + y) * nz + z;
          in_ptr[flat] = (occupancy[flat] != 0u) ? encode(z, y, x, 0) : encode(0, 0, 0, 1);
        }
      }
    }

    update_dset(pba3d_flood_z_pipe_.dset, {&p3_buf_[0], &p3_buf_[1]});
    update_dset(pba3d_maurer_pipe_.dset, {&p3_buf_[1], &p3_buf_[2]});
    update_dset(pba3d_color_pipe_.dset, {&p3_buf_[2], &p3_buf_[1]});

    const int sx = nz, sy = ny, sz = nx;
    const Pba3dPushConstants pc_orig{sx, sy, sz, 0};
    const Pba3dPushConstants pc_swap{sy, sx, sz, 0};

    if (!begin_cmd(err)) return false;
    // Pass 1: Z-flood
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_flood_z_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_flood_z_pipe_.layout, 0, 1, &pba3d_flood_z_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pba3d_flood_z_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_orig), &pc_orig);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>((sx + 31) / 32), static_cast<std::uint32_t>((sy + 3) / 4), 1);
    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Pass 2a: Maurer Y
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_maurer_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_maurer_pipe_.layout, 0, 1, &pba3d_maurer_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pba3d_maurer_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_orig), &pc_orig);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>((sx + 31) / 32), static_cast<std::uint32_t>((sz + 3) / 4), 1);
    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Pass 2b: Color Y + transpose (sx, sy, sz) -> (sy, sx, sz)
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_color_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_color_pipe_.layout, 0, 1, &pba3d_color_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pba3d_color_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_orig), &pc_orig);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>((sx + 31) / 32), static_cast<std::uint32_t>(sz), 1);
    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Pass 3a: Maurer X (on transposed (sy, sx, sz))
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_maurer_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_maurer_pipe_.layout, 0, 1, &pba3d_maurer_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pba3d_maurer_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_swap), &pc_swap);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>((sy + 31) / 32), static_cast<std::uint32_t>((sz + 3) / 4), 1);
    cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Pass 3b: Color X + transpose back to (sx, sy, sz)
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_color_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pba3d_color_pipe_.layout, 0, 1, &pba3d_color_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, pba3d_color_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_swap), &pc_swap);
    vkCmdDispatch(cmd_, static_cast<std::uint32_t>((sy + 31) / 32), static_cast<std::uint32_t>(sz), 1);

    if (!submit_and_wait(err)) return false;

    const auto* out_ptr = static_cast<const std::int32_t*>(p3_buf_[1].mapped);
    out_nearest_flat.resize(total);
    out_dist.resize(total);
    for (int x = 0; x < nx; ++x) {
      for (int y = 0; y < ny; ++y) {
        for (int z = 0; z < nz; ++z) {
          const std::size_t flat = (static_cast<std::size_t>(x) * ny + y) * nz + z;
          const std::int32_t p = out_ptr[flat];
          if (((static_cast<std::uint32_t>(p) >> 31u) & 1u) != 0u) {
            out_nearest_flat[flat] = -1;
            out_dist[flat] = std::numeric_limits<float>::infinity();
          } else {
            const int sz_s = (p >> 20) & kMask;
            const int sy_s = (p >> 10) & kMask;
            const int sx_s = p & kMask;
            out_nearest_flat[flat] = (sx_s * ny + sy_s) * nz + sz_s;
            const float dx = static_cast<float>(x - sx_s);
            const float dy = static_cast<float>(y - sy_s);
            const float dz = static_cast<float>(z - sz_s);
            out_dist[flat] = voxel_size * std::sqrt(dx * dx + dy * dy + dz * dz);
          }
        }
      }
    }
    return true;
  }

  bool compute_filter_depth(
      const std::vector<float>& depth_in,
      std::int32_t batch_size,
      std::int32_t height,
      std::int32_t width,
      const FilterDepthParams& params,
      std::vector<float>& depth_out,
      std::vector<std::uint32_t>& valid_mask_out,
      std::string& err) override {
    if (batch_size <= 0 || height <= 0 || width <= 0) {
      err = "Vulkan compute_filter_depth: invalid image dimensions";
      return false;
    }
    const std::size_t total =
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    if (depth_in.size() != total) {
      err = "Vulkan compute_filter_depth: depth_in size mismatch";
      return false;
    }
    if (params.enable_bilateral && (params.bilateral_kernel_size < 1 || (params.bilateral_kernel_size % 2) == 0)) {
      err = "Vulkan compute_filter_depth: bilateral_kernel_size must be odd >= 1";
      return false;
    }
    if (!ensure_p3_buf(0, total * sizeof(float), err) ||
        !ensure_p3_buf(1, total * sizeof(float), err) ||
        !ensure_p3_buf(2, total * sizeof(std::uint32_t), err)) {
      return false;
    }
    safe_memcpy(p3_buf_[0].mapped, depth_in.data(), total * sizeof(float));
    update_dset(filter_depth_pipe_.dset, {&p3_buf_[0], &p3_buf_[1], &p3_buf_[2]});

    const float fly_tol = params.enable_flying_pixel
        ? (0.08f * std::pow(0.005f / 0.08f, params.flying_pixel_threshold))
        : 0.0f;
    if (params.enable_bilateral && (params.bilateral_sigma_spatial <= 0.0f || params.bilateral_sigma_depth <= 0.0f)) {
      err = "compute_filter_depth: bilateral sigma parameters must be positive";
      return false;
    }
    const FilterDepthPushConstants pc{
        batch_size,
        height,
        width,
        params.enable_flying_pixel ? 1 : 0,
        params.enable_bilateral ? 1 : 0,
        params.enable_bilateral ? (params.bilateral_kernel_size / 2) : 0,
        params.depth_minimum_distance,
        params.depth_maximum_distance,
        fly_tol,
        2.0f * params.bilateral_sigma_spatial * params.bilateral_sigma_spatial,
        2.0f * params.bilateral_sigma_depth * params.bilateral_sigma_depth,
    };

    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, filter_depth_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, filter_depth_pipe_.layout, 0, 1, &filter_depth_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, filter_depth_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(
        cmd_,
        static_cast<std::uint32_t>((width + 15) / 16),
        static_cast<std::uint32_t>((height + 7) / 8),
        static_cast<std::uint32_t>(batch_size));
    if (!submit_and_wait(err)) return false;

    depth_out.resize(total);
    valid_mask_out.resize(total);
    safe_memcpy(depth_out.data(), p3_buf_[1].mapped, total * sizeof(float));
    safe_memcpy(valid_mask_out.data(), p3_buf_[2].mapped, total * sizeof(std::uint32_t));
    return true;
  }

  bool compute_crba_forward(
      const std::vector<float>& q,
      std::int32_t batch_size,
      std::vector<float>& out_mass_matrix,
      std::string& err) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || L > TargetLimits::kMaxDynamicsLinks || q.size() != static_cast<std::size_t>(batch_size) * D ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      err = "Vulkan compute_crba_forward: invalid dimensions or missing dynamics extension";
      return false;
    }
    if (hybrid_min_elements_ > 0u && cpu_hybrid_ &&
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(L) < hybrid_min_elements_) {
      return cpu_hybrid_->compute_crba_forward(q, batch_size, out_mass_matrix, err);
    }
    const std::size_t out_sz = static_cast<std::size_t>(batch_size) * D * D;
    if (!ensure_p3_buf(0, q.size() * sizeof(float), err) ||
        !ensure_p3_buf(1, out_sz * sizeof(float), err)) {
      return false;
    }
    safe_memcpy(p3_buf_[0].mapped, q.data(), q.size() * sizeof(float));
    update_dset(crba_fwd_pipe_.dset, {
        &p3_buf_[0], &buf_fixed_transforms_, &p3_link_masses_com_, &p3_link_inertias_,
        &buf_joint_map_type_, &buf_joint_map_, &buf_link_map_, &buf_joint_offset_map_,
        &p3_buf_[1],
    });
    const DynamicsPushConstants pc{batch_size, L, D, 0};
    const std::uint32_t groups_x = static_cast<std::uint32_t>((batch_size + 127) / 128);
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crba_fwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crba_fwd_pipe_.layout, 0, 1, &crba_fwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, crba_fwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;
    out_mass_matrix.resize(out_sz);
    safe_memcpy(out_mass_matrix.data(), p3_buf_[1].mapped, out_sz * sizeof(float));
    return true;
  }

  bool compute_crba_backward(
      const std::vector<float>& q,
      const std::vector<float>& grad_mass_matrix,
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,
      std::string& err) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || L > TargetLimits::kMaxDynamicsLinks || q.size() != static_cast<std::size_t>(batch_size) * D ||
        grad_mass_matrix.size() != static_cast<std::size_t>(batch_size) * D * D ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      err = "Vulkan compute_crba_backward: invalid dimensions or missing dynamics extension";
      return false;
    }
    if (!ensure_p3_buf(0, q.size() * sizeof(float), err) ||
        !ensure_p3_buf(1, grad_mass_matrix.size() * sizeof(float), err) ||
        !ensure_p3_buf(2, q.size() * sizeof(float), err)) {
      return false;
    }
    safe_memcpy(p3_buf_[0].mapped, q.data(), q.size() * sizeof(float));
    safe_memcpy(p3_buf_[1].mapped, grad_mass_matrix.data(), grad_mass_matrix.size() * sizeof(float));
    update_dset(crba_bwd_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &buf_fixed_transforms_, &p3_link_masses_com_, &p3_link_inertias_,
        &buf_joint_map_type_, &buf_joint_map_, &buf_link_map_, &buf_joint_offset_map_,
        &p3_buf_[2],
    });
    const DynamicsPushConstants pc{batch_size, L, D, 0};
    const std::uint32_t groups_x = static_cast<std::uint32_t>((batch_size + 127) / 128);
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crba_bwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crba_bwd_pipe_.layout, 0, 1, &crba_bwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, crba_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;
    out_grad_q.resize(q.size());
    safe_memcpy(out_grad_q.data(), p3_buf_[2].mapped, q.size() * sizeof(float));
    return true;
  }

  bool compute_rnea_backward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& forward_cache,
      const std::vector<float>& grad_tau,
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,
      std::vector<float>& out_grad_qd,
      std::vector<float>& out_grad_qdd,
      std::string& err) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const std::size_t q_sz = static_cast<std::size_t>(batch_size) * D;
    const std::size_t c_sz = static_cast<std::size_t>(batch_size) * L * 20u;
    if (batch_size <= 0 || L > TargetLimits::kMaxDynamicsLinks || q.size() != q_sz || qd.size() != q_sz ||
        grad_tau.size() != q_sz || forward_cache.size() != c_sz ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      err = "Vulkan compute_rnea_backward: invalid dimensions or missing dynamics extension";
      return false;
    }
    if (!ensure_p3_buf(0, q_sz * sizeof(float), err) ||
        !ensure_p3_buf(1, q_sz * sizeof(float), err) ||
        !ensure_p3_buf(2, c_sz * sizeof(float), err) ||
        !ensure_p3_buf(3, q_sz * sizeof(float), err) ||
        !ensure_p3_buf(4, q_sz * sizeof(float), err) ||
        !ensure_p3_buf(5, q_sz * sizeof(float), err) ||
        !ensure_p3_buf(6, q_sz * sizeof(float), err)) {
      return false;
    }
    safe_memcpy(p3_buf_[0].mapped, q.data(), q_sz * sizeof(float));
    safe_memcpy(p3_buf_[1].mapped, qd.data(), q_sz * sizeof(float));
    safe_memcpy(p3_buf_[2].mapped, forward_cache.data(), c_sz * sizeof(float));
    safe_memcpy(p3_buf_[3].mapped, grad_tau.data(), q_sz * sizeof(float));
    update_dset(rnea_bwd_pipe_.dset, {
        &p3_buf_[0], &p3_buf_[1], &p3_buf_[2], &p3_buf_[3],
        &buf_fixed_transforms_, &p3_link_masses_com_, &p3_link_inertias_,
        &buf_joint_map_type_, &buf_joint_map_, &buf_link_map_, &buf_joint_offset_map_,
        &p3_gravity_, &p3_buf_[4], &p3_buf_[5], &p3_buf_[6],
    });
    const DynamicsPushConstants pc{batch_size, L, D, 0};
    const std::uint32_t groups_x = static_cast<std::uint32_t>((batch_size + 127) / 128);
    if (!begin_cmd(err)) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rnea_bwd_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, rnea_bwd_pipe_.layout, 0, 1, &rnea_bwd_pipe_.dset, 0, nullptr);
    vkCmdPushConstants(cmd_, rnea_bwd_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (!submit_and_wait(err)) return false;
    out_grad_q.resize(q_sz);
    out_grad_qd.resize(q_sz);
    out_grad_qdd.resize(q_sz);
    safe_memcpy(out_grad_q.data(), p3_buf_[4].mapped, q_sz * sizeof(float));
    safe_memcpy(out_grad_qd.data(), p3_buf_[5].mapped, q_sz * sizeof(float));
    safe_memcpy(out_grad_qdd.data(), p3_buf_[6].mapped, q_sz * sizeof(float));
    return true;
  }

 private:
  bool ensure_p3_buf(std::size_t slot, std::size_t bytes, std::string& err) {
    const std::size_t req = std::max<std::size_t>(bytes, 16u);
    if (p3_buf_[slot].buffer != VK_NULL_HANDLE && p3_buf_[slot].size >= req) {
      return true;
    }
    destroy_buffer(p3_buf_[slot]);
    return create_storage_buffer(req, nullptr, p3_buf_[slot], err);
  }

  template <typename T>
  bool upload_p3_vec(std::size_t slot, const std::vector<T>& v, std::string& err) {
    const std::size_t bytes = v.size() * sizeof(T);
    if (!ensure_p3_buf(slot, bytes, err)) return false;
    if (bytes > 0) std::memcpy(p3_buf_[slot].mapped, v.data(), bytes);
    return true;
  }

  bool upload_dynamics_buffers(std::string& err) {
    const std::size_t dof2 = static_cast<std::size_t>(std::max(artifact_.num_dof, 1)) * 2u;
    const std::size_t links = static_cast<std::size_t>(std::max(artifact_.num_links, 1));
    std::vector<float> z_dof2(dof2, 0.0f);
    std::vector<float> z_mc(links * 4u, 0.0f);
    std::vector<float> z_in(links * 8u, 0.0f);
    std::vector<float> z_g(6u, 0.0f);

    const auto& vb = (artifact_.joint_velocity_bounds.size() == dof2) ? artifact_.joint_velocity_bounds : z_dof2;
    const auto& ab = (artifact_.joint_acceleration_bounds.size() == dof2) ? artifact_.joint_acceleration_bounds : z_dof2;
    const auto& jb = (artifact_.joint_jerk_bounds.size() == dof2) ? artifact_.joint_jerk_bounds : z_dof2;
    const auto& eb = (artifact_.joint_effort_bounds.size() == dof2) ? artifact_.joint_effort_bounds : z_dof2;
    const auto& mc = (artifact_.link_masses_com.size() == links * 4u) ? artifact_.link_masses_com : z_mc;
    const auto& in = (artifact_.link_inertias.size() == links * 8u) ? artifact_.link_inertias : z_in;
    const auto& gr = (artifact_.gravity.size() == 6u) ? artifact_.gravity : z_g;

    destroy_buffer(p3_vel_bounds_);
    destroy_buffer(p3_acc_bounds_);
    destroy_buffer(p3_jerk_bounds_);
    destroy_buffer(p3_effort_bounds_);
    destroy_buffer(p3_link_masses_com_);
    destroy_buffer(p3_link_inertias_);
    destroy_buffer(p3_gravity_);
    return create_storage_buffer(vb.size() * sizeof(float), vb.data(), p3_vel_bounds_, err) &&
           create_storage_buffer(ab.size() * sizeof(float), ab.data(), p3_acc_bounds_, err) &&
           create_storage_buffer(jb.size() * sizeof(float), jb.data(), p3_jerk_bounds_, err) &&
           create_storage_buffer(eb.size() * sizeof(float), eb.data(), p3_effort_bounds_, err) &&
           create_storage_buffer(mc.size() * sizeof(float), mc.data(), p3_link_masses_com_, err) &&
           create_storage_buffer(in.size() * sizeof(float), in.data(), p3_link_inertias_, err) &&
           create_storage_buffer(gr.size() * sizeof(float), gr.data(), p3_gravity_, err);
  }

  void destroy_phase3a_buffers() {
    destroy_buffer(p3_dummy_);
    destroy_buffer(p3_vel_bounds_);
    destroy_buffer(p3_acc_bounds_);
    destroy_buffer(p3_jerk_bounds_);
    destroy_buffer(p3_effort_bounds_);
    destroy_buffer(p3_link_masses_com_);
    destroy_buffer(p3_link_inertias_);
    destroy_buffer(p3_gravity_);
    for (auto& b : p3_buf_) destroy_buffer(b);
  }

  bool create_instance(bool enable_validation, std::string& err) {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "vkrobo";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "vkrobo";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    std::vector<const char*> extensions;
    if (enable_validation) {
      std::uint32_t layer_count = 0;
      vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
      std::vector<VkLayerProperties> avail(layer_count);
      vkEnumerateInstanceLayerProperties(&layer_count, avail.data());
      bool found = false;
      for (const auto& lp : avail) {
        if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
          found = true;
          break;
        }
      }
      if (!found) {
        err = "VK_LAYER_KHRONOS_validation requested but not available";
        return false;
      }
      layers.push_back("VK_LAYER_KHRONOS_validation");
      extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app_info;
    ci.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    ci.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();

    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
      err = "vkCreateInstance failed";
      return false;
    }

    if (enable_validation) {
      auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
      if (create_fn != nullptr) {
        VkDebugUtilsMessengerCreateInfoEXT dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        dci.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = debug_callback;
        dci.pUserData = &validation_errors_;
        create_fn(instance_, &dci, nullptr, &debug_messenger_);
      }
    }
    return true;
  }

  bool select_device_and_queue(std::string& err) {
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0) {
      err = "No Vulkan physical devices found";
      return false;
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());

    int best_score = -1;
    for (VkPhysicalDevice dev : devices) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(dev, &props);
      std::uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
      std::vector<VkQueueFamilyProperties> qprops(qcount);
      vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qprops.data());

      int chosen_q = -1;
      for (std::uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
          chosen_q = static_cast<int>(i);
          break;
        }
      }
      if (chosen_q < 0) continue;

      const int score = score_device_type(props.deviceType);
      if (score > best_score) {
        best_score = score;
        physical_device_ = dev;
        compute_queue_family_ = static_cast<std::uint32_t>(chosen_q);
        device_name_ = props.deviceName;
      }
    }
    if (physical_device_ == VK_NULL_HANDLE) {
      err = "No Vulkan physical device with a compute queue found";
      return false;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (vkCreateDevice(physical_device_, &dci, nullptr, &device_) != VK_SUCCESS) {
      err = "vkCreateDevice failed";
      return false;
    }
    vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
    return true;
  }

  bool create_pools_and_sync(std::string& err) {
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = compute_queue_family_;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
      err = "vkCreateCommandPool failed";
      return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd_) != VK_SUCCESS) {
      err = "vkAllocateCommandBuffers failed";
      return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
      err = "vkCreateFence failed";
      return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 512;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 64;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
      err = "vkCreateDescriptorPool failed";
      return false;
    }
    return true;
  }

  std::int32_t find_memory_type(
      std::uint32_t type_bits,
      VkMemoryPropertyFlags required,
      VkMemoryPropertyFlags preferred,
      VkMemoryPropertyFlags secondary_preferred = 0) const {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    std::int32_t secondary = -1;
    std::int32_t fallback = -1;
    for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0) continue;
      const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & required) == required) {
        if ((flags & preferred) == preferred) return static_cast<std::int32_t>(i);
        if (secondary_preferred != 0 && secondary < 0 && (flags & secondary_preferred) == secondary_preferred) {
          secondary = static_cast<std::int32_t>(i);
        }
        if (fallback < 0) fallback = static_cast<std::int32_t>(i);
      }
    }
    return (secondary >= 0) ? secondary : fallback;
  }

  bool create_storage_buffer(std::size_t byte_size, const void* initial_data, VkBufferHandle& out, std::string& err) {
    const std::size_t alloc_size = (byte_size == 0) ? 16u : byte_size;
    if (alloc_size > TargetLimits::kMaxStorageBufferRangeBytes) {
      err = "Requested SSBO exceeds Adreno A623 128 MiB maxStorageBufferRange";
      return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
      err = "vkCreateBuffer failed";
      return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    // Prefer UMA DEVICE_LOCAL | HOST_CACHED (Adreno A623 type[1]) for fast zero-copy CPU readback,
    // falling back to DEVICE_LOCAL, then any HOST_VISIBLE | HOST_COHERENT type.
    const VkMemoryPropertyFlags req_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const std::int32_t mem_idx = find_memory_type(
        req.memoryTypeBits, req_flags,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx < 0) {
      err = "Failed to find HOST_VISIBLE | HOST_COHERENT memory type";
      destroy_buffer(out);
      return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = static_cast<std::uint32_t>(mem_idx);
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
      err = "vkAllocateMemory failed";
      destroy_buffer(out);
      return false;
    }
    if (vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS ||
        vkMapMemory(device_, out.memory, 0, alloc_size, 0, &out.mapped) != VK_SUCCESS) {
      err = "vkBindBufferMemory or vkMapMemory failed";
      destroy_buffer(out);
      return false;
    }
    out.size = alloc_size;
    if (initial_data != nullptr && byte_size > 0) {
      std::memcpy(out.mapped, initial_data, byte_size);
    } else {
      std::memset(out.mapped, 0, alloc_size);
    }
    return true;
  }

  void destroy_buffer(VkBufferHandle& h) {
    if (device_ == VK_NULL_HANDLE) return;
    if (h.mapped != nullptr && h.memory != VK_NULL_HANDLE) {
      vkUnmapMemory(device_, h.memory);
      h.mapped = nullptr;
    }
    if (h.buffer != VK_NULL_HANDLE) {
      dset_cache_.clear();
      vkDestroyBuffer(device_, h.buffer, nullptr);
      h.buffer = VK_NULL_HANDLE;
    }
    if (h.memory != VK_NULL_HANDLE) {
      vkFreeMemory(device_, h.memory, nullptr);
      h.memory = VK_NULL_HANDLE;
    }
    h.size = 0;
  }

  bool create_sc_adjacency_buffers(std::string& err) {
    const std::int32_t S = std::max(artifact_.num_spheres, 0);
    std::vector<std::int32_t> offsets(static_cast<std::size_t>(S) + 1u, 0);
    for (std::int32_t p = 0; p < artifact_.num_self_collision_pairs; ++p) {
      const std::int32_t a = artifact_.self_collision_pairs[static_cast<std::size_t>(2 * p + 0)];
      const std::int32_t b = artifact_.self_collision_pairs[static_cast<std::size_t>(2 * p + 1)];
      if (a >= 0 && a < S && b >= 0 && b < S) {
        ++offsets[static_cast<std::size_t>(a + 1)];
        if (b != a) ++offsets[static_cast<std::size_t>(b + 1)];
      }
    }
    for (std::int32_t s = 0; s < S; ++s) {
      offsets[static_cast<std::size_t>(s + 1)] += offsets[static_cast<std::size_t>(s)];
    }
    std::vector<std::int32_t> partners(static_cast<std::size_t>(std::max(1, offsets.back())), 0);
    std::vector<std::int32_t> cursor = offsets;
    for (std::int32_t p = 0; p < artifact_.num_self_collision_pairs; ++p) {
      const std::int32_t a = artifact_.self_collision_pairs[static_cast<std::size_t>(2 * p + 0)];
      const std::int32_t b = artifact_.self_collision_pairs[static_cast<std::size_t>(2 * p + 1)];
      if (a >= 0 && a < S && b >= 0 && b < S) {
        partners[static_cast<std::size_t>(cursor[static_cast<std::size_t>(a)]++)] = b;
        if (b != a) {
          partners[static_cast<std::size_t>(cursor[static_cast<std::size_t>(b)]++)] = a;
        }
      }
    }
    return create_storage_buffer(offsets.size() * sizeof(std::int32_t), offsets.data(), buf_sc_adj_offsets_, err) &&
           create_storage_buffer(partners.size() * sizeof(std::int32_t), partners.data(), buf_sc_adj_partners_, err);
  }

  bool upload_static_artifact(std::string& err) {
    return create_storage_buffer(artifact_.fixed_transforms.size() * sizeof(float), artifact_.fixed_transforms.data(), buf_fixed_transforms_, err) &&
           create_storage_buffer(artifact_.joint_map_type.size() * sizeof(std::int32_t), artifact_.joint_map_type.data(), buf_joint_map_type_, err) &&
           create_storage_buffer(artifact_.joint_map.size() * sizeof(std::int32_t), artifact_.joint_map.data(), buf_joint_map_, err) &&
           create_storage_buffer(artifact_.link_map.size() * sizeof(std::int32_t), artifact_.link_map.data(), buf_link_map_, err) &&
           create_storage_buffer(artifact_.tool_frame_map.size() * sizeof(std::int32_t), artifact_.tool_frame_map.data(), buf_tool_frame_map_, err) &&
           create_storage_buffer(artifact_.joint_offset_map.size() * sizeof(float), artifact_.joint_offset_map.data(), buf_joint_offset_map_, err) &&
           create_storage_buffer(artifact_.tool_joint_links_offsets.size() * sizeof(std::int32_t), artifact_.tool_joint_links_offsets.data(), buf_tj_offsets_, err) &&
           create_storage_buffer(artifact_.tool_joint_links_data.size() * sizeof(std::int32_t), artifact_.tool_joint_links_data.data(), buf_tj_data_, err) &&
           create_storage_buffer(artifact_.link_sphere_map.size() * sizeof(std::int32_t), artifact_.link_sphere_map.data(), buf_link_sphere_map_, err) &&
           create_storage_buffer(artifact_.link_spheres.size() * sizeof(float), artifact_.link_spheres.data(), buf_link_spheres_, err) &&
           create_storage_buffer(artifact_.self_collision_pairs.size() * sizeof(std::int32_t), artifact_.self_collision_pairs.data(), buf_sc_pairs_, err) &&
           create_sc_adjacency_buffers(err) &&
           create_storage_buffer(artifact_.self_collision_offsets.size() * sizeof(float), artifact_.self_collision_offsets.data(), buf_sc_offsets_, err) &&
           create_storage_buffer(artifact_.joint_links_offsets.size() * sizeof(std::int32_t), artifact_.joint_links_offsets.data(), buf_jl_offsets_, err) &&
           create_storage_buffer(artifact_.joint_links_data.size() * sizeof(std::int32_t), artifact_.joint_links_data.data(), buf_jl_data_, err) &&
           create_storage_buffer(artifact_.joint_link_influence_words.size() * sizeof(std::uint32_t), artifact_.joint_link_influence_words.data(), buf_influence_words_, err) &&
           create_storage_buffer(artifact_.joint_position_bounds.size() * sizeof(float), artifact_.joint_position_bounds.data(), buf_joint_bounds_, err) &&
           create_storage_buffer(static_cast<std::size_t>(artifact_.num_spheres) * sizeof(std::uint32_t), nullptr, ws_sphere_mask_, err);
  }

  void upload_sphere_mask(const std::vector<std::uint32_t>& mask) {
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    auto* dst = static_cast<std::uint32_t*>(ws_sphere_mask_.mapped);
    if (mask.empty()) {
      for (std::size_t i = 0; i < S; ++i) dst[i] = 0xFFFFFFFFu;
    } else {
      std::memcpy(dst, mask.data(), S * sizeof(std::uint32_t));
    }
  }

  void update_dset(VkDescriptorSet dset, const std::vector<VkBufferHandle*>& buffers) {
    auto& cached = dset_cache_[dset];
    bool unchanged = (cached.size() == buffers.size());
    if (unchanged) {
      for (std::size_t i = 0; i < buffers.size(); ++i) {
        if (cached[i].first != buffers[i]->buffer || cached[i].second != buffers[i]->size) {
          unchanged = false;
          break;
        }
      }
    }
    if (unchanged) return;

    cached.resize(buffers.size());
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      cached[i] = {buffers[i]->buffer, buffers[i]->size};
      infos[i].buffer = buffers[i]->buffer;
      infos[i].offset = 0;
      infos[i].range = buffers[i]->size;
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dset;
      writes[i].dstBinding = static_cast<std::uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
  }

  void rebind_all_descriptors() {
    update_dset(kin_pipe_.dset, {
        &buf_fixed_transforms_, &buf_joint_map_type_, &buf_joint_map_, &buf_link_map_,
        &buf_tool_frame_map_, &buf_joint_offset_map_, &buf_tj_offsets_, &buf_tj_data_,
        &buf_link_sphere_map_, &buf_link_spheres_,
        &ws_q_, &ws_cumul_, &ws_tool_pos_, &ws_tool_quat_, &ws_jac_, &ws_spheres_,
    });
    update_dset(kin_bwd_pipe_.dset, {
        &buf_joint_map_type_, &buf_tool_frame_map_, &buf_joint_offset_map_,
        &buf_link_sphere_map_, &buf_link_spheres_,
        &buf_jl_offsets_, &buf_jl_data_, &buf_influence_words_,
        &ws_cumul_, &ws_grad_spheres_, &ws_grad_tool_pos_, &ws_grad_tool_quat_, &ws_grad_q_,
    });
    update_dset(sc_pipe_.dset, {
        &ws_spheres_, &buf_sc_offsets_, &buf_sc_pairs_, &ws_sc_dist_, &ws_grad_spheres_,
        &buf_sc_adj_offsets_, &buf_sc_adj_partners_,
    });
    update_dset(scene_pipe_.dset, {
        &ws_spheres_, &sc_cuboids_, &sc_capsules_, &sc_cylinders_,
        &sc_voxel_grids_, &sc_voxel_data_, &ws_sphere_mask_, &ws_scene_dist_, &ws_grad_spheres_,
    });
    update_dset(scene_swept_pipe_.dset, {
        &ws_spheres_, &sc_cuboids_, &sc_capsules_, &sc_cylinders_,
        &sc_voxel_grids_, &sc_voxel_data_, &ws_sphere_mask_, &ws_scene_dist_, &ws_grad_spheres_, &ws_swept_speed_dt_,
    });
    update_dset(scene_mesh_pipe_.dset, {
        &ws_spheres_, &sc_meshes_, &sc_mesh_bvh_nodes_, &sc_mesh_triangles_,
        &sc_mesh_tri_normals_, &ws_sphere_mask_, &ws_scene_dist_, &ws_grad_spheres_,
    });
    update_dset(scene_mesh_swept_pipe_.dset, {
        &ws_spheres_, &sc_meshes_, &sc_mesh_bvh_nodes_, &sc_mesh_triangles_,
        &sc_mesh_tri_normals_, &ws_sphere_mask_, &ws_scene_dist_, &ws_grad_spheres_, &ws_swept_speed_dt_,
    });
    if (ik_cap_problems_ > 0) {
      rebind_ik_descriptors();
    }
  }

  void rebind_ik_descriptors() {
    update_dset(pose_pipe_.dset, {
        &ws_tool_pos_, &ws_tool_quat_, &ws_jac_, &ik_goal_pos_, &ik_goal_quat_,
        &ik_pose_cost_, &ik_pos_err_, &ik_ori_err_, &ik_goal_idx_, &ik_pose_grad_q_,
    });
    update_dset(bound_pipe_.dset, {
        &ws_q_, &buf_joint_bounds_, &ik_retract_q_, &ik_dof_w_,
        &ws_sc_dist_, &ws_scene_dist_, &ws_grad_q_,
        &ik_pose_cost_, &ik_pose_grad_q_,
    });
    update_dset(lbfgs_prep_pipe_.dset, {
        &ws_q_, &ik_pose_cost_, &ik_pose_grad_q_, &ik_step_max_, &ik_scales_,
        &ik_best_cost_, &ik_best_action_, &ik_exp_cost_, &ik_exp_action_, &ik_exp_grad_,
        &ik_x0_, &ik_grad0_, &ik_step_dir_, &ik_candidates_, &ik_int_state_, &ik_beta_,
    });
    update_dset(ls_pipe_.dset, {
        &ik_best_cost_, &ik_best_action_, &ik_exp_cost_, &ik_exp_action_, &ik_exp_grad_,
        &ik_sel_cost_, &ik_sel_action_, &ik_sel_grad_,
        &ik_pose_cost_, &ik_candidates_, &ik_pose_grad_q_,
        &ik_step_dir_, &ik_scales_, &ik_int_state_, &ik_beta_,
    });
    update_dset(lbfgs_step_pipe_.dset, {
        &ik_step_dir_, &ik_rho_, &ik_y_, &ik_s_,
        &ik_exp_action_, &ik_exp_grad_, &ik_x0_, &ik_grad0_,
        &ik_step_max_, &ik_int_state_, &ik_scales_, &ik_beta_, &ik_candidates_,
    });
  }

  bool ensure_ik_workspace(
      std::int32_t max_problems, std::int32_t max_goal_poses,
      std::int32_t opt_dim, std::int32_t max_k, std::int32_t max_m,
      std::string& err) {
    if (max_problems <= ik_cap_problems_ && max_goal_poses <= ik_cap_goal_poses_ &&
        opt_dim <= ik_cap_opt_dim_ && max_k <= ik_cap_k_ && max_m <= ik_cap_m_) {
      return true;
    }
    const std::int32_t P = std::max(max_problems, ik_cap_problems_);
    const std::int32_t GP = std::max(max_goal_poses, ik_cap_goal_poses_);
    const std::int32_t D = std::max(opt_dim, ik_cap_opt_dim_);
    const std::int32_t K = std::max(max_k, ik_cap_k_);
    const std::int32_t M = std::max(max_m, ik_cap_m_);
    const std::size_t PK = static_cast<std::size_t>(P) * static_cast<std::size_t>(K);
    const std::size_t T = static_cast<std::size_t>(std::max(artifact_.num_tool_frames, 1));

    destroy_ik_workspace();
    if (!create_storage_buffer(static_cast<std::size_t>(GP) * 3u * sizeof(float), nullptr, ik_goal_pos_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(GP) * 4u * sizeof(float), nullptr, ik_goal_quat_, err) ||
        !create_storage_buffer(PK * sizeof(float), nullptr, ik_pose_cost_, err) ||
        !create_storage_buffer(PK * sizeof(float), nullptr, ik_pos_err_, err) ||
        !create_storage_buffer(PK * sizeof(float), nullptr, ik_ori_err_, err) ||
        !create_storage_buffer(PK * T * sizeof(std::int32_t), nullptr, ik_goal_idx_, err) ||
        !create_storage_buffer(PK * D * sizeof(float), nullptr, ik_pose_grad_q_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(D) * sizeof(float), nullptr, ik_retract_q_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(D) * sizeof(float), nullptr, ik_dof_w_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(D) * sizeof(float), nullptr, ik_step_max_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(K) * sizeof(float), nullptr, ik_scales_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * sizeof(float), nullptr, ik_best_cost_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_best_action_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * sizeof(float), nullptr, ik_exp_cost_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_exp_action_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_exp_grad_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * sizeof(float), nullptr, ik_sel_cost_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_sel_action_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_sel_grad_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_x0_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_grad0_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * D * sizeof(float), nullptr, ik_step_dir_, err) ||
        !create_storage_buffer(PK * D * sizeof(float), nullptr, ik_candidates_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(M) * P * sizeof(float), nullptr, ik_rho_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(M) * P * D * sizeof(float), nullptr, ik_y_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(M) * P * D * sizeof(float), nullptr, ik_s_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * 8u * sizeof(std::int32_t), nullptr, ik_int_state_, err) ||
        !create_storage_buffer(static_cast<std::size_t>(P) * sizeof(float), nullptr, ik_beta_, err)) {
      destroy_ik_workspace();
      return false;
    }
    ik_cap_problems_ = P;
    ik_cap_goal_poses_ = GP;
    ik_cap_opt_dim_ = D;
    ik_cap_k_ = K;
    ik_cap_m_ = M;
    if (ws_batch_capacity_ > 0) {
      rebind_ik_descriptors();
    }
    return true;
  }

  void destroy_ik_workspace() {
    destroy_buffer(ik_goal_pos_);
    destroy_buffer(ik_goal_quat_);
    destroy_buffer(ik_pose_cost_);
    destroy_buffer(ik_pos_err_);
    destroy_buffer(ik_ori_err_);
    destroy_buffer(ik_goal_idx_);
    destroy_buffer(ik_pose_grad_q_);
    destroy_buffer(ik_retract_q_);
    destroy_buffer(ik_dof_w_);
    destroy_buffer(ik_step_max_);
    destroy_buffer(ik_scales_);
    destroy_buffer(ik_best_cost_);
    destroy_buffer(ik_best_action_);
    destroy_buffer(ik_exp_cost_);
    destroy_buffer(ik_exp_action_);
    destroy_buffer(ik_exp_grad_);
    destroy_buffer(ik_sel_cost_);
    destroy_buffer(ik_sel_action_);
    destroy_buffer(ik_sel_grad_);
    destroy_buffer(ik_x0_);
    destroy_buffer(ik_grad0_);
    destroy_buffer(ik_step_dir_);
    destroy_buffer(ik_candidates_);
    destroy_buffer(ik_rho_);
    destroy_buffer(ik_y_);
    destroy_buffer(ik_s_);
    destroy_buffer(ik_int_state_);
    destroy_buffer(ik_beta_);
    ik_cap_problems_ = 0;
    ik_cap_goal_poses_ = 0;
    ik_cap_opt_dim_ = 0;
    ik_cap_k_ = 0;
    ik_cap_m_ = 0;
  }

  bool ensure_batch_workspace(std::int32_t batch_size, std::string& err) {
    if (batch_size <= ws_batch_capacity_) return true;
    destroy_workspace_buffers();

    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    const std::size_t D = static_cast<std::size_t>(artifact_.num_dof);
    const std::size_t T = static_cast<std::size_t>(artifact_.num_tool_frames);
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);

    if (!create_storage_buffer(B * D * sizeof(float), nullptr, ws_q_, err) ||
        !create_storage_buffer(B * L * 12u * sizeof(float), nullptr, ws_cumul_, err) ||
        !create_storage_buffer(B * T * 3u * sizeof(float), nullptr, ws_tool_pos_, err) ||
        !create_storage_buffer(B * T * 4u * sizeof(float), nullptr, ws_tool_quat_, err) ||
        !create_storage_buffer(B * T * 6u * D * sizeof(float), nullptr, ws_jac_, err) ||
        !create_storage_buffer(B * S * 4u * sizeof(float), nullptr, ws_spheres_, err) ||
        !create_storage_buffer(B * sizeof(float), nullptr, ws_sc_dist_, err) ||
        !create_storage_buffer(std::max<std::size_t>(B, B * S) * sizeof(float), nullptr, ws_scene_dist_, err) ||
        !create_storage_buffer(B * S * 4u * sizeof(float), nullptr, ws_grad_spheres_, err) ||
        !create_storage_buffer(B * T * 3u * sizeof(float), nullptr, ws_grad_tool_pos_, err) ||
        !create_storage_buffer(B * T * 4u * sizeof(float), nullptr, ws_grad_tool_quat_, err) ||
        !create_storage_buffer(B * D * sizeof(float), nullptr, ws_grad_q_, err) ||
        !create_storage_buffer(std::max<std::size_t>(B, 4u) * sizeof(float), nullptr, ws_swept_speed_dt_, err)) {
      destroy_workspace_buffers();
      return false;
    }
    ws_batch_capacity_ = batch_size;
    rebind_all_descriptors();
    return true;
  }

  void destroy_workspace_buffers() {
    destroy_buffer(ws_q_);
    destroy_buffer(ws_cumul_);
    destroy_buffer(ws_tool_pos_);
    destroy_buffer(ws_tool_quat_);
    destroy_buffer(ws_jac_);
    destroy_buffer(ws_spheres_);
    destroy_buffer(ws_sc_dist_);
    destroy_buffer(ws_scene_dist_);
    destroy_buffer(ws_grad_spheres_);
    destroy_buffer(ws_grad_tool_pos_);
    destroy_buffer(ws_grad_tool_quat_);
    destroy_buffer(ws_grad_q_);
    destroy_buffer(ws_swept_speed_dt_);
    ws_batch_capacity_ = 0;
  }

  static void safe_memcpy(void* dst, const void* src, std::size_t bytes) noexcept {
    if (bytes > 0u) {
      std::memcpy(dst, src, bytes);
    }
  }

  bool ensure_scene_buffers(
      std::size_t n_cub, std::size_t n_cap, std::size_t n_cyl,
      std::size_t n_vox, std::size_t n_vox_floats,
      std::size_t n_meshes, std::size_t n_bvh_nodes,
      std::size_t n_mesh_tris, std::size_t n_mesh_norms, std::string& err) {
    bool resized = false;
    auto grow = [&](VkBufferHandle& h, std::size_t bytes) -> bool {
      const std::size_t req = (bytes == 0u) ? 16u : bytes;
      if (h.buffer != VK_NULL_HANDLE && h.size >= req) return true;
      VkBufferHandle replacement{};
      if (!create_storage_buffer(req, nullptr, replacement, err)) {
        return false;
      }
      destroy_buffer(h);
      h = replacement;
      resized = true;
      return true;
    };
    const bool ok =
        grow(sc_cuboids_, n_cub * sizeof(CuboidObstacle)) &&
        grow(sc_capsules_, n_cap * sizeof(CapsuleObstacle)) &&
        grow(sc_cylinders_, n_cyl * sizeof(CylinderObstacle)) &&
        grow(sc_voxel_grids_, n_vox * sizeof(VoxelGridHeader)) &&
        grow(sc_voxel_data_, n_vox_floats * sizeof(float)) &&
        grow(sc_meshes_, n_meshes * sizeof(MeshObstacleHeader)) &&
        grow(sc_mesh_bvh_nodes_, n_bvh_nodes * sizeof(BvhNode)) &&
        grow(sc_mesh_triangles_, n_mesh_tris * sizeof(MeshTriangle)) &&
        grow(sc_mesh_tri_normals_, n_mesh_norms * sizeof(MeshTriNormals));
    if (resized) {
      cached_scene_id_ = 0u;
      cached_scene_version_ = 0u;
      if (ws_batch_capacity_ > 0) {
        rebind_all_descriptors();
      }
    }
    return ok;
  }

  bool sync_scene(const SceneRuntime& scene_rt, std::string& err) {
    const SceneData& sc = scene_rt.data();
    for (const auto& hdr : sc.voxel_grids) {
      if (hdr.enabled == 0u) continue;
      if (hdr.nx <= 0 || hdr.ny <= 0 || hdr.nz <= 0 || !(hdr.voxel_size > 0.0f)) {
        err = "Invalid VoxelGridHeader dims or voxel_size";
        return false;
      }
      const std::uint64_t count =
          static_cast<std::uint64_t>(hdr.nx) * static_cast<std::uint64_t>(hdr.ny) * static_cast<std::uint64_t>(hdr.nz);
      if (static_cast<std::uint64_t>(hdr.data_offset) + count > sc.voxel_esdf_data.size()) {
        err = "VoxelGridHeader data_offset + volume exceeds voxel_esdf_data size";
        return false;
      }
    }
    if (cached_scene_id_ == scene_rt.id() && cached_scene_version_ == scene_rt.version()) {
      return true;
    }
    if (!ensure_scene_buffers(
            sc.cuboids.size(), sc.capsules.size(), sc.cylinders.size(),
            sc.voxel_grids.size(), sc.voxel_esdf_data.size(),
            sc.meshes.size(), sc.mesh_bvh_nodes.size(),
            sc.mesh_triangles.size(), sc.mesh_tri_normals.size(), err)) {
      return false;
    }
    if (!sc.cuboids.empty()) std::memcpy(sc_cuboids_.mapped, sc.cuboids.data(), sc.cuboids.size() * sizeof(CuboidObstacle));
    if (!sc.capsules.empty()) std::memcpy(sc_capsules_.mapped, sc.capsules.data(), sc.capsules.size() * sizeof(CapsuleObstacle));
    if (!sc.cylinders.empty()) std::memcpy(sc_cylinders_.mapped, sc.cylinders.data(), sc.cylinders.size() * sizeof(CylinderObstacle));
    if (!sc.voxel_grids.empty()) std::memcpy(sc_voxel_grids_.mapped, sc.voxel_grids.data(), sc.voxel_grids.size() * sizeof(VoxelGridHeader));
    if (!sc.voxel_esdf_data.empty()) std::memcpy(sc_voxel_data_.mapped, sc.voxel_esdf_data.data(), sc.voxel_esdf_data.size() * sizeof(float));
    if (!sc.meshes.empty()) std::memcpy(sc_meshes_.mapped, sc.meshes.data(), sc.meshes.size() * sizeof(MeshObstacleHeader));
    if (!sc.mesh_bvh_nodes.empty()) std::memcpy(sc_mesh_bvh_nodes_.mapped, sc.mesh_bvh_nodes.data(), sc.mesh_bvh_nodes.size() * sizeof(BvhNode));
    if (!sc.mesh_triangles.empty()) std::memcpy(sc_mesh_triangles_.mapped, sc.mesh_triangles.data(), sc.mesh_triangles.size() * sizeof(MeshTriangle));
    if (!sc.mesh_tri_normals.empty()) std::memcpy(sc_mesh_tri_normals_.mapped, sc.mesh_tri_normals.data(), sc.mesh_tri_normals.size() * sizeof(MeshTriNormals));

    cached_scene_id_ = scene_rt.id();
    cached_scene_version_ = scene_rt.version();
    return true;
  }

  bool create_pipeline(
      const std::string& spv_path,
      std::uint32_t binding_count,
      std::uint32_t push_constant_size,
      ComputePipelineHandle& out,
      std::string& err) {
    std::vector<std::uint32_t> code;
    if (!read_spirv(spv_path, code, err)) return false;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * sizeof(std::uint32_t);
    smci.pCode = code.data();
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &shader_mod) != VK_SUCCESS) {
      err = "vkCreateShaderModule failed for " + spv_path;
      return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (std::uint32_t i = 0; i < binding_count; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out.set_layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device_, shader_mod, nullptr);
      err = "vkCreateDescriptorSetLayout failed";
      return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_size;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.set_layout;
    plci.pushConstantRangeCount = (push_constant_size > 0u) ? 1u : 0u;
    plci.pPushConstantRanges = (push_constant_size > 0u) ? &pcr : nullptr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &out.layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device_, shader_mod, nullptr);
      err = "vkCreatePipelineLayout failed";
      return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader_mod;
    cpci.stage.pName = "main";
    cpci.layout = out.layout;
    const VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline);
    vkDestroyShaderModule(device_, shader_mod, nullptr);
    if (res != VK_SUCCESS) {
      err = "vkCreateComputePipelines failed for " + spv_path;
      return false;
    }

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &out.set_layout;
    if (vkAllocateDescriptorSets(device_, &dsai, &out.dset) != VK_SUCCESS) {
      err = "vkAllocateDescriptorSets failed";
      return false;
    }
    return true;
  }

  void destroy_pipeline(ComputePipelineHandle& p) {
    if (device_ == VK_NULL_HANDLE) return;
    if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
    if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, p.set_layout, nullptr);
    p = ComputePipelineHandle{};
  }

  bool begin_cmd(std::string& err) {
    if (vkResetCommandBuffer(cmd_, 0) != VK_SUCCESS) {
      err = "vkResetCommandBuffer failed";
      return false;
    }
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &cbbi) != VK_SUCCESS) {
      err = "vkBeginCommandBuffer failed";
      return false;
    }
    return true;
  }

  bool submit_and_wait(std::string& err) {
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
      err = "vkEndCommandBuffer failed";
      return false;
    }
    if (vkResetFences(device_, 1, &fence_) != VK_SUCCESS) {
      err = "vkResetFences failed";
      return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    if (vkQueueSubmit(compute_queue_, 1, &si, fence_) != VK_SUCCESS) {
      err = "vkQueueSubmit failed";
      return false;
    }
    if (vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      err = "vkWaitForFences failed";
      return false;
    }
    return true;
  }

  void cleanup() {
    if (device_ != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device_);
      destroy_pipeline(kin_pipe_);
      destroy_pipeline(kin_bwd_pipe_);
      destroy_pipeline(sc_pipe_);
      destroy_pipeline(scene_pipe_);
      destroy_pipeline(scene_swept_pipe_);
      destroy_pipeline(mesh_sdf_pipe_);
      destroy_pipeline(scene_mesh_pipe_);
      destroy_pipeline(scene_mesh_swept_pipe_);
      destroy_pipeline(pba3d_flood_z_pipe_);
      destroy_pipeline(pba3d_maurer_pipe_);
      destroy_pipeline(pba3d_color_pipe_);
      destroy_pipeline(filter_depth_pipe_);
      destroy_pipeline(crba_fwd_pipe_);
      destroy_pipeline(crba_bwd_pipe_);
      destroy_pipeline(rnea_bwd_pipe_);
      destroy_pipeline(pose_pipe_);
      destroy_pipeline(bound_pipe_);
      destroy_pipeline(lbfgs_prep_pipe_);
      destroy_pipeline(ls_pipe_);
      destroy_pipeline(lbfgs_step_pipe_);
      destroy_pipeline(bspline_fwd_pipe_);
      destroy_pipeline(bspline_bwd_pipe_);
      destroy_pipeline(bspline_dt_pipe_);
      destroy_pipeline(cspace_cost_pipe_);
      destroy_pipeline(rnea_fwd_pipe_);
      destroy_pipeline(cost_reduce_pipe_);
      destroy_phase3a_buffers();
      destroy_ik_workspace();
      destroy_workspace_buffers();
      destroy_buffer(buf_joint_bounds_);
      destroy_buffer(sc_cuboids_);
      destroy_buffer(sc_capsules_);
      destroy_buffer(sc_cylinders_);
      destroy_buffer(sc_voxel_grids_);
      destroy_buffer(sc_voxel_data_);
      destroy_buffer(sc_meshes_);
      destroy_buffer(sc_mesh_bvh_nodes_);
      destroy_buffer(sc_mesh_triangles_);
      destroy_buffer(sc_mesh_tri_normals_);
      destroy_buffer(ws_sphere_mask_);
      destroy_buffer(buf_fixed_transforms_);
      destroy_buffer(buf_joint_map_type_);
      destroy_buffer(buf_joint_map_);
      destroy_buffer(buf_link_map_);
      destroy_buffer(buf_tool_frame_map_);
      destroy_buffer(buf_joint_offset_map_);
      destroy_buffer(buf_tj_offsets_);
      destroy_buffer(buf_tj_data_);
      destroy_buffer(buf_link_sphere_map_);
      destroy_buffer(buf_link_spheres_);
      destroy_buffer(buf_sc_pairs_);
      destroy_buffer(buf_sc_adj_offsets_);
      destroy_buffer(buf_sc_adj_partners_);
      destroy_buffer(buf_sc_offsets_);
      destroy_buffer(buf_jl_offsets_);
      destroy_buffer(buf_jl_data_);
      destroy_buffer(buf_influence_words_);
      if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
      if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
      if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
      vkDestroyDevice(device_, nullptr);
      device_ = VK_NULL_HANDLE;
    }
    if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
      auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      if (destroy_fn != nullptr) destroy_fn(instance_, debug_messenger_, nullptr);
      debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
      vkDestroyInstance(instance_, nullptr);
      instance_ = VK_NULL_HANDLE;
    }
  }

  RobotArtifact artifact_;
  std::string device_name_;
  std::atomic<std::uint32_t> validation_errors_{0u};

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  std::uint32_t compute_queue_family_ = 0;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue compute_queue_ = VK_NULL_HANDLE;
  VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

  ComputePipelineHandle kin_pipe_{};
  ComputePipelineHandle kin_bwd_pipe_{};
  ComputePipelineHandle sc_pipe_{};
  ComputePipelineHandle scene_pipe_{};
  ComputePipelineHandle scene_swept_pipe_{};
  ComputePipelineHandle mesh_sdf_pipe_{};
  ComputePipelineHandle scene_mesh_pipe_{};
  ComputePipelineHandle scene_mesh_swept_pipe_{};
  ComputePipelineHandle pba3d_flood_z_pipe_{};
  ComputePipelineHandle pba3d_maurer_pipe_{};
  ComputePipelineHandle pba3d_color_pipe_{};
  ComputePipelineHandle filter_depth_pipe_{};
  ComputePipelineHandle crba_fwd_pipe_{};
  ComputePipelineHandle crba_bwd_pipe_{};
  ComputePipelineHandle rnea_bwd_pipe_{};
  ComputePipelineHandle pose_pipe_{};
  ComputePipelineHandle bound_pipe_{};
  ComputePipelineHandle lbfgs_prep_pipe_{};
  ComputePipelineHandle ls_pipe_{};
  ComputePipelineHandle lbfgs_step_pipe_{};
  ComputePipelineHandle bspline_fwd_pipe_{};
  ComputePipelineHandle bspline_bwd_pipe_{};
  ComputePipelineHandle bspline_dt_pipe_{};
  ComputePipelineHandle cspace_cost_pipe_{};
  ComputePipelineHandle rnea_fwd_pipe_{};
  ComputePipelineHandle cost_reduce_pipe_{};

  // Phase 3-A reusable SSBOs
  VkBufferHandle p3_dummy_{};
  VkBufferHandle p3_vel_bounds_{};
  VkBufferHandle p3_acc_bounds_{};
  VkBufferHandle p3_jerk_bounds_{};
  VkBufferHandle p3_effort_bounds_{};
  VkBufferHandle p3_link_masses_com_{};
  VkBufferHandle p3_link_inertias_{};
  VkBufferHandle p3_gravity_{};
  VkBufferHandle p3_buf_[22]{};

  // Static robot artifact SSBOs
  VkBufferHandle buf_fixed_transforms_{};
  VkBufferHandle buf_joint_map_type_{};
  VkBufferHandle buf_joint_map_{};
  VkBufferHandle buf_link_map_{};
  VkBufferHandle buf_tool_frame_map_{};
  VkBufferHandle buf_joint_offset_map_{};
  VkBufferHandle buf_tj_offsets_{};
  VkBufferHandle buf_tj_data_{};
  VkBufferHandle buf_link_sphere_map_{};
  VkBufferHandle buf_link_spheres_{};
  VkBufferHandle buf_sc_pairs_{};
  VkBufferHandle buf_sc_adj_offsets_{};
  VkBufferHandle buf_sc_adj_partners_{};
  VkBufferHandle buf_sc_offsets_{};
  VkBufferHandle buf_jl_offsets_{};
  VkBufferHandle buf_jl_data_{};
  VkBufferHandle buf_influence_words_{};
  VkBufferHandle buf_joint_bounds_{};

  // Persistent pooled batch workspace SSBOs (zero per-call allocation in steady state)
  std::int32_t ws_batch_capacity_ = 0;
  VkBufferHandle ws_q_{};
  VkBufferHandle ws_cumul_{};
  VkBufferHandle ws_tool_pos_{};
  VkBufferHandle ws_tool_quat_{};
  VkBufferHandle ws_jac_{};
  VkBufferHandle ws_spheres_{};
  VkBufferHandle ws_sc_dist_{};
  VkBufferHandle ws_scene_dist_{};
  VkBufferHandle ws_grad_spheres_{};
  VkBufferHandle ws_grad_tool_pos_{};
  VkBufferHandle ws_grad_tool_quat_{};
  VkBufferHandle ws_grad_q_{};
  std::unordered_map<VkDescriptorSet, std::vector<std::pair<VkBuffer, VkDeviceSize>>> dset_cache_;
  std::size_t hybrid_min_elements_ = 0;
  std::unique_ptr<ComputeBackend> cpu_hybrid_;
  VkBufferHandle ws_swept_speed_dt_{};
  VkBufferHandle ws_sphere_mask_{};

  // Persistent cached scene SSBOs (keyed by unique SceneRuntime::id() + version() to prevent ABA aliasing)
  std::uint64_t cached_scene_id_ = 0u;
  std::uint64_t cached_scene_version_ = 0u;
  VkBufferHandle sc_cuboids_{};
  VkBufferHandle sc_capsules_{};
  VkBufferHandle sc_cylinders_{};
  VkBufferHandle sc_voxel_grids_{};
  VkBufferHandle sc_voxel_data_{};
  VkBufferHandle sc_meshes_{};
  VkBufferHandle sc_mesh_bvh_nodes_{};
  VkBufferHandle sc_mesh_triangles_{};
  VkBufferHandle sc_mesh_tri_normals_{};

  // Persistent pooled Phase 2 IK / L-BFGS workspace SSBOs
  std::int32_t ik_cap_problems_ = 0;
  std::int32_t ik_cap_goal_poses_ = 0;
  std::int32_t ik_cap_opt_dim_ = 0;
  std::int32_t ik_cap_k_ = 0;
  std::int32_t ik_cap_m_ = 0;
  VkBufferHandle ik_goal_pos_{};
  VkBufferHandle ik_goal_quat_{};
  VkBufferHandle ik_pose_cost_{};
  VkBufferHandle ik_pos_err_{};
  VkBufferHandle ik_ori_err_{};
  VkBufferHandle ik_goal_idx_{};
  VkBufferHandle ik_pose_grad_q_{};
  VkBufferHandle ik_retract_q_{};
  VkBufferHandle ik_dof_w_{};
  VkBufferHandle ik_step_max_{};
  VkBufferHandle ik_scales_{};
  VkBufferHandle ik_best_cost_{};
  VkBufferHandle ik_best_action_{};
  VkBufferHandle ik_exp_cost_{};
  VkBufferHandle ik_exp_action_{};
  VkBufferHandle ik_exp_grad_{};
  VkBufferHandle ik_sel_cost_{};
  VkBufferHandle ik_sel_action_{};
  VkBufferHandle ik_sel_grad_{};
  VkBufferHandle ik_x0_{};
  VkBufferHandle ik_grad0_{};
  VkBufferHandle ik_step_dir_{};
  VkBufferHandle ik_candidates_{};
  VkBufferHandle ik_rho_{};
  VkBufferHandle ik_y_{};
  VkBufferHandle ik_s_{};
  VkBufferHandle ik_int_state_{};
  VkBufferHandle ik_beta_{};
};

}  // namespace

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact& artifact,
    const std::string& spirv_dir,
    bool enable_validation,
    std::string& error_out) {
  auto backend = std::make_unique<VulkanBackend>(artifact);
  if (!backend->init(spirv_dir, enable_validation, error_out)) {
    return nullptr;
  }
  return backend;
}

#endif

}  // namespace vkrobo
