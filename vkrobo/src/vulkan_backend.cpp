// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/compute_backend.h"
#include "vkrobo/target_limits.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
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
    if (artifact_.num_links > 64) {
      err = "num_links exceeds shader register array limit (64)";
      return false;
    }
    if (!create_instance(enable_validation, err)) return false;
    if (!select_device_and_queue(err)) return false;
    if (!create_pools_and_sync(err)) return false;
    if (!upload_static_artifact(err)) return false;
    if (!create_pipeline(spirv_dir + "/kinematics_forward.comp.spv", 16u, sizeof(KinematicsPushConstants), kin_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/kinematics_backward.comp.spv", 13u, sizeof(KinematicsBackwardPushConstants), kin_bwd_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/self_collision.comp.spv", 5u, sizeof(SelfCollisionPushConstants), sc_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_collision.comp.spv", 9u, sizeof(SceneCollisionPushConstants), scene_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/pose_cost.comp.spv", 10u, sizeof(PoseCostPushConstants), pose_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/bound_cost.comp.spv", 9u, sizeof(BoundCostPushConstants), bound_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/lbfgs_prepare.comp.spv", 16u, sizeof(LbfgsPreparePushConstants), lbfgs_prep_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/line_search.comp.spv", 15u, sizeof(LineSearchPushConstants), ls_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/lbfgs_step.comp.spv", 13u, sizeof(LbfgsStepPushConstants), lbfgs_step_pipe_, err)) return false;
    // Pre-allocate minimum scene & workspace buffers so steady-state dispatches do zero allocations.
    if (!ensure_scene_buffers(1u, 1u, 1u, 1u, 4u, err)) return false;
    if (!ensure_batch_workspace(1, err)) return false;
    if (!ensure_ik_workspace(1, 1, std::max(artifact_.num_dof, 1), 1, 1, err)) return false;
    return true;
  }

  BackendKind kind() const noexcept override { return BackendKind::kVulkan; }
  std::string device_name() const override { return device_name_; }
  std::uint32_t validation_error_count() const noexcept override {
    return validation_errors_.load(std::memory_order_relaxed);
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
    if (batch_size <= 0 || opt_dim <= 0 || K <= 0 || K > 32) {
      err = "Invalid dimensions for Vulkan compute_line_search_step";
      return false;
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
    if (batch_size <= 0 || opt_dim <= 0 || M <= 0 || M > 128 || K <= 0 || K > 32) {
      err = "Invalid dimensions for Vulkan compute_lbfgs_step";
      return false;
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
        K <= 0 || K > 32 || M <= 0 || M > 128 || config.lbfgs_iterations < 0) {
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
    const int n_goal_poses = batch_size * T * num_goalset;
    if (!ensure_batch_workspace(PK, err)) return false;
    if (!ensure_ik_workspace(P, n_goal_poses, D, K, M, err)) return false;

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
    std::vector<float> ones_dof(static_cast<std::size_t>(D), 1.0f);
    safe_memcpy(ik_dof_w_.mapped, ones_dof.data(), static_cast<std::size_t>(D) * sizeof(float));
    std::vector<float> step_max(static_cast<std::size_t>(D), 0.0f);
    for (int j = 0; j < D; ++j) {
      const float range = std::fabs(artifact_.joint_position_bounds[D + j] - artifact_.joint_position_bounds[j]);
      step_max[static_cast<std::size_t>(j)] = config.lbfgs_step_scale * range;
    }
    safe_memcpy(ik_step_max_.mapped, step_max.data(), static_cast<std::size_t>(D) * sizeof(float));
    safe_memcpy(ik_scales_.mapped, config.line_search_scales.data(), static_cast<std::size_t>(K) * sizeof(float));

    const SceneData& sc = active_scene.data();
    const float sc_w = config.check_self_collision ? config.self_collision_weight : 0.0f;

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

      cmd_compute_barrier(cmd_, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

      vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.pipeline);
      vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, scene_pipe_.layout, 0, 1, &scene_pipe_.dset, 0, nullptr);
      vkCmdPushConstants(cmd_, scene_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scene_pc), &scene_pc);
      vkCmdDispatch(cmd_, static_cast<std::uint32_t>(n_eval), 1, 1);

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
        config.line_search_backtracking ? 1 : 0, 10,
        config.line_search_c1, config.line_search_c2, 0.0f, 0.0f};
    const LbfgsStepPushConstants step_pc{
        P, M, D, K, config.lbfgs_stable_mode ? 1 : 0,
        config.lbfgs_use_geometric_scaling ? 1 : 0, config.lbfgs_scale_step ? 1 : 0,
        config.lbfgs_epsilon};

    // 3. Main L-BFGS loop (fully GPU-resident)
    for (int iter = 0; iter < config.lbfgs_iterations; ++iter) {
      cmd_compute_to_transfer_barrier(cmd_);
      VkBufferCopy copy_region{};
      copy_region.size = static_cast<VkDeviceSize>(PK) * D * sizeof(float);
      vkCmdCopyBuffer(cmd_, ik_candidates_.buffer, ws_q_.buffer, 1, &copy_region);
      vkCmdFillBuffer(cmd_, ws_scene_dist_.buffer, 0, static_cast<VkDeviceSize>(PK) * sizeof(float), 0u);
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

 private:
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

  std::int32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    std::int32_t fallback = -1;
    for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0) continue;
      const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & required) == required) {
        if ((flags & preferred) == preferred) return static_cast<std::int32_t>(i);
        if (fallback < 0) fallback = static_cast<std::int32_t>(i);
      }
    }
    return fallback;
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
    const std::int32_t mem_idx = find_memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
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
      vkDestroyBuffer(device_, h.buffer, nullptr);
      h.buffer = VK_NULL_HANDLE;
    }
    if (h.memory != VK_NULL_HANDLE) {
      vkFreeMemory(device_, h.memory, nullptr);
      h.memory = VK_NULL_HANDLE;
    }
    h.size = 0;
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
    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (std::size_t i = 0; i < buffers.size(); ++i) {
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
    });
    update_dset(scene_pipe_.dset, {
        &ws_spheres_, &sc_cuboids_, &sc_capsules_, &sc_cylinders_,
        &sc_voxel_grids_, &sc_voxel_data_, &ws_sphere_mask_, &ws_scene_dist_, &ws_grad_spheres_,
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
        !create_storage_buffer(B * D * sizeof(float), nullptr, ws_grad_q_, err)) {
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
    ws_batch_capacity_ = 0;
  }

  static void safe_memcpy(void* dst, const void* src, std::size_t bytes) noexcept {
    if (bytes > 0u) {
      std::memcpy(dst, src, bytes);
    }
  }

  bool ensure_scene_buffers(
      std::size_t n_cub, std::size_t n_cap, std::size_t n_cyl,
      std::size_t n_vox, std::size_t n_vox_floats, std::string& err) {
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
        grow(sc_voxel_data_, n_vox_floats * sizeof(float));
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
            sc.voxel_grids.size(), sc.voxel_esdf_data.size(), err)) {
      return false;
    }
    if (!sc.cuboids.empty()) std::memcpy(sc_cuboids_.mapped, sc.cuboids.data(), sc.cuboids.size() * sizeof(CuboidObstacle));
    if (!sc.capsules.empty()) std::memcpy(sc_capsules_.mapped, sc.capsules.data(), sc.capsules.size() * sizeof(CapsuleObstacle));
    if (!sc.cylinders.empty()) std::memcpy(sc_cylinders_.mapped, sc.cylinders.data(), sc.cylinders.size() * sizeof(CylinderObstacle));
    if (!sc.voxel_grids.empty()) std::memcpy(sc_voxel_grids_.mapped, sc.voxel_grids.data(), sc.voxel_grids.size() * sizeof(VoxelGridHeader));
    if (!sc.voxel_esdf_data.empty()) std::memcpy(sc_voxel_data_.mapped, sc.voxel_esdf_data.data(), sc.voxel_esdf_data.size() * sizeof(float));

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
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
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
      destroy_pipeline(pose_pipe_);
      destroy_pipeline(bound_pipe_);
      destroy_pipeline(lbfgs_prep_pipe_);
      destroy_pipeline(ls_pipe_);
      destroy_pipeline(lbfgs_step_pipe_);
      destroy_ik_workspace();
      destroy_workspace_buffers();
      destroy_buffer(buf_joint_bounds_);
      destroy_buffer(sc_cuboids_);
      destroy_buffer(sc_capsules_);
      destroy_buffer(sc_cylinders_);
      destroy_buffer(sc_voxel_grids_);
      destroy_buffer(sc_voxel_data_);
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
  ComputePipelineHandle pose_pipe_{};
  ComputePipelineHandle bound_pipe_{};
  ComputePipelineHandle lbfgs_prep_pipe_{};
  ComputePipelineHandle ls_pipe_{};
  ComputePipelineHandle lbfgs_step_pipe_{};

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
  VkBufferHandle ws_sphere_mask_{};

  // Persistent cached scene SSBOs (keyed by unique SceneRuntime::id() + version() to prevent ABA aliasing)
  std::uint64_t cached_scene_id_ = 0u;
  std::uint64_t cached_scene_version_ = 0u;
  VkBufferHandle sc_cuboids_{};
  VkBufferHandle sc_capsules_{};
  VkBufferHandle sc_cylinders_{};
  VkBufferHandle sc_voxel_grids_{};
  VkBufferHandle sc_voxel_data_{};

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
