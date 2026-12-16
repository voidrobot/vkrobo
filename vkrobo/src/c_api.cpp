// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Mirrors upstream reference/curobo/cpp_runtime/robot/src/c_api.cpp.
#include "vkrobo/c_api.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"

struct VkroboRobotRuntime {
  vkrobo::RobotArtifact artifact;
  std::unique_ptr<vkrobo::ComputeBackend> backend;
};

namespace {

thread_local std::string g_last_error;

int fail_int(const std::string& msg) {
  g_last_error = msg;
  return -1;
}

const char* fail_ptr(const std::string& msg) {
  g_last_error = msg;
  return nullptr;
}

}  // namespace

extern "C" {

const char* vkrobo_last_error(void) {
  return g_last_error.c_str();
}

int vkrobo_robot_create(
    const char* artifact_dir,
    int backend,
    const char* spirv_dir,
    VkroboRobotRuntime** runtime) {
  if (runtime == nullptr) {
    return fail_int("vkrobo_robot_create: runtime output pointer must not be null");
  }
  *runtime = nullptr;
  if (artifact_dir == nullptr || artifact_dir[0] == '\0') {
    return fail_int("vkrobo_robot_create: artifact_dir must not be null or empty");
  }
  try {
    auto handle = std::make_unique<VkroboRobotRuntime>();
    std::string err;
    if (!vkrobo::load_robot_artifact(artifact_dir, handle->artifact, err)) {
      return fail_int(err);
    }
    if (backend == VKROBO_BACKEND_CPU) {
      handle->backend = vkrobo::create_cpu_backend(handle->artifact);
    } else if (backend == VKROBO_BACKEND_VULKAN) {
      if (spirv_dir == nullptr || spirv_dir[0] == '\0') {
        return fail_int("vkrobo_robot_create: spirv_dir required for Vulkan backend");
      }
      handle->backend = vkrobo::create_vulkan_backend(
          handle->artifact, spirv_dir, /*enable_validation=*/false, err);
      if (!handle->backend) {
        return fail_int(err.empty() ? "failed to create Vulkan backend" : err);
      }
    } else {
      return fail_int("vkrobo_robot_create: invalid backend kind");
    }
    *runtime = handle.release();
    g_last_error.clear();
    return 0;
  } catch (const std::exception& ex) {
    return fail_int(ex.what());
  } catch (...) {
    return fail_int("unknown C++ exception");
  }
}

void vkrobo_robot_destroy(VkroboRobotRuntime* runtime) {
  delete runtime;
}

int vkrobo_robot_get_info(
    VkroboRobotRuntime* runtime,
    VkroboRobotInfo* info) {
  if (runtime == nullptr || !runtime->backend) {
    return fail_int("vkrobo_robot_get_info: runtime must not be null");
  }
  if (info == nullptr) {
    return fail_int("vkrobo_robot_get_info: info must not be null");
  }
  info->num_links = runtime->artifact.num_links;
  info->num_dof = runtime->artifact.num_dof;
  info->num_tool_frames = runtime->artifact.num_tool_frames;
  g_last_error.clear();
  return 0;
}

const char* vkrobo_robot_joint_name(
    VkroboRobotRuntime* runtime,
    int joint_index) {
  if (runtime == nullptr || !runtime->backend) {
    return fail_ptr("vkrobo_robot_joint_name: runtime must not be null");
  }
  if (joint_index < 0 ||
      static_cast<std::size_t>(joint_index) >= runtime->artifact.joint_names.size()) {
    return fail_ptr("vkrobo_robot_joint_name: joint_index out of range");
  }
  g_last_error.clear();
  return runtime->artifact.joint_names[static_cast<std::size_t>(joint_index)].c_str();
}

const char* vkrobo_robot_tool_frame_name(
    VkroboRobotRuntime* runtime,
    int tool_frame_index) {
  if (runtime == nullptr || !runtime->backend) {
    return fail_ptr("vkrobo_robot_tool_frame_name: runtime must not be null");
  }
  if (tool_frame_index < 0 ||
      static_cast<std::size_t>(tool_frame_index) >= runtime->artifact.tool_frames.size()) {
    return fail_ptr("vkrobo_robot_tool_frame_name: tool_frame_index out of range");
  }
  g_last_error.clear();
  return runtime->artifact.tool_frames[static_cast<std::size_t>(tool_frame_index)].c_str();
}

int vkrobo_robot_compute_kinematics(
    VkroboRobotRuntime* runtime,
    const VkroboKinematicsRequest* request) {
  if (runtime == nullptr || !runtime->backend) {
    return fail_int("vkrobo_robot_compute_kinematics: runtime must not be null");
  }
  if (request == nullptr) {
    return fail_int("vkrobo_robot_compute_kinematics: request must not be null");
  }
  if (request->batch_size <= 0 || request->horizon <= 0) {
    return fail_int("vkrobo_robot_compute_kinematics: batch_size and horizon must be > 0");
  }
  if (request->joint_positions == nullptr || request->link_positions == nullptr ||
      request->link_quaternions == nullptr || request->link_jacobians == nullptr) {
    return fail_int("vkrobo_robot_compute_kinematics: tensor pointers must not be null");
  }
  const std::int64_t bh64 =
      static_cast<std::int64_t>(request->batch_size) * static_cast<std::int64_t>(request->horizon);
  if (bh64 > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
    return fail_int("vkrobo_robot_compute_kinematics: batch_size * horizon overflow");
  }
  const std::int32_t total = static_cast<std::int32_t>(bh64);
  const std::int32_t D = runtime->artifact.num_dof;
  const std::int32_t T = runtime->artifact.num_tool_frames;
  if (D <= 0 || T <= 0) {
    return fail_int("vkrobo_robot_compute_kinematics: invalid artifact dimensions");
  }
  const std::size_t total_sz = static_cast<std::size_t>(total);
  const std::size_t d_sz = static_cast<std::size_t>(D);
  const std::size_t t_sz = static_cast<std::size_t>(T);
  constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
  if (total_sz > kMaxSz / t_sz || (total_sz * t_sz) > kMaxSz / 6u ||
      (total_sz * t_sz * 6u) > kMaxSz / d_sz) {
    return fail_int("vkrobo_robot_compute_kinematics: output tensor size overflow");
  }

  try {
    std::vector<float> q(
        request->joint_positions,
        request->joint_positions + static_cast<std::size_t>(total) * static_cast<std::size_t>(D));
    vkrobo::KinematicsOutput out{};
    std::string err;
    if (!runtime->backend->compute_kinematics(q, total, out, err)) {
      return fail_int(err);
    }
    const std::size_t pos_n = static_cast<std::size_t>(total) * static_cast<std::size_t>(T) * 3u;
    const std::size_t quat_n = static_cast<std::size_t>(total) * static_cast<std::size_t>(T) * 4u;
    const std::size_t jac_n = static_cast<std::size_t>(total) * static_cast<std::size_t>(T) * 6u * static_cast<std::size_t>(D);
    if (out.tool_positions.size() != pos_n ||
        out.tool_quaternions_wxyz.size() != quat_n ||
        out.tool_jacobians.size() != jac_n) {
      return fail_int("vkrobo_robot_compute_kinematics: internal output size mismatch");
    }
    std::copy_n(out.tool_positions.data(), pos_n, request->link_positions);
    std::copy_n(out.tool_quaternions_wxyz.data(), quat_n, request->link_quaternions);
    std::copy_n(out.tool_jacobians.data(), jac_n, request->link_jacobians);
    g_last_error.clear();
    return 0;
  } catch (const std::exception& ex) {
    return fail_int(ex.what());
  } catch (...) {
    return fail_int("unknown C++ exception");
  }
}

}  // extern "C"
