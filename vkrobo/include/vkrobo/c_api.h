// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(VKROBO_BUILD)
#define VKROBO_API __declspec(dllexport)
#else
#define VKROBO_API __declspec(dllimport)
#endif
#else
#define VKROBO_API __attribute__((visibility("default")))
#endif

typedef struct VkroboRobotRuntime VkroboRobotRuntime;

typedef enum VkroboBackendKind {
  VKROBO_BACKEND_CPU = 0,
  VKROBO_BACKEND_VULKAN = 1,
} VkroboBackendKind;

/** Robot dimensions fixed by the exported artifact (mirrors CuroboRobotInfo). */
typedef struct VkroboRobotInfo {
  int num_links;
  int num_dof;
  int num_tool_frames;
} VkroboRobotInfo;

/**
 * Host tensors for fused forward kinematics and geometric Jacobians.
 *
 * - joint_positions: [batch_size, horizon, num_dof]
 * - link_positions: [batch_size, horizon, num_tool_frames, 3]
 * - link_quaternions: [batch_size, horizon, num_tool_frames, 4] (wxyz)
 * - link_jacobians: [batch_size, horizon, num_tool_frames, 6, num_dof]
 *   (world-frame linear xyz followed by angular xyz)
 */
typedef struct VkroboKinematicsRequest {
  const float* joint_positions;
  float* link_positions;
  float* link_quaternions;
  float* link_jacobians;
  int batch_size;
  int horizon;
} VkroboKinematicsRequest;

/** Return the calling thread's most recent runtime error. */
VKROBO_API const char* vkrobo_last_error(void);

/**
 * Load a robot artifact using the requested backend.
 * When backend == VKROBO_BACKEND_VULKAN, spirv_dir must point to compiled SPIR-V shaders.
 * For VKROBO_BACKEND_CPU, spirv_dir may be NULL.
 */
VKROBO_API int vkrobo_robot_create(
    const char* artifact_dir,
    int backend,
    const char* spirv_dir,
    VkroboRobotRuntime** runtime);

/** Destroy a robot runtime. Passing NULL is allowed. */
VKROBO_API void vkrobo_robot_destroy(VkroboRobotRuntime* runtime);

/** Read dimensions fixed by the robot artifact. */
VKROBO_API int vkrobo_robot_get_info(
    VkroboRobotRuntime* runtime,
    VkroboRobotInfo* info);

/** Return an artifact-owned joint name, or NULL on error. */
VKROBO_API const char* vkrobo_robot_joint_name(
    VkroboRobotRuntime* runtime,
    int joint_index);

/** Return an artifact-owned tool-frame name, or NULL on error. */
VKROBO_API const char* vkrobo_robot_tool_frame_name(
    VkroboRobotRuntime* runtime,
    int tool_frame_index);

/** Compute fused forward kinematics and geometric Jacobians. */
VKROBO_API int vkrobo_robot_compute_kinematics(
    VkroboRobotRuntime* runtime,
    const VkroboKinematicsRequest* request);

#ifdef __cplusplus
}
#endif
