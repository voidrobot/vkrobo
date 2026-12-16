// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/perception/robot_segmenter.py & cv.py.
#include "vkrobo/robot_segmenter.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace vkrobo {
namespace {

std::array<float, 4> normalize_quat_wxyz(const std::array<float, 4>& q) noexcept {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(n > 0.0f) || !std::isfinite(n)) return {1.0f, 0.0f, 0.0f, 0.0f};
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

std::array<float, 3> rotate_quat_wxyz(const std::array<float, 4>& q, const std::array<float, 3>& v) noexcept {
  const float w = q[0], x = q[1], y = q[2], z = q[3];
  const float tx = 2.0f * (y * v[2] - z * v[1]);
  const float ty = 2.0f * (z * v[0] - x * v[2]);
  const float tz = 2.0f * (x * v[1] - y * v[0]);
  return {
      v[0] + w * tx + y * tz - z * ty,
      v[1] + w * ty + z * tx - x * tz,
      v[2] + w * tz + x * ty - y * tx};
}

}  // namespace

RobotSegmenter::RobotSegmenter(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    float distance_threshold)
    : artifact_(artifact), backend_(backend), distance_threshold_(distance_threshold) {
  if (!std::isfinite(distance_threshold_) || distance_threshold_ < 0.0f) {
    throw std::invalid_argument("RobotSegmenter: distance_threshold must be finite and >= 0");
  }
}

void RobotSegmenter::set_distance_threshold(float threshold) {
  if (!std::isfinite(threshold) || threshold < 0.0f) {
    throw std::invalid_argument("RobotSegmenter: distance_threshold must be finite and >= 0");
  }
  distance_threshold_ = threshold;
}

bool RobotSegmenter::segment_depth_image(
    const DepthCameraObservation& obs,
    const std::vector<float>& q_joint,
    RobotSegmentationOutput& out,
    std::string& error_out) {
  if (obs.width <= 0 || obs.height <= 0) {
    error_out = "RobotSegmenter: width and height must be positive";
    return false;
  }
  const std::size_t num_pixels = static_cast<std::size_t>(obs.width) * static_cast<std::size_t>(obs.height);
  if (obs.depth_image.size() != num_pixels) {
    error_out = "RobotSegmenter: depth_image size mismatch";
    return false;
  }
  if (!std::isfinite(obs.intrinsics.fx) || !(obs.intrinsics.fx > 0.0f) ||
      !std::isfinite(obs.intrinsics.fy) || !(obs.intrinsics.fy > 0.0f) ||
      !std::isfinite(obs.intrinsics.cx) || !std::isfinite(obs.intrinsics.cy) ||
      !std::isfinite(obs.intrinsics.depth_to_meter) || !(obs.intrinsics.depth_to_meter > 0.0f)) {
    error_out = "RobotSegmenter: invalid camera intrinsics";
    return false;
  }
  if (static_cast<std::int32_t>(q_joint.size()) != artifact_.num_dof) {
    error_out = "RobotSegmenter: q_joint size mismatch";
    return false;
  }

  KinematicsOutput kin_out;
  if (!backend_.compute_kinematics(q_joint, 1, kin_out, error_out)) {
    return false;
  }

  const int S = artifact_.num_spheres;
  const std::array<float, 4> q_cam = normalize_quat_wxyz(obs.camera_quaternion_wxyz);
  const float inv_fx = 1.0f / obs.intrinsics.fx;
  const float inv_fy = 1.0f / obs.intrinsics.fy;
  const float scale = obs.intrinsics.depth_to_meter;

  out.mask.assign(num_pixels, 0u);
  out.filtered_depth = obs.depth_image;

  for (std::int32_t v = 0; v < obs.height; ++v) {
    const float ry = (static_cast<float>(v) - obs.intrinsics.cy) * inv_fy * scale;
    for (std::int32_t u = 0; u < obs.width; ++u) {
      const std::size_t pix = static_cast<std::size_t>(v) * static_cast<std::size_t>(obs.width) +
                              static_cast<std::size_t>(u);
      const float d = obs.depth_image[pix];
      // Matches upstream robot_segmenter.py:332: NaN, Inf, <=0 stay unmasked & unmodified
      if (!std::isfinite(d) || !(d > 0.0f)) {
        continue;
      }
      const float rx = (static_cast<float>(u) - obs.intrinsics.cx) * inv_fx * scale;
      const std::array<float, 3> p_cam{d * rx, d * ry, d * scale};
      const std::array<float, 3> p_rot = rotate_quat_wxyz(q_cam, p_cam);
      const float px = p_rot[0] + obs.camera_position[0];
      const float py = p_rot[1] + obs.camera_position[1];
      const float pz = p_rot[2] + obs.camera_position[2];

      float max_signed = -std::numeric_limits<float>::infinity();
      for (int s = 0; s < S; ++s) {
        const float sr = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 3)];
        if (sr < 0.0f) continue;
        const float dx = px - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 0)];
        const float dy = py - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 1)];
        const float dz = pz - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 2)];
        const float signed_d = sr - std::sqrt(dx * dx + dy * dy + dz * dz);
        if (signed_d > max_signed) max_signed = signed_d;
      }

      if (max_signed > -distance_threshold_) {
        out.mask[pix] = 1u;
        out.filtered_depth[pix] = 0.0f;
      }
    }
  }
  return true;
}

bool RobotSegmenter::segment_point_cloud(
    const std::vector<float>& points_robot_xyz,
    const std::vector<float>& q_joint,
    std::vector<std::uint8_t>& out_mask,
    std::string& error_out) {
  if (points_robot_xyz.size() % 3u != 0u) {
    error_out = "RobotSegmenter: points_robot_xyz must have length 3 * N";
    return false;
  }
  if (static_cast<std::int32_t>(q_joint.size()) != artifact_.num_dof) {
    error_out = "RobotSegmenter: q_joint size mismatch";
    return false;
  }
  KinematicsOutput kin_out;
  if (!backend_.compute_kinematics(q_joint, 1, kin_out, error_out)) {
    return false;
  }
  const std::size_t N = points_robot_xyz.size() / 3u;
  const int S = artifact_.num_spheres;
  out_mask.assign(N, 0u);
  for (std::size_t i = 0; i < N; ++i) {
    const float px = points_robot_xyz[i * 3u + 0u];
    const float py = points_robot_xyz[i * 3u + 1u];
    const float pz = points_robot_xyz[i * 3u + 2u];
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
    float max_signed = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < S; ++s) {
      const float sr = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 3)];
      if (sr < 0.0f) continue;
      const float dx = px - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 0)];
      const float dy = py - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 1)];
      const float dz = pz - kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 2)];
      const float signed_d = sr - std::sqrt(dx * dx + dy * dy + dz * dz);
      if (signed_d > max_signed) max_signed = signed_d;
    }
    if (max_signed > -distance_threshold_) {
      out_mask[i] = 1u;
    }
  }
  return true;
}

}  // namespace vkrobo
