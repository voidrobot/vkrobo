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
  // Inverse camera rotation q_cam^{-1} = (w, -x, -y, -z) transforms robot spheres into camera frame once.
  const std::array<float, 4> q_cam_inv{q_cam[0], -q_cam[1], -q_cam[2], -q_cam[3]};
  const float inv_fx = 1.0f / obs.intrinsics.fx;
  const float inv_fy = 1.0f / obs.intrinsics.fy;
  const float scale = obs.intrinsics.depth_to_meter;

  // Pre-transform active spheres to camera frame, precompute r_eff^2, and build tight 3D AABB.
  struct CamSphere {
    float x, y, z, r_eff_sq;
  };
  std::vector<CamSphere> cam_spheres;
  cam_spheres.reserve(static_cast<std::size_t>(S));
  float aabb_min_x = std::numeric_limits<float>::infinity();
  float aabb_min_y = std::numeric_limits<float>::infinity();
  float aabb_min_z = std::numeric_limits<float>::infinity();
  float aabb_max_x = -std::numeric_limits<float>::infinity();
  float aabb_max_y = -std::numeric_limits<float>::infinity();
  float aabb_max_z = -std::numeric_limits<float>::infinity();

  for (int s = 0; s < S; ++s) {
    const float sr = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 3)];
    if (sr < 0.0f) continue;
    const float r_eff = sr + distance_threshold_;
    if (!(r_eff > 0.0f)) continue;
    const std::array<float, 3> rel{
        kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 0)] - obs.camera_position[0],
        kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 1)] - obs.camera_position[1],
        kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 2)] - obs.camera_position[2]};
    const std::array<float, 3> c_cam = rotate_quat_wxyz(q_cam_inv, rel);
    cam_spheres.push_back({c_cam[0], c_cam[1], c_cam[2], r_eff * r_eff});
    aabb_min_x = std::min(aabb_min_x, c_cam[0] - r_eff);
    aabb_min_y = std::min(aabb_min_y, c_cam[1] - r_eff);
    aabb_min_z = std::min(aabb_min_z, c_cam[2] - r_eff);
    aabb_max_x = std::max(aabb_max_x, c_cam[0] + r_eff);
    aabb_max_y = std::max(aabb_max_y, c_cam[1] + r_eff);
    aabb_max_z = std::max(aabb_max_z, c_cam[2] + r_eff);
  }

  out.mask.assign(num_pixels, 0u);
  out.filtered_depth = obs.depth_image;
  if (cam_spheres.empty()) return true;

  const std::size_t n_active = cam_spheres.size();
  const CamSphere* sp_ptr = cam_spheres.data();
  const float* depth_ptr = obs.depth_image.data();
  std::uint8_t* mask_ptr = out.mask.data();
  float* filt_ptr = out.filtered_depth.data();

  for (std::int32_t v = 0; v < obs.height; ++v) {
    const float ry = (static_cast<float>(v) - obs.intrinsics.cy) * inv_fy * scale;
    const std::size_t row_off = static_cast<std::size_t>(v) * static_cast<std::size_t>(obs.width);
    for (std::int32_t u = 0; u < obs.width; ++u) {
      const std::size_t pix = row_off + static_cast<std::size_t>(u);
      const float d = depth_ptr[pix];
      // Matches upstream robot_segmenter.py:332: NaN, Inf, <=0 stay unmasked & unmodified
      if (!std::isfinite(d) || !(d > 0.0f)) continue;
      const float pz = d * scale;
      if (pz < aabb_min_z || pz > aabb_max_z) continue;
      const float py = d * ry;
      if (py < aabb_min_y || py > aabb_max_y) continue;
      const float px = d * ((static_cast<float>(u) - obs.intrinsics.cx) * inv_fx * scale);
      if (px < aabb_min_x || px > aabb_max_x) continue;

      for (std::size_t s = 0; s < n_active; ++s) {
        const float dx = px - sp_ptr[s].x;
        const float dy = py - sp_ptr[s].y;
        const float dz = pz - sp_ptr[s].z;
        if (dx * dx + dy * dy + dz * dz < sp_ptr[s].r_eff_sq) {
          mask_ptr[pix] = 1u;
          filt_ptr[pix] = 0.0f;
          break;
        }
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

  struct ActSphere {
    float x, y, z, r_eff_sq;
  };
  std::vector<ActSphere> spheres;
  spheres.reserve(static_cast<std::size_t>(S));
  float aabb_min_x = std::numeric_limits<float>::infinity();
  float aabb_min_y = std::numeric_limits<float>::infinity();
  float aabb_min_z = std::numeric_limits<float>::infinity();
  float aabb_max_x = -std::numeric_limits<float>::infinity();
  float aabb_max_y = -std::numeric_limits<float>::infinity();
  float aabb_max_z = -std::numeric_limits<float>::infinity();
  for (int s = 0; s < S; ++s) {
    const float sr = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 3)];
    if (sr < 0.0f) continue;
    const float r_eff = sr + distance_threshold_;
    if (!(r_eff > 0.0f)) continue;
    const float sx = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 0)];
    const float sy = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 1)];
    const float sz = kin_out.robot_spheres[static_cast<std::size_t>(s * 4 + 2)];
    spheres.push_back({sx, sy, sz, r_eff * r_eff});
    aabb_min_x = std::min(aabb_min_x, sx - r_eff);
    aabb_min_y = std::min(aabb_min_y, sy - r_eff);
    aabb_min_z = std::min(aabb_min_z, sz - r_eff);
    aabb_max_x = std::max(aabb_max_x, sx + r_eff);
    aabb_max_y = std::max(aabb_max_y, sy + r_eff);
    aabb_max_z = std::max(aabb_max_z, sz + r_eff);
  }
  if (spheres.empty()) return true;

  const std::size_t n_active = spheres.size();
  const ActSphere* sp_ptr = spheres.data();
  for (std::size_t i = 0; i < N; ++i) {
    const float px = points_robot_xyz[i * 3u + 0u];
    const float py = points_robot_xyz[i * 3u + 1u];
    const float pz = points_robot_xyz[i * 3u + 2u];
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
    if (px < aabb_min_x || px > aabb_max_x ||
        py < aabb_min_y || py > aabb_max_y ||
        pz < aabb_min_z || pz > aabb_max_z) {
      continue;
    }
    for (std::size_t s = 0; s < n_active; ++s) {
      const float dx = px - sp_ptr[s].x;
      const float dy = py - sp_ptr[s].y;
      const float dz = pz - sp_ptr[s].z;
      if (dx * dx + dy * dy + dz * dz < sp_ptr[s].r_eff_sq) {
        out_mask[i] = 1u;
        break;
      }
    }
  }
  return true;
}

}  // namespace vkrobo
