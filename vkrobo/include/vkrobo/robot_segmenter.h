// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/perception/robot_segmenter.py & cv.py.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"

namespace vkrobo {

struct CameraIntrinsics {
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
  float depth_to_meter = 0.001f;  // 0.001 for mm depth images, 1.0 for meters
};

struct DepthCameraObservation {
  std::int32_t width = 0;
  std::int32_t height = 0;
  CameraIntrinsics intrinsics{};
  // Camera pose in robot base frame: p_robot = R(quat_wxyz) * p_cam + position.
  std::array<float, 3> camera_position{0.0f, 0.0f, 0.0f};
  std::array<float, 4> camera_quaternion_wxyz{1.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> depth_image;  // [height * width], row-major
};

struct RobotSegmentationOutput {
  std::vector<std::uint8_t> mask;       // [height * width], 1 = robot pixel, 0 = background
  std::vector<float> filtered_depth;    // [height * width], 0.0 where mask == 1, original depth otherwise
};

// Segments robot collision spheres out of depth images or 3D point clouds using ComputeBackend FK.
class RobotSegmenter final {
 public:
  RobotSegmenter(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      float distance_threshold = 0.05f);

  float distance_threshold() const noexcept { return distance_threshold_; }
  void set_distance_threshold(float threshold);

  // Depth-image masking API (1:1 with cuRobo RobotSegmenter.get_robot_mask).
  bool segment_depth_image(
      const DepthCameraObservation& obs,
      const std::vector<float>& q_joint,
      RobotSegmentationOutput& out,
      std::string& error_out);

  // Extension: direct 3D point-cloud masking in robot base frame [N * 3].
  bool segment_point_cloud(
      const std::vector<float>& points_robot_xyz,
      const std::vector<float>& q_joint,
      std::vector<std::uint8_t>& out_mask,
      std::string& error_out);

 private:
  RobotArtifact artifact_;
  ComputeBackend& backend_;
  float distance_threshold_ = 0.05f;
};

}  // namespace vkrobo
