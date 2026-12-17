// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/mesh_bvh.h"
#include "vkrobo/scene.h"

namespace vkrobo {

class ComputeBackend;

// Matches curobo/_src/perception/filter_depth.py:42-62
struct FilterDepthParams {
  float depth_minimum_distance = 0.1f;
  float depth_maximum_distance = 10.0f;
  bool enable_flying_pixel = true;
  float flying_pixel_threshold = 0.5f;  // [0, 1] -> tol = 0.08 * (0.005/0.08)^thr
  bool enable_bilateral = true;
  std::int32_t bilateral_kernel_size = 5;  // odd >= 1
  float bilateral_sigma_spatial = 2.0f;
  float bilateral_sigma_depth = 0.05f;
};

// Matches cpp_runtime/mapper/include/curobo_mapper_runtime/api.h:40-53
struct MapperSemanticFilter {
  std::vector<float> target;           // [feature_dim] optional embedding
  std::int32_t target_class = -1;      // >= 0 for categorical argmax
  float min_similarity = 0.5f;
  bool use_min_similarity = false;
  bool require_argmax = true;
  bool exclude = false;                // false = "only", true = "exclude"
  std::int32_t exclude_instance_slot = 0;  // 0 = none, 1..255 = exclude slot
};

// Matches api.h:92-125 & pose_refiner.py:201-225
enum class PoseRefinerStatus : std::int32_t {
  kSuccess = 0,
  kTooFewDepthPixels = 1,
  kTooFewCorrespondences = 2,
  kLinearSolveFailed = 3,
};

struct RaycastPoseRefinerConfig {
  std::int32_t n_points = 4096;
  std::int32_t minimum_valid_depth_pixels = 100;
  std::int32_t max_iterations = 40;
  std::int32_t n_samples_per_ray = 1;
  float distance_threshold = 0.1f;
  float min_valid_ratio = 0.1f;
  float depth_minimum_distance = 0.1f;
  float depth_maximum_distance = 10.0f;
  float minimum_tsdf_weight = 0.5f;
  float lambda_initial = 1.0e-3f;
  float lambda_factor = 10.0f;
  float lambda_min = 1.0e-7f;
  float lambda_max = 1.0e7f;
  float rho_min = 0.25f;
  float huber_base = 0.05f;
  double step_tolerance = 1.0e-5;
};

struct RaycastPoseRefinerResult {
  std::array<float, 3> position = {0.0f, 0.0f, 0.0f};
  std::array<float, 4> quat_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
  float final_error = 0.0f;
  float final_lambda = 0.0f;
  std::int32_t iterations = 0;
  std::int32_t valid_count = 0;
  std::int32_t accepted_steps = 0;
  PoseRefinerStatus status = PoseRefinerStatus::kSuccess;
};

struct ExtractedMesh {
  std::vector<float> vertices;          // [V * 3]
  std::vector<std::int32_t> triangles;  // [T * 3]
  std::vector<float> normals;           // [V * 3]
  std::vector<std::uint8_t> colors;     // [V * 3] RGB
};

struct RaycastRenderOutput {
  std::vector<float> hit_points;        // [H * W * 3]
  std::vector<float> hit_normals;       // [H * W * 3]
  std::vector<float> hit_depths;        // [H * W]
  std::vector<std::uint32_t> valid;     // [H * W] 0/1
};

struct Mapper3DConfig {
  float voxel_size = 0.02f;
  float truncation_distance = 0.06f;
  std::int32_t block_size = 8;
  std::array<std::int32_t, 3> esdf_grid_shape = {64, 64, 64};  // (nx, ny, nz) <= 1024
  float esdf_voxel_size = 0.02f;
  std::array<float, 3> origin = {0.0f, 0.0f, 0.0f};
  float depth_minimum_distance = 0.1f;
  float depth_maximum_distance = 5.0f;
  float minimum_tsdf_weight = 0.1f;
  float accumulator_w_max = 1000.0f;
  std::int32_t feature_dim = 0;  // 0 = disabled
  bool enable_instances = false;
  bool enable_rgb = true;

  // LiDAR, ESDF, raycast, and checkpoint tuning parameters.
  float lidar_linear_max_diff_voxels = 2.0f;
  float lidar_nearest_max_perp_voxels = 0.5f;
  float esdf_occupancy_threshold_voxels = 0.5f;
  float esdf_default_distance = 100.0f;
  float raycast_min_step_voxels = 0.5f;
  float raycast_step_scale = 0.8f;
  std::uint64_t max_checkpoint_blocks = (1ULL << 20);
};

// Block-sparse 8x8x8 TSDF/ESDF 3D Mapper (RGB-D + LiDAR + Static Stamp + PBA3D +
// Semantic/Instance Filter + Raycast Render/LM Pose Refiner + Marching Cubes + Binary Checkpoint).
class Mapper3D {
 public:
  explicit Mapper3D(const Mapper3DConfig& cfg = Mapper3DConfig{}, ComputeBackend* backend = nullptr);
  ~Mapper3D();

  void reset();
  const Mapper3DConfig& config() const noexcept { return cfg_; }
  std::size_t active_block_count() const noexcept;

  // RGB-D projective TSDF/RGB/semantic/instance integration.
  // intrinsics: [fx, fy, cx, cy]. Optional rgb_u8 [H*W*3], features [H*W*feature_dim], instance_slots [H*W].
  bool integrate_depth(
      const std::vector<float>& depth_hw,
      std::int32_t height,
      std::int32_t width,
      const std::array<float, 4>& intrinsics_fxfycxcy,
      const std::array<float, 3>& cam_pos,
      const std::array<float, 4>& cam_quat_wxyz,
      const std::vector<std::uint8_t>* rgb_u8,
      const std::vector<float>* features_hwd,
      const std::vector<std::uint16_t>* instance_slots_hw,
      std::string& error_out);

  // Spherical LiDAR range-image integration (wp_integrate_lidar_project.py parity).
  bool integrate_lidar(
      const std::vector<float>& range_hw,
      std::int32_t height,
      std::int32_t width,
      float azim_min_rad,
      float azim_max_rad,
      float elev_min_rad,
      float elev_max_rad,
      const std::array<float, 3>& lidar_pos,
      const std::array<float, 4>& lidar_quat_wxyz,
      std::string& error_out);

  // Time decay + empty block recycling (wp_decay.py parity).
  void decay_and_recycle(float decay_factor = 0.95f, float empty_weight_threshold = 0.05f);

  // Static obstacle channel stamping (wp_stamp_obstacles.py parity).
  void clear_static_channel();
  void stamp_cuboid(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const std::array<float, 3>& full_extents);
  void stamp_sphere(const std::array<float, 3>& center, float radius);
  void stamp_mesh(
      const std::array<float, 3>& position,
      const std::array<float, 4>& quat_wxyz,
      const MeshBvh& bvh);

  // Instance management (api.h:162-176).
  void clear_instance_slot(std::uint16_t instance_slot);
  void remove_instance_geometry(std::uint16_t instance_slot, std::uint64_t semantic_class_mask = 0u);

  // Exact PBA3D ESDF computation (uses Vulkan ComputeBackend when attached, CPU fallback otherwise).
  // Output layout: C-order [nx * ny * nz] in meters (negative inside occupied, positive outside).
  bool compute_esdf(
      std::vector<float>& out_esdf,
      const MapperSemanticFilter* semantic_filter,
      std::string& error_out) const;

  // Convenience: compute ESDF and register as a VoxelGrid in SceneRuntime.
  ObstacleHandle export_esdf_to_scene(
      SceneRuntime& scene,
      const MapperSemanticFilter* semantic_filter,
      std::uint32_t layer_mask,
      std::string& error_out) const;

  // Query interpolated TSDF value and weight at a world-frame point.
  bool sample_tsdf(const std::array<float, 3>& world_pt, float& sdf_out, float& weight_out) const noexcept;

  // Raycast depth & surface normals from TSDF (renderer.py parity).
  bool render_depth(
      std::int32_t height,
      std::int32_t width,
      const std::array<float, 4>& intrinsics_fxfycxcy,
      const std::array<float, 3>& cam_pos,
      const std::array<float, 4>& cam_quat_wxyz,
      RaycastRenderOutput& out,
      std::string& error_out) const;

  // Raycast + Huber + 6-DoF Levenberg-Marquardt camera pose refinement (pose_refiner.py parity).
  RaycastPoseRefinerResult refine_pose(
      const std::vector<float>& depth_hw,
      std::int32_t height,
      std::int32_t width,
      const std::array<float, 4>& intrinsics_fxfycxcy,
      const std::array<float, 3>& init_pos,
      const std::array<float, 4>& init_quat_wxyz,
      const RaycastPoseRefinerConfig& refiner_cfg = RaycastPoseRefinerConfig{}) const;

  // Marching Cubes zero-isosurface mesh extraction (mesh_extractor.py parity).
  bool extract_mesh(
      ExtractedMesh& out,
      const MapperSemanticFilter* semantic_filter,
      std::string& error_out) const;

  // Portable binary block checkpoint save/load ("VKMC" v1, checkpoint_blocks.py parity without PyTorch).
  bool save_checkpoint(const std::string& path, std::string& error_out) const;
  bool load_checkpoint(
      const std::string& path,
      float import_weight,  // <= 0 keeps stored weights; > 0 rescales dynamic weights to import_weight
      std::string& error_out);

 private:
  struct Impl;
  Mapper3DConfig cfg_;
  ComputeBackend* backend_ = nullptr;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vkrobo
