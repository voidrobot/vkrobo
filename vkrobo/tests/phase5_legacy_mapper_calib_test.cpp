// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Phase 5 Legacy Unit Test Suite 1 (Tracks 5-A, 5-B, 5-C):
//   - 5-A: test_mesh_collision_sdf.py (static & swept mesh vs analytic cuboid, combined scene)
//   - 5-B: test_mapper_runtime.py, test_block_checkpoint.py, test_block_decay.py,
//          test_instance_grid.py, test_lidar_projection.py, test_pose_refiner_lm.py,
//          test_semantic_filter.py, test_filter_depth.py
//   - 5-C: cpp_runtime/robot/tests/pose_calibration_test.cpp (1:1 port: 3-box asymmetric mesh,
//          seeded & global unseeded Hopf SO(3), non-rigid seed rejection, far no-overlap rejection)

#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/mesh_bvh.h"
#include "vkrobo/pose_calibration.h"
#include "vkrobo/scene.h"

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) std::remove(path.c_str());
  }
};

vkrobo::MeshBvh make_cube_mesh(float hx, float hy, float hz,
                               float ox = 0.0f, float oy = 0.0f, float oz = 0.0f) {
  std::vector<float> verts = {
      ox - hx, oy - hy, oz - hz, ox + hx, oy - hy, oz - hz,
      ox + hx, oy + hy, oz - hz, ox - hx, oy + hy, oz - hz,
      ox - hx, oy - hy, oz + hz, ox + hx, oy - hy, oz + hz,
      ox + hx, oy + hy, oz + hz, ox - hx, oy + hy, oz + hz,
  };
  std::vector<std::int32_t> tris = {
      0, 2, 1, 0, 3, 2,
      4, 5, 6, 4, 6, 7,
      0, 1, 5, 0, 5, 4,
      2, 3, 7, 2, 7, 6,
      0, 4, 7, 0, 7, 3,
      1, 2, 6, 1, 6, 5,
  };
  vkrobo::MeshBvh bvh;
  std::string err;
  require(bvh.build(verts, tris, err), "make_cube_mesh failed: " + err);
  return bvh;
}

// ---------------------------------------------------------------------------
// 5-A: test_mesh_collision_sdf.py (static + swept + combined cuboid+mesh)
// ---------------------------------------------------------------------------
void test_5a_mesh_collision_legacy(const std::string& label,
                                   vkrobo::ComputeBackend& backend,
                                   const vkrobo::RobotArtifact& art) {
  const int S = art.num_spheres;
  const float r = 0.05f;
  const float eta = 0.01f;
  const float half = 0.025f;  // 0.05m cube

  // 1. Static mesh vs analytic cuboid at x = {0.08, 0.10, 0.50, 1.00}
  const std::array<float, 4> xs = {0.08f, 0.10f, 0.50f, 1.00f};
  std::vector<float> sph(static_cast<std::size_t>(4 * S) * 4u, 0.0f);
  for (int b = 0; b < 4; ++b) {
    for (int s = 0; s < S; ++s) {
      const std::size_t off = static_cast<std::size_t>(b * S + s) * 4u;
      if (s == 0) {
        sph[off + 0] = xs[b];
        sph[off + 1] = 0.0f;
        sph[off + 2] = 0.0f;
        sph[off + 3] = r;
      } else {
        sph[off + 3] = -100.0f;  // disabled sphere
      }
    }
  }

  vkrobo::SceneRuntime sc_cuboid, sc_mesh, sc_both;
  sc_cuboid.add_cuboid({0, 0, 0}, {1, 0, 0, 0}, {2 * half, 2 * half, 2 * half}, 1u);
  auto cube_bvh = make_cube_mesh(half, half, half);
  sc_mesh.add_mesh({0, 0, 0}, {1, 0, 0, 0}, cube_bvh, 1u);
  sc_both.add_cuboid({0, 0, 0}, {1, 0, 0, 0}, {2 * half, 2 * half, 2 * half}, 1u);
  sc_both.add_mesh({0, 0, 0}, {1, 0, 0, 0}, cube_bvh, 1u);

  vkrobo::SceneCollisionOutput out_c, out_m;
  vkrobo::SceneCollisionOptions sc_opt;
  std::string err;
  require(backend.compute_scene_collision(sph, 4, sc_cuboid, 1.0f, eta, sc_opt, out_c, err),
          label + " static cuboid failed: " + err);
  require(backend.compute_scene_collision(sph, 4, sc_mesh, 1.0f, eta, sc_opt, out_m, err),
          label + " static mesh failed: " + err);

  require(out_m.distances[0] > 0.0f, label + " static mesh cost[0] should be > 0");
  for (int b = 0; b < 4; ++b) {
    const float dc = out_c.distances[static_cast<std::size_t>(b * S)];
    const float dm = out_m.distances[static_cast<std::size_t>(b * S)];
    require(std::fabs(dc - dm) <= 1.0e-5f, label + " static mesh vs cuboid mismatch");
    if (b >= 1) {
      require(dm == 0.0f, label + " static mesh cost[1:] should be 0");
    }
  }

  // 2. Swept sphere path x = -0.1 -> 0 -> +0.1 (H=3, r=0.02, dt=0.1)
  const int H = 3;
  std::vector<float> sw_sph(static_cast<std::size_t>(H * S) * 4u, 0.0f);
  const float sw_x[3] = {-0.1f, 0.0f, 0.1f};
  for (int h = 0; h < H; ++h) {
    for (int s = 0; s < S; ++s) {
      const std::size_t off = static_cast<std::size_t>(h * S + s) * 4u;
      if (s == 0) {
        sw_sph[off + 0] = sw_x[h];
        sw_sph[off + 3] = 0.02f;
      } else {
        sw_sph[off + 3] = -100.0f;
      }
    }
  }
  vkrobo::SweptSceneCollisionOptions sw_opt;
  sw_opt.sum_distance = false;
  sw_opt.speed_dt = {0.1f};
  vkrobo::SceneCollisionOutput sw_c, sw_m, sw_b;
  require(backend.compute_scene_collision_swept(sw_sph, 1, H, sc_cuboid, 1.0f, eta, sw_opt, sw_c, err),
          label + " swept cuboid failed: " + err);
  require(backend.compute_scene_collision_swept(sw_sph, 1, H, sc_mesh, 1.0f, eta, sw_opt, sw_m, err),
          label + " swept mesh failed: " + err);
  require(backend.compute_scene_collision_swept(sw_sph, 1, H, sc_both, 1.0f, eta, sw_opt, sw_b, err),
          label + " swept combined failed: " + err);

  bool any_pos = false;
  for (int h = 0; h < H; ++h) {
    const std::size_t idx = static_cast<std::size_t>(h * S);
    const float dc = sw_c.distances[idx];
    const float dm = sw_m.distances[idx];
    const float db = sw_b.distances[idx];
    if (dm > 0.0f) any_pos = true;
    require(std::fabs(dc - dm) <= 1.0e-5f,
            label + " swept mesh != cuboid at h=" + std::to_string(h) +
                " dc=" + std::to_string(dc) + " dm=" + std::to_string(dm));
    require(std::fabs(db - (dc + dm)) <= 2.0e-5f, label + " swept combined != cuboid + mesh");
  }
  require(any_pos, label + " swept mesh should report positive collision cost");

  // 3. Fast-sweep tunneling regression test: x = -0.13 -> +0.13 (H=2, r=0.02, eta=0.01)
  // Both CPU and Vulkan swept mesh must match analytic cuboid without tunneling!
  {
    const int H2 = 2;
    std::vector<float> fast_sph(static_cast<std::size_t>(H2 * S) * 4u, 0.0f);
    const float fx[2] = {-0.13f, 0.13f};
    for (int h = 0; h < H2; ++h) {
      for (int s = 0; s < S; ++s) {
        const std::size_t off = static_cast<std::size_t>(h * S + s) * 4u;
        if (s == 0) {
          fast_sph[off + 0] = fx[h];
          fast_sph[off + 3] = 0.02f;
        } else {
          fast_sph[off + 3] = -100.0f;
        }
      }
    }
    vkrobo::SceneCollisionOutput fc, fm;
    require(backend.compute_scene_collision_swept(fast_sph, 1, H2, sc_cuboid, 1.0f, eta, sw_opt, fc, err),
            label + " fast-sweep cuboid failed: " + err);
    require(backend.compute_scene_collision_swept(fast_sph, 1, H2, sc_mesh, 1.0f, eta, sw_opt, fm, err),
            label + " fast-sweep mesh failed: " + err);
    require(fm.distances[0] > 0.01f && std::fabs(fc.distances[0] - fm.distances[0]) <= 1.0e-5f,
            label + " fast-sweep mesh tunneled or diverged from cuboid (dc=" +
                std::to_string(fc.distances[0]) + ", dm=" + std::to_string(fm.distances[0]) + ")");
  }
  std::cout << "[PASS] 5-A legacy test_mesh_collision_sdf (" << label << ")\n";
}

// ---------------------------------------------------------------------------
// 5-B: FilterDepth + Mapper3D legacy unit & runtime tests
// ---------------------------------------------------------------------------
void test_5b_filter_depth_legacy(const std::string& label, vkrobo::ComputeBackend& backend) {
  std::string err;
  std::vector<float> dout;
  std::vector<std::uint32_t> mask;

  // Negative controls: even kernel size, zero sigma, negative sigma, size mismatch
  {
    vkrobo::FilterDepthParams bad;
    bad.bilateral_kernel_size = 4;
    std::vector<float> din(16, 1.0f);
    require(!backend.compute_filter_depth(din, 1, 4, 4, bad, dout, mask, err),
            label + " FilterDepth must reject even bilateral_kernel_size");
  }
  {
    vkrobo::FilterDepthParams bad;
    bad.bilateral_sigma_spatial = 0.0f;
    std::vector<float> din(16, 1.0f);
    require(!backend.compute_filter_depth(din, 1, 4, 4, bad, dout, mask, err),
            label + " FilterDepth must reject zero sigma_spatial");
  }
  {
    vkrobo::FilterDepthParams bad;
    bad.bilateral_sigma_depth = -0.1f;
    std::vector<float> din(16, 1.0f);
    require(!backend.compute_filter_depth(din, 1, 4, 4, bad, dout, mask, err),
            label + " FilterDepth must reject negative sigma_depth");
  }
  {
    vkrobo::FilterDepthParams ok;
    std::vector<float> din(10, 1.0f);
    require(!backend.compute_filter_depth(din, 1, 4, 4, ok, dout, mask, err),
            label + " FilterDepth must reject input size mismatch");
  }

  // Range filter: <=0, <min (0.05), >max (15.0) rejected; valid (2.0) kept
  {
    vkrobo::FilterDepthParams p;
    p.depth_minimum_distance = 0.1f;
    p.depth_maximum_distance = 10.0f;
    p.enable_flying_pixel = false;
    p.enable_bilateral = false;
    std::vector<float> din = {0.0f, -1.0f, 0.05f, 15.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    require(backend.compute_filter_depth(din, 1, 2, 4, p, dout, mask, err),
            label + " FilterDepth range test failed: " + err);
    require(mask[0] == 0u && mask[1] == 0u && mask[2] == 0u && mask[3] == 0u,
            label + " FilterDepth failed to reject out-of-range depths");
    require(mask[4] == 1u && std::fabs(dout[4] - 2.0f) < 1e-6f,
            label + " FilterDepth failed to keep valid depth");
  }

  // Flying-pixel discontinuity edge vs flat plane + dynamic resize
  {
    const int H = 16, W = 16;
    std::vector<float> flat(static_cast<std::size_t>(H * W), 2.0f);
    std::vector<float> step = flat;
    for (int r = 4; r < 12; ++r)
      for (int c = 4; c < 12; ++c) step[static_cast<std::size_t>(r * W + c)] = 0.5f;

    vkrobo::FilterDepthParams p;
    p.enable_flying_pixel = true;
    p.flying_pixel_threshold = 0.5f;
    p.enable_bilateral = false;
    require(backend.compute_filter_depth(flat, 1, H, W, p, dout, mask, err),
            label + " FilterDepth flat plane failed: " + err);
    int flat_valid = 0;
    for (auto m : mask) flat_valid += static_cast<int>(m);
    require(flat_valid >= static_cast<int>(0.95f * H * W),
            label + " FilterDepth flat plane should keep >95% pixels");

    require(backend.compute_filter_depth(step, 1, H, W, p, dout, mask, err),
            label + " FilterDepth step edge failed: " + err);
    int step_valid = 0;
    for (auto m : mask) step_valid += static_cast<int>(m);
    require(step_valid < flat_valid, label + " FilterDepth flying-pixel must reject step edge pixels");

    // Disabled flying-pixel passes 100%
    p.enable_flying_pixel = false;
    require(backend.compute_filter_depth(step, 1, H, W, p, dout, mask, err),
            label + " FilterDepth disabled flying-pixel failed: " + err);
    int dis_valid = 0;
    for (auto m : mask) dis_valid += static_cast<int>(m);
    require(dis_valid == H * W, label + " FilterDepth disabled flying-pixel should keep 100%");

    // Bilateral smoothing reduces Gaussian-like perturbation on flat surface
    std::vector<float> noisy(static_cast<std::size_t>(H * W), 2.0f);
    noisy[static_cast<std::size_t>(8 * W + 8)] = 2.03f;
    vkrobo::FilterDepthParams bp;
    bp.enable_flying_pixel = false;
    bp.enable_bilateral = true;
    bp.bilateral_kernel_size = 5;
    bp.bilateral_sigma_spatial = 2.0f;
    bp.bilateral_sigma_depth = 0.05f;
    require(backend.compute_filter_depth(noisy, 1, H, W, bp, dout, mask, err),
            label + " FilterDepth bilateral failed: " + err);
    require(mask[static_cast<std::size_t>(8 * W + 8)] == 1u &&
                dout[static_cast<std::size_t>(8 * W + 8)] < 2.02f &&
                dout[static_cast<std::size_t>(8 * W + 8)] > 1.99f,
            label + " FilterDepth bilateral did not smooth center noise");
  }
  std::cout << "[PASS] 5-B legacy test_filter_depth (" << label << ")\n";
}

void test_5b_mapper3d_legacy(vkrobo::ComputeBackend* backend) {
  vkrobo::Mapper3DConfig cfg;
  cfg.voxel_size = 0.04f;
  cfg.truncation_distance = 0.12f;
  cfg.block_size = 8;
  cfg.esdf_grid_shape = {24, 24, 24};
  cfg.esdf_voxel_size = 0.04f;
  cfg.origin = {0.0f, 0.0f, 0.0f};
  cfg.feature_dim = 4;
  cfg.enable_instances = true;
  cfg.enable_rgb = true;

  vkrobo::Mapper3D mapper(cfg, backend);
  const int H = 24, W = 32;
  const std::array<float, 4> K = {32.0f, 32.0f, 16.0f, 12.0f};
  const std::array<float, 3> cam_pos = {0.0f, 0.0f, -0.35f};
  const std::array<float, 4> cam_q = {1.0f, 0.0f, 0.0f, 0.0f};

  std::vector<float> depth(static_cast<std::size_t>(H * W), 0.50f);
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(H * W * 3), 200u);
  std::vector<float> feat(static_cast<std::size_t>(H * W * 4), 0.0f);
  std::vector<std::uint16_t> inst(static_cast<std::size_t>(H * W), 3u);
  for (int i = 0; i < H * W; ++i) {
    feat[static_cast<std::size_t>(i * 4 + 0)] = 1.0f;  // class 0
  }

  std::string err;
  // 1. Multi-frame integrate + decay & recycling (test_block_decay.py)
  for (int f = 0; f < 3; ++f) {
    require(mapper.integrate_depth(depth, H, W, K, cam_pos, cam_q, &rgb, &feat, &inst, err),
            "Mapper3D integrate_depth failed: " + err);
  }
  const std::size_t blocks_init = mapper.active_block_count();
  require(blocks_init > 0, "Mapper3D should allocate blocks after integration");

  float sdf0 = 0.0f, w0 = 0.0f;
  require(mapper.sample_tsdf({0.0f, 0.0f, 0.15f}, sdf0, w0) && w0 > 0.5f,
          "Mapper3D sample_tsdf should find integrated surface");
  mapper.decay_and_recycle(0.5f, 0.01f);
  float sdf1 = 0.0f, w1 = 0.0f;
  require(mapper.sample_tsdf({0.0f, 0.0f, 0.15f}, sdf1, w1),
          "Mapper3D sample_tsdf after 0.5 decay failed");
  const float ratio = w1 / w0;
  require(ratio > 0.45f && ratio < 0.55f, "Mapper3D single 0.5 decay ratio out of (0.45, 0.55)");

  // Aggressive decay recycles all dynamic blocks
  for (int k = 0; k < 25; ++k) mapper.decay_and_recycle(0.1f, 0.05f);
  require(mapper.active_block_count() == 0, "Mapper3D aggressive decay must recycle all empty blocks");

  // 2. Semantic filter (only vs exclude) + instance removal (test_semantic_filter.py, test_instance_grid.py)
  for (int f = 0; f < 3; ++f) {
    require(mapper.integrate_depth(depth, H, W, K, cam_pos, cam_q, &rgb, &feat, &inst, err),
            "Mapper3D re-integrate failed: " + err);
  }
  vkrobo::MapperSemanticFilter f_only;
  f_only.target_class = 0;
  f_only.require_argmax = true;
  f_only.exclude = false;
  vkrobo::MapperSemanticFilter f_excl = f_only;
  f_excl.exclude = true;

  std::vector<float> esdf_only, esdf_excl;
  require(mapper.compute_esdf(esdf_only, &f_only, err), "ESDF semantic only failed: " + err);
  require(mapper.compute_esdf(esdf_excl, &f_excl, err), "ESDF semantic exclude failed: " + err);
  int neg_only = 0, neg_excl = 0;
  for (float v : esdf_only) if (v <= 0.0f) ++neg_only;
  for (float v : esdf_excl) if (v <= 0.0f) ++neg_excl;
  require(neg_only >= 20 && neg_excl == 0,
          "Semantic filter: class-0 only must have >=20 occupied voxels and class-0 exclude must be empty");

  // Remove instance slot 3 -> clears dynamic geometry of slot 3
  mapper.remove_instance_geometry(3u);
  std::vector<float> esdf_after_rm;
  require(mapper.compute_esdf(esdf_after_rm, nullptr, err), "ESDF after instance removal failed: " + err);
  int neg_after_rm = 0;
  for (float v : esdf_after_rm) if (v <= 0.0f) ++neg_after_rm;
  require(neg_after_rm == 0, "remove_instance_geometry(3) must clear slot-3 geometry");

  // 3. LiDAR spherical integration + offset stamp_mesh + PoseRefiner determinism + Checkpoint error guards
  mapper.reset();
  require(mapper.active_block_count() == 0, "Mapper3D::reset must clear blocks");
  std::vector<float> lidar_ranges(static_cast<std::size_t>(8 * 32), 0.35f);
  require(mapper.integrate_lidar(lidar_ranges, 8, 32, -3.14159f, 3.14159f, -0.3f, 0.3f,
                                 {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, err),
          "Mapper3D integrate_lidar failed: " + err);
  require(mapper.active_block_count() > 0, "LiDAR integration must allocate blocks");

  // Offset mesh stamping (tests Round 1 fix: non-zero local bbox center)
  auto offset_mesh = make_cube_mesh(0.06f, 0.06f, 0.06f, 0.20f, 0.0f, 0.0f);
  mapper.stamp_mesh({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, offset_mesh);
  std::vector<float> esdf_stamped;
  require(mapper.compute_esdf(esdf_stamped, nullptr, err), "ESDF after offset stamp_mesh failed: " + err);
  // Check voxel near (0.20, 0, 0) is occupied (esdf <= 0); grid spans [origin - half, origin + half] = [-0.48, +0.48]
  const float half_e = 0.5f * 24.0f * cfg.esdf_voxel_size;
  const int ix = static_cast<int>(std::floor((0.20f - (cfg.origin[0] - half_e)) / cfg.esdf_voxel_size));
  const int iy = static_cast<int>(std::floor((0.00f - (cfg.origin[1] - half_e)) / cfg.esdf_voxel_size));
  const int iz = static_cast<int>(std::floor((0.00f - (cfg.origin[2] - half_e)) / cfg.esdf_voxel_size));
  const std::size_t flat = static_cast<std::size_t>((ix * 24 + iy) * 24 + iz);
  require(esdf_stamped[flat] <= 0.0f, "stamp_mesh with non-zero local bbox center must stamp at world_center");

  // PoseRefiner determinism across 2 runs (test_pose_refiner_lm.py)
  mapper.reset();
  for (int f = 0; f < 3; ++f) {
    require(mapper.integrate_depth(depth, H, W, K, cam_pos, cam_q, nullptr, nullptr, nullptr, err),
            "Mapper3D plane integrate failed: " + err);
  }
  vkrobo::RaycastPoseRefinerConfig pr_cfg;
  pr_cfg.n_points = 512;
  pr_cfg.minimum_valid_depth_pixels = 32;
  pr_cfg.max_iterations = 20;
  const std::array<float, 3> init_p = {0.0f, 0.0f, -0.35f + 0.015f};
  auto r1 = mapper.refine_pose(depth, H, W, K, init_p, cam_q, pr_cfg);
  auto r2 = mapper.refine_pose(depth, H, W, K, init_p, cam_q, pr_cfg);
  require(r1.status == vkrobo::PoseRefinerStatus::kSuccess && r2.status == vkrobo::PoseRefinerStatus::kSuccess,
          "PoseRefiner failed on +15mm z-offset plane");
  require(std::fabs(r1.position[2] - (-0.35f)) < std::fabs(init_p[2] - (-0.35f)),
          "PoseRefiner must move z closer to ground truth (-0.35m)");
  const float qn = std::sqrt(r1.quat_wxyz[0] * r1.quat_wxyz[0] + r1.quat_wxyz[1] * r1.quat_wxyz[1] +
                             r1.quat_wxyz[2] * r1.quat_wxyz[2] + r1.quat_wxyz[3] * r1.quat_wxyz[3]);
  require(std::isfinite(qn) && std::fabs(qn - 1.0f) < 1e-4f,
          "PoseRefiner output quaternion must be unit norm");
  require(std::fabs(r1.position[2] - r2.position[2]) <= 1e-6f &&
              std::fabs(r1.final_error - r2.final_error) <= 1e-6f,
          "PoseRefiner must be deterministic across identical runs");

  // Checkpoint roundtrip with import_weight + malformed/corrupted rejection (test_block_checkpoint.py)
  const TempFileGuard ckpt_guard{"/tmp/vkrobo_phase5_legacy_ckpt.vkmc"};
  const TempFileGuard bad_ckpt_guard{"/tmp/vkrobo_phase5_legacy_bad_ckpt.vkmc"};
  const std::string& ckpt_path = ckpt_guard.path;
  require(mapper.save_checkpoint(ckpt_path, err), "save_checkpoint failed: " + err);
  vkrobo::Mapper3D mapper_loaded(cfg, backend);
  require(mapper_loaded.load_checkpoint(ckpt_path, 4.0f, err), "load_checkpoint with import_weight=4 failed: " + err);
  float sdf_l = 0.0f, w_l = 0.0f;
  require(mapper_loaded.sample_tsdf({0.0f, 0.0f, 0.15f}, sdf_l, w_l) && std::fabs(w_l - 4.0f) < 0.25f,
          "load_checkpoint import_weight=4.0 rescaling mismatch");

  // Incompatible config must be rejected
  vkrobo::Mapper3DConfig bad_cfg = cfg;
  bad_cfg.voxel_size = 0.08f;
  vkrobo::Mapper3D mapper_bad(bad_cfg, backend);
  require(!mapper_bad.load_checkpoint(ckpt_path, 0.0f, err),
          "load_checkpoint must reject incompatible voxel_size");

  // Corrupted checkpoint with absurd num_blocks must be rejected (Round 1 HIGH fix verification)
  const std::string& bad_ckpt = bad_ckpt_guard.path;
  {
    std::ifstream src(ckpt_path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    // Patch num_blocks (uint64 right before block loop: header is 4+4+4+4+4+4+12+4 = 40 bytes, num_blocks at offset 40)
    require(bytes.size() >= 48u, "Unexpected checkpoint header size");
    const std::uint64_t huge = (1ULL << 50);
    std::memcpy(bytes.data() + 40, &huge, sizeof(huge));
    std::ofstream dst(bad_ckpt, std::ios::binary);
    dst.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  require(!mapper_loaded.load_checkpoint(bad_ckpt, 0.0f, err),
          "load_checkpoint must reject corrupted excessive num_blocks");

  std::cout << "[PASS] 5-B legacy Mapper3D suite (decay, semantic, instance, LiDAR, offset mesh, LM determinism, checkpoint)\n";
}

// ---------------------------------------------------------------------------
// 5-C: 1:1 port of reference/curobo/cpp_runtime/robot/tests/pose_calibration_test.cpp
// ---------------------------------------------------------------------------
void test_5c_pose_calibration_legacy(const std::string& label, vkrobo::ComputeBackend* backend) {
  vkrobo::CalibrationMesh mesh;
  // Three unequal boxes form an asymmetric articulated-looking target (pose_calibration_test.cpp:20-40).
  for (int box = 0; box < 3; ++box) {
    const int offset = static_cast<int>(mesh.vertices.size());
    for (int i = 0; i < 8; ++i) {
      mesh.vertices.push_back({
          0.21f * box + ((i & 1) ? 0.12f : 0.0f),
          0.06f * box + ((i & 2) ? 0.09f : 0.0f),
          0.17f * box + ((i & 4) ? (0.19f + 0.03f * box) : 0.0f),
      });
    }
    const std::array<std::array<int, 3>, 12> faces = {{
        {0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6},
        {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3},
        {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5},
    }};
    for (auto f : faces) {
      mesh.triangles.push_back({f[0] + offset, f[1] + offset, f[2] + offset});
    }
  }

  std::vector<std::array<float, 3>> observed;
  const float angle = 0.23f;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  for (const auto& face : mesh.triangles) {
    const auto a = mesh.vertices[static_cast<std::size_t>(face[0])];
    const auto b = mesh.vertices[static_cast<std::size_t>(face[1])];
    const auto d = mesh.vertices[static_cast<std::size_t>(face[2])];
    for (int i = 1; i < 18; ++i) {
      for (int j = 1; j < 18 - i; ++j) {
        const float u = static_cast<float>(i) / 18.0f;
        const float v = static_cast<float>(j) / 18.0f;
        std::array<float, 3> p{};
        for (int k = 0; k < 3; ++k) {
          p[k] = a[k] + u * (b[k] - a[k]) + v * (d[k] - a[k]);
        }
        observed.push_back({c * p[0] - s * p[1] + 0.3f, s * p[0] + c * p[1] - 0.2f, p[2] + 1.2f});
      }
    }
  }

  vkrobo::PoseCalibrationConfig config;
  vkrobo::PoseCalibration detector(config, backend);
  const std::array<float, 16> seed = {
      1, 0, 0, 0.31f,
      0, 1, 0, -0.21f,
      0, 0, 1, 1.21f,
      0, 0, 0, 1,
  };

  for (bool global : {false, true}) {
    auto result = detector.detect(mesh, observed, global ? std::nullopt : std::optional(seed));
    std::cout << "  [" << label << "] " << (global ? "global" : "seeded")
              << " success=" << result.success
              << " icp=" << result.icp_mean_distance
              << " surface=" << result.surface_rms
              << " ratio=" << result.valid_ratio << "\n";
    require(result.success && result.surface_rms <= 0.003f,
            label + " pose_calibration_test registration failed: " + result.error);
    const auto& t = result.camera_from_base;
    require(std::fabs(t[3] - 0.3f) <= 0.005f &&
                std::fabs(t[7] + 0.2f) <= 0.005f &&
                std::fabs(t[11] - 1.2f) <= 0.005f &&
                std::fabs(t[0] - c) <= 0.015f &&
                std::fabs(t[4] - s) <= 0.015f,
            label + " pose_calibration_test wrong transform recovery");
  }

  // Non-rigid seed must be rejected (either exception or success==false)
  auto bad = seed;
  bad[0] = 2.0f;
  bool bad_rejected = false;
  try {
    auto r_bad = detector.detect(mesh, observed, bad);
    bad_rejected = !r_bad.success;
  } catch (const std::invalid_argument&) {
    bad_rejected = true;
  }
  require(bad_rejected, label + " non-rigid seed must be rejected");

  // Far no-overlap seed must fail
  auto far = seed;
  far[3] = 10.0f;
  require(!detector.detect(mesh, observed, far).success,
          label + " no-overlap far seed must be rejected");

  std::cout << "[PASS] 5-C legacy pose_calibration_test (" << label << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5_legacy_mapper_calib_test <robot_artifact_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact artifact;
  std::string err;
  require(vkrobo::load_robot_artifact(argv[1], artifact, err), "load_robot_artifact failed: " + err);

  auto cpu = vkrobo::create_cpu_backend(artifact);
  test_5a_mesh_collision_legacy("CPU", *cpu, artifact);
  test_5b_filter_depth_legacy("CPU", *cpu);
  test_5b_mapper3d_legacy(cpu.get());
  test_5c_pose_calibration_legacy("CPU", nullptr);

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  require(vk != nullptr, "create_vulkan_backend failed: " + err);
  test_5a_mesh_collision_legacy("Vulkan", *vk, artifact);
  test_5b_filter_depth_legacy("Vulkan", *vk);
  test_5b_mapper3d_legacy(vk.get());
  test_5c_pose_calibration_legacy("Vulkan", vk.get());
  require(vk->validation_error_count() == 0u, "Vulkan validation errors detected");
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  std::cout << "=== Phase 5 Legacy Suite 1 (5-A..5-C): ALL PASS ===\n";
  return 0;
}
