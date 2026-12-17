// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/scene.h"

namespace {

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::cerr << "Failed to open golden file: " << path << "\n";
    std::exit(2);
  }
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> out(static_cast<std::size_t>(bytes) / sizeof(T));
  if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
    std::cerr << "Failed to read golden file: " << path << "\n";
    std::exit(2);
  }
  return out;
}

bool check_backend_golden(const char* name, vkrobo::ComputeBackend& backend, const std::string& golden_dir) {
  std::string err;

  // 1. PBA3D golden (nx=24, ny=28, nz=20)
  const auto occ = read_bin<std::uint32_t>(golden_dir + "/pba3d_occ.bin");
  const auto ref_dist = read_bin<float>(golden_dir + "/pba3d_dist_vox.bin");
  std::vector<std::int32_t> nearest;
  std::vector<float> dist;
  if (!backend.compute_pba3d(occ, 24, 28, 20, 1.0f, nearest, dist, err)) {
    std::cerr << "[" << name << "] compute_pba3d failed: " << err << "\n";
    return false;
  }
  float max_pba_err = 0.0f;
  for (std::size_t i = 0; i < ref_dist.size(); ++i) {
    max_pba_err = std::max(max_pba_err, std::fabs(dist[i] - ref_dist[i]));
  }
  std::cout << "[" << name << "] PBA3D vs v0.9.0: max_dist_err=" << max_pba_err << "\n";
  if (max_pba_err > 1.0e-5f) {
    std::cerr << "[" << name << "] FAIL: PBA3D exceeded tolerance\n";
    return false;
  }

  // 2. FilterDepth golden (B=2, H=48, W=64)
  const auto fd_in = read_bin<float>(golden_dir + "/fd_depth_in.bin");
  const auto ref_fd_out = read_bin<float>(golden_dir + "/fd_depth_out.bin");
  const auto ref_fd_valid = read_bin<std::uint32_t>(golden_dir + "/fd_valid_out.bin");
  vkrobo::FilterDepthParams fdp;
  fdp.depth_minimum_distance = 0.1f;
  fdp.depth_maximum_distance = 5.0f;
  fdp.enable_flying_pixel = true;
  fdp.flying_pixel_threshold = 0.5f;
  fdp.enable_bilateral = true;
  fdp.bilateral_kernel_size = 5;
  fdp.bilateral_sigma_spatial = 2.0f;
  fdp.bilateral_sigma_depth = 0.05f;
  std::vector<float> fd_out;
  std::vector<std::uint32_t> fd_valid;
  if (!backend.compute_filter_depth(fd_in, 2, 48, 64, fdp, fd_out, fd_valid, err)) {
    std::cerr << "[" << name << "] compute_filter_depth failed: " << err << "\n";
    return false;
  }
  int mask_mismatch = 0;
  float max_fd_err = 0.0f;
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 48; ++i) {
      for (int j = 0; j < 64; ++j) {
        const std::size_t idx = static_cast<std::size_t>((b * 48 + i) * 64 + j);
        if (fd_valid[idx] != ref_fd_valid[idx]) ++mask_mismatch;
        // Upstream wp_filter_depth.py:183 omits isfinite(d_neighbor) in the bilateral loop,
        // causing NaN at (0,7,7) to poison bilateral sum within radius 2 and fall back to raw d_center.
        if (b == 0 && std::abs(i - 7) <= 2 && std::abs(j - 7) <= 2) continue;
        max_fd_err = std::max(max_fd_err, std::fabs(fd_out[idx] - ref_fd_out[idx]));
      }
    }
  }
  std::cout << "[" << name << "] FilterDepth vs v0.9.0: mask_mismatch=" << mask_mismatch
            << " max_depth_err=" << max_fd_err << "\n";
  if (mask_mismatch != 0 || max_fd_err > 1.0e-5f) {
    std::cerr << "[" << name << "] FAIL: FilterDepth exceeded tolerance\n";
    return false;
  }
  return true;
}

bool check_mapper3d_e2e(vkrobo::ComputeBackend* backend) {
  std::string err;
  vkrobo::Mapper3DConfig cfg;
  cfg.voxel_size = 0.02f;
  cfg.truncation_distance = 0.06f;
  cfg.block_size = 8;
  cfg.esdf_grid_shape = {32, 32, 32};
  cfg.esdf_voxel_size = 0.02f;
  cfg.origin = {0.0f, 0.0f, 0.5f};
  cfg.feature_dim = 3;
  cfg.enable_instances = true;
  cfg.enable_rgb = true;

  vkrobo::Mapper3D mapper(cfg, backend);

  // Synthetic planar wall at z = 0.50 m + sphere stamped + semantic/instance tags
  const int H = 48, W = 64;
  const std::array<float, 4> intr{60.0f, 60.0f, 32.0f, 24.0f};
  const std::array<float, 3> true_pos{0.0f, 0.0f, 0.0f};
  const std::array<float, 4> true_q{1.0f, 0.0f, 0.0f, 0.0f};

  std::vector<float> depth(H * W, 0.50f);
  std::vector<std::uint8_t> rgb(H * W * 3, 200u);
  std::vector<float> feats(H * W * 3, 0.0f);
  std::vector<std::uint16_t> inst(H * W, 1u);
  for (int i = 0; i < H * W; ++i) {
    // Left half: class 0, instance 1; Right half: class 1, instance 2
    const int col = i % W;
    if (col < W / 2) {
      feats[i * 3 + 0] = 1.0f;
      inst[i] = 1u;
    } else {
      feats[i * 3 + 1] = 1.0f;
      inst[i] = 2u;
    }
  }
  if (!mapper.integrate_depth(depth, H, W, intr, true_pos, true_q, &rgb, &feats, &inst, err)) {
    std::cerr << "integrate_depth failed: " << err << "\n";
    return false;
  }
  if (mapper.active_block_count() == 0u) {
    std::cerr << "FAIL: no active blocks after integrate_depth\n";
    return false;
  }

  // Static stamp + ESDF + SceneRuntime export
  mapper.stamp_sphere({0.0f, 0.0f, 0.50f}, 0.06f);
  std::vector<float> esdf_full;
  if (!mapper.compute_esdf(esdf_full, nullptr, err)) {
    std::cerr << "compute_esdf failed: " << err << "\n";
    return false;
  }
  vkrobo::SceneRuntime scene;
  const auto vh = mapper.export_esdf_to_scene(scene, nullptr, 1u, err);
  if (!vh.valid) {
    std::cerr << "export_esdf_to_scene failed: " << err << "\n";
    return false;
  }

  // Semantic filter: exclude instance 2 -> fewer occupied voxels
  vkrobo::MapperSemanticFilter sf;
  sf.exclude_instance_slot = 2;
  std::vector<float> esdf_filt;
  if (!mapper.compute_esdf(esdf_filt, &sf, err)) {
    std::cerr << "compute_esdf (semantic) failed: " << err << "\n";
    return false;
  }

  // Raycast render depth
  vkrobo::RaycastRenderOutput rend;
  if (!mapper.render_depth(24, 32, {30.0f, 30.0f, 16.0f, 12.0f}, true_pos, true_q, rend, err)) {
    std::cerr << "render_depth failed: " << err << "\n";
    return false;
  }
  int valid_hits = 0;
  for (auto v : rend.valid) if (v != 0u) ++valid_hits;
  if (valid_hits < 50) {
    std::cerr << "FAIL: render_depth produced too few hits (" << valid_hits << ")\n";
    return false;
  }

  // Raycast + LM pose refinement from perturbed z = 0.025 m
  vkrobo::RaycastPoseRefinerConfig rcfg;
  rcfg.n_points = 512;
  rcfg.minimum_valid_depth_pixels = 50;
  rcfg.max_iterations = 20;
  rcfg.minimum_tsdf_weight = 0.5f;
  const auto ref_res = mapper.refine_pose(depth, H, W, intr, {0.0f, 0.0f, 0.025f}, true_q, rcfg);
  std::cout << "[Mapper3D] refine_pose: status=" << static_cast<int>(ref_res.status)
            << " z_init=0.025 -> z_refined=" << ref_res.position[2]
            << " accepted=" << ref_res.accepted_steps << "\n";
  if (ref_res.status != vkrobo::PoseRefinerStatus::kSuccess ||
      std::fabs(ref_res.position[2]) >= 0.015f) {
    std::cerr << "FAIL: refine_pose did not converge toward z=0\n";
    return false;
  }

  // Marching Cubes mesh extraction
  vkrobo::ExtractedMesh mesh;
  if (!mapper.extract_mesh(mesh, nullptr, err) || mesh.triangles.empty()) {
    std::cerr << "FAIL: extract_mesh returned empty mesh\n";
    return false;
  }
  std::cout << "[Mapper3D] extract_mesh: verts=" << (mesh.vertices.size() / 3u)
            << " tris=" << (mesh.triangles.size() / 3u) << "\n";

  // Binary checkpoint save & load with import_weight rescaling
  const std::string ckpt = "/tmp/vkrobo_phase5b_test.vkmc";
  if (!mapper.save_checkpoint(ckpt, err)) {
    std::cerr << "save_checkpoint failed: " << err << "\n";
    return false;
  }
  vkrobo::Mapper3D mapper2(cfg, backend);
  if (!mapper2.load_checkpoint(ckpt, 2.0f, err)) {
    std::cerr << "load_checkpoint failed: " << err << "\n";
    return false;
  }
  std::remove(ckpt.c_str());
  if (mapper2.active_block_count() != mapper.active_block_count()) {
    std::cerr << "FAIL: checkpoint block count mismatch\n";
    return false;
  }
  std::vector<float> esdf_loaded;
  if (!mapper2.compute_esdf(esdf_loaded, nullptr, err)) return false;
  float max_ckpt_diff = 0.0f;
  for (std::size_t i = 0; i < esdf_full.size(); ++i) {
    max_ckpt_diff = std::max(max_ckpt_diff, std::fabs(esdf_full[i] - esdf_loaded[i]));
  }
  if (max_ckpt_diff > 1.0e-5f) {
    std::cerr << "FAIL: checkpoint ESDF mismatch = " << max_ckpt_diff << "\n";
    return false;
  }

  // LiDAR integration + instance removal + decay
  std::vector<float> lidar_rng(16 * 32, 0.55f);
  if (!mapper2.integrate_lidar(lidar_rng, 16, 32, -0.5f, 0.5f, -0.3f, 0.3f, true_pos, true_q, err)) {
    std::cerr << "integrate_lidar failed: " << err << "\n";
    return false;
  }
  mapper2.remove_instance_geometry(2u, 0u);
  mapper2.clear_static_channel();
  mapper2.decay_and_recycle(0.5f, 0.05f);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: phase5b_golden_test <robot_artifact_dir> <golden_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], artifact, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(artifact);
  if (!check_backend_golden("CPU", *cpu, argv[2])) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, argv[3], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!check_backend_golden("Vulkan", *vk, argv[2])) return 1;
  if (!check_mapper3d_e2e(vk.get())) return 1;
  if (vk->validation_error_count() != 0u) {
    std::cerr << "FAIL: Vulkan validation errors = " << vk->validation_error_count() << "\n";
    return 1;
  }
  std::cout << "[Vulkan] validation_error_count = 0\n";
#else
  if (!check_mapper3d_e2e(cpu.get())) return 1;
#endif

  std::cout << "PASS: Phase 5-B Mapper3D / PBA3D / FilterDepth Golden Test\n";
  return 0;
}
