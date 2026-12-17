// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/mapper3d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "vkrobo/compute_backend.h"
#include "internal/thread_pool.h"

namespace vkrobo {
namespace {

constexpr std::uint32_t kCheckpointMagic = 0x434D4B56u;  // "VKMC"
constexpr std::uint32_t kCheckpointVersion = 1u;
constexpr float kEps = 1.0e-6f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }

inline std::array<float, 4> normalize_quat_wxyz(const std::array<float, 4>& q) noexcept {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(n > 1.0e-12f) || !std::isfinite(n)) return {1.0f, 0.0f, 0.0f, 0.0f};
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

inline Vec3 quat_rotate(const std::array<float, 4>& q, const Vec3& v) noexcept {
  const Vec3 qv{q[1], q[2], q[3]};
  const Vec3 t = cross(qv, v) * 2.0f;
  return v + t * q[0] + cross(qv, t);
}

inline Vec3 quat_rotate_inv(const std::array<float, 4>& q, const Vec3& v) noexcept {
  return quat_rotate({q[0], -q[1], -q[2], -q[3]}, v);
}

inline std::array<float, 4> quat_mul(const std::array<float, 4>& a, const std::array<float, 4>& b) noexcept {
  return {
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  };
}

inline std::array<float, 4> exp_so3(const Vec3& w) noexcept {
  const float theta = length(w);
  if (theta < 1.0e-6f) {
    return normalize_quat_wxyz({1.0f, 0.5f * w.x, 0.5f * w.y, 0.5f * w.z});
  }
  const float half = 0.5f * theta;
  const float s = std::sin(half) / theta;
  return {std::cos(half), w.x * s, w.y * s, w.z * s};
}

inline std::int32_t floor_div(std::int32_t a, std::int32_t b) noexcept {
  std::int32_t d = a / b;
  std::int32_t r = a % b;
  if (r != 0 && ((a < 0) != (b < 0))) --d;
  return d;
}

inline std::int32_t floor_mod(std::int32_t a, std::int32_t b) noexcept {
  std::int32_t r = a % b;
  if (r < 0) r += b;
  return r;
}

struct BlockKey {
  std::int32_t bx = 0;
  std::int32_t by = 0;
  std::int32_t bz = 0;
  bool operator==(const BlockKey& o) const noexcept { return bx == o.bx && by == o.by && bz == o.bz; }
};

struct BlockKeyHash {
  std::size_t operator()(const BlockKey& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(k.bx) * 73856093ULL;
    h ^= static_cast<std::size_t>(k.by) * 19349663ULL;
    h ^= static_cast<std::size_t>(k.bz) * 83492791ULL;
    return h;
  }
};

struct TsdfBlock {
  std::vector<float> sdf_sum;           // [BS^3]
  std::vector<float> weight;            // [BS^3]
  std::vector<float> static_sdf;        // [BS^3], +inf when empty
  std::vector<float> rgb_sum;           // [BS^3 * 4] (r_sum, g_sum, b_sum, w)
  std::vector<float> features;          // [BS^3 * D]
  std::vector<float> feature_weight;    // [BS^3]
  std::vector<std::uint16_t> instance;  // [BS^3]

  void init(std::size_t n_vox, bool rgb, std::int32_t fdim, bool inst) {
    sdf_sum.assign(n_vox, 0.0f);
    weight.assign(n_vox, 0.0f);
    static_sdf.assign(n_vox, std::numeric_limits<float>::infinity());
    if (rgb) rgb_sum.assign(n_vox * 4u, 0.0f);
    if (fdim > 0) {
      features.assign(n_vox * static_cast<std::size_t>(fdim), 0.0f);
      feature_weight.assign(n_vox, 0.0f);
    }
    if (inst) instance.assign(n_vox, 0u);
  }
};

// Solve 6x6 symmetric positive-definite linear system A x = b via Cholesky / Gaussian elimination with pivoting.
bool solve_6x6(const double A_in[6][6], const double b_in[6], double x_out[6]) noexcept {
  double A[6][7];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) A[r][c] = A_in[r][c];
    A[r][6] = b_in[r];
  }
  for (int col = 0; col < 6; ++col) {
    int piv = col;
    double best = std::fabs(A[col][col]);
    for (int r = col + 1; r < 6; ++r) {
      if (std::fabs(A[r][col]) > best) {
        best = std::fabs(A[r][col]);
        piv = r;
      }
    }
    if (!(best > 1.0e-12) || !std::isfinite(best)) return false;
    if (piv != col) {
      for (int c = col; c < 7; ++c) std::swap(A[col][c], A[piv][c]);
    }
    const double inv_piv = 1.0 / A[col][col];
    for (int r = col + 1; r < 6; ++r) {
      const double f = A[r][col] * inv_piv;
      for (int c = col; c < 7; ++c) A[r][c] -= f * A[col][c];
    }
  }
  for (int r = 5; r >= 0; --r) {
    double s = A[r][6];
    for (int c = r + 1; c < 6; ++c) s -= A[r][c] * x_out[c];
    x_out[r] = s / A[r][r];
    if (!std::isfinite(x_out[r])) return false;
  }
  return true;
}

// Standalone exact CPU PBA3D fallback when Mapper3D has no ComputeBackend attached.
void cpu_pba3d_fallback(
    const std::vector<std::uint32_t>& occ,
    int nx, int ny, int nz, float vs,
    std::vector<std::int32_t>& out_nearest,
    std::vector<float>& out_dist) {
  const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
  // Exact 3-pass Felzenszwalb-Huttenlocher 1D squared EDT along Z, Y, X (O(N), exact Euclidean).
  constexpr float kInf = 1.0e20f;
  std::vector<float> f(total, kInf);
  for (std::size_t i = 0; i < total; ++i) {
    if (occ[i] != 0u) f[i] = 0.0f;
  }
  auto edt1d = [](const float* src, float* dst, int n, int* v, float* z) {
    int k = 0;
    v[0] = 0;
    z[0] = -kInf;
    z[1] = kInf;
    for (int q = 1; q < n; ++q) {
      if (src[q] >= kInf * 0.5f) continue;
      float s = 0.0f;
      while (true) {
        const int r = v[k];
        if (src[r] >= kInf * 0.5f) {
          v[0] = q;
          z[0] = -kInf;
          z[1] = kInf;
          k = 0;
          break;
        }
        s = ((src[q] + static_cast<float>(q * q)) - (src[r] + static_cast<float>(r * r))) /
            (2.0f * static_cast<float>(q - r));
        if (s <= z[k]) {
          --k;
          if (k < 0) {
            k = 0;
            v[0] = q;
            z[0] = -kInf;
            z[1] = kInf;
            break;
          }
        } else {
          ++k;
          v[k] = q;
          z[k] = s;
          z[k + 1] = kInf;
          break;
        }
      }
    }
    if (src[v[0]] >= kInf * 0.5f) {
      for (int q = 0; q < n; ++q) dst[q] = kInf;
      return;
    }
    int kk = 0;
    for (int q = 0; q < n; ++q) {
      while (z[kk + 1] < static_cast<float>(q)) ++kk;
      const float d = static_cast<float>(q - v[kk]);
      dst[q] = d * d + src[v[kk]];
    }
  };

  const int max_dim = std::max({nx, ny, nz});
  // Z pass (parallel over x)
  internal::cpu_thread_pool().parallel_for(nx, 8, [&](int x_begin, int x_end) {
    std::vector<int> v(static_cast<std::size_t>(max_dim));
    std::vector<float> zbuf(static_cast<std::size_t>(max_dim + 1));
    std::vector<float> out1d(static_cast<std::size_t>(max_dim));
    for (int x = x_begin; x < x_end; ++x) {
      for (int y = 0; y < ny; ++y) {
        float* row = &f[(static_cast<std::size_t>(x) * ny + y) * nz];
        edt1d(row, out1d.data(), nz, v.data(), zbuf.data());
        std::memcpy(row, out1d.data(), static_cast<std::size_t>(nz) * sizeof(float));
      }
    }
  });
  // Y pass (parallel over x)
  internal::cpu_thread_pool().parallel_for(nx, 8, [&](int x_begin, int x_end) {
    std::vector<int> v(static_cast<std::size_t>(max_dim));
    std::vector<float> zbuf(static_cast<std::size_t>(max_dim + 1));
    std::vector<float> tmp(static_cast<std::size_t>(max_dim));
    std::vector<float> out1d(static_cast<std::size_t>(max_dim));
    for (int x = x_begin; x < x_end; ++x) {
      for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) tmp[static_cast<std::size_t>(y)] = f[(static_cast<std::size_t>(x) * ny + y) * nz + z];
        edt1d(tmp.data(), out1d.data(), ny, v.data(), zbuf.data());
        for (int y = 0; y < ny; ++y) f[(static_cast<std::size_t>(x) * ny + y) * nz + z] = out1d[static_cast<std::size_t>(y)];
      }
    }
  });
  // X pass (parallel over y)
  internal::cpu_thread_pool().parallel_for(ny, 8, [&](int y_begin, int y_end) {
    std::vector<int> v(static_cast<std::size_t>(max_dim));
    std::vector<float> zbuf(static_cast<std::size_t>(max_dim + 1));
    std::vector<float> tmp(static_cast<std::size_t>(max_dim));
    std::vector<float> out1d(static_cast<std::size_t>(max_dim));
    for (int y = y_begin; y < y_end; ++y) {
      for (int z = 0; z < nz; ++z) {
        for (int x = 0; x < nx; ++x) tmp[static_cast<std::size_t>(x)] = f[(static_cast<std::size_t>(x) * ny + y) * nz + z];
        edt1d(tmp.data(), out1d.data(), nx, v.data(), zbuf.data());
        for (int x = 0; x < nx; ++x) f[(static_cast<std::size_t>(x) * ny + y) * nz + z] = out1d[static_cast<std::size_t>(x)];
      }
    }
  });
  out_nearest.assign(total, -1);
  out_dist.resize(total);
  for (std::size_t i = 0; i < total; ++i) {
    out_dist[i] = (f[i] >= kInf * 0.5f) ? std::numeric_limits<float>::infinity() : (vs * std::sqrt(f[i]));
  }
}

}  // namespace

struct Mapper3D::Impl {
  std::unordered_map<BlockKey, TsdfBlock, BlockKeyHash> blocks;
  std::size_t block_voxels = 512u;

  TsdfBlock& get_or_create(const BlockKey& k, const Mapper3DConfig& cfg) {
    auto it = blocks.find(k);
    if (it != blocks.end()) return it->second;
    TsdfBlock blk;
    blk.init(block_voxels, cfg.enable_rgb, cfg.feature_dim, cfg.enable_instances);
    return blocks.emplace(k, std::move(blk)).first->second;
  }

  std::size_t local_idx(std::int32_t lx, std::int32_t ly, std::int32_t lz, std::int32_t bs) const noexcept {
    return (static_cast<std::size_t>(lx) * static_cast<std::size_t>(bs) + static_cast<std::size_t>(ly)) *
               static_cast<std::size_t>(bs) +
           static_cast<std::size_t>(lz);
  }

  bool voxel_passes_filter(
      const TsdfBlock& blk,
      std::size_t li,
      const Mapper3DConfig& cfg,
      const MapperSemanticFilter* filter) const noexcept {
    if (filter == nullptr) return true;
    if (filter->exclude_instance_slot > 0 && !blk.instance.empty() &&
        static_cast<std::int32_t>(blk.instance[li]) == filter->exclude_instance_slot) {
      return false;
    }
    const bool has_sem_query = (filter->target_class >= 0 || !filter->target.empty());
    if (!has_sem_query || cfg.feature_dim <= 0 || blk.features.empty()) {
      return true;
    }
    const float fw = blk.feature_weight[li];
    bool matched = false;
    if (fw > 1.0e-6f) {
      const std::size_t D = static_cast<std::size_t>(cfg.feature_dim);
      const float* fv = &blk.features[li * D];
      int best_cls = 0;
      float best_val = fv[0];
      for (std::size_t d = 1; d < D; ++d) {
        if (fv[d] > best_val) {
          best_val = fv[d];
          best_cls = static_cast<int>(d);
        }
      }
      int target_cls = filter->target_class;
      if (target_cls < 0 && filter->target.size() == D) {
        target_cls = 0;
        float tv = filter->target[0];
        for (std::size_t d = 1; d < D; ++d) {
          if (filter->target[d] > tv) {
            tv = filter->target[d];
            target_cls = static_cast<int>(d);
          }
        }
      }
      const bool argmax_ok = (!filter->require_argmax) || (best_cls == target_cls);
      bool sim_ok = true;
      if (filter->use_min_similarity && filter->target.size() == D) {
        float dot_ft = 0.0f, nf2 = 0.0f, nt2 = 0.0f;
        for (std::size_t d = 0; d < D; ++d) {
          dot_ft += fv[d] * filter->target[d];
          nf2 += fv[d] * fv[d];
          nt2 += filter->target[d] * filter->target[d];
        }
        const float denom = std::sqrt(nf2 * nt2);
        const float cos_sim = (denom > 1.0e-8f) ? (dot_ft / denom) : -1.0f;
        sim_ok = (cos_sim >= filter->min_similarity);
      }
      matched = argmax_ok && sim_ok;
    }
    return filter->exclude ? !matched : matched;
  }

  // Combined dynamic + static SDF at integer global voxel coordinate (gx, gy, gz).
  bool query_voxel_sdf(
      std::int32_t gx, std::int32_t gy, std::int32_t gz,
      const Mapper3DConfig& cfg,
      const MapperSemanticFilter* filter,
      float& sdf_out,
      float& weight_out,
      std::array<std::uint8_t, 3>* rgb_out = nullptr) const noexcept {
    const std::int32_t bs = cfg.block_size;
    const BlockKey bk{floor_div(gx, bs), floor_div(gy, bs), floor_div(gz, bs)};
    auto it = blocks.find(bk);
    if (it == blocks.end()) return false;
    const TsdfBlock& blk = it->second;
    const std::size_t li = local_idx(floor_mod(gx, bs), floor_mod(gy, bs), floor_mod(gz, bs), bs);
    const float w = blk.weight[li];
    const float st = blk.static_sdf[li];
    const bool has_dyn = (w >= cfg.minimum_tsdf_weight) && voxel_passes_filter(blk, li, cfg, filter);
    const bool has_stat = std::isfinite(st);
    if (!has_dyn && !has_stat) return false;
    if (has_dyn && has_stat) {
      const float dyn_sdf = blk.sdf_sum[li] / w;
      sdf_out = std::min(dyn_sdf, st);
      weight_out = std::max(w, 1.0f);
    } else if (has_dyn) {
      sdf_out = blk.sdf_sum[li] / w;
      weight_out = w;
    } else {
      sdf_out = st;
      weight_out = 1.0f;
    }
    if (rgb_out != nullptr && !blk.rgb_sum.empty() && blk.rgb_sum[li * 4u + 3u] > 1.0e-6f) {
      const float rw = blk.rgb_sum[li * 4u + 3u];
      for (int c = 0; c < 3; ++c) {
        (*rgb_out)[static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(
            std::clamp(blk.rgb_sum[li * 4u + static_cast<std::size_t>(c)] / rw, 0.0f, 255.0f));
      }
    }
    return true;
  }
};

Mapper3D::Mapper3D(const Mapper3DConfig& cfg, ComputeBackend* backend)
    : cfg_(cfg), backend_(backend), impl_(std::make_unique<Impl>()) {
  if (cfg_.block_size <= 0) cfg_.block_size = 8;
  if (!std::isfinite(cfg_.voxel_size) || cfg_.voxel_size <= 0.0f ||
      !std::isfinite(cfg_.truncation_distance) || cfg_.truncation_distance <= 0.0f ||
      !std::isfinite(cfg_.raycast_min_step_voxels) || cfg_.raycast_min_step_voxels <= 0.0f ||
      !std::isfinite(cfg_.raycast_step_scale) || cfg_.raycast_step_scale <= 0.0f ||
      !std::isfinite(cfg_.lidar_linear_max_diff_voxels) || cfg_.lidar_linear_max_diff_voxels < 0.0f ||
      !std::isfinite(cfg_.lidar_nearest_max_perp_voxels) || cfg_.lidar_nearest_max_perp_voxels < 0.0f ||
      !std::isfinite(cfg_.esdf_occupancy_threshold_voxels) ||
      !std::isfinite(cfg_.esdf_default_distance)) {
    throw std::invalid_argument("Mapper3D: invalid Mapper3DConfig parameters");
  }
  impl_->block_voxels =
      static_cast<std::size_t>(cfg_.block_size) * static_cast<std::size_t>(cfg_.block_size) *
      static_cast<std::size_t>(cfg_.block_size);
}

Mapper3D::~Mapper3D() = default;

void Mapper3D::reset() { impl_->blocks.clear(); }

std::size_t Mapper3D::active_block_count() const noexcept { return impl_->blocks.size(); }

bool Mapper3D::integrate_depth(
    const std::vector<float>& depth_hw,
    std::int32_t height,
    std::int32_t width,
    const std::array<float, 4>& intrinsics_fxfycxcy,
    const std::array<float, 3>& cam_pos,
    const std::array<float, 4>& cam_quat_wxyz,
    const std::vector<std::uint8_t>* rgb_u8,
    const std::vector<float>* features_hwd,
    const std::vector<std::uint16_t>* instance_slots_hw,
    std::string& error_out) {
  if (height <= 0 || width <= 0 ||
      depth_hw.size() != static_cast<std::size_t>(height) * static_cast<std::size_t>(width)) {
    error_out = "Mapper3D::integrate_depth: invalid depth_hw dimensions";
    return false;
  }
  const float fx = intrinsics_fxfycxcy[0];
  const float fy = intrinsics_fxfycxcy[1];
  const float cx = intrinsics_fxfycxcy[2];
  const float cy = intrinsics_fxfycxcy[3];
  if (!(fx > 0.0f) || !(fy > 0.0f)) {
    error_out = "Mapper3D::integrate_depth: fx, fy must be > 0";
    return false;
  }
  const std::size_t hw = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  if (rgb_u8 != nullptr && rgb_u8->size() != hw * 3u) {
    error_out = "Mapper3D::integrate_depth: rgb_u8 size mismatch";
    return false;
  }
  if (features_hwd != nullptr &&
      (cfg_.feature_dim <= 0 || features_hwd->size() != hw * static_cast<std::size_t>(cfg_.feature_dim))) {
    error_out = "Mapper3D::integrate_depth: features_hwd size mismatch";
    return false;
  }
  if (instance_slots_hw != nullptr && instance_slots_hw->size() != hw) {
    error_out = "Mapper3D::integrate_depth: instance_slots_hw size mismatch";
    return false;
  }

  const auto q = normalize_quat_wxyz(cam_quat_wxyz);
  const Vec3 cpos{cam_pos[0], cam_pos[1], cam_pos[2]};
  const float vs = cfg_.voxel_size;
  const float trunc = cfg_.truncation_distance;
  const std::int32_t bs = cfg_.block_size;
  const float block_edge = static_cast<float>(bs) * vs;
  const float safe_step = block_edge / 1.42f;
  const int num_samples = static_cast<int>(std::ceil(2.0f * trunc / safe_step)) + 1;

  // Stage 1: Parallel ray-band block allocation with per-thread dedup and adjacent-block caching
  const float inv_fx = 1.0f / fx;
  const float inv_fy = 1.0f / fy;
  const float inv_vs = 1.0f / vs;
  const int n_threads = internal::cpu_thread_pool().total_threads();
  std::vector<std::unordered_set<BlockKey, BlockKeyHash>> local_vis(static_cast<std::size_t>(n_threads));
  internal::cpu_thread_pool().parallel_for_dynamic(height, 16, 16, [&](int tid, int py_begin, int py_end) {
    auto& vis = local_vis[static_cast<std::size_t>(tid)];
    bool has_last_bk = false;
    BlockKey last_bk{0, 0, 0};
    for (std::int32_t py = py_begin; py < py_end; ++py) {
      const float ry = (static_cast<float>(py) - cy) * inv_fy;
      const float* row_d = depth_hw.data() + static_cast<std::size_t>(py) * static_cast<std::size_t>(width);
      for (std::int32_t px = 0; px < width; ++px) {
        const float d = row_d[px];
        if (!std::isfinite(d) || d < cfg_.depth_minimum_distance || d > cfg_.depth_maximum_distance) {
          continue;
        }
        const Vec3 ray_cam{(static_cast<float>(px) - cx) * inv_fx, ry, 1.0f};
        const Vec3 ray_w = quat_rotate(q, ray_cam);
        for (int s = 0; s < num_samples; ++s) {
          const float frac = (num_samples > 1) ? (static_cast<float>(s) / static_cast<float>(num_samples - 1)) : 0.5f;
          const float z_samp = d - trunc + frac * (2.0f * trunc);
          if (z_samp <= 0.0f) continue;
          const Vec3 pw = cpos + ray_w * z_samp;
          const std::int32_t gx = static_cast<std::int32_t>(std::floor((pw.x - cfg_.origin[0]) * inv_vs));
          const std::int32_t gy = static_cast<std::int32_t>(std::floor((pw.y - cfg_.origin[1]) * inv_vs));
          const std::int32_t gz = static_cast<std::int32_t>(std::floor((pw.z - cfg_.origin[2]) * inv_vs));
          const BlockKey bk{floor_div(gx, bs), floor_div(gy, bs), floor_div(gz, bs)};
          if (!has_last_bk || !(bk == last_bk)) {
            vis.insert(bk);
            last_bk = bk;
            has_last_bk = true;
          }
        }
      }
    }
  });
  std::unordered_set<BlockKey, BlockKeyHash> visible_blocks;
  for (const auto& lv : local_vis) {
    visible_blocks.insert(lv.begin(), lv.end());
  }

  // Stage 2: Pre-allocate/fetch blocks on main thread, then integrate blocks in parallel (zero float atomics)
  std::vector<std::pair<BlockKey, TsdfBlock*>> block_tasks;
  block_tasks.reserve(visible_blocks.size());
  for (const BlockKey& bk : visible_blocks) {
    block_tasks.emplace_back(bk, &impl_->get_or_create(bk, cfg_));
  }
  const int n_blocks = static_cast<int>(block_tasks.size());
  internal::cpu_thread_pool().parallel_for_dynamic(n_blocks, 4, 4, [&](int /*tid*/, int b_begin, int b_end) {
    for (int bi = b_begin; bi < b_end; ++bi) {
      const BlockKey bk = block_tasks[static_cast<std::size_t>(bi)].first;
      TsdfBlock& blk = *block_tasks[static_cast<std::size_t>(bi)].second;
      const std::int32_t base_x = bk.bx * bs;
      const std::int32_t base_y = bk.by * bs;
      const std::int32_t base_z = bk.bz * bs;
      for (std::int32_t lx = 0; lx < bs; ++lx) {
        const float pwx = cfg_.origin[0] + (static_cast<float>(base_x + lx) + 0.5f) * vs;
        for (std::int32_t ly = 0; ly < bs; ++ly) {
          const float pwy = cfg_.origin[1] + (static_cast<float>(base_y + ly) + 0.5f) * vs;
          for (std::int32_t lz = 0; lz < bs; ++lz) {
            const Vec3 pw{pwx, pwy, cfg_.origin[2] + (static_cast<float>(base_z + lz) + 0.5f) * vs};
            const Vec3 pc = quat_rotate_inv(q, pw - cpos);
            if (pc.z < cfg_.depth_minimum_distance || pc.z > cfg_.depth_maximum_distance) continue;
            const float inv_pcz = 1.0f / pc.z;
            const int u = static_cast<int>(std::lround(pc.x * fx * inv_pcz + cx));
            const int v = static_cast<int>(std::lround(pc.y * fy * inv_pcz + cy));
            if (u < 0 || u >= width || v < 0 || v >= height) continue;
            const std::size_t pidx = static_cast<std::size_t>(v * width + u);
            const float d_obs = depth_hw[pidx];
            if (!std::isfinite(d_obs) || d_obs < cfg_.depth_minimum_distance || d_obs > cfg_.depth_maximum_distance) {
              continue;
            }
            const float raw_sdf = d_obs - pc.z;
            if (raw_sdf < -trunc) continue;
            const float sdf = std::min(raw_sdf, trunc);
            const float w_add = 1.0f;  // wp_integrate_common.py:61-105
            const std::size_t li = impl_->local_idx(lx, ly, lz, bs);
            blk.sdf_sum[li] += sdf * w_add;
            blk.weight[li] += w_add;
            if (blk.weight[li] > cfg_.accumulator_w_max) {
              const float scale = cfg_.accumulator_w_max / blk.weight[li];
              blk.sdf_sum[li] *= scale;
              blk.weight[li] = cfg_.accumulator_w_max;
            }
            if (std::fabs(raw_sdf) <= trunc) {
              if (rgb_u8 != nullptr && !blk.rgb_sum.empty()) {
                blk.rgb_sum[li * 4u + 0u] += static_cast<float>((*rgb_u8)[pidx * 3u + 0u]);
                blk.rgb_sum[li * 4u + 1u] += static_cast<float>((*rgb_u8)[pidx * 3u + 1u]);
                blk.rgb_sum[li * 4u + 2u] += static_cast<float>((*rgb_u8)[pidx * 3u + 2u]);
                blk.rgb_sum[li * 4u + 3u] += 1.0f;
              }
              if (features_hwd != nullptr && cfg_.feature_dim > 0 && !blk.features.empty()) {
                const std::size_t D = static_cast<std::size_t>(cfg_.feature_dim);
                for (std::size_t d = 0; d < D; ++d) {
                  blk.features[li * D + d] += (*features_hwd)[pidx * D + d];
                }
                blk.feature_weight[li] += 1.0f;
              }
              if (instance_slots_hw != nullptr && !blk.instance.empty()) {
                const std::uint16_t slot = (*instance_slots_hw)[pidx];
                if (slot != 0u) blk.instance[li] = slot;
              }
            }
          }
        }
      }
    }
  });
  return true;
}

bool Mapper3D::integrate_lidar(
    const std::vector<float>& range_hw,
    std::int32_t height,
    std::int32_t width,
    float azim_min_rad,
    float azim_max_rad,
    float elev_min_rad,
    float elev_max_rad,
    const std::array<float, 3>& lidar_pos,
    const std::array<float, 4>& lidar_quat_wxyz,
    std::string& error_out) {
  if (height <= 0 || width <= 0 ||
      range_hw.size() != static_cast<std::size_t>(height) * static_cast<std::size_t>(width)) {
    error_out = "Mapper3D::integrate_lidar: invalid range_hw dimensions";
    return false;
  }
  if (!(azim_max_rad > azim_min_rad) || !(elev_max_rad > elev_min_rad)) {
    error_out = "Mapper3D::integrate_lidar: invalid angular bounds";
    return false;
  }
  const auto q = normalize_quat_wxyz(lidar_quat_wxyz);
  const Vec3 lpos{lidar_pos[0], lidar_pos[1], lidar_pos[2]};
  const float vs = cfg_.voxel_size;
  const float trunc = cfg_.truncation_distance;
  const std::int32_t bs = cfg_.block_size;
  const float safe_step = (static_cast<float>(bs) * vs) / 1.42f;
  const int num_samples = static_cast<int>(std::ceil(2.0f * trunc / safe_step)) + 1;
  const float d_az = (azim_max_rad - azim_min_rad) / static_cast<float>(std::max(width - 1, 1));
  const float d_el = (elev_max_rad - elev_min_rad) / static_cast<float>(std::max(height - 1, 1));

  std::unordered_set<BlockKey, BlockKeyHash> visible_blocks;
  for (std::int32_t r = 0; r < height; ++r) {
    const float el = elev_min_rad + static_cast<float>(r) * d_el;
    const float ce = std::cos(el);
    const float se = std::sin(el);
    for (std::int32_t c = 0; c < width; ++c) {
      const float rng = range_hw[static_cast<std::size_t>(r * width + c)];
      if (!std::isfinite(rng) || rng < cfg_.depth_minimum_distance || rng > cfg_.depth_maximum_distance) {
        continue;
      }
      const float az = azim_min_rad + static_cast<float>(c) * d_az;
      const Vec3 dir_l{ce * std::cos(az), ce * std::sin(az), se};
      const Vec3 dir_w = quat_rotate(q, dir_l);
      for (int s = 0; s < num_samples; ++s) {
        const float frac = (num_samples > 1) ? (static_cast<float>(s) / static_cast<float>(num_samples - 1)) : 0.5f;
        const float t = rng - trunc + frac * (2.0f * trunc);
        if (t <= 0.0f) continue;
        const Vec3 pw = lpos + dir_w * t;
        const std::int32_t gx = static_cast<std::int32_t>(std::floor((pw.x - cfg_.origin[0]) / vs));
        const std::int32_t gy = static_cast<std::int32_t>(std::floor((pw.y - cfg_.origin[1]) / vs));
        const std::int32_t gz = static_cast<std::int32_t>(std::floor((pw.z - cfg_.origin[2]) / vs));
        visible_blocks.insert({floor_div(gx, bs), floor_div(gy, bs), floor_div(gz, bs)});
      }
    }
  }

  const float linear_max_diff = cfg_.lidar_linear_max_diff_voxels * vs;
  const float nearest_max_perp = cfg_.lidar_nearest_max_perp_voxels * vs;

  for (const BlockKey& bk : visible_blocks) {
    TsdfBlock& blk = impl_->get_or_create(bk, cfg_);
    const std::int32_t base_x = bk.bx * bs;
    const std::int32_t base_y = bk.by * bs;
    const std::int32_t base_z = bk.bz * bs;
    for (std::int32_t lx = 0; lx < bs; ++lx) {
      for (std::int32_t ly = 0; ly < bs; ++ly) {
        for (std::int32_t lz = 0; lz < bs; ++lz) {
          const Vec3 pw{
              cfg_.origin[0] + (static_cast<float>(base_x + lx) + 0.5f) * vs,
              cfg_.origin[1] + (static_cast<float>(base_y + ly) + 0.5f) * vs,
              cfg_.origin[2] + (static_cast<float>(base_z + lz) + 0.5f) * vs,
          };
          const Vec3 pl = quat_rotate_inv(q, pw - lpos);
          const float r_vox = length(pl);
          if (r_vox < cfg_.depth_minimum_distance || r_vox > cfg_.depth_maximum_distance) continue;
          const float az = std::atan2(pl.y, pl.x);
          const float el = std::asin(std::clamp(pl.z / r_vox, -1.0f, 1.0f));
          if (az < azim_min_rad || az > azim_max_rad || el < elev_min_rad || el > elev_max_rad) continue;
          const float fc = (az - azim_min_rad) / d_az;
          const float fr = (el - elev_min_rad) / d_el;
          const int c0 = std::clamp(static_cast<int>(std::floor(fc)), 0, width - 1);
          const int r0 = std::clamp(static_cast<int>(std::floor(fr)), 0, height - 1);
          const int c1 = std::min(c0 + 1, width - 1);
          const int r1 = std::min(r0 + 1, height - 1);
          const float d00 = range_hw[static_cast<std::size_t>(r0 * width + c0)];
          const float d01 = range_hw[static_cast<std::size_t>(r0 * width + c1)];
          const float d10 = range_hw[static_cast<std::size_t>(r1 * width + c0)];
          const float d11 = range_hw[static_cast<std::size_t>(r1 * width + c1)];

          float r_obs = -1.0f;
          const bool all_valid =
              std::isfinite(d00) && std::isfinite(d01) && std::isfinite(d10) && std::isfinite(d11) &&
              d00 >= cfg_.depth_minimum_distance && d01 >= cfg_.depth_minimum_distance &&
              d10 >= cfg_.depth_minimum_distance && d11 >= cfg_.depth_minimum_distance;
          if (all_valid) {
            const float dmin = std::min({d00, d01, d10, d11});
            const float dmax = std::max({d00, d01, d10, d11});
            if (dmax - dmin <= linear_max_diff) {
              const float wc = fc - static_cast<float>(c0);
              const float wr = fr - static_cast<float>(r0);
              r_obs = (1.0f - wr) * ((1.0f - wc) * d00 + wc * d01) + wr * ((1.0f - wc) * d10 + wc * d11);
            }
          }
          if (r_obs < 0.0f) {
            const int cn = std::clamp(static_cast<int>(std::lround(fc)), 0, width - 1);
            const int rn = std::clamp(static_cast<int>(std::lround(fr)), 0, height - 1);
            const float dn = range_hw[static_cast<std::size_t>(rn * width + cn)];
            if (!std::isfinite(dn) || dn < cfg_.depth_minimum_distance || dn > cfg_.depth_maximum_distance) continue;
            const float el_n = elev_min_rad + static_cast<float>(rn) * d_el;
            const float az_n = azim_min_rad + static_cast<float>(cn) * d_az;
            const Vec3 ray_n{std::cos(el_n) * std::cos(az_n), std::cos(el_n) * std::sin(az_n), std::sin(el_n)};
            const float perp = length(pl - ray_n * dot(pl, ray_n));
            if (perp > nearest_max_perp) continue;
            r_obs = dn;
          }
          const float raw_sdf = r_obs - r_vox;
          if (raw_sdf < -trunc) continue;
          const float sdf = std::min(raw_sdf, trunc);
          const std::size_t li = impl_->local_idx(lx, ly, lz, bs);
          blk.sdf_sum[li] += sdf;
          blk.weight[li] += 1.0f;
          if (blk.weight[li] > cfg_.accumulator_w_max) {
            const float sc = cfg_.accumulator_w_max / blk.weight[li];
            blk.sdf_sum[li] *= sc;
            blk.weight[li] = cfg_.accumulator_w_max;
          }
        }
      }
    }
  }
  return true;
}

void Mapper3D::decay_and_recycle(float decay_factor, float empty_weight_threshold) {
  for (auto it = impl_->blocks.begin(); it != impl_->blocks.end();) {
    TsdfBlock& blk = it->second;
    float w_sum = 0.0f;
    bool has_static = false;
    for (std::size_t i = 0; i < impl_->block_voxels; ++i) {
      if (decay_factor < 1.0f) {
        blk.sdf_sum[i] *= decay_factor;
        blk.weight[i] *= decay_factor;
        if (!blk.rgb_sum.empty()) {
          for (int c = 0; c < 4; ++c) blk.rgb_sum[i * 4u + static_cast<std::size_t>(c)] *= decay_factor;
        }
        if (!blk.feature_weight.empty()) {
          blk.feature_weight[i] *= decay_factor;
          const std::size_t D = static_cast<std::size_t>(cfg_.feature_dim);
          for (std::size_t d = 0; d < D; ++d) blk.features[i * D + d] *= decay_factor;
        }
      }
      w_sum += blk.weight[i];
      if (std::isfinite(blk.static_sdf[i])) has_static = true;
    }
    if (!has_static && w_sum < empty_weight_threshold) {
      it = impl_->blocks.erase(it);
    } else {
      ++it;
    }
  }
}

void Mapper3D::clear_static_channel() {
  for (auto& kv : impl_->blocks) {
    std::fill(kv.second.static_sdf.begin(), kv.second.static_sdf.end(), std::numeric_limits<float>::infinity());
  }
}

void Mapper3D::stamp_cuboid(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& full_extents) {
  const auto q = normalize_quat_wxyz(quat_wxyz);
  const float hx = 0.5f * full_extents[0], hy = 0.5f * full_extents[1], hz = 0.5f * full_extents[2];
  const float pad = std::sqrt(hx * hx + hy * hy + hz * hz) + cfg_.truncation_distance;
  const float vs = cfg_.voxel_size;
  const std::int32_t bs = cfg_.block_size;
  const std::int32_t bx0 = floor_div(static_cast<std::int32_t>(std::floor((position[0] - pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by0 = floor_div(static_cast<std::int32_t>(std::floor((position[1] - pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz0 = floor_div(static_cast<std::int32_t>(std::floor((position[2] - pad - cfg_.origin[2]) / vs)), bs);
  const std::int32_t bx1 = floor_div(static_cast<std::int32_t>(std::floor((position[0] + pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by1 = floor_div(static_cast<std::int32_t>(std::floor((position[1] + pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz1 = floor_div(static_cast<std::int32_t>(std::floor((position[2] + pad - cfg_.origin[2]) / vs)), bs);
  const Vec3 pos{position[0], position[1], position[2]};

  for (std::int32_t bx = bx0; bx <= bx1; ++bx) {
    for (std::int32_t by = by0; by <= by1; ++by) {
      for (std::int32_t bz = bz0; bz <= bz1; ++bz) {
        TsdfBlock& blk = impl_->get_or_create({bx, by, bz}, cfg_);
        for (std::int32_t lx = 0; lx < bs; ++lx) {
          for (std::int32_t ly = 0; ly < bs; ++ly) {
            for (std::int32_t lz = 0; lz < bs; ++lz) {
              const Vec3 pw{
                  cfg_.origin[0] + (static_cast<float>(bx * bs + lx) + 0.5f) * vs,
                  cfg_.origin[1] + (static_cast<float>(by * bs + ly) + 0.5f) * vs,
                  cfg_.origin[2] + (static_cast<float>(bz * bs + lz) + 0.5f) * vs,
              };
              const Vec3 lp = quat_rotate_inv(q, pw - pos);
              const float qx = std::fabs(lp.x) - hx;
              const float qy = std::fabs(lp.y) - hy;
              const float qz = std::fabs(lp.z) - hz;
              const float cx = std::max(qx, 0.0f), cy = std::max(qy, 0.0f), cz = std::max(qz, 0.0f);
              const float sdf = std::sqrt(cx * cx + cy * cy + cz * cz) + std::min(std::max({qx, qy, qz}), 0.0f);
              if (sdf <= cfg_.truncation_distance) {
                const std::size_t li = impl_->local_idx(lx, ly, lz, bs);
                blk.static_sdf[li] = std::min(blk.static_sdf[li], std::max(sdf, -cfg_.truncation_distance));
              }
            }
          }
        }
      }
    }
  }
}

void Mapper3D::stamp_sphere(const std::array<float, 3>& center, float radius) {
  const float pad = radius + cfg_.truncation_distance;
  const float vs = cfg_.voxel_size;
  const std::int32_t bs = cfg_.block_size;
  const std::int32_t bx0 = floor_div(static_cast<std::int32_t>(std::floor((center[0] - pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by0 = floor_div(static_cast<std::int32_t>(std::floor((center[1] - pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz0 = floor_div(static_cast<std::int32_t>(std::floor((center[2] - pad - cfg_.origin[2]) / vs)), bs);
  const std::int32_t bx1 = floor_div(static_cast<std::int32_t>(std::floor((center[0] + pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by1 = floor_div(static_cast<std::int32_t>(std::floor((center[1] + pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz1 = floor_div(static_cast<std::int32_t>(std::floor((center[2] + pad - cfg_.origin[2]) / vs)), bs);
  const Vec3 c{center[0], center[1], center[2]};

  for (std::int32_t bx = bx0; bx <= bx1; ++bx) {
    for (std::int32_t by = by0; by <= by1; ++by) {
      for (std::int32_t bz = bz0; bz <= bz1; ++bz) {
        TsdfBlock& blk = impl_->get_or_create({bx, by, bz}, cfg_);
        for (std::int32_t lx = 0; lx < bs; ++lx) {
          for (std::int32_t ly = 0; ly < bs; ++ly) {
            for (std::int32_t lz = 0; lz < bs; ++lz) {
              const Vec3 pw{
                  cfg_.origin[0] + (static_cast<float>(bx * bs + lx) + 0.5f) * vs,
                  cfg_.origin[1] + (static_cast<float>(by * bs + ly) + 0.5f) * vs,
                  cfg_.origin[2] + (static_cast<float>(bz * bs + lz) + 0.5f) * vs,
              };
              const float sdf = length(pw - c) - radius;
              if (sdf <= cfg_.truncation_distance) {
                const std::size_t li = impl_->local_idx(lx, ly, lz, bs);
                blk.static_sdf[li] = std::min(blk.static_sdf[li], std::max(sdf, -cfg_.truncation_distance));
              }
            }
          }
        }
      }
    }
  }
}

void Mapper3D::stamp_mesh(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const MeshBvh& bvh) {
  if (bvh.empty()) return;
  const auto q = normalize_quat_wxyz(quat_wxyz);
  const auto bmin = bvh.bounds_min();
  const auto bmax = bvh.bounds_max();
  const auto sz = bvh.bbox_size();
  const Vec3 local_center{0.5f * (bmin[0] + bmax[0]), 0.5f * (bmin[1] + bmax[1]), 0.5f * (bmin[2] + bmax[2])};
  const Vec3 rotated_center = quat_rotate(q, local_center);
  const Vec3 world_center{position[0] + rotated_center.x, position[1] + rotated_center.y, position[2] + rotated_center.z};
  const float pad = 0.5f * std::sqrt(sz[0] * sz[0] + sz[1] * sz[1] + sz[2] * sz[2]) + cfg_.truncation_distance;
  const float vs = cfg_.voxel_size;
  const std::int32_t bs = cfg_.block_size;
  const std::int32_t bx0 = floor_div(static_cast<std::int32_t>(std::floor((world_center.x - pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by0 = floor_div(static_cast<std::int32_t>(std::floor((world_center.y - pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz0 = floor_div(static_cast<std::int32_t>(std::floor((world_center.z - pad - cfg_.origin[2]) / vs)), bs);
  const std::int32_t bx1 = floor_div(static_cast<std::int32_t>(std::floor((world_center.x + pad - cfg_.origin[0]) / vs)), bs);
  const std::int32_t by1 = floor_div(static_cast<std::int32_t>(std::floor((world_center.y + pad - cfg_.origin[1]) / vs)), bs);
  const std::int32_t bz1 = floor_div(static_cast<std::int32_t>(std::floor((world_center.z + pad - cfg_.origin[2]) / vs)), bs);
  const Vec3 pos{position[0], position[1], position[2]};

  for (std::int32_t bx = bx0; bx <= bx1; ++bx) {
    for (std::int32_t by = by0; by <= by1; ++by) {
      for (std::int32_t bz = bz0; bz <= bz1; ++bz) {
        TsdfBlock& blk = impl_->get_or_create({bx, by, bz}, cfg_);
        for (std::int32_t lx = 0; lx < bs; ++lx) {
          for (std::int32_t ly = 0; ly < bs; ++ly) {
            for (std::int32_t lz = 0; lz < bs; ++lz) {
              const Vec3 pw{
                  cfg_.origin[0] + (static_cast<float>(bx * bs + lx) + 0.5f) * vs,
                  cfg_.origin[1] + (static_cast<float>(by * bs + ly) + 0.5f) * vs,
                  cfg_.origin[2] + (static_cast<float>(bz * bs + lz) + 0.5f) * vs,
              };
              const Vec3 lp = quat_rotate_inv(q, pw - pos);
              const MeshSdfQueryResult r = bvh.query_point_sdf({lp.x, lp.y, lp.z}, pad);
              if (r.hit && r.signed_distance <= cfg_.truncation_distance) {
                const std::size_t li = impl_->local_idx(lx, ly, lz, bs);
                blk.static_sdf[li] = std::min(blk.static_sdf[li], std::max(r.signed_distance, -cfg_.truncation_distance));
              }
            }
          }
        }
      }
    }
  }
}

void Mapper3D::clear_instance_slot(std::uint16_t instance_slot) {
  if (instance_slot == 0u) return;
  for (auto& kv : impl_->blocks) {
    for (auto& s : kv.second.instance) {
      if (s == instance_slot) s = 0u;
    }
  }
}

void Mapper3D::remove_instance_geometry(std::uint16_t instance_slot, std::uint64_t semantic_class_mask) {
  if (instance_slot == 0u) return;
  for (auto& kv : impl_->blocks) {
    TsdfBlock& blk = kv.second;
    if (blk.instance.empty()) continue;
    bool block_has_inst = false;
    for (std::uint16_t s : blk.instance) {
      if (s == instance_slot) { block_has_inst = true; break; }
    }
    if (!block_has_inst) continue;
    for (std::size_t i = 0; i < impl_->block_voxels; ++i) {
      bool remove = (blk.instance[i] == instance_slot);
      if (!remove && semantic_class_mask != 0u && cfg_.feature_dim > 0 && !blk.features.empty() && blk.feature_weight[i] > 1.0e-6f) {
        const std::size_t D = static_cast<std::size_t>(cfg_.feature_dim);
        int best = 0;
        for (std::size_t d = 1; d < D; ++d) {
          if (blk.features[i * D + d] > blk.features[i * D + static_cast<std::size_t>(best)]) best = static_cast<int>(d);
        }
        if (best < 64 && ((semantic_class_mask >> static_cast<std::uint64_t>(best)) & 1ULL) != 0ULL) {
          remove = true;
        }
      }
      if (remove) {
        blk.sdf_sum[i] = 0.0f;
        blk.weight[i] = 0.0f;
        blk.instance[i] = 0u;
        if (!blk.rgb_sum.empty()) {
          for (int c = 0; c < 4; ++c) blk.rgb_sum[i * 4u + static_cast<std::size_t>(c)] = 0.0f;
        }
        if (!blk.feature_weight.empty()) {
          blk.feature_weight[i] = 0.0f;
          const std::size_t D = static_cast<std::size_t>(cfg_.feature_dim);
          for (std::size_t d = 0; d < D; ++d) blk.features[i * D + d] = 0.0f;
        }
      }
    }
  }
}

bool Mapper3D::compute_esdf(
    std::vector<float>& out_esdf,
    const MapperSemanticFilter* semantic_filter,
    std::string& error_out) const {
  const int nx = cfg_.esdf_grid_shape[0];
  const int ny = cfg_.esdf_grid_shape[1];
  const int nz = cfg_.esdf_grid_shape[2];
  if (nx <= 0 || ny <= 0 || nz <= 0 || nx > 1023 || ny > 1023 || nz > 1023) {
    error_out = "Mapper3D::compute_esdf: esdf_grid_shape must be in [1, 1023]";
    return false;
  }
  const float evs = cfg_.esdf_voxel_size;
  const float half_x = 0.5f * static_cast<float>(nx) * evs;
  const float half_y = 0.5f * static_cast<float>(ny) * evs;
  const float half_z = 0.5f * static_cast<float>(nz) * evs;
  const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
  std::vector<std::uint32_t> occ(total, 0u);
  std::vector<float> occ_tsdf(total, 1.0f);
  const float occ_thresh = cfg_.esdf_occupancy_threshold_voxels * cfg_.voxel_size;

  const std::int32_t bs = cfg_.block_size;
  const float inv_vs = 1.0f / cfg_.voxel_size;
  internal::cpu_thread_pool().parallel_for(nx, 8, [&](int x_begin, int x_end) {
    for (int x = x_begin; x < x_end; ++x) {
      const float wx = cfg_.origin[0] - half_x + (static_cast<float>(x) + 0.5f) * evs;
      const std::int32_t gx = static_cast<std::int32_t>(std::floor((wx - cfg_.origin[0]) * inv_vs));
      const std::int32_t bx = floor_div(gx, bs);
      const std::int32_t lx = floor_mod(gx, bs);
      for (int y = 0; y < ny; ++y) {
        const float wy = cfg_.origin[1] - half_y + (static_cast<float>(y) + 0.5f) * evs;
        const std::int32_t gy = static_cast<std::int32_t>(std::floor((wy - cfg_.origin[1]) * inv_vs));
        const std::int32_t by = floor_div(gy, bs);
        const std::int32_t ly = floor_mod(gy, bs);
        bool has_cached_bz = false;
        std::int32_t cached_bz = 0;
        const TsdfBlock* cached_blk = nullptr;
        const std::size_t flat_xy = (static_cast<std::size_t>(x) * ny + y) * nz;
        for (int z = 0; z < nz; ++z) {
          const float wz = cfg_.origin[2] - half_z + (static_cast<float>(z) + 0.5f) * evs;
          const std::int32_t gz = static_cast<std::int32_t>(std::floor((wz - cfg_.origin[2]) * inv_vs));
          const std::int32_t bz = floor_div(gz, bs);
          if (!has_cached_bz || bz != cached_bz) {
            cached_bz = bz;
            has_cached_bz = true;
            auto it = impl_->blocks.find(BlockKey{bx, by, bz});
            cached_blk = (it != impl_->blocks.end()) ? &it->second : nullptr;
          }
          if (cached_blk == nullptr) continue;
          const std::size_t li = impl_->local_idx(lx, ly, floor_mod(gz, bs), bs);
          const float w = cached_blk->weight[li];
          const float st = cached_blk->static_sdf[li];
          const bool has_dyn = (w >= cfg_.minimum_tsdf_weight) &&
                               impl_->voxel_passes_filter(*cached_blk, li, cfg_, semantic_filter);
          const bool has_stat = std::isfinite(st);
          if (!has_dyn && !has_stat) continue;
          const float sdf = (has_dyn && has_stat) ? std::min(cached_blk->sdf_sum[li] / w, st)
                            : (has_dyn ? (cached_blk->sdf_sum[li] / w) : st);
          if (sdf <= occ_thresh) {
            const std::size_t flat = flat_xy + static_cast<std::size_t>(z);
            occ[flat] = 1u;
            occ_tsdf[flat] = sdf;
          }
        }
      }
    }
  });

  std::vector<std::int32_t> nearest;
  if (backend_ != nullptr) {
    if (!backend_->compute_pba3d(occ, nx, ny, nz, evs, nearest, out_esdf, error_out)) {
      return false;
    }
  } else {
    cpu_pba3d_fallback(occ, nx, ny, nz, evs, nearest, out_esdf);
  }
  for (std::size_t i = 0; i < total; ++i) {
    if (occ[i] != 0u) {
      out_esdf[i] = std::min(occ_tsdf[i], 0.0f);
    } else if (!std::isfinite(out_esdf[i])) {
      out_esdf[i] = cfg_.esdf_default_distance;
    }
  }
  return true;
}

ObstacleHandle Mapper3D::export_esdf_to_scene(
    SceneRuntime& scene,
    const MapperSemanticFilter* semantic_filter,
    std::uint32_t layer_mask,
    std::string& error_out) const {
  std::vector<float> esdf;
  if (!compute_esdf(esdf, semantic_filter, error_out)) {
    return ObstacleHandle{};
  }
  return scene.add_voxel_grid(
      cfg_.origin, {1.0f, 0.0f, 0.0f, 0.0f},
      cfg_.esdf_grid_shape[0], cfg_.esdf_grid_shape[1], cfg_.esdf_grid_shape[2],
      cfg_.esdf_voxel_size, esdf, layer_mask);
}

bool Mapper3D::sample_tsdf(const std::array<float, 3>& world_pt, float& sdf_out, float& weight_out) const noexcept {
  const float fx = (world_pt[0] - cfg_.origin[0]) / cfg_.voxel_size - 0.5f;
  const float fy = (world_pt[1] - cfg_.origin[1]) / cfg_.voxel_size - 0.5f;
  const float fz = (world_pt[2] - cfg_.origin[2]) / cfg_.voxel_size - 0.5f;
  const std::int32_t x0 = static_cast<std::int32_t>(std::floor(fx));
  const std::int32_t y0 = static_cast<std::int32_t>(std::floor(fy));
  const std::int32_t z0 = static_cast<std::int32_t>(std::floor(fz));
  const float tx = fx - static_cast<float>(x0);
  const float ty = fy - static_cast<float>(y0);
  const float tz = fz - static_cast<float>(z0);

  float sdf_acc = 0.0f, w_acc = 0.0f, tw_acc = 0.0f;
  for (int dx = 0; dx <= 1; ++dx) {
    const float wx = dx ? tx : (1.0f - tx);
    for (int dy = 0; dy <= 1; ++dy) {
      const float wy = dy ? ty : (1.0f - ty);
      for (int dz = 0; dz <= 1; ++dz) {
        const float wz = dz ? tz : (1.0f - tz);
        float s = 0.0f, w = 0.0f;
        if (impl_->query_voxel_sdf(x0 + dx, y0 + dy, z0 + dz, cfg_, nullptr, s, w)) {
          const float tw = wx * wy * wz;
          sdf_acc += tw * s;
          w_acc += tw * w;
          tw_acc += tw;
        }
      }
    }
  }
  if (tw_acc <= 1.0e-6f) return false;
  sdf_out = sdf_acc / tw_acc;
  weight_out = w_acc / tw_acc;
  return true;
}

bool Mapper3D::render_depth(
    std::int32_t height,
    std::int32_t width,
    const std::array<float, 4>& intrinsics_fxfycxcy,
    const std::array<float, 3>& cam_pos,
    const std::array<float, 4>& cam_quat_wxyz,
    RaycastRenderOutput& out,
    std::string& error_out) const {
  if (height <= 0 || width <= 0 || !(intrinsics_fxfycxcy[0] > 0.0f) || !(intrinsics_fxfycxcy[1] > 0.0f)) {
    error_out = "Mapper3D::render_depth: invalid image/intrinsics";
    return false;
  }
  const std::size_t hw = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  out.hit_points.assign(hw * 3u, 0.0f);
  out.hit_normals.assign(hw * 3u, 0.0f);
  out.hit_depths.assign(hw, 0.0f);
  out.valid.assign(hw, 0u);

  const float fx = intrinsics_fxfycxcy[0], fy = intrinsics_fxfycxcy[1];
  const float cx = intrinsics_fxfycxcy[2], cy = intrinsics_fxfycxcy[3];
  const auto q = normalize_quat_wxyz(cam_quat_wxyz);
  const Vec3 cpos{cam_pos[0], cam_pos[1], cam_pos[2]};
  const float step_min = std::max(cfg_.raycast_min_step_voxels * cfg_.voxel_size, 1.0e-6f);
  const float eps = cfg_.voxel_size;

  for (std::int32_t py = 0; py < height; ++py) {
    for (std::int32_t px = 0; px < width; ++px) {
      const Vec3 rc{(static_cast<float>(px) - cx) / fx, (static_cast<float>(py) - cy) / fy, 1.0f};
      const float rlen = length(rc);
      const Vec3 dir_w = quat_rotate(q, rc * (1.0f / rlen));
      float t = cfg_.depth_minimum_distance * rlen;
      const float t_max = cfg_.depth_maximum_distance * rlen;
      float prev_sdf = 1.0f;
      float prev_t = t;
      bool has_prev = false;
      bool hit = false;
      float hit_t = 0.0f;

      while (t <= t_max) {
        const Vec3 p = cpos + dir_w * t;
        float s = 0.0f, w = 0.0f;
        if (sample_tsdf({p.x, p.y, p.z}, s, w) && w >= cfg_.minimum_tsdf_weight) {
          if (has_prev && prev_sdf > 0.0f && s <= 0.0f) {
            const float denom = prev_sdf - s;
            hit_t = (denom > 1.0e-8f) ? (prev_t + (t - prev_t) * (prev_sdf / denom)) : t;
            hit = true;
            break;
          }
          prev_sdf = s;
          prev_t = t;
          has_prev = true;
          t += std::max(s * cfg_.raycast_step_scale, step_min);
        } else {
          has_prev = false;
          t += cfg_.truncation_distance;
        }
      }

      if (hit) {
        const std::size_t idx = static_cast<std::size_t>(py * width + px);
        const Vec3 hp = cpos + dir_w * hit_t;
        out.hit_points[idx * 3u + 0u] = hp.x;
        out.hit_points[idx * 3u + 1u] = hp.y;
        out.hit_points[idx * 3u + 2u] = hp.z;
        out.hit_depths[idx] = hit_t / rlen;
        out.valid[idx] = 1u;

        // Central-difference TSDF gradient for surface normal
        float sxp = 0, sxm = 0, syp = 0, sym = 0, szp = 0, szm = 0, wtmp = 0;
        const bool ok_x = sample_tsdf({hp.x + eps, hp.y, hp.z}, sxp, wtmp) && sample_tsdf({hp.x - eps, hp.y, hp.z}, sxm, wtmp);
        const bool ok_y = sample_tsdf({hp.x, hp.y + eps, hp.z}, syp, wtmp) && sample_tsdf({hp.x, hp.y - eps, hp.z}, sym, wtmp);
        const bool ok_z = sample_tsdf({hp.x, hp.y, hp.z + eps}, szp, wtmp) && sample_tsdf({hp.x, hp.y, hp.z - eps}, szm, wtmp);
        Vec3 n{ok_x ? (sxp - sxm) : 0.0f, ok_y ? (syp - sym) : 0.0f, ok_z ? (szp - szm) : 0.0f};
        const float nl = length(n);
        if (nl > kEps) {
          n = n * (1.0f / nl);
          out.hit_normals[idx * 3u + 0u] = n.x;
          out.hit_normals[idx * 3u + 1u] = n.y;
          out.hit_normals[idx * 3u + 2u] = n.z;
        }
      }
    }
  }
  return true;
}

RaycastPoseRefinerResult Mapper3D::refine_pose(
    const std::vector<float>& depth_hw,
    std::int32_t height,
    std::int32_t width,
    const std::array<float, 4>& intrinsics_fxfycxcy,
    const std::array<float, 3>& init_pos,
    const std::array<float, 4>& init_quat_wxyz,
    const RaycastPoseRefinerConfig& rcfg) const {
  RaycastPoseRefinerResult res;
  res.position = init_pos;
  res.quat_wxyz = normalize_quat_wxyz(init_quat_wxyz);
  res.final_lambda = rcfg.lambda_initial;

  if (height <= 0 || width <= 0 ||
      depth_hw.size() != static_cast<std::size_t>(height) * static_cast<std::size_t>(width)) {
    res.status = PoseRefinerStatus::kTooFewDepthPixels;
    return res;
  }

  const float fx = intrinsics_fxfycxcy[0], fy = intrinsics_fxfycxcy[1];
  const float cx = intrinsics_fxfycxcy[2], cy = intrinsics_fxfycxcy[3];
  const int stride = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(height * width) / std::max(1, rcfg.n_points))));
  std::vector<Vec3> cam_pts;
  std::vector<float> ray_t;
  for (int py = 0; py < height; py += stride) {
    for (int px = 0; px < width; px += stride) {
      const float d = depth_hw[static_cast<std::size_t>(py * width + px)];
      if (!std::isfinite(d) || d < rcfg.depth_minimum_distance || d > rcfg.depth_maximum_distance) continue;
      const Vec3 pc{(static_cast<float>(px) - cx) * d / fx, (static_cast<float>(py) - cy) * d / fy, d};
      cam_pts.push_back(pc);
      ray_t.push_back(length(pc));
    }
  }
  if (static_cast<int>(cam_pts.size()) < rcfg.minimum_valid_depth_pixels) {
    res.status = PoseRefinerStatus::kTooFewDepthPixels;
    return res;
  }

  const float eps = cfg_.voxel_size;
  auto evaluate = [&](const std::array<float, 3>& pos_a, const std::array<float, 4>& q_a,
                      double JtJ[6][6], double Jtr[6], float& sum_sq, int& valid_cnt) {
    for (int r = 0; r < 6; ++r) {
      Jtr[r] = 0.0;
      for (int c = 0; c < 6; ++c) JtJ[r][c] = 0.0;
    }
    sum_sq = 0.0f;
    valid_cnt = 0;
    const Vec3 t_v{pos_a[0], pos_a[1], pos_a[2]};
    for (std::size_t i = 0; i < cam_pts.size(); ++i) {
      const Vec3 pw = t_v + quat_rotate(q_a, cam_pts[i]);
      float sdf = 0.0f, w = 0.0f;
      if (!sample_tsdf({pw.x, pw.y, pw.z}, sdf, w) || w < rcfg.minimum_tsdf_weight) continue;
      if (std::fabs(sdf) > rcfg.distance_threshold) continue;

      float sxp = 0, sxm = 0, syp = 0, sym = 0, szp = 0, szm = 0, wt = 0;
      if (!sample_tsdf({pw.x + eps, pw.y, pw.z}, sxp, wt) || !sample_tsdf({pw.x - eps, pw.y, pw.z}, sxm, wt) ||
          !sample_tsdf({pw.x, pw.y + eps, pw.z}, syp, wt) || !sample_tsdf({pw.x, pw.y - eps, pw.z}, sym, wt) ||
          !sample_tsdf({pw.x, pw.y, pw.z + eps}, szp, wt) || !sample_tsdf({pw.x, pw.y, pw.z - eps}, szm, wt)) {
        continue;
      }
      const float inv2e = 0.5f / eps;
      const Vec3 g{(sxp - sxm) * inv2e, (syp - sym) * inv2e, (szp - szm) * inv2e};
      const float huber_delta = std::max(0.0f, rcfg.huber_base) * ray_t[i] * ray_t[i];
      const float abs_r = std::fabs(sdf);
      const float h_scale = (abs_r > huber_delta && abs_r > 1.0e-8f) ? std::sqrt(huber_delta / abs_r) : 1.0f;
      const double rw = static_cast<double>(sdf * h_scale);
      // Matches wp_raycast_pose_refine.py:212-231: J = [g, p x g] * h_scale (left SE(3) perturbation)
      const Vec3 p_rel = pw - t_v;
      const Vec3 px_g = cross(p_rel, g);
      const double J[6] = {
          static_cast<double>(g.x * h_scale), static_cast<double>(g.y * h_scale), static_cast<double>(g.z * h_scale),
          static_cast<double>(px_g.x * h_scale), static_cast<double>(px_g.y * h_scale), static_cast<double>(px_g.z * h_scale),
      };
      for (int r = 0; r < 6; ++r) {
        Jtr[r] += J[r] * rw;
        for (int c = 0; c < 6; ++c) JtJ[r][c] += J[r] * J[c];
      }
      sum_sq += static_cast<float>(rw * rw);
      ++valid_cnt;
    }
  };

  double JtJ[6][6], Jtr[6];
  float cur_err = 0.0f;
  int cur_valid = 0;
  evaluate(res.position, res.quat_wxyz, JtJ, Jtr, cur_err, cur_valid);
  const int min_corr = std::max(6, static_cast<int>(rcfg.min_valid_ratio * static_cast<float>(cam_pts.size())));
  if (cur_valid < min_corr) {
    res.valid_count = cur_valid;
    res.status = PoseRefinerStatus::kTooFewCorrespondences;
    return res;
  }

  float lambda = rcfg.lambda_initial;
  for (int iter = 0; iter < rcfg.max_iterations; ++iter) {
    res.iterations = iter + 1;
    double A[6][6], rhs[6], dx[6];
    for (int r = 0; r < 6; ++r) {
      rhs[r] = -Jtr[r];
      for (int c = 0; c < 6; ++c) A[r][c] = JtJ[r][c];
      A[r][r] += static_cast<double>(lambda) * std::max(JtJ[r][r], 1.0e-6);
    }
    if (!solve_6x6(A, rhs, dx)) {
      lambda = std::min(lambda * rcfg.lambda_factor, rcfg.lambda_max);
      if (lambda >= rcfg.lambda_max) {
        res.status = PoseRefinerStatus::kLinearSolveFailed;
        break;
      }
      continue;
    }

    const std::array<float, 3> cand_pos{
        res.position[0] + static_cast<float>(dx[0]),
        res.position[1] + static_cast<float>(dx[1]),
        res.position[2] + static_cast<float>(dx[2]),
    };
    const auto dq = exp_so3({static_cast<float>(dx[3]), static_cast<float>(dx[4]), static_cast<float>(dx[5])});
    const auto cand_q = normalize_quat_wxyz(quat_mul(dq, res.quat_wxyz));

    double cand_JtJ[6][6], cand_Jtr[6];
    float cand_err = 0.0f;
    int cand_valid = 0;
    evaluate(cand_pos, cand_q, cand_JtJ, cand_Jtr, cand_err, cand_valid);

    double pred_red = 0.0;
    for (int r = 0; r < 6; ++r) {
      pred_red += dx[r] * (static_cast<double>(lambda) * std::max(JtJ[r][r], 1.0e-6) * dx[r] - Jtr[r]);
    }
    const double rho = (pred_red > 1.0e-12) ? (static_cast<double>(cur_err - cand_err) / pred_red) : -1.0;

    if (cand_valid >= min_corr && cand_err < cur_err && rho >= static_cast<double>(rcfg.rho_min)) {
      res.position = cand_pos;
      res.quat_wxyz = cand_q;
      cur_err = cand_err;
      cur_valid = cand_valid;
      std::memcpy(JtJ, cand_JtJ, sizeof(JtJ));
      std::memcpy(Jtr, cand_Jtr, sizeof(Jtr));
      lambda = std::max(lambda / rcfg.lambda_factor, rcfg.lambda_min);
      ++res.accepted_steps;
      double step_norm = 0.0;
      for (int r = 0; r < 6; ++r) step_norm += dx[r] * dx[r];
      if (std::isfinite(rcfg.step_tolerance) && rcfg.step_tolerance > 0.0 &&
          std::sqrt(step_norm) < rcfg.step_tolerance) {
        break;
      }
    } else {
      lambda = std::min(lambda * rcfg.lambda_factor, rcfg.lambda_max);
      if (lambda >= rcfg.lambda_max) break;
    }
  }

  res.final_error = (cur_valid > 0) ? std::sqrt(cur_err / static_cast<float>(cur_valid)) : 0.0f;
  res.final_lambda = lambda;
  res.valid_count = cur_valid;
  res.status = PoseRefinerStatus::kSuccess;
  return res;
}

bool Mapper3D::extract_mesh(
    ExtractedMesh& out,
    const MapperSemanticFilter* semantic_filter,
    std::string& error_out) const {
  (void)error_out;
  out.vertices.clear();
  out.triangles.clear();
  out.normals.clear();
  out.colors.clear();

  // Exact 6-tetrahedra Marching Tetrahedra decomposition per voxel cube (watertight, zero face ambiguity).
  static constexpr int kCornerOff[8][3] = {
      {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
      {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
  };
  static constexpr int kTets[6][4] = {
      {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
      {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6},
  };

  const float vs = cfg_.voxel_size;
  const std::int32_t bs = cfg_.block_size;

  auto interp = [](const Vec3& p0, const Vec3& p1, float s0, float s1) noexcept -> Vec3 {
    const float denom = s0 - s1;
    const float t = (std::fabs(denom) > 1.0e-8f) ? std::clamp(s0 / denom, 0.0f, 1.0f) : 0.5f;
    return p0 + (p1 - p0) * t;
  };

  auto emit_tri = [&](const Vec3& a, const Vec3& b, const Vec3& c, const std::array<std::uint8_t, 3>& rgb) {
    const Vec3 cr = cross(b - a, c - a);
    const float l = length(cr);
    if (l <= 1.0e-10f) return;
    const Vec3 n = cr * (1.0f / l);
    const std::int32_t base = static_cast<std::int32_t>(out.vertices.size() / 3u);
    for (const Vec3& v : {a, b, c}) {
      out.vertices.push_back(v.x); out.vertices.push_back(v.y); out.vertices.push_back(v.z);
      out.normals.push_back(n.x); out.normals.push_back(n.y); out.normals.push_back(n.z);
      out.colors.push_back(rgb[0]); out.colors.push_back(rgb[1]); out.colors.push_back(rgb[2]);
    }
    out.triangles.push_back(base);
    out.triangles.push_back(base + 1);
    out.triangles.push_back(base + 2);
  };

  for (const auto& kv : impl_->blocks) {
    const BlockKey& bk = kv.first;
    const std::int32_t bx0 = bk.bx * bs, by0 = bk.by * bs, bz0 = bk.bz * bs;
    for (std::int32_t lx = 0; lx < bs; ++lx) {
      for (std::int32_t ly = 0; ly < bs; ++ly) {
        for (std::int32_t lz = 0; lz < bs; ++lz) {
          const std::int32_t gx = bx0 + lx, gy = by0 + ly, gz = bz0 + lz;
          float cs[8];
          Vec3 cp[8];
          std::array<std::uint8_t, 3> rgb{180u, 180u, 180u};
          bool all_ok = true;
          int neg = 0, pos = 0;
          for (int k = 0; k < 8; ++k) {
            const std::int32_t cx = gx + kCornerOff[k][0];
            const std::int32_t cy = gy + kCornerOff[k][1];
            const std::int32_t cz = gz + kCornerOff[k][2];
            float w = 0.0f;
            if (!impl_->query_voxel_sdf(cx, cy, cz, cfg_, semantic_filter, cs[k], w, (k == 0) ? &rgb : nullptr)) {
              all_ok = false;
              break;
            }
            if (cs[k] <= 0.0f) ++neg; else ++pos;
            cp[k] = {
                cfg_.origin[0] + (static_cast<float>(cx) + 0.5f) * vs,
                cfg_.origin[1] + (static_cast<float>(cy) + 0.5f) * vs,
                cfg_.origin[2] + (static_cast<float>(cz) + 0.5f) * vs,
            };
          }
          if (!all_ok || neg == 0 || pos == 0) continue;

          for (int ti = 0; ti < 6; ++ti) {
            int in_idx[4], out_idx[4];
            int ni = 0, no = 0;
            for (int j = 0; j < 4; ++j) {
              const int c = kTets[ti][j];
              if (cs[c] <= 0.0f) in_idx[ni++] = c; else out_idx[no++] = c;
            }
            if (ni == 0 || no == 0) continue;
            if (ni == 1) {
              const int a = in_idx[0];
              emit_tri(interp(cp[a], cp[out_idx[0]], cs[a], cs[out_idx[0]]),
                       interp(cp[a], cp[out_idx[1]], cs[a], cs[out_idx[1]]),
                       interp(cp[a], cp[out_idx[2]], cs[a], cs[out_idx[2]]), rgb);
            } else if (ni == 3) {
              const int a = out_idx[0];
              emit_tri(interp(cp[a], cp[in_idx[0]], cs[a], cs[in_idx[0]]),
                       interp(cp[a], cp[in_idx[2]], cs[a], cs[in_idx[2]]),
                       interp(cp[a], cp[in_idx[1]], cs[a], cs[in_idx[1]]), rgb);
            } else {
              // ni == 2, no == 2 -> quad split into 2 triangles
              const Vec3 p00 = interp(cp[in_idx[0]], cp[out_idx[0]], cs[in_idx[0]], cs[out_idx[0]]);
              const Vec3 p01 = interp(cp[in_idx[0]], cp[out_idx[1]], cs[in_idx[0]], cs[out_idx[1]]);
              const Vec3 p10 = interp(cp[in_idx[1]], cp[out_idx[0]], cs[in_idx[1]], cs[out_idx[0]]);
              const Vec3 p11 = interp(cp[in_idx[1]], cp[out_idx[1]], cs[in_idx[1]], cs[out_idx[1]]);
              emit_tri(p00, p01, p11, rgb);
              emit_tri(p00, p11, p10, rgb);
            }
          }
        }
      }
    }
  }
  return true;
}

bool Mapper3D::save_checkpoint(const std::string& path, std::string& error_out) const {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    error_out = "Mapper3D::save_checkpoint: failed to open " + path;
    return false;
  }
  auto write_pod = [&](const auto& v) {
    ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  write_pod(kCheckpointMagic);
  write_pod(kCheckpointVersion);
  write_pod(cfg_.voxel_size);
  write_pod(cfg_.truncation_distance);
  write_pod(cfg_.block_size);
  write_pod(cfg_.origin);
  write_pod(cfg_.esdf_grid_shape);
  write_pod(cfg_.feature_dim);
  const std::uint8_t flags = (cfg_.enable_rgb ? 1u : 0u) | (cfg_.enable_instances ? 2u : 0u);
  write_pod(flags);
  const std::uint64_t num_blocks = impl_->blocks.size();
  write_pod(num_blocks);

  for (const auto& kv : impl_->blocks) {
    write_pod(kv.first.bx);
    write_pod(kv.first.by);
    write_pod(kv.first.bz);
    const TsdfBlock& blk = kv.second;
    ofs.write(reinterpret_cast<const char*>(blk.sdf_sum.data()), static_cast<std::streamsize>(blk.sdf_sum.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(blk.weight.data()), static_cast<std::streamsize>(blk.weight.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(blk.static_sdf.data()), static_cast<std::streamsize>(blk.static_sdf.size() * sizeof(float)));
    if (cfg_.enable_rgb) {
      ofs.write(reinterpret_cast<const char*>(blk.rgb_sum.data()), static_cast<std::streamsize>(blk.rgb_sum.size() * sizeof(float)));
    }
    if (cfg_.feature_dim > 0) {
      ofs.write(reinterpret_cast<const char*>(blk.features.data()), static_cast<std::streamsize>(blk.features.size() * sizeof(float)));
      ofs.write(reinterpret_cast<const char*>(blk.feature_weight.data()), static_cast<std::streamsize>(blk.feature_weight.size() * sizeof(float)));
    }
    if (cfg_.enable_instances) {
      ofs.write(reinterpret_cast<const char*>(blk.instance.data()), static_cast<std::streamsize>(blk.instance.size() * sizeof(std::uint16_t)));
    }
  }
  if (!ofs.good()) {
    error_out = "Mapper3D::save_checkpoint: write error";
    return false;
  }
  return true;
}

bool Mapper3D::load_checkpoint(const std::string& path, float import_weight, std::string& error_out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    error_out = "Mapper3D::load_checkpoint: failed to open " + path;
    return false;
  }
  auto read_pod = [&](auto& v) -> bool {
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&v), sizeof(v)));
  };
  std::uint32_t magic = 0u, ver = 0u;
  float vs = 0.0f, trunc = 0.0f;
  std::int32_t bs = 0, fdim = 0;
  std::array<float, 3> orig{};
  std::array<std::int32_t, 3> esdf_shape{};
  std::uint8_t flags = 0u;
  std::uint64_t num_blocks = 0u;

  if (!read_pod(magic) || !read_pod(ver) || magic != kCheckpointMagic || ver != kCheckpointVersion) {
    error_out = "Mapper3D::load_checkpoint: invalid magic or version";
    return false;
  }
  if (!read_pod(vs) || !read_pod(trunc) || !read_pod(bs) || !read_pod(orig) ||
      !read_pod(esdf_shape) || !read_pod(fdim) || !read_pod(flags) || !read_pod(num_blocks)) {
    error_out = "Mapper3D::load_checkpoint: truncated header";
    return false;
  }
  // Matches checkpoint_blocks.py:326,599 tolerances
  if (std::fabs(vs - cfg_.voxel_size) > 1.0e-6f ||
      std::fabs(trunc - cfg_.truncation_distance) > 1.0e-6f ||
      bs != cfg_.block_size || fdim != cfg_.feature_dim ||
      std::fabs(orig[0] - cfg_.origin[0]) > 1.0e-5f ||
      std::fabs(orig[1] - cfg_.origin[1]) > 1.0e-5f ||
      std::fabs(orig[2] - cfg_.origin[2]) > 1.0e-5f) {
    error_out = "Mapper3D::load_checkpoint: checkpoint metadata incompatible with Mapper3DConfig";
    return false;
  }

  if (num_blocks > cfg_.max_checkpoint_blocks) {
    error_out = "Mapper3D::load_checkpoint: num_blocks exceeds maximum allowed bound";
    return false;
  }
  const bool has_rgb = (flags & 1u) != 0u;
  const bool has_inst = (flags & 2u) != 0u;
  std::unordered_map<BlockKey, TsdfBlock, BlockKeyHash> loaded;
  loaded.reserve(static_cast<std::size_t>(num_blocks));

  for (std::uint64_t i = 0; i < num_blocks; ++i) {
    BlockKey bk{};
    if (!read_pod(bk.bx) || !read_pod(bk.by) || !read_pod(bk.bz)) {
      error_out = "Mapper3D::load_checkpoint: truncated block key";
      return false;
    }
    TsdfBlock blk;
    blk.init(impl_->block_voxels, cfg_.enable_rgb, cfg_.feature_dim, cfg_.enable_instances);
    if (!ifs.read(reinterpret_cast<char*>(blk.sdf_sum.data()), static_cast<std::streamsize>(blk.sdf_sum.size() * sizeof(float))) ||
        !ifs.read(reinterpret_cast<char*>(blk.weight.data()), static_cast<std::streamsize>(blk.weight.size() * sizeof(float))) ||
        !ifs.read(reinterpret_cast<char*>(blk.static_sdf.data()), static_cast<std::streamsize>(blk.static_sdf.size() * sizeof(float)))) {
      error_out = "Mapper3D::load_checkpoint: truncated TSDF block data";
      return false;
    }
    if (has_rgb) {
      std::vector<float> tmp_rgb(impl_->block_voxels * 4u);
      if (!ifs.read(reinterpret_cast<char*>(tmp_rgb.data()), static_cast<std::streamsize>(tmp_rgb.size() * sizeof(float)))) {
        error_out = "Mapper3D::load_checkpoint: truncated RGB data";
        return false;
      }
      if (cfg_.enable_rgb) blk.rgb_sum = std::move(tmp_rgb);
    }
    if (fdim > 0) {
      if (!ifs.read(reinterpret_cast<char*>(blk.features.data()), static_cast<std::streamsize>(blk.features.size() * sizeof(float))) ||
          !ifs.read(reinterpret_cast<char*>(blk.feature_weight.data()), static_cast<std::streamsize>(blk.feature_weight.size() * sizeof(float)))) {
        error_out = "Mapper3D::load_checkpoint: truncated feature data";
        return false;
      }
    }
    if (has_inst) {
      std::vector<std::uint16_t> tmp_inst(impl_->block_voxels);
      if (!ifs.read(reinterpret_cast<char*>(tmp_inst.data()), static_cast<std::streamsize>(tmp_inst.size() * sizeof(std::uint16_t)))) {
        error_out = "Mapper3D::load_checkpoint: truncated instance data";
        return false;
      }
      if (cfg_.enable_instances) blk.instance = std::move(tmp_inst);
    }

    if (import_weight > 0.0f) {
      for (std::size_t v = 0; v < impl_->block_voxels; ++v) {
        if (blk.weight[v] > 0.0f) {
          const float mean = blk.sdf_sum[v] / blk.weight[v];
          blk.sdf_sum[v] = mean * import_weight;
          blk.weight[v] = import_weight;
        }
      }
    }
    loaded.emplace(bk, std::move(blk));
  }

  impl_->blocks = std::move(loaded);
  return true;
}

}  // namespace vkrobo
