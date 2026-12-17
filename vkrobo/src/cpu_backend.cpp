// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/compute_backend.h"
#include "vkrobo/target_limits.h"
#include "internal/thread_pool.h"

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace vkrobo {
namespace {

using internal::CpuThreadPool;
using internal::cpu_thread_pool;

constexpr float kSdfEps = 1.0e-6f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct Vec4 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;
};

inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
  return Vec3{
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline Vec3 rotate_quat_wxyz(float qw, float qx, float qy, float qz, const Vec3& v) noexcept {
  const float tx = 2.0f * (qy * v.z - qz * v.y);
  const float ty = 2.0f * (qz * v.x - qx * v.z);
  const float tz = 2.0f * (qx * v.y - qy * v.x);
  return Vec3{
      v.x + qw * tx + (qy * tz - qz * ty),
      v.y + qw * ty + (qz * tx - qx * tz),
      v.z + qw * tz + (qx * ty - qy * tx),
  };
}

// Matches quaternion_util.cuh:51-58, 115-163 & pose_util.cuh:205-226 (returns wxyz with w >= 0).
inline std::array<float, 4> rot_matrix_to_quat_wxyz(const float* m) noexcept {
  const float t0 = m[0], t1 = m[1], t2 = m[2];
  const float t3 = m[4], t4 = m[5], t5 = m[6];
  const float t6 = m[8], t7 = m[9], t8 = m[10];

  float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
  if (t8 < 0.0f) {
    if (t0 > t4) {
      const float n = 1.0f + t0 - t4 - t8;
      const float s = 0.5f / std::sqrt(n);
      qx = n * s;
      qy = (t1 + t3) * s;
      qz = (t6 + t2) * s;
      qw = -(t5 - t7) * s;
    } else {
      const float n = 1.0f - t0 + t4 - t8;
      const float s = 0.5f / std::sqrt(n);
      qx = (t1 + t3) * s;
      qy = n * s;
      qz = (t5 + t7) * s;
      qw = -(t6 - t2) * s;
    }
  } else {
    if (t0 < -t4) {
      const float n = 1.0f - t0 - t4 + t8;
      const float s = 0.5f / std::sqrt(n);
      qx = (t6 + t2) * s;
      qy = (t5 + t7) * s;
      qz = n * s;
      qw = -(t1 - t3) * s;
    } else {
      const float n = 1.0f + t0 + t4 + t8;
      const float s = 0.5f / std::sqrt(n);
      qx = (t5 - t7) * s;
      qy = (t6 - t2) * s;
      qz = (t1 - t3) * s;
      qw = -n * s;
    }
  }

  float inv_len = 1.0f / std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (qw < 0.0f) {
    inv_len = -inv_len;
  }
  return {qw * inv_len, qx * inv_len, qy * inv_len, qz * inv_len};
}

// Multiply two row-major 3x4 rigid transforms: out = a * b
inline void mul_3x4(const float* a, const float* b, float* out) noexcept {
  for (int r = 0; r < 3; ++r) {
    const float a0 = a[r * 4 + 0];
    const float a1 = a[r * 4 + 1];
    const float a2 = a[r * 4 + 2];
    const float a3 = a[r * 4 + 3];
    out[r * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8];
    out[r * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
    out[r * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
    out[r * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
  }
}

// Matches wp_collision_common.py:15-41, 97-115. Returns true when penetration > 0.
inline bool apply_collision_activation(
    float sdf,
    const Vec3& neg_grad_sdf_local,
    float radius,
    float eta,
    float& cost_out,
    Vec3& grad_local_out) noexcept {
  const float pen = -sdf + (radius + eta);
  if (pen <= 0.0f) {
    cost_out = 0.0f;
    grad_local_out = Vec3{0.0f, 0.0f, 0.0f};
    return false;
  }
  float grad_scale = 1.0f;
  if (pen > eta) {
    cost_out = pen - 0.5f * eta;
    grad_scale = 1.0f;
  } else {
    cost_out = 0.5f * pen * pen / eta;
    grad_scale = pen / eta;
  }
  grad_local_out = Vec3{
      grad_scale * neg_grad_sdf_local.x,
      grad_scale * neg_grad_sdf_local.y,
      grad_scale * neg_grad_sdf_local.z,
  };
  return true;
}

// Matches data_cuboid.py:668-719
inline Vec4 cuboid_local_sdf(const CuboidObstacle& obs, const Vec3& p) noexcept {
  const float hx = obs.full_x * 0.5f;
  const float hy = obs.full_y * 0.5f;
  const float hz = obs.full_z * 0.5f;
  const float qx = std::fabs(p.x) - hx;
  const float qy = std::fabs(p.y) - hy;
  const float qz = std::fabs(p.z) - hz;
  const float cx = std::max(qx, 0.0f);
  const float cy = std::max(qy, 0.0f);
  const float cz = std::max(qz, 0.0f);
  const float outside_dist = std::sqrt(cx * cx + cy * cy + cz * cz);
  const float sdf = outside_dist + std::min(std::max(qx, std::max(qy, qz)), 0.0f);

  float gx = 0.0f, gy = 0.0f, gz = 0.0f;
  if (outside_dist > kSdfEps) {
    const float inv_od = -1.0f / outside_dist;
    gx = cx * inv_od;
    gy = cy * inv_od;
    gz = cz * inv_od;
    if (p.x < 0.0f) gx = -gx;
    if (p.y < 0.0f) gy = -gy;
    if (p.z < 0.0f) gz = -gz;
  } else {
    const float max_q = std::max(qx, std::max(qy, qz));
    if (std::fabs(qx - max_q) < kSdfEps) {
      gx = (p.x < 0.0f) ? 1.0f : -1.0f;
    } else if (std::fabs(qy - max_q) < kSdfEps) {
      gy = (p.y < 0.0f) ? 1.0f : -1.0f;
    } else {
      gz = (p.z < 0.0f) ? 1.0f : -1.0f;
    }
  }
  return Vec4{sdf, gx, gy, gz};
}

// Matches data_capsule.py:348-379, 426-464
inline Vec4 capsule_local_sdf(const CapsuleObstacle& obs, const Vec3& p) noexcept {
  const Vec3 pa{p.x - obs.base_x, p.y - obs.base_y, p.z - obs.base_z};
  float t = 0.0f;
  if (obs.segment_length > kSdfEps) {
    const float proj = pa.x * obs.axis_x + pa.y * obs.axis_y + pa.z * obs.axis_z;
    t = std::clamp(proj, 0.0f, obs.segment_length);
  }
  const Vec3 delta{
      pa.x - t * obs.axis_x,
      pa.y - t * obs.axis_y,
      pa.z - t * obs.axis_z,
  };
  const float d_len = std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
  const float sdf = d_len - obs.radius;
  if (d_len > kSdfEps) {
    const float inv_d = -1.0f / d_len;
    return Vec4{sdf, delta.x * inv_d, delta.y * inv_d, delta.z * inv_d};
  }
  if (obs.segment_length <= kSdfEps) {
    return Vec4{sdf, -1.0f, 0.0f, 0.0f};
  }
  const Vec3 ref = (std::fabs(obs.axis_x) > std::fabs(obs.axis_y))
                       ? Vec3{0.0f, 1.0f, 0.0f}
                       : Vec3{1.0f, 0.0f, 0.0f};
  const Vec3 n = cross3(Vec3{obs.axis_x, obs.axis_y, obs.axis_z}, ref);
  const float n_len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
  if (n_len <= kSdfEps) {
    return Vec4{sdf, -1.0f, 0.0f, 0.0f};
  }
  const float inv_n = -1.0f / n_len;
  return Vec4{sdf, n.x * inv_n, n.y * inv_n, n.z * inv_n};
}

// Matches data_cylinder.py:354-394
inline Vec4 cylinder_local_sdf(const CylinderObstacle& obs, const Vec3& p) noexcept {
  const float r_dist = std::sqrt(p.x * p.x + p.y * p.y);
  const float dr = r_dist - obs.radius;
  const float da = std::fabs(p.z) - 0.5f * obs.height;
  const float or_val = std::max(dr, 0.0f);
  const float oa_val = std::max(da, 0.0f);
  const float outside_dist = std::sqrt(or_val * or_val + oa_val * oa_val);
  const float sdf = outside_dist + std::min(std::max(dr, da), 0.0f);

  float gx = 0.0f, gy = 0.0f, gz = 0.0f;
  if (outside_dist > kSdfEps) {
    if (or_val > 0.0f && r_dist > kSdfEps) {
      const float scale = -or_val / (outside_dist * r_dist);
      gx = p.x * scale;
      gy = p.y * scale;
    }
    if (oa_val > 0.0f) {
      gz = -oa_val / outside_dist;
      if (p.z < 0.0f) gz = -gz;
    }
  } else {
    if (dr >= da) {
      if (r_dist > kSdfEps) {
        gx = -p.x / r_dist;
        gy = -p.y / r_dist;
      } else {
        gx = -1.0f;
      }
    } else {
      gz = (p.z < 0.0f) ? 1.0f : -1.0f;
    }
  }
  return Vec4{sdf, gx, gy, gz};
}

// Matches data_voxel.py:801-1154, 1322-1339
inline Vec4 voxel_local_sdf(
    const VoxelGridHeader& hdr,
    const std::vector<float>& esdf_data,
    const Vec3& p) noexcept {
  const int nx = hdr.nx;
  const int ny = hdr.ny;
  const int nz = hdr.nz;
  const float vs = hdr.voxel_size;
  const std::uint32_t base = hdr.data_offset;

  auto sample = [&](int x, int y, int z) noexcept -> float {
    return esdf_data[base + static_cast<std::uint32_t>((x * ny + y) * nz + z)];
  };

  if (vs <= 0.0f || nx <= 0 || ny <= 0 || nz <= 0) {
    return Vec4{hdr.max_dist, 0.0f, 0.0f, 0.0f};
  }
  if (nx < 2 || ny < 2 || nz < 2) {
    const int ix = static_cast<int>(std::floor((p.x + 0.5f * static_cast<float>(nx) * vs) / vs));
    const int iy = static_cast<int>(std::floor((p.y + 0.5f * static_cast<float>(ny) * vs) / vs));
    const int iz = static_cast<int>(std::floor((p.z + 0.5f * static_cast<float>(nz) * vs) / vs));
    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) {
      return Vec4{hdr.max_dist, 0.0f, 0.0f, 0.0f};
    }
    const float sdf = sample(ix, iy, iz);
    if (sdf >= hdr.max_dist) {
      return Vec4{hdr.max_dist, 0.0f, 0.0f, 0.0f};
    }
    return Vec4{sdf, 0.0f, 0.0f, 0.0f};
  }

  const float vx = p.x / vs + 0.5f * static_cast<float>(nx) - 0.5f;
  const float vy = p.y / vs + 0.5f * static_cast<float>(ny) - 0.5f;
  const float vz = p.z / vs + 0.5f * static_cast<float>(nz) - 0.5f;

  const int x0 = static_cast<int>(std::floor(vx));
  const int y0 = static_cast<int>(std::floor(vy));
  const int z0 = static_cast<int>(std::floor(vz));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const int z1 = z0 + 1;

  const float fx = vx - static_cast<float>(x0);
  const float fy = vy - static_cast<float>(y0);
  const float fz = vz - static_cast<float>(z0);
  const float fx1 = 1.0f - fx;
  const float fy1 = 1.0f - fy;
  const float fz1 = 1.0f - fz;

  const bool x0_ok = (x0 >= 0 && x0 < nx);
  const bool x1_ok = (x1 >= 0 && x1 < nx);
  const bool y0_ok = (y0 >= 0 && y0 < ny);
  const bool y1_ok = (y1 >= 0 && y1 < ny);
  const bool z0_ok = (z0 >= 0 && z0 < nz);
  const bool z1_ok = (z1 >= 0 && z1 < nz);

  float sdf = hdr.max_dist;
  float gx = 0.0f, gy = 0.0f, gz = 0.0f;
  const float inv_vs = 1.0f / vs;

  if (x0_ok && x1_ok && y0_ok && y1_ok && z0_ok && z1_ok) {
    const float c000 = sample(x0, y0, z0);
    const float c001 = sample(x0, y0, z1);
    const float c010 = sample(x0, y1, z0);
    const float c011 = sample(x0, y1, z1);
    const float c100 = sample(x1, y0, z0);
    const float c101 = sample(x1, y0, z1);
    const float c110 = sample(x1, y1, z0);
    const float c111 = sample(x1, y1, z1);

    const float c00 = c000 * fz1 + c001 * fz;
    const float c01 = c010 * fz1 + c011 * fz;
    const float c10 = c100 * fz1 + c101 * fz;
    const float c11 = c110 * fz1 + c111 * fz;

    const float c0 = c00 * fy1 + c01 * fy;
    const float c1 = c10 * fy1 + c11 * fy;
    sdf = c0 * fx1 + c1 * fx;

    gx = ((c100 - c000) * fy1 * fz1 + (c101 - c001) * fy1 * fz +
          (c110 - c010) * fy * fz1 + (c111 - c011) * fy * fz) * inv_vs;
    gy = ((c010 - c000) * fx1 * fz1 + (c011 - c001) * fx1 * fz +
          (c110 - c100) * fx * fz1 + (c111 - c101) * fx * fz) * inv_vs;
    gz = ((c001 - c000) * fx1 * fy1 + (c011 - c010) * fx1 * fy +
          (c101 - c100) * fx * fy1 + (c111 - c110) * fx * fy) * inv_vs;
  } else {
    float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool v[8] = {
        x0_ok && y0_ok && z0_ok, x0_ok && y0_ok && z1_ok,
        x0_ok && y1_ok && z0_ok, x0_ok && y1_ok && z1_ok,
        x1_ok && y0_ok && z0_ok, x1_ok && y0_ok && z1_ok,
        x1_ok && y1_ok && z0_ok, x1_ok && y1_ok && z1_ok,
    };
    const float w[8] = {
        fx1 * fy1 * fz1, fx1 * fy1 * fz, fx1 * fy * fz1, fx1 * fy * fz,
        fx * fy1 * fz1,  fx * fy1 * fz,  fx * fy * fz1,  fx * fy * fz,
    };
    const int xs[8] = {x0, x0, x0, x0, x1, x1, x1, x1};
    const int ys[8] = {y0, y0, y1, y1, y0, y0, y1, y1};
    const int zs[8] = {z0, z1, z0, z1, z0, z1, z0, z1};

    float w_sum = 0.0f;
    float val_sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
      if (v[i]) {
        c[i] = sample(xs[i], ys[i], zs[i]);
        val_sum += c[i] * w[i];
        w_sum += w[i];
      }
    }
    if (w_sum <= 0.0f) {
      return Vec4{hdr.max_dist, 0.0f, 0.0f, 0.0f};
    }
    sdf = val_sum / w_sum;

    // X gradient over valid (x0, x1) pairs
    float gx_sum = 0.0f, gx_w = 0.0f;
    const float wyz[4] = {fy1 * fz1, fy1 * fz, fy * fz1, fy * fz};
    for (int j = 0; j < 4; ++j) {
      if (v[j] && v[j + 4]) {
        gx_sum += (c[j + 4] - c[j]) * wyz[j];
        gx_w += wyz[j];
      }
    }
    if (gx_w > 0.0f) gx = (gx_sum / gx_w) * inv_vs;

    // Y gradient over valid (y0, y1) pairs: (0,2), (1,3), (4,6), (5,7)
    float gy_sum = 0.0f, gy_w = 0.0f;
    const int y_a[4] = {0, 1, 4, 5};
    const int y_b[4] = {2, 3, 6, 7};
    const float wxz[4] = {fx1 * fz1, fx1 * fz, fx * fz1, fx * fz};
    for (int j = 0; j < 4; ++j) {
      if (v[y_a[j]] && v[y_b[j]]) {
        gy_sum += (c[y_b[j]] - c[y_a[j]]) * wxz[j];
        gy_w += wxz[j];
      }
    }
    if (gy_w > 0.0f) gy = (gy_sum / gy_w) * inv_vs;

    // Z gradient over valid (z0, z1) pairs: (0,1), (2,3), (4,5), (6,7)
    float gz_sum = 0.0f, gz_w = 0.0f;
    const float wxy[4] = {fx1 * fy1, fx1 * fy, fx * fy1, fx * fy};
    for (int j = 0; j < 4; ++j) {
      if (v[2 * j] && v[2 * j + 1]) {
        gz_sum += (c[2 * j + 1] - c[2 * j]) * wxy[j];
        gz_w += wxy[j];
      }
    }
    if (gz_w > 0.0f) gz = (gz_sum / gz_w) * inv_vs;
  }

  if (sdf >= hdr.max_dist) {
    return Vec4{hdr.max_dist, 0.0f, 0.0f, 0.0f};
  }
  const float nx_g = -gx;
  const float ny_g = -gy;
  const float nz_g = -gz;
  const float g_len = std::sqrt(nx_g * nx_g + ny_g * ny_g + nz_g * nz_g);
  if (g_len > kSdfEps) {
    return Vec4{sdf, nx_g / g_len, ny_g / g_len, nz_g / g_len};
  }
  return Vec4{sdf, 0.0f, 0.0f, 0.0f};
}

class CpuBackend final : public ComputeBackend {
 public:
  explicit CpuBackend(const RobotArtifact& artifact) : artifact_(artifact) {
    build_self_collision_link_groups();
  }

  BackendKind kind() const noexcept override { return BackendKind::kCpu; }
  std::string device_name() const override { return "CPU Reference (C++17)"; }

  bool compute_kinematics(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      KinematicsOutput& out,
      std::string& error_out) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const int T = artifact_.num_tool_frames;
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(D) != q_batch.size()) {
      error_out = "Invalid q_batch size for compute_kinematics";
      return false;
    }

    out.tool_positions.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(T) * 3u, 0.0f);
    out.tool_quaternions_wxyz.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(T) * 4u, 0.0f);
    out.tool_jacobians.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(T) * 6u * static_cast<std::size_t>(D), 0.0f);
    out.robot_spheres.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u, 0.0f);
    out.cumul_transforms.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(L) * 12u, 0.0f);

    cpu_thread_pool().parallel_for(batch_size, 2048, [&](int b_begin, int b_end) {
      float local_m[12];
      for (int b = b_begin; b < b_end; ++b) {
      const float* q = q_batch.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
      float* cumul = out.cumul_transforms.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(L) * 12u;

      // Base link l = 0: cumul[0] = fixed_transforms[0]
      for (int k = 0; k < 12; ++k) {
        cumul[static_cast<std::size_t>(k)] = artifact_.fixed_transforms[static_cast<std::size_t>(k)];
      }

      // Topological forward pass l = 1 .. L - 1
      for (int l = 1; l < L; ++l) {
        const float* tf = artifact_.fixed_transforms.data() + static_cast<std::size_t>(l * 12);
        for (int k = 0; k < 12; ++k) {
          local_m[k] = tf[k];
        }
        const int jtype = artifact_.joint_map_type[static_cast<std::size_t>(l)];
        if (jtype != static_cast<int>(JointType::kFixed)) {
          const int jidx = artifact_.joint_map[static_cast<std::size_t>(l)];
          const float scale = artifact_.joint_offset_map[static_cast<std::size_t>(l * 2 + 0)];
          const float bias = artifact_.joint_offset_map[static_cast<std::size_t>(l * 2 + 1)];
          const float q_eff = scale * q[jidx] + bias;

          if (jtype >= static_cast<int>(JointType::kXPrismatic) &&
              jtype <= static_cast<int>(JointType::kZPrismatic)) {
            const int axis = jtype - static_cast<int>(JointType::kXPrismatic);
            local_m[3] += tf[0 + axis] * q_eff;
            local_m[7] += tf[4 + axis] * q_eff;
            local_m[11] += tf[8 + axis] * q_eff;
          } else if (jtype >= static_cast<int>(JointType::kXRevolute) &&
                     jtype <= static_cast<int>(JointType::kZRevolute)) {
            const float s = std::sin(q_eff);
            const float c = std::cos(q_eff);
            if (jtype == static_cast<int>(JointType::kXRevolute)) {
              for (int r = 0; r < 3; ++r) {
                const float c1 = tf[r * 4 + 1];
                const float c2 = tf[r * 4 + 2];
                local_m[r * 4 + 1] = c * c1 + s * c2;
                local_m[r * 4 + 2] = c * c2 - s * c1;
              }
            } else if (jtype == static_cast<int>(JointType::kYRevolute)) {
              for (int r = 0; r < 3; ++r) {
                const float c0 = tf[r * 4 + 0];
                const float c2 = tf[r * 4 + 2];
                local_m[r * 4 + 0] = c * c0 - s * c2;
                local_m[r * 4 + 2] = c * c2 + s * c0;
              }
            } else {  // ZRevolute
              for (int r = 0; r < 3; ++r) {
                const float c0 = tf[r * 4 + 0];
                const float c1 = tf[r * 4 + 1];
                local_m[r * 4 + 0] = c * c0 + s * c1;
                local_m[r * 4 + 1] = c * c1 - s * c0;
              }
            }
          }
        }
        const int parent = artifact_.link_map[static_cast<std::size_t>(l)];
        mul_3x4(
            cumul + static_cast<std::size_t>(parent) * 12u,
            local_m,
            cumul + static_cast<std::size_t>(l) * 12u);
      }

      // Tool poses & Geometric Jacobians
      for (int t = 0; t < T; ++t) {
        const int link_idx = artifact_.tool_frame_map[static_cast<std::size_t>(t)];
        const float* tm = cumul + static_cast<std::size_t>(link_idx) * 12u;
        const Vec3 ee_pos{tm[3], tm[7], tm[11]};

        const std::size_t pos_base = static_cast<std::size_t>((b * T + t) * 3);
        out.tool_positions[pos_base + 0] = ee_pos.x;
        out.tool_positions[pos_base + 1] = ee_pos.y;
        out.tool_positions[pos_base + 2] = ee_pos.z;

        const auto quat = rot_matrix_to_quat_wxyz(tm);
        const std::size_t quat_base = static_cast<std::size_t>((b * T + t) * 4);
        for (int k = 0; k < 4; ++k) {
          out.tool_quaternions_wxyz[quat_base + static_cast<std::size_t>(k)] = quat[static_cast<std::size_t>(k)];
        }

        float* jac = out.tool_jacobians.data() + static_cast<std::size_t>((b * T + t) * 6 * D);
        for (int j = 0; j < D; ++j) {
          const int tj_idx = t * D + j;
          const int start = artifact_.tool_joint_links_offsets[static_cast<std::size_t>(tj_idx)];
          const int end = artifact_.tool_joint_links_offsets[static_cast<std::size_t>(tj_idx + 1)];
          float col[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          for (int k = start; k < end; ++k) {
            const int jl = artifact_.tool_joint_links_data[static_cast<std::size_t>(k)];
            const float* jm = cumul + static_cast<std::size_t>(jl) * 12u;
            const int jtype = artifact_.joint_map_type[static_cast<std::size_t>(jl)];
            const float axis_sign = artifact_.joint_offset_map[static_cast<std::size_t>(jl * 2)];
            const Vec3 jpos{jm[3], jm[7], jm[11]};

            if (jtype >= static_cast<int>(JointType::kXRevolute) &&
                jtype <= static_cast<int>(JointType::kZRevolute)) {
              const int a = jtype - static_cast<int>(JointType::kXRevolute);
              const Vec3 s_axis{jm[0 + a] * axis_sign, jm[4 + a] * axis_sign, jm[8 + a] * axis_sign};
              const Vec3 lin = cross3(s_axis, Vec3{ee_pos.x - jpos.x, ee_pos.y - jpos.y, ee_pos.z - jpos.z});
              col[0] += lin.x;
              col[1] += lin.y;
              col[2] += lin.z;
              col[3] += s_axis.x;
              col[4] += s_axis.y;
              col[5] += s_axis.z;
            } else if (jtype >= static_cast<int>(JointType::kXPrismatic) &&
                       jtype <= static_cast<int>(JointType::kZPrismatic)) {
              const int a = jtype - static_cast<int>(JointType::kXPrismatic);
              col[0] += jm[0 + a] * axis_sign;
              col[1] += jm[4 + a] * axis_sign;
              col[2] += jm[8 + a] * axis_sign;
            }
          }
          for (int r = 0; r < 6; ++r) {
            jac[r * D + j] = col[r];
          }
        }
      }

      // Robot spheres
      for (int s = 0; s < S; ++s) {
        const int link_idx = artifact_.link_sphere_map[static_cast<std::size_t>(s)];
        const float* lm = cumul + static_cast<std::size_t>(link_idx) * 12u;
        const float lx = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 0)];
        const float ly = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 1)];
        const float lz = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 2)];
        const float lr = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 3)];

        const std::size_t out_idx = static_cast<std::size_t>((b * S + s) * 4);
        out.robot_spheres[out_idx + 0] = lm[0] * lx + lm[1] * ly + lm[2] * lz + lm[3];
        out.robot_spheres[out_idx + 1] = lm[4] * lx + lm[5] * ly + lm[6] * lz + lm[7];
        out.robot_spheres[out_idx + 2] = lm[8] * lx + lm[9] * ly + lm[10] * lz + lm[11];
        out.robot_spheres[out_idx + 3] = lr;
      }
      }
    });
    return true;
  }

  // Fast FK pass that computes only cumul_transforms and robot_spheres (skips unused tool pose/Jacobians).
  bool compute_kinematics_spheres_only(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      std::vector<float>& out_cumul,
      std::vector<float>& out_spheres,
      std::string& error_out) {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(D) != q_batch.size()) {
      error_out = "Invalid q_batch size for compute_kinematics_spheres_only";
      return false;
    }
    out_cumul.resize(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(L) * 12u);
    out_spheres.resize(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u);

    cpu_thread_pool().parallel_for(batch_size, 2048, [&](int b_begin, int b_end) {
      float local_m[12];
      for (int b = b_begin; b < b_end; ++b) {
        const float* q = q_batch.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
        float* cumul = out_cumul.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(L) * 12u;
        for (int k = 0; k < 12; ++k) cumul[k] = artifact_.fixed_transforms[static_cast<std::size_t>(k)];
        for (int l = 1; l < L; ++l) {
          const float* tf = artifact_.fixed_transforms.data() + static_cast<std::size_t>(l * 12);
          for (int k = 0; k < 12; ++k) local_m[k] = tf[k];
          const int jtype = artifact_.joint_map_type[static_cast<std::size_t>(l)];
          if (jtype != static_cast<int>(JointType::kFixed)) {
            const int jidx = artifact_.joint_map[static_cast<std::size_t>(l)];
            const float scale = artifact_.joint_offset_map[static_cast<std::size_t>(l * 2 + 0)];
            const float bias = artifact_.joint_offset_map[static_cast<std::size_t>(l * 2 + 1)];
            const float q_eff = scale * q[jidx] + bias;
            if (jtype >= static_cast<int>(JointType::kXPrismatic) &&
                jtype <= static_cast<int>(JointType::kZPrismatic)) {
              const int axis = jtype - static_cast<int>(JointType::kXPrismatic);
              local_m[3] += tf[0 + axis] * q_eff;
              local_m[7] += tf[4 + axis] * q_eff;
              local_m[11] += tf[8 + axis] * q_eff;
            } else if (jtype >= static_cast<int>(JointType::kXRevolute) &&
                       jtype <= static_cast<int>(JointType::kZRevolute)) {
              const float s = std::sin(q_eff);
              const float c = std::cos(q_eff);
              if (jtype == static_cast<int>(JointType::kXRevolute)) {
                for (int r = 0; r < 3; ++r) {
                  const float c1 = tf[r * 4 + 1];
                  const float c2 = tf[r * 4 + 2];
                  local_m[r * 4 + 1] = c * c1 + s * c2;
                  local_m[r * 4 + 2] = c * c2 - s * c1;
                }
              } else if (jtype == static_cast<int>(JointType::kYRevolute)) {
                for (int r = 0; r < 3; ++r) {
                  const float c0 = tf[r * 4 + 0];
                  const float c2 = tf[r * 4 + 2];
                  local_m[r * 4 + 0] = c * c0 - s * c2;
                  local_m[r * 4 + 2] = c * c2 + s * c0;
                }
              } else {  // ZRevolute
                for (int r = 0; r < 3; ++r) {
                  const float c0 = tf[r * 4 + 0];
                  const float c1 = tf[r * 4 + 1];
                  local_m[r * 4 + 0] = c * c0 + s * c1;
                  local_m[r * 4 + 1] = c * c1 - s * c0;
                }
              }
            }
          }
          const int parent = artifact_.link_map[static_cast<std::size_t>(l)];
          mul_3x4(
              cumul + static_cast<std::size_t>(parent) * 12u,
              local_m,
              cumul + static_cast<std::size_t>(l) * 12u);
        }
        for (int s = 0; s < S; ++s) {
          const int link_idx = artifact_.link_sphere_map[static_cast<std::size_t>(s)];
          const float* lm = cumul + static_cast<std::size_t>(link_idx) * 12u;
          const float lx = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 0)];
          const float ly = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 1)];
          const float lz = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 2)];
          const float lr = artifact_.link_spheres[static_cast<std::size_t>(s * 4 + 3)];
          const std::size_t out_idx = static_cast<std::size_t>((b * S + s) * 4);
          out_spheres[out_idx + 0] = lm[0] * lx + lm[1] * ly + lm[2] * lz + lm[3];
          out_spheres[out_idx + 1] = lm[4] * lx + lm[5] * ly + lm[6] * lz + lm[7];
          out_spheres[out_idx + 2] = lm[8] * lx + lm[9] * ly + lm[10] * lz + lm[11];
          out_spheres[out_idx + 3] = lr;
        }
      }
    });
    return true;
  }

  bool compute_kinematics_backward(
      const std::vector<float>& cumul_transforms,
      const std::vector<float>& grad_spheres,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      std::int32_t batch_size,
      KinematicsBackwardOutput& out,
      std::string& error_out) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const int T = artifact_.num_tool_frames;
    const int S = artifact_.num_spheres;
    const int W = artifact_.influence_word_count;
    if (batch_size <= 0 ||
        cumul_transforms.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(L) * 12u ||
        grad_spheres.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u ||
        grad_tool_pos.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(T) * 3u ||
        grad_tool_quat_wxyz.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(T) * 4u) {
      error_out = "Invalid tensor size for compute_kinematics_backward";
      return false;
    }

    out.grad_q.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(D), 0.0f);
    cpu_thread_pool().parallel_for(batch_size, 2048, [&](int b_begin, int b_end) {
      std::vector<Vec3> link_moment(static_cast<std::size_t>(L));
      std::vector<Vec3> link_force(static_cast<std::size_t>(L));
      for (int b = b_begin; b < b_end; ++b) {
      const float* cumul = cumul_transforms.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(L) * 12u;
      std::fill(link_moment.begin(), link_moment.end(), Vec3{0.0f, 0.0f, 0.0f});
      std::fill(link_force.begin(), link_force.end(), Vec3{0.0f, 0.0f, 0.0f});

      // 1. Sphere gradients
      const float* gs = grad_spheres.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(S) * 4u;
      for (int s = 0; s < S; ++s) {
        const Vec3 f{gs[s * 4 + 0], gs[s * 4 + 1], gs[s * 4 + 2]};
        if (f.x == 0.0f && f.y == 0.0f && f.z == 0.0f) continue;
        const int link_idx = artifact_.link_sphere_map[static_cast<std::size_t>(s)];
        const float* lm = cumul + static_cast<std::size_t>(link_idx) * 12u;
        const float lx = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 0u];
        const float ly = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 1u];
        const float lz = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 2u];
        const Vec3 p_world{
            lm[0] * lx + lm[1] * ly + lm[2] * lz + lm[3],
            lm[4] * lx + lm[5] * ly + lm[6] * lz + lm[7],
            lm[8] * lx + lm[9] * ly + lm[10] * lz + lm[11],
        };
        const Vec3 m = cross3(p_world, f);
        link_moment[static_cast<std::size_t>(link_idx)].x += m.x;
        link_moment[static_cast<std::size_t>(link_idx)].y += m.y;
        link_moment[static_cast<std::size_t>(link_idx)].z += m.z;
        link_force[static_cast<std::size_t>(link_idx)].x += f.x;
        link_force[static_cast<std::size_t>(link_idx)].y += f.y;
        link_force[static_cast<std::size_t>(link_idx)].z += f.z;
      }

      // 2. Tool pose gradients
      for (int t = 0; t < T; ++t) {
        const std::size_t p_idx = (static_cast<std::size_t>(b) * static_cast<std::size_t>(T) + static_cast<std::size_t>(t)) * 3u;
        const std::size_t q_idx = (static_cast<std::size_t>(b) * static_cast<std::size_t>(T) + static_cast<std::size_t>(t)) * 4u;
        const Vec3 p_grad{grad_tool_pos[p_idx + 0u], grad_tool_pos[p_idx + 1u], grad_tool_pos[p_idx + 2u]};
        const float dqw = grad_tool_quat_wxyz[q_idx + 0u];
        const float dqx = grad_tool_quat_wxyz[q_idx + 1u];
        const float dqy = grad_tool_quat_wxyz[q_idx + 2u];
        const float dqz = grad_tool_quat_wxyz[q_idx + 3u];
        if (p_grad.x == 0.0f && p_grad.y == 0.0f && p_grad.z == 0.0f &&
            dqw == 0.0f && dqx == 0.0f && dqy == 0.0f && dqz == 0.0f) {
          continue;
        }
        const int link_idx = artifact_.tool_frame_map[static_cast<std::size_t>(t)];
        const float* lm = cumul + static_cast<std::size_t>(link_idx) * 12u;
        const Vec3 p_tool{lm[3], lm[7], lm[11]};
        const auto q = rot_matrix_to_quat_wxyz(lm);
        const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
        const Vec3 orient_grad{
            0.5f * (-qx * dqw + qw * dqx - qz * dqy + qy * dqz),
            0.5f * (-qy * dqw + qz * dqx + qw * dqy - qx * dqz),
            0.5f * (-qz * dqw - qy * dqx + qx * dqy + qw * dqz),
        };
        const Vec3 m = cross3(p_tool, p_grad);
        link_moment[static_cast<std::size_t>(link_idx)].x += m.x + orient_grad.x;
        link_moment[static_cast<std::size_t>(link_idx)].y += m.y + orient_grad.y;
        link_moment[static_cast<std::size_t>(link_idx)].z += m.z + orient_grad.z;
        link_force[static_cast<std::size_t>(link_idx)].x += p_grad.x;
        link_force[static_cast<std::size_t>(link_idx)].y += p_grad.y;
        link_force[static_cast<std::size_t>(link_idx)].z += p_grad.z;
      }

      // 3. Project subtree wrenches onto each DOF
      for (int j = 0; j < D; ++j) {
        float gq = 0.0f;
        const int start = artifact_.joint_links_offsets[static_cast<std::size_t>(j)];
        const int end = artifact_.joint_links_offsets[static_cast<std::size_t>(j + 1)];
        for (int k = start; k < end; ++k) {
          const int jlink = artifact_.joint_links_data[static_cast<std::size_t>(k)];
          Vec3 sub_m{0.0f, 0.0f, 0.0f};
          Vec3 sub_f{0.0f, 0.0f, 0.0f};
          for (int wi = 0; wi < W; ++wi) {
            const std::uint32_t word =
                artifact_.joint_link_influence_words[static_cast<std::size_t>(jlink) * static_cast<std::size_t>(W) + static_cast<std::size_t>(wi)];
            for (int bit = 0; bit < 32; ++bit) {
              const int out_l = wi * 32 + bit;
              if (out_l >= L) break;
              if ((word & (1u << static_cast<std::uint32_t>(bit))) != 0u) {
                sub_m.x += link_moment[static_cast<std::size_t>(out_l)].x;
                sub_m.y += link_moment[static_cast<std::size_t>(out_l)].y;
                sub_m.z += link_moment[static_cast<std::size_t>(out_l)].z;
                sub_f.x += link_force[static_cast<std::size_t>(out_l)].x;
                sub_f.y += link_force[static_cast<std::size_t>(out_l)].y;
                sub_f.z += link_force[static_cast<std::size_t>(out_l)].z;
              }
            }
          }
          const float* jm = cumul + static_cast<std::size_t>(jlink) * 12u;
          const int jtype = artifact_.joint_map_type[static_cast<std::size_t>(jlink)];
          const float axis_scale = artifact_.joint_offset_map[static_cast<std::size_t>(jlink) * 2u];
          if (jtype >= static_cast<int>(JointType::kXRevolute) &&
              jtype <= static_cast<int>(JointType::kZRevolute)) {
            const int a = jtype - static_cast<int>(JointType::kXRevolute);
            const Vec3 axis{jm[0 + a], jm[4 + a], jm[8 + a]};
            const Vec3 j_origin{jm[3], jm[7], jm[11]};
            const Vec3 torque = cross3(j_origin, sub_f);
            const Vec3 net_m{sub_m.x - torque.x, sub_m.y - torque.y, sub_m.z - torque.z};
            gq += axis_scale * (axis.x * net_m.x + axis.y * net_m.y + axis.z * net_m.z);
          } else if (jtype >= static_cast<int>(JointType::kXPrismatic) &&
                     jtype <= static_cast<int>(JointType::kZPrismatic)) {
            const int a = jtype - static_cast<int>(JointType::kXPrismatic);
            const Vec3 axis{jm[0 + a], jm[4 + a], jm[8 + a]};
            gq += axis_scale * (axis.x * sub_f.x + axis.y * sub_f.y + axis.z * sub_f.z);
          }
        }
        out.grad_q[static_cast<std::size_t>(b) * static_cast<std::size_t>(D) + static_cast<std::size_t>(j)] = gq;
      }
      }
    });
    return true;
  }

  // Fast backward pass for collision-only gradients (no tool pose gradients); skips zero-collision states in O(1).
  void compute_kinematics_backward_spheres_only(
      const std::vector<float>& cumul_transforms,
      const std::vector<float>& grad_spheres,
      const std::vector<float>& self_dist,
      const std::vector<float>& world_dist,
      std::int32_t batch_size,
      std::vector<float>& out_grad_q) {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const int S = artifact_.num_spheres;
    const int W = artifact_.influence_word_count;
    out_grad_q.assign(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(D), 0.0f);

    cpu_thread_pool().parallel_for(batch_size, 2048, [&](int b_begin, int b_end) {
      std::vector<Vec3> link_moment(static_cast<std::size_t>(L));
      std::vector<Vec3> link_force(static_cast<std::size_t>(L));
      for (int b = b_begin; b < b_end; ++b) {
        const float sd = (static_cast<std::size_t>(b) < self_dist.size()) ? self_dist[static_cast<std::size_t>(b)] : 0.0f;
        const float wd = (static_cast<std::size_t>(b) < world_dist.size()) ? world_dist[static_cast<std::size_t>(b)] : 0.0f;
        if (sd == 0.0f && wd == 0.0f) continue;

        const float* cumul = cumul_transforms.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(L) * 12u;
        std::fill(link_moment.begin(), link_moment.end(), Vec3{0.0f, 0.0f, 0.0f});
        std::fill(link_force.begin(), link_force.end(), Vec3{0.0f, 0.0f, 0.0f});

        const float* gs = grad_spheres.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(S) * 4u;
        bool any_nonzero = false;
        for (int s = 0; s < S; ++s) {
          const Vec3 f{gs[s * 4 + 0], gs[s * 4 + 1], gs[s * 4 + 2]};
          if (f.x == 0.0f && f.y == 0.0f && f.z == 0.0f) continue;
          any_nonzero = true;
          const int link_idx = artifact_.link_sphere_map[static_cast<std::size_t>(s)];
          const float* lm = cumul + static_cast<std::size_t>(link_idx) * 12u;
          const float lx = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 0u];
          const float ly = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 1u];
          const float lz = artifact_.link_spheres[static_cast<std::size_t>(s) * 4u + 2u];
          const Vec3 p_world{
              lm[0] * lx + lm[1] * ly + lm[2] * lz + lm[3],
              lm[4] * lx + lm[5] * ly + lm[6] * lz + lm[7],
              lm[8] * lx + lm[9] * ly + lm[10] * lz + lm[11],
          };
          const Vec3 m = cross3(p_world, f);
          link_moment[static_cast<std::size_t>(link_idx)].x += m.x;
          link_moment[static_cast<std::size_t>(link_idx)].y += m.y;
          link_moment[static_cast<std::size_t>(link_idx)].z += m.z;
          link_force[static_cast<std::size_t>(link_idx)].x += f.x;
          link_force[static_cast<std::size_t>(link_idx)].y += f.y;
          link_force[static_cast<std::size_t>(link_idx)].z += f.z;
        }
        if (!any_nonzero) continue;

        for (int j = 0; j < D; ++j) {
          float gq = 0.0f;
          const int start = artifact_.joint_links_offsets[static_cast<std::size_t>(j)];
          const int end = artifact_.joint_links_offsets[static_cast<std::size_t>(j + 1)];
          for (int k = start; k < end; ++k) {
            const int jlink = artifact_.joint_links_data[static_cast<std::size_t>(k)];
            Vec3 sub_m{0.0f, 0.0f, 0.0f};
            Vec3 sub_f{0.0f, 0.0f, 0.0f};
            for (int wi = 0; wi < W; ++wi) {
              std::uint32_t word =
                  artifact_.joint_link_influence_words[static_cast<std::size_t>(jlink) * static_cast<std::size_t>(W) + static_cast<std::size_t>(wi)];
              while (word != 0u) {
                const int bit = __builtin_ctz(word);
                word &= (word - 1u);
                const int out_l = wi * 32 + bit;
                if (out_l >= L) break;
                sub_m.x += link_moment[static_cast<std::size_t>(out_l)].x;
                sub_m.y += link_moment[static_cast<std::size_t>(out_l)].y;
                sub_m.z += link_moment[static_cast<std::size_t>(out_l)].z;
                sub_f.x += link_force[static_cast<std::size_t>(out_l)].x;
                sub_f.y += link_force[static_cast<std::size_t>(out_l)].y;
                sub_f.z += link_force[static_cast<std::size_t>(out_l)].z;
              }
            }
            const float* jm = cumul + static_cast<std::size_t>(jlink) * 12u;
            const int jtype = artifact_.joint_map_type[static_cast<std::size_t>(jlink)];
            const float axis_scale = artifact_.joint_offset_map[static_cast<std::size_t>(jlink) * 2u];
            if (jtype >= static_cast<int>(JointType::kXRevolute) &&
                jtype <= static_cast<int>(JointType::kZRevolute)) {
              const int a = jtype - static_cast<int>(JointType::kXRevolute);
              const Vec3 axis{jm[0 + a], jm[4 + a], jm[8 + a]};
              const Vec3 j_origin{jm[3], jm[7], jm[11]};
              const Vec3 torque = cross3(j_origin, sub_f);
              const Vec3 net_m{sub_m.x - torque.x, sub_m.y - torque.y, sub_m.z - torque.z};
              gq += axis_scale * (axis.x * net_m.x + axis.y * net_m.y + axis.z * net_m.z);
            } else if (jtype >= static_cast<int>(JointType::kXPrismatic) &&
                       jtype <= static_cast<int>(JointType::kZPrismatic)) {
              const int a = jtype - static_cast<int>(JointType::kXPrismatic);
              const Vec3 axis{jm[0 + a], jm[4 + a], jm[8 + a]};
              gq += axis_scale * (axis.x * sub_f.x + axis.y * sub_f.y + axis.z * sub_f.z);
            }
          }
          out_grad_q[static_cast<std::size_t>(b) * static_cast<std::size_t>(D) + static_cast<std::size_t>(j)] = gq;
        }
      }
    });
  }

  bool compute_self_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      float weight,
      SelfCollisionMode mode,
      SelfCollisionOutput& out,
      std::string& error_out) override {
    const int S = artifact_.num_spheres;
    const int P = artifact_.num_self_collision_pairs;
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u != robot_spheres.size()) {
      error_out = "Invalid robot_spheres size for compute_self_collision";
      return false;
    }

    out.distances.assign(static_cast<std::size_t>(batch_size), 0.0f);
    out.sphere_gradients.assign(static_cast<std::size_t>(batch_size * S * 4), 0.0f);

    const int L = artifact_.num_links;
    cpu_thread_pool().parallel_for_dynamic(batch_size, 64, 16, [&](int /*tid*/, int b_begin, int b_end) {
      std::vector<Vec4> padded(static_cast<std::size_t>(S));
      std::vector<float> best_d(static_cast<std::size_t>(S));
      std::vector<int> best_partner(static_cast<std::size_t>(S));
      std::vector<float> lmin_x(static_cast<std::size_t>(L));
      std::vector<float> lmax_x(static_cast<std::size_t>(L));
      std::vector<float> lmin_y(static_cast<std::size_t>(L));
      std::vector<float> lmax_y(static_cast<std::size_t>(L));
      std::vector<float> lmin_z(static_cast<std::size_t>(L));
      std::vector<float> lmax_z(static_cast<std::size_t>(L));
      const std::int32_t* lmap = artifact_.link_sphere_map.data();
      const float* sc_off = artifact_.self_collision_offsets.data();
      const bool use_broadphase = (mode == SelfCollisionMode::kMax || mode == SelfCollisionMode::kSum) &&
                                  !sc_link_groups_.empty() && L > 0 &&
                                  artifact_.link_sphere_map.size() == static_cast<std::size_t>(S);

      for (int b = b_begin; b < b_end; ++b) {
      const float* sph_in = robot_spheres.data() + static_cast<std::size_t>(b * S * 4);
      float* grad_out = out.sphere_gradients.data() + static_cast<std::size_t>(b * S * 4);
      if (use_broadphase) {
        constexpr float kInf = std::numeric_limits<float>::infinity();
        for (int l = 0; l < L; ++l) {
          lmin_x[l] = kInf; lmax_x[l] = -kInf;
          lmin_y[l] = kInf; lmax_y[l] = -kInf;
          lmin_z[l] = kInf; lmax_z[l] = -kInf;
        }
        for (int s = 0; s < S; ++s) {
          const float sx = sph_in[s * 4 + 0];
          const float sy = sph_in[s * 4 + 1];
          const float sz = sph_in[s * 4 + 2];
          const float sr = sph_in[s * 4 + 3] + sc_off[s];
          padded[static_cast<std::size_t>(s)] = Vec4{sx, sy, sz, sr};
          if (sr >= 0.0f) {
            const int l = lmap[s];
            if (sx - sr < lmin_x[l]) lmin_x[l] = sx - sr;
            if (sx + sr > lmax_x[l]) lmax_x[l] = sx + sr;
            if (sy - sr < lmin_y[l]) lmin_y[l] = sy - sr;
            if (sy + sr > lmax_y[l]) lmax_y[l] = sy + sr;
            if (sz - sr < lmin_z[l]) lmin_z[l] = sz - sr;
            if (sz + sr > lmax_z[l]) lmax_z[l] = sz + sr;
          }
        }
      } else {
        for (int s = 0; s < S; ++s) {
          padded[static_cast<std::size_t>(s)] = Vec4{
              sph_in[s * 4 + 0],
              sph_in[s * 4 + 1],
              sph_in[s * 4 + 2],
              sph_in[s * 4 + 3] + sc_off[s],
          };
        }
      }

      if (mode == SelfCollisionMode::kMax) {
        float max_d = 0.0f;
        int max_a = -1;
        int max_b = -1;
        if (use_broadphase) {
          for (const auto& grp : sc_link_groups_) {
            const int la = grp.link_a;
            const int lb = grp.link_b;
            if (lmax_x[la] < lmin_x[lb] || lmax_x[lb] < lmin_x[la] ||
                lmax_y[la] < lmin_y[lb] || lmax_y[lb] < lmin_y[la] ||
                lmax_z[la] < lmin_z[lb] || lmax_z[lb] < lmin_z[la]) {
              continue;
            }
            const std::size_t end_i = grp.offset + grp.count;
            for (std::size_t gi = grp.offset; gi < end_i; ++gi) {
              const int a = sc_grouped_pairs_[gi * 2u + 0u];
              const int c = sc_grouped_pairs_[gi * 2u + 1u];
              const Vec4& sa = padded[static_cast<std::size_t>(a)];
              const Vec4& sb = padded[static_cast<std::size_t>(c)];
              if (sa.w < 0.0f || sb.w < 0.0f) continue;
              const float rsum = sa.w + sb.w;
              const float dx = sa.x - sb.x;
              const float dy = sa.y - sb.y;
              const float dz = sa.z - sb.z;
              const float d_raw = rsum * rsum - (dx * dx + dy * dy + dz * dz);
              if (d_raw > max_d) {
                max_d = d_raw;
                max_a = a;
                max_b = c;
              }
            }
          }
        } else {
          for (int p = 0; p < P; ++p) {
            const int a = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 0)];
            const int c = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 1)];
            const Vec4& sa = padded[static_cast<std::size_t>(a)];
            const Vec4& sb = padded[static_cast<std::size_t>(c)];
            if (sa.w < 0.0f || sb.w < 0.0f) continue;
            const float rsum = sa.w + sb.w;
            const float dx = sa.x - sb.x;
            const float dy = sa.y - sb.y;
            const float dz = sa.z - sb.z;
            const float d_raw = rsum * rsum - (dx * dx + dy * dy + dz * dz);
            if (d_raw > max_d) {
              max_d = d_raw;
              max_a = a;
              max_b = c;
            }
          }
        }
        if (max_d > 0.0f && max_a >= 0) {
          out.distances[static_cast<std::size_t>(b)] = 0.5f * weight * max_d;
          const Vec4& sa = padded[static_cast<std::size_t>(max_a)];
          const Vec4& sb = padded[static_cast<std::size_t>(max_b)];
          const float gx = weight * (sb.x - sa.x);
          const float gy = weight * (sb.y - sa.y);
          const float gz = weight * (sb.z - sa.z);
          grad_out[max_a * 4 + 0] = gx;
          grad_out[max_a * 4 + 1] = gy;
          grad_out[max_a * 4 + 2] = gz;
          grad_out[max_a * 4 + 3] = -weight;
          grad_out[max_b * 4 + 0] = -gx;
          grad_out[max_b * 4 + 1] = -gy;
          grad_out[max_b * 4 + 2] = -gz;
          grad_out[max_b * 4 + 3] = -weight;
        }
      } else if (mode == SelfCollisionMode::kSum) {
        float sum_d = 0.0f;
        if (use_broadphase) {
          for (const auto& grp : sc_link_groups_) {
            const int la = grp.link_a;
            const int lb = grp.link_b;
            if (lmax_x[la] < lmin_x[lb] || lmax_x[lb] < lmin_x[la] ||
                lmax_y[la] < lmin_y[lb] || lmax_y[lb] < lmin_y[la] ||
                lmax_z[la] < lmin_z[lb] || lmax_z[lb] < lmin_z[la]) {
              continue;
            }
            const std::size_t end_i = grp.offset + grp.count;
            for (std::size_t gi = grp.offset; gi < end_i; ++gi) {
              const int a = sc_grouped_pairs_[gi * 2u + 0u];
              const int c = sc_grouped_pairs_[gi * 2u + 1u];
              const Vec4& sa = padded[static_cast<std::size_t>(a)];
              const Vec4& sb = padded[static_cast<std::size_t>(c)];
              if (sa.w < 0.0f || sb.w < 0.0f) continue;
              const float rsum = sa.w + sb.w;
              const float dx = sa.x - sb.x;
              const float dy = sa.y - sb.y;
              const float dz = sa.z - sb.z;
              const float d_raw = rsum * rsum - (dx * dx + dy * dy + dz * dz);
              if (d_raw > 0.0f) {
                sum_d += d_raw;
                const float gx = weight * (sb.x - sa.x);
                const float gy = weight * (sb.y - sa.y);
                const float gz = weight * (sb.z - sa.z);
                grad_out[a * 4 + 0] += gx;
                grad_out[a * 4 + 1] += gy;
                grad_out[a * 4 + 2] += gz;
                grad_out[a * 4 + 3] = -weight;
                grad_out[c * 4 + 0] -= gx;
                grad_out[c * 4 + 1] -= gy;
                grad_out[c * 4 + 2] -= gz;
                grad_out[c * 4 + 3] = -weight;
              }
            }
          }
        } else {
        for (int p = 0; p < P; ++p) {
          const int a = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 0)];
          const int c = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 1)];
          const Vec4& sa = padded[static_cast<std::size_t>(a)];
          const Vec4& sb = padded[static_cast<std::size_t>(c)];
          if (sa.w < 0.0f || sb.w < 0.0f) continue;
          const float rsum = sa.w + sb.w;
          const float dx = sa.x - sb.x;
          const float dy = sa.y - sb.y;
          const float dz = sa.z - sb.z;
          const float d_raw = rsum * rsum - (dx * dx + dy * dy + dz * dz);
          if (d_raw > 0.0f) {
            sum_d += d_raw;
            const float gx = weight * (sb.x - sa.x);
            const float gy = weight * (sb.y - sa.y);
            const float gz = weight * (sb.z - sa.z);
            grad_out[a * 4 + 0] += gx;
            grad_out[a * 4 + 1] += gy;
            grad_out[a * 4 + 2] += gz;
            grad_out[a * 4 + 3] = -weight;
            grad_out[c * 4 + 0] -= gx;
            grad_out[c * 4 + 1] -= gy;
            grad_out[c * 4 + 2] -= gz;
            grad_out[c * 4 + 3] = -weight;
          }
        }
        }
        out.distances[static_cast<std::size_t>(b)] = 0.5f * weight * sum_d;
      } else {  // kPerSphereMax
        std::fill(best_d.begin(), best_d.end(), 0.0f);
        std::fill(best_partner.begin(), best_partner.end(), -1);
        for (int p = 0; p < P; ++p) {
          const int a = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 0)];
          const int c = artifact_.self_collision_pairs[static_cast<std::size_t>(p * 2 + 1)];
          const Vec4& sa = padded[static_cast<std::size_t>(a)];
          const Vec4& sb = padded[static_cast<std::size_t>(c)];
          if (sa.w < 0.0f || sb.w < 0.0f) continue;
          const float rsum = sa.w + sb.w;
          const float dx = sa.x - sb.x;
          const float dy = sa.y - sb.y;
          const float dz = sa.z - sb.z;
          const float d_raw = rsum * rsum - (dx * dx + dy * dy + dz * dz);
          if (d_raw > 0.0f) {
            if (d_raw > best_d[static_cast<std::size_t>(a)] ||
                (d_raw == best_d[static_cast<std::size_t>(a)] && c > best_partner[static_cast<std::size_t>(a)])) {
              best_d[static_cast<std::size_t>(a)] = d_raw;
              best_partner[static_cast<std::size_t>(a)] = c;
            }
            if (d_raw > best_d[static_cast<std::size_t>(c)] ||
                (d_raw == best_d[static_cast<std::size_t>(c)] && a > best_partner[static_cast<std::size_t>(c)])) {
              best_d[static_cast<std::size_t>(c)] = d_raw;
              best_partner[static_cast<std::size_t>(c)] = a;
            }
          }
        }
        float sum_d = 0.0f;
        for (int s = 0; s < S; ++s) {
          const int partner = best_partner[static_cast<std::size_t>(s)];
          if (partner < 0) continue;
          sum_d += best_d[static_cast<std::size_t>(s)];
          const Vec4& sa = padded[static_cast<std::size_t>(s)];
          const Vec4& sb = padded[static_cast<std::size_t>(partner)];
          const float gx = weight * (sb.x - sa.x);
          const float gy = weight * (sb.y - sa.y);
          const float gz = weight * (sb.z - sa.z);
          grad_out[s * 4 + 0] += gx;
          grad_out[s * 4 + 1] += gy;
          grad_out[s * 4 + 2] += gz;
          grad_out[s * 4 + 3] = -weight;
          grad_out[partner * 4 + 0] -= gx;
          grad_out[partner * 4 + 1] -= gy;
          grad_out[partner * 4 + 2] -= gz;
          grad_out[partner * 4 + 3] = -weight;
        }
        out.distances[static_cast<std::size_t>(b)] = 0.5f * weight * sum_d;
      }
      }
    });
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
      std::string& error_out) override {
    const SceneData& scene = scene_rt.data();
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u != robot_spheres.size()) {
      error_out = "Invalid robot_spheres size for compute_scene_collision";
      return false;
    }
    if (!std::isfinite(activation_distance) || activation_distance < 0.0f) {
      error_out = "Invalid activation_distance (must be finite and >= 0)";
      return false;
    }
    if (!options.sphere_collision_mask.empty() &&
        options.sphere_collision_mask.size() != static_cast<std::size_t>(S)) {
      error_out = "sphere_collision_mask size mismatch";
      return false;
    }
    for (const auto& hdr : scene.voxel_grids) {
      if (hdr.enabled == 0u) continue;
      if (hdr.nx <= 0 || hdr.ny <= 0 || hdr.nz <= 0 || !(hdr.voxel_size > 0.0f)) {
        error_out = "Invalid VoxelGridHeader dims or voxel_size";
        return false;
      }
      const std::uint64_t count =
          static_cast<std::uint64_t>(hdr.nx) * static_cast<std::uint64_t>(hdr.ny) * static_cast<std::uint64_t>(hdr.nz);
      if (static_cast<std::uint64_t>(hdr.data_offset) + count > scene.voxel_esdf_data.size()) {
        error_out = "VoxelGridHeader data_offset + volume exceeds voxel_esdf_data size";
        return false;
      }
    }

    const std::size_t total = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S);
    const std::size_t dist_size = options.sum_distance ? static_cast<std::size_t>(batch_size) : total;
    if (!options.accumulate) {
      out.distances.assign(dist_size, 0.0f);
      out.sphere_gradients.assign(total * 4u, 0.0f);
    } else if (out.distances.size() != dist_size || out.sphere_gradients.size() != total * 4u) {
      error_out = "Pre-sized output buffers required when accumulate=true";
      return false;
    }

    cpu_thread_pool().parallel_for(batch_size, 2048, [&](int b_begin, int b_end) {
      for (int b = b_begin; b < b_end; ++b) {
        float state_cost_sum = 0.0f;
      for (int s = 0; s < S; ++s) {
        const std::size_t idx = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) + static_cast<std::size_t>(s);
        const float r = robot_spheres[idx * 4u + 3u];
        const std::uint32_t s_mask = options.sphere_collision_mask.empty()
                                         ? 0xFFFFFFFFu
                                         : options.sphere_collision_mask[static_cast<std::size_t>(s)];
        float cost_sum = 0.0f;
        Vec3 grad_sum{0.0f, 0.0f, 0.0f};

        if (r >= 0.0f && s_mask != 0u) {
          const Vec3 world_pt{
              robot_spheres[idx * 4u + 0u],
              robot_spheres[idx * 4u + 1u],
              robot_spheres[idx * 4u + 2u],
          };

          auto accumulate_obs = [&](const InvPose& inv, const Vec4& sdf_res) noexcept {
            float c = 0.0f;
            Vec3 g_local{};
            if (apply_collision_activation(
                    sdf_res.x, Vec3{sdf_res.y, sdf_res.z, sdf_res.w}, r, activation_distance, c, g_local)) {
              const Vec3 g_world = rotate_quat_wxyz(inv.qw, -inv.qx, -inv.qy, -inv.qz, g_local);
              cost_sum += c;
              grad_sum.x += g_world.x;
              grad_sum.y += g_world.y;
              grad_sum.z += g_world.z;
            }
          };

          auto to_local = [&](const InvPose& inv) noexcept -> Vec3 {
            const Vec3 rot = rotate_quat_wxyz(inv.qw, inv.qx, inv.qy, inv.qz, world_pt);
            return Vec3{rot.x + inv.tx, rot.y + inv.ty, rot.z + inv.tz};
          };

          for (const auto& obs : scene.cuboids) {
            if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
            accumulate_obs(obs.inv_pose, cuboid_local_sdf(obs, to_local(obs.inv_pose)));
          }
          for (const auto& obs : scene.capsules) {
            if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
            accumulate_obs(obs.inv_pose, capsule_local_sdf(obs, to_local(obs.inv_pose)));
          }
          for (const auto& obs : scene.cylinders) {
            if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
            accumulate_obs(obs.inv_pose, cylinder_local_sdf(obs, to_local(obs.inv_pose)));
          }
          for (const auto& hdr : scene.voxel_grids) {
            if (hdr.enabled == 0u || (hdr.layer_mask & s_mask) == 0u) continue;
            accumulate_obs(hdr.inv_pose, voxel_local_sdf(hdr, scene.voxel_esdf_data, to_local(hdr.inv_pose)));
          }
          for (const auto& hdr : scene.meshes) {
            if (hdr.enabled == 0u || (hdr.layer_mask & s_mask) == 0u) continue;
            const Vec3 lp = to_local(hdr.inv_pose);
            const float max_dist = std::max(hdr.max_distance, r + activation_distance);
            const MeshSdfQueryResult q = query_mesh_bvh_raw(
                scene.mesh_bvh_nodes.data(), hdr.bvh_node_offset, hdr.bvh_node_count,
                scene.mesh_triangles.data(), scene.mesh_tri_normals.data(), hdr.tri_offset,
                {lp.x, lp.y, lp.z}, max_dist);
            const Vec4 sdf_inward = q.hit
                ? Vec4{q.signed_distance, -q.grad_outward[0], -q.grad_outward[1], -q.grad_outward[2]}
                : Vec4{max_dist, 0.0f, 0.0f, 0.0f};
            accumulate_obs(hdr.inv_pose, sdf_inward);
          }
        }

        const float w_cost = weight * cost_sum;
        state_cost_sum += w_cost;
        if (!options.sum_distance) {
          out.distances[idx] = options.accumulate ? (out.distances[idx] + w_cost) : w_cost;
        }
        if (options.accumulate) {
          out.sphere_gradients[idx * 4u + 0u] += weight * grad_sum.x;
          out.sphere_gradients[idx * 4u + 1u] += weight * grad_sum.y;
          out.sphere_gradients[idx * 4u + 2u] += weight * grad_sum.z;
        } else {
          out.sphere_gradients[idx * 4u + 0u] = weight * grad_sum.x;
          out.sphere_gradients[idx * 4u + 1u] = weight * grad_sum.y;
          out.sphere_gradients[idx * 4u + 2u] = weight * grad_sum.z;
          out.sphere_gradients[idx * 4u + 3u] = 0.0f;
        }
      }
      if (options.sum_distance) {
        out.distances[static_cast<std::size_t>(b)] =
            options.accumulate ? (out.distances[static_cast<std::size_t>(b)] + state_cost_sum) : state_cost_sum;
      }
      }
    });
    return true;
  }

  bool compute_scene_collision_swept(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      std::int32_t horizon,
      const SceneRuntime& scene_rt,
      float weight,
      float activation_distance,
      const SweptSceneCollisionOptions& options,
      SceneCollisionOutput& out,
      std::string& error_out) override {
    const SceneData& scene = scene_rt.data();
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 || horizon <= 0) {
      error_out = "Invalid batch_size or horizon for compute_scene_collision_swept";
      return false;
    }
    const std::size_t total_states = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(horizon);
    const std::size_t total = total_states * static_cast<std::size_t>(S);
    if (total * 4u != robot_spheres.size()) {
      error_out = "Invalid robot_spheres size for compute_scene_collision_swept";
      return false;
    }
    if (!std::isfinite(activation_distance) || activation_distance < 0.0f) {
      error_out = "Invalid activation_distance (must be finite and >= 0)";
      return false;
    }
    if (!options.sphere_collision_mask.empty() &&
        options.sphere_collision_mask.size() != static_cast<std::size_t>(S)) {
      error_out = "sphere_collision_mask size mismatch";
      return false;
    }
    if (options.enable_speed_metric &&
        (options.speed_dt.empty() || !std::isfinite(options.speed_dt[0]) || options.speed_dt[0] <= 0.0f)) {
      error_out = "finite positive speed_dt required when enable_speed_metric is true";
      return false;
    }
    for (const auto& hdr : scene.voxel_grids) {
      if (hdr.enabled == 0u) continue;
      if (hdr.nx <= 0 || hdr.ny <= 0 || hdr.nz <= 0 || !(hdr.voxel_size > 0.0f)) {
        error_out = "Invalid VoxelGridHeader dims or voxel_size";
        return false;
      }
      const std::uint64_t count =
          static_cast<std::uint64_t>(hdr.nx) * static_cast<std::uint64_t>(hdr.ny) * static_cast<std::uint64_t>(hdr.nz);
      if (static_cast<std::uint64_t>(hdr.data_offset) + count > scene.voxel_esdf_data.size()) {
        error_out = "VoxelGridHeader data_offset + volume exceeds voxel_esdf_data size";
        return false;
      }
    }

    const std::size_t dist_size = options.sum_distance ? total_states : total;
    if (!options.accumulate) {
      out.distances.assign(dist_size, 0.0f);
      out.sphere_gradients.assign(total * 4u, 0.0f);
    } else if (out.distances.size() != dist_size || out.sphere_gradients.size() != total * 4u) {
      error_out = "Pre-sized output buffers required when accumulate=true";
      return false;
    }

    constexpr int kSweepSteps = 3;
    auto activated_contrib = [&](const Vec4& sdf_res, float r_adj) noexcept -> Vec4 {
      const float pen = -sdf_res.x + r_adj;
      if (pen <= 0.0f) return Vec4{0.0f, 0.0f, 0.0f, 0.0f};
      float c = 0.0f;
      float g_scale = 0.0f;
      if (pen > activation_distance) {
        c = pen - 0.5f * activation_distance;
        g_scale = 1.0f;
      } else {
        c = 0.5f * pen * pen / activation_distance;
        g_scale = pen / activation_distance;
      }
      return Vec4{c, g_scale * sdf_res.y, g_scale * sdf_res.z, g_scale * sdf_res.w};
    };

    auto sweep_jump = [](float pen, float r_adj) noexcept -> float {
      if (pen > 0.0f) return pen;
      const float clearance = -pen;
      if (clearance >= 1000.0f) return r_adj;
      return std::max(clearance, r_adj);
    };

    auto to_local_pt = [](const InvPose& inv, const Vec3& wp) noexcept -> Vec3 {
      if (inv.qx == 0.0f && inv.qy == 0.0f && inv.qz == 0.0f && inv.qw == 1.0f) {
        return Vec3{wp.x + inv.tx, wp.y + inv.ty, wp.z + inv.tz};
      }
      const Vec3 rot = rotate_quat_wxyz(inv.qw, inv.qx, inv.qy, inv.qz, wp);
      return Vec3{rot.x + inv.tx, rot.y + inv.ty, rot.z + inv.tz};
    };

    auto eval_swept_obs = [&](const InvPose& inv, auto&& sdf_fn,
                              const Vec3& cur_w, const Vec3& prev_w, const Vec3& next_w,
                              bool has_prev, bool has_next, float r_adj, float max_half_dist) noexcept -> Vec4 {
      const Vec3 l_cur = to_local_pt(inv, cur_w);
      const Vec4 cur_sdf = sdf_fn(l_cur);
      const float cur_pen = -cur_sdf.x + r_adj;
      // Exact early exit: rotation preserves segment length, so if cur_pen <= 0 and
      // sweep_jump >= max(half_dist_prev, half_dist_next), both sweep_seg loops exit at k=0 with 0 contribution.
      if (cur_pen <= 0.0f && sweep_jump(cur_pen, r_adj) >= max_half_dist) {
        return Vec4{0.0f, 0.0f, 0.0f, 0.0f};
      }
      const Vec4 cur_c = activated_contrib(cur_sdf, r_adj);
      Vec4 contrib = cur_c;

      auto sweep_seg = [&](const Vec3& l_nbr) noexcept {
        const Vec3 seg{l_nbr.x - l_cur.x, l_nbr.y - l_cur.y, l_nbr.z - l_cur.z};
        const float half_dist = 0.5f * std::sqrt(seg.x * seg.x + seg.y * seg.y + seg.z * seg.z);
        if (half_dist <= 0.0f) return;
        contrib.x += cur_c.x;
        contrib.y += cur_c.y;
        contrib.z += cur_c.z;
        contrib.w += cur_c.w;
        float jump = sweep_jump(cur_pen, r_adj);
        const float inv_s = 0.5f / std::max(half_dist, 0.001f);
        const Vec3 dir{seg.x * inv_s, seg.y * inv_s, seg.z * inv_s};
        for (int k = 0; k < kSweepSteps - 1; ++k) {
          if (jump >= half_dist) break;
          const Vec3 pt{l_cur.x + jump * dir.x, l_cur.y + jump * dir.y, l_cur.z + jump * dir.z};
          const Vec4 s_res = sdf_fn(pt);
          const float pen = -s_res.x + r_adj;
          const Vec4 ac = activated_contrib(s_res, r_adj);
          contrib.x += ac.x;
          contrib.y += ac.y;
          contrib.z += ac.z;
          contrib.w += ac.w;
          jump += sweep_jump(pen, r_adj);
        }
      };

      if (has_prev) sweep_seg(to_local_pt(inv, prev_w));
      if (has_next) sweep_seg(to_local_pt(inv, next_w));

      if (contrib.x > 0.0f) {
        if (inv.qx == 0.0f && inv.qy == 0.0f && inv.qz == 0.0f && inv.qw == 1.0f) {
          return contrib;
        }
        const Vec3 gw = rotate_quat_wxyz(inv.qw, -inv.qx, -inv.qy, -inv.qz, Vec3{contrib.y, contrib.z, contrib.w});
        return Vec4{contrib.x, gw.x, gw.y, gw.z};
      }
      return Vec4{0.0f, 0.0f, 0.0f, 0.0f};
    };

    // Precompute 3x3 rotation matrix rows for active cuboids to accelerate NEON/scalar local transform.
    struct FastCuboid {
      std::size_t idx;
      float r00, r01, r02, tx;
      float r10, r11, r12, ty;
      float r20, r21, r22, tz;
      float hx, hy, hz;
      std::uint32_t layer_mask;
      bool is_identity_rot;
    };
    std::vector<FastCuboid> fast_cuboids;
    fast_cuboids.reserve(scene.cuboids.size());
    for (std::size_t ci = 0; ci < scene.cuboids.size(); ++ci) {
      const auto& obs = scene.cuboids[ci];
      if (obs.enabled == 0u) continue;
      const InvPose& inv = obs.inv_pose;
      FastCuboid fc{};
      fc.idx = ci;
      fc.layer_mask = obs.layer_mask;
      fc.hx = obs.full_x * 0.5f;
      fc.hy = obs.full_y * 0.5f;
      fc.hz = obs.full_z * 0.5f;
      fc.tx = inv.tx; fc.ty = inv.ty; fc.tz = inv.tz;
      fc.is_identity_rot = (inv.qx == 0.0f && inv.qy == 0.0f && inv.qz == 0.0f && inv.qw == 1.0f);
      if (fc.is_identity_rot) {
        fc.r00 = 1.0f; fc.r01 = 0.0f; fc.r02 = 0.0f;
        fc.r10 = 0.0f; fc.r11 = 1.0f; fc.r12 = 0.0f;
        fc.r20 = 0.0f; fc.r21 = 0.0f; fc.r22 = 1.0f;
      } else {
        const float w = inv.qw, x = inv.qx, y = inv.qy, z = inv.qz;
        fc.r00 = 1.0f - 2.0f * (y * y + z * z);
        fc.r01 = 2.0f * (x * y - w * z);
        fc.r02 = 2.0f * (x * z + w * y);
        fc.r10 = 2.0f * (x * y + w * z);
        fc.r11 = 1.0f - 2.0f * (x * x + z * z);
        fc.r12 = 2.0f * (y * z - w * x);
        fc.r20 = 2.0f * (x * z - w * y);
        fc.r21 = 2.0f * (y * z + w * x);
        fc.r22 = 1.0f - 2.0f * (x * x + y * y);
      }
      fast_cuboids.push_back(fc);
    }

    const float speed_dt0 = options.enable_speed_metric ? std::max(options.speed_dt[0], 1.0e-6f) : 1.0f;

    const int total_states_i = static_cast<int>(total_states);
    cpu_thread_pool().parallel_for_dynamic(total_states_i, 64, 16, [&](int /*tid*/, int s_begin, int s_end) {
      for (int si = s_begin; si < s_end; ++si) {
        const int b = si / horizon;
        const int h = si - b * horizon;
        const std::size_t state_idx = static_cast<std::size_t>(si);
        const bool has_prev = (h > 0);
        const bool has_next = (h < horizon - 1);
        float state_cost_sum = 0.0f;

        // Precompute sphere world half-distances once per sphere for exact early-exit pruning.
        std::array<float, TargetLimits::kMaxSelfCollisionSpheres> sph_max_hd{};
        const float* cur_base = robot_spheres.data() + state_idx * static_cast<std::size_t>(S) * 4u;
        const float* prev_base = has_prev ? (cur_base - static_cast<std::size_t>(S) * 4u) : cur_base;
        const float* next_base = has_next ? (cur_base + static_cast<std::size_t>(S) * 4u) : cur_base;
        const int S_lim = std::min(S, TargetLimits::kMaxSelfCollisionSpheres);
        int s_hd = 0;
#ifdef __ARM_NEON
        const float32x4_t v_half = vdupq_n_f32(0.5f);
        for (; s_hd + 4 <= S_lim; s_hd += 4) {
          const float32x4x4_t cw = vld4q_f32(cur_base + s_hd * 4);
          float32x4_t mhd_v = vdupq_n_f32(0.0f);
          if (has_prev) {
            const float32x4x4_t pw = vld4q_f32(prev_base + s_hd * 4);
            const float32x4_t dx = vsubq_f32(pw.val[0], cw.val[0]);
            const float32x4_t dy = vsubq_f32(pw.val[1], cw.val[1]);
            const float32x4_t dz = vsubq_f32(pw.val[2], cw.val[2]);
            const float32x4_t d = vmulq_f32(v_half, vsqrtq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz)));
            mhd_v = vmaxq_f32(mhd_v, d);
          }
          if (has_next) {
            const float32x4x4_t nw = vld4q_f32(next_base + s_hd * 4);
            const float32x4_t dx = vsubq_f32(nw.val[0], cw.val[0]);
            const float32x4_t dy = vsubq_f32(nw.val[1], cw.val[1]);
            const float32x4_t dz = vsubq_f32(nw.val[2], cw.val[2]);
            const float32x4_t d = vmulq_f32(v_half, vsqrtq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz)));
            mhd_v = vmaxq_f32(mhd_v, d);
          }
          vst1q_f32(sph_max_hd.data() + s_hd, mhd_v);
        }
#endif
        for (int s = s_hd; s < S_lim; ++s) {
          float mhd = 0.0f;
          if (has_prev) {
            const float dx = prev_base[s * 4 + 0] - cur_base[s * 4 + 0];
            const float dy = prev_base[s * 4 + 1] - cur_base[s * 4 + 1];
            const float dz = prev_base[s * 4 + 2] - cur_base[s * 4 + 2];
            mhd = std::max(mhd, 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz));
          }
          if (has_next) {
            const float dx = next_base[s * 4 + 0] - cur_base[s * 4 + 0];
            const float dy = next_base[s * 4 + 1] - cur_base[s * 4 + 1];
            const float dz = next_base[s * 4 + 2] - cur_base[s * 4 + 2];
            mhd = std::max(mhd, 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz));
          }
          sph_max_hd[static_cast<std::size_t>(s)] = mhd;
        }

#ifdef __ARM_NEON
        // NEON 4-sphere vectorized cuboid broad-phase pruning mask (bit-exact with scalar eval_swept_obs).
        std::array<std::uint8_t, TargetLimits::kMaxSelfCollisionSpheres> sph_cuboid_active{};
        if (!fast_cuboids.empty() && S <= TargetLimits::kMaxSelfCollisionSpheres) {
          const float32x4_t v_zero = vdupq_n_f32(0.0f);
          const float32x4_t v_act = vdupq_n_f32(activation_distance);
          const float32x4_t v_1000 = vdupq_n_f32(1000.0f);
          int s = 0;
          for (; s + 4 <= S; s += 4) {
            const float32x4x4_t sw = vld4q_f32(cur_base + s * 4);
            const float32x4_t wx = sw.val[0];
            const float32x4_t wy = sw.val[1];
            const float32x4_t wz = sw.val[2];
            const float32x4_t radj = vaddq_f32(sw.val[3], v_act);
            const float32x4_t mhd = vld1q_f32(sph_max_hd.data() + s);
            uint32x4_t any_hit = vdupq_n_u32(0u);
            for (const auto& fc : fast_cuboids) {
              float32x4_t lx, ly, lz;
              if (fc.is_identity_rot) {
                lx = vaddq_f32(wx, vdupq_n_f32(fc.tx));
                ly = vaddq_f32(wy, vdupq_n_f32(fc.ty));
                lz = vaddq_f32(wz, vdupq_n_f32(fc.tz));
              } else {
                lx = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(vdupq_n_f32(fc.tx), wx, fc.r00), wy, fc.r01), wz, fc.r02);
                ly = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(vdupq_n_f32(fc.ty), wx, fc.r10), wy, fc.r11), wz, fc.r12);
                lz = vmlaq_n_f32(vmlaq_n_f32(vmlaq_n_f32(vdupq_n_f32(fc.tz), wx, fc.r20), wy, fc.r21), wz, fc.r22);
              }
              const float32x4_t qx = vsubq_f32(vabsq_f32(lx), vdupq_n_f32(fc.hx));
              const float32x4_t qy = vsubq_f32(vabsq_f32(ly), vdupq_n_f32(fc.hy));
              const float32x4_t qz = vsubq_f32(vabsq_f32(lz), vdupq_n_f32(fc.hz));
              const float32x4_t cx = vmaxq_f32(qx, v_zero);
              const float32x4_t cy = vmaxq_f32(qy, v_zero);
              const float32x4_t cz = vmaxq_f32(qz, v_zero);
              const float32x4_t od = vsqrtq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(cx, cx), cy, cy), cz, cz));
              const float32x4_t in_d = vminq_f32(vmaxq_f32(qx, vmaxq_f32(qy, qz)), v_zero);
              const float32x4_t sdf = vaddq_f32(od, in_d);
              const float32x4_t clear = vsubq_f32(sdf, radj);
              // Early-skip iff clear >= 0 && clear < 1000 && max(clear, radj) >= mhd
              const uint32x4_t c_pos = vcgeq_f32(clear, v_zero);
              const uint32x4_t c_lt1000 = vcltq_f32(clear, v_1000);
              const uint32x4_t jump_ok = vcgeq_f32(vmaxq_f32(clear, radj), mhd);
              const uint32x4_t skip = vandq_u32(vandq_u32(c_pos, c_lt1000), jump_ok);
              any_hit = vorrq_u32(any_hit, vmvnq_u32(skip));
            }
            std::uint32_t lane_hits[4];
            vst1q_u32(lane_hits, any_hit);
            for (int k = 0; k < 4; ++k) sph_cuboid_active[static_cast<std::size_t>(s + k)] = (lane_hits[k] != 0u) ? 1u : 0u;
          }
          for (; s < S; ++s) sph_cuboid_active[static_cast<std::size_t>(s)] = 1u;
        }
#endif

        for (int s = 0; s < S; ++s) {
          const std::size_t idx = state_idx * static_cast<std::size_t>(S) + static_cast<std::size_t>(s);
          const float r = robot_spheres[idx * 4u + 3u];
          const std::uint32_t s_mask = options.sphere_collision_mask.empty()
                                           ? 0xFFFFFFFFu
                                           : options.sphere_collision_mask[static_cast<std::size_t>(s)];
          Vec4 total{0.0f, 0.0f, 0.0f, 0.0f};

          if (r >= 0.0f && s_mask != 0u) {
            const float r_adj = r + activation_distance;
            const float mhd = (s < S_lim) ? sph_max_hd[static_cast<std::size_t>(s)] : 1.0e9f;
            const Vec3 cur_w{robot_spheres[idx * 4u + 0u], robot_spheres[idx * 4u + 1u], robot_spheres[idx * 4u + 2u]};
            const Vec3 prev_w = has_prev
                ? Vec3{robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 0u],
                       robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 1u],
                       robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 2u]}
                : cur_w;
            const Vec3 next_w = has_next
                ? Vec3{robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 0u],
                       robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 1u],
                       robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 2u]}
                : cur_w;

            auto add_v4 = [&](const Vec4& v) noexcept {
              total.x += v.x; total.y += v.y; total.z += v.z; total.w += v.w;
            };
#ifdef __ARM_NEON
            const bool run_cuboids = (S > TargetLimits::kMaxSelfCollisionSpheres) || (sph_cuboid_active[static_cast<std::size_t>(s)] != 0u);
#else
            const bool run_cuboids = true;
#endif
            if (run_cuboids) {
              for (const auto& obs : scene.cuboids) {
                if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
                add_v4(eval_swept_obs(obs.inv_pose, [&](const Vec3& p) { return cuboid_local_sdf(obs, p); },
                                      cur_w, prev_w, next_w, has_prev, has_next, r_adj, mhd));
              }
            }
            for (const auto& obs : scene.capsules) {
              if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
              add_v4(eval_swept_obs(obs.inv_pose, [&](const Vec3& p) { return capsule_local_sdf(obs, p); },
                                    cur_w, prev_w, next_w, has_prev, has_next, r_adj, mhd));
            }
            for (const auto& obs : scene.cylinders) {
              if (obs.enabled == 0u || (obs.layer_mask & s_mask) == 0u) continue;
              add_v4(eval_swept_obs(obs.inv_pose, [&](const Vec3& p) { return cylinder_local_sdf(obs, p); },
                                    cur_w, prev_w, next_w, has_prev, has_next, r_adj, mhd));
            }
            for (const auto& hdr : scene.voxel_grids) {
              if (hdr.enabled == 0u || (hdr.layer_mask & s_mask) == 0u) continue;
              add_v4(eval_swept_obs(hdr.inv_pose, [&](const Vec3& p) { return voxel_local_sdf(hdr, scene.voxel_esdf_data, p); },
                                    cur_w, prev_w, next_w, has_prev, has_next, r_adj, mhd));
            }
            if (!scene.meshes.empty()) {
              Vec3 sweep_min = cur_w;
              Vec3 sweep_max = cur_w;
              if (has_prev) {
                const Vec3 mp{0.5f * (cur_w.x + prev_w.x), 0.5f * (cur_w.y + prev_w.y), 0.5f * (cur_w.z + prev_w.z)};
                sweep_min.x = std::min(sweep_min.x, mp.x); sweep_max.x = std::max(sweep_max.x, mp.x);
                sweep_min.y = std::min(sweep_min.y, mp.y); sweep_max.y = std::max(sweep_max.y, mp.y);
                sweep_min.z = std::min(sweep_min.z, mp.z); sweep_max.z = std::max(sweep_max.z, mp.z);
              }
              if (has_next) {
                const Vec3 mn{0.5f * (cur_w.x + next_w.x), 0.5f * (cur_w.y + next_w.y), 0.5f * (cur_w.z + next_w.z)};
                sweep_min.x = std::min(sweep_min.x, mn.x); sweep_max.x = std::max(sweep_max.x, mn.x);
                sweep_min.y = std::min(sweep_min.y, mn.y); sweep_max.y = std::max(sweep_max.y, mn.y);
                sweep_min.z = std::min(sweep_min.z, mn.z); sweep_max.z = std::max(sweep_max.z, mn.z);
              }
              for (const auto& hdr : scene.meshes) {
                if (hdr.enabled == 0u || (hdr.layer_mask & s_mask) == 0u) continue;
                float lb = 0.0f;
                if (sweep_max.x < hdr.world_center_x - hdr.world_extent_x) lb = (hdr.world_center_x - hdr.world_extent_x) - sweep_max.x;
                else if (sweep_min.x > hdr.world_center_x + hdr.world_extent_x) lb = sweep_min.x - (hdr.world_center_x + hdr.world_extent_x);
                else if (sweep_max.y < hdr.world_center_y - hdr.world_extent_y) lb = (hdr.world_center_y - hdr.world_extent_y) - sweep_max.y;
                else if (sweep_min.y > hdr.world_center_y + hdr.world_extent_y) lb = sweep_min.y - (hdr.world_center_y + hdr.world_extent_y);
                else if (sweep_max.z < hdr.world_center_z - hdr.world_extent_z) lb = (hdr.world_center_z - hdr.world_extent_z) - sweep_max.z;
                else if (sweep_min.z > hdr.world_center_z + hdr.world_extent_z) lb = sweep_min.z - (hdr.world_center_z + hdr.world_extent_z);
                if (lb >= r_adj) continue;
                float sweep_reach = r_adj;
                if (has_prev) {
                  const Vec3 dp{cur_w.x - prev_w.x, cur_w.y - prev_w.y, cur_w.z - prev_w.z};
                  sweep_reach = std::max(sweep_reach, r_adj + 0.5f * std::sqrt(dp.x * dp.x + dp.y * dp.y + dp.z * dp.z));
                }
                if (has_next) {
                  const Vec3 dn{next_w.x - cur_w.x, next_w.y - cur_w.y, next_w.z - cur_w.z};
                  sweep_reach = std::max(sweep_reach, r_adj + 0.5f * std::sqrt(dn.x * dn.x + dn.y * dn.y + dn.z * dn.z));
                }
                const float max_dist = std::max(hdr.max_distance, sweep_reach + 0.5f * std::sqrt(
                    hdr.world_extent_x * hdr.world_extent_x +
                    hdr.world_extent_y * hdr.world_extent_y +
                    hdr.world_extent_z * hdr.world_extent_z));
                add_v4(eval_swept_obs(
                    hdr.inv_pose,
                    [&](const Vec3& p) {
                      const MeshSdfQueryResult q = query_mesh_bvh_raw(
                          scene.mesh_bvh_nodes.data(), hdr.bvh_node_offset, hdr.bvh_node_count,
                          scene.mesh_triangles.data(), scene.mesh_tri_normals.data(), hdr.tri_offset,
                          {p.x, p.y, p.z}, max_dist);
                      return q.hit
                          ? Vec4{q.signed_distance, -q.grad_outward[0], -q.grad_outward[1], -q.grad_outward[2]}
                          : Vec4{max_dist, 0.0f, 0.0f, 0.0f};
                    },
                    cur_w, prev_w, next_w, has_prev, has_next, r_adj, mhd));
              }
            }
          }

          Vec4 weighted{weight * total.x, weight * total.y, weight * total.z, weight * total.w};
          if (total.x > 0.0f && options.enable_speed_metric && has_prev && has_next) {
            const Vec3 prev_pt{
                robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 0u],
                robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 1u],
                robot_spheres[(idx - static_cast<std::size_t>(S)) * 4u + 2u]};
            const Vec3 cur_pt{robot_spheres[idx * 4u + 0u], robot_spheres[idx * 4u + 1u], robot_spheres[idx * 4u + 2u]};
            const Vec3 next_pt{
                robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 0u],
                robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 1u],
                robot_spheres[(idx + static_cast<std::size_t>(S)) * 4u + 2u]};
            const float inv2dt = 0.5f / speed_dt0;
            const Vec3 vel{(next_pt.x - prev_pt.x) * inv2dt, (next_pt.y - prev_pt.y) * inv2dt, (next_pt.z - prev_pt.z) * inv2dt};
            const float speed = std::sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z);
            if (speed >= 1.0e-3f) {
              const float inv_dt2 = 1.0f / (speed_dt0 * speed_dt0);
              const Vec3 acc{
                  (prev_pt.x + next_pt.x - 2.0f * cur_pt.x) * inv_dt2,
                  (prev_pt.y + next_pt.y - 2.0f * cur_pt.y) * inv_dt2,
                  (prev_pt.z + next_pt.z - 2.0f * cur_pt.z) * inv_dt2};
              const Vec3 nv{vel.x / speed, vel.y / speed, vel.z / speed};
              const float inv_sp2 = 1.0f / (speed * speed);
              const Vec3 curv{acc.x * inv_sp2, acc.y * inv_sp2, acc.z * inv_sp2};
              const Vec3 g{weighted.y, weighted.z, weighted.w};
              const float vg = nv.x * g.x + nv.y * g.y + nv.z * g.z;
              const float vc = nv.x * curv.x + nv.y * curv.y + nv.z * curv.z;
              const Vec3 og{g.x - vg * nv.x, g.y - vg * nv.y, g.z - vg * nv.z};
              const Vec3 oc{curv.x - vc * nv.x, curv.y - vc * nv.y, curv.z - vc * nv.z};
              weighted.y = speed * (og.x - weighted.x * oc.x);
              weighted.z = speed * (og.y - weighted.x * oc.y);
              weighted.w = speed * (og.z - weighted.x * oc.z);
              weighted.x = speed * weighted.x;
            }
          }
          if (r < 0.0f) {
            weighted = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
          }

          state_cost_sum += weighted.x;
          if (!options.sum_distance) {
            out.distances[idx] = options.accumulate ? (out.distances[idx] + weighted.x) : weighted.x;
          }
          if (options.accumulate) {
            out.sphere_gradients[idx * 4u + 0u] += weighted.y;
            out.sphere_gradients[idx * 4u + 1u] += weighted.z;
            out.sphere_gradients[idx * 4u + 2u] += weighted.w;
          } else {
            out.sphere_gradients[idx * 4u + 0u] = weighted.y;
            out.sphere_gradients[idx * 4u + 1u] = weighted.z;
            out.sphere_gradients[idx * 4u + 2u] = weighted.w;
            out.sphere_gradients[idx * 4u + 3u] = 0.0f;
          }
        }
        if (options.sum_distance) {
          out.distances[state_idx] =
              options.accumulate ? (out.distances[state_idx] + state_cost_sum) : state_cost_sum;
        }
      }
    });
    return true;
  }

  bool compute_rollout_step(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const SceneRuntime& scene,
      float self_coll_weight,
      SelfCollisionMode self_coll_mode,
      float scene_weight,
      float scene_eta,
      const std::vector<float>& grad_tool_pos,
      const std::vector<float>& grad_tool_quat_wxyz,
      const std::vector<std::uint32_t>& sphere_collision_mask,
      RolloutStepOutput& out,
      std::string& error_out) override {
    if (!compute_kinematics(q_batch, batch_size, out.kinematics, error_out)) return false;

    SelfCollisionOutput sc_out;
    if (!compute_self_collision(out.kinematics.robot_spheres, batch_size, self_coll_weight, self_coll_mode, sc_out, error_out)) {
      return false;
    }
    out.self_collision_distances = std::move(sc_out.distances);

    SceneCollisionOutput scene_out;
    scene_out.distances.assign(static_cast<std::size_t>(batch_size), 0.0f);
    scene_out.sphere_gradients = std::move(sc_out.sphere_gradients);
    SceneCollisionOptions opts{};
    opts.sum_distance = true;
    opts.accumulate = true;
    opts.sphere_collision_mask = sphere_collision_mask;
    if (!compute_scene_collision(out.kinematics.robot_spheres, batch_size, scene, scene_weight, scene_eta, opts, scene_out, error_out)) {
      return false;
    }
    out.scene_collision_distances = std::move(scene_out.distances);

    KinematicsBackwardOutput bwd_out;
    if (!compute_kinematics_backward(
            out.kinematics.cumul_transforms,
            scene_out.sphere_gradients,
            grad_tool_pos,
            grad_tool_quat_wxyz,
            batch_size,
            bwd_out,
            error_out)) {
      return false;
    }
    out.grad_q = std::move(bwd_out.grad_q);
    return true;
  }

  // --- Phase 2: Pose Cost, Bound Cost, Line Search, L-BFGS & Chained IK Loop ---

  bool compute_pose_cost(
      const std::vector<float>& tool_positions,
      const std::vector<float>& tool_quaternions_wxyz,
      const std::vector<float>& tool_jacobians,
      const std::vector<float>& goal_positions,
      const std::vector<float>& goal_quaternions_wxyz,
      std::int32_t num_problems,
      const PoseCostParams& params,
      PoseCostOutput& out,
      std::string& error_out) override {
    const int T = artifact_.num_tool_frames;
    const int D = artifact_.num_dof;
    const int G = params.num_goalset;
    const int S_seeds = params.num_seeds;
    if (num_problems <= 0 || G <= 0 || S_seeds <= 0 || (num_problems % S_seeds) != 0) {
      error_out = "Invalid problem/goalset/num_seeds dimensions for compute_pose_cost";
      return false;
    }
    const int num_batches = num_problems / S_seeds;
    if (tool_positions.size() != static_cast<std::size_t>(num_problems) * T * 3u ||
        tool_quaternions_wxyz.size() != static_cast<std::size_t>(num_problems) * T * 4u ||
        tool_jacobians.size() != static_cast<std::size_t>(num_problems) * T * 6u * D ||
        goal_positions.size() != static_cast<std::size_t>(num_batches) * T * G * 3u ||
        goal_quaternions_wxyz.size() != static_cast<std::size_t>(num_batches) * T * G * 4u) {
      error_out = "Buffer size mismatch in compute_pose_cost";
      return false;
    }

    const float w_p = params.position_weight;
    const float w_r = params.track_orientation ? params.orientation_weight : 0.0f;
    const float tol_p = params.position_tolerance;
    const float tol_r = params.orientation_tolerance;

    out.costs.assign(static_cast<std::size_t>(num_problems), 0.0f);
    out.position_errors.assign(static_cast<std::size_t>(num_problems), 0.0f);
    out.orientation_errors.assign(static_cast<std::size_t>(num_problems), 0.0f);
    out.selected_goalset_indices.assign(static_cast<std::size_t>(num_problems) * T, 0);
    out.grad_q.assign(static_cast<std::size_t>(num_problems) * D, 0.0f);

    // Exact port of wp_pose_metric.py:37-88,187-239 with identity metrics
    auto eval_metric = [&](const float* cur_p, const float* cur_q_wxyz, const float* g_p, const float* g_q_wxyz,
                           float& c_p, float& c_r, float& d_p, float& d_r, Vec3& grad_p, Vec3& grad_w) noexcept {
      const float dx = cur_p[0] - g_p[0];
      const float dy = cur_p[1] - g_p[1];
      const float dz = cur_p[2] - g_p[2];
      const float dp2 = std::max(dx * dx + dy * dy + dz * dz, 0.0f);
      d_p = std::sqrt(dp2);
      c_p = 0.5f * w_p * dp2;
      grad_p = Vec3{w_p * dx, w_p * dy, w_p * dz};
      if (d_p <= tol_p) {
        c_p = 0.0f;
        d_p = 0.0f;
        grad_p = Vec3{0.0f, 0.0f, 0.0f};
      }

      c_r = 0.0f;
      d_r = 0.0f;
      grad_w = Vec3{0.0f, 0.0f, 0.0f};
      if (w_r != 0.0f) {
        // q_cur * inv(q_goal) in xyzw (wp_pose_metric.py:72)
        const float cw = cur_q_wxyz[0], cx = cur_q_wxyz[1], cy = cur_q_wxyz[2], cz = cur_q_wxyz[3];
        const float gw = g_q_wxyz[0], gx = g_q_wxyz[1], gy = g_q_wxyz[2], gz = g_q_wxyz[3];
        const float g_norm2 = gw * gw + gx * gx + gy * gy + gz * gz;
        const float inv_g2 = g_norm2 > 0.0f ? (1.0f / g_norm2) : 0.0f;
        const float igw = gw * inv_g2;
        const float igx = -gx * inv_g2;
        const float igy = -gy * inv_g2;
        const float igz = -gz * inv_g2;

        float ex = cw * igx + cx * igw + cy * igz - cz * igy;
        float ey = cw * igy - cx * igz + cy * igw + cz * igx;
        float ez = cw * igz + cx * igy - cy * igx + cz * igw;
        float ew = cw * igw - cx * igx - cy * igy - cz * igz;
        const float e_norm = std::sqrt(ex * ex + ey * ey + ez * ez + ew * ew);
        if (e_norm > 0.0f) {
          const float inv_e = 1.0f / e_norm;
          ex *= inv_e;
          ey *= inv_e;
          ez *= inv_e;
          ew *= inv_e;
        }
        bool flip = (ew < 0.0f);
        if (ew == 0.0f) {
          if (ex != 0.0f) {
            flip = (ex < 0.0f);
          } else if (ey != 0.0f) {
            flip = (ey < 0.0f);
          } else if (ez != 0.0f) {
            flip = (ez < 0.0f);
          }
        }
        if (flip) {
          ex = -ex;
          ey = -ey;
          ez = -ez;
          ew = -ew;
        }
        const float erx = 2.0f * ex;
        const float ery = 2.0f * ey;
        const float erz = 2.0f * ez;
        const float dr2 = std::max(erx * erx + ery * ery + erz * erz, 0.0f);
        d_r = std::sqrt(dr2);
        c_r = w_r * dr2;
        const float gex = 2.0f * w_r * erx;
        const float gey = 2.0f * w_r * ery;
        const float gez = 2.0f * w_r * erz;
        // L = [ew, ez, -ey; -ez, ew, ex; ey, -ex, ew], grad_w = L^T * ge
        grad_w.x = ew * gex - ez * gey + ey * gez;
        grad_w.y = ez * gex + ew * gey - ex * gez;
        grad_w.z = -ey * gex + ex * gey + ew * gez;
        if (d_r <= tol_r) {
          c_r = 0.0f;
          d_r = 0.0f;
          grad_w = Vec3{0.0f, 0.0f, 0.0f};
        }
      }
    };

    for (int p = 0; p < num_problems; ++p) {
      const int batch_idx = p / S_seeds;
      float total_cost = 0.0f;
      float max_pe = 0.0f;
      float max_oe = 0.0f;
      float* gq = out.grad_q.data() + static_cast<std::size_t>(p) * D;

      for (int l = 0; l < T; ++l) {
        const std::size_t pose_idx = static_cast<std::size_t>(p) * T + static_cast<std::size_t>(l);
        const float* cur_p = tool_positions.data() + pose_idx * 3u;
        const float* cur_q = tool_quaternions_wxyz.data() + pose_idx * 4u;
        const std::size_t gs_base = (static_cast<std::size_t>(batch_idx) * T + static_cast<std::size_t>(l)) * G;

        int best_k = 0;
        float best_cost = std::numeric_limits<float>::infinity();
        float best_cp = 0.0f, best_cr = 0.0f, best_dp = 0.0f, best_dr = 0.0f;
        Vec3 best_gp{0.0f, 0.0f, 0.0f}, best_gw{0.0f, 0.0f, 0.0f};

        for (int k = 0; k < G; ++k) {
          const float* gp = goal_positions.data() + (gs_base + static_cast<std::size_t>(k)) * 3u;
          const float* gq_wxyz = goal_quaternions_wxyz.data() + (gs_base + static_cast<std::size_t>(k)) * 4u;
          float cp = 0.0f, cr = 0.0f, dp = 0.0f, dr = 0.0f;
          Vec3 grad_p{}, grad_w{};
          eval_metric(cur_p, cur_q, gp, gq_wxyz, cp, cr, dp, dr, grad_p, grad_w);
          const float tot = cp + cr;
          if (tot < best_cost) {
            best_cost = tot;
            best_k = k;
            best_cp = cp;
            best_cr = cr;
            best_dp = dp;
            best_dr = dr;
            best_gp = grad_p;
            best_gw = grad_w;
          }
        }

        out.selected_goalset_indices[pose_idx] = best_k;
        total_cost += best_cp + best_cr;
        max_pe = std::max(max_pe, best_dp);
        max_oe = std::max(max_oe, best_dr);

        const float* jac = tool_jacobians.data() + pose_idx * 6u * D;
        for (int j = 0; j < D; ++j) {
          const float lin = jac[0 * D + j] * best_gp.x + jac[1 * D + j] * best_gp.y + jac[2 * D + j] * best_gp.z;
          const float ang = jac[3 * D + j] * best_gw.x + jac[4 * D + j] * best_gw.y + jac[5 * D + j] * best_gw.z;
          gq[j] += lin + ang;
        }
      }
      out.costs[static_cast<std::size_t>(p)] = total_cost;
      out.position_errors[static_cast<std::size_t>(p)] = max_pe;
      out.orientation_errors[static_cast<std::size_t>(p)] = params.track_orientation ? max_oe : 0.0f;
    }
    return true;
  }

  bool compute_bound_cost(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      const BoundCostParams& params,
      BoundCostOutput& out,
      std::string& error_out) override {
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || q_batch.size() != static_cast<std::size_t>(batch_size) * D) {
      error_out = "Invalid q_batch size for compute_bound_cost";
      return false;
    }
    if (!params.retract_q.empty() && params.retract_q.size() != static_cast<std::size_t>(D)) {
      error_out = "Invalid retract_q size for compute_bound_cost";
      return false;
    }
    if (params.retract_q.empty() && params.cspace_target_weight > 0.0f &&
        artifact_.default_joint_position.size() != static_cast<std::size_t>(D)) {
      error_out = "Artifact missing default_joint_position for cspace_target_weight > 0";
      return false;
    }
    if (!params.cspace_target_dof_weight.empty() &&
        params.cspace_target_dof_weight.size() != static_cast<std::size_t>(D)) {
      error_out = "Invalid cspace_target_dof_weight size for compute_bound_cost";
      return false;
    }
    if (artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
      error_out = "Artifact missing joint_position_bounds";
      return false;
    }

    const float* lower = artifact_.joint_position_bounds.data();
    const float* upper = artifact_.joint_position_bounds.data() + D;
    const std::vector<float> zero_retract(static_cast<std::size_t>(D), 0.0f);
    const float* retract = !params.retract_q.empty()
                               ? params.retract_q.data()
                               : (artifact_.default_joint_position.size() == static_cast<std::size_t>(D)
                                      ? artifact_.default_joint_position.data()
                                      : zero_retract.data());

    out.costs.assign(static_cast<std::size_t>(batch_size), 0.0f);
    out.grad_q.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);

    for (int b = 0; b < batch_size; ++b) {
      float c_sum = 0.0f;
      const float* q = q_batch.data() + static_cast<std::size_t>(b) * D;
      float* g = out.grad_q.data() + static_cast<std::size_t>(b) * D;
      for (int j = 0; j < D; ++j) {
        const float full_range = upper[j] - lower[j];
        const float l_shrunk = lower[j] + params.activation_distance * full_range;
        const float u_shrunk = upper[j] - params.activation_distance * full_range;
        float cj = 0.0f;
        float gj = 0.0f;
        if (q[j] < l_shrunk) {
          const float delta = q[j] - l_shrunk;
          const float wv = params.bound_weight * delta;
          cj += 0.5f * wv * delta;
          gj += wv;
        } else if (q[j] > u_shrunk) {
          const float delta = q[j] - u_shrunk;
          const float wv = params.bound_weight * delta;
          cj += 0.5f * wv * delta;
          gj += wv;
        }
        if (params.cspace_target_weight > 0.0f) {
          const float dof_w = params.cspace_target_dof_weight.empty() ? 1.0f : params.cspace_target_dof_weight[j];
          const float wt = params.cspace_target_weight * dof_w;
          if (wt > 0.0f) {
            const float e = q[j] - retract[j];
            cj += wt * e * e;
            gj += 2.0f * wt * e;
          }
        }
        c_sum += cj;
        g[j] = gj;
      }
      out.costs[static_cast<std::size_t>(b)] = c_sum;
    }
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
      std::string& error_out) override {
    const int K = static_cast<int>(params.scales.size());
    if (batch_size <= 0 || opt_dim <= 0 || K <= 0 || K > TargetLimits::kMaxLineSearchProbes) {
      error_out = "Invalid dimensions for compute_line_search_step";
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
      error_out = "State or input buffer size mismatch in compute_line_search_step";
      return false;
    }

    state.selected_cost.resize(B);
    state.selected_action.resize(B * D);
    state.selected_gradient.resize(B * D);
    state.line_search_index.resize(B);
    state.line_search_status.resize(B);
    state.curvature_update_valid.resize(B);

    constexpr float kFp32Precision = 1.0e-6f;
    constexpr float kBacktrackFactor = 0.1f;
    const bool strong_wolfe = (params.mode == LineSearchMode::kStrongWolfe);
    const bool approx_wolfe = (params.mode == LineSearchMode::kApproxWolfe);

    for (std::size_t b = 0; b < B; ++b) {
      const float* dir = step_direction.data() + b * D;
      const float* exp_g = state.exploration_gradient.data() + b * D;
      float g0_dot_d = 0.0f;
      for (std::size_t j = 0; j < D; ++j) g0_dot_d += exp_g[j] * dir[j];

      int wolfe_id = -1;
      int armijo_id = -1;
      const float f0 = state.exploration_cost[b];

      for (int k = 0; k < K; ++k) {
        const float* gk = search_gradient.data() + (b * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * D;
        float gk_dot_d = 0.0f;
        for (std::size_t j = 0; j < D; ++j) gk_dot_d += gk[j] * dir[j];

        float alpha = params.scales[static_cast<std::size_t>(k)];
        if (params.backtracking) alpha *= state.beta[b];
        const float fk = search_cost[b * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)];

        bool armijo = (fk <= f0 + params.c_1 * alpha * g0_dot_d);
        if (params.backtracking) {
          armijo = armijo && std::isfinite(fk) && std::isfinite(gk_dot_d) && std::isfinite(g0_dot_d) &&
                   (g0_dot_d < 0.0f) && (fk < f0);
        }
        bool wolfe = false;
        if (strong_wolfe) {
          wolfe = armijo && (std::fabs(gk_dot_d) <= params.c_2 * std::fabs(g0_dot_d));
        } else {
          wolfe = armijo && (gk_dot_d >= params.c_2 * g0_dot_d);
        }
        if (armijo) armijo_id = k;
        if (wolfe) wolfe_id = k;
      }

      const bool has_wolfe = (wolfe_id >= 0);
      const bool has_armijo = (armijo_id >= 0);
      int selected_id = has_wolfe ? wolfe_id : -1;
      int exploration_id = -1;
      if (strong_wolfe) {
        exploration_id = selected_id;
      } else if (has_wolfe) {
        exploration_id = wolfe_id;
      } else if (has_armijo) {
        exploration_id = armijo_id;
      } else if (approx_wolfe && !params.backtracking) {
        exploration_id = (K > 1) ? 1 : 0;
      }
      if (params.backtracking) selected_id = exploration_id;

      const int status = (params.backtracking && exploration_id < 0)
                             ? static_cast<int>(LineSearchStatus::kBacktrack)
                             : has_wolfe ? static_cast<int>(LineSearchStatus::kWolfe)
                                         : (has_armijo ? static_cast<int>(LineSearchStatus::kArmijo)
                                                       : (exploration_id >= 0
                                                              ? static_cast<int>(LineSearchStatus::kFallback)
                                                              : static_cast<int>(LineSearchStatus::kBaseline)));
      state.curvature_update_valid[b] = (exploration_id >= 0) ? 1u : 0u;
      if (params.backtracking) {
        state.beta[b] = (exploration_id < 0) ? (state.beta[b] * kBacktrackFactor) : 1.0f;
      }
      state.line_search_index[b] = exploration_id;
      state.line_search_status[b] = status;

      const float exp_cost_val =
          (exploration_id >= 0) ? search_cost[b * static_cast<std::size_t>(K) + static_cast<std::size_t>(exploration_id)] : f0;
      const float sel_cost_val =
          (selected_id >= 0) ? search_cost[b * static_cast<std::size_t>(K) + static_cast<std::size_t>(selected_id)] : f0;
      state.exploration_cost[b] = exp_cost_val;
      state.selected_cost[b] = sel_cost_val;

      const std::int32_t cur_iter = state.current_iteration[b] + 1;
      std::int32_t best_iter = state.best_iteration[b];
      const float cost_delta = state.best_cost[b] - sel_cost_val;
      const float cost_rel = cost_delta / (state.best_cost[b] + kFp32Precision);
      const bool update_best =
          (cost_delta > params.cost_delta_threshold) && (cost_rel > params.cost_relative_threshold);
      if (update_best) {
        best_iter = cur_iter;
        state.best_cost[b] = sel_cost_val;
      }
      state.current_iteration[b] = cur_iter;
      state.best_iteration[b] = best_iter;
      state.converged[b] = (best_iter + params.convergence_iteration < cur_iter) ? 1u : 0u;

      if (selected_id >= 0) {
        const std::size_t cand_off = (b * static_cast<std::size_t>(K) + static_cast<std::size_t>(selected_id)) * D;
        for (std::size_t j = 0; j < D; ++j) {
          const float a = search_action[cand_off + j];
          const float g = search_gradient[cand_off + j];
          state.exploration_action[b * D + j] = a;
          state.exploration_gradient[b * D + j] = g;
          state.selected_action[b * D + j] = a;
          state.selected_gradient[b * D + j] = g;
          if (update_best) state.best_action[b * D + j] = a;
        }
      } else {
        for (std::size_t j = 0; j < D; ++j) {
          const float ba = state.exploration_action[b * D + j];
          const float bg = state.exploration_gradient[b * D + j];
          state.selected_action[b * D + j] = ba;
          state.selected_gradient[b * D + j] = bg;
          if (update_best) state.best_action[b * D + j] = ba;
          if (exploration_id >= 0) {
            const std::size_t exp_off =
                (b * static_cast<std::size_t>(K) + static_cast<std::size_t>(exploration_id)) * D;
            state.exploration_action[b * D + j] = search_action[exp_off + j];
            state.exploration_gradient[b * D + j] = search_gradient[exp_off + j];
          }
        }
      }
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
      std::string& error_out) override {
    const int M = params.history_m;
    const int K = static_cast<int>(params.candidate_scales.size());
    if (batch_size <= 0 || opt_dim <= 0 || M <= 0 || M > TargetLimits::kMaxLbfgsHistory ||
        K <= 0 || K > TargetLimits::kMaxLineSearchProbes) {
      error_out = "Invalid dimensions for compute_lbfgs_step";
      return false;
    }
    const std::size_t B = static_cast<std::size_t>(batch_size);
    const std::size_t D = static_cast<std::size_t>(opt_dim);
    if (q.size() != B * D || grad_q.size() != B * D || curvature_update_allowed.size() != B ||
        line_search_status.size() != B || beta.size() != B || state.rho_buffer.size() != static_cast<std::size_t>(M) * B ||
        state.y_buffer.size() != static_cast<std::size_t>(M) * B * D ||
        state.s_buffer.size() != static_cast<std::size_t>(M) * B * D || state.x_0.size() != B * D ||
        state.grad_0.size() != B * D || state.history_head.size() != B || state.history_count.size() != B ||
        (params.scale_step && params.step_max.size() != D)) {
      error_out = "Buffer size mismatch in compute_lbfgs_step";
      return false;
    }

    for (std::size_t b = 0; b < B; ++b) {
      if (state.history_head[b] < 0 || state.history_head[b] >= M ||
          state.history_count[b] < 0 || state.history_count[b] > M) {
        error_out = "Invalid history_head or history_count in compute_lbfgs_step";
        return false;
      }
    }

    state.step_direction.resize(B * D);
    state.candidates.resize(B * static_cast<std::size_t>(K) * D);

    std::vector<float> alpha_buf(static_cast<std::size_t>(M), 0.0f);
    std::vector<float> work(D, 0.0f);

    for (std::size_t b = 0; b < B; ++b) {
      if (line_search_status[b] == static_cast<std::int32_t>(LineSearchStatus::kBacktrack)) {
        const float mult = beta[b];
        for (int k = 0; k < K; ++k) {
          const float scale = mult * params.candidate_scales[static_cast<std::size_t>(k)];
          for (std::size_t j = 0; j < D; ++j) {
            state.candidates[(b * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * D + j] =
                q[b * D + j] + scale * state.step_direction[b * D + j];
          }
        }
        continue;
      }

      const int head = state.history_head[b];
      const int prev_count = state.history_count[b];
      float ys = 0.0f;
      for (std::size_t j = 0; j < D; ++j) {
        const float y = grad_q[b * D + j] - state.grad_0[b * D + j];
        const float s = q[b * D + j] - state.x_0[b * D + j];
        ys += y * s;
      }
      const float rho = (ys != 0.0f) ? (1.0f / ys) : std::numeric_limits<float>::infinity();
      const bool pair_valid = (curvature_update_allowed[b] != 0u) && (ys > 0.0f) && std::isfinite(ys) &&
                              (rho > 0.0f) && std::isfinite(rho);
      if (pair_valid) {
        state.rho_buffer[static_cast<std::size_t>(head) * B + b] = rho;
      }

      const std::size_t hist_base = (static_cast<std::size_t>(head) * B + b) * D;
      for (std::size_t j = 0; j < D; ++j) {
        const float g_val = grad_q[b * D + j];
        const float p_val = q[b * D + j];
        if (pair_valid) {
          state.y_buffer[hist_base + j] = g_val - state.grad_0[b * D + j];
          state.s_buffer[hist_base + j] = p_val - state.x_0[b * D + j];
        }
        state.grad_0[b * D + j] = g_val;
        state.x_0[b * D + j] = p_val;
        work[j] = g_val;
      }

      const int active_count = pair_valid ? std::min(prev_count + 1, M) : prev_count;
      int newest = pair_valid ? head : (head - 1);
      if (newest < 0) newest += M;
      const int first_logical = M - active_count;
      int oldest = newest - active_count + 1;
      if (oldest < 0) oldest += M;

      // Loop 1: newest -> oldest
      for (int off = 0; off < active_count; ++off) {
        const int logical = M - 1 - off;
        int phys = newest - off;
        if (phys < 0) phys += M;
        const std::size_t p_base = (static_cast<std::size_t>(phys) * B + b) * D;
        float dot = 0.0f;
        for (std::size_t j = 0; j < D; ++j) dot += work[j] * state.s_buffer[p_base + j];
        const float a = dot * state.rho_buffer[static_cast<std::size_t>(phys) * B + b];
        alpha_buf[static_cast<std::size_t>(logical)] = a;
        for (std::size_t j = 0; j < D; ++j) work[j] -= a * state.y_buffer[p_base + j];
      }

      // Initial Hessian scaling H0 = gamma * I
      float gamma = params.epsilon;
      if (active_count > 0) {
        const std::size_t n_base = (static_cast<std::size_t>(newest) * B + b) * D;
        float ss = 0.0f;
        float yy = 0.0f;
        for (std::size_t j = 0; j < D; ++j) {
          const float s = state.s_buffer[n_base + j];
          const float y = state.y_buffer[n_base + j];
          if (params.use_geometric_scaling) ss += s * s;
          yy += y * y;
        }
        if (params.use_geometric_scaling) {
          gamma = (yy > 0.0f) ? std::sqrt(ss / yy) : std::numeric_limits<float>::infinity();
        } else {
          const float n_rho = state.rho_buffer[static_cast<std::size_t>(newest) * B + b];
          gamma = (n_rho * yy > 0.0f) ? (1.0f / (n_rho * yy)) : std::numeric_limits<float>::infinity();
        }
      }
      if (params.stable_mode && (gamma <= 0.0f || !std::isfinite(gamma))) {
        gamma = params.epsilon;
      }
      if (gamma < 0.0f) gamma = 0.0f;
      for (std::size_t j = 0; j < D; ++j) work[j] *= gamma;

      // Loop 2: oldest -> newest
      int phys = oldest;
      for (int off = 0; off < active_count; ++off) {
        const int logical = first_logical + off;
        const std::size_t p_base = (static_cast<std::size_t>(phys) * B + b) * D;
        float dot = 0.0f;
        for (std::size_t j = 0; j < D; ++j) dot += work[j] * state.y_buffer[p_base + j];
        const float b_coeff = dot * state.rho_buffer[static_cast<std::size_t>(phys) * B + b];
        const float coeff = alpha_buf[static_cast<std::size_t>(logical)] - b_coeff;
        for (std::size_t j = 0; j < D; ++j) work[j] += coeff * state.s_buffer[p_base + j];
        ++phys;
        if (phys == M) phys = 0;
      }

      float dir_scale = 1.0f;
      if (params.scale_step) {
        float max_ratio = 0.0f;
        for (std::size_t j = 0; j < D; ++j) {
          if (params.step_max[j] > 0.0f) {
            max_ratio = std::max(max_ratio, std::fabs(work[j]) / params.step_max[j]);
          }
        }
        dir_scale = std::max(1.0f, max_ratio);
      }
      for (std::size_t j = 0; j < D; ++j) {
        state.step_direction[b * D + j] = -work[j] / dir_scale;
      }

      if (pair_valid) {
        int next_head = head + 1;
        if (next_head == M) next_head = 0;
        state.history_head[b] = next_head;
        state.history_count[b] = active_count;
      }

      const float mult = beta[b];
      for (int k = 0; k < K; ++k) {
        const float scale = mult * params.candidate_scales[static_cast<std::size_t>(k)];
        for (std::size_t j = 0; j < D; ++j) {
          state.candidates[(b * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) * D + j] =
              q[b * D + j] + scale * state.step_direction[b * D + j];
        }
      }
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
      std::string& error_out) override {
    const int D = artifact_.num_dof;
    const int T = artifact_.num_tool_frames;
    const int K = static_cast<int>(config.line_search_scales.size());
    const int M = config.lbfgs_history_m;
    if (batch_size <= 0 || num_seeds <= 0 || num_goalset <= 0 || D <= 0 || T <= 0 ||
        K <= 0 || K > TargetLimits::kMaxLineSearchProbes || M <= 0 || M > TargetLimits::kMaxLbfgsHistory ||
        config.lbfgs_iterations < 0) {
      error_out = "Invalid parameters for solve_ik_lbfgs_loop";
      return false;
    }
    const int P = batch_size * num_seeds;
    if (seed_q.size() != static_cast<std::size_t>(P) * D ||
        goal_positions.size() != static_cast<std::size_t>(batch_size) * T * num_goalset * 3u ||
        goal_quaternions_wxyz.size() != static_cast<std::size_t>(batch_size) * T * num_goalset * 4u ||
        artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
      error_out = "Input buffer or artifact bounds size mismatch in solve_ik_lbfgs_loop";
      return false;
    }
    if (!sphere_collision_mask.empty() &&
        sphere_collision_mask.size() != static_cast<std::size_t>(artifact_.num_spheres)) {
      error_out = "sphere_collision_mask size mismatch in solve_ik_lbfgs_loop";
      return false;
    }

    SceneRuntime empty_scene;
    const SceneRuntime& active_scene = (scene != nullptr) ? *scene : empty_scene;

    PoseCostParams pose_params{};
    pose_params.position_weight = config.position_weight;
    pose_params.orientation_weight = config.orientation_weight;
    pose_params.track_orientation = track_orientation;
    pose_params.num_goalset = num_goalset;

    BoundCostParams bound_params{};
    bound_params.bound_weight = config.bound_weight;
    bound_params.activation_distance = config.bound_activation_distance;
    bound_params.cspace_target_weight = config.cspace_target_weight;
    bound_params.cspace_target_dof_weight = config.cspace_target_dof_weight;

    std::vector<float> zero_tool_pos;
    std::vector<float> zero_tool_quat;
    RolloutStepOutput ro{};
    PoseCostOutput pose_out{};
    BoundCostOutput bound_out{};
    const float sc_w = config.check_self_collision ? config.self_collision_weight : 0.0f;

    auto eval_ik_rollout = [&](const std::vector<float>& q_in, std::int32_t n_eval, std::int32_t seeds_per_goal,
                               std::vector<float>& total_cost, std::vector<float>& total_grad) -> bool {
      pose_params.num_seeds = seeds_per_goal;
      const std::size_t zpos_sz = static_cast<std::size_t>(n_eval) * artifact_.num_tool_frames * 3u;
      const std::size_t zquat_sz = static_cast<std::size_t>(n_eval) * artifact_.num_tool_frames * 4u;
      if (zero_tool_pos.size() != zpos_sz) zero_tool_pos.assign(zpos_sz, 0.0f);
      if (zero_tool_quat.size() != zquat_sz) zero_tool_quat.assign(zquat_sz, 0.0f);

      if (!compute_rollout_step(
              q_in, n_eval, active_scene, sc_w, SelfCollisionMode::kMax, config.scene_collision_weight,
              config.optimizer_collision_activation_distance, zero_tool_pos, zero_tool_quat, sphere_collision_mask,
              ro, error_out)) {
        return false;
      }

      if (!compute_pose_cost(
              ro.kinematics.tool_positions, ro.kinematics.tool_quaternions_wxyz, ro.kinematics.tool_jacobians,
              goal_positions, goal_quaternions_wxyz, n_eval, pose_params, pose_out, error_out)) {
        return false;
      }

      if (!compute_bound_cost(q_in, n_eval, bound_params, bound_out, error_out)) {
        return false;
      }

      total_cost.resize(static_cast<std::size_t>(n_eval));
      total_grad.resize(static_cast<std::size_t>(n_eval) * D);
      for (int i = 0; i < n_eval; ++i) {
        total_cost[static_cast<std::size_t>(i)] =
            pose_out.costs[static_cast<std::size_t>(i)] + ro.self_collision_distances[static_cast<std::size_t>(i)] +
            ro.scene_collision_distances[static_cast<std::size_t>(i)] + bound_out.costs[static_cast<std::size_t>(i)];
        for (int j = 0; j < D; ++j) {
          const std::size_t idx = static_cast<std::size_t>(i) * D + static_cast<std::size_t>(j);
          total_grad[idx] = pose_out.grad_q[idx] + bound_out.grad_q[idx] + ro.grad_q[idx];
        }
      }
      return true;
    };

    // 1. Initial rollout at seed_q
    std::vector<float> seed_cost;
    std::vector<float> seed_grad;
    if (!eval_ik_rollout(seed_q, P, num_seeds, seed_cost, seed_grad)) return false;

    if (config.lbfgs_iterations == 0) {
      out.best_action = seed_q;
      out.best_cost = seed_cost;
      return true;
    }

    // 2. Prepare L-BFGS initial state & step_max (export_robot_aot.py:1042-1044)
    LbfgsParams lbfgs_params{};
    lbfgs_params.history_m = M;
    lbfgs_params.epsilon = config.lbfgs_epsilon;
    lbfgs_params.stable_mode = config.lbfgs_stable_mode;
    lbfgs_params.use_geometric_scaling = config.lbfgs_use_geometric_scaling;
    lbfgs_params.scale_step = config.lbfgs_scale_step;
    lbfgs_params.candidate_scales = config.line_search_scales;
    lbfgs_params.step_max.resize(static_cast<std::size_t>(D));
    for (int j = 0; j < D; ++j) {
      const float range = std::fabs(artifact_.joint_position_bounds[D + j] - artifact_.joint_position_bounds[j]);
      lbfgs_params.step_max[static_cast<std::size_t>(j)] = config.lbfgs_step_scale * range;
    }

    LineSearchParams ls_params{};
    ls_params.mode = config.line_search_mode;
    ls_params.backtracking = config.line_search_backtracking;
    ls_params.c_1 = config.line_search_c1;
    ls_params.c_2 = config.line_search_c2;
    ls_params.convergence_iteration = config.convergence_iteration;
    ls_params.cost_delta_threshold = config.cost_delta_threshold;
    ls_params.cost_relative_threshold = config.cost_relative_threshold;
    ls_params.scales = config.line_search_scales;

    LineSearchState ls_state{};
    ls_state.best_cost = seed_cost;
    ls_state.best_action = seed_q;
    ls_state.best_iteration.assign(static_cast<std::size_t>(P), 1);
    ls_state.current_iteration.assign(static_cast<std::size_t>(P), 1);
    ls_state.converged.assign(static_cast<std::size_t>(P), 0u);
    ls_state.exploration_cost = seed_cost;
    ls_state.exploration_action = seed_q;
    ls_state.exploration_gradient = seed_grad;
    ls_state.line_search_status.assign(static_cast<std::size_t>(P), 0);
    ls_state.curvature_update_valid.assign(static_cast<std::size_t>(P), 0u);
    ls_state.beta.assign(static_cast<std::size_t>(P), 1.0f);

    LbfgsState lbfgs_state{};
    lbfgs_state.step_direction.assign(static_cast<std::size_t>(P) * D, 0.0f);
    lbfgs_state.candidates.assign(static_cast<std::size_t>(P) * K * D, 0.0f);
    lbfgs_state.rho_buffer.assign(static_cast<std::size_t>(M) * P, 0.0f);
    lbfgs_state.y_buffer.assign(static_cast<std::size_t>(M) * P * D, 0.0f);
    lbfgs_state.s_buffer.assign(static_cast<std::size_t>(M) * P * D, 0.0f);
    lbfgs_state.x_0 = seed_q;
    lbfgs_state.grad_0 = seed_grad;
    lbfgs_state.history_head.assign(static_cast<std::size_t>(P), 0);
    lbfgs_state.history_count.assign(static_cast<std::size_t>(P), 0);

    // Initial steepest descent direction + candidates (kernels/lbfgs.py:56-75,98-115)
    for (int p = 0; p < P; ++p) {
      float dir_scale = 1.0f;
      for (int j = 0; j < D; ++j) {
        const float raw = -config.lbfgs_initial_step_scale * seed_grad[static_cast<std::size_t>(p) * D + j];
        const float smax = lbfgs_params.step_max[static_cast<std::size_t>(j)];
        if (smax > 0.0f) dir_scale = std::max(dir_scale, std::fabs(raw) / smax);
      }
      for (int j = 0; j < D; ++j) {
        const std::size_t idx = static_cast<std::size_t>(p) * D + static_cast<std::size_t>(j);
        lbfgs_state.step_direction[idx] = -config.lbfgs_initial_step_scale * seed_grad[idx] / dir_scale;
      }
      for (int k = 0; k < K; ++k) {
        const float sc = config.line_search_scales[static_cast<std::size_t>(k)];
        for (int j = 0; j < D; ++j) {
          lbfgs_state.candidates[(static_cast<std::size_t>(p) * K + k) * D + j] =
              seed_q[static_cast<std::size_t>(p) * D + j] + sc * lbfgs_state.step_direction[static_cast<std::size_t>(p) * D + j];
        }
      }
    }

    // 3. L-BFGS main loop
    std::vector<float> search_cost;
    std::vector<float> search_grad;
    for (int iter = 0; iter < config.lbfgs_iterations; ++iter) {
      if (!eval_ik_rollout(lbfgs_state.candidates, P * K, num_seeds * K, search_cost, search_grad)) {
        return false;
      }
      if (!compute_line_search_step(
              search_cost, lbfgs_state.candidates, search_grad, lbfgs_state.step_direction, P, D, ls_params, ls_state,
              error_out)) {
        return false;
      }
      if (!compute_lbfgs_step(
              ls_state.exploration_action, ls_state.exploration_gradient, ls_state.curvature_update_valid,
              ls_state.line_search_status, ls_state.beta, P, D, lbfgs_params, lbfgs_state, error_out)) {
        return false;
      }
    }

    out.best_action = std::move(ls_state.best_action);
    out.best_cost = std::move(ls_state.best_cost);
    return true;
  }

  bool compute_bspline_forward(
      const std::vector<float>& u_knots,
      const std::vector<float>& start_pos,
      const std::vector<float>& start_vel,
      const std::vector<float>& start_acc,
      const std::vector<float>& start_jerk,
      const std::vector<float>& goal_pos,
      const std::vector<float>& goal_vel,
      const std::vector<float>& goal_acc,
      const std::vector<float>& goal_jerk,
      const std::vector<std::int32_t>& start_idx,
      const std::vector<std::int32_t>& goal_idx,
      const std::vector<float>& traj_dt,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const BSplineForwardParams& params,
      BSplineForwardOutput& out,
      std::string& error_out) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    if (params.degree != 3 || B <= 0 || K <= 0 || H <= 1 || D <= 0) {
      error_out = "compute_bspline_forward: invalid dimensions or unsupported degree (expected 3)";
      return false;
    }
    const std::size_t expected_u = static_cast<std::size_t>(B) * K * D;
    if (u_knots.size() != expected_u || start_idx.size() != static_cast<std::size_t>(B) ||
        goal_idx.size() != static_cast<std::size_t>(B)) {
      error_out = "compute_bspline_forward: input buffer size mismatch";
      return false;
    }
    const std::size_t out_sz = static_cast<std::size_t>(B) * H * D;
    out.position.assign(out_sz, 0.0f);
    out.velocity.assign(out_sz, 0.0f);
    out.acceleration.assign(out_sz, 0.0f);
    out.jerk.assign(out_sz, 0.0f);
    out.out_dt.assign(static_cast<std::size_t>(B), 0.0f);

    const std::int32_t horizon = H - 1;
    const std::int32_t padded_n_knots = K + 4;
    const std::int32_t interp_steps = horizon / padded_n_knots;
    constexpr float c_pos[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    constexpr float c_vel[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    constexpr float c_acc[4] = {1.0f / 3.0f, -1.0f / 6.0f, 1.0f / 3.0f, 11.0f / 6.0f};
    constexpr float c_jerk[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    constexpr float inv6 = 1.0f / 6.0f;

    for (std::int32_t b = 0; b < B; ++b) {
      const std::int32_t b_off = start_idx[b];
      const std::int32_t g_off = goal_idx[b];
      if (b_off < 0 || g_off < 0 ||
          static_cast<std::size_t>(g_off) >= traj_dt.size() ||
          static_cast<std::size_t>(g_off) >= use_implicit_goal.size() ||
          static_cast<std::size_t>((b_off + 1) * D) > start_pos.size() ||
          static_cast<std::size_t>((g_off + 1) * D) > goal_pos.size()) {
        error_out = "compute_bspline_forward: index out of bounds";
        return false;
      }
      const float interpolated_dt = traj_dt[g_off];
      const bool use_implicit = (use_implicit_goal[g_off] != 0u);
      const float knot_dt = std::max(interpolated_dt, 1.0e-6f) * static_cast<float>(interp_steps);
      const float knot_dt2 = knot_dt * knot_dt;
      const float knot_dt3 = knot_dt2 * knot_dt;
      out.out_dt[b] = interpolated_dt;

      for (std::int32_t h = 0; h < H; ++h) {
        std::int32_t knot_idx = (interp_steps > 0) ? (h / interp_steps) : 0;
        std::int32_t h_local = h;
        if (knot_idx >= padded_n_knots) {
          knot_idx = padded_n_knots - 1;
          h_local = -1;
        }
        float t = (interp_steps > 0)
            ? (static_cast<float>(h) / static_cast<float>(interp_steps)) - static_cast<float>(h / interp_steps)
            : 0.0f;
        if (h_local < 0) t = 1.0f;

        const float t2 = t * t;
        const float t3 = t2 * t;
        const float b0 = (-t3 + 3.0f * t2 - 3.0f * t + 1.0f) * inv6;
        const float b1 = (3.0f * t3 - 6.0f * t2 + 4.0f) * inv6;
        const float b2 = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) * inv6;
        const float b3 = t3 * inv6;
        const float v0 = (-3.0f * t2 + 6.0f * t - 3.0f) * inv6;
        const float v1 = (9.0f * t2 - 12.0f * t) * inv6;
        const float v2 = (-9.0f * t2 + 6.0f * t + 3.0f) * inv6;
        const float v3 = (3.0f * t2) * inv6;
        const float a0 = 1.0f - t;
        const float a1 = 3.0f * t - 2.0f;
        const float a2 = -3.0f * t + 1.0f;
        const float a3 = t;

        const bool req_start = (knot_idx < 4);
        const bool req_goal = use_implicit ? (knot_idx > K - 1) : (knot_idx > K);
        const std::int32_t start_knot_idx = knot_idx - 4;

        for (std::int32_t d = 0; d < D; ++d) {
          float knots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          for (std::int32_t i = 0; i < 4; ++i) {
            const std::int32_t src = start_knot_idx + i;
            if (src >= 0 && src < K) {
              knots[i] = u_knots[(b * K + src) * D + d];
            }
          }
          float cp = 0.0f, cv = 0.0f, ca = 0.0f, cj = 0.0f;
          if (req_start || req_goal) {
            const std::int32_t ci = (req_start ? b_off : g_off) * D + d;
            if (req_start) {
              cp = start_pos[ci];
              cv = start_vel.empty() ? 0.0f : start_vel[ci];
              ca = start_acc.empty() ? 0.0f : start_acc[ci];
              cj = start_jerk.empty() ? 0.0f : start_jerk[ci];
            } else {
              cp = goal_pos[ci];
              cv = goal_vel.empty() ? 0.0f : goal_vel[ci];
              ca = goal_acc.empty() ? 0.0f : goal_acc[ci];
              cj = goal_jerk.empty() ? 0.0f : goal_jerk[ci];
            }
          }
          float pos_offset = 0.0f;
          if (req_start || (req_goal && use_implicit)) {
            pos_offset = cp;
            cp = 0.0f;
            for (int i = 0; i < 4; ++i) knots[i] -= pos_offset;
          }
          if (req_start || req_goal) {
            float fk[4];
            for (int i = 0; i < 4; ++i) {
              fk[i] = c_pos[i] * cp + c_vel[i] * cv * knot_dt + c_acc[i] * ca * knot_dt2 + c_jerk[i] * cj * knot_dt3;
            }
            if (req_start) {
              const int loop_sz = 4 - knot_idx;
              for (int i = 0; i < loop_sz; ++i) knots[i] = fk[knot_idx + i];
            } else if (use_implicit) {
              const int loop_sz = knot_idx - K + 1;
              const int start_tgt = 4 - loop_sz;
              for (int i = 0; i < loop_sz; ++i) knots[start_tgt + i] = fk[i];
            } else {
              const int loop_sz = knot_idx - K;
              const float src_val = knots[4 - loop_sz - 1];
              for (int i = 0; i < loop_sz; ++i) knots[4 - i - 1] = src_val;
            }
          }
          const std::size_t out_i = (static_cast<std::size_t>(b) * H + h) * D + d;
          out.position[out_i] = pos_offset + (knots[0] * b0 + knots[1] * b1 + knots[2] * b2 + knots[3] * b3);
          out.velocity[out_i] = (knots[0] * v0 + knots[1] * v1 + knots[2] * v2 + knots[3] * v3) / knot_dt;
          out.acceleration[out_i] = (knots[0] * a0 + knots[1] * a1 + knots[2] * a2 + knots[3] * a3) / knot_dt2;
          out.jerk[out_i] = (-knots[0] + 3.0f * knots[1] - 3.0f * knots[2] + knots[3]) / knot_dt3;
        }
      }
    }
    return true;
  }

  bool compute_bspline_backward(
      const std::vector<float>& grad_pos,
      const std::vector<float>& grad_vel,
      const std::vector<float>& grad_acc,
      const std::vector<float>& grad_jerk,
      const std::vector<float>& coll_joint_grad,
      const std::vector<float>& effort_grad_pos,
      const std::vector<float>& effort_grad_vel,
      const std::vector<float>& effort_grad_acc,
      const std::vector<float>& traj_dt,
      const std::vector<std::int32_t>& dt_idx,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const BSplineBackwardParams& params,
      BSplineBackwardOutput& out,
      std::string& error_out) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    if (params.degree != 3 || B <= 0 || K <= 0 || H <= 1 || D <= 0) {
      error_out = "compute_bspline_backward: invalid dimensions";
      return false;
    }
    const std::size_t state_sz = static_cast<std::size_t>(B) * H * D;
    if (grad_pos.size() != state_sz || grad_vel.size() != state_sz ||
        grad_acc.size() != state_sz || grad_jerk.size() != state_sz ||
        dt_idx.size() != static_cast<std::size_t>(B)) {
      error_out = "compute_bspline_backward: input buffer size mismatch";
      return false;
    }
    const bool use_coll = !coll_joint_grad.empty();
    if (use_coll && coll_joint_grad.size() != state_sz) {
      error_out = "compute_bspline_backward: coll_joint_grad size mismatch";
      return false;
    }
    if (params.use_effort &&
        (effort_grad_pos.size() != state_sz || effort_grad_vel.size() != state_sz ||
         effort_grad_acc.size() != state_sz)) {
      error_out = "compute_bspline_backward: effort grad size mismatch";
      return false;
    }

    out.grad_knots.assign(static_cast<std::size_t>(B) * K * D, 0.0f);
    const std::int32_t horizon = H - 1;
    const std::int32_t padded_n_knots = K + 4;
    const std::int32_t interp_steps = horizon / padded_n_knots;
    const std::int32_t extended_horizon = padded_n_knots * interp_steps;
    constexpr float inv6 = 1.0f / 6.0f;

    for (std::int32_t b = 0; b < B; ++b) {
      const std::int32_t dt_off = dt_idx[b];
      if (dt_off < 0 || static_cast<std::size_t>(dt_off) >= traj_dt.size() ||
          static_cast<std::size_t>(dt_off) >= use_implicit_goal.size()) {
        error_out = "compute_bspline_backward: dt_idx out of bounds";
        return false;
      }
      const bool use_goal = (use_implicit_goal[dt_off] != 0u);
      const float knot_dt = std::max(traj_dt[dt_off], 1.0e-6f) * static_cast<float>(interp_steps);
      const float knot_dt2 = knot_dt * knot_dt;
      const float knot_dt3 = knot_dt2 * knot_dt;

      for (std::int32_t k = 0; k < K; ++k) {
        const bool implicit_boundary = use_goal && (k >= K - 1);
        const bool replicate_last = (!use_goal) && (k == K - 1);
        for (std::int32_t d = 0; d < D; ++d) {
          const std::size_t addr_offset = static_cast<std::size_t>(b) * H * D + d;
          float total = 0.0f;
          for (std::int32_t interp_idx = 0; interp_idx < interp_steps; ++interp_idx) {
            float gp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float gj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const std::int32_t h_offset = (k + 1) * interp_steps + interp_idx;
            for (int i = 0; i < 4; ++i) {
              const std::int32_t oh = h_offset + i * interp_steps;
              if (oh < extended_horizon && !implicit_boundary) {
                const std::size_t addr = addr_offset + static_cast<std::size_t>(oh) * D;
                float pv = grad_pos[addr];
                float vv = grad_vel[addr];
                float av = grad_acc[addr];
                float jv = grad_jerk[addr];
                if (use_coll) pv += coll_joint_grad[addr];
                if (params.use_effort) {
                  pv += effort_grad_pos[addr];
                  vv += effort_grad_vel[addr];
                  av += effort_grad_acc[addr];
                }
                gp[i] = pv;
                gv[i] = vv;
                ga[i] = av;
                gj[i] = jv;
              }
            }
            if (replicate_last) {
              for (int i = 1; i < 4; ++i) {
                for (int x = 0; x < i; ++x) {
                  gp[x] += gp[i];
                  gv[x] += gv[i];
                  ga[x] += ga[i];
                  gj[x] += gj[i];
                }
              }
              if (interp_idx == 0) {
                const std::size_t taddr = addr_offset + static_cast<std::size_t>(horizon) * D;
                float tp = grad_pos[taddr];
                if (use_coll) tp += coll_joint_grad[taddr];
                if (params.use_effort) tp += effort_grad_pos[taddr];
                for (int x = 0; x < 4; ++x) gp[x] += tp;
              }
            }
            const std::int32_t h_ref = (k + 3) * interp_steps + interp_idx;
            const float t = (interp_steps > 0)
                ? (static_cast<float>(h_ref) / static_cast<float>(interp_steps)) - static_cast<float>(h_ref / interp_steps)
                : 0.0f;
            const float t2 = t * t;
            const float t3 = t2 * t;
            const float b_arr[4] = {
                (-t3 + 3.0f * t2 - 3.0f * t + 1.0f) * inv6,
                (3.0f * t3 - 6.0f * t2 + 4.0f) * inv6,
                (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) * inv6,
                t3 * inv6};
            const float v_arr[4] = {
                (-3.0f * t2 + 6.0f * t - 3.0f) * inv6,
                (9.0f * t2 - 12.0f * t) * inv6,
                (-9.0f * t2 + 6.0f * t + 3.0f) * inv6,
                (3.0f * t2) * inv6};
            const float a_arr[4] = {1.0f - t, 3.0f * t - 2.0f, -3.0f * t + 1.0f, t};
            const float j_arr[4] = {-1.0f, 3.0f, -3.0f, 1.0f};
            float sp = 0.0f, sv = 0.0f, sa = 0.0f, sj = 0.0f;
            for (int i = 0; i < 4; ++i) {
              const int bi = 3 - i;
              sp += gp[i] * b_arr[bi];
              sv += gv[i] * v_arr[bi];
              sa += ga[i] * a_arr[bi];
              sj += gj[i] * j_arr[bi];
            }
            total += sp + (sv / knot_dt) + (sa / knot_dt2) + (sj / knot_dt3);
          }
          out.grad_knots[(static_cast<std::size_t>(b) * K + k) * D + d] = total;
        }
      }
    }
    return true;
  }

  bool compute_bspline_time_scaled_dt(
      const std::vector<float>& u_knots,
      const std::vector<float>& start_pos,
      const std::vector<float>& start_vel,
      const std::vector<float>& start_acc,
      const std::vector<float>& start_jerk,
      const std::vector<float>& goal_pos,
      const std::vector<float>& goal_vel,
      const std::vector<float>& goal_acc,
      const std::vector<float>& goal_jerk,
      const std::vector<std::int32_t>& start_idx,
      const std::vector<std::int32_t>& goal_idx,
      const std::vector<float>& traj_dt,
      const std::vector<std::uint32_t>& use_implicit_goal,
      const std::vector<float>& max_velocity,
      const std::vector<float>& max_acceleration,
      const std::vector<float>& max_jerk,
      const BSplineTimeScaledDtParams& params,
      std::vector<float>& out_dt_per_step,
      std::string& error_out) override {
    const std::int32_t D = artifact_.num_dof;
    if (max_velocity.size() != static_cast<std::size_t>(D) ||
        max_acceleration.size() != static_cast<std::size_t>(D) ||
        max_jerk.size() != static_cast<std::size_t>(D)) {
      error_out = "compute_bspline_time_scaled_dt: max derivative limit size mismatch";
      return false;
    }
    BSplineForwardParams fwd_p;
    fwd_p.batch_size = params.batch_size;
    fwd_p.num_knots = params.num_knots;
    fwd_p.degree = params.degree;
    fwd_p.interpolation_steps = params.interpolation_steps;
    fwd_p.padded_horizon = params.padded_horizon;
    BSplineForwardOutput fwd;
    if (!compute_bspline_forward(
            u_knots, start_pos, start_vel, start_acc, start_jerk,
            goal_pos, goal_vel, goal_acc, goal_jerk,
            start_idx, goal_idx, traj_dt, use_implicit_goal, fwd_p, fwd, error_out)) {
      return false;
    }
    const std::int32_t B = params.batch_size;
    const std::int32_t H = params.padded_horizon;
    out_dt_per_step.assign(static_cast<std::size_t>(B) * H, 0.0f);
    for (std::int32_t b = 0; b < B; ++b) {
      const float dt_b = traj_dt[goal_idx[b]];
      for (std::int32_t h = 0; h < H; ++h) {
        float scale = 0.0f;
        for (std::int32_t d = 0; d < D; ++d) {
          const std::size_t idx = (static_cast<std::size_t>(b) * H + h) * D + d;
          const float vs = std::fabs(fwd.velocity[idx]) / max_velocity[d];
          const float as = std::sqrt(std::fabs(fwd.acceleration[idx]) / max_acceleration[d]);
          const float jr = std::fabs(fwd.jerk[idx]) / max_jerk[d];
          const float js = (jr > 0.0f) ? std::cbrt(jr) : 0.0f;
          scale = std::max(scale, std::max(vs, std::max(as, js)));
        }
        float req = dt_b * scale * (1.0f + params.epsilon);
        if (params.minimum_dt >= 0.0f) req = std::max(req, params.minimum_dt);
        if (params.maximum_dt >= 0.0f) req = std::min(req, params.maximum_dt);
        out_dt_per_step[static_cast<std::size_t>(b) * H + h] = req;
      }
    }
    return true;
  }

  bool compute_cspace_state_cost(
      const std::vector<float>& pos,
      const std::vector<float>& vel,
      const std::vector<float>& acc,
      const std::vector<float>& jerk,
      const std::vector<float>& effort,
      const std::vector<float>& state_dt,
      const std::vector<float>& target_joint_pos,
      const std::vector<std::int32_t>& target_idx,
      const CspaceStateCostParams& params,
      CspaceStateCostOutput& out,
      std::string& error_out) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t H = params.horizon;
    const std::int32_t D = artifact_.num_dof;
    const std::size_t total = static_cast<std::size_t>(B) * H * D;
    if (B <= 0 || H <= 0 || D <= 0 || pos.size() != total || vel.size() != total ||
        acc.size() != total || jerk.size() != total ||
        state_dt.size() != static_cast<std::size_t>(B)) {
      error_out = "compute_cspace_state_cost: input size mismatch";
      return false;
    }
    if (artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D) ||
        artifact_.joint_velocity_bounds.size() != static_cast<std::size_t>(2 * D) ||
        artifact_.joint_acceleration_bounds.size() != static_cast<std::size_t>(2 * D) ||
        artifact_.joint_jerk_bounds.size() != static_cast<std::size_t>(2 * D)) {
      error_out = "compute_cspace_state_cost: artifact missing joint bounds";
      return false;
    }
    if (params.compute_effort &&
        (effort.size() != total || artifact_.joint_effort_bounds.size() != static_cast<std::size_t>(2 * D))) {
      error_out = "compute_cspace_state_cost: effort buffer or effort bounds missing";
      return false;
    }

    out.cost.assign(total, 0.0f);
    if (params.write_state_grad) {
      out.grad_pos.assign(total, 0.0f);
      out.grad_vel.assign(total, 0.0f);
      out.grad_acc.assign(total, 0.0f);
      out.grad_jerk.assign(total, 0.0f);
    }
    if (params.write_effort_grad) {
      out.grad_tau.assign(total, 0.0f);
    }

    auto shrink = [](float lo, float hi, float act, float& nlo, float& nhi) {
      const float r = hi - lo;
      nlo = lo + act * r;
      nhi = hi - act * r;
    };
    auto agg_bound = [](float val, float lo, float hi, float w, float& c, float& g) {
      if (w <= 0.0f) return;
      float delta = 0.0f;
      if (val < lo) delta = val - lo;
      else if (val > hi) delta = val - hi;
      if (delta != 0.0f) {
        c += 0.5f * w * delta * delta;
        g += w * delta;
      }
    };

    for (std::int32_t b = 0; b < B; ++b) {
      const float dt = state_dt[b];
      const float dt2 = dt * dt;
      const float dt3 = dt2 * dt;
      float wb[5] = {params.bound_weights[0], params.bound_weights[1], params.bound_weights[2],
                     params.bound_weights[3], params.bound_weights[4]};
      float wr[5] = {params.reg_weights[0], params.reg_weights[1], params.reg_weights[2],
                     params.reg_weights[3], params.reg_weights[4]};
      if (params.retime_weights) {
        wb[1] *= dt;
        wb[2] *= dt2;
        wb[3] *= dt3;
      }
      if (params.retime_regularization_weights) {
        wr[0] *= dt;
        wr[1] *= dt2;
        wr[2] *= dt3;
        wr[4] *= dt;
      }

      for (std::int32_t h = 0; h < H; ++h) {
        float base_tw = params.cspace_target_weight;
        if (base_tw > 0.0f && h < H - 1) {
          base_tw *= params.cspace_non_terminal_weight_factor;
        }
        for (std::int32_t d = 0; d < D; ++d) {
          const std::size_t idx = (static_cast<std::size_t>(b) * H + h) * D + d;
          const float cp = pos[idx], cv = vel[idx], ca = acc[idx], cj = jerk[idx];
          float c = 0.0f, gp = 0.0f, gv = 0.0f, ga = 0.0f, gj = 0.0f, gtau = 0.0f;
          float lo = 0.0f, hi = 0.0f;

          shrink(artifact_.joint_position_bounds[d], artifact_.joint_position_bounds[D + d], params.activation_distance[0], lo, hi);
          agg_bound(cp, lo, hi, wb[0], c, gp);
          shrink(artifact_.joint_velocity_bounds[d], artifact_.joint_velocity_bounds[D + d], params.activation_distance[1], lo, hi);
          agg_bound(cv, lo, hi, wb[1], c, gv);
          shrink(artifact_.joint_acceleration_bounds[d], artifact_.joint_acceleration_bounds[D + d], params.activation_distance[2], lo, hi);
          agg_bound(ca, lo, hi, wb[2], c, ga);
          shrink(artifact_.joint_jerk_bounds[d], artifact_.joint_jerk_bounds[D + d], params.activation_distance[3], lo, hi);
          agg_bound(cj, lo, hi, wb[3], c, gj);

          float ceff = 0.0f;
          if (params.compute_effort) {
            ceff = effort[idx];
            if (wb[4] > 0.0f) {
              shrink(artifact_.joint_effort_bounds[d], artifact_.joint_effort_bounds[D + d], params.activation_distance[4], lo, hi);
              agg_bound(ceff, lo, hi, wb[4], c, gtau);
            }
          }
          if (base_tw > 0.0f) {
            const float dw = (d < static_cast<std::int32_t>(params.cspace_target_dof_weight.size()))
                ? params.cspace_target_dof_weight[d] : 1.0f;
            const float tw = base_tw * dw;
            if (tw > 0.0f && !target_joint_pos.empty() && b < static_cast<std::int32_t>(target_idx.size())) {
              const std::int32_t tidx = target_idx[b] * D + d;
              const float err = cp - target_joint_pos[tidx];
              c += tw * err * err;
              gp += 2.0f * tw * err;
            }
          }
          if (wr[0] > 0.0f) { c += 0.5f * wr[0] * cv * cv; gv += wr[0] * cv; }
          if (wr[1] > 0.0f) { c += 0.5f * wr[1] * ca * ca; ga += wr[1] * ca; }
          if (wr[2] > 0.0f) { c += 0.5f * wr[2] * cj * cj; gj += wr[2] * cj; }
          if (params.compute_effort && wr[3] > 0.0f) { c += 0.5f * wr[3] * ceff * ceff; gtau += wr[3] * ceff; }
          if (params.compute_effort && wr[4] > 0.0f) {
            const float e = ceff * cv * dt;
            c += wr[4] * e * e;
            gtau += 2.0f * wr[4] * e * cv * dt;
            gv += 2.0f * wr[4] * e * ceff * dt;
          }

          out.cost[idx] = c;
          if (params.write_state_grad) {
            out.grad_pos[idx] = gp;
            out.grad_vel[idx] = gv;
            out.grad_acc[idx] = ga;
            out.grad_jerk[idx] = gj;
          }
          if (params.write_effort_grad) {
            out.grad_tau[idx] = gtau;
          }
        }
      }
    }
    return true;
  }

  bool compute_rnea_forward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& qdd,
      std::int32_t batch_size,
      bool save_for_backward,
      std::vector<float>* forward_cache_out,
      RneaOutput& out,
      std::string& error_out) override {
    if (!artifact_.has_dynamics) {
      error_out = "compute_rnea_forward: artifact has no dynamics tensors loaded";
      return false;
    }
    const std::int32_t D = artifact_.num_dof;
    const std::int32_t L = artifact_.num_links;
    if (batch_size <= 0 || q.size() != static_cast<std::size_t>(batch_size) * D ||
        qd.size() != static_cast<std::size_t>(batch_size) * D ||
        qdd.size() != static_cast<std::size_t>(batch_size) * D) {
      error_out = "compute_rnea_forward: input size mismatch";
      return false;
    }
    out.tau.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);
    if (save_for_backward && forward_cache_out != nullptr) {
      forward_cache_out->resize(static_cast<std::size_t>(batch_size) * L * 20u);
    }

    auto cross3 = [](const float a[3], const float b[3], float r[3]) {
      r[0] = a[1] * b[2] - a[2] * b[1];
      r[1] = a[2] * b[0] - a[0] * b[2];
      r[2] = a[0] * b[1] - a[1] * b[0];
    };
    auto spatial_Xv = [&](const float R[9], const float p[3], const float v[6], float o[6]) {
      float wxp[3];
      cross3(v, p, wxp);
      const float u[3] = {v[3] + wxp[0], v[4] + wxp[1], v[5] + wxp[2]};
      o[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
      o[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
      o[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
      o[3] = R[0] * u[0] + R[3] * u[1] + R[6] * u[2];
      o[4] = R[1] * u[0] + R[4] * u[1] + R[7] * u[2];
      o[5] = R[2] * u[0] + R[5] * u[1] + R[8] * u[2];
    };
    auto spatial_XTf = [&](const float R[9], const float p[3], const float f[6], float o[6]) {
      const float Rfl[3] = {
          R[0] * f[3] + R[1] * f[4] + R[2] * f[5],
          R[3] * f[3] + R[4] * f[4] + R[5] * f[5],
          R[6] * f[3] + R[7] * f[4] + R[8] * f[5]};
      const float Rn[3] = {
          R[0] * f[0] + R[1] * f[1] + R[2] * f[2],
          R[3] * f[0] + R[4] * f[1] + R[5] * f[2],
          R[6] * f[0] + R[7] * f[1] + R[8] * f[2]};
      float pxRfl[3];
      cross3(p, Rfl, pxRfl);
      o[0] = Rn[0] + pxRfl[0];
      o[1] = Rn[1] + pxRfl[1];
      o[2] = Rn[2] + pxRfl[2];
      o[3] = Rfl[0];
      o[4] = Rfl[1];
      o[5] = Rfl[2];
    };
    auto spatial_Ia = [&](std::int32_t k, const float u[6], float res[6]) {
      const float* mc = &artifact_.link_masses_com[k * 4];
      const float* in = &artifact_.link_inertias[k * 8];
      const float c[3] = {mc[0], mc[1], mc[2]};
      const float m = mc[3];
      float wxc[3];
      cross3(u, c, wxc);
      const float h[3] = {u[3] + wxc[0], u[4] + wxc[1], u[5] + wxc[2]};
      res[3] = m * h[0];
      res[4] = m * h[1];
      res[5] = m * h[2];
      const float Iw[3] = {
          in[0] * u[0] + in[3] * u[1] + in[4] * u[2],
          in[3] * u[0] + in[1] * u[1] + in[5] * u[2],
          in[4] * u[0] + in[5] * u[1] + in[2] * u[2]};
      float cxh[3];
      cross3(c, h, cxh);
      res[0] = Iw[0] + m * cxh[0];
      res[1] = Iw[1] + m * cxh[1];
      res[2] = Iw[2] + m * cxh[2];
    };

    const float grav[6] = {
        artifact_.gravity[0], artifact_.gravity[1], artifact_.gravity[2],
        artifact_.gravity[3], artifact_.gravity[4], artifact_.gravity[5]};

    cpu_thread_pool().parallel_for_dynamic(batch_size, 128, 64, [&](int /*tid*/, int b_begin, int b_end) {
      std::vector<float> sv(static_cast<std::size_t>(L) * 6u, 0.0f);
      std::vector<float> sf(static_cast<std::size_t>(L) * 6u, 0.0f);
      std::vector<float> sR(static_cast<std::size_t>(L) * 9u, 0.0f);
      std::vector<float> sp(static_cast<std::size_t>(L) * 3u, 0.0f);

      for (std::int32_t b = b_begin; b < b_end; ++b) {
        const std::size_t qb = static_cast<std::size_t>(b) * D;
        for (std::int32_t k = 0; k < L; ++k) {
          const std::int32_t jt = artifact_.joint_map_type[k];
          const std::int32_t ji = artifact_.joint_map[k];
          const std::int32_t parent = artifact_.link_map[k];
          const bool is_root = (parent < 0) || (parent == k);
          float q_eff = 0.0f, qd_eff = 0.0f, qdd_eff = 0.0f;
          if (jt >= 0 && ji >= 0) {
            const float scale = artifact_.joint_offset_map[k * 2];
            const float bias = artifact_.joint_offset_map[k * 2 + 1];
            q_eff = scale * q[qb + ji] + bias;
            qd_eff = scale * qd[qb + ji];
            qdd_eff = scale * qdd[qb + ji];
          }
          const float* ft = &artifact_.fixed_transforms[k * 12];
          float* R = &sR[k * 9];
          float* p = &sp[k * 3];
          p[0] = ft[3]; p[1] = ft[7]; p[2] = ft[11];
          if (jt < 0) {
            R[0] = ft[0]; R[1] = ft[1]; R[2] = ft[2];
            R[3] = ft[4]; R[4] = ft[5]; R[5] = ft[6];
            R[6] = ft[8]; R[7] = ft[9]; R[8] = ft[10];
          } else if (jt >= 3) {
            const float s = std::sin(q_eff);
            const float c = std::cos(q_eff);
            const int axis = jt - 3;
            if (axis == 0) {
              R[0] = ft[0]; R[1] = c * ft[1] + s * ft[2]; R[2] = -s * ft[1] + c * ft[2];
              R[3] = ft[4]; R[4] = c * ft[5] + s * ft[6]; R[5] = -s * ft[5] + c * ft[6];
              R[6] = ft[8]; R[7] = c * ft[9] + s * ft[10]; R[8] = -s * ft[9] + c * ft[10];
            } else if (axis == 1) {
              R[0] = c * ft[0] - s * ft[2]; R[1] = ft[1]; R[2] = s * ft[0] + c * ft[2];
              R[3] = c * ft[4] - s * ft[6]; R[4] = ft[5]; R[5] = s * ft[4] + c * ft[6];
              R[6] = c * ft[8] - s * ft[10]; R[7] = ft[9]; R[8] = s * ft[8] + c * ft[10];
            } else {
              R[0] = c * ft[0] + s * ft[1]; R[1] = -s * ft[0] + c * ft[1]; R[2] = ft[2];
              R[3] = c * ft[4] + s * ft[5]; R[4] = -s * ft[4] + c * ft[5]; R[5] = ft[6];
              R[6] = c * ft[8] + s * ft[9]; R[7] = -s * ft[8] + c * ft[9]; R[8] = ft[10];
            }
          } else {
            R[0] = ft[0]; R[1] = ft[1]; R[2] = ft[2];
            R[3] = ft[4]; R[4] = ft[5]; R[5] = ft[6];
            R[6] = ft[8]; R[7] = ft[9]; R[8] = ft[10];
            p[0] += ft[jt] * q_eff;
            p[1] += ft[4 + jt] * q_eff;
            p[2] += ft[8 + jt] * q_eff;
          }

          float* vk = &sv[k * 6];
          float* ak = &sf[k * 6];
          if (is_root) {
            for (int i = 0; i < 6; ++i) vk[i] = 0.0f;
            spatial_Xv(R, p, grav, ak);
          } else {
            spatial_Xv(R, p, &sv[parent * 6], vk);
            spatial_Xv(R, p, &sf[parent * 6], ak);
          }
          if (jt >= 0 && ji >= 0) {
            const int s_idx = (jt >= 3) ? (jt - 3) : (3 + jt);
            vk[s_idx] += qd_eff;
            ak[s_idx] += qdd_eff;
            float sj[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            sj[s_idx] = qd_eff;
            float c1[3], c2[3], c3[3];
            cross3(vk, sj, c1);
            cross3(vk, sj + 3, c2);
            cross3(vk + 3, sj, c3);
            ak[0] += c1[0]; ak[1] += c1[1]; ak[2] += c1[2];
            ak[3] += c2[0] + c3[0]; ak[4] += c2[1] + c3[1]; ak[5] += c2[2] + c3[2];
          }
        }

        for (std::int32_t k = 0; k < L; ++k) {
          if (save_for_backward && forward_cache_out != nullptr) {
            const std::size_t cb = (static_cast<std::size_t>(b) * L + k) * 20u;
            for (int i = 0; i < 6; ++i) {
              (*forward_cache_out)[cb + i] = sv[k * 6 + i];
              (*forward_cache_out)[cb + 6 + i] = sf[k * 6 + i];
            }
          }
          float Ia[6], Iv[6], wxfn[3], vxfl[3], wxfl[3];
          spatial_Ia(k, &sf[k * 6], Ia);
          spatial_Ia(k, &sv[k * 6], Iv);
          cross3(&sv[k * 6], Iv, wxfn);
          cross3(&sv[k * 6 + 3], Iv + 3, vxfl);
          cross3(&sv[k * 6], Iv + 3, wxfl);
          sf[k * 6 + 0] = Ia[0] + wxfn[0] + vxfl[0];
          sf[k * 6 + 1] = Ia[1] + wxfn[1] + vxfl[1];
          sf[k * 6 + 2] = Ia[2] + wxfn[2] + vxfl[2];
          sf[k * 6 + 3] = Ia[3] + wxfl[0];
          sf[k * 6 + 4] = Ia[4] + wxfl[1];
          sf[k * 6 + 5] = Ia[5] + wxfl[2];
        }

        for (std::int32_t k = L - 1; k >= 0; --k) {
          if (save_for_backward && forward_cache_out != nullptr) {
            const std::size_t cb = (static_cast<std::size_t>(b) * L + k) * 20u + 12u;
            for (int i = 0; i < 6; ++i) (*forward_cache_out)[cb + i] = sf[k * 6 + i];
          }
          const std::int32_t jt = artifact_.joint_map_type[k];
          const std::int32_t ji = artifact_.joint_map[k];
          if (jt >= 0 && ji >= 0) {
            const int s_idx = (jt >= 3) ? (jt - 3) : (3 + jt);
            out.tau[qb + ji] += artifact_.joint_offset_map[k * 2] * sf[k * 6 + s_idx];
          }
          const std::int32_t parent = artifact_.link_map[k];
          if (parent >= 0 && parent != k) {
            float pf[6];
            spatial_XTf(&sR[k * 9], &sp[k * 3], &sf[k * 6], pf);
            for (int i = 0; i < 6; ++i) sf[parent * 6 + i] += pf[i];
          }
        }
      }
    });
    return true;
  }

  bool update_dynamics_inertial(
      const std::vector<float>& link_masses_com,
      const std::vector<float>& link_inertias,
      std::string& error_out) override {
    const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
    if (link_masses_com.size() != L * 4u || link_inertias.size() != L * 8u) {
      error_out = "update_dynamics_inertial: size mismatch";
      return false;
    }
    artifact_.link_masses_com = link_masses_com;
    artifact_.link_inertias = link_inertias;
    artifact_.has_dynamics = true;
    return true;
  }

  bool update_link_spheres(
      const std::vector<float>& link_spheres,
      std::string& error_out) override {
    const std::size_t S = static_cast<std::size_t>(artifact_.num_spheres);
    if (link_spheres.size() != S * 4u) {
      error_out = "update_link_spheres: size mismatch";
      return false;
    }
    artifact_.link_spheres = link_spheres;
    return true;
  }

  bool compute_trajopt_cost_reduce(
      const std::vector<float>& cspace_cost,
      const std::vector<float>& world_coll_cost,
      const std::vector<float>& self_coll_cost,
      const std::vector<float>& pose_pos_cost,
      const std::vector<float>& pose_rot_cost,
      std::int32_t batch_size,
      std::int32_t horizon,
      std::int32_t num_tool_frames,
      bool use_pose,
      std::vector<float>& out_total_cost,
      std::string& error_out) override {
    const std::int32_t D = artifact_.num_dof;
    if (batch_size <= 0 || horizon <= 0 ||
        cspace_cost.size() != static_cast<std::size_t>(batch_size) * horizon * D) {
      error_out = "compute_trajopt_cost_reduce: invalid dimensions";
      return false;
    }
    const bool use_world = !world_coll_cost.empty();
    const bool use_self = !self_coll_cost.empty();
    if (use_world && world_coll_cost.size() != static_cast<std::size_t>(batch_size) * horizon) {
      error_out = "compute_trajopt_cost_reduce: world_coll_cost size mismatch";
      return false;
    }
    if (use_self && self_coll_cost.size() != static_cast<std::size_t>(batch_size) * horizon) {
      error_out = "compute_trajopt_cost_reduce: self_coll_cost size mismatch";
      return false;
    }
    if (use_pose &&
        (pose_pos_cost.size() != static_cast<std::size_t>(batch_size) * horizon * num_tool_frames ||
         pose_rot_cost.size() != static_cast<std::size_t>(batch_size) * horizon * num_tool_frames)) {
      error_out = "compute_trajopt_cost_reduce: pose cost size mismatch";
      return false;
    }
    out_total_cost.assign(static_cast<std::size_t>(batch_size), 0.0f);
    for (std::int32_t b = 0; b < batch_size; ++b) {
      float sum = 0.0f;
      for (std::int32_t h = 0; h < horizon; ++h) {
        const std::size_t bh = static_cast<std::size_t>(b) * horizon + h;
        const std::size_t cb = bh * D;
        for (std::int32_t d = 0; d < D; ++d) sum += cspace_cost[cb + d];
        if (use_world) sum += world_coll_cost[bh];
        if (use_self) sum += self_coll_cost[bh];
        if (use_pose) {
          const std::size_t pb = bh * num_tool_frames;
          for (std::int32_t l = 0; l < num_tool_frames; ++l) {
            sum += pose_pos_cost[pb + l] + pose_rot_cost[pb + l];
          }
        }
      }
      out_total_cost[b] = sum;
    }
    return true;
  }

  bool compute_mesh_sdf(
      const MeshBvh& bvh,
      const std::vector<float>& query_points_xyz,
      float max_distance,
      MeshSdfBatchOutput& out,
      std::string& error_out) override {
    if (bvh.empty()) {
      error_out = "compute_mesh_sdf: MeshBvh is empty";
      return false;
    }
    if ((query_points_xyz.size() % 3u) != 0u) {
      error_out = "compute_mesh_sdf: query_points_xyz size must be divisible by 3";
      return false;
    }
    if (!std::isfinite(max_distance) || !(max_distance > 0.0f)) {
      error_out = "compute_mesh_sdf: max_distance must be finite and > 0";
      return false;
    }
    const std::size_t n = query_points_xyz.size() / 3u;
    out.signed_distances.resize(n);
    out.closest_points.resize(n * 3u);
    out.grad_outward.resize(n * 3u);
    for (std::size_t i = 0; i < n; ++i) {
      const MeshSdfQueryResult q = bvh.query_point_sdf(
          {query_points_xyz[i * 3u + 0u], query_points_xyz[i * 3u + 1u], query_points_xyz[i * 3u + 2u]},
          max_distance);
      out.signed_distances[i] = q.signed_distance;
      out.closest_points[i * 3u + 0u] = q.closest_point[0];
      out.closest_points[i * 3u + 1u] = q.closest_point[1];
      out.closest_points[i * 3u + 2u] = q.closest_point[2];
      out.grad_outward[i * 3u + 0u] = q.grad_outward[0];
      out.grad_outward[i * 3u + 1u] = q.grad_outward[1];
      out.grad_outward[i * 3u + 2u] = q.grad_outward[2];
    }
    return true;
  }

  bool compute_pba3d(
      const std::vector<std::uint32_t>& occupancy,
      std::int32_t nx,
      std::int32_t ny,
      std::int32_t nz,
      float voxel_size,
      std::vector<std::int32_t>& out_nearest_flat,
      std::vector<float>& out_dist,
      std::string& error_out) override {
    if (nx <= 0 || ny <= 0 || nz <= 0 || nx > 1023 || ny > 1023 || nz > 1023 ||
        !(voxel_size > 0.0f) || !std::isfinite(voxel_size)) {
      error_out = "compute_pba3d: grid dims must be in [1, 1023] and voxel_size > 0";
      return false;
    }
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
    if (occupancy.size() != total) {
      error_out = "compute_pba3d: occupancy size mismatch";
      return false;
    }

    constexpr std::int32_t kMask = 0x3FF;
    auto encode = [](std::int32_t x, std::int32_t y, std::int32_t z, int empty, int st) noexcept -> std::int32_t {
      return static_cast<std::int32_t>(
          (static_cast<std::uint32_t>(x & kMask) << 20u) |
          (static_cast<std::uint32_t>(y & kMask) << 10u) |
          static_cast<std::uint32_t>(z & kMask) |
          (static_cast<std::uint32_t>(empty & 1) << 31u) |
          (static_cast<std::uint32_t>(st & 1) << 30u));
    };
    auto is_empty = [](std::int32_t p) noexcept -> bool { return ((static_cast<std::uint32_t>(p) >> 31u) & 1u) != 0u; };
    auto has_below = [](std::int32_t p) noexcept -> bool { return ((static_cast<std::uint32_t>(p) >> 30u) & 1u) != 0u; };
    auto dec_x = [](std::int32_t p) noexcept { return (p >> 20) & kMask; };
    auto dec_y = [](std::int32_t p) noexcept { return (p >> 10) & kMask; };
    auto dec_z = [](std::int32_t p) noexcept { return p & kMask; };
    auto vidx = [](int x, int y, int z, int sx, int sy) noexcept -> std::size_t {
      return (static_cast<std::size_t>(z) * static_cast<std::size_t>(sy) + static_cast<std::size_t>(y)) *
                 static_cast<std::size_t>(sx) +
             static_cast<std::size_t>(x);
    };
    auto dominated = [](long long ax, long long ay, long long az,
                        long long bx, long long by, long long bz,
                        long long cx, long long cy, long long cz,
                        long long qx, long long qz) noexcept -> bool {
      const long long dy_ab = by - ay;
      const long long dy_bc = cy - by;
      const long long lhs =
          ((ay + by) * dy_ab + (bx - ax) * (ax + bx - (qx << 1)) + (bz - az) * (az + bz - (qz << 1))) * dy_bc;
      const long long rhs =
          ((by + cy) * dy_bc + (cx - bx) * (bx + cx - (qx << 1)) + (cz - bz) * (bz + cz - (qz << 1))) * dy_ab;
      return lhs > rhs;
    };

    const int sx = nz, sy = ny, sz = nx;
    std::vector<std::int32_t> buf_a(total, encode(0, 0, 0, 1, 0));
    std::vector<std::int32_t> buf_b(total, encode(0, 0, 0, 1, 0));

    for (int x = 0; x < nx; ++x) {
      for (int y = 0; y < ny; ++y) {
        for (int z = 0; z < nz; ++z) {
          const std::size_t flat = vidx(z, y, x, sx, sy);
          if (occupancy[flat] != 0u) {
            buf_a[flat] = encode(z, y, x, 0, 0);
          }
        }
      }
    }

    // Pass 1: Z-flood (in kernel coords: along sz = nx)
    for (int cx = 0; cx < sx; ++cx) {
      for (int cy = 0; cy < sy; ++cy) {
        std::int32_t prop = encode(0, 0, 0, 1, 0);
        for (int cz = 0; cz < sz; ++cz) {
          const std::size_t idx = vidx(cx, cy, cz, sx, sy);
          if (!is_empty(buf_a[idx])) prop = buf_a[idx];
          buf_b[idx] = prop;
        }
        for (int cz = sz - 2; cz >= 0; --cz) {
          const std::size_t idx = vidx(cx, cy, cz, sx, sy);
          const int bz = is_empty(prop) ? 2147483647 : dec_z(prop);
          const std::int32_t fe = buf_b[idx];
          const int fz = is_empty(fe) ? 2147483647 : dec_z(fe);
          if (std::abs(fz - cz) < std::abs(bz - cz)) prop = fe;
          buf_b[idx] = prop;
        }
      }
    }

    auto maurer_and_color = [&](const std::vector<std::int32_t>& in_g,
                                std::vector<std::int32_t>& out_g,
                                int cur_sx, int cur_sy, int cur_sz) {
      std::vector<std::int32_t> st(total, encode(0, 0, 0, 1, 0));
      for (int cx = 0; cx < cur_sx; ++cx) {
        for (int cz = 0; cz < cur_sz; ++cz) {
          int top_row = 0;
          std::int32_t top_e = encode(0, 0, 0, 1, 0);
          std::int32_t bel_e = encode(0, 0, 0, 1, 0);
          int has_pred = 0;
          std::int32_t vox = encode(0, 0, 0, 1, 0);
          for (int cy = 0; cy < cur_sy; ++cy) {
            const std::size_t idx = vidx(cx, cy, cz, cur_sx, cur_sy);
            vox = in_g[idx];
            if (!is_empty(vox)) {
              while (has_below(top_e)) {
                if (!dominated(
                        dec_x(bel_e), dec_y(top_e), dec_z(bel_e),
                        dec_x(top_e), top_row, dec_z(top_e),
                        dec_x(vox), cy, dec_z(vox),
                        cx, cz)) {
                  break;
                }
                top_row = dec_y(top_e);
                top_e = bel_e;
                if (has_below(top_e)) {
                  bel_e = st[vidx(cx, dec_y(bel_e), cz, cur_sx, cur_sy)];
                }
              }
              bel_e = top_e;
              top_e = encode(dec_x(vox), top_row, dec_z(vox), 0, has_pred);
              top_row = cy;
              st[idx] = top_e;
              has_pred = 1;
            }
          }
          if (is_empty(vox)) {
            st[vidx(cx, cur_sy - 1, cz, cur_sx, cur_sy)] = encode(0, top_row, 0, 1, has_pred);
          }

          // Color & transpose (cx, cy, cz) -> (cy, cx, cz)
          int cr = cur_sy - 1;
          std::int32_t ce = st[vidx(cx, cr, cz, cur_sx, cur_sy)];
          if (is_empty(ce)) {
            cr = dec_y(ce);
            if (has_below(ce)) ce = st[vidx(cx, cr, cz, cur_sx, cur_sy)];
          }
          std::int32_t be = has_below(ce) ? st[vidx(cx, dec_y(ce), cz, cur_sx, cur_sy)] : encode(0, 0, 0, 1, 0);
          for (int cy = cur_sy - 1; cy >= 0; --cy) {
            long long dx = dec_x(ce) - cx;
            long long dy = cr - cy;
            long long dz = dec_z(ce) - cz;
            long long min_d2 = dx * dx + dy * dy + dz * dz;
            while (has_below(ce)) {
              const long long bdx = dec_x(be) - cx;
              const long long bdy = dec_y(ce) - cy;
              const long long bdz = dec_z(be) - cz;
              const long long cand = bdx * bdx + bdy * bdy + bdz * bdz;
              if (cand > min_d2) break;
              min_d2 = cand;
              cr = dec_y(ce);
              ce = be;
              if (has_below(ce)) be = st[vidx(cx, dec_y(ce), cz, cur_sx, cur_sy)];
            }
            out_g[vidx(cy, cx, cz, cur_sy, cur_sx)] =
                encode(cr, dec_x(ce), dec_z(ce), is_empty(ce) ? 1 : 0, 0);
          }
        }
      }
    };

    maurer_and_color(buf_b, buf_a, sx, sy, sz);
    maurer_and_color(buf_a, buf_b, sy, sx, sz);

    out_nearest_flat.resize(total);
    out_dist.resize(total);
    for (int x = 0; x < nx; ++x) {
      for (int y = 0; y < ny; ++y) {
        for (int z = 0; z < nz; ++z) {
          const std::size_t flat = vidx(z, y, x, sx, sy);
          const std::int32_t p = buf_b[flat];
          if (is_empty(p)) {
            out_nearest_flat[flat] = -1;
            out_dist[flat] = std::numeric_limits<float>::infinity();
          } else {
            const int sz_s = dec_x(p);
            const int sy_s = dec_y(p);
            const int sx_s = dec_z(p);
            out_nearest_flat[flat] = (sx_s * ny + sy_s) * nz + sz_s;
            const float dx = static_cast<float>(x - sx_s);
            const float dy = static_cast<float>(y - sy_s);
            const float dz = static_cast<float>(z - sz_s);
            out_dist[flat] = voxel_size * std::sqrt(dx * dx + dy * dy + dz * dz);
          }
        }
      }
    }
    return true;
  }

  bool compute_filter_depth(
      const std::vector<float>& depth_in,
      std::int32_t batch_size,
      std::int32_t height,
      std::int32_t width,
      const FilterDepthParams& params,
      std::vector<float>& depth_out,
      std::vector<std::uint32_t>& valid_mask_out,
      std::string& error_out) override {
    if (batch_size <= 0 || height <= 0 || width <= 0) {
      error_out = "compute_filter_depth: invalid image dimensions";
      return false;
    }
    const std::size_t plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const std::size_t total = static_cast<std::size_t>(batch_size) * plane;
    if (depth_in.size() != total) {
      error_out = "compute_filter_depth: depth_in size mismatch";
      return false;
    }
    if (params.enable_bilateral && (params.bilateral_kernel_size < 1 || (params.bilateral_kernel_size % 2) == 0)) {
      error_out = "compute_filter_depth: bilateral_kernel_size must be odd >= 1";
      return false;
    }
    if (params.enable_bilateral && (params.bilateral_sigma_spatial <= 0.0f || params.bilateral_sigma_depth <= 0.0f)) {
      error_out = "compute_filter_depth: bilateral sigma parameters must be positive";
      return false;
    }
    const float fly_tol = params.enable_flying_pixel
        ? (0.08f * std::pow(0.005f / 0.08f, params.flying_pixel_threshold))
        : 0.0f;
    const int radius = params.enable_bilateral ? (params.bilateral_kernel_size / 2) : 0;
    const float sig_s2 = 2.0f * params.bilateral_sigma_spatial * params.bilateral_sigma_spatial;
    const float sig_d2 = 2.0f * params.bilateral_sigma_depth * params.bilateral_sigma_depth;

    depth_out.assign(total, 0.0f);
    valid_mask_out.assign(total, 0u);

    for (int b = 0; b < batch_size; ++b) {
      const std::size_t base = static_cast<std::size_t>(b) * plane;
      for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
          const std::size_t idx = base + static_cast<std::size_t>(i * width + j);
          const float dc = depth_in[idx];
          if (!std::isfinite(dc) || dc < params.depth_minimum_distance || dc > params.depth_maximum_distance) {
            continue;
          }
          if (params.enable_flying_pixel) {
            auto fetch = [&](int r, int c) {
              const float v = depth_in[base + static_cast<std::size_t>(r * width + c)];
              return (!std::isfinite(v) || v < params.depth_minimum_distance || v > params.depth_maximum_distance)
                         ? dc
                         : v;
            };
            const float dl = fetch(i, std::max(j - 1, 0));
            const float dr = fetch(i, std::min(j + 1, width - 1));
            const float du = fetch(std::max(i - 1, 0), j);
            const float dd = fetch(std::min(i + 1, height - 1), j);
            const float md = std::max(
                std::max(std::fabs(dc - dl), std::fabs(dc - dr)),
                std::max(std::fabs(dc - du), std::fabs(dc - dd)));
            if (md > fly_tol * dc) {
              continue;
            }
          }
          float out_v = dc;
          if (params.enable_bilateral) {
            float sv = 0.0f, sw = 0.0f;
            for (int di = -radius; di <= radius; ++di) {
              const int ni = i + di;
              if (ni < 0 || ni >= height) continue;
              for (int dj = -radius; dj <= radius; ++dj) {
                const int nj = j + dj;
                if (nj < 0 || nj >= width) continue;
                const float dn = depth_in[base + static_cast<std::size_t>(ni * width + nj)];
                if (!std::isfinite(dn) || dn < params.depth_minimum_distance || dn > params.depth_maximum_distance) {
                  continue;
                }
                const float sp2 = static_cast<float>(di * di + dj * dj);
                const float dd = dn - dc;
                const float w = std::exp(-sp2 / sig_s2) * std::exp(-(dd * dd) / sig_d2);
                sv += dn * w;
                sw += w;
              }
            }
            if (sw > 1.0e-8f) out_v = sv / sw;
          }
          depth_out[idx] = out_v;
          valid_mask_out[idx] = 1u;
        }
      }
    }
    return true;
  }

  bool compute_crba_forward(
      const std::vector<float>& q,
      std::int32_t batch_size,
      std::vector<float>& out_mass_matrix,
      std::string& error_out) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || q.size() != static_cast<std::size_t>(batch_size) * D ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      error_out = "compute_crba_forward: invalid dimensions or missing dynamics extension";
      return false;
    }

    auto get_s_idx = [](int jt) noexcept { return (jt >= 3) ? (jt - 3) : (3 + jt); };
    auto compute_Rp = [&](int k, int jt, float ang, float R[9], float p[3]) noexcept {
      const float* ft = &artifact_.fixed_transforms[static_cast<std::size_t>(k) * 12u];
      const float Rf[9] = {ft[0], ft[1], ft[2], ft[4], ft[5], ft[6], ft[8], ft[9], ft[10]};
      p[0] = ft[3]; p[1] = ft[7]; p[2] = ft[11];
      if (jt < 0) { std::memcpy(R, Rf, sizeof(Rf)); return; }
      if (jt >= 3) {
        const float s = std::sin(ang), c = std::cos(ang);
        float Rj[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const int ax = jt - 3;
        if (ax == 0) { Rj[4] = c; Rj[5] = -s; Rj[7] = s; Rj[8] = c; }
        else if (ax == 1) { Rj[0] = c; Rj[2] = s; Rj[6] = -s; Rj[8] = c; }
        else { Rj[0] = c; Rj[1] = -s; Rj[3] = s; Rj[4] = c; }
        for (int r = 0; r < 3; ++r)
          for (int cc = 0; cc < 3; ++cc)
            R[r * 3 + cc] = Rf[r * 3 + 0] * Rj[cc] + Rf[r * 3 + 1] * Rj[3 + cc] + Rf[r * 3 + 2] * Rj[6 + cc];
      } else {
        std::memcpy(R, Rf, sizeof(Rf));
        p[0] += Rf[0 * 3 + jt] * ang;
        p[1] += Rf[1 * 3 + jt] * ang;
        p[2] += Rf[2 * 3 + jt] * ang;
      }
    };
    auto sp_Xv = [](const float R[9], const float p[3], const float v[6], float o[6]) noexcept {
      const float u0 = v[3] + (v[1] * p[2] - v[2] * p[1]);
      const float u1 = v[4] + (v[2] * p[0] - v[0] * p[2]);
      const float u2 = v[5] + (v[0] * p[1] - v[1] * p[0]);
      for (int i = 0; i < 3; ++i) {
        o[i]     = R[0 * 3 + i] * v[0] + R[1 * 3 + i] * v[1] + R[2 * 3 + i] * v[2];
        o[3 + i] = R[0 * 3 + i] * u0   + R[1 * 3 + i] * u1   + R[2 * 3 + i] * u2;
      }
    };
    auto sp_XTf = [](const float R[9], const float p[3], const float f[6], float o[6]) noexcept {
      float Rf[3];
      for (int i = 0; i < 3; ++i) Rf[i] = R[i * 3 + 0] * f[3] + R[i * 3 + 1] * f[4] + R[i * 3 + 2] * f[5];
      for (int i = 0; i < 3; ++i) o[3 + i] = Rf[i];
      o[0] = (R[0] * f[0] + R[1] * f[1] + R[2] * f[2]) + (p[1] * Rf[2] - p[2] * Rf[1]);
      o[1] = (R[3] * f[0] + R[4] * f[1] + R[5] * f[2]) + (p[2] * Rf[0] - p[0] * Rf[2]);
      o[2] = (R[6] * f[0] + R[7] * f[1] + R[8] * f[2]) + (p[0] * Rf[1] - p[1] * Rf[0]);
    };

    out_mass_matrix.assign(static_cast<std::size_t>(batch_size) * D * D, 0.0f);
    std::vector<std::array<float, 9>> sR(static_cast<std::size_t>(L));
    std::vector<std::array<float, 3>> sp(static_cast<std::size_t>(L));
    std::vector<std::array<float, 36>> Ic(static_cast<std::size_t>(L));

    for (int b = 0; b < batch_size; ++b) {
      const std::size_t qb = static_cast<std::size_t>(b) * D;
      const std::size_t mb = static_cast<std::size_t>(b) * D * D;
      for (int k = 0; k < L; ++k) {
        const int jt = artifact_.joint_map_type[k];
        const int ji = artifact_.joint_map[k];
        float q_eff = 0.0f;
        if (jt >= 0 && ji >= 0) {
          q_eff = artifact_.joint_offset_map[k * 2] * q[qb + ji] + artifact_.joint_offset_map[k * 2 + 1];
        }
        compute_Rp(k, jt, q_eff, sR[k].data(), sp[k].data());
        const float cx = artifact_.link_masses_com[k * 4 + 0];
        const float cy = artifact_.link_masses_com[k * 4 + 1];
        const float cz = artifact_.link_masses_com[k * 4 + 2];
        const float m  = artifact_.link_masses_com[k * 4 + 3];
        const float ixx = artifact_.link_inertias[k * 8 + 0];
        const float iyy = artifact_.link_inertias[k * 8 + 1];
        const float izz = artifact_.link_inertias[k * 8 + 2];
        const float ixy = artifact_.link_inertias[k * 8 + 3];
        const float ixz = artifact_.link_inertias[k * 8 + 4];
        const float iyz = artifact_.link_inertias[k * 8 + 5];
        auto& I = Ic[k];
        I.fill(0.0f);
        I[0] = ixx + m * (cy * cy + cz * cz);
        I[1] = ixy - m * cx * cy; I[2] = ixz - m * cx * cz;
        I[6] = I[1]; I[7] = iyy + m * (cx * cx + cz * cz); I[8] = iyz - m * cy * cz;
        I[12] = I[2]; I[13] = I[8]; I[14] = izz + m * (cx * cx + cy * cy);
        I[4] = -m * cz; I[5] = m * cy;
        I[9] = m * cz; I[11] = -m * cx;
        I[15] = -m * cy; I[16] = m * cx;
        I[19] = m * cz; I[20] = -m * cy;
        I[24] = -m * cz; I[26] = m * cx;
        I[30] = m * cy; I[31] = -m * cx;
        I[21] = m; I[28] = m; I[35] = m;
      }

      for (int k = L - 1; k >= 0; --k) {
        const int p = artifact_.link_map[k];
        if (p < 0 || p == k || p >= L) continue;
        for (int col = 0; col < 6; ++col) {
          float basis[6] = {}, xcol[6], fcol[6], pcol[6];
          basis[col] = 1.0f;
          sp_Xv(sR[k].data(), sp[k].data(), basis, xcol);
          for (int r = 0; r < 6; ++r) {
            float s = 0.0f;
            for (int c = 0; c < 6; ++c) s += Ic[k][r * 6 + c] * xcol[c];
            fcol[r] = s;
          }
          sp_XTf(sR[k].data(), sp[k].data(), fcol, pcol);
          for (int r = 0; r < 6; ++r) Ic[p][r * 6 + col] += pcol[r];
        }
      }

      for (int k = 0; k < L; ++k) {
        const int jt = artifact_.joint_map_type[k];
        const int ji = artifact_.joint_map[k];
        if (jt < 0 || ji < 0) continue;
        const float mult = artifact_.joint_offset_map[k * 2];
        const int si = get_s_idx(jt);
        float f[6];
        for (int r = 0; r < 6; ++r) f[r] = mult * Ic[k][r * 6 + si];
        out_mass_matrix[mb + ji * D + ji] += mult * f[si];
        int cur = k;
        while (true) {
          const int p = artifact_.link_map[cur];
          if (p < 0 || p == cur || p >= L) break;
          float pf[6];
          sp_XTf(sR[cur].data(), sp[cur].data(), f, pf);
          std::memcpy(f, pf, sizeof(f));
          cur = p;
          const int pt = artifact_.joint_map_type[p];
          const int pi = artifact_.joint_map[p];
          if (pt >= 0 && pi >= 0) {
            const float contrib = artifact_.joint_offset_map[p * 2] * f[get_s_idx(pt)];
            if (ji == pi) {
              out_mass_matrix[mb + ji * D + ji] += 2.0f * contrib;
            } else {
              out_mass_matrix[mb + ji * D + pi] += contrib;
              out_mass_matrix[mb + pi * D + ji] += contrib;
            }
          }
        }
      }
    }
    return true;
  }

  bool compute_crba_backward(
      const std::vector<float>& q,
      const std::vector<float>& grad_mass_matrix,
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,
      std::string& error_out) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || q.size() != static_cast<std::size_t>(batch_size) * D ||
        grad_mass_matrix.size() != static_cast<std::size_t>(batch_size) * D * D ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      error_out = "compute_crba_backward: invalid dimensions or missing dynamics extension";
      return false;
    }

    auto get_s_idx = [](int jt) noexcept { return (jt >= 3) ? (jt - 3) : (3 + jt); };
    auto compute_Rp = [&](int k, int jt, float ang, float R[9], float p[3]) noexcept {
      const float* ft = &artifact_.fixed_transforms[static_cast<std::size_t>(k) * 12u];
      const float Rf[9] = {ft[0], ft[1], ft[2], ft[4], ft[5], ft[6], ft[8], ft[9], ft[10]};
      p[0] = ft[3]; p[1] = ft[7]; p[2] = ft[11];
      if (jt < 0) { std::memcpy(R, Rf, sizeof(Rf)); return; }
      if (jt >= 3) {
        const float s = std::sin(ang), c = std::cos(ang);
        float Rj[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const int ax = jt - 3;
        if (ax == 0) { Rj[4] = c; Rj[5] = -s; Rj[7] = s; Rj[8] = c; }
        else if (ax == 1) { Rj[0] = c; Rj[2] = s; Rj[6] = -s; Rj[8] = c; }
        else { Rj[0] = c; Rj[1] = -s; Rj[3] = s; Rj[4] = c; }
        for (int r = 0; r < 3; ++r)
          for (int cc = 0; cc < 3; ++cc)
            R[r * 3 + cc] = Rf[r * 3 + 0] * Rj[cc] + Rf[r * 3 + 1] * Rj[3 + cc] + Rf[r * 3 + 2] * Rj[6 + cc];
      } else {
        std::memcpy(R, Rf, sizeof(Rf));
        p[0] += Rf[0 * 3 + jt] * ang; p[1] += Rf[1 * 3 + jt] * ang; p[2] += Rf[2 * 3 + jt] * ang;
      }
    };
    auto sp_Xv = [](const float R[9], const float p[3], const float v[6], float o[6]) noexcept {
      const float u0 = v[3] + (v[1] * p[2] - v[2] * p[1]);
      const float u1 = v[4] + (v[2] * p[0] - v[0] * p[2]);
      const float u2 = v[5] + (v[0] * p[1] - v[1] * p[0]);
      for (int i = 0; i < 3; ++i) {
        o[i]     = R[0 * 3 + i] * v[0] + R[1 * 3 + i] * v[1] + R[2 * 3 + i] * v[2];
        o[3 + i] = R[0 * 3 + i] * u0   + R[1 * 3 + i] * u1   + R[2 * 3 + i] * u2;
      }
    };
    auto sp_XTf = [](const float R[9], const float p[3], const float f[6], float o[6]) noexcept {
      float Rf[3];
      for (int i = 0; i < 3; ++i) Rf[i] = R[i * 3 + 0] * f[3] + R[i * 3 + 1] * f[4] + R[i * 3 + 2] * f[5];
      for (int i = 0; i < 3; ++i) o[3 + i] = Rf[i];
      o[0] = (R[0] * f[0] + R[1] * f[1] + R[2] * f[2]) + (p[1] * Rf[2] - p[2] * Rf[1]);
      o[1] = (R[3] * f[0] + R[4] * f[1] + R[5] * f[2]) + (p[2] * Rf[0] - p[0] * Rf[2]);
      o[2] = (R[6] * f[0] + R[7] * f[1] + R[8] * f[2]) + (p[0] * Rf[1] - p[1] * Rf[0]);
    };
    auto dot_crf_S = [](const float a[6], const float b[6], int s) noexcept -> float {
      switch (s) {
        case 0: return -a[1]*b[2] + a[2]*b[1] - a[4]*b[5] + a[5]*b[4];
        case 1: return  a[0]*b[2] - a[2]*b[0] + a[3]*b[5] - a[5]*b[3];
        case 2: return -a[0]*b[1] + a[1]*b[0] - a[3]*b[4] + a[4]*b[3];
        case 3: return -a[1]*b[5] + a[2]*b[4];
        case 4: return  a[0]*b[5] - a[2]*b[3];
        default: return -a[0]*b[4] + a[1]*b[3];
      }
    };
    auto dot_crm_S = [](const float a[6], const float b[6], int s) noexcept -> float {
      switch (s) {
        case 0: return -a[1]*b[2] + a[2]*b[1] - a[4]*b[5] + a[5]*b[4];
        case 1: return  a[0]*b[2] - a[2]*b[0] + a[3]*b[5] - a[5]*b[3];
        case 2: return -a[0]*b[1] + a[1]*b[0] - a[3]*b[4] + a[4]*b[3];
        case 3: return -a[4]*b[2] + a[5]*b[1];
        case 4: return  a[3]*b[2] - a[5]*b[0];
        default: return -a[3]*b[1] + a[4]*b[0];
      }
    };

    out_grad_q.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);
    std::vector<std::array<float, 9>> sR(static_cast<std::size_t>(L));
    std::vector<std::array<float, 3>> sp(static_cast<std::size_t>(L));
    std::vector<std::array<float, 36>> Ic(static_cast<std::size_t>(L));
    std::vector<std::array<float, 36>> Ic_bar(static_cast<std::size_t>(L));

    for (int b = 0; b < batch_size; ++b) {
      const std::size_t qb = static_cast<std::size_t>(b) * D;
      const std::size_t mb = static_cast<std::size_t>(b) * D * D;
      for (int k = 0; k < L; ++k) {
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k];
        float q_eff = (jt >= 0 && ji >= 0)
                          ? (artifact_.joint_offset_map[k * 2] * q[qb + ji] + artifact_.joint_offset_map[k * 2 + 1])
                          : 0.0f;
        compute_Rp(k, jt, q_eff, sR[k].data(), sp[k].data());
        const float cx = artifact_.link_masses_com[k * 4 + 0], cy = artifact_.link_masses_com[k * 4 + 1];
        const float cz = artifact_.link_masses_com[k * 4 + 2], m  = artifact_.link_masses_com[k * 4 + 3];
        const float ixx = artifact_.link_inertias[k * 8 + 0], iyy = artifact_.link_inertias[k * 8 + 1];
        const float izz = artifact_.link_inertias[k * 8 + 2], ixy = artifact_.link_inertias[k * 8 + 3];
        const float ixz = artifact_.link_inertias[k * 8 + 4], iyz = artifact_.link_inertias[k * 8 + 5];
        auto& I = Ic[k]; I.fill(0.0f); Ic_bar[k].fill(0.0f);
        I[0] = ixx + m * (cy * cy + cz * cz); I[1] = ixy - m * cx * cy; I[2] = ixz - m * cx * cz;
        I[6] = I[1]; I[7] = iyy + m * (cx * cx + cz * cz); I[8] = iyz - m * cy * cz;
        I[12] = I[2]; I[13] = I[8]; I[14] = izz + m * (cx * cx + cy * cy);
        I[4] = -m * cz; I[5] = m * cy; I[9] = m * cz; I[11] = -m * cx;
        I[15] = -m * cy; I[16] = m * cx; I[19] = m * cz; I[20] = -m * cy;
        I[24] = -m * cz; I[26] = m * cx; I[30] = m * cy; I[31] = -m * cx;
        I[21] = m; I[28] = m; I[35] = m;
      }
      for (int k = L - 1; k >= 0; --k) {
        const int p = artifact_.link_map[k];
        if (p < 0 || p == k || p >= L) continue;
        for (int col = 0; col < 6; ++col) {
          float basis[6] = {}, xcol[6], fcol[6], pcol[6];
          basis[col] = 1.0f;
          sp_Xv(sR[k].data(), sp[k].data(), basis, xcol);
          for (int r = 0; r < 6; ++r) {
            float s = 0.0f; for (int c = 0; c < 6; ++c) s += Ic[k][r * 6 + c] * xcol[c]; fcol[r] = s;
          }
          sp_XTf(sR[k].data(), sp[k].data(), fcol, pcol);
          for (int r = 0; r < 6; ++r) Ic[p][r * 6 + col] += pcol[r];
        }
      }
      for (int k = 0; k < L; ++k) {
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k];
        if (jt < 0 || ji < 0) continue;
        const float mult = artifact_.joint_offset_map[k * 2];
        const int si = get_s_idx(jt);
        std::vector<int> chain;
        std::vector<std::array<float, 6>> f_chain;
        std::array<float, 6> f{};
        for (int r = 0; r < 6; ++r) f[r] = mult * Ic[k][r * 6 + si];
        chain.push_back(k); f_chain.push_back(f);
        int cur = k;
        while (true) {
          const int p = artifact_.link_map[cur];
          if (p < 0 || p == cur || p >= L) break;
          std::array<float, 6> pf{};
          sp_XTf(sR[cur].data(), sp[cur].data(), f.data(), pf.data());
          f = pf; cur = p; chain.push_back(cur); f_chain.push_back(f);
        }
        float fbar[6] = {};
        for (int ci = static_cast<int>(chain.size()) - 1; ci >= 0; --ci) {
          const int cl = chain[ci];
          const int ct = artifact_.joint_map_type[cl], cidx = artifact_.joint_map[cl];
          if (ct >= 0 && cidx >= 0) {
            float w = 0.0f;
            if (cl == k) w = grad_mass_matrix[mb + ji * D + ji];
            else if (cidx == ji) w = 2.0f * grad_mass_matrix[mb + ji * D + ji];
            else w = grad_mass_matrix[mb + ji * D + cidx] + grad_mass_matrix[mb + cidx * D + ji];
            fbar[get_s_idx(ct)] += w * artifact_.joint_offset_map[cl * 2];
          }
          if (ci > 0) {
            const int ch = chain[ci - 1];
            float xfbar[6];
            sp_Xv(sR[ch].data(), sp[ch].data(), fbar, xfbar);
            const int cht = artifact_.joint_map_type[ch], chi = artifact_.joint_map[ch];
            if (cht >= 0 && chi >= 0) {
              out_grad_q[qb + chi] += artifact_.joint_offset_map[ch * 2] * dot_crf_S(xfbar, f_chain[ci - 1].data(), get_s_idx(cht));
            }
            std::memcpy(fbar, xfbar, sizeof(fbar));
          }
        }
        for (int r = 0; r < 6; ++r) Ic_bar[k][r * 6 + si] += mult * fbar[r];
      }
      for (int k = 0; k < L; ++k) {
        const int p = artifact_.link_map[k];
        if (p < 0 || p == k || p >= L) continue;
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k];
        const bool movable = (jt >= 0 && ji >= 0);
        const int si = movable ? get_s_idx(jt) : 0;
        float pos_grad = 0.0f;
        for (int col = 0; col < 6; ++col) {
          float basis[6] = {}, cm[6], cf[6], pfa[6], cfa[6], cma[6];
          basis[col] = 1.0f;
          sp_Xv(sR[k].data(), sp[k].data(), basis, cm);
          for (int r = 0; r < 6; ++r) {
            float s = 0.0f; for (int c = 0; c < 6; ++c) s += Ic[k][r * 6 + c] * cm[c]; cf[r] = s;
          }
          for (int r = 0; r < 6; ++r) pfa[r] = Ic_bar[p][r * 6 + col];
          sp_Xv(sR[k].data(), sp[k].data(), pfa, cfa);
          if (movable) pos_grad += dot_crf_S(cfa, cf, si);
          for (int cc = 0; cc < 6; ++cc) {
            float s = 0.0f; for (int r = 0; r < 6; ++r) s += Ic[k][r * 6 + cc] * cfa[r]; cma[cc] = s;
          }
          if (movable) pos_grad -= dot_crm_S(cma, cm, si);
          for (int r = 0; r < 6; ++r)
            for (int cc = 0; cc < 6; ++cc) Ic_bar[k][r * 6 + cc] += cfa[r] * cm[cc];
        }
        if (movable) out_grad_q[qb + ji] += artifact_.joint_offset_map[k * 2] * pos_grad;
      }
    }
    return true;
  }

  bool compute_rnea_backward(
      const std::vector<float>& q,
      const std::vector<float>& qd,
      const std::vector<float>& forward_cache,
      const std::vector<float>& grad_tau,
      std::int32_t batch_size,
      std::vector<float>& out_grad_q,
      std::vector<float>& out_grad_qd,
      std::vector<float>& out_grad_qdd,
      std::string& error_out) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    if (batch_size <= 0 || q.size() != static_cast<std::size_t>(batch_size) * D ||
        qd.size() != static_cast<std::size_t>(batch_size) * D ||
        grad_tau.size() != static_cast<std::size_t>(batch_size) * D ||
        forward_cache.size() != static_cast<std::size_t>(batch_size) * L * 20u ||
        artifact_.link_masses_com.size() != static_cast<std::size_t>(L) * 4u ||
        artifact_.link_inertias.size() != static_cast<std::size_t>(L) * 8u) {
      error_out = "compute_rnea_backward: invalid dimensions or missing dynamics extension";
      return false;
    }

    auto get_s_idx = [](int jt) noexcept { return (jt >= 3) ? (jt - 3) : (3 + jt); };
    auto compute_Rp = [&](int k, int jt, float ang, float R[9], float p[3]) noexcept {
      const float* ft = &artifact_.fixed_transforms[static_cast<std::size_t>(k) * 12u];
      const float Rf[9] = {ft[0], ft[1], ft[2], ft[4], ft[5], ft[6], ft[8], ft[9], ft[10]};
      p[0] = ft[3]; p[1] = ft[7]; p[2] = ft[11];
      if (jt < 0) { std::memcpy(R, Rf, sizeof(Rf)); return; }
      if (jt >= 3) {
        const float s = std::sin(ang), c = std::cos(ang);
        float Rj[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const int ax = jt - 3;
        if (ax == 0) { Rj[4] = c; Rj[5] = -s; Rj[7] = s; Rj[8] = c; }
        else if (ax == 1) { Rj[0] = c; Rj[2] = s; Rj[6] = -s; Rj[8] = c; }
        else { Rj[0] = c; Rj[1] = -s; Rj[3] = s; Rj[4] = c; }
        for (int r = 0; r < 3; ++r)
          for (int cc = 0; cc < 3; ++cc)
            R[r * 3 + cc] = Rf[r * 3 + 0] * Rj[cc] + Rf[r * 3 + 1] * Rj[3 + cc] + Rf[r * 3 + 2] * Rj[6 + cc];
      } else {
        std::memcpy(R, Rf, sizeof(Rf));
        p[0] += Rf[0 * 3 + jt] * ang; p[1] += Rf[1 * 3 + jt] * ang; p[2] += Rf[2 * 3 + jt] * ang;
      }
    };
    auto sp_Xv = [](const float R[9], const float p[3], const float v[6], float o[6]) noexcept {
      const float u0 = v[3] + (v[1] * p[2] - v[2] * p[1]);
      const float u1 = v[4] + (v[2] * p[0] - v[0] * p[2]);
      const float u2 = v[5] + (v[0] * p[1] - v[1] * p[0]);
      for (int i = 0; i < 3; ++i) {
        o[i]     = R[0 * 3 + i] * v[0] + R[1 * 3 + i] * v[1] + R[2 * 3 + i] * v[2];
        o[3 + i] = R[0 * 3 + i] * u0   + R[1 * 3 + i] * u1   + R[2 * 3 + i] * u2;
      }
    };
    auto sp_XTf = [](const float R[9], const float p[3], const float f[6], float o[6]) noexcept {
      float Rf[3];
      for (int i = 0; i < 3; ++i) Rf[i] = R[i * 3 + 0] * f[3] + R[i * 3 + 1] * f[4] + R[i * 3 + 2] * f[5];
      for (int i = 0; i < 3; ++i) o[3 + i] = Rf[i];
      o[0] = (R[0] * f[0] + R[1] * f[1] + R[2] * f[2]) + (p[1] * Rf[2] - p[2] * Rf[1]);
      o[1] = (R[3] * f[0] + R[4] * f[1] + R[5] * f[2]) + (p[2] * Rf[0] - p[0] * Rf[2]);
      o[2] = (R[6] * f[0] + R[7] * f[1] + R[8] * f[2]) + (p[0] * Rf[1] - p[1] * Rf[0]);
    };
    auto sp_Ia = [&](int k, const float u[6], float o[6]) noexcept {
      const float cx = artifact_.link_masses_com[k * 4 + 0], cy = artifact_.link_masses_com[k * 4 + 1];
      const float cz = artifact_.link_masses_com[k * 4 + 2], m  = artifact_.link_masses_com[k * 4 + 3];
      const float ixx = artifact_.link_inertias[k * 8 + 0], iyy = artifact_.link_inertias[k * 8 + 1];
      const float izz = artifact_.link_inertias[k * 8 + 2], ixy = artifact_.link_inertias[k * 8 + 3];
      const float ixz = artifact_.link_inertias[k * 8 + 4], iyz = artifact_.link_inertias[k * 8 + 5];
      const float h0 = u[3] + u[1] * cz - u[2] * cy;
      const float h1 = u[4] + u[2] * cx - u[0] * cz;
      const float h2 = u[5] + u[0] * cy - u[1] * cx;
      o[3] = m * h0; o[4] = m * h1; o[5] = m * h2;
      o[0] = (ixx * u[0] + ixy * u[1] + ixz * u[2]) + m * (cy * h2 - cz * h1);
      o[1] = (ixy * u[0] + iyy * u[1] + iyz * u[2]) + m * (cz * h0 - cx * h2);
      o[2] = (ixz * u[0] + iyz * u[1] + izz * u[2]) + m * (cx * h1 - cy * h0);
    };
    auto crm = [](const float a[6], const float b[6], float o[6]) noexcept {
      o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0];
      o[3] = (a[1]*b[5] - a[2]*b[4]) + (a[4]*b[2] - a[5]*b[1]);
      o[4] = (a[2]*b[3] - a[0]*b[5]) + (a[5]*b[0] - a[3]*b[2]);
      o[5] = (a[0]*b[4] - a[1]*b[3]) + (a[3]*b[1] - a[4]*b[0]);
    };
    auto crf = [](const float v[6], const float f[6], float o[6]) noexcept {
      o[0] = -v[2]*f[1] + v[1]*f[2] - v[5]*f[4] + v[4]*f[5];
      o[1] =  v[2]*f[0] - v[0]*f[2] + v[5]*f[3] - v[3]*f[5];
      o[2] = -v[1]*f[0] + v[0]*f[1] - v[4]*f[3] + v[3]*f[4];
      o[3] = -v[2]*f[4] + v[1]*f[5];
      o[4] =  v[2]*f[3] - v[0]*f[5];
      o[5] = -v[1]*f[3] + v[0]*f[4];
    };
    auto dot_crf_S = [](const float a[6], const float b[6], int s) noexcept -> float {
      switch (s) {
        case 0: return -a[1]*b[2] + a[2]*b[1] - a[4]*b[5] + a[5]*b[4];
        case 1: return  a[0]*b[2] - a[2]*b[0] + a[3]*b[5] - a[5]*b[3];
        case 2: return -a[0]*b[1] + a[1]*b[0] - a[3]*b[4] + a[4]*b[3];
        case 3: return -a[1]*b[5] + a[2]*b[4];
        case 4: return  a[0]*b[5] - a[2]*b[3];
        default: return -a[0]*b[4] + a[1]*b[3];
      }
    };
    auto dot_crm_S = [](const float a[6], const float b[6], int s) noexcept -> float {
      switch (s) {
        case 0: return -a[1]*b[2] + a[2]*b[1] - a[4]*b[5] + a[5]*b[4];
        case 1: return  a[0]*b[2] - a[2]*b[0] + a[3]*b[5] - a[5]*b[3];
        case 2: return -a[0]*b[1] + a[1]*b[0] - a[3]*b[4] + a[4]*b[3];
        case 3: return -a[4]*b[2] + a[5]*b[1];
        case 4: return  a[3]*b[2] - a[5]*b[0];
        default: return -a[3]*b[1] + a[4]*b[0];
      }
    };

    out_grad_q.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);
    out_grad_qd.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);
    out_grad_qdd.assign(static_cast<std::size_t>(batch_size) * D, 0.0f);
    std::vector<std::array<float, 6>> sv(L), sa(L), sf(L), sa_bar(L), sv_bar(L);
    std::vector<std::array<float, 9>> sR(L);
    std::vector<std::array<float, 3>> sp(L);
    float grav[6] = {0, 0, 0, 0, 0, 9.81f};
    if (artifact_.gravity.size() >= 6u) {
      for (int i = 0; i < 6; ++i) grav[i] = artifact_.gravity[i];
    }

    for (int b = 0; b < batch_size; ++b) {
      const std::size_t qb = static_cast<std::size_t>(b) * D;
      for (int k = 0; k < L; ++k) {
        const std::size_t cb = (static_cast<std::size_t>(b) * L + k) * 20u;
        for (int i = 0; i < 6; ++i) {
          sv[k][i] = forward_cache[cb + i];
          sa[k][i] = forward_cache[cb + 6 + i];
          sf[k][i] = forward_cache[cb + 12 + i];
          sa_bar[k][i] = 0.0f;
          sv_bar[k][i] = 0.0f;
        }
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k];
        float q_eff = (jt >= 0 && ji >= 0)
                          ? (artifact_.joint_offset_map[k * 2] * q[qb + ji] + artifact_.joint_offset_map[k * 2 + 1])
                          : 0.0f;
        compute_Rp(k, jt, q_eff, sR[k].data(), sp[k].data());
      }
      // Pass 1 (root -> leaf)
      for (int k = 0; k < L; ++k) {
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k], p = artifact_.link_map[k];
        const bool is_root = (p < 0 || p == k || p >= L);
        const auto fk = sf[k];
        std::array<float, 6> fbar{};
        float mult = 1.0f;
        if (jt >= 0 && ji >= 0) {
          mult = artifact_.joint_offset_map[k * 2];
          fbar[get_s_idx(jt)] += mult * grad_tau[qb + ji];
        }
        if (!is_root) {
          float xf[6];
          sp_Xv(sR[k].data(), sp[k].data(), sf[p].data(), xf);
          for (int i = 0; i < 6; ++i) fbar[i] += xf[i];
          if (jt >= 0 && ji >= 0) {
            out_grad_q[qb + ji] += mult * dot_crf_S(xf, fk.data(), get_s_idx(jt));
          }
        }
        sf[k] = fbar;
      }
      // Pass 2 (leaf -> root)
      for (int k = L - 1; k >= 0; --k) {
        const int jt = artifact_.joint_map_type[k], ji = artifact_.joint_map[k], p = artifact_.link_map[k];
        const bool is_root = (p < 0 || p == k || p >= L);
        auto ab = sa_bar[k], vb = sv_bar[k], fb = sf[k];
        float t1[6], t2[6];
        sp_Ia(k, fb.data(), t1);
        for (int i = 0; i < 6; ++i) ab[i] += t1[i];
        sp_Ia(k, sv[k].data(), t1);
        crf(fb.data(), t1, t2);
        for (int i = 0; i < 6; ++i) vb[i] -= t2[i];
        crm(sv[k].data(), fb.data(), t1);
        sp_Ia(k, t1, t2);
        for (int i = 0; i < 6; ++i) vb[i] -= t2[i];

        float mult = 1.0f;
        if (jt >= 0 && ji >= 0) {
          mult = artifact_.joint_offset_map[k * 2];
          const int si = get_s_idx(jt);
          const float qd_k = mult * qd[qb + ji];
          out_grad_qdd[qb + ji] += mult * ab[si];
          float crf_va[6]; crf(sv[k].data(), ab.data(), crf_va);
          out_grad_qd[qb + ji] -= mult * crf_va[si];
          float sqd[6] = {}; sqd[si] = qd_k;
          float crf_sa[6]; crf(sqd, ab.data(), crf_sa);
          for (int i = 0; i < 6; ++i) vb[i] += crf_sa[i];
        }
        if (!is_root) {
          float xta[6]; sp_XTf(sR[k].data(), sp[k].data(), ab.data(), xta);
          for (int i = 0; i < 6; ++i) sa_bar[p][i] += xta[i];
          if (jt >= 0 && ji >= 0) {
            float xap[6]; sp_Xv(sR[k].data(), sp[k].data(), sa[p].data(), xap);
            out_grad_q[qb + ji] -= mult * dot_crm_S(ab.data(), xap, get_s_idx(jt));
          }
        } else if (jt >= 0 && ji >= 0) {
          float xag[6]; sp_Xv(sR[k].data(), sp[k].data(), grav, xag);
          out_grad_q[qb + ji] -= mult * dot_crm_S(ab.data(), xag, get_s_idx(jt));
        }
        if (jt >= 0 && ji >= 0) {
          out_grad_qd[qb + ji] += mult * vb[get_s_idx(jt)];
        }
        if (!is_root) {
          float xtv[6]; sp_XTf(sR[k].data(), sp[k].data(), vb.data(), xtv);
          for (int i = 0; i < 6; ++i) sv_bar[p][i] += xtv[i];
          if (jt >= 0 && ji >= 0) {
            float xvp[6]; sp_Xv(sR[k].data(), sp[k].data(), sv[p].data(), xvp);
            out_grad_q[qb + ji] -= mult * dot_crm_S(vb.data(), xvp, get_s_idx(jt));
          }
        }
      }
    }
    return true;
  }

  bool supports_gpu_trajopt_loop() const noexcept override { return true; }

  struct FusedScratch {
    std::vector<float> cumul;
    std::vector<float> spheres;
    std::vector<float> grad_spheres;
    std::vector<float> zero_tp;
    std::vector<float> zero_tq;
    SelfCollisionOutput sc;
    SceneCollisionOutput wc;
    KinematicsBackwardOutput kb;
  };

  bool compute_fk_collision_fused_scratch(
      const std::vector<float>& q_batch,
      const SceneRuntime* scene_rt,
      const FusedFkCollisionParams& params,
      FusedScratch& scratch,
      FusedFkCollisionOutput& out,
      std::string& error_out) {
    if (params.batch_size <= 0 || params.horizon <= 0) {
      error_out = "Invalid batch_size or horizon for compute_fk_collision_fused";
      return false;
    }
    const std::int32_t total_states = params.swept ? (params.batch_size * params.horizon) : params.batch_size;
    const std::size_t ts = static_cast<std::size_t>(total_states);

    const std::vector<float>* cumul_ptr = nullptr;
    const std::vector<float>* spheres_ptr = nullptr;
    if (params.export_fk) {
      if (!compute_kinematics(q_batch, total_states, out.fk, error_out)) return false;
      cumul_ptr = &out.fk.cumul_transforms;
      spheres_ptr = &out.fk.robot_spheres;
    } else {
      if (!compute_kinematics_spheres_only(q_batch, total_states, scratch.cumul, scratch.spheres, error_out)) {
        return false;
      }
      cumul_ptr = &scratch.cumul;
      spheres_ptr = &scratch.spheres;
    }

    const std::size_t sph_grad_sz = spheres_ptr->size();
    std::vector<float>& gs = params.export_grad_spheres ? out.grad_spheres : scratch.grad_spheres;
    const bool need_gs = params.run_kinematics_backward || params.export_grad_spheres;

    const bool do_self = params.check_self_collision && params.self_collision_weight > 0.0f;
    const bool do_world = params.check_world_collision && scene_rt != nullptr && params.world_collision_weight > 0.0f;

    if (do_self) {
      if (!compute_self_collision(*spheres_ptr, total_states, params.self_collision_weight,
                                  params.self_collision_mode, scratch.sc, error_out)) {
        return false;
      }
      out.self_distances.swap(scratch.sc.distances);
      if (need_gs) {
        gs.swap(scratch.sc.sphere_gradients);
      }
    } else {
      out.self_distances.assign(ts, 0.0f);
      if (need_gs) gs.assign(sph_grad_sz, 0.0f);
    }

    if (do_world) {
      // Accumulate directly into gs when do_self already populated it, avoiding an extra full-buffer copy/add.
      if (need_gs) {
        scratch.wc.sphere_gradients.swap(gs);
      }
      if (do_self && need_gs) {
        scratch.wc.distances.assign(ts, 0.0f);
      }
      const bool accum_into_gs = (do_self && need_gs);
      if (params.swept) {
        SweptSceneCollisionOptions opt;
        opt.sum_distance = true;
        opt.accumulate = accum_into_gs;
        opt.enable_speed_metric = params.enable_speed_metric;
        opt.sphere_collision_mask = params.sphere_collision_mask;
        opt.speed_dt = params.speed_dt;
        if (!compute_scene_collision_swept(*spheres_ptr, params.batch_size, params.horizon, *scene_rt,
                                           params.world_collision_weight, params.world_activation_distance,
                                           opt, scratch.wc, error_out)) {
          return false;
        }
      } else {
        SceneCollisionOptions opt;
        opt.sum_distance = true;
        opt.accumulate = accum_into_gs;
        opt.sphere_collision_mask = params.sphere_collision_mask;
        if (!compute_scene_collision(*spheres_ptr, total_states, *scene_rt,
                                     params.world_collision_weight, params.world_activation_distance,
                                     opt, scratch.wc, error_out)) {
          return false;
        }
      }
      out.world_distances.swap(scratch.wc.distances);
      if (need_gs) {
        gs.swap(scratch.wc.sphere_gradients);
      }
    } else {
      out.world_distances.assign(ts, 0.0f);
    }

    if (params.run_kinematics_backward) {
      compute_kinematics_backward_spheres_only(
          *cumul_ptr, gs, out.self_distances, out.world_distances, total_states, out.grad_q);
    }
    return true;
  }

  bool compute_fk_collision_fused(
      const std::vector<float>& q_batch,
      const SceneRuntime* scene_rt,
      const FusedFkCollisionParams& params,
      FusedFkCollisionOutput& out,
      std::string& error_out) override {
    FusedScratch scratch;
    return compute_fk_collision_fused_scratch(q_batch, scene_rt, params, scratch, out, error_out);
  }

  bool solve_trajopt_lbfgs_loop(
      const std::vector<float>& init_actions,
      const SceneRuntime* scene_rt,
      const TrajOptLbfgsLoopParams& params,
      TrajOptLbfgsLoopOutput& out,
      std::string& err) override {
    const std::int32_t B = params.batch_size;
    const std::int32_t K = params.num_knots;
    const std::int32_t H = params.padded_horizon;
    const std::int32_t D = artifact_.num_dof;
    const std::int32_t T = artifact_.num_tool_frames;
    const std::int32_t opt_dim = K * D;
    const std::int32_t K_ls = static_cast<std::int32_t>(params.ls_params.scales.size());
    const std::int32_t M_hist = params.lbfgs_params.history_m;

    if (B <= 0 || K <= 0 || H <= 1 || D <= 0 || opt_dim <= 0 ||
        K_ls <= 0 || K_ls > TargetLimits::kMaxLineSearchProbes || M_hist <= 0 ||
        params.iterations < 0) {
      err = "Invalid dimensions for CPU solve_trajopt_lbfgs_loop";
      return false;
    }
    const std::size_t BD = static_cast<std::size_t>(B) * static_cast<std::size_t>(D);
    if (params.start_pos.size() != BD || params.start_vel.size() != BD ||
        params.start_acc.size() != BD || params.start_jerk.size() != BD ||
        params.goal_pos.size() != BD || params.traj_dt.size() != static_cast<std::size_t>(B) ||
        params.implicit_goal.size() != static_cast<std::size_t>(B) ||
        params.lbfgs_params.step_max.size() != static_cast<std::size_t>(opt_dim)) {
      err = "Boundary/step_max buffer size mismatch in CPU solve_trajopt_lbfgs_loop";
      return false;
    }
    if (params.init_from_actions &&
        init_actions.size() != static_cast<std::size_t>(B) * static_cast<std::size_t>(opt_dim)) {
      err = "init_actions size mismatch in CPU solve_trajopt_lbfgs_loop";
      return false;
    }
    if (!params.init_from_actions &&
        (static_cast<std::int32_t>(cached_ls_.size()) != B ||
         static_cast<std::int32_t>(cached_lbfgs_.size()) != B)) {
      err = "CPU solve_trajopt_lbfgs_loop continuation called without prior init";
      return false;
    }

    if (params.init_from_actions) {
      if (params.clear_history || static_cast<std::int32_t>(cached_ls_.size()) != B) {
        cached_ls_.assign(static_cast<std::size_t>(B), LineSearchState{});
        cached_lbfgs_.assign(static_cast<std::size_t>(B), LbfgsState{});
      }
    }

    const bool do_self = params.check_self_collision && params.self_collision_weight > 0.0f;
    const bool scene_has_obs = (scene_rt != nullptr) &&
        (!scene_rt->data().cuboids.empty() || !scene_rt->data().capsules.empty() ||
         !scene_rt->data().cylinders.empty() || !scene_rt->data().voxel_grids.empty() ||
         !scene_rt->data().meshes.empty());
    const bool do_world = params.check_world_collision && scene_has_obs && params.world_collision_weight > 0.0f;

    out.best_action.assign(static_cast<std::size_t>(B) * static_cast<std::size_t>(opt_dim), 0.0f);
    out.best_cost.assign(static_cast<std::size_t>(B), 0.0f);

    // Per-seed boundary slices (prepared once outside the L-BFGS loop)
    struct SeedBoundary {
      std::vector<float> sp, sv, sa, sj, gp, dt1;
      std::vector<std::uint32_t> imp1;
    };
    std::vector<SeedBoundary> bounds(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
      const std::size_t boff_d = static_cast<std::size_t>(b) * static_cast<std::size_t>(D);
      bounds[b].sp.assign(params.start_pos.data() + boff_d, params.start_pos.data() + boff_d + D);
      bounds[b].sv.assign(params.start_vel.data() + boff_d, params.start_vel.data() + boff_d + D);
      bounds[b].sa.assign(params.start_acc.data() + boff_d, params.start_acc.data() + boff_d + D);
      bounds[b].sj.assign(params.start_jerk.data() + boff_d, params.start_jerk.data() + boff_d + D);
      bounds[b].gp.assign(params.goal_pos.data() + boff_d, params.goal_pos.data() + boff_d + D);
      bounds[b].dt1 = {params.traj_dt[static_cast<std::size_t>(b)]};
      bounds[b].imp1 = {params.implicit_goal[static_cast<std::size_t>(b)]};
    }

    // Barrier-free per-seed parallelism: 1 dispatch for the ENTIRE 50-iter loop, keeping all B=4 seeds
    // pinned on QCS8275's 4 fast Gold cores with zero per-iteration barrier stalls or Silver-core tail latency.
    std::vector<std::uint8_t> per_ok(static_cast<std::size_t>(B), 1u);
    std::vector<std::string> per_err(static_cast<std::size_t>(B));

    cpu_thread_pool().parallel_for(B, 2, [&](int b_begin, int b_end) {
      std::vector<float> zero_d(static_cast<std::size_t>(D), 0.0f);
      std::vector<float> empty_f;
      std::vector<std::int32_t> z1{0};
      std::vector<std::int32_t> z_k(static_cast<std::size_t>(K_ls), 0);
      std::vector<float> dt_k(static_cast<std::size_t>(K_ls));
      BSplineForwardOutput bs;
      CspaceStateCostOutput cs_out;
      FusedScratch fused_scratch;
      FusedFkCollisionOutput fk_fused;
      BSplineBackwardOutput bwd;
      std::vector<float> cand_cost;
      std::vector<float> cand_grad;

      for (int b = b_begin; b < b_end; ++b) {
        std::string lerr;
        const std::size_t boff_opt = static_cast<std::size_t>(b) * static_cast<std::size_t>(opt_dim);
        const SeedBoundary& sb = bounds[static_cast<std::size_t>(b)];
        std::fill(dt_k.begin(), dt_k.end(), sb.dt1[0]);

        auto eval_local = [&](const std::vector<float>& knots_in, std::int32_t M,
                              std::vector<float>& out_c, std::vector<float>& out_g) -> bool {
          BSplineForwardParams fp;
          fp.batch_size = M;
          fp.num_knots = K;
          fp.degree = 3;
          fp.interpolation_steps = params.interpolation_steps;
          fp.padded_horizon = H;
          const auto& idx_vec = (M == 1) ? z1 : z_k;
          if (!compute_bspline_forward(
                  knots_in, sb.sp, sb.sv, sb.sa, sb.sj, sb.gp, zero_d, zero_d, zero_d,
                  idx_vec, idx_vec, sb.dt1, sb.imp1, fp, bs, lerr)) {
            return false;
          }
          CspaceStateCostParams csp = params.cspace_params;
          csp.batch_size = M;
          csp.horizon = H;
          csp.compute_effort = false;
          csp.write_state_grad = true;
          csp.write_effort_grad = false;
          const auto& dt_vec = (M == 1) ? sb.dt1 : dt_k;
          if (!compute_cspace_state_cost(
                  bs.position, bs.velocity, bs.acceleration, bs.jerk, empty_f,
                  dt_vec, sb.gp, idx_vec, csp, cs_out, lerr)) {
            return false;
          }
          if (do_self || do_world) {
            FusedFkCollisionParams fkp;
            fkp.batch_size = params.swept ? M : (M * H);
            fkp.horizon = params.swept ? H : 1;
            fkp.swept = params.swept;
            fkp.enable_speed_metric = params.enable_speed_metric;
            if (params.swept && params.enable_speed_metric) {
              fkp.speed_dt.assign(static_cast<std::size_t>(M), params.traj_dt[0]);
            }
            fkp.check_self_collision = do_self;
            fkp.self_collision_weight = params.self_collision_weight;
            fkp.self_collision_mode = params.self_collision_mode;
            fkp.check_world_collision = do_world;
            fkp.world_collision_weight = params.world_collision_weight;
            fkp.world_activation_distance = params.world_activation_distance;
            fkp.sphere_collision_mask = params.sphere_collision_mask;
            fkp.run_kinematics_backward = true;
            fkp.export_fk = false;
            fkp.export_grad_spheres = false;
            if (!compute_fk_collision_fused_scratch(
                    bs.position, scene_rt, fkp, fused_scratch, fk_fused, lerr)) {
              return false;
            }
          } else {
            fk_fused.world_distances.clear();
            fk_fused.self_distances.clear();
            fk_fused.grad_q.clear();
          }
          if (!compute_trajopt_cost_reduce(
                  cs_out.cost, fk_fused.world_distances, fk_fused.self_distances,
                  empty_f, empty_f, M, H, T, false, out_c, lerr)) {
            return false;
          }
          BSplineBackwardParams bp;
          bp.batch_size = M;
          bp.num_knots = K;
          bp.degree = 3;
          bp.interpolation_steps = params.interpolation_steps;
          bp.padded_horizon = H;
          bp.use_effort = false;
          if (!compute_bspline_backward(
                  cs_out.grad_pos, cs_out.grad_vel, cs_out.grad_acc, cs_out.grad_jerk,
                  fk_fused.grad_q, empty_f, empty_f, empty_f,
                  sb.dt1, idx_vec, sb.imp1, bp, bwd, lerr)) {
            return false;
          }
          out_g.swap(bwd.grad_knots);
          return true;
        };

        LineSearchState& ls_st = cached_ls_[static_cast<std::size_t>(b)];
        LbfgsState& lb_st = cached_lbfgs_[static_cast<std::size_t>(b)];

        if (params.init_from_actions) {
          std::vector<float> act(init_actions.data() + boff_opt, init_actions.data() + boff_opt + opt_dim);
          std::vector<float> c0, g0;
          if (!eval_local(act, 1, c0, g0)) {
            per_ok[static_cast<std::size_t>(b)] = 0u;
            per_err[static_cast<std::size_t>(b)] = lerr;
            continue;
          }
          ls_st.best_cost = c0;
          ls_st.best_action = act;
          ls_st.exploration_cost = c0;
          ls_st.exploration_action = act;
          ls_st.exploration_gradient = g0;
          ls_st.selected_cost = c0;
          ls_st.selected_action = act;
          ls_st.selected_gradient = g0;
          ls_st.beta.assign(1, 1.0f);
          ls_st.best_iteration.assign(1, 1);
          ls_st.current_iteration.assign(1, 1);
          ls_st.converged.assign(1, 0u);
          ls_st.curvature_update_valid.assign(1, 0u);
          ls_st.line_search_status.assign(1, 0);
          ls_st.line_search_index.assign(1, 0);

          lb_st.x_0 = act;
          lb_st.grad_0 = g0;
          lb_st.step_direction.assign(static_cast<std::size_t>(opt_dim), 0.0f);
          float max_ratio = 1.0f;
          for (int i = 0; i < opt_dim; ++i) {
            const float raw = -params.lbfgs_initial_step_scale * g0[static_cast<std::size_t>(i)];
            max_ratio = std::max(max_ratio, std::fabs(raw) / std::max(params.lbfgs_params.step_max[static_cast<std::size_t>(i)], 1.0e-6f));
          }
          for (int i = 0; i < opt_dim; ++i) {
            lb_st.step_direction[static_cast<std::size_t>(i)] =
                (-params.lbfgs_initial_step_scale * g0[static_cast<std::size_t>(i)]) / max_ratio;
          }
          const std::size_t exp_rho = static_cast<std::size_t>(M_hist);
          const std::size_t exp_ys = static_cast<std::size_t>(M_hist) * static_cast<std::size_t>(opt_dim);
          if (params.clear_history || lb_st.rho_buffer.size() != exp_rho ||
              lb_st.y_buffer.size() != exp_ys || lb_st.s_buffer.size() != exp_ys) {
            lb_st.rho_buffer.assign(exp_rho, 0.0f);
            lb_st.y_buffer.assign(exp_ys, 0.0f);
            lb_st.s_buffer.assign(exp_ys, 0.0f);
            lb_st.history_head.assign(1, 0);
            lb_st.history_count.assign(1, 0);
          }
          lb_st.candidates.assign(static_cast<std::size_t>(K_ls) * static_cast<std::size_t>(opt_dim), 0.0f);
          for (int k = 0; k < K_ls; ++k) {
            const float alpha = ls_st.beta[0] * params.ls_params.scales[static_cast<std::size_t>(k)];
            for (int i = 0; i < opt_dim; ++i) {
              lb_st.candidates[static_cast<std::size_t>(k * opt_dim + i)] =
                  act[static_cast<std::size_t>(i)] + alpha * lb_st.step_direction[static_cast<std::size_t>(i)];
            }
          }
        }

        for (int iter = 0; iter < params.iterations; ++iter) {
          if (!eval_local(lb_st.candidates, K_ls, cand_cost, cand_grad)) {
            per_ok[static_cast<std::size_t>(b)] = 0u;
            per_err[static_cast<std::size_t>(b)] = lerr;
            break;
          }
          if (!compute_line_search_step(
                  cand_cost, lb_st.candidates, cand_grad, lb_st.step_direction,
                  1, opt_dim, params.ls_params, ls_st, lerr)) {
            per_ok[static_cast<std::size_t>(b)] = 0u;
            per_err[static_cast<std::size_t>(b)] = lerr;
            break;
          }
          if (!(params.skip_last_lbfgs_step && iter + 1 == params.iterations)) {
            const auto& l_act = params.use_exploration_for_lbfgs ? ls_st.exploration_action : ls_st.selected_action;
            const auto& l_grd = params.use_exploration_for_lbfgs ? ls_st.exploration_gradient : ls_st.selected_gradient;
            if (!compute_lbfgs_step(
                    l_act, l_grd, ls_st.curvature_update_valid, ls_st.line_search_status, ls_st.beta,
                    1, opt_dim, params.lbfgs_params, lb_st, lerr)) {
              per_ok[static_cast<std::size_t>(b)] = 0u;
              per_err[static_cast<std::size_t>(b)] = lerr;
              break;
            }
          }
        }

        if (per_ok[static_cast<std::size_t>(b)]) {
          std::copy_n(ls_st.best_action.data(), opt_dim, out.best_action.data() + boff_opt);
          out.best_cost[static_cast<std::size_t>(b)] = ls_st.best_cost[0];
        }
      }
    });

    for (int b = 0; b < B; ++b) {
      if (!per_ok[static_cast<std::size_t>(b)]) {
        err = per_err[static_cast<std::size_t>(b)];
        return false;
      }
    }
    return true;
  }

 private:
  struct LinkPairGroup {
    int link_a = 0;
    int link_b = 0;
    std::size_t offset = 0;
    std::size_t count = 0;
  };

  void build_self_collision_link_groups() {
    const int L = artifact_.num_links;
    const int S = artifact_.num_spheres;
    const int P = artifact_.num_self_collision_pairs;
    if (L <= 0 || S <= 0 || P <= 0 ||
        artifact_.link_sphere_map.size() != static_cast<std::size_t>(S) ||
        artifact_.self_collision_pairs.size() < static_cast<std::size_t>(P) * 2u) {
      return;
    }
    struct KeyPair {
      int la;
      int lb;
      int a;
      int c;
      int orig;
    };
    std::vector<KeyPair> items;
    items.reserve(static_cast<std::size_t>(P));
    for (int p = 0; p < P; ++p) {
      const int a = artifact_.self_collision_pairs[static_cast<std::size_t>(p) * 2u + 0u];
      const int c = artifact_.self_collision_pairs[static_cast<std::size_t>(p) * 2u + 1u];
      if (a < 0 || a >= S || c < 0 || c >= S) return;
      int la = artifact_.link_sphere_map[static_cast<std::size_t>(a)];
      int lb = artifact_.link_sphere_map[static_cast<std::size_t>(c)];
      if (la < 0 || la >= L || lb < 0 || lb >= L) return;
      if (la > lb) std::swap(la, lb);
      items.push_back(KeyPair{la, lb, a, c, p});
    }
    std::sort(items.begin(), items.end(), [](const KeyPair& x, const KeyPair& y) {
      if (x.la != y.la) return x.la < y.la;
      if (x.lb != y.lb) return x.lb < y.lb;
      return x.orig < y.orig;
    });
    sc_grouped_pairs_.clear();
    sc_grouped_pairs_.reserve(static_cast<std::size_t>(P) * 2u);
    sc_link_groups_.clear();
    std::size_t i = 0;
    while (i < items.size()) {
      const int la = items[i].la;
      const int lb = items[i].lb;
      const std::size_t start_off = sc_grouped_pairs_.size() / 2u;
      while (i < items.size() && items[i].la == la && items[i].lb == lb) {
        sc_grouped_pairs_.push_back(items[i].a);
        sc_grouped_pairs_.push_back(items[i].c);
        ++i;
      }
      sc_link_groups_.push_back(LinkPairGroup{la, lb, start_off, (sc_grouped_pairs_.size() / 2u) - start_off});
    }
  }

  RobotArtifact artifact_;
  std::vector<LinkPairGroup> sc_link_groups_;
  std::vector<std::int32_t> sc_grouped_pairs_;
  std::vector<LineSearchState> cached_ls_;
  std::vector<LbfgsState> cached_lbfgs_;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(const RobotArtifact& artifact) {
  return std::make_unique<CpuBackend>(artifact);
}

}  // namespace vkrobo
