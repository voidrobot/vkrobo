// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/compute_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace vkrobo {
namespace {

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
  explicit CpuBackend(const RobotArtifact& artifact) : artifact_(artifact) {}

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

    float local_m[12];

    for (int b = 0; b < batch_size; ++b) {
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
    std::vector<Vec3> link_moment(static_cast<std::size_t>(L));
    std::vector<Vec3> link_force(static_cast<std::size_t>(L));

    for (int b = 0; b < batch_size; ++b) {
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
    return true;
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

    std::vector<Vec4> padded(static_cast<std::size_t>(S));
    std::vector<float> best_d(static_cast<std::size_t>(S));
    std::vector<int> best_partner(static_cast<std::size_t>(S));

    for (int b = 0; b < batch_size; ++b) {
      const float* sph_in = robot_spheres.data() + static_cast<std::size_t>(b * S * 4);
      float* grad_out = out.sphere_gradients.data() + static_cast<std::size_t>(b * S * 4);
      for (int s = 0; s < S; ++s) {
        padded[static_cast<std::size_t>(s)] = Vec4{
            sph_in[s * 4 + 0],
            sph_in[s * 4 + 1],
            sph_in[s * 4 + 2],
            sph_in[s * 4 + 3] + artifact_.self_collision_offsets[static_cast<std::size_t>(s)],
        };
      }

      if (mode == SelfCollisionMode::kMax) {
        float max_d = 0.0f;
        int max_a = -1;
        int max_b = -1;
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

    for (int b = 0; b < batch_size; ++b) {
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
    if (batch_size <= 0 || opt_dim <= 0 || K <= 0 || K > 32) {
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
    if (batch_size <= 0 || opt_dim <= 0 || M <= 0 || M > 128 || K <= 0 || K > 32) {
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
        K <= 0 || K > 32 || M <= 0 || M > 128 || config.lbfgs_iterations < 0) {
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

    auto eval_ik_rollout = [&](const std::vector<float>& q_in, std::int32_t n_eval, std::int32_t seeds_per_goal,
                               std::vector<float>& total_cost, std::vector<float>& total_grad) -> bool {
      pose_params.num_seeds = seeds_per_goal;
      std::vector<float> zero_tool_pos(static_cast<std::size_t>(n_eval) * artifact_.num_tool_frames * 3u, 0.0f);
      std::vector<float> zero_tool_quat(static_cast<std::size_t>(n_eval) * artifact_.num_tool_frames * 4u, 0.0f);

      RolloutStepOutput ro{};
      const float sc_w = config.check_self_collision ? config.self_collision_weight : 0.0f;
      if (!compute_rollout_step(
              q_in, n_eval, active_scene, sc_w, SelfCollisionMode::kMax, config.scene_collision_weight,
              config.optimizer_collision_activation_distance, zero_tool_pos, zero_tool_quat, sphere_collision_mask,
              ro, error_out)) {
        return false;
      }

      PoseCostOutput pose_out{};
      if (!compute_pose_cost(
              ro.kinematics.tool_positions, ro.kinematics.tool_quaternions_wxyz, ro.kinematics.tool_jacobians,
              goal_positions, goal_quaternions_wxyz, n_eval, pose_params, pose_out, error_out)) {
        return false;
      }

      BoundCostOutput bound_out{};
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

 private:
  RobotArtifact artifact_;
};

}  // namespace

std::unique_ptr<ComputeBackend> create_cpu_backend(const RobotArtifact& artifact) {
  return std::make_unique<CpuBackend>(artifact);
}

}  // namespace vkrobo
