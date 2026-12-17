// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/pose_calibration.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

#include "vkrobo/compute_backend.h"
#include "vkrobo/mesh_bvh.h"

namespace vkrobo {
namespace {

using Point = std::array<float, 3>;
using Mat4 = std::array<float, 16>;

constexpr Mat4 kIdentity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
constexpr float kPi = 3.14159265358979323846f;

inline bool is_finite_pt(const Point& p) noexcept {
  return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

bool validate_transform(const Mat4& t, std::string& err) {
  for (float x : t) {
    if (!std::isfinite(x)) { err = "calibration seed must be finite"; return false; }
  }
  for (int i = 0; i < 4; ++i) {
    if (std::fabs(t[12 + i] - (i == 3 ? 1.0f : 0.0f)) > 1.0e-5f) {
      err = "calibration seed must be homogeneous"; return false;
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      float d = 0.0f;
      for (int k = 0; k < 3; ++k) d += t[k * 4 + i] * t[k * 4 + j];
      if (std::fabs(d - (i == j ? 1.0f : 0.0f)) > 1.0e-3f) {
        err = "calibration seed rotation must be orthonormal"; return false;
      }
    }
  }
  const float det = t[0] * (t[5] * t[10] - t[6] * t[9]) -
                    t[1] * (t[4] * t[10] - t[6] * t[8]) +
                    t[2] * (t[4] * t[9] - t[5] * t[8]);
  if (det < 0.99f) { err = "calibration seed must be proper rotation"; return false; }
  return true;
}

inline Point transform_pt(const Mat4& T, const Point& p) noexcept {
  return {
      T[0] * p[0] + T[1] * p[1] + T[2] * p[2] + T[3],
      T[4] * p[0] + T[5] * p[1] + T[6] * p[2] + T[7],
      T[8] * p[0] + T[9] * p[1] + T[10] * p[2] + T[11],
  };
}

inline Point transform_pt_inv(const Mat4& T, const Point& p) noexcept {
  const float dx = p[0] - T[3], dy = p[1] - T[7], dz = p[2] - T[11];
  return {
      T[0] * dx + T[4] * dy + T[8] * dz,
      T[1] * dx + T[5] * dy + T[9] * dz,
      T[2] * dx + T[6] * dy + T[10] * dz,
  };
}

inline Point rotate_vec(const Mat4& T, const Point& v) noexcept {
  return {
      T[0] * v[0] + T[1] * v[1] + T[2] * v[2],
      T[4] * v[0] + T[5] * v[1] + T[6] * v[2],
      T[8] * v[0] + T[9] * v[1] + T[10] * v[2],
  };
}

Mat4 mul_mat4(const Mat4& A, const Mat4& B) noexcept {
  Mat4 C{};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += A[r * 4 + k] * B[k * 4 + c];
      C[r * 4 + c] = s;
    }
  }
  return C;
}

Mat4 quat_to_mat4(const std::array<float, 4>& q_in, const Point& t) noexcept {
  float w = q_in[0], x = q_in[1], y = q_in[2], z = q_in[3];
  const float n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n > 1.0e-12f) { w /= n; x /= n; y /= n; z /= n; } else { w = 1.0f; x = y = z = 0.0f; }
  return {
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), t[0],
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), t[1],
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), t[2],
      0, 0, 0, 1,
  };
}

// Left SE(3) exponential map: delta = [tx, ty, tz, wx, wy, wz].
Mat4 exp_se3(const double d[6]) noexcept {
  const float wx = static_cast<float>(d[3]);
  const float wy = static_cast<float>(d[4]);
  const float wz = static_cast<float>(d[5]);
  const float theta = std::sqrt(wx * wx + wy * wy + wz * wz);
  std::array<float, 4> q{1.0f, 0.0f, 0.0f, 0.0f};
  if (theta < 1.0e-6f) {
    q = {1.0f, 0.5f * wx, 0.5f * wy, 0.5f * wz};
  } else {
    const float s = std::sin(0.5f * theta) / theta;
    q = {std::cos(0.5f * theta), wx * s, wy * s, wz * s};
  }
  return quat_to_mat4(q, {static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2])});
}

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
      if (std::fabs(A[r][col]) > best) { best = std::fabs(A[r][col]); piv = r; }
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

std::vector<Point> resample_points(const std::vector<Point>& input, int count, std::mt19937& rng) {
  const int n = static_cast<int>(input.size());
  const int target = std::min(count, n);
  std::vector<int> idx(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) idx[static_cast<std::size_t>(i)] = i;
  std::shuffle(idx.begin(), idx.end(), rng);
  std::vector<Point> out(static_cast<std::size_t>(target));
  for (int i = 0; i < target; ++i) out[static_cast<std::size_t>(i)] = input[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])];
  return out;
}

bool sample_surface(
    const CalibrationMesh& mesh,
    int count,
    std::mt19937& rng,
    std::vector<Point>& pts_out,
    std::vector<Point>& norms_out,
    std::string& err) {
  if (mesh.vertices.empty() || mesh.triangles.empty()) {
    err = "calibration requires a nonempty triangle mesh";
    return false;
  }
  for (const auto& v : mesh.vertices) {
    if (!is_finite_pt(v)) { err = "mesh has nonfinite vertices"; return false; }
  }
  std::vector<float> weights;
  std::vector<Point> normals;
  weights.reserve(mesh.triangles.size());
  normals.reserve(mesh.triangles.size());
  float total = 0.0f;
  for (const auto& f : mesh.triangles) {
    for (int idx : f) {
      if (idx < 0 || static_cast<std::size_t>(idx) >= mesh.vertices.size()) {
        err = "invalid calibration triangle index";
        return false;
      }
    }
    const Point& v0 = mesh.vertices[static_cast<std::size_t>(f[0])];
    const Point& v1 = mesh.vertices[static_cast<std::size_t>(f[1])];
    const Point& v2 = mesh.vertices[static_cast<std::size_t>(f[2])];
    const Point u{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
    const Point v{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
    Point n{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    const float area = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    weights.push_back(area);
    total += area;
    if (area > 1.0e-12f) { n[0] /= area; n[1] /= area; n[2] /= area; }
    normals.push_back(n);
  }
  if (!(total > 0.0f) || !std::isfinite(total)) {
    err = "calibration mesh has no finite surface area";
    return false;
  }
  std::discrete_distribution<int> choose(weights.begin(), weights.end());
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  pts_out.resize(static_cast<std::size_t>(count));
  norms_out.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int fi = choose(rng);
    float u = uni(rng), v = uni(rng);
    if (u + v > 1.0f) { u = 1.0f - u; v = 1.0f - v; }
    const auto& f = mesh.triangles[static_cast<std::size_t>(fi)];
    const Point& a = mesh.vertices[static_cast<std::size_t>(f[0])];
    const Point& b = mesh.vertices[static_cast<std::size_t>(f[1])];
    const Point& c = mesh.vertices[static_cast<std::size_t>(f[2])];
    pts_out[static_cast<std::size_t>(i)] = {
        a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]),
        a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]),
        a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]),
    };
    norms_out[static_cast<std::size_t>(i)] = normals[static_cast<std::size_t>(fi)];
  }
  return true;
}

// Point-to-Plane ICP aligning model (base frame) -> observed (camera frame) via T_cam_base.
struct IcpOutcome {
  Mat4 T = kIdentity;
  float mean_dist = std::numeric_limits<float>::infinity();
  float valid_ratio = 0.0f;
  int iterations = 0;
};

IcpOutcome run_point_to_plane_icp(
    const std::vector<Point>& model_pts,
    const std::vector<Point>& model_norms,
    const std::vector<Point>& obs_pts,
    Mat4 T,
    int max_iters,
    float max_dist,
    float huber_delta,
    float icp_damping,
    float icp_step_tolerance) {
  IcpOutcome out;
  out.T = T;
  const float max_dist_sq = max_dist * max_dist;

  for (int iter = 0; iter < max_iters; ++iter) {
    out.iterations = iter + 1;
    double JtJ[6][6] = {};
    double Jtr[6] = {};
    double dist_sum = 0.0;
    int valid = 0;

    for (std::size_t i = 0; i < obs_pts.size(); ++i) {
      const Point& p_obs = obs_pts[i];
      // Transform observed point into model frame to find nearest model sample
      const Point p_m = transform_pt_inv(T, p_obs);
      float best_d2 = max_dist_sq;
      int best_j = -1;
      for (std::size_t j = 0; j < model_pts.size(); ++j) {
        const float dx = p_m[0] - model_pts[j][0];
        const float dy = p_m[1] - model_pts[j][1];
        const float dz = p_m[2] - model_pts[j][2];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
          best_d2 = d2;
          best_j = static_cast<int>(j);
        }
      }
      if (best_j < 0) continue;

      const Point q_cam = transform_pt(T, model_pts[static_cast<std::size_t>(best_j)]);
      const Point n_cam = rotate_vec(T, model_norms[static_cast<std::size_t>(best_j)]);
      const float r_raw = (q_cam[0] - p_obs[0]) * n_cam[0] +
                          (q_cam[1] - p_obs[1]) * n_cam[1] +
                          (q_cam[2] - p_obs[2]) * n_cam[2];
      const float abs_r = std::fabs(r_raw);
      const float h = (abs_r > huber_delta && abs_r > 1.0e-8f) ? std::sqrt(huber_delta / abs_r) : 1.0f;
      const double rw = static_cast<double>(r_raw * h);
      // Point-to-plane Jacobian for T <- exp(delta) * T: q' = q + t + w x q -> n . (q' - p) = r + n.t + (q x n).w
      const double J[6] = {
          static_cast<double>(n_cam[0] * h),
          static_cast<double>(n_cam[1] * h),
          static_cast<double>(n_cam[2] * h),
          static_cast<double>((q_cam[1] * n_cam[2] - q_cam[2] * n_cam[1]) * h),
          static_cast<double>((q_cam[2] * n_cam[0] - q_cam[0] * n_cam[2]) * h),
          static_cast<double>((q_cam[0] * n_cam[1] - q_cam[1] * n_cam[0]) * h),
      };
      for (int r = 0; r < 6; ++r) {
        Jtr[r] += J[r] * rw;
        for (int c = 0; c < 6; ++c) JtJ[r][c] += J[r] * J[c];
      }
      dist_sum += std::sqrt(best_d2);
      ++valid;
    }

    out.valid_ratio = obs_pts.empty() ? 0.0f : static_cast<float>(valid) / static_cast<float>(obs_pts.size());
    out.mean_dist = (valid > 0) ? static_cast<float>(dist_sum / static_cast<double>(valid))
                                : std::numeric_limits<float>::infinity();
    if (valid < 6) break;

    double A[6][6], rhs[6], dx[6];
    for (int r = 0; r < 6; ++r) {
      rhs[r] = -Jtr[r];
      for (int c = 0; c < 6; ++c) A[r][c] = JtJ[r][c];
      A[r][r] += static_cast<double>(icp_damping) * std::max(JtJ[r][r], 1.0e-6);
    }
    if (!solve_6x6(A, rhs, dx)) break;
    T = mul_mat4(exp_se3(dx), T);
    out.T = T;

    double sn = 0.0;
    for (int r = 0; r < 6; ++r) sn += dx[r] * dx[r];
    if (std::sqrt(sn) < static_cast<double>(icp_step_tolerance)) break;
  }
  return out;
}

// Generate deterministic SO(3) rotation hypotheses via Hopf fibration.
std::vector<std::array<float, 4>> generate_so3_hypotheses(int count) {
  std::vector<std::array<float, 4>> qs;
  qs.reserve(static_cast<std::size_t>(count));
  qs.push_back({1.0f, 0.0f, 0.0f, 0.0f});
  constexpr float kGolden = 1.618033988749895f;
  for (int i = 1; i < count; ++i) {
    const float u1 = (static_cast<float>(i) + 0.5f) / static_cast<float>(count);
    const float u2 = std::fmod(static_cast<float>(i) / kGolden, 1.0f);
    const float u3 = std::fmod(static_cast<float>(i) * 0.7548776662466927f, 1.0f);
    const float s1 = std::sqrt(1.0f - u1);
    const float s2 = std::sqrt(u1);
    const float t1 = 2.0f * kPi * u2;
    const float t2 = 2.0f * kPi * u3;
    qs.push_back({s2 * std::cos(t2), s1 * std::sin(t1), s1 * std::cos(t1), s2 * std::sin(t2)});
  }
  return qs;
}

}  // namespace

PoseCalibration::PoseCalibration(PoseCalibrationConfig config, ComputeBackend* backend)
    : config_(config), backend_(backend) {
  if (!std::isfinite(config_.icp_damping) || config_.icp_damping < 0.0f ||
      !std::isfinite(config_.icp_step_tolerance) || config_.icp_step_tolerance < 0.0f ||
      !std::isfinite(config_.surface_lambda_initial) || config_.surface_lambda_initial <= 0.0f ||
      !std::isfinite(config_.surface_lambda_factor) || config_.surface_lambda_factor <= 1.0f ||
      !std::isfinite(config_.surface_lambda_min) || config_.surface_lambda_min <= 0.0f ||
      !std::isfinite(config_.surface_lambda_max) || config_.surface_lambda_min > config_.surface_lambda_max) {
    throw std::invalid_argument("PoseCalibration: invalid solver damping/tolerance config");
  }
}

PoseCalibrationResult PoseCalibration::detect(
    const CalibrationMesh& mesh,
    const std::vector<std::array<float, 3>>& observed_points,
    const std::optional<std::array<float, 16>>& camera_from_base_seed) const {
  PoseCalibrationResult res;
  if (observed_points.size() < 10u) {
    res.error = "PoseCalibration::detect requires at least 10 observed points";
    return res;
  }
  for (const auto& p : observed_points) {
    if (!is_finite_pt(p)) {
      res.error = "observed_points contains non-finite coordinate";
      return res;
    }
  }
  if (camera_from_base_seed.has_value()) {
    std::string err;
    if (!validate_transform(*camera_from_base_seed, err)) {
      res.error = err;
      return res;
    }
  }

  std::mt19937 rng(config_.random_seed);
  std::vector<Point> coarse_model_pts, coarse_model_norms;
  std::vector<Point> fine_model_pts, fine_model_norms;
  std::string err;
  if (!sample_surface(mesh, config_.coarse_mesh_points, rng, coarse_model_pts, coarse_model_norms, err) ||
      !sample_surface(mesh, config_.fine_mesh_points, rng, fine_model_pts, fine_model_norms, err)) {
    res.error = err;
    return res;
  }

  const auto coarse_obs = resample_points(observed_points, config_.coarse_observed_points, rng);
  const auto fine_obs = resample_points(observed_points, config_.fine_observed_points, rng);

  // Centroids for unseeded global hypotheses
  auto centroid = [](const std::vector<Point>& pts) -> Point {
    double cx = 0, cy = 0, cz = 0;
    for (const auto& p : pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
    const double inv = 1.0 / static_cast<double>(pts.size());
    return {static_cast<float>(cx * inv), static_cast<float>(cy * inv), static_cast<float>(cz * inv)};
  };

  IcpOutcome best_coarse;
  int best_hyp = 0;
  if (camera_from_base_seed.has_value()) {
    best_coarse = run_point_to_plane_icp(
        coarse_model_pts, coarse_model_norms, coarse_obs,
        *camera_from_base_seed, config_.coarse_iterations,
        config_.coarse_distance, config_.icp_huber_delta,
        config_.icp_damping, config_.icp_step_tolerance);
    best_hyp = 0;
  } else {
    const Point c_model = centroid(coarse_model_pts);
    const Point c_obs = centroid(coarse_obs);
    const auto hyps = generate_so3_hypotheses(std::max(1, config_.rotation_samples));
    float best_score = std::numeric_limits<float>::infinity();
    for (int hi = 0; hi < static_cast<int>(hyps.size()); ++hi) {
      Mat4 R0 = quat_to_mat4(hyps[static_cast<std::size_t>(hi)], {0, 0, 0});
      const Point rc = rotate_vec(R0, c_model);
      R0[3] = c_obs[0] - rc[0];
      R0[7] = c_obs[1] - rc[1];
      R0[11] = c_obs[2] - rc[2];
      const IcpOutcome cand = run_point_to_plane_icp(
          coarse_model_pts, coarse_model_norms, coarse_obs,
          R0, config_.coarse_iterations, config_.coarse_distance, config_.icp_huber_delta,
          config_.icp_damping, config_.icp_step_tolerance);
      const float score = (cand.valid_ratio >= config_.minimum_valid_ratio)
                              ? cand.mean_dist
                              : (cand.mean_dist + 10.0f);
      if (score < best_score) {
        best_score = score;
        best_coarse = cand;
        best_hyp = hi;
      }
    }
  }

  // Stage 2: Fine Point-to-Plane ICP
  const IcpOutcome fine = run_point_to_plane_icp(
      fine_model_pts, fine_model_norms, fine_obs,
      best_coarse.T, config_.fine_iterations,
      config_.fine_distance, config_.icp_huber_delta,
      config_.icp_damping, config_.icp_step_tolerance);

  res.camera_from_base = fine.T;
  res.icp_mean_distance = fine.mean_dist;
  res.valid_ratio = fine.valid_ratio;
  res.fine_iterations = fine.iterations;
  res.best_hypothesis = best_hyp;

  // Stage 3: Unsigned Mesh-SDF LM Refinement (wp_mesh_sdf_alignment.py:85-220 parity)
  if (config_.refine_surface && config_.surface_iterations > 0) {
    std::vector<float> flat_verts;
    flat_verts.reserve(mesh.vertices.size() * 3u);
    for (const auto& v : mesh.vertices) {
      flat_verts.push_back(v[0]); flat_verts.push_back(v[1]); flat_verts.push_back(v[2]);
    }
    std::vector<std::int32_t> flat_tris;
    flat_tris.reserve(mesh.triangles.size() * 3u);
    for (const auto& t : mesh.triangles) {
      flat_tris.push_back(t[0]); flat_tris.push_back(t[1]); flat_tris.push_back(t[2]);
    }
    MeshBvh bvh;
    if (!bvh.build(flat_verts, flat_tris, err)) {
      res.error = err;
      return res;
    }

    const auto surf_obs = resample_points(observed_points, config_.surface_points, rng);
    const std::size_t N = surf_obs.size();
    std::vector<float> local_pts(N * 3u);

    auto eval_mesh_lm = [&](const Mat4& T, double JtJ[6][6], double Jtr[6], float& sum_sq, int& valid_cnt) -> bool {
      for (int r = 0; r < 6; ++r) {
        Jtr[r] = 0.0;
        for (int c = 0; c < 6; ++c) JtJ[r][c] = 0.0;
      }
      sum_sq = 0.0f;
      valid_cnt = 0;

      for (std::size_t i = 0; i < N; ++i) {
        const Point pm = transform_pt_inv(T, surf_obs[i]);
        local_pts[i * 3u + 0u] = pm[0];
        local_pts[i * 3u + 1u] = pm[1];
        local_pts[i * 3u + 2u] = pm[2];
      }

      MeshSdfBatchOutput batch_out;
      if (backend_ != nullptr) {
        std::string berr;
        if (!backend_->compute_mesh_sdf(bvh, local_pts, config_.surface_distance * 2.0f, batch_out, berr)) {
          return false;
        }
      } else {
        batch_out.signed_distances.resize(N);
        batch_out.closest_points.resize(N * 3u);
        for (std::size_t i = 0; i < N; ++i) {
          const auto q = bvh.query_point_sdf(
              {local_pts[i * 3u + 0u], local_pts[i * 3u + 1u], local_pts[i * 3u + 2u]},
              config_.surface_distance * 2.0f);
          batch_out.signed_distances[i] =
              q.hit ? q.signed_distance : std::numeric_limits<float>::infinity();
          batch_out.closest_points[i * 3u + 0u] = q.closest_point[0];
          batch_out.closest_points[i * 3u + 1u] = q.closest_point[1];
          batch_out.closest_points[i * 3u + 2u] = q.closest_point[2];
        }
      }

      for (std::size_t i = 0; i < N; ++i) {
        const float sdf_abs = std::fabs(batch_out.signed_distances[i]);
        if (!std::isfinite(sdf_abs) || sdf_abs > config_.surface_distance) continue;
        const Point pm{local_pts[i * 3u + 0u], local_pts[i * 3u + 1u], local_pts[i * 3u + 2u]};
        const Point cl{
            batch_out.closest_points[i * 3u + 0u],
            batch_out.closest_points[i * 3u + 1u],
            batch_out.closest_points[i * 3u + 2u],
        };
        const Point delta{cl[0] - pm[0], cl[1] - pm[1], cl[2] - pm[2]};
        const float dist = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
        if (!(dist > 1.0e-8f) || dist > config_.surface_distance) continue;

        const Point grad_mesh{delta[0] / dist, delta[1] / dist, delta[2] / dist};
        const Point g = rotate_vec(T, grad_mesh);
        const Point& p = surf_obs[i];
        const float h = (dist > config_.surface_huber_delta) ? std::sqrt(config_.surface_huber_delta / dist) : 1.0f;
        const double rw = static_cast<double>(dist * h);
        // Matches wp_mesh_sdf_alignment.py:215-220
        const double J[6] = {
            static_cast<double>(g[0] * h),
            static_cast<double>(g[1] * h),
            static_cast<double>(g[2] * h),
            static_cast<double>((g[2] * p[1] - g[1] * p[2]) * h),
            static_cast<double>((g[0] * p[2] - g[2] * p[0]) * h),
            static_cast<double>((g[1] * p[0] - g[0] * p[1]) * h),
        };
        for (int r = 0; r < 6; ++r) {
          Jtr[r] += J[r] * rw;
          for (int c = 0; c < 6; ++c) JtJ[r][c] += J[r] * J[c];
        }
        sum_sq += static_cast<float>(rw * rw);
        ++valid_cnt;
      }
      return true;
    };

    Mat4 T = res.camera_from_base;
    double JtJ[6][6], Jtr[6];
    float cur_err = 0.0f;
    int cur_valid = 0;
    if (eval_mesh_lm(T, JtJ, Jtr, cur_err, cur_valid) && cur_valid >= 6) {
      float lambda = config_.surface_lambda_initial;
      const float lam_factor = (config_.surface_lambda_factor > 1.0f) ? config_.surface_lambda_factor : 10.0f;
      for (int iter = 0; iter < config_.surface_iterations; ++iter) {
        res.surface_iterations = iter + 1;
        double A[6][6], rhs[6], dx[6];
        for (int r = 0; r < 6; ++r) {
          rhs[r] = -Jtr[r];
          for (int c = 0; c < 6; ++c) A[r][c] = JtJ[r][c];
          A[r][r] += static_cast<double>(lambda) * std::max(JtJ[r][r], 1.0e-6);
        }
        if (!solve_6x6(A, rhs, dx)) {
          lambda = std::min(lambda * lam_factor, config_.surface_lambda_max);
          continue;
        }
        const Mat4 cand_T = mul_mat4(exp_se3(dx), T);
        double cand_JtJ[6][6], cand_Jtr[6];
        float cand_err = 0.0f;
        int cand_valid = 0;
        if (eval_mesh_lm(cand_T, cand_JtJ, cand_Jtr, cand_err, cand_valid) &&
            cand_valid >= 6 && cand_err < cur_err) {
          T = cand_T;
          cur_err = cand_err;
          cur_valid = cand_valid;
          std::memcpy(JtJ, cand_JtJ, sizeof(JtJ));
          std::memcpy(Jtr, cand_Jtr, sizeof(Jtr));
          lambda = std::max(lambda / lam_factor, config_.surface_lambda_min);
        } else {
          lambda = std::min(lambda * lam_factor, config_.surface_lambda_max);
        }
      }
      res.camera_from_base = T;
      res.surface_rms = std::sqrt(cur_err / static_cast<float>(cur_valid));
      res.valid_ratio = static_cast<float>(cur_valid) / static_cast<float>(N);
    }
  }

  res.success = (res.valid_ratio >= config_.minimum_valid_ratio);
  if (!res.success && res.error.empty()) {
    res.error = "insufficient registration overlap";
  }
  return res;
}

}  // namespace vkrobo
