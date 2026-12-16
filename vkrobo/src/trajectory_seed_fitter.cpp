// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 BSplineTimeOptimalSeedFitter & seed_fitter_kernel.cuh.
#include "vkrobo/trajectory_seed_fitter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace vkrobo {
namespace {

constexpr std::int32_t kNormalBandwidth = 6;

// Dense Cholesky solve for symmetric positive-definite matrix A [n x n] (FP64 for offline basis prep).
bool solve_spd_dense_f64(
    const std::vector<double>& A,
    std::int32_t n,
    std::vector<double>& X,  // [n x cols], overwritten with A^{-1} X
    std::int32_t cols) {
  if (n <= 0 || cols <= 0) return true;
  std::vector<double> L(static_cast<std::size_t>(n) * n, 0.0);
  for (std::int32_t i = 0; i < n; ++i) {
    for (std::int32_t j = 0; j <= i; ++j) {
      double sum = A[static_cast<std::size_t>(i) * n + j];
      for (std::int32_t k = 0; k < j; ++k) {
        sum -= L[static_cast<std::size_t>(i) * n + k] * L[static_cast<std::size_t>(j) * n + k];
      }
      if (i == j) {
        if (sum <= 0.0 || !std::isfinite(sum)) return false;
        L[static_cast<std::size_t>(i) * n + j] = std::sqrt(sum);
      } else {
        L[static_cast<std::size_t>(i) * n + j] = sum / L[static_cast<std::size_t>(j) * n + j];
      }
    }
  }
  for (std::int32_t c = 0; c < cols; ++c) {
    // Forward substitution L y = b
    for (std::int32_t i = 0; i < n; ++i) {
      double sum = X[static_cast<std::size_t>(i) * cols + c];
      for (std::int32_t k = 0; k < i; ++k) {
        sum -= L[static_cast<std::size_t>(i) * n + k] * X[static_cast<std::size_t>(k) * cols + c];
      }
      X[static_cast<std::size_t>(i) * cols + c] = sum / L[static_cast<std::size_t>(i) * n + i];
    }
    // Backward substitution L^T x = y
    for (std::int32_t i = n - 1; i >= 0; --i) {
      double sum = X[static_cast<std::size_t>(i) * cols + c];
      for (std::int32_t k = i + 1; k < n; ++k) {
        sum -= L[static_cast<std::size_t>(k) * n + i] * X[static_cast<std::size_t>(k) * cols + c];
      }
      X[static_cast<std::size_t>(i) * cols + c] = sum / L[static_cast<std::size_t>(i) * n + i];
    }
  }
  return true;
}

// Single-DOF cubic B-spline forward rollout matching bspline_interpolation.cuh for offline basis generation.
void eval_cubic_bspline_1d(
    const std::vector<float>& u_knots,
    float s_pos, float s_vel, float s_acc, float s_jerk,
    float g_pos,
    float dt,
    std::int32_t K,
    std::int32_t interp_steps,
    std::vector<float>& out_p,
    std::vector<float>& out_v,
    std::vector<float>& out_a,
    std::vector<float>& out_j) {
  const std::int32_t padded_n_knots = K + 4;
  const std::int32_t horizon = padded_n_knots * interp_steps;
  const std::int32_t T = horizon + 1;
  out_p.assign(static_cast<std::size_t>(T), 0.0f);
  out_v.assign(static_cast<std::size_t>(T), 0.0f);
  out_a.assign(static_cast<std::size_t>(T), 0.0f);
  out_j.assign(static_cast<std::size_t>(T), 0.0f);

  const float knot_dt = std::max(dt, 1.0e-6f) * static_cast<float>(interp_steps);
  const float knot_dt2 = knot_dt * knot_dt;
  const float knot_dt3 = knot_dt2 * knot_dt;
  constexpr float c_pos[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  constexpr float c_vel[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
  constexpr float c_acc[4] = {1.0f / 3.0f, -1.0f / 6.0f, 1.0f / 3.0f, 11.0f / 6.0f};
  constexpr float c_jerk[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  constexpr float inv6 = 1.0f / 6.0f;

  for (std::int32_t h = 0; h < T; ++h) {
    std::int32_t knot_idx = h / interp_steps;
    std::int32_t h_local = h;
    if (knot_idx >= padded_n_knots) {
      knot_idx = padded_n_knots - 1;
      h_local = -1;
    }
    float t = (static_cast<float>(h) / static_cast<float>(interp_steps)) - static_cast<float>(h / interp_steps);
    if (h_local < 0) t = 1.0f;

    float knots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::int32_t start_knot_idx = knot_idx - 4;
    for (int i = 0; i < 4; ++i) {
      const std::int32_t src = start_knot_idx + i;
      if (src >= 0 && src < K) knots[i] = u_knots[src];
    }
    const bool req_start = (knot_idx < 4);
    const bool req_goal = (knot_idx > K - 1);
    float cp = 0.0f, cv = 0.0f, ca = 0.0f, cj = 0.0f;
    if (req_start) {
      cp = s_pos; cv = s_vel; ca = s_acc; cj = s_jerk;
    } else if (req_goal) {
      cp = g_pos;
    }
    float pos_offset = 0.0f;
    if (req_start || req_goal) {
      pos_offset = cp;
      cp = 0.0f;
      for (int i = 0; i < 4; ++i) knots[i] -= pos_offset;
      float fk[4];
      for (int i = 0; i < 4; ++i) {
        fk[i] = c_pos[i] * cp + c_vel[i] * cv * knot_dt + c_acc[i] * ca * knot_dt2 + c_jerk[i] * cj * knot_dt3;
      }
      if (req_start) {
        const int loop_sz = 4 - knot_idx;
        for (int i = 0; i < loop_sz; ++i) knots[i] = fk[knot_idx + i];
      } else {
        const int loop_sz = knot_idx - K + 1;
        const int start_tgt = 4 - loop_sz;
        for (int i = 0; i < loop_sz; ++i) knots[start_tgt + i] = fk[i];
      }
    }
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
    out_p[h] = pos_offset + (knots[0] * b0 + knots[1] * b1 + knots[2] * b2 + knots[3] * b3);
    out_v[h] = (knots[0] * v0 + knots[1] * v1 + knots[2] * v2 + knots[3] * v3) / knot_dt;
    out_a[h] = (knots[0] * a0 + knots[1] * a1 + knots[2] * a2 + knots[3] * a3) / knot_dt2;
    out_j[h] = (-knots[0] + 3.0f * knots[1] - 3.0f * knots[2] + knots[3]) / knot_dt3;
  }
}

}  // namespace

void seed_fitter_derivative_scale(
    const float* current_velocity,
    const float* current_acceleration,
    const float* max_velocity,
    const float* max_acceleration,
    const float* max_jerk,
    const float* basis_velocity,
    const float* basis_acceleration,
    const float* basis_jerk,
    std::int32_t seeds,
    std::int32_t steps,
    std::int32_t dof,
    std::int32_t free_knots,
    std::int32_t interpolation_steps,
    float path_normal_trace,
    float timing_regularization,
    float irls_epsilon,
    float* derivative_scale_out) {
  const std::int32_t state_values = steps * dof;
  for (std::int32_t seed = 0; seed < seeds; ++seed) {
    double trace_sum = 0.0;
    for (std::int32_t step = 0; step < steps; ++step) {
      const std::int32_t span = step / interpolation_steps;
      const std::int32_t k_lo = std::max<std::int32_t>(0, span - kNormalBandwidth);
      const std::int32_t k_hi = std::min<std::int32_t>(free_knots, span);
      float vb2 = 0.0f, ab2 = 0.0f, jb2 = 0.0f;
      for (std::int32_t k = k_lo; k < k_hi; ++k) {
        const std::size_t bi = static_cast<std::size_t>(step) * free_knots + k;
        const float vb = basis_velocity[bi];
        const float ab = basis_acceleration[bi];
        const float jb = basis_jerk[bi];
        vb2 += vb * vb;
        ab2 += ab * ab;
        jb2 += jb * jb;
      }
      for (std::int32_t j = 0; j < dof; ++j) {
        const std::size_t idx = static_cast<std::size_t>(seed) * state_values + step * dof + j;
        const float mv = std::max(max_velocity[j], 1.0e-6f);
        const float ma = std::max(max_acceleration[j], 1.0e-6f);
        const float mj = std::max(max_jerk[j], 1.0e-6f);
        const float inv_v2 = 1.0f / (mv * mv);
        const float inv_a2 = 1.0f / (ma * ma);
        const float inv_j2 = 1.0f / (mj * mj);
        const float vr = std::max(std::fabs(current_velocity[idx]) / mv, irls_epsilon);
        const float ar = std::max(std::fabs(current_acceleration[idx]) / ma, irls_epsilon);
        const float vr2 = vr * vr;
        const float wv = 3.0f * vr2 * vr2 * inv_v2;
        const float wa = 1.5f * ar * inv_a2;
        trace_sum += static_cast<double>(wv * vb2 + wa * ab2 + inv_j2 * jb2);
      }
    }
    const float trace = static_cast<float>(trace_sum / static_cast<double>(dof));
    derivative_scale_out[seed] = timing_regularization * path_normal_trace / std::max(trace, 1.0e-12f);
  }
}

void seed_fitter_solve_irls(
    const float* position_residual,
    const float* boundary_velocity,
    const float* boundary_acceleration,
    const float* boundary_jerk,
    const float* current_velocity,
    const float* current_acceleration,
    const float* current_knots,
    const float* goal_position,
    const float* max_velocity,
    const float* max_acceleration,
    const float* max_jerk,
    const float* basis_position,
    const float* basis_velocity,
    const float* basis_acceleration,
    const float* basis_jerk,
    const float* path_normal,
    const float* derivative_scale,
    std::int32_t seeds,
    std::int32_t steps,
    std::int32_t dof,
    std::int32_t knots,
    std::int32_t interpolation_steps,
    float regularization,
    float trust_region_regularization,
    float path_diagonal_scale,
    float irls_epsilon,
    float* candidate_knots_out) {
  const std::int32_t free_knots = knots - 1;
  std::vector<float> normal(static_cast<std::size_t>(free_knots) * kNormalBandwidth, 0.0f);
  std::vector<float> rhs(static_cast<std::size_t>(free_knots), 0.0f);

  for (std::int32_t seed = 0; seed < seeds; ++seed) {
    const float dscale = derivative_scale[seed];
    for (std::int32_t joint = 0; joint < dof; ++joint) {
      const float mv = std::max(max_velocity[joint], 1.0e-6f);
      const float ma = std::max(max_acceleration[joint], 1.0e-6f);
      const float mj = std::max(max_jerk[joint], 1.0e-6f);
      const float inv_v2 = 1.0f / (mv * mv);
      const float inv_a2 = 1.0f / (ma * ma);
      const float inv_j2 = 1.0f / (mj * mj);

      for (std::int32_t row = 0; row < free_knots; ++row) {
        const std::int32_t step_lo = (row + 1) * interpolation_steps;
        const std::int32_t step_hi = std::min<std::int32_t>(steps, (row + 7) * interpolation_steps);
        for (std::int32_t offset = 0; offset < kNormalBandwidth; ++offset) {
          const std::int32_t col = row - offset;
          if (col < 0) {
            normal[static_cast<std::size_t>(row) * kNormalBandwidth + offset] = 0.0f;
            continue;
          }
          float sum_d = 0.0f;
          for (std::int32_t step = step_lo; step < step_hi; ++step) {
            const std::size_t si = (static_cast<std::size_t>(seed) * steps + step) * dof + joint;
            const std::size_t br = static_cast<std::size_t>(step) * free_knots + row;
            const std::size_t bc = static_cast<std::size_t>(step) * free_knots + col;
            const float vr = std::max(std::fabs(current_velocity[si]) / max_velocity[joint], irls_epsilon);
            const float ar = std::max(std::fabs(current_acceleration[si]) / max_acceleration[joint], irls_epsilon);
            const float vr2 = vr * vr;
            const float wv = 3.0f * vr2 * vr2 * inv_v2;
            const float wa = 1.5f * ar * inv_a2;
            sum_d += wv * basis_velocity[br] * basis_velocity[bc] +
                     wa * basis_acceleration[br] * basis_acceleration[bc] +
                     inv_j2 * basis_jerk[br] * basis_jerk[bc];
          }
          float h_val = path_normal[static_cast<std::size_t>(row) * free_knots + col] + dscale * sum_d;
          if (offset == 0) {
            h_val += (regularization + trust_region_regularization) * path_diagonal_scale;
          }
          normal[static_cast<std::size_t>(row) * kNormalBandwidth + offset] = h_val;
        }

        float rhs_p = 0.0f;
        float rhs_d = 0.0f;
        for (std::int32_t step = step_lo; step < step_hi; ++step) {
          const std::size_t si = (static_cast<std::size_t>(seed) * steps + step) * dof + joint;
          const std::size_t br = static_cast<std::size_t>(step) * free_knots + row;
          rhs_p += position_residual[si] * basis_position[br];
          const float vr = std::max(std::fabs(current_velocity[si]) / max_velocity[joint], irls_epsilon);
          const float ar = std::max(std::fabs(current_acceleration[si]) / max_acceleration[joint], irls_epsilon);
          const float vr2 = vr * vr;
          const float wv = 3.0f * vr2 * vr2 * inv_v2;
          const float wa = 1.5f * ar * inv_a2;
          rhs_d += wv * boundary_velocity[si] * basis_velocity[br] +
                   wa * boundary_acceleration[si] * basis_acceleration[br] +
                   inv_j2 * boundary_jerk[si] * basis_jerk[br];
        }
        const float u_cur = current_knots[(static_cast<std::size_t>(seed) * knots + row) * dof + joint];
        rhs[row] = rhs_p - dscale * rhs_d + trust_region_regularization * path_diagonal_scale * u_cur;
      }

      // Banded Cholesky factorization in-place (seed_fitter_kernel.cuh:323-345)
      for (std::int32_t col = 0; col < free_knots; ++col) {
        const float diag = std::sqrt(std::max(normal[static_cast<std::size_t>(col) * kNormalBandwidth], 1.0e-20f));
        normal[static_cast<std::size_t>(col) * kNormalBandwidth] = diag;
        const std::int32_t max_off = std::min<std::int32_t>(kNormalBandwidth - 1, free_knots - 1 - col);
        for (std::int32_t off = 1; off <= max_off; ++off) {
          normal[static_cast<std::size_t>(col + off) * kNormalBandwidth + off] /= diag;
        }
        for (std::int32_t off1 = 1; off1 <= max_off; ++off1) {
          const std::int32_t r1 = col + off1;
          const float l1 = normal[static_cast<std::size_t>(r1) * kNormalBandwidth + off1];
          for (std::int32_t off2 = 1; off2 <= off1; ++off2) {
            const std::int32_t r2 = col + off2;
            const float l2 = normal[static_cast<std::size_t>(r2) * kNormalBandwidth + off2];
            normal[static_cast<std::size_t>(r1) * kNormalBandwidth + (r1 - r2)] -= l1 * l2;
          }
        }
      }

      // Forward substitution L y = rhs
      for (std::int32_t row = 0; row < free_knots; ++row) {
        float val = rhs[row];
        const std::int32_t max_off = std::min<std::int32_t>(kNormalBandwidth - 1, row);
        for (std::int32_t off = 1; off <= max_off; ++off) {
          val -= normal[static_cast<std::size_t>(row) * kNormalBandwidth + off] * rhs[row - off];
        }
        rhs[row] = val / normal[static_cast<std::size_t>(row) * kNormalBandwidth];
      }
      // Backward substitution L^T u = y
      for (std::int32_t row = free_knots - 1; row >= 0; --row) {
        float val = rhs[row];
        const std::int32_t max_off = std::min<std::int32_t>(kNormalBandwidth - 1, free_knots - 1 - row);
        for (std::int32_t off = 1; off <= max_off; ++off) {
          val -= normal[static_cast<std::size_t>(row + off) * kNormalBandwidth + off] * rhs[row + off];
        }
        rhs[row] = val / normal[static_cast<std::size_t>(row) * kNormalBandwidth];
      }

      for (std::int32_t row = 0; row < free_knots; ++row) {
        candidate_knots_out[(static_cast<std::size_t>(seed) * knots + row) * dof + joint] = rhs[row];
      }
      candidate_knots_out[(static_cast<std::size_t>(seed) * knots + free_knots) * dof + joint] =
          goal_position[static_cast<std::size_t>(seed) * dof + joint];
    }
  }
}

TrajectorySeedFitter::TrajectorySeedFitter(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const TrajectorySeedFitterConfig& config)
    : artifact_(artifact), backend_(backend), config_(config) {
  if (config_.num_seeds <= 0 || config_.num_knots < 2 || config_.num_knots > 1024 ||
      config_.degree != 3 || config_.interpolation_steps <= 0) {
    throw std::invalid_argument("TrajectorySeedFitter: invalid configuration");
  }
  const std::int32_t D = artifact_.num_dof;
  if (D <= 0 ||
      artifact_.joint_velocity_bounds.size() != static_cast<std::size_t>(2 * D) ||
      artifact_.joint_acceleration_bounds.size() != static_cast<std::size_t>(2 * D) ||
      artifact_.joint_jerk_bounds.size() != static_cast<std::size_t>(2 * D)) {
    throw std::invalid_argument("TrajectorySeedFitter: artifact missing velocity/acceleration/jerk bounds");
  }
  max_velocity_.resize(static_cast<std::size_t>(D));
  max_acceleration_.resize(static_cast<std::size_t>(D));
  max_jerk_.resize(static_cast<std::size_t>(D));
  for (std::int32_t j = 0; j < D; ++j) {
    max_velocity_[j] = std::min(-artifact_.joint_velocity_bounds[j], artifact_.joint_velocity_bounds[D + j]);
    max_acceleration_[j] = std::min(-artifact_.joint_acceleration_bounds[j], artifact_.joint_acceleration_bounds[D + j]);
    max_jerk_[j] = std::min(-artifact_.joint_jerk_bounds[j], artifact_.joint_jerk_bounds[D + j]);
  }

  layout_ = make_spline_layout(config_.num_knots, config_.degree, config_.interpolation_steps);
  info_.num_dof = D;
  info_.num_knots = config_.num_knots;
  info_.trajectory_steps = layout_.native_horizon;
  info_.irls_iterations = config_.irls_iterations;
  precompute_bases();
}

void TrajectorySeedFitter::precompute_bases() {
  const std::int32_t K = config_.num_knots;
  const std::int32_t Kf = K - 1;
  const std::int32_t T = layout_.native_horizon;
  const std::int32_t I = config_.interpolation_steps;

  // 1. arc_progress (trajectory_seed_fitter.py:202-210)
  arc_progress_.assign(static_cast<std::size_t>(T), 0.0f);
  const std::int32_t active_steps = T - 2 * I;
  for (std::int32_t t = I; t < T - I; ++t) {
    arc_progress_[t] = (active_steps > 1)
        ? static_cast<float>(t - I) / static_cast<float>(active_steps - 1)
        : 0.0f;
  }
  for (std::int32_t t = T - I; t < T; ++t) {
    arc_progress_[t] = 1.0f;
  }

  // 2. Impulse rollout for design matrices A_p, A_v, A_a, A_j [T x Kf]
  basis_position_.assign(static_cast<std::size_t>(T) * Kf, 0.0f);
  basis_velocity_.assign(static_cast<std::size_t>(T) * Kf, 0.0f);
  basis_acceleration_.assign(static_cast<std::size_t>(T) * Kf, 0.0f);
  basis_jerk_.assign(static_cast<std::size_t>(T) * Kf, 0.0f);

  std::vector<float> u(static_cast<std::size_t>(K), 0.0f);
  std::vector<float> op, ov, oa, oj;
  for (std::int32_t k = 0; k < Kf; ++k) {
    std::fill(u.begin(), u.end(), 0.0f);
    u[k] = 1.0f;
    eval_cubic_bspline_1d(u, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, config_.trajectory_dt, K, I, op, ov, oa, oj);
    for (std::int32_t t = 0; t < T; ++t) {
      basis_position_[static_cast<std::size_t>(t) * Kf + k] = op[t];
      basis_velocity_[static_cast<std::size_t>(t) * Kf + k] = ov[t];
      basis_acceleration_[static_cast<std::size_t>(t) * Kf + k] = oa[t];
      basis_jerk_[static_cast<std::size_t>(t) * Kf + k] = oj[t];
    }
  }

  // 3. Normal matrices P = A_p^T A_p, A_a^T A_a (FP64 for precision)
  std::vector<double> P(static_cast<std::size_t>(Kf) * Kf, 0.0);
  std::vector<double> AaT_Aa(static_cast<std::size_t>(Kf) * Kf, 0.0);
  double frob_p2 = 0.0, frob_a2 = 0.0;
  for (std::int32_t t = 0; t < T; ++t) {
    for (std::int32_t i = 0; i < Kf; ++i) {
      const double pi = basis_position_[static_cast<std::size_t>(t) * Kf + i];
      const double ai = basis_acceleration_[static_cast<std::size_t>(t) * Kf + i];
      frob_p2 += pi * pi;
      frob_a2 += ai * ai;
      for (std::int32_t j = 0; j <= i; ++j) {
        const double pj = basis_position_[static_cast<std::size_t>(t) * Kf + j];
        const double aj = basis_acceleration_[static_cast<std::size_t>(t) * Kf + j];
        P[static_cast<std::size_t>(i) * Kf + j] += pi * pj;
        AaT_Aa[static_cast<std::size_t>(i) * Kf + j] += ai * aj;
      }
    }
  }
  path_normal_.resize(static_cast<std::size_t>(Kf) * Kf);
  double trace_p = 0.0;
  for (std::int32_t i = 0; i < Kf; ++i) {
    for (std::int32_t j = 0; j < Kf; ++j) {
      const double sym_p = (j <= i) ? P[static_cast<std::size_t>(i) * Kf + j]
                                    : P[static_cast<std::size_t>(j) * Kf + i];
      const double sym_a = (j <= i) ? AaT_Aa[static_cast<std::size_t>(i) * Kf + j]
                                    : AaT_Aa[static_cast<std::size_t>(j) * Kf + i];
      P[static_cast<std::size_t>(i) * Kf + j] = sym_p;
      AaT_Aa[static_cast<std::size_t>(i) * Kf + j] = sym_a;
      path_normal_[static_cast<std::size_t>(i) * Kf + j] = static_cast<float>(sym_p);
    }
    trace_p += P[static_cast<std::size_t>(i) * Kf + i];
  }
  path_normal_trace_ = static_cast<float>(trace_p);
  path_diagonal_scale_ = static_cast<float>(trace_p / static_cast<double>(Kf));

  const double lambda_a = static_cast<double>(config_.acceleration_regularization) *
                          (frob_p2 / std::max(frob_a2, 1.0e-12));
  std::vector<double> N0(static_cast<std::size_t>(Kf) * Kf, 0.0);
  for (std::int32_t i = 0; i < Kf; ++i) {
    for (std::int32_t j = 0; j < Kf; ++j) {
      N0[static_cast<std::size_t>(i) * Kf + j] =
          P[static_cast<std::size_t>(i) * Kf + j] + lambda_a * AaT_Aa[static_cast<std::size_t>(i) * Kf + j];
    }
    N0[static_cast<std::size_t>(i) * Kf + i] +=
        static_cast<double>(config_.regularization) * static_cast<double>(path_diagonal_scale_);
  }

  // 4. fit_matrix = N0^{-1} A_p^T [Kf x T]
  std::vector<double> ApT(static_cast<std::size_t>(Kf) * T, 0.0);
  for (std::int32_t k = 0; k < Kf; ++k) {
    for (std::int32_t t = 0; t < T; ++t) {
      ApT[static_cast<std::size_t>(k) * T + t] = basis_position_[static_cast<std::size_t>(t) * Kf + k];
    }
  }
  if (!solve_spd_dense_f64(N0, Kf, ApT, T)) {
    throw std::runtime_error("TrajectorySeedFitter: Cholesky failed on N0");
  }
  fit_matrix_.resize(static_cast<std::size_t>(Kf) * T);
  for (std::size_t i = 0; i < fit_matrix_.size(); ++i) fit_matrix_[i] = static_cast<float>(ApT[i]);

  // 5. Boundary coefficients (trajectory_seed_fitter.py:488-544)
  std::fill(u.begin(), u.end(), 0.0f);
  auto compute_bcoeff = [&](float sp, float sv, float sa, float sj, float gp, std::vector<float>& dst) {
    eval_cubic_bspline_1d(u, sp, sv, sa, sj, gp, config_.trajectory_dt, K, I, op, ov, oa, oj);
    std::vector<double> rhs_v(static_cast<std::size_t>(Kf), 0.0);
    for (std::int32_t k = 0; k < Kf; ++k) {
      double s = 0.0;
      for (std::int32_t t = 0; t < T; ++t) {
        s += static_cast<double>(basis_position_[static_cast<std::size_t>(t) * Kf + k]) * op[t] +
             lambda_a * static_cast<double>(basis_acceleration_[static_cast<std::size_t>(t) * Kf + k]) * oa[t];
      }
      rhs_v[k] = -s;
    }
    solve_spd_dense_f64(N0, Kf, rhs_v, 1);
    dst.resize(static_cast<std::size_t>(Kf));
    for (std::int32_t k = 0; k < Kf; ++k) dst[k] = static_cast<float>(rhs_v[k]);
  };
  compute_bcoeff(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, start_pos_coeff_);
  compute_bcoeff(0.0f, 1.0f, 0.0f, 0.0f, 0.0f, start_vel_coeff_);
  compute_bcoeff(0.0f, 0.0f, 1.0f, 0.0f, 0.0f, start_acc_coeff_);
  compute_bcoeff(0.0f, 0.0f, 0.0f, 1.0f, 0.0f, start_jerk_coeff_);
  compute_bcoeff(0.0f, 0.0f, 0.0f, 0.0f, 1.0f, goal_pos_coeff_);
}

bool TrajectorySeedFitter::fit(const TrajectorySeedFitterRequest& req, std::string& error_out) const {
  if (req.target_position == nullptr || req.start_position == nullptr ||
      req.goal_position == nullptr || req.fitted_knots == nullptr || req.required_dt == nullptr) {
    error_out = "TrajectorySeedFitter::fit: null required pointer";
    return false;
  }

  const std::int32_t B = config_.num_seeds;
  const std::int32_t K = config_.num_knots;
  const std::int32_t Kf = K - 1;
  const std::int32_t T = layout_.native_horizon;
  const std::int32_t D = info_.num_dof;
  const std::size_t bd = static_cast<std::size_t>(B) * D;
  const std::size_t btd = static_cast<std::size_t>(B) * T * D;
  const std::size_t bkd = static_cast<std::size_t>(B) * K * D;

  // 1. Arc-length resampling (seed_fitter_kernel.cuh:12-73)
  std::vector<float> arc_target(btd, 0.0f);
  std::vector<float> lengths(static_cast<std::size_t>(T), 0.0f);
  std::vector<float> cumulative(static_cast<std::size_t>(T), 0.0f);
  for (std::int32_t b = 0; b < B; ++b) {
    const std::size_t seed_off = static_cast<std::size_t>(b) * T * D;
    for (std::int32_t seg = 0; seg < T - 1; ++seg) {
      float l2 = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        const float delta = req.target_position[seed_off + (seg + 1) * D + j] -
                            req.target_position[seed_off + seg * D + j];
        l2 += delta * delta;
      }
      lengths[seg] = std::sqrt(l2);
    }
    cumulative[0] = 0.0f;
    for (std::int32_t seg = 0; seg < T - 1; ++seg) {
      cumulative[seg + 1] = cumulative[seg] + lengths[seg];
    }
    const float total_len = cumulative[T - 1];
    for (std::int32_t t = 0; t < T; ++t) {
      const float qd = arc_progress_[t] * total_len;
      std::int32_t lo = 0, hi = T - 2;
      while (lo < hi) {
        const std::int32_t mid = (lo + hi) / 2;
        if (qd <= cumulative[mid + 1]) hi = mid;
        else lo = mid + 1;
      }
      float alpha = 0.0f;
      if (total_len > 1.0e-8f && lengths[lo] > 1.0e-8f) {
        alpha = std::min(std::max((qd - cumulative[lo]) / lengths[lo], 0.0f), 1.0f);
      }
      for (std::int32_t j = 0; j < D; ++j) {
        const float s0 = req.target_position[seed_off + lo * D + j];
        const float s1 = req.target_position[seed_off + (lo + 1) * D + j];
        arc_target[seed_off + t * D + j] = s0 + alpha * (s1 - s0);
      }
    }
  }

  // Prepare boundary vectors
  std::vector<float> s_pos(req.start_position, req.start_position + bd);
  std::vector<float> g_pos(req.goal_position, req.goal_position + bd);
  std::vector<float> s_vel = req.start_velocity ? std::vector<float>(req.start_velocity, req.start_velocity + bd)
                                                : std::vector<float>(bd, 0.0f);
  std::vector<float> s_acc = req.start_acceleration ? std::vector<float>(req.start_acceleration, req.start_acceleration + bd)
                                                    : std::vector<float>(bd, 0.0f);
  std::vector<float> s_jerk = req.start_jerk ? std::vector<float>(req.start_jerk, req.start_jerk + bd)
                                             : std::vector<float>(bd, 0.0f);
  std::vector<float> zero_bd(bd, 0.0f);
  std::vector<std::int32_t> idxs(static_cast<std::size_t>(B));
  for (std::int32_t b = 0; b < B; ++b) idxs[b] = b;
  std::vector<float> dt_vec(static_cast<std::size_t>(B), config_.trajectory_dt);
  std::vector<std::uint32_t> impl_vec(static_cast<std::size_t>(B), 1u);

  BSplineForwardParams fwd_p;
  fwd_p.batch_size = B;
  fwd_p.num_knots = K;
  fwd_p.degree = config_.degree;
  fwd_p.interpolation_steps = config_.interpolation_steps;
  fwd_p.padded_horizon = T;

  // 2. Boundary rollout with zero controls
  std::vector<float> zero_u(bkd, 0.0f);
  BSplineForwardOutput bnd_out;
  if (!backend_.compute_bspline_forward(
          zero_u, s_pos, s_vel, s_acc, s_jerk, g_pos, zero_bd, zero_bd, zero_bd,
          idxs, idxs, dt_vec, impl_vec, fwd_p, bnd_out, error_out)) {
    return false;
  }

  // 3. Geometric initialization + position residual
  std::vector<float> cur_knots(bkd, 0.0f);
  std::vector<float> pos_res(btd, 0.0f);
  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t j = 0; j < D; ++j) {
      const std::size_t si = static_cast<std::size_t>(b) * D + j;
      for (std::int32_t k = 0; k < Kf; ++k) {
        float val = start_pos_coeff_[k] * s_pos[si] +
                    start_vel_coeff_[k] * s_vel[si] +
                    start_acc_coeff_[k] * s_acc[si] +
                    start_jerk_coeff_[k] * s_jerk[si] +
                    goal_pos_coeff_[k] * g_pos[si];
        for (std::int32_t t = 0; t < T; ++t) {
          val += fit_matrix_[static_cast<std::size_t>(k) * T + t] *
                 arc_target[(static_cast<std::size_t>(b) * T + t) * D + j];
        }
        cur_knots[(static_cast<std::size_t>(b) * K + k) * D + j] = val;
      }
      cur_knots[(static_cast<std::size_t>(b) * K + Kf) * D + j] = g_pos[si];
      for (std::int32_t t = 0; t < T; ++t) {
        const std::size_t oi = (static_cast<std::size_t>(b) * T + t) * D + j;
        pos_res[oi] = arc_target[oi] - bnd_out.position[oi];
      }
    }
  }

  auto compute_req_dt = [&](const BSplineForwardOutput& st, std::vector<float>& out_dt) {
    out_dt.assign(static_cast<std::size_t>(B), 0.0f);
    for (std::int32_t b = 0; b < B; ++b) {
      float rv = 0.0f, ra = 0.0f, rj = 0.0f;
      for (std::int32_t t = 0; t < T; ++t) {
        for (std::int32_t j = 0; j < D; ++j) {
          const std::size_t idx = (static_cast<std::size_t>(b) * T + t) * D + j;
          rv = std::max(rv, std::fabs(st.velocity[idx]) / max_velocity_[j]);
          ra = std::max(ra, std::fabs(st.acceleration[idx]) / max_acceleration_[j]);
          rj = std::max(rj, std::fabs(st.jerk[idx]) / max_jerk_[j]);
        }
      }
      const float scale = std::max(rv, std::max(std::sqrt(ra), (rj > 0.0f) ? std::cbrt(rj) : 0.0f));
      out_dt[b] = scale * config_.trajectory_dt * (1.0f + config_.dt_epsilon);
    }
  };

  // 4. Initial rollout & required_dt
  BSplineForwardOutput cur_out;
  if (!backend_.compute_bspline_forward(
          cur_knots, s_pos, s_vel, s_acc, s_jerk, g_pos, zero_bd, zero_bd, zero_bd,
          idxs, idxs, dt_vec, impl_vec, fwd_p, cur_out, error_out)) {
    return false;
  }
  std::vector<float> cur_dt;
  compute_req_dt(cur_out, cur_dt);

  // 5. IRLS refinement loop (improvement-only acceptance)
  std::vector<float> dscale(static_cast<std::size_t>(B), 0.0f);
  std::vector<float> cand_knots(bkd, 0.0f);
  std::vector<float> cand_dt;
  BSplineForwardOutput cand_out;
  for (std::int32_t iter = 0; iter < config_.irls_iterations; ++iter) {
    seed_fitter_derivative_scale(
        cur_out.velocity.data(), cur_out.acceleration.data(),
        max_velocity_.data(), max_acceleration_.data(), max_jerk_.data(),
        basis_velocity_.data(), basis_acceleration_.data(), basis_jerk_.data(),
        B, T, D, Kf, config_.interpolation_steps,
        path_normal_trace_, config_.timing_regularization, config_.irls_epsilon,
        dscale.data());

    seed_fitter_solve_irls(
        pos_res.data(),
        bnd_out.velocity.data(), bnd_out.acceleration.data(), bnd_out.jerk.data(),
        cur_out.velocity.data(), cur_out.acceleration.data(),
        cur_knots.data(), g_pos.data(),
        max_velocity_.data(), max_acceleration_.data(), max_jerk_.data(),
        basis_position_.data(), basis_velocity_.data(), basis_acceleration_.data(), basis_jerk_.data(),
        path_normal_.data(), dscale.data(),
        B, T, D, K, config_.interpolation_steps,
        config_.regularization, config_.trust_region_regularization,
        path_diagonal_scale_, config_.irls_epsilon,
        cand_knots.data());

    if (!backend_.compute_bspline_forward(
            cand_knots, s_pos, s_vel, s_acc, s_jerk, g_pos, zero_bd, zero_bd, zero_bd,
            idxs, idxs, dt_vec, impl_vec, fwd_p, cand_out, error_out)) {
      return false;
    }
    compute_req_dt(cand_out, cand_dt);

    for (std::int32_t b = 0; b < B; ++b) {
      if (cand_dt[b] < cur_dt[b]) {
        cur_dt[b] = cand_dt[b];
        const std::size_t ko = static_cast<std::size_t>(b) * K * D;
        const std::size_t so = static_cast<std::size_t>(b) * T * D;
        std::copy(cand_knots.begin() + ko, cand_knots.begin() + ko + K * D, cur_knots.begin() + ko);
        std::copy(cand_out.velocity.begin() + so, cand_out.velocity.begin() + so + T * D, cur_out.velocity.begin() + so);
        std::copy(cand_out.acceleration.begin() + so, cand_out.acceleration.begin() + so + T * D, cur_out.acceleration.begin() + so);
        std::copy(cand_out.jerk.begin() + so, cand_out.jerk.begin() + so + T * D, cur_out.jerk.begin() + so);
      }
    }
  }

  std::copy(cur_knots.begin(), cur_knots.end(), req.fitted_knots);
  std::copy(cur_dt.begin(), cur_dt.end(), req.required_dt);
  return true;
}

}  // namespace vkrobo
