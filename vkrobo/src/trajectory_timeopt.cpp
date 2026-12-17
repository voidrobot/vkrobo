// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 TrajectoryTimeOpt (timeopt_io_kernel.cuh, timeopt_path_kernel.cuh,
// timeopt_solver_kernel.cuh, trajectory_timeopt.cpp, trajectory_timeopt_cuda.cu).
#include "vkrobo/trajectory_timeopt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vkrobo {
namespace {

constexpr std::int32_t kTimingControls = kTimeOptControlCount;
constexpr std::int32_t kTimingSpans = kTimingControls - 3;  // 29
constexpr std::int32_t kTimingKnots = kTimingControls + 4;  // 36

// 6-point Gauss-Legendre nodes and weights mapped to [0, 1]
constexpr double kGlNodes01[6] = {
    0.033765242898423986,
    0.16939530676686774,
    0.38069040695840155,
    0.61930959304159845,
    0.83060469323313226,
    0.96623475710157601,
};
constexpr double kGlWeights01[6] = {
    0.08566224618958517,
    0.18038078652406930,
    0.23395696728634552,
    0.23395696728634552,
    0.18038078652406930,
    0.08566224618958517,
};

// Evaluate clamped cubic B-spline (32 controls, 29 uniform spans on [0,1]) N0, N1, N2 at s in [0,1].
// Returns first active control index in [0..28] and 4 values for N0, N1, N2.
std::int32_t eval_clamped_cubic_basis(
    double s,
    float out_n0[4],
    float out_n1[4],
    float out_n2[4]) {
  s = std::min(std::max(s, 0.0), 1.0);
  double knots[kTimingKnots];
  for (int i = 0; i < 3; ++i) knots[i] = 0.0;
  for (int i = 0; i <= kTimingSpans; ++i) knots[3 + i] = static_cast<double>(i) / static_cast<double>(kTimingSpans);
  for (int i = 0; i < 3; ++i) knots[3 + kTimingSpans + 1 + i] = 1.0;

  int span = static_cast<int>(std::floor(s * static_cast<double>(kTimingSpans)));
  if (span >= kTimingSpans) span = kTimingSpans - 1;
  if (span < 0) span = 0;
  const int knot_span = span + 3;  // knots[knot_span] <= s <= knots[knot_span + 1]

  // Cox-de Boor triangle for degree 0, 1, 2, 3 (Piegl & Tiller Algorithm A2.3)
  double ndu[4][4] = {};
  double left[4] = {};
  double right[4] = {};
  ndu[0][0] = 1.0;
  for (int j = 1; j <= 3; ++j) {
    left[j] = s - knots[knot_span + 1 - j];
    right[j] = knots[knot_span + j] - s;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      ndu[j][r] = right[r + 1] + left[j - r];
      const double temp = ndu[r][j - 1] / ndu[j][r];
      ndu[r][j] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    ndu[j][j] = saved;
  }

  double ders[3][4] = {};
  for (int j = 0; j <= 3; ++j) ders[0][j] = ndu[j][3];
  for (int r = 0; r <= 3; ++r) {
    double a[2][4] = {};
    int s1 = 0, s2 = 1;
    a[0][0] = 1.0;
    for (int k = 1; k <= 2; ++k) {
      for (int c = 0; c < 4; ++c) a[s2][c] = 0.0;
      double d = 0.0;
      const int rk = r - k;
      const int pk = 3 - k;
      if (r >= k) {
        a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
        d = a[s2][0] * ndu[rk][pk];
      }
      const int j1 = (rk >= -1) ? 1 : -rk;
      const int j2 = (r - 1 <= pk) ? (k - 1) : (3 - r);
      for (int j = j1; j <= j2; ++j) {
        a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
        d += a[s2][j] * ndu[rk + j][pk];
      }
      if (r <= pk) {
        a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
        d += a[s2][k] * ndu[r][pk];
      }
      ders[k][r] = d;
      std::swap(s1, s2);
    }
  }
  // Multiply by factorial factors: k=1 -> *3, k=2 -> *3*2 = *6
  for (int j = 0; j <= 3; ++j) {
    out_n0[j] = static_cast<float>(ders[0][j]);
    out_n1[j] = static_cast<float>(ders[1][j] * 3.0);
    out_n2[j] = static_cast<float>(ders[2][j] * 6.0);
  }
  return span;
}

// Evaluate uniform cardinal cubic B-spline spatial path q(s), q'(s), q''(s), q'''(s) wrt s in [0,1].
// spatial_controls has (K + 6) entries per joint: [4 fixed start, K-1 free, 3 goal-repeated].
void eval_spatial_path_1d(
    const float* spatial_controls,  // [num_spatial_controls * dof], stride dof
    std::int32_t dof,
    std::int32_t joint,
    std::int32_t spans,
    std::int32_t start_offset,  // 0 if reference_timing, 1 if !reference_timing
    double s,
    float& q,
    float& qp,
    float& qpp,
    float& qppp) {
  s = std::min(std::max(s, 0.0), 1.0);
  const double u_tot = s * static_cast<double>(spans);
  std::int32_t seg = static_cast<std::int32_t>(std::floor(u_tot));
  double t = u_tot - static_cast<double>(seg);
  if (seg >= spans) {
    seg = spans - 1;
    t = 1.0;
  }
  const std::int32_t base = seg + start_offset;
  const float c0 = spatial_controls[(base + 0) * dof + joint];
  const float c1 = spatial_controls[(base + 1) * dof + joint];
  const float c2 = spatial_controls[(base + 2) * dof + joint];
  const float c3 = spatial_controls[(base + 3) * dof + joint];

  const double t2 = t * t;
  const double t3 = t2 * t;
  constexpr double inv6 = 1.0 / 6.0;
  const double b0 = (-t3 + 3.0 * t2 - 3.0 * t + 1.0) * inv6;
  const double b1 = (3.0 * t3 - 6.0 * t2 + 4.0) * inv6;
  const double b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * inv6;
  const double b3 = t3 * inv6;

  const double v0 = (-3.0 * t2 + 6.0 * t - 3.0) * inv6;
  const double v1 = (9.0 * t2 - 12.0 * t) * inv6;
  const double v2 = (-9.0 * t2 + 6.0 * t + 3.0) * inv6;
  const double v3 = (3.0 * t2) * inv6;

  const double a0 = 1.0 - t;
  const double a1 = 3.0 * t - 2.0;
  const double a2 = -3.0 * t + 1.0;
  const double a3 = t;

  const double sp = static_cast<double>(spans);
  const double sp2 = sp * sp;
  const double sp3 = sp2 * sp;
  q = static_cast<float>(c0 * b0 + c1 * b1 + c2 * b2 + c3 * b3);
  qp = static_cast<float>((c0 * v0 + c1 * v1 + c2 * v2 + c3 * v3) * sp);
  qpp = static_cast<float>((c0 * a0 + c1 * a1 + c2 * a2 + c3 * a3) * sp2);
  qppp = static_cast<float>((-c0 + 3.0 * c1 - 3.0 * c2 + c3) * sp3);
}

// Banded Cholesky (32x32 symmetric positive definite, lower bandwidth 4: col in [row-3..row]).
bool factor_banded4(const double H[32][4], std::int32_t fixed_controls, double hessian_reg, double L[32][4], double Dscale[32]) {
  double Hs[32][4] = {};
  for (int i = 0; i < 32; ++i) {
    const double d = (i < fixed_controls) ? 1.0 : std::max(H[i][0], 1.0e-12);
    Dscale[i] = 1.0 / std::sqrt(d);
  }
  for (int i = 0; i < 32; ++i) {
    for (int off = 0; off < 4; ++off) {
      const int j = i - off;
      if (j < 0) continue;
      if (i < fixed_controls || j < fixed_controls) {
        Hs[i][off] = (i == j) ? 1.0 : 0.0;
      } else {
        Hs[i][off] = H[i][off] * Dscale[i] * Dscale[j];
        if (off == 0) Hs[i][0] += hessian_reg;
      }
    }
  }
  for (int i = 0; i < 32; ++i) {
    for (int off = 3; off >= 0; --off) {
      const int j = i - off;
      if (j < 0) continue;
      double sum = Hs[i][off];
      for (int k = std::max(0, i - 3); k < j; ++k) {
        sum -= L[i][i - k] * L[j][j - k];
      }
      if (off == 0) {
        if (sum <= 1.0e-20 || !std::isfinite(sum)) return false;
        L[i][0] = std::sqrt(sum);
      } else {
        L[i][off] = sum / L[j][0];
      }
    }
  }
  return true;
}

void solve_banded4(
    const double L[32][4],
    const double Dscale[32],
    std::int32_t fixed_controls,
    const double rhs[32],
    double out[32]) {
  double y[32] = {};
  for (int i = 0; i < 32; ++i) {
    double v = (i < fixed_controls) ? 0.0 : (rhs[i] * Dscale[i]);
    for (int off = 1; off < 4 && i - off >= 0; ++off) {
      v -= L[i][off] * y[i - off];
    }
    y[i] = v / L[i][0];
  }
  for (int i = 31; i >= 0; --i) {
    double v = y[i];
    for (int off = 1; off < 4 && i + off < 32; ++off) {
      v -= L[i + off][off] * y[i + off];
    }
    y[i] = v / L[i][0];
  }
  for (int i = 0; i < 32; ++i) {
    out[i] = (i < fixed_controls) ? 0.0 : (y[i] * Dscale[i]);
  }
}

}  // namespace

bool validate_timeopt_table_schema(std::int32_t schema_version, std::string& error_out) {
  if (schema_version < 3) {
    error_out = "Unsupported legacy TimeOpt table schema version " +
                std::to_string(schema_version) + " (minimum supported is v3)";
    return false;
  }
  return true;
}

void gather_timeopt_output(
    const float* in_pos,
    const float* in_vel,
    const float* in_acc,
    const float* in_jerk,
    const float* in_dt,
    const float* in_duration,
    const std::int32_t* in_count,
    const float* in_timing_controls,
    const std::uint8_t* in_success,
    std::int32_t selected_seed,
    std::int32_t batch_size,
    std::int32_t capacity,
    std::int32_t dof,
    float* out_pos,
    float* out_vel,
    float* out_acc,
    float* out_jerk,
    float* out_dt,
    float* out_duration,
    std::int32_t* out_count,
    float* out_timing_controls) {
  const std::size_t state_elems = static_cast<std::size_t>(capacity) * dof;
  const bool valid = (selected_seed >= 0 && selected_seed < batch_size && in_success[selected_seed] != 0u);
  if (!valid) {
    std::fill_n(out_pos, state_elems, 0.0f);
    std::fill_n(out_vel, state_elems, 0.0f);
    std::fill_n(out_acc, state_elems, 0.0f);
    std::fill_n(out_jerk, state_elems, 0.0f);
    *out_dt = 0.0f;
    *out_duration = 0.0f;
    *out_count = 0;
    std::fill_n(out_timing_controls, kTimingControls, 0.0f);
    return;
  }
  const std::size_t off = static_cast<std::size_t>(selected_seed) * state_elems;
  std::copy_n(in_pos + off, state_elems, out_pos);
  std::copy_n(in_vel + off, state_elems, out_vel);
  std::copy_n(in_acc + off, state_elems, out_acc);
  std::copy_n(in_jerk + off, state_elems, out_jerk);
  *out_dt = in_dt[selected_seed];
  *out_duration = in_duration[selected_seed];
  *out_count = in_count[selected_seed];
  std::copy_n(in_timing_controls + static_cast<std::size_t>(selected_seed) * kTimingControls,
              kTimingControls, out_timing_controls);
}

void gather_timeopt_spatial_controls(
    const float* in_knots,
    const float* in_start_pos,
    const float* in_start_vel,
    const float* in_start_acc,
    const float* in_goal_pos,
    const float* in_knot_dt,
    const std::uint8_t* in_success,
    std::int32_t selected_seed,
    std::int32_t batch_size,
    std::int32_t num_knots,
    std::int32_t dof,
    float* out_spatial_controls) {
  const std::int32_t total_controls = num_knots + 6;
  const std::size_t out_elems = static_cast<std::size_t>(total_controls) * dof;
  const bool valid = (selected_seed >= 0 && selected_seed < batch_size && in_success[selected_seed] != 0u);
  if (!valid) {
    std::fill_n(out_spatial_controls, out_elems, 0.0f);
    return;
  }
  constexpr float v_coeff[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
  constexpr float a_coeff[4] = {1.0f / 3.0f, -1.0f / 6.0f, 1.0f / 3.0f, 11.0f / 6.0f};
  const float kdt = in_knot_dt[selected_seed];
  const float kdt2 = kdt * kdt;
  const std::size_t s_off = static_cast<std::size_t>(selected_seed) * dof;
  const std::size_t k_off = static_cast<std::size_t>(selected_seed) * num_knots * dof;

  for (std::int32_t j = 0; j < dof; ++j) {
    const float sp = in_start_pos[s_off + j];
    const float sv = (in_start_vel != nullptr) ? in_start_vel[s_off + j] : 0.0f;
    const float sa = (in_start_acc != nullptr) ? in_start_acc[s_off + j] : 0.0f;
    const float gp = in_goal_pos[s_off + j];
    for (int i = 0; i < 4; ++i) {
      out_spatial_controls[i * dof + j] = sp + v_coeff[i] * sv * kdt + a_coeff[i] * sa * kdt2;
    }
    for (std::int32_t k = 0; k < num_knots - 1; ++k) {
      out_spatial_controls[(4 + k) * dof + j] = in_knots[k_off + k * dof + j];
    }
    for (int i = 0; i < 3; ++i) {
      out_spatial_controls[(4 + (num_knots - 1) + i) * dof + j] = gp;
    }
  }
}

void scale_trajectory_derivatives(
    float* velocity,
    float* acceleration,
    float* jerk,
    std::int32_t count,
    float speed_scale) {
  const float s1 = speed_scale;
  const float s2 = s1 * s1;
  const float s3 = s2 * s1;
  for (std::int32_t i = 0; i < count; ++i) {
    velocity[i] *= s1;
    acceleration[i] *= s2;
    jerk[i] *= s3;
  }
}

TrajectoryTimeOpt::TrajectoryTimeOpt(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const TrajectoryTimeOptConfig& config)
    : artifact_(artifact), backend_(backend), config_(config) {
  if (config_.num_seeds < 1 || config_.num_seeds > 128 ||
      config_.num_knots < 2 || config_.num_knots > 1024 ||
      config_.num_intervals < 1 || config_.max_iterations < 1 ||
      config_.sample_count < 1 || config_.sample_count > 1000000 ||
      !(std::isfinite(config_.limit_scale) && config_.limit_scale > 0.0f && config_.limit_scale <= 1.0f) ||
      !(std::isfinite(config_.jerk_limit_scale) && config_.jerk_limit_scale > 0.0f && config_.jerk_limit_scale <= 1.0f) ||
      config_.line_search_steps < 1 || config_.sample_newton_iterations < 1 ||
      !std::isfinite(config_.hessian_regularization) || config_.hessian_regularization < 0.0 ||
      !std::isfinite(config_.stationary_tolerance) || config_.stationary_tolerance < 0.0f ||
      !std::isfinite(config_.validation_tolerance) || config_.validation_tolerance < 0.0 ||
      !std::isfinite(config_.init_bound_margin) || config_.init_bound_margin <= 0.0 || config_.init_bound_margin >= 0.5 ||
      !std::isfinite(config_.initial_dual) || config_.initial_dual <= 0.0 ||
      !std::isfinite(config_.fraction_to_boundary) || config_.fraction_to_boundary <= 0.0 || config_.fraction_to_boundary > 1.0 ||
      !std::isfinite(config_.line_search_shrink) || config_.line_search_shrink <= 0.0 || config_.line_search_shrink >= 1.0) {
    throw std::invalid_argument("TrajectoryTimeOpt: invalid configuration");
  }
  dof_ = artifact_.num_dof;
  if (dof_ <= 0 || !artifact_.has_dynamics ||
      artifact_.joint_velocity_bounds.size() != static_cast<std::size_t>(2 * dof_) ||
      artifact_.joint_acceleration_bounds.size() != static_cast<std::size_t>(2 * dof_) ||
      artifact_.joint_jerk_bounds.size() != static_cast<std::size_t>(2 * dof_) ||
      artifact_.joint_effort_bounds.size() != static_cast<std::size_t>(2 * dof_)) {
    throw std::invalid_argument("TrajectoryTimeOpt: artifact missing dynamics/limits");
  }

  v_lim_.resize(static_cast<std::size_t>(dof_));
  a_lim_.resize(static_cast<std::size_t>(dof_));
  j_lim_.resize(static_cast<std::size_t>(dof_));
  tau_lo_.resize(static_cast<std::size_t>(dof_));
  tau_hi_.resize(static_cast<std::size_t>(dof_));
  for (std::int32_t j = 0; j < dof_; ++j) {
    v_lim_[j] = std::min(-artifact_.joint_velocity_bounds[j], artifact_.joint_velocity_bounds[dof_ + j]) * config_.limit_scale;
    a_lim_[j] = std::min(-artifact_.joint_acceleration_bounds[j], artifact_.joint_acceleration_bounds[dof_ + j]) * config_.limit_scale;
    j_lim_[j] = std::min(-artifact_.joint_jerk_bounds[j], artifact_.joint_jerk_bounds[dof_ + j]) * config_.jerk_limit_scale;
    const float elb = artifact_.joint_effort_bounds[j];
    const float eub = artifact_.joint_effort_bounds[dof_ + j];
    tau_lo_[j] = std::max(elb, elb * config_.limit_scale);
    tau_hi_[j] = std::min(eub, eub * config_.limit_scale);
    if (!std::isfinite(v_lim_[j]) || v_lim_[j] <= 0.0f ||
        !std::isfinite(a_lim_[j]) || a_lim_[j] <= 0.0f ||
        !std::isfinite(j_lim_[j]) || j_lim_[j] <= 0.0f ||
        !std::isfinite(tau_lo_[j]) || !std::isfinite(tau_hi_[j]) || tau_lo_[j] > tau_hi_[j]) {
      throw std::invalid_argument("TrajectoryTimeOpt: invalid joint limits");
    }
  }

  precompute_tables();
}

void TrajectoryTimeOpt::precompute_tables() {
  spans_ = config_.num_knots + 2 + (config_.reference_timing ? 1 : 0);
  // Uniform grid [0..num_intervals] + spatial break left/right + 28 timing interior breaks
  const std::int32_t n_dur = config_.num_intervals + 1;
  coll_s_.clear();
  coll_s_.reserve(static_cast<std::size_t>(n_dur + 2 * (spans_ - 1) + 28));
  for (std::int32_t i = 0; i < n_dur; ++i) {
    coll_s_.push_back(static_cast<float>(i) / static_cast<float>(config_.num_intervals));
  }
  const float eps = 1.0e-6f;
  for (std::int32_t k = 1; k < spans_; ++k) {
    const float brk = static_cast<float>(k) / static_cast<float>(spans_);
    coll_s_.push_back(std::max(0.0f, brk - eps));
    coll_s_.push_back(std::min(1.0f, brk + eps));
  }
  for (std::int32_t k = 1; k < kTimingSpans; ++k) {
    coll_s_.push_back(static_cast<float>(k) / static_cast<float>(kTimingSpans));
  }
  points_ = static_cast<std::int32_t>(coll_s_.size());

  coll_timing_first_.resize(static_cast<std::size_t>(points_));
  coll_N0_.resize(static_cast<std::size_t>(points_) * 4u);
  coll_N1_.resize(static_cast<std::size_t>(points_) * 4u);
  coll_N2_.resize(static_cast<std::size_t>(points_) * 4u);
  for (std::int32_t p = 0; p < points_; ++p) {
    coll_timing_first_[p] = eval_clamped_cubic_basis(
        static_cast<double>(coll_s_[p]),
        &coll_N0_[p * 4], &coll_N1_[p * 4], &coll_N2_[p * 4]);
  }
  gl_nodes_.assign(kGlNodes01, kGlNodes01 + 6);
  gl_weights_.assign(kGlWeights01, kGlWeights01 + 6);
}

bool TrajectoryTimeOpt::update_links_inertial(const LinkInertialUpdates& updates, std::string& error_out) {
  for (const auto& u : updates) {
    std::int32_t link_idx = -1;
    for (std::int32_t k = 0; k < artifact_.num_links; ++k) {
      if (artifact_.link_names[k] == u.link_name) {
        link_idx = k;
        break;
      }
    }
    if (link_idx < 0) {
      error_out = "TrajectoryTimeOpt::update_links_inertial: unknown link " + u.link_name;
      return false;
    }
    if (u.has_mass) artifact_.link_masses_com[link_idx * 4 + 3] = u.mass;
    if (u.has_com) {
      artifact_.link_masses_com[link_idx * 4 + 0] = u.com[0];
      artifact_.link_masses_com[link_idx * 4 + 1] = u.com[1];
      artifact_.link_masses_com[link_idx * 4 + 2] = u.com[2];
    }
    if (u.has_inertia) {
      for (int i = 0; i < 6; ++i) artifact_.link_inertias[link_idx * 8 + i] = u.inertia[i];
    }
  }
  return backend_.update_dynamics_inertial(artifact_.link_masses_com, artifact_.link_inertias, error_out);
}

TrajectoryTimeOptResult TrajectoryTimeOpt::timeopt(const TrajectoryTimeOptRequest& req) {
  if (req.knots == nullptr || req.start_position == nullptr || req.goal_position == nullptr) {
    throw std::invalid_argument("TrajectoryTimeOpt::timeopt: null required pointer");
  }
  if (config_.reference_timing && req.knot_dt == nullptr) {
    throw std::invalid_argument("TrajectoryTimeOpt::timeopt: reference_timing requires knot_dt");
  }
  if (!config_.reference_timing &&
      (req.knot_dt != nullptr || req.start_velocity != nullptr ||
       req.start_acceleration != nullptr || req.start_jerk != nullptr)) {
    throw std::invalid_argument("TrajectoryTimeOpt::timeopt: !reference_timing forbids knot_dt and start derivatives");
  }

  const std::int32_t B = config_.num_seeds;
  const std::int32_t K = config_.num_knots;
  const std::int32_t D = dof_;
  const std::int32_t N_int = config_.num_intervals;
  const std::int32_t N_dur = N_int + 1;
  const std::int32_t num_spatial = K + 6;
  const std::int32_t start_offset = config_.reference_timing ? 0 : 1;

  last_spatial_controls_.assign(static_cast<std::size_t>(B) * num_spatial * D, 0.0f);
  last_timing_controls_.assign(static_cast<std::size_t>(B) * kTimingControls, 0.0f);
  last_time_.assign(static_cast<std::size_t>(B) * N_dur, std::numeric_limits<float>::quiet_NaN());
  last_duration_.assign(static_cast<std::size_t>(B), std::numeric_limits<float>::quiet_NaN());
  last_uniform_duration_.assign(static_cast<std::size_t>(B), std::numeric_limits<float>::infinity());
  last_pos_.assign(static_cast<std::size_t>(B) * N_dur * D, std::numeric_limits<float>::quiet_NaN());
  last_vel_.assign(static_cast<std::size_t>(B) * N_dur * D, std::numeric_limits<float>::quiet_NaN());
  last_acc_.assign(static_cast<std::size_t>(B) * N_dur * D, std::numeric_limits<float>::quiet_NaN());
  last_jerk_.assign(static_cast<std::size_t>(B) * N_dur * D, std::numeric_limits<float>::quiet_NaN());
  last_torque_.assign(static_cast<std::size_t>(B) * N_dur * D, std::numeric_limits<float>::quiet_NaN());
  last_success_.assign(static_cast<std::size_t>(B), 0u);
  last_status_.assign(static_cast<std::size_t>(B), 3);
  last_stationary_.assign(static_cast<std::size_t>(B), 0u);

  constexpr float c_vel[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
  constexpr float c_acc[4] = {1.0f / 3.0f, -1.0f / 6.0f, 1.0f / 3.0f, 11.0f / 6.0f};
  constexpr float c_jerk[4] = {0.0f, 0.0f, 0.0f, 1.0f};

  // Step 1: Validate inputs, build spatial controls, evaluate spatial path, pack 3-pass RNEA
  std::vector<bool> input_ok(static_cast<std::size_t>(B), true);
  std::vector<bool> moving_start(static_cast<std::size_t>(B), false);
  std::vector<double> ref_speed(static_cast<std::size_t>(B), 0.0);

  const std::size_t path_elems = static_cast<std::size_t>(B) * points_ * D;
  std::vector<float> path_q(path_elems, 0.0f);
  std::vector<float> path_qp(path_elems, 0.0f);
  std::vector<float> path_qpp(path_elems, 0.0f);
  std::vector<float> path_qppp(path_elems, 0.0f);

  const std::int32_t rnea_batch = B * 3 * points_;
  std::vector<float> rnea_q(static_cast<std::size_t>(rnea_batch) * D, 0.0f);
  std::vector<float> rnea_qd(static_cast<std::size_t>(rnea_batch) * D, 0.0f);
  std::vector<float> rnea_qdd(static_cast<std::size_t>(rnea_batch) * D, 0.0f);

  for (std::int32_t b = 0; b < B; ++b) {
    float kdt = config_.reference_timing ? req.knot_dt[b] : 1.0f;
    if (config_.reference_timing && (!std::isfinite(kdt) || kdt <= 0.0f)) {
      input_ok[b] = false;
      continue;
    }
    const float kdt2 = kdt * kdt;
    const float kdt3 = kdt2 * kdt;
    bool ok = true;
    bool is_static_start = true;
    bool is_stationary = true;
    float* sc = &last_spatial_controls_[static_cast<std::size_t>(b) * num_spatial * D];

    for (std::int32_t j = 0; j < D; ++j) {
      const float sp = req.start_position[b * D + j];
      const float gp = req.goal_position[b * D + j];
      const float sv = req.start_velocity ? req.start_velocity[b * D + j] : 0.0f;
      const float sa = req.start_acceleration ? req.start_acceleration[b * D + j] : 0.0f;
      const float sj = req.start_jerk ? req.start_jerk[b * D + j] : 0.0f;
      if (!std::isfinite(sp) || !std::isfinite(gp) || !std::isfinite(sv) || !std::isfinite(sa) || !std::isfinite(sj)) {
        ok = false;
      }
      if (sv != 0.0f || sa != 0.0f || sj != 0.0f) is_static_start = false;
      if (std::fabs(gp - sp) > config_.stationary_tolerance) is_stationary = false;

      for (int i = 0; i < 4; ++i) {
        sc[i * D + j] = sp + c_vel[i] * sv * kdt + c_acc[i] * sa * kdt2 + c_jerk[i] * sj * kdt3;
      }
      for (std::int32_t k = 0; k < K - 1; ++k) {
        const float kv = req.knots[(b * K + k) * D + j];
        if (!std::isfinite(kv)) ok = false;
        if (std::fabs(kv - sp) > config_.stationary_tolerance) is_stationary = false;
        sc[(4 + k) * D + j] = kv;
      }
      for (int i = 0; i < 3; ++i) {
        sc[(4 + (K - 1) + i) * D + j] = gp;
      }
    }
    input_ok[b] = ok;
    if (!ok) continue;

    moving_start[b] = (!is_static_start && config_.reference_timing);
    last_stationary_[b] = (is_stationary && is_static_start) ? 1u : 0u;
    if (config_.reference_timing) {
      const double ref_dur = static_cast<double>(kdt) * static_cast<double>(spans_);
      ref_speed[b] = 1.0 / (ref_dur * ref_dur);
    }

    for (std::int32_t p = 0; p < points_; ++p) {
      const std::size_t po = (static_cast<std::size_t>(b) * points_ + p) * D;
      const std::size_t r0 = ((static_cast<std::size_t>(b) * 3 + 0) * points_ + p) * D;
      const std::size_t r1 = ((static_cast<std::size_t>(b) * 3 + 1) * points_ + p) * D;
      const std::size_t r2 = ((static_cast<std::size_t>(b) * 3 + 2) * points_ + p) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        float q = 0.0f, qp = 0.0f, qpp = 0.0f, qppp = 0.0f;
        eval_spatial_path_1d(sc, D, j, spans_, start_offset, static_cast<double>(coll_s_[p]), q, qp, qpp, qppp);
        path_q[po + j] = q;
        path_qp[po + j] = qp;
        path_qpp[po + j] = qpp;
        path_qppp[po + j] = qppp;
        // Pass 0: (q, 0, 0) -> g(q)
        rnea_q[r0 + j] = q;
        // Pass 1: (q, 0, q') -> g(q) + M(q) q'
        rnea_q[r1 + j] = q;
        rnea_qdd[r1 + j] = qp;
        // Pass 2: (q, q', q'') -> g(q) + M(q) q'' + C(q, q') q'
        rnea_q[r2 + j] = q;
        rnea_qd[r2 + j] = qp;
        rnea_qdd[r2 + j] = qpp;
      }
    }
  }

  // Step 2: Batched 3-pass RNEA forward inverse dynamics
  RneaOutput rnea_out;
  std::string err;
  if (!backend_.compute_rnea_forward(rnea_q, rnea_qd, rnea_qdd, rnea_batch, false, nullptr, rnea_out, err)) {
    throw std::runtime_error("TrajectoryTimeOpt: RNEA failed: " + err);
  }

  // Step 3-6: Per-seed Mehrotra Predictor-Corrector IPM + Validation + Time Integration
  for (std::int32_t b = 0; b < B; ++b) {
    if (!input_ok[b]) {
      last_status_[b] = 3;
      last_success_[b] = 0u;
      continue;
    }

    // Extract (g, a, b) dynamics coefficients and compute uniform feasible interval [lo, hi]
    const std::size_t pd = static_cast<std::size_t>(points_) * D;
    std::vector<float> dyn_g(pd), dyn_a(pd), dyn_b(pd);
    double lo = 0.0;
    double hi = std::numeric_limits<double>::infinity();
    bool gravity_feasible = true;
    for (std::int32_t p = 0; p < points_; ++p) {
      const std::size_t po = (static_cast<std::size_t>(b) * points_ + p) * D;
      const std::size_t r0 = ((static_cast<std::size_t>(b) * 3 + 0) * points_ + p) * D;
      const std::size_t r1 = ((static_cast<std::size_t>(b) * 3 + 1) * points_ + p) * D;
      const std::size_t r2 = ((static_cast<std::size_t>(b) * 3 + 2) * points_ + p) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        const float g = rnea_out.tau[r0 + j];
        const float a = rnea_out.tau[r1 + j] - g;
        const float bc = rnea_out.tau[r2 + j] - g;
        dyn_g[p * D + j] = g;
        dyn_a[p * D + j] = a;
        dyn_b[p * D + j] = bc;

        const double qp = std::fabs(static_cast<double>(path_qp[po + j]));
        const double qpp = std::fabs(static_cast<double>(path_qpp[po + j]));
        const double qppp = std::fabs(static_cast<double>(path_qppp[po + j]));
        if (qp > 0.0) {
          const double r = static_cast<double>(v_lim_[j]) / qp;
          hi = std::min(hi, r * r);
        }
        if (qpp > 0.0) hi = std::min(hi, static_cast<double>(a_lim_[j]) / qpp);
        if (qppp > 0.0) hi = std::min(hi, std::pow(static_cast<double>(j_lim_[j]) / qppp, 2.0 / 3.0));
        if (std::fabs(bc) > 1.0e-12) {
          const double x1 = (static_cast<double>(tau_lo_[j]) - g) / bc;
          const double x2 = (static_cast<double>(tau_hi_[j]) - g) / bc;
          lo = std::max(lo, std::min(x1, x2));
          hi = std::min(hi, std::max(x1, x2));
        } else {
          if (g < tau_lo_[j] - 1.0e-5f || g > tau_hi_[j] + 1.0e-5f) gravity_feasible = false;
        }
      }
    }

    // Handle stationary path directly
    if (last_stationary_[b] != 0u) {
      if (!gravity_feasible) {
        last_status_[b] = 1;
        last_success_[b] = 0u;
        continue;
      }
      last_status_[b] = 0;
      last_success_[b] = 1u;
      last_duration_[b] = 0.0f;
      last_uniform_duration_[b] = 0.0f;
      for (int i = 0; i < kTimingControls; ++i) last_timing_controls_[b * kTimingControls + i] = 1.0f;
      for (std::int32_t i = 0; i < N_dur; ++i) {
        last_time_[b * N_dur + i] = 0.0f;
        const std::size_t dst = (static_cast<std::size_t>(b) * N_dur + i) * D;
        const std::size_t src = (static_cast<std::size_t>(b) * points_ + i) * D;
        for (std::int32_t j = 0; j < D; ++j) {
          last_pos_[dst + j] = path_q[src + j];
          last_vel_[dst + j] = 0.0f;
          last_acc_[dst + j] = 0.0f;
          last_jerk_[dst + j] = 0.0f;
          last_torque_[dst + j] = dyn_g[i * D + j];
        }
      }
      continue;
    }

    const bool fixed_start = moving_start[b];
    const std::int32_t n_fixed = fixed_start ? 2 : 0;
    if (!gravity_feasible || !std::isfinite(hi) || hi <= 0.0 || (!fixed_start && lo >= hi)) {
      last_status_[b] = 1;
      last_success_[b] = 0u;
      continue;
    }

    double base = 1.0;
    double y0 = 1.0;
    if (fixed_start) {
      base = ref_speed[b];
      y0 = 1.0;
    } else if (config_.reference_timing) {
      const double margin = config_.init_bound_margin * (hi - lo);
      base = std::min(std::max(ref_speed[b], std::max(lo + margin, 1.0e-12)), hi - margin);
      y0 = 1.0;
    } else {
      base = std::max(0.5 * (hi + lo), 1.0e-12);
      y0 = (hi - config_.init_bound_margin * (hi - lo)) / base;
    }
    if (!std::isfinite(base) || base <= 0.0 || !std::isfinite(y0) || y0 <= 0.0) {
      last_status_[b] = 1;
      last_success_[b] = 0u;
      continue;
    }
    last_uniform_duration_[b] = static_cast<float>(1.0 / std::sqrt(y0 * base));

    // Precompute normalized constraint row vectors for all (point, joint)
    // 7 inequalities per (p, j): [0] vel^2 <= 1, [1] +acc <= 1, [2] -acc <= 1,
    // [3] +tau <= tau_hi_n, [4] -tau <= tau_lo_n, [5] +jerk <= 1, [6] -jerk <= 1.
    struct RowData {
      double a_v[4];
      double a_a[4];
      double a_t[4];
      double a_j[4];
      double t_hi_rhs;
      double t_lo_rhs;
      bool skip_012;
    };
    std::vector<RowData> rows(pd);
    for (std::int32_t p = 0; p < points_; ++p) {
      const std::size_t po = (static_cast<std::size_t>(b) * points_ + p) * D;
      const float* N0 = &coll_N0_[p * 4];
      const float* N1 = &coll_N1_[p * 4];
      const float* N2 = &coll_N2_[p * 4];
      for (std::int32_t j = 0; j < D; ++j) {
        RowData& rd = rows[p * D + j];
        const double qp = path_qp[po + j];
        const double qpp = path_qpp[po + j];
        const double qppp = path_qppp[po + j];
        const double g = dyn_g[p * D + j];
        const double a = dyn_a[p * D + j];
        const double bc = dyn_b[p * D + j];
        const double vl2 = static_cast<double>(v_lim_[j]) * v_lim_[j];
        const double al = a_lim_[j];
        const double jl = j_lim_[j];
        const double tscale = std::max({std::fabs(static_cast<double>(tau_lo_[j])),
                                        std::fabs(static_cast<double>(tau_hi_[j])), 1.0e-12});
        rd.t_hi_rhs = (static_cast<double>(tau_hi_[j]) - g) / tscale;
        rd.t_lo_rhs = (g - static_cast<double>(tau_lo_[j])) / tscale;
        rd.skip_012 = (p == 0 && fixed_start);
        if (rd.skip_012) {
          rd.t_hi_rhs = 1.0;
          rd.t_lo_rhs = 1.0;
        }
        for (int k = 0; k < 4; ++k) {
          rd.a_v[k] = rd.skip_012 ? 0.0 : (base * qp * qp * N0[k] / vl2);
          rd.a_a[k] = rd.skip_012 ? 0.0 : (base * (qpp * N0[k] + 0.5 * qp * N1[k]) / al);
          rd.a_t[k] = rd.skip_012 ? 0.0 : (base * (bc * N0[k] + 0.5 * a * N1[k]) / tscale);
          rd.a_j[k] = base * (qppp * N0[k] + 1.5 * qpp * N1[k] + 0.5 * qp * N2[k]) / jl;
        }
      }
    }

    // Initialize controls y[32] and duals lambda
    double y[32];
    double best_y[32];
    for (int i = 0; i < 32; ++i) {
      y[i] = y0;
      best_y[i] = y0;
    }

    auto eval_duration_cost = [&](const double yc[32]) -> double {
      double s = 0.0;
      for (std::int32_t p = 0; p < N_dur; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * yc[f + k];
        s += 1.0 / std::sqrt(std::max(z, 1.0e-20));
      }
      return s / static_cast<double>(N_dur);
    };

    auto eval_slacks = [&](const double yc[32], std::vector<double>& sl_rows, double sl_pos[32]) -> bool {
      for (int i = 0; i < 32; ++i) {
        sl_pos[i] = yc[i];
        if (!(sl_pos[i] > 0.0) || !std::isfinite(sl_pos[i])) return false;
      }
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * yc[f + k];
        if (!(z > 0.0) || !std::isfinite(z)) return false;
        const double sqrt_bx = std::sqrt(base * z);
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          double cv = 0.0, ca = 0.0, ct = 0.0, cj = 0.0;
          for (int k = 0; k < 4; ++k) {
            const double yk = yc[f + k];
            cv += rd.a_v[k] * yk;
            ca += rd.a_a[k] * yk;
            ct += rd.a_t[k] * yk;
            cj += rd.a_j[k] * yk;
          }
          const double jval = sqrt_bx * cj;
          double* sl = &sl_rows[(p * D + j) * 7];
          sl[0] = 1.0 - cv;
          sl[1] = 1.0 - ca;
          sl[2] = 1.0 + ca;
          sl[3] = rd.t_hi_rhs - ct;
          sl[4] = rd.t_lo_rhs + ct;
          sl[5] = 1.0 - jval;
          sl[6] = 1.0 + jval;
          for (int m = 0; m < 7; ++m) {
            if (!(sl[m] > 0.0) || !std::isfinite(sl[m])) return false;
          }
        }
      }
      return true;
    };

    const std::size_t n_ineq_rows = pd * 7u;
    const double m_total = static_cast<double>(n_ineq_rows + 32u);
    std::vector<double> sl_rows(n_ineq_rows, 1.0);
    double sl_pos[32] = {};
    if (!eval_slacks(y, sl_rows, sl_pos)) {
      last_status_[b] = fixed_start ? 2 : 1;
      last_success_[b] = 0u;
      continue;
    }
    double best_cost = eval_duration_cost(y);
    std::vector<double> dual_rows(n_ineq_rows, config_.initial_dual);
    double dual_pos[32];
    for (int i = 0; i < 32; ++i) dual_pos[i] = config_.initial_dual;

    // IPM iterations (Mehrotra Predictor-Corrector)
    // Reusable per-seed IPM scratch buffers (eliminates 600 KB/iter heap churn)
    std::vector<double> aff_prod_rows(n_ineq_rows, 0.0);
    std::vector<double> dd_rows(n_ineq_rows, 0.0);
    std::vector<double> cand_sl_rows(n_ineq_rows);
    for (std::int32_t iter = 0; iter < config_.max_iterations; ++iter) {
      double grad[32] = {};
      double H[32][4] = {};

      // Objective gradient & Hessian over N_dur
      for (std::int32_t p = 0; p < N_dur; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double inv_sqrt = 1.0 / std::sqrt(z);
        const double gq = -0.5 * inv_sqrt / (z * static_cast<double>(N_dur));
        const double hq = -1.5 * gq / z;
        for (int k = 0; k < 4; ++k) {
          grad[f + k] += gq * N0[k];
          for (int l = 0; l <= k; ++l) {
            H[f + k][k - l] += hq * N0[k] * N0[l];
          }
        }
      }

      // Positive control barrier (-y_i <= 0 -> J = -e_i; dual cancels in Schur complement, only H += d/s)
      for (int i = 0; i < 32; ++i) {
        H[i][0] += dual_pos[i] / std::max(sl_pos[i], 1.0e-12);
      }

      // Constraint rows barrier (dual cancels in Schur complement; grad holds objective gradient only)
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double sqrt_bx = std::sqrt(base * z);
        const double c_half = 0.5 * sqrt_bx / z;
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          const double* sl = &sl_rows[(p * D + j) * 7];
          const double* dl = &dual_rows[(p * D + j) * 7];
          double cj = 0.0;
          for (int k = 0; k < 4; ++k) cj += rd.a_j[k] * y[f + k];
          double Jj[4];
          for (int k = 0; k < 4; ++k) Jj[k] = sqrt_bx * rd.a_j[k] + c_half * cj * N0[k];

          auto add_lin = [&](const double J[4], double d_pos, double s_pos, double d_neg, double s_neg) {
            const double dh = (d_pos / std::max(s_pos, 1.0e-12)) + (d_neg / std::max(s_neg, 1.0e-12));
            for (int k = 0; k < 4; ++k) {
              for (int l = 0; l <= k; ++l) H[f + k][k - l] += dh * J[k] * J[l];
            }
          };
          // Velocity (upper only)
          if (!rd.skip_012) {
            const double dh0 = dl[0] / std::max(sl[0], 1.0e-12);
            for (int k = 0; k < 4; ++k) {
              for (int l = 0; l <= k; ++l) H[f + k][k - l] += dh0 * rd.a_v[k] * rd.a_v[l];
            }
            add_lin(rd.a_a, dl[1], sl[1], dl[2], sl[2]);
            add_lin(rd.a_t, dl[3], sl[3], dl[4], sl[4]);
          }
          add_lin(Jj, dl[5], sl[5], dl[6], sl[6]);
          // Exact 2nd-order jerk Hessian term (timeopt_solver_kernel.cuh:124-154)
          const double lam_j = dl[5] - dl[6];
          if (lam_j != 0.0) {
            const double c_nn = -0.25 * sqrt_bx * cj / (z * z);
            for (int k = 0; k < 4; ++k) {
              for (int l = 0; l <= k; ++l) {
                const double h2 = c_half * (rd.a_j[k] * N0[l] + N0[k] * rd.a_j[l]) + c_nn * N0[k] * N0[l];
                H[f + k][k - l] += lam_j * h2;
              }
            }
          }
        }
      }

      double L[32][4] = {};
      double Dscale[32] = {};
      if (!factor_banded4(H, n_fixed, config_.hessian_regularization, L, Dscale)) break;

      // Predictor solve: H dy_aff = -grad
      double neg_grad[32];
      for (int i = 0; i < 32; ++i) neg_grad[i] = -grad[i];
      double dy_aff[32] = {};
      solve_banded4(L, Dscale, n_fixed, neg_grad, dy_aff);

      // Compute affine step limits & Mehrotra centering sigma * mu
      double alpha_p_aff = 1.0, alpha_d_aff = 1.0;
      double mu = 0.0;
      double aff_prod_pos[32] = {};
      for (int i = 0; i < 32; ++i) {
        const double ds = dy_aff[i];
        const double dd = -dual_pos[i] - (dual_pos[i] / sl_pos[i]) * ds;
        if (ds < 0.0) alpha_p_aff = std::min(alpha_p_aff, -sl_pos[i] / ds);
        if (dd < 0.0) alpha_d_aff = std::min(alpha_d_aff, -dual_pos[i] / dd);
        mu += sl_pos[i] * dual_pos[i];
        aff_prod_pos[i] = ds * dd;
      }
      std::fill(aff_prod_rows.begin(), aff_prod_rows.end(), 0.0);
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double sqrt_bx = std::sqrt(base * z);
        const double c_half = 0.5 * sqrt_bx / z;
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          const double* sl = &sl_rows[(p * D + j) * 7];
          const double* dl = &dual_rows[(p * D + j) * 7];
          double* ap = &aff_prod_rows[(p * D + j) * 7];
          double dv = 0.0, da = 0.0, dt = 0.0, dj = 0.0, cj = 0.0;
          for (int k = 0; k < 4; ++k) {
            const double dyk = dy_aff[f + k];
            dv += rd.a_v[k] * dyk;
            da += rd.a_a[k] * dyk;
            dt += rd.a_t[k] * dyk;
            cj += rd.a_j[k] * y[f + k];
          }
          for (int k = 0; k < 4; ++k) {
            dj += (sqrt_bx * rd.a_j[k] + c_half * cj * N0[k]) * dy_aff[f + k];
          }
          const double ds_arr[7] = {-dv, -da, da, -dt, dt, -dj, dj};
          for (int m = 0; m < 7; ++m) {
            const double ds = ds_arr[m];
            const double safe_sl = std::max(sl[m], 1.0e-12);
            const double dd = -dl[m] - (dl[m] / safe_sl) * ds;
            if (ds < 0.0) alpha_p_aff = std::min(alpha_p_aff, -sl[m] / ds);
            if (dd < 0.0) alpha_d_aff = std::min(alpha_d_aff, -dl[m] / dd);
            mu += sl[m] * dl[m];
            ap[m] = ds * dd;
          }
        }
      }
      mu /= m_total;

      double mu_aff = 0.0;
      for (int i = 0; i < 32; ++i) {
        const double ds = dy_aff[i];
        const double dd = -dual_pos[i] - (dual_pos[i] / sl_pos[i]) * ds;
        mu_aff += (sl_pos[i] + alpha_p_aff * ds) * (dual_pos[i] + alpha_d_aff * dd);
      }
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double sqrt_bx = std::sqrt(base * z);
        const double c_half = 0.5 * sqrt_bx / z;
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          const double* sl = &sl_rows[(p * D + j) * 7];
          const double* dl = &dual_rows[(p * D + j) * 7];
          double dv = 0.0, da = 0.0, dt = 0.0, dj = 0.0, cj = 0.0;
          for (int k = 0; k < 4; ++k) {
            const double dyk = dy_aff[f + k];
            dv += rd.a_v[k] * dyk;
            da += rd.a_a[k] * dyk;
            dt += rd.a_t[k] * dyk;
            cj += rd.a_j[k] * y[f + k];
          }
          for (int k = 0; k < 4; ++k) dj += (sqrt_bx * rd.a_j[k] + c_half * cj * N0[k]) * dy_aff[f + k];
          const double ds_arr[7] = {-dv, -da, da, -dt, dt, -dj, dj};
          for (int m = 0; m < 7; ++m) {
            const double ds = ds_arr[m];
            const double safe_sl = std::max(sl[m], 1.0e-12);
            const double dd = -dl[m] - (dl[m] / safe_sl) * ds;
            mu_aff += (sl[m] + alpha_p_aff * ds) * (dl[m] + alpha_d_aff * dd);
          }
        }
      }
      mu_aff /= m_total;
      const double ratio = std::min(std::max(mu_aff / std::max(mu, 1.0e-30), 0.0), 1.0);
      const double sigma_mu = ratio * ratio * ratio * mu;

      // Corrector RHS = -grad + left - sigma_mu * right (timeopt_solver_kernel.cuh:364-375, 448)
      double corr_rhs[32];
      for (int i = 0; i < 32; ++i) {
        corr_rhs[i] = -grad[i] + (sigma_mu - aff_prod_pos[i]) / std::max(sl_pos[i], 1.0e-12);
      }
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double sqrt_bx = std::sqrt(base * z);
        const double c_half = 0.5 * sqrt_bx / z;
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          const double* sl = &sl_rows[(p * D + j) * 7];
          const double* ap = &aff_prod_rows[(p * D + j) * 7];
          double cj = 0.0;
          for (int k = 0; k < 4; ++k) cj += rd.a_j[k] * y[f + k];
          double Jj[4];
          for (int k = 0; k < 4; ++k) Jj[k] = sqrt_bx * rd.a_j[k] + c_half * cj * N0[k];

          auto add_rhs = [&](const double J[4], double c_pos, double c_neg) {
            const double w = c_pos - c_neg;
            for (int k = 0; k < 4; ++k) corr_rhs[f + k] += w * J[k];
          };
          if (!rd.skip_012) {
            const double c0 = (ap[0] - sigma_mu) / std::max(sl[0], 1.0e-12);
            for (int k = 0; k < 4; ++k) corr_rhs[f + k] += c0 * rd.a_v[k];
            add_rhs(rd.a_a, (ap[1] - sigma_mu) / std::max(sl[1], 1.0e-12),
                            (ap[2] - sigma_mu) / std::max(sl[2], 1.0e-12));
            add_rhs(rd.a_t, (ap[3] - sigma_mu) / std::max(sl[3], 1.0e-12),
                            (ap[4] - sigma_mu) / std::max(sl[4], 1.0e-12));
          }
          add_rhs(Jj, (ap[5] - sigma_mu) / std::max(sl[5], 1.0e-12),
                      (ap[6] - sigma_mu) / std::max(sl[6], 1.0e-12));
        }
      }

      double dy[32] = {};
      solve_banded4(L, Dscale, n_fixed, corr_rhs, dy);

      // Fraction-to-boundary step limits alpha_p, alpha_d
      double ap_max = 1.0, ad_max = 1.0;
      double dd_pos[32] = {};
      for (int i = 0; i < 32; ++i) {
        const double ds = dy[i];
        dd_pos[i] = (sigma_mu - aff_prod_pos[i] - sl_pos[i] * dual_pos[i] - dual_pos[i] * ds) / sl_pos[i];
        if (ds < 0.0) ap_max = std::min(ap_max, -sl_pos[i] / ds);
        if (dd_pos[i] < 0.0) ad_max = std::min(ad_max, -dual_pos[i] / dd_pos[i]);
      }
      std::fill(dd_rows.begin(), dd_rows.end(), 0.0);
      for (std::int32_t p = 0; p < points_; ++p) {
        const int f = coll_timing_first_[p];
        const float* N0 = &coll_N0_[p * 4];
        double z = 0.0;
        for (int k = 0; k < 4; ++k) z += N0[k] * y[f + k];
        z = std::max(z, 1.0e-20);
        const double sqrt_bx = std::sqrt(base * z);
        const double c_half = 0.5 * sqrt_bx / z;
        for (std::int32_t j = 0; j < D; ++j) {
          const RowData& rd = rows[p * D + j];
          const double* sl = &sl_rows[(p * D + j) * 7];
          const double* dl = &dual_rows[(p * D + j) * 7];
          const double* ap = &aff_prod_rows[(p * D + j) * 7];
          double* ddr = &dd_rows[(p * D + j) * 7];
          double dv = 0.0, da = 0.0, dt = 0.0, dj = 0.0, cj = 0.0;
          for (int k = 0; k < 4; ++k) {
            dv += rd.a_v[k] * dy[f + k];
            da += rd.a_a[k] * dy[f + k];
            dt += rd.a_t[k] * dy[f + k];
            cj += rd.a_j[k] * y[f + k];
          }
          for (int k = 0; k < 4; ++k) dj += (sqrt_bx * rd.a_j[k] + c_half * cj * N0[k]) * dy[f + k];
          const double ds_arr[7] = {-dv, -da, da, -dt, dt, -dj, dj};
          for (int m = 0; m < 7; ++m) {
            const double ds = ds_arr[m];
            const double safe_sl = std::max(sl[m], 1.0e-12);
            ddr[m] = (sigma_mu - ap[m] - sl[m] * dl[m] - dl[m] * ds) / safe_sl;
            if (ds < 0.0) ap_max = std::min(ap_max, -sl[m] / ds);
            if (ddr[m] < 0.0) ad_max = std::min(ad_max, -dl[m] / ddr[m]);
          }
        }
      }
      const double alpha_p0 = std::min(config_.fraction_to_boundary * ap_max, 1.0);
      const double alpha_d = std::min(config_.fraction_to_boundary * ad_max, 1.0);

      // 8-step halving line search for strict feasibility
      bool accepted = false;
      double cand_sl_pos[32] = {};
      double cand_y[32] = {};
      double step = alpha_p0;
      const int ls_steps = std::max(1, config_.line_search_steps);
      for (int ls = 0; ls < ls_steps; ++ls) {
        for (int i = 0; i < 32; ++i) cand_y[i] = y[i] + step * dy[i];
        if (eval_slacks(cand_y, cand_sl_rows, cand_sl_pos)) {
          accepted = true;
          break;
        }
        step *= config_.line_search_shrink;
      }
      if (!accepted) break;

      for (int i = 0; i < 32; ++i) {
        y[i] = cand_y[i];
        sl_pos[i] = cand_sl_pos[i];
        dual_pos[i] = std::max(dual_pos[i] + alpha_d * dd_pos[i], 1.0e-12);
      }
      sl_rows.swap(cand_sl_rows);
      for (std::size_t idx = 0; idx < n_ineq_rows; ++idx) {
        dual_rows[idx] = std::max(dual_rows[idx] + alpha_d * dd_rows[idx], 1.0e-12);
      }
      const double cost = eval_duration_cost(y);
      if (cost < best_cost) {
        best_cost = cost;
        for (int i = 0; i < 32; ++i) best_y[i] = y[i];
      }
    }

    // Write physical timing controls x_ctrl = best_y * base
    for (int i = 0; i < kTimingControls; ++i) {
      last_timing_controls_[b * kTimingControls + i] = static_cast<float>(best_y[i] * base);
    }

    // Post-solve validation across all collocation points (tol = 2e-5)
    bool valid_all = true;
    for (std::int32_t p = 0; p < points_; ++p) {
      const int f = coll_timing_first_[p];
      const float* N0 = &coll_N0_[p * 4];
      const float* N1 = &coll_N1_[p * 4];
      const float* N2 = &coll_N2_[p * 4];
      double x = 0.0, xp = 0.0, xpp = 0.0;
      for (int k = 0; k < 4; ++k) {
        const double ctrl = best_y[f + k] * base;
        x += N0[k] * ctrl;
        xp += N1[k] * ctrl;
        xpp += N2[k] * ctrl;
      }
      if (!(x > 0.0) || !std::isfinite(x)) {
        valid_all = false;
        break;
      }
      const double sx = std::sqrt(x);
      const std::size_t po = (static_cast<std::size_t>(b) * points_ + p) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        const double qp = path_qp[po + j];
        const double qpp = path_qpp[po + j];
        const double qppp = path_qppp[po + j];
        const double vel = qp * sx;
        const double acc = qpp * x + 0.5 * qp * xp;
        const double jerk = sx * (qppp * x + 1.5 * qpp * xp + 0.5 * qp * xpp);
        const double tau = dyn_g[p * D + j] + 0.5 * dyn_a[p * D + j] * xp + dyn_b[p * D + j] * x;
        const double tol = config_.validation_tolerance;
        const double tau_dyn = 0.5 * dyn_a[p * D + j] * xp + dyn_b[p * D + j] * x;
        const double tau_tol = (std::fabs(tau_dyn) > 0.0) ? (std::fabs(tau_dyn) * tol) : 0.0;
        if (!std::isfinite(vel) || !std::isfinite(acc) || !std::isfinite(jerk) || !std::isfinite(tau) ||
            std::fabs(vel) > v_lim_[j] * (1.0 + tol) ||
            std::fabs(acc) > a_lim_[j] * (1.0 + tol) ||
            std::fabs(jerk) > j_lim_[j] * (1.0 + tol) ||
            tau < tau_lo_[j] - tau_tol ||
            tau > tau_hi_[j] + tau_tol) {
          valid_all = false;
          break;
        }
      }
      if (!valid_all) break;
    }

    if (!valid_all) {
      last_status_[b] = 2;
      last_success_[b] = 0u;
      continue;
    }

    // Reconstruct output states at N_dur uniform nodes & 6-point Gauss-Legendre time integration
    last_status_[b] = 0;
    last_success_[b] = 1u;
    last_time_[b * N_dur + 0] = 0.0f;
    double accum_t = 0.0;
    for (std::int32_t i = 0; i < N_int; ++i) {
      const double s0 = static_cast<double>(i) / static_cast<double>(N_int);
      const double ds = 1.0 / static_cast<double>(N_int);
      double dt_cell = 0.0;
      for (int q = 0; q < 6; ++q) {
        const double sq = s0 + ds * kGlNodes01[q];
        float n0[4], n1[4], n2[4];
        const int f = eval_clamped_cubic_basis(sq, n0, n1, n2);
        double xq = 0.0;
        for (int k = 0; k < 4; ++k) xq += n0[k] * (best_y[f + k] * base);
        dt_cell += kGlWeights01[q] / std::sqrt(std::max(xq, 1.0e-20));
      }
      accum_t += dt_cell * ds;
      last_time_[b * N_dur + i + 1] = static_cast<float>(accum_t);
    }
    last_duration_[b] = static_cast<float>(accum_t);

    for (std::int32_t p = 0; p < N_dur; ++p) {
      const int f = coll_timing_first_[p];
      const float* N0 = &coll_N0_[p * 4];
      const float* N1 = &coll_N1_[p * 4];
      const float* N2 = &coll_N2_[p * 4];
      double x = 0.0, xp = 0.0, xpp = 0.0;
      for (int k = 0; k < 4; ++k) {
        const double ctrl = best_y[f + k] * base;
        x += N0[k] * ctrl;
        xp += N1[k] * ctrl;
        xpp += N2[k] * ctrl;
      }
      const double sx = std::sqrt(x);
      const std::size_t dst = (static_cast<std::size_t>(b) * N_dur + p) * D;
      const std::size_t po = (static_cast<std::size_t>(b) * points_ + p) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        const double qp = path_qp[po + j];
        const double qpp = path_qpp[po + j];
        const double qppp = path_qppp[po + j];
        last_pos_[dst + j] = path_q[po + j];
        last_vel_[dst + j] = static_cast<float>(qp * sx);
        last_acc_[dst + j] = static_cast<float>(qpp * x + 0.5 * qp * xp);
        last_jerk_[dst + j] = static_cast<float>(sx * (qppp * x + 1.5 * qpp * xp + 0.5 * qp * xpp));
        last_torque_[dst + j] = static_cast<float>(dyn_g[p * D + j] + 0.5 * dyn_a[p * D + j] * xp + dyn_b[p * D + j] * x);
      }
    }
  }

  has_solved_ = true;
  TrajectoryTimeOptResult res;
  res.timing_controls = last_timing_controls_.data();
  res.time = last_time_.data();
  res.duration = last_duration_.data();
  res.position = last_pos_.data();
  res.velocity = last_vel_.data();
  res.acceleration = last_acc_.data();
  res.jerk = last_jerk_.data();
  res.torque = last_torque_.data();
  res.uniform_duration = last_uniform_duration_.data();
  res.success = last_success_.data();
  res.status = last_status_.data();
  return res;
}

TrajectoryTimeOptSamples TrajectoryTimeOpt::sample(const float* times, std::int32_t sample_count_override) {
  if (!has_solved_) {
    throw std::invalid_argument("TrajectoryTimeOpt::sample: must call timeopt() first");
  }
  if (times == nullptr) {
    throw std::invalid_argument("TrajectoryTimeOpt::sample: null times pointer");
  }
  const std::int32_t S = (sample_count_override > 0) ? sample_count_override : config_.sample_count;
  const std::int32_t B = config_.num_seeds;
  const std::int32_t K = config_.num_knots;
  const std::int32_t D = dof_;
  const std::int32_t N_int = config_.num_intervals;
  const std::int32_t N_dur = N_int + 1;
  const std::int32_t num_spatial = K + 6;
  const std::int32_t start_offset = config_.reference_timing ? 0 : 1;

  const std::size_t elems = static_cast<std::size_t>(B) * S * D;
  sample_pos_.assign(elems, std::numeric_limits<float>::quiet_NaN());
  sample_vel_.assign(elems, std::numeric_limits<float>::quiet_NaN());
  sample_acc_.assign(elems, std::numeric_limits<float>::quiet_NaN());
  sample_jerk_.assign(elems, std::numeric_limits<float>::quiet_NaN());
  sample_progress_.assign(static_cast<std::size_t>(B) * S, std::numeric_limits<float>::quiet_NaN());

  for (std::int32_t b = 0; b < B; ++b) {
    if (last_success_[b] == 0u) continue;
    const float* sc = &last_spatial_controls_[static_cast<std::size_t>(b) * num_spatial * D];
    const float* tc = &last_timing_controls_[static_cast<std::size_t>(b) * kTimingControls];
    const float* tgrid = &last_time_[static_cast<std::size_t>(b) * N_dur];
    const float dur = last_duration_[b];
    const bool stationary = (last_stationary_[b] != 0u);

    for (std::int32_t i = 0; i < S; ++i) {
      const float treq = times[b * S + i];
      if (!std::isfinite(treq)) continue;
      const std::size_t dst = (static_cast<std::size_t>(b) * S + i) * D;

      const bool out_of_range = (treq < 0.0f || treq > dur || stationary);
      double s = 0.0;
      if (stationary || treq <= 0.0f) {
        s = 0.0;
      } else if (treq >= dur) {
        s = 1.0;
      } else {
        // Binary search time cell
        std::int32_t lo = 0, hi = N_int - 1;
        while (lo < hi) {
          const std::int32_t mid = (lo + hi) / 2;
          if (treq <= tgrid[mid + 1]) hi = mid;
          else lo = mid + 1;
        }
        const double s_lo = static_cast<double>(lo) / static_cast<double>(N_int);
        const double s_hi = static_cast<double>(lo + 1) / static_cast<double>(N_int);
        const double t_lo = tgrid[lo];
        const double t_hi = tgrid[lo + 1];
        const double frac = (t_hi > t_lo) ? ((treq - t_lo) / (t_hi - t_lo)) : 0.0;
        s = s_lo + frac * (s_hi - s_lo);

        // 5 Newton iterations with 6-point Gauss-Legendre sub-cell integration
        const int newton_iters = std::max(1, config_.sample_newton_iterations);
        for (int it = 0; it < newton_iters; ++it) {
          const double ds = s - s_lo;
          double t_cur = t_lo;
          if (ds > 0.0) {
            double integ = 0.0;
            for (int q = 0; q < 6; ++q) {
              float n0[4], n1[4], n2[4];
              const int f = eval_clamped_cubic_basis(s_lo + ds * kGlNodes01[q], n0, n1, n2);
              double xq = 0.0;
              for (int k = 0; k < 4; ++k) xq += n0[k] * tc[f + k];
              integ += kGlWeights01[q] / std::sqrt(std::max(xq, 1.0e-20));
            }
            t_cur += integ * ds;
          }
          float n0[4], n1[4], n2[4];
          const int f = eval_clamped_cubic_basis(s, n0, n1, n2);
          double xs = 0.0;
          for (int k = 0; k < 4; ++k) xs += n0[k] * tc[f + k];
          const double dt_ds = 1.0 / std::sqrt(std::max(xs, 1.0e-20));
          s = std::min(std::max(s - (t_cur - treq) / dt_ds, s_lo), s_hi);
        }
      }

      const double prog = (s * spans_ + start_offset - 1.0) / static_cast<double>(K + 2);
      sample_progress_[b * S + i] = static_cast<float>(std::min(std::max(prog, 0.0), 1.0));

      float n0[4], n1[4], n2[4];
      const int f = eval_clamped_cubic_basis(s, n0, n1, n2);
      double x = 0.0, xp = 0.0, xpp = 0.0;
      for (int k = 0; k < 4; ++k) {
        x += n0[k] * tc[f + k];
        xp += n1[k] * tc[f + k];
        xpp += n2[k] * tc[f + k];
      }
      const double sx = std::sqrt(std::max(x, 0.0));
      for (std::int32_t j = 0; j < D; ++j) {
        float q = 0.0f, qp = 0.0f, qpp = 0.0f, qppp = 0.0f;
        eval_spatial_path_1d(sc, D, j, spans_, start_offset, s, q, qp, qpp, qppp);
        sample_pos_[dst + j] = q;
        if (out_of_range) {
          sample_vel_[dst + j] = 0.0f;
          sample_acc_[dst + j] = 0.0f;
          sample_jerk_[dst + j] = 0.0f;
        } else {
          sample_vel_[dst + j] = static_cast<float>(qp * sx);
          sample_acc_[dst + j] = static_cast<float>(qpp * x + 0.5 * qp * xp);
          sample_jerk_[dst + j] = static_cast<float>(sx * (qppp * x + 1.5 * qpp * xp + 0.5 * qp * xpp));
        }
      }
    }
  }

  TrajectoryTimeOptSamples out;
  out.position = sample_pos_.data();
  out.velocity = sample_vel_.data();
  out.acceleration = sample_acc_.data();
  out.jerk = sample_jerk_.data();
  out.progress = sample_progress_.data();
  return out;
}

}  // namespace vkrobo
