// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/extended_optimizers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>

#include "vkrobo/compute_backend.h"
#include "vkrobo/halton_utils.h"

namespace vkrobo {
namespace {

inline void clamp_action(
    std::vector<float>& a,
    std::int32_t action_dim,
    const std::vector<float>& lo,
    const std::vector<float>& hi) noexcept {
  if (lo.size() != static_cast<std::size_t>(action_dim) ||
      hi.size() != static_cast<std::size_t>(action_dim)) {
    return;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    const std::size_t d = i % static_cast<std::size_t>(action_dim);
    a[i] = std::clamp(a[i], lo[d], hi[d]);
  }
}

// Cholesky solve for symmetric positive definite A (n x n) * x = b
bool cholesky_solve(const std::vector<double>& A, const std::vector<double>& b, int n, std::vector<double>& x) {
  std::vector<double> L(static_cast<std::size_t>(n * n), 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[static_cast<std::size_t>(i * n + j)];
      for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 1.0e-12) || !std::isfinite(s)) return false;
        L[i * n + j] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  std::vector<double> y(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
    y[i] = s / L[i * n + i];
  }
  x.assign(static_cast<std::size_t>(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

// Householder QR least-squares solve for m x n (m >= n) matrix M * x = rhs
bool qr_solve(std::vector<double> M, std::vector<double> rhs, int m, int n, std::vector<double>& x) {
  for (int k = 0; k < n; ++k) {
    double norm2 = 0.0;
    for (int i = k; i < m; ++i) norm2 += M[i * n + k] * M[i * n + k];
    const double norm = std::sqrt(norm2);
    if (!(norm > 1.0e-12)) return false;
    const double alpha = (M[k * n + k] >= 0.0) ? -norm : norm;
    std::vector<double> v(static_cast<std::size_t>(m - k), 0.0);
    v[0] = M[k * n + k] - alpha;
    for (int i = k + 1; i < m; ++i) v[i - k] = M[i * n + k];
    double v2 = 0.0;
    for (double val : v) v2 += val * val;
    if (!(v2 > 1.0e-18)) continue;
    const double beta = 2.0 / v2;
    for (int j = k; j < n; ++j) {
      double dot_vj = 0.0;
      for (int i = k; i < m; ++i) dot_vj += v[i - k] * M[i * n + j];
      for (int i = k; i < m; ++i) M[i * n + j] -= beta * dot_vj * v[i - k];
    }
    double dot_vr = 0.0;
    for (int i = k; i < m; ++i) dot_vr += v[i - k] * rhs[i];
    for (int i = k; i < m; ++i) rhs[i] -= beta * dot_vr * v[i - k];
  }
  x.assign(static_cast<std::size_t>(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = rhs[i];
    for (int j = i + 1; j < n; ++j) s -= M[i * n + j] * x[j];
    if (std::fabs(M[i * n + i]) <= 1.0e-12) return false;
    x[i] = s / M[i * n + i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

// Jacobi eigendecomposition of symmetric A (n x n) -> damped SVD pseudoinverse solve (A + lambda*I) x = b
bool svd_damped_solve(const std::vector<double>& JtJ, const std::vector<double>& neg_Jtr, int n, double lambda, std::vector<double>& x) {
  std::vector<double> A = JtJ;
  std::vector<double> V(static_cast<std::size_t>(n * n), 0.0);
  for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;

  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = A[p * n + q];
        off += apq * apq;
        if (std::fabs(apq) <= 1.0e-12) continue;
        const double tau = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          const double akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = A[p * n + k] = c * akp - s * akq;
          A[k * n + q] = A[q * n + k] = s * akp + c * akq;
        }
        const double app = A[p * n + p], aqq = A[q * n + q];
        A[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[p * n + q] = A[q * n + p] = 0.0;
        for (int k = 0; k < n; ++k) {
          const double vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
    if (off < 1.0e-18) break;
  }

  x.assign(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    const double eig = std::max(A[i * n + i], 0.0);
    double vtb = 0.0;
    for (int k = 0; k < n; ++k) vtb += V[k * n + i] * neg_Jtr[k];
    const double coeff = vtb / (eig + lambda);
    for (int k = 0; k < n; ++k) x[k] += V[k * n + i] * coeff;
  }
  for (double v : x) if (!std::isfinite(v)) return false;
  return true;
}

}  // namespace

// --- 1. StompParticleProcessor ---
StompParticleProcessor::StompParticleProcessor(std::int32_t horizon, std::int32_t action_dim, double regularization)
    : horizon_(std::max(1, horizon)), action_dim_(std::max(1, action_dim)) {
  const int H = horizon_;
  const double reg = (std::isfinite(regularization) && regularization > 0.0) ? regularization : 1.0e-4;
  // 3-point finite difference stencil A -> R = A^T A + reg*I -> M = R^{-1} -> scale_tril = chol(M)
  std::vector<double> R(static_cast<std::size_t>(H * H), 0.0);
  for (int i = 0; i < H; ++i) {
    R[i * H + i] += reg;
    auto add_stencil = [&](int c0, double v0, int c1, double v1, int c2, double v2) {
      const int cols[3] = {c0, c1, c2};
      const double vals[3] = {v0, v1, v2};
      for (int a = 0; a < 3; ++a) {
        if (cols[a] < 0 || cols[a] >= H) continue;
        for (int b = 0; b < 3; ++b) {
          if (cols[b] < 0 || cols[b] >= H) continue;
          R[cols[a] * H + cols[b]] += vals[a] * vals[b];
        }
      }
    };
    add_stencil(i - 1, 1.0, i, -2.0, i + 1, 1.0);
  }

  // Invert R via Cholesky column solves -> M = R^{-1}
  std::vector<double> M(static_cast<std::size_t>(H * H), 0.0);
  for (int col = 0; col < H; ++col) {
    std::vector<double> e(static_cast<std::size_t>(H), 0.0), sol;
    e[col] = 1.0;
    if (cholesky_solve(R, e, H, sol)) {
      for (int r = 0; r < H; ++r) M[r * H + col] = sol[r];
    } else {
      M[col * H + col] = 1.0;
    }
  }
  for (int r = 0; r < H; ++r) {
    for (int c = r + 1; c < H; ++c) {
      const double avg = 0.5 * (M[r * H + c] + M[c * H + r]);
      M[r * H + c] = M[c * H + r] = avg;
    }
    M[r * H + r] += 1.0e-6;
  }

  // Cholesky factor of M
  scale_tril_.assign(static_cast<std::size_t>(H * H), 0.0f);
  std::vector<double> L(static_cast<std::size_t>(H * H), 0.0);
  for (int i = 0; i < H; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = M[i * H + j];
      for (int k = 0; k < j; ++k) s -= L[i * H + k] * L[j * H + k];
      L[i * H + j] = (i == j) ? std::sqrt(std::max(s, 1.0e-12)) : (s / L[j * H + j]);
      scale_tril_[i * H + j] = static_cast<float>(L[i * H + j]);
    }
  }
}

bool StompParticleProcessor::process_samples(
    std::vector<float>& samples,
    std::int32_t batch_size,
    std::string& error_out) const {
  const std::size_t expected = static_cast<std::size_t>(batch_size) * horizon_ * action_dim_;
  if (batch_size <= 0 || samples.size() != expected) {
    error_out = "StompParticleProcessor::process_samples: size mismatch";
    return false;
  }
  std::vector<float> out(expected, 0.0f);
  float max_abs = 0.0f;
  for (int b = 0; b < batch_size; ++b) {
    const std::size_t base = static_cast<std::size_t>(b) * horizon_ * action_dim_;
    for (int h = 0; h < horizon_; ++h) {
      for (int d = 0; d < action_dim_; ++d) {
        float acc = 0.0f;
        for (int k = 0; k <= h; ++k) {
          acc += scale_tril_[h * horizon_ + k] * samples[base + k * action_dim_ + d];
        }
        out[base + h * action_dim_ + d] = acc;
        max_abs = std::max(max_abs, std::fabs(acc));
      }
    }
  }
  if (max_abs > 1.0e-8f) {
    const float inv = 1.0f / max_abs;
    for (float& v : out) v *= inv;
  }
  // Matches processor_stomp.py:99-100: zero first timestep and last 2 timesteps
  for (int b = 0; b < batch_size; ++b) {
    const std::size_t base = static_cast<std::size_t>(b) * horizon_ * action_dim_;
    if (horizon_ >= 1) {
      for (int d = 0; d < action_dim_; ++d) out[base + d] = 0.0f;
    }
    if (horizon_ >= 3) {
      for (int h = horizon_ - 2; h < horizon_; ++h) {
        for (int d = 0; d < action_dim_; ++d) out[base + h * action_dim_ + d] = 0.0f;
      }
    }
  }
  samples = std::move(out);
  return true;
}

// --- 2. MppiOptimizer ---
MppiOptimizer::MppiOptimizer(MppiConfig config) : cfg_(std::move(config)) {
  if (!std::isfinite(cfg_.min_cov) || !std::isfinite(cfg_.max_cov) || !std::isfinite(cfg_.init_cov) ||
      cfg_.min_cov <= 0.0f || cfg_.min_cov > cfg_.max_cov) {
    cfg_.min_cov = std::max(1.0e-4f, std::isfinite(cfg_.min_cov) ? cfg_.min_cov : 1.0e-4f);
    cfg_.max_cov = std::max(cfg_.min_cov, std::isfinite(cfg_.max_cov) ? cfg_.max_cov : 1.0f);
    cfg_.init_cov = std::isfinite(cfg_.init_cov) ? cfg_.init_cov : cfg_.min_cov;
  }
  const std::size_t sz = static_cast<std::size_t>(std::max(1, cfg_.horizon) * std::max(1, cfg_.action_dim));
  mean_.assign(sz, 0.0f);
  cov_.assign(sz, std::clamp(cfg_.init_cov, cfg_.min_cov, cfg_.max_cov));
  if (cfg_.use_stomp && cfg_.horizon >= 3) {
    stomp_ = std::make_unique<StompParticleProcessor>(cfg_.horizon, cfg_.action_dim);
  }
}

void MppiOptimizer::reset(const std::vector<float>& init_mean) {
  const std::size_t sz = static_cast<std::size_t>(cfg_.horizon * cfg_.action_dim);
  mean_ = (init_mean.size() == sz) ? init_mean : std::vector<float>(sz, 0.0f);
  cov_.assign(sz, std::clamp(cfg_.init_cov, cfg_.min_cov, cfg_.max_cov));
}

void MppiOptimizer::shift(std::int32_t shift_steps) {
  if (shift_steps <= 0 || cfg_.horizon <= 1) return;
  const int H = cfg_.horizon, D = cfg_.action_dim;
  const int s = std::min(shift_steps, H - 1);
  for (int h = 0; h < H - s; ++h) {
    for (int d = 0; d < D; ++d) {
      mean_[h * D + d] = mean_[(h + s) * D + d];
      cov_[h * D + d] = cov_[(h + s) * D + d];
    }
  }
  for (int h = H - s; h < H; ++h) {
    for (int d = 0; d < D; ++d) {
      mean_[h * D + d] = mean_[(H - s - 1) * D + d];
      cov_[h * D + d] = std::clamp(cfg_.init_cov, cfg_.min_cov, cfg_.max_cov);
    }
  }
}

OptimizerResult MppiOptimizer::optimize(const std::vector<float>& seed_action, const ParticleCostFn& cost_fn) {
  OptimizerResult res;
  const std::size_t hd = static_cast<std::size_t>(cfg_.horizon * cfg_.action_dim);
  if (seed_action.size() != hd || cfg_.num_particles <= 0) {
    res.error = "MppiOptimizer::optimize: invalid seed_action or num_particles";
    return res;
  }
  mean_ = seed_action;
  clamp_action(mean_, cfg_.action_dim, cfg_.action_min, cfg_.action_max);
  std::mt19937 rng(cfg_.seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  const int P = cfg_.num_particles;
  std::vector<float> noise(static_cast<std::size_t>(P) * hd);
  std::vector<float> actions(static_cast<std::size_t>(P) * hd);
  std::vector<float> costs;
  res.best_cost = std::numeric_limits<float>::infinity();
  res.best_action = mean_;

  for (int iter = 0; iter < cfg_.num_iters; ++iter) {
    res.iterations = iter + 1;
    for (float& v : noise) v = norm(rng);
    // Keep particle 0 as noiseless current mean (elitism)
    for (std::size_t j = 0; j < hd; ++j) noise[j] = 0.0f;
    if (stomp_) {
      std::string err;
      if (!stomp_->process_samples(noise, P, err)) { res.error = err; return res; }
      for (std::size_t j = 0; j < hd; ++j) noise[j] = 0.0f;
    }
    for (int p = 0; p < P; ++p) {
      const std::size_t base = static_cast<std::size_t>(p) * hd;
      for (std::size_t j = 0; j < hd; ++j) {
        actions[base + j] = mean_[j] + std::sqrt(cov_[j]) * noise[base + j];
      }
    }
    clamp_action(actions, cfg_.action_dim, cfg_.action_min, cfg_.action_max);

    if (!cost_fn(actions, P, costs, res.error) || costs.size() != static_cast<std::size_t>(P)) {
      if (res.error.empty()) res.error = "MppiOptimizer: cost_fn failed";
      return res;
    }

    float min_c = std::numeric_limits<float>::infinity();
    int best_p = 0;
    for (int p = 0; p < P; ++p) {
      if (costs[p] < min_c) { min_c = costs[p]; best_p = p; }
    }
    if (min_c < res.best_cost) {
      res.best_cost = min_c;
      res.best_action.assign(actions.begin() + best_p * hd, actions.begin() + (best_p + 1) * hd);
    }

    // Softmax importance weights
    const float inv_beta = 1.0f / std::max(cfg_.beta, 1.0e-6f);
    std::vector<double> w(static_cast<std::size_t>(P), 0.0);
    double w_sum = 0.0;
    for (int p = 0; p < P; ++p) {
      const double e = std::exp(-static_cast<double>(costs[p] - min_c) * static_cast<double>(inv_beta));
      w[p] = e;
      w_sum += e;
    }
    const double inv_w = (w_sum > 1.0e-18) ? (1.0 / w_sum) : (1.0 / static_cast<double>(P));
    for (double& wi : w) wi *= inv_w;

    std::vector<float> new_mean(hd, 0.0f);
    for (int p = 0; p < P; ++p) {
      const std::size_t base = static_cast<std::size_t>(p) * hd;
      const float wp = static_cast<float>(w[p]);
      for (std::size_t j = 0; j < hd; ++j) new_mean[j] += wp * actions[base + j];
    }
    for (std::size_t j = 0; j < hd; ++j) {
      mean_[j] = (1.0f - cfg_.step_size_mean) * mean_[j] + cfg_.step_size_mean * new_mean[j];
    }
    clamp_action(mean_, cfg_.action_dim, cfg_.action_min, cfg_.action_max);

    if (cfg_.update_cov) {
      for (std::size_t j = 0; j < hd; ++j) {
        double var = 0.0;
        for (int p = 0; p < P; ++p) {
          const double diff = static_cast<double>(actions[p * hd + j] - mean_[j]);
          var += w[p] * diff * diff;
        }
        cov_[j] = std::clamp(
            (1.0f - cfg_.step_size_cov) * cov_[j] + cfg_.step_size_cov * static_cast<float>(var),
            cfg_.min_cov, cfg_.max_cov);
      }
    }
  }
  res.success = true;
  return res;
}

// --- 3. EvolutionStrategiesOptimizer ---
EvolutionStrategiesOptimizer::EvolutionStrategiesOptimizer(EvolutionStrategiesConfig config)
    : cfg_(std::move(config)) {
  const std::size_t sz = static_cast<std::size_t>(std::max(1, cfg_.horizon) * std::max(1, cfg_.action_dim));
  mean_.assign(sz, 0.0f);
  cov_.assign(sz, std::clamp(cfg_.init_cov, cfg_.min_cov, cfg_.max_cov));
  if (cfg_.use_stomp && cfg_.horizon >= 3) {
    stomp_ = std::make_unique<StompParticleProcessor>(cfg_.horizon, cfg_.action_dim);
  }
}

void EvolutionStrategiesOptimizer::reset(const std::vector<float>& init_mean) {
  const std::size_t sz = static_cast<std::size_t>(cfg_.horizon * cfg_.action_dim);
  mean_ = (init_mean.size() == sz) ? init_mean : std::vector<float>(sz, 0.0f);
  cov_.assign(sz, std::clamp(cfg_.init_cov, cfg_.min_cov, cfg_.max_cov));
}

void EvolutionStrategiesOptimizer::shift(std::int32_t shift_steps) {
  if (shift_steps <= 0 || cfg_.horizon <= 1) return;
  const int H = cfg_.horizon, D = cfg_.action_dim;
  const int s = std::min(shift_steps, H - 1);
  for (int h = 0; h < H - s; ++h)
    for (int d = 0; d < D; ++d) mean_[h * D + d] = mean_[(h + s) * D + d];
  for (int h = H - s; h < H; ++h)
    for (int d = 0; d < D; ++d) mean_[h * D + d] = mean_[(H - s - 1) * D + d];
}

OptimizerResult EvolutionStrategiesOptimizer::optimize(
    const std::vector<float>& seed_action,
    const ParticleCostFn& cost_fn) {
  OptimizerResult res;
  const std::size_t hd = static_cast<std::size_t>(cfg_.horizon * cfg_.action_dim);
  if (seed_action.size() != hd || cfg_.num_particles <= 0) {
    res.error = "EvolutionStrategiesOptimizer::optimize: invalid seed_action";
    return res;
  }
  mean_ = seed_action;
  clamp_action(mean_, cfg_.action_dim, cfg_.action_min, cfg_.action_max);
  std::mt19937 rng(cfg_.seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  const int P = cfg_.num_particles;
  std::vector<float> noise(static_cast<std::size_t>(P) * hd);
  std::vector<float> actions(static_cast<std::size_t>(P) * hd);
  std::vector<float> costs;
  res.best_cost = std::numeric_limits<float>::infinity();
  res.best_action = mean_;

  for (int iter = 0; iter < cfg_.num_iters; ++iter) {
    res.iterations = iter + 1;
    for (float& v : noise) v = norm(rng);
    for (std::size_t j = 0; j < hd; ++j) noise[j] = 0.0f;
    if (stomp_) {
      std::string err;
      if (!stomp_->process_samples(noise, P, err)) { res.error = err; return res; }
      for (std::size_t j = 0; j < hd; ++j) noise[j] = 0.0f;
    }
    for (int p = 0; p < P; ++p) {
      const std::size_t base = static_cast<std::size_t>(p) * hd;
      for (std::size_t j = 0; j < hd; ++j) {
        actions[base + j] = mean_[j] + std::sqrt(cov_[j]) * noise[base + j];
      }
    }
    clamp_action(actions, cfg_.action_dim, cfg_.action_min, cfg_.action_max);

    if (!cost_fn(actions, P, costs, res.error) || costs.size() != static_cast<std::size_t>(P)) {
      if (res.error.empty()) res.error = "EvolutionStrategiesOptimizer: cost_fn failed";
      return res;
    }

    double sum_c = 0.0;
    int best_p = 0;
    for (int p = 0; p < P; ++p) {
      sum_c += costs[p];
      if (costs[p] < costs[best_p]) best_p = p;
    }
    if (costs[best_p] < res.best_cost) {
      res.best_cost = costs[best_p];
      res.best_action.assign(actions.begin() + best_p * hd, actions.begin() + (best_p + 1) * hd);
    }

    // Z-score utility weights (evolution_strategies.py:131-156)
    const double mean_c = sum_c / static_cast<double>(P);
    double var_c = 0.0;
    for (int p = 0; p < P; ++p) {
      const double d = costs[p] - mean_c;
      var_c += d * d;
    }
    const double std_c = std::sqrt(var_c / static_cast<double>(P)) + 1.0e-8;
    std::vector<double> w(static_cast<std::size_t>(P));
    for (int p = 0; p < P; ++p) w[p] = -(costs[p] - mean_c) / std_c;

    const double inv_p = static_cast<double>(cfg_.learning_rate) / static_cast<double>(P);
    for (std::size_t j = 0; j < hd; ++j) {
      double g = 0.0;
      for (int p = 0; p < P; ++p) g += w[p] * static_cast<double>(actions[p * hd + j] - mean_[j]);
      const float cand_m = mean_[j] + static_cast<float>(inv_p * g);
      mean_[j] = (1.0f - cfg_.step_size_mean) * mean_[j] + cfg_.step_size_mean * cand_m;
    }
    clamp_action(mean_, cfg_.action_dim, cfg_.action_min, cfg_.action_max);

    if (cfg_.update_cov) {
      for (std::size_t j = 0; j < hd; ++j) {
        double pos_w = 0.0, var = 0.0;
        for (int p = 0; p < P; ++p) {
          if (w[p] > 0.0) {
            const double diff = static_cast<double>(actions[p * hd + j] - mean_[j]);
            var += w[p] * diff * diff;
            pos_w += w[p];
          }
        }
        if (pos_w > 1.0e-8) {
          cov_[j] = std::clamp(
              (1.0f - cfg_.step_size_cov) * cov_[j] + cfg_.step_size_cov * static_cast<float>(var / pos_w),
              cfg_.min_cov, cfg_.max_cov);
        }
      }
    }
  }
  res.success = true;
  return res;
}

// --- 4. ConjugateGradientOptimizer ---
ConjugateGradientOptimizer::ConjugateGradientOptimizer(ConjugateGradientConfig config)
    : cfg_(std::move(config)) {}

OptimizerResult ConjugateGradientOptimizer::optimize(
    const std::vector<float>& seed_action,
    const ValueGradFn& fn) {
  OptimizerResult res;
  const std::size_t n = seed_action.size();
  if (n == 0u) { res.error = "CG: empty seed_action"; return res; }
  std::vector<float> x = seed_action;
  clamp_action(x, static_cast<std::int32_t>(n), cfg_.action_min, cfg_.action_max);

  float cost = 0.0f;
  std::vector<float> grad(n, 0.0f);
  if (!fn(x, cost, grad, res.error)) return res;

  res.best_action = x;
  res.best_cost = cost;
  std::vector<float> prev_grad = grad;
  std::vector<float> prev_step(n, 0.0f);
  std::vector<float> step(n, 0.0f);

  for (int iter = 0; iter < cfg_.num_iters; ++iter) {
    res.iterations = iter + 1;
    double g2 = 0.0;
    for (float g : grad) g2 += static_cast<double>(g) * static_cast<double>(g);
    if (std::sqrt(g2) <= static_cast<double>(cfg_.grad_tol)) break;

    float beta = 0.0f;
    if (iter > 0) {
      double pg2 = 0.0, g_dg = 0.0, ps_dg = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double dg = static_cast<double>(grad[i] - prev_grad[i]);
        pg2 += static_cast<double>(prev_grad[i]) * static_cast<double>(prev_grad[i]);
        g_dg += static_cast<double>(grad[i]) * dg;
        ps_dg += -static_cast<double>(prev_step[i]) * dg;
      }
      double raw = 0.0;
      if (cfg_.method == CgBetaMethod::kFletcherReeves) raw = (pg2 > 1.0e-18) ? (g2 / pg2) : 0.0;
      else if (cfg_.method == CgBetaMethod::kPolakRibiere) raw = (pg2 > 1.0e-18) ? (g_dg / pg2) : 0.0;
      else raw = (std::fabs(ps_dg) > 1.0e-18) ? (g2 / ps_dg) : 0.0;
      if (!std::isfinite(raw)) raw = 0.0;
      beta = static_cast<float>(std::clamp(raw, 0.0, static_cast<double>(cfg_.max_beta)));
    }

    double slope = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      step[i] = -grad[i] + beta * prev_step[i];
      slope += static_cast<double>(grad[i]) * static_cast<double>(step[i]);
    }
    if (slope >= 0.0) {
      slope = -g2;
      for (std::size_t i = 0; i < n; ++i) step[i] = -grad[i];
    }

    // Armijo backtracking line search
    float alpha = cfg_.initial_step;
    bool accepted = false;
    std::vector<float> x_cand(n), g_cand(n);
    float c_cand = cost;
    for (int ls = 0; ls < cfg_.max_line_search; ++ls) {
      for (std::size_t i = 0; i < n; ++i) x_cand[i] = x[i] + alpha * step[i];
      clamp_action(x_cand, static_cast<std::int32_t>(n), cfg_.action_min, cfg_.action_max);
      if (!fn(x_cand, c_cand, g_cand, res.error)) return res;
      if (c_cand <= cost + cfg_.armijo_c1 * alpha * static_cast<float>(slope)) {
        accepted = true;
        break;
      }
      alpha *= cfg_.backtrack_rho;
    }
    if (!accepted) break;

    prev_grad = grad;
    prev_step = step;
    x = std::move(x_cand);
    grad = std::move(g_cand);
    cost = c_cand;
    if (cost < res.best_cost) {
      res.best_cost = cost;
      res.best_action = x;
    }
  }
  res.success = true;
  return res;
}

// --- 5. GradientDescentOptimizer ---
GradientDescentOptimizer::GradientDescentOptimizer(GradientDescentConfig config)
    : cfg_(std::move(config)) {}

OptimizerResult GradientDescentOptimizer::optimize(
    const std::vector<float>& seed_action,
    const ValueGradFn& fn) {
  OptimizerResult res;
  const std::size_t n = seed_action.size();
  if (n == 0u) { res.error = "GD: empty seed_action"; return res; }
  std::vector<float> x = seed_action;
  clamp_action(x, static_cast<std::int32_t>(n), cfg_.action_min, cfg_.action_max);
  std::vector<float> vel(n, 0.0f);

  float cost = 0.0f;
  std::vector<float> grad(n, 0.0f);
  if (!fn(x, cost, grad, res.error)) return res;
  res.best_action = x;
  res.best_cost = cost;

  for (int iter = 0; iter < cfg_.num_iters; ++iter) {
    res.iterations = iter + 1;
    double g2 = 0.0;
    for (float g : grad) g2 += static_cast<double>(g) * static_cast<double>(g);
    if (std::sqrt(g2) <= static_cast<double>(cfg_.grad_tol)) break;

    std::vector<float> x_cand(n), g_cand(n);
    float c_cand = cost;
    if (cfg_.use_line_search) {
      float alpha = cfg_.learning_rate;
      bool accepted = false;
      for (int ls = 0; ls < cfg_.max_line_search; ++ls) {
        for (std::size_t i = 0; i < n; ++i) x_cand[i] = x[i] - alpha * grad[i];
        clamp_action(x_cand, static_cast<std::int32_t>(n), cfg_.action_min, cfg_.action_max);
        if (!fn(x_cand, c_cand, g_cand, res.error)) return res;
        if (c_cand <= cost - cfg_.armijo_c1 * alpha * static_cast<float>(g2)) {
          accepted = true;
          break;
        }
        alpha *= cfg_.backtrack_rho;
      }
      if (!accepted) break;
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        vel[i] = cfg_.momentum * vel[i] - cfg_.learning_rate * grad[i];
        x_cand[i] = x[i] + vel[i];
      }
      clamp_action(x_cand, static_cast<std::int32_t>(n), cfg_.action_min, cfg_.action_max);
      if (!fn(x_cand, c_cand, g_cand, res.error)) return res;
    }
    x = std::move(x_cand);
    grad = std::move(g_cand);
    cost = c_cand;
    if (cost < res.best_cost) {
      res.best_cost = cost;
      res.best_action = x;
    }
  }
  res.success = true;
  return res;
}

// --- 6. MultiStageOptimizer ---
void MultiStageOptimizer::add_stage(StageSolveFn stage) {
  stages_.push_back(std::move(stage));
}

OptimizerResult MultiStageOptimizer::optimize(const std::vector<float>& seed_action) const {
  OptimizerResult cur;
  cur.best_action = seed_action;
  cur.success = true;
  for (const auto& stage : stages_) {
    cur = stage(cur.best_action);
    if (!cur.success) return cur;
  }
  return cur;
}

// --- 7. SeedIKSolver (Cholesky / QR / SVD LM Jacobian IK) ---
SeedIKSolver::SeedIKSolver(const RobotArtifact& artifact, ComputeBackend& backend, SeedIKConfig config)
    : artifact_(artifact), backend_(backend), cfg_(config) {}

SeedIKResult SeedIKSolver::solve(
    const std::array<float, 3>& goal_pos,
    const std::array<float, 4>& goal_quat_wxyz,
    const std::vector<float>* initial_seeds) {
  SeedIKResult res;
  const int D = artifact_.num_dof;
  const int S = std::max(1, cfg_.num_seeds);
  if (D <= 0 || artifact_.joint_position_bounds.size() != static_cast<std::size_t>(D * 2)) {
    res.error = "SeedIKSolver: invalid artifact bounds";
    return res;
  }

  // Normalize goal quaternion
  std::array<float, 4> gq = goal_quat_wxyz;
  const float gn = std::sqrt(gq[0] * gq[0] + gq[1] * gq[1] + gq[2] * gq[2] + gq[3] * gq[3]);
  if (gn > 1.0e-12f) for (float& v : gq) v /= gn;
  else gq = {1.0f, 0.0f, 0.0f, 0.0f};

  std::vector<float> q_batch(static_cast<std::size_t>(S * D), 0.0f);
  const std::vector<int> primes = generate_primes(D);
  if (initial_seeds != nullptr && initial_seeds->size() == q_batch.size()) {
    q_batch = *initial_seeds;
  } else {
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < D; ++d) {
        const float lo = artifact_.joint_position_bounds[d];
        const float hi = artifact_.joint_position_bounds[D + d];
        if (s == 0 && d < static_cast<int>(artifact_.default_joint_position.size())) {
          q_batch[s * D + d] = std::clamp(artifact_.default_joint_position[d], lo, hi);
        } else {
          const float h = halton_radical_inverse(s + 1 + static_cast<int>(cfg_.seed), primes[static_cast<std::size_t>(d)]);
          q_batch[s * D + d] = lo + h * (hi - lo);
        }
      }
    }
  }

  std::vector<float> lambdas(static_cast<std::size_t>(S), cfg_.lambda_initial);
  const int n_res = 6 + (cfg_.joint_limit_weight > 0.0f ? D : 0);

  auto eval_res_and_jac = [&](const KinematicsOutput& ko, int s, const float* q_ptr,
                              std::vector<double>& r_vec, std::vector<double>& J_mat,
                              float& pos_e, float& ori_e) {
    r_vec.assign(static_cast<std::size_t>(n_res), 0.0);
    J_mat.assign(static_cast<std::size_t>(n_res * D), 0.0);
    const int T = artifact_.num_tool_frames;
    const std::size_t p_off = static_cast<std::size_t>(s * T) * 3u;
    const std::size_t q_off = static_cast<std::size_t>(s * T) * 4u;
    const std::size_t j_off = static_cast<std::size_t>(s * T) * 6u * static_cast<std::size_t>(D);

    const float dx = ko.tool_positions[p_off + 0] - goal_pos[0];
    const float dy = ko.tool_positions[p_off + 1] - goal_pos[1];
    const float dz = ko.tool_positions[p_off + 2] - goal_pos[2];
    pos_e = std::sqrt(dx * dx + dy * dy + dz * dz);

    // Orientation residual: 2 * vec(q_cur * conj(q_goal)) with shortest-arc sign
    const float cw = ko.tool_quaternions_wxyz[q_off + 0];
    const float cx = ko.tool_quaternions_wxyz[q_off + 1];
    const float cy = ko.tool_quaternions_wxyz[q_off + 2];
    const float cz = ko.tool_quaternions_wxyz[q_off + 3];
    const float dot_q = cw * gq[0] + cx * gq[1] + cy * gq[2] + cz * gq[3];
    const float sgn = (dot_q < 0.0f) ? -1.0f : 1.0f;
    const float gw = sgn * gq[0], gx = sgn * gq[1], gy = sgn * gq[2], gz = sgn * gq[3];
    // q_err = q_cur * conj(q_goal)
    const float ex = -cw * gx + cx * gw - cy * gz + cz * gy;
    const float ey = -cw * gy + cx * gz + cy * gw - cz * gx;
    const float ez = -cw * gz - cx * gy + cy * gx + cz * gw;
    const float ew = std::clamp(std::fabs(dot_q), 0.0f, 1.0f);
    ori_e = 2.0f * std::acos(ew);

    // Geometric Jacobian in vkrobo has rows [0..2]=linear, [3..5]=angular (verify against kinematics_forward)
    const double pw = static_cast<double>(cfg_.pos_weight);
    const double ow = static_cast<double>(cfg_.ori_weight);
    r_vec[0] = pw * dx; r_vec[1] = pw * dy; r_vec[2] = pw * dz;
    r_vec[3] = ow * (2.0 * ex); r_vec[4] = ow * (2.0 * ey); r_vec[5] = ow * (2.0 * ez);
    for (int d = 0; d < D; ++d) {
      J_mat[0 * D + d] = pw * ko.tool_jacobians[j_off + 0 * D + d];
      J_mat[1 * D + d] = pw * ko.tool_jacobians[j_off + 1 * D + d];
      J_mat[2 * D + d] = pw * ko.tool_jacobians[j_off + 2 * D + d];
      J_mat[3 * D + d] = ow * ko.tool_jacobians[j_off + 3 * D + d];
      J_mat[4 * D + d] = ow * ko.tool_jacobians[j_off + 4 * D + d];
      J_mat[5 * D + d] = ow * ko.tool_jacobians[j_off + 5 * D + d];
    }
    if (cfg_.joint_limit_weight > 0.0f) {
      const double jw = static_cast<double>(cfg_.joint_limit_weight);
      for (int d = 0; d < D; ++d) {
        const float lo = artifact_.joint_position_bounds[d];
        const float hi = artifact_.joint_position_bounds[D + d];
        if (q_ptr[d] < lo) {
          r_vec[6 + d] = jw * (q_ptr[d] - lo);
          J_mat[(6 + d) * D + d] = jw;
        } else if (q_ptr[d] > hi) {
          r_vec[6 + d] = jw * (q_ptr[d] - hi);
          J_mat[(6 + d) * D + d] = jw;
        }
      }
    }
  };

  KinematicsOutput ko_cur, ko_cand;
  if (!backend_.compute_kinematics(q_batch, S, ko_cur, res.error)) return res;

  std::vector<float> q_cand(q_batch.size());
  std::vector<double> r_vec, J_mat, JtJ(static_cast<std::size_t>(D * D)), neg_Jtr(static_cast<std::size_t>(D)), dq;

  for (int iter = 0; iter < cfg_.max_iterations; ++iter) {
    std::vector<double> cur_cost(static_cast<std::size_t>(S), 0.0);
    std::vector<double> pred_red(static_cast<std::size_t>(S), 0.0);
    for (int s = 0; s < S; ++s) {
      float pe = 0.0f, oe = 0.0f;
      eval_res_and_jac(ko_cur, s, &q_batch[s * D], r_vec, J_mat, pe, oe);
      double c = 0.0;
      for (double rv : r_vec) c += 0.5 * rv * rv;
      cur_cost[s] = c;

      std::fill(JtJ.begin(), JtJ.end(), 0.0);
      std::fill(neg_Jtr.begin(), neg_Jtr.end(), 0.0);
      for (int i = 0; i < n_res; ++i) {
        for (int a = 0; a < D; ++a) {
          neg_Jtr[a] -= J_mat[i * D + a] * r_vec[i];
          for (int b = 0; b < D; ++b) JtJ[a * D + b] += J_mat[i * D + a] * J_mat[i * D + b];
        }
      }

      const double lam = static_cast<double>(lambdas[s]);
      bool solved = false;
      if (cfg_.method == LmSolverMethod::kCholesky) {
        std::vector<double> A = JtJ;
        for (int d = 0; d < D; ++d) A[d * D + d] += lam;
        solved = cholesky_solve(A, neg_Jtr, D, dq);
      } else if (cfg_.method == LmSolverMethod::kQr) {
        std::vector<double> M(static_cast<std::size_t>((n_res + D) * D), 0.0);
        std::vector<double> rhs(static_cast<std::size_t>(n_res + D), 0.0);
        for (int i = 0; i < n_res; ++i) {
          rhs[i] = -r_vec[i];
          for (int d = 0; d < D; ++d) M[i * D + d] = J_mat[i * D + d];
        }
        const double sl = std::sqrt(lam);
        for (int d = 0; d < D; ++d) M[(n_res + d) * D + d] = sl;
        solved = qr_solve(std::move(M), std::move(rhs), n_res + D, D, dq);
      } else {
        solved = svd_damped_solve(JtJ, neg_Jtr, D, lam, dq);
      }

      if (!solved) {
        for (int d = 0; d < D; ++d) q_cand[s * D + d] = q_batch[s * D + d];
        pred_red[s] = 0.0;
      } else {
        double pr = 0.0;
        for (int d = 0; d < D; ++d) {
          const float lo = artifact_.joint_position_bounds[d];
          const float hi = artifact_.joint_position_bounds[D + d];
          const float max_s = cfg_.max_step_size * (hi - lo);
          const double step_d = std::clamp(dq[d], -static_cast<double>(max_s), static_cast<double>(max_s));
          pr += 0.5 * step_d * (lam * step_d + neg_Jtr[d]);
          q_cand[s * D + d] = std::clamp(q_batch[s * D + d] + static_cast<float>(step_d), lo, hi);
        }
        pred_red[s] = pr;
      }
    }

    if (!backend_.compute_kinematics(q_cand, S, ko_cand, res.error)) return res;

    for (int s = 0; s < S; ++s) {
      float pe = 0.0f, oe = 0.0f;
      eval_res_and_jac(ko_cand, s, &q_cand[s * D], r_vec, J_mat, pe, oe);
      double cand_c = 0.0;
      for (double rv : r_vec) cand_c += 0.5 * rv * rv;
      const double rho = (pred_red[s] > 1.0e-12) ? ((cur_cost[s] - cand_c) / pred_red[s]) : -1.0;
      if (cand_c < cur_cost[s] && rho >= static_cast<double>(cfg_.rho_min)) {
        for (int d = 0; d < D; ++d) q_batch[s * D + d] = q_cand[s * D + d];
        lambdas[s] = std::max(lambdas[s] / cfg_.lambda_factor, cfg_.lambda_min);
      } else {
        lambdas[s] = std::min(lambdas[s] * cfg_.lambda_factor, cfg_.lambda_max);
      }
    }
    if (!backend_.compute_kinematics(q_batch, S, ko_cur, res.error)) return res;
  }

  // Pick best seed
  int best_s = 0;
  float best_score = std::numeric_limits<float>::infinity();
  float best_pe = 0.0f, best_oe = 0.0f;
  for (int s = 0; s < S; ++s) {
    float pe = 0.0f, oe = 0.0f;
    eval_res_and_jac(ko_cur, s, &q_batch[s * D], r_vec, J_mat, pe, oe);
    const float sc = cfg_.pos_weight * pe + cfg_.ori_weight * oe;
    if (sc < best_score) {
      best_score = sc;
      best_s = s;
      best_pe = pe;
      best_oe = oe;
    }
  }
  res.seed_solutions_q = q_batch;
  res.best_q.assign(q_batch.begin() + best_s * D, q_batch.begin() + (best_s + 1) * D);
  res.best_pos_error = best_pe;
  res.best_ori_error = best_oe;
  res.success = (best_pe <= cfg_.pos_tolerance && best_oe <= cfg_.ori_tolerance);
  return res;
}

}  // namespace vkrobo
