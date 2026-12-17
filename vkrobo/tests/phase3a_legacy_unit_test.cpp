// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Logical port of all 10 upstream Phase 3-A unit tests from reference/curobo/cpp_runtime/robot/tests/:
//   1. rollout_forward_test.cpp
//   2. test_trajectory_gradient.py
//   3. trajectory_seed_fitter_kernel_test.cpp
//   4. trajectory_seed_fitter_test.cpp
//   5. timeopt_output_test.cpp
//   6. trajectory_timeopt_test.cpp & test_trajectory_timeopt.py
//   7. waypoints_test.cpp (Part 1: reference & validation)
//   8. trajopt_test.cpp
//   9. trajopt_parallelism_test.cpp
//  10. waypoints_test.cpp (Part 2: TrajOpt waypoints, outer_iterations, rejection rules)
#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/trajectory_seed_fitter.h"
#include "vkrobo/trajectory_timeopt.h"

namespace {

#define CHECK(cond, msg)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
      return false;                                                                   \
    }                                                                                 \
  } while (0)

// Section 1: rollout_forward_test.cpp
bool test_rollout_forward(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 1] rollout_forward_test (RNEA save_for_backward & payload)...\n");
  const std::int32_t D = artifact.num_dof;
  const std::int32_t L = artifact.num_links;
  std::string err;

  const std::vector<std::int32_t> state_counts = {1, 324, 972, 1024, 1025, 4096, 4097, 8192};
  const std::vector<float> payload_masses = {0.0f, 3.0f, 1.0f};
  std::vector<float> masses = artifact.link_masses_com;
  std::vector<float> inertias = artifact.link_inertias;

  std::int32_t attached_idx = -1;
  for (std::int32_t k = 0; k < L; ++k) {
    if (artifact.link_names[k] == "attached_object") attached_idx = k;
  }
  CHECK(attached_idx >= 0, "attached_object link not found");

  for (float pm : payload_masses) {
    masses[attached_idx * 4 + 3] = pm;
    CHECK(backend.update_dynamics_inertial(masses, inertias, err), err.c_str());

    for (std::int32_t states : state_counts) {
      std::vector<float> q(static_cast<std::size_t>(states) * D);
      std::vector<float> qd(static_cast<std::size_t>(states) * D);
      std::vector<float> qdd(static_cast<std::size_t>(states) * D);
      for (std::int32_t s = 0; s < states; ++s) {
        for (std::int32_t d = 0; d < D; ++d) {
          const float f = static_cast<float>((s * 7 + d * 13) % 100) * 0.01f;
          q[s * D + d] = artifact.default_joint_position[d] + (f - 0.5f) * 0.4f;
          qd[s * D + d] = (f - 0.5f) * 0.6f;
          qdd[s * D + d] = (f - 0.5f) * 1.2f;
        }
      }
      vkrobo::RneaOutput out_cached, out_nocache;
      std::vector<float> cache_buf;
      CHECK(backend.compute_rnea_forward(q, qd, qdd, states, true, &cache_buf, out_cached, err), err.c_str());
      CHECK(cache_buf.size() == static_cast<std::size_t>(states) * L * 20u, "cache size mismatch");

      // Sentinel cache must NOT be overwritten when save_for_backward=false
      std::vector<float> sentinel(64u, -12345.0f);
      CHECK(backend.compute_rnea_forward(q, qd, qdd, states, false, &sentinel, out_nocache, err), err.c_str());
      for (float sv : sentinel) {
        CHECK(sv == -12345.0f, "forward-only RNEA overwrote sentinel cache");
      }
      for (std::size_t i = 0; i < out_cached.tau.size(); ++i) {
        const float a = out_nocache.tau[i];
        const float r = out_cached.tau[i];
        CHECK(std::isfinite(a) && std::fabs(a - r) <= 1.0e-4f + 1.0e-4f * std::fabs(r),
              "RNEA cached vs non-cached mismatch");
      }
    }
  }
  // Restore original inertial
  CHECK(backend.update_dynamics_inertial(artifact.link_masses_com, artifact.link_inertias, err), err.c_str());
  return true;
}

// Section 2: test_trajectory_gradient.py
bool test_trajectory_gradient(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 2] test_trajectory_gradient (fused B-spline bwd + NaN guard + non-mutating reduce)...\n");
  const std::int32_t D = artifact.num_dof;
  const std::int32_t B = 4, K = 16, I = 4, H = (K + 4) * I + 1;
  const std::size_t sz = static_cast<std::size_t>(B) * H * D;
  std::string err;

  std::vector<float> gp(sz), gv(sz), ga(sz), gj(sz), coll(sz), ep(sz), ev(sz), ea(sz);
  for (std::size_t i = 0; i < sz; ++i) {
    gp[i] = std::sin(static_cast<float>(i) * 0.13f);
    gv[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.3f;
    ga[i] = std::sin(static_cast<float>(i) * 0.23f) * 0.1f;
    gj[i] = std::cos(static_cast<float>(i) * 0.29f) * 0.05f;
    coll[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.5f;
    ep[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.2f;
    ev[i] = std::sin(static_cast<float>(i) * 0.19f) * 0.1f;
    ea[i] = std::cos(static_cast<float>(i) * 0.31f) * 0.05f;
  }
  std::vector<float> dt = {0.09f, 0.11f, 0.13f, 0.15f};
  std::vector<std::int32_t> rev_idx = {3, 2, 1, 0};
  std::vector<std::uint32_t> alt_impl = {1u, 0u, 1u, 0u};

  // Test 2a: use_effort=false with NaN-filled effort buffers must NOT produce NaN
  std::vector<float> nan_buf(sz, std::numeric_limits<float>::quiet_NaN());
  vkrobo::BSplineBackwardParams bp{B, K, 3, I, H, false};
  vkrobo::BSplineBackwardOutput fused_noeff, explicit_noeff;
  CHECK(backend.compute_bspline_backward(gp, gv, ga, gj, coll, nan_buf, nan_buf, nan_buf, dt, rev_idx, alt_impl, bp, fused_noeff, err), err.c_str());

  std::vector<float> sum_p(sz);
  for (std::size_t i = 0; i < sz; ++i) sum_p[i] = gp[i] + coll[i];
  CHECK(backend.compute_bspline_backward(sum_p, gv, ga, gj, {}, {}, {}, {}, dt, rev_idx, alt_impl, bp, explicit_noeff, err), err.c_str());
  for (std::size_t i = 0; i < fused_noeff.grad_knots.size(); ++i) {
    CHECK(std::isfinite(fused_noeff.grad_knots[i]), "NaN leaked when use_effort=false");
    CHECK(std::fabs(fused_noeff.grad_knots[i] - explicit_noeff.grad_knots[i]) <= 1.0e-5f,
          "fused vs explicit bspline backward mismatch (no effort)");
  }

  // Test 2b: use_effort=true matches explicit sum
  bp.use_effort = true;
  vkrobo::BSplineBackwardOutput fused_eff, explicit_eff;
  CHECK(backend.compute_bspline_backward(gp, gv, ga, gj, coll, ep, ev, ea, dt, rev_idx, alt_impl, bp, fused_eff, err), err.c_str());
  std::vector<float> sp2(sz), sv2(sz), sa2(sz);
  for (std::size_t i = 0; i < sz; ++i) {
    sp2[i] = gp[i] + coll[i] + ep[i];
    sv2[i] = gv[i] + ev[i];
    sa2[i] = ga[i] + ea[i];
  }
  bp.use_effort = false;
  CHECK(backend.compute_bspline_backward(sp2, sv2, sa2, gj, {}, {}, {}, {}, dt, rev_idx, alt_impl, bp, explicit_eff, err), err.c_str());
  for (std::size_t i = 0; i < fused_eff.grad_knots.size(); ++i) {
    CHECK(std::fabs(fused_eff.grad_knots[i] - explicit_eff.grad_knots[i]) <= 1.0e-4f,
          "fused vs explicit bspline backward mismatch (with effort)");
  }

  // Test 2c: reduce_rollout_cost matches exact sum and does not mutate inputs
  std::vector<float> cspace(sz, 0.25f);
  std::vector<float> wcoll(static_cast<std::size_t>(B) * H, 0.5f);
  std::vector<float> scoll(static_cast<std::size_t>(B) * H, 0.1f);
  std::vector<float> ppos(static_cast<std::size_t>(B) * H * artifact.num_tool_frames, 0.3f);
  std::vector<float> prot(static_cast<std::size_t>(B) * H * artifact.num_tool_frames, 0.2f);
  const auto cspace_copy = cspace;
  for (bool use_pose : {false, true}) {
    std::vector<float> tot;
    CHECK(backend.compute_trajopt_cost_reduce(cspace, wcoll, scoll, ppos, prot, B, H, artifact.num_tool_frames, use_pose, tot, err), err.c_str());
    const float expected = static_cast<float>(H) * (0.25f * D + 0.5f + 0.1f + (use_pose ? 0.5f * artifact.num_tool_frames : 0.0f));
    for (std::int32_t b = 0; b < B; ++b) {
      CHECK(std::fabs(tot[b] - expected) <= 1.0e-3f, "reduce_rollout_cost value mismatch");
    }
    CHECK(cspace == cspace_copy, "reduce_rollout_cost mutated input buffer");
  }
  return true;
}

// Section 3: trajectory_seed_fitter_kernel_test.cpp (manufactured solution across K in [2..1024])
bool test_seed_fitter_kernel_manufactured() {
  std::printf("  [Section 3] trajectory_seed_fitter_kernel_test (K in [2..1024] manufactured solution)...\n");
  constexpr std::int32_t SEEDS = 2, DOF = 3, I = 4;
  const std::vector<std::int32_t> knot_counts = {2, 12, 16, 64, 128, 129, 256, 512, 1024};
  const float max_v[DOF] = {2.0f, 1.8f, 2.2f};
  const float max_a[DOF] = {8.0f, 7.0f, 9.0f};
  const float max_j[DOF] = {100.0f, 90.0f, 110.0f};
  const float reg = 1.0e-4f, trust = 0.05f, diag_scale = 2.0f, irls_eps = 1.0e-6f;

  for (std::int32_t K : knot_counts) {
    const std::int32_t Kf = K - 1;
    const std::int32_t steps = (K + 4) * I + 1;
    // Construct overlapping 4-control banded bases matching B-spline support:
    // step = (k+1)*I receives contributions from knots [k-3 .. k] so row r's support lies in [(r+1)*I, (r+4)*I].
    std::vector<float> bp(static_cast<std::size_t>(steps) * Kf, 0.0f);
    std::vector<float> bv(static_cast<std::size_t>(steps) * Kf, 0.0f);
    std::vector<float> ba(static_cast<std::size_t>(steps) * Kf, 0.0f);
    std::vector<float> bj(static_cast<std::size_t>(steps) * Kf, 0.0f);
    std::vector<float> path_normal(static_cast<std::size_t>(Kf) * Kf, 0.0f);
    for (std::int32_t k = 0; k < Kf; ++k) {
      const std::int32_t st = (k + 1) * I;
      for (int off = 0; off < 4 && (k - off) >= 0; ++off) {
        const float w = (off == 0) ? 0.6f : (off == 1 ? 0.25f : (off == 2 ? 0.1f : 0.05f));
        bp[static_cast<std::size_t>(st) * Kf + (k - off)] = w;
        bv[static_cast<std::size_t>(st) * Kf + (k - off)] = 0.5f * w;
        ba[static_cast<std::size_t>(st) * Kf + (k - off)] = 0.25f * w;
        bj[static_cast<std::size_t>(st) * Kf + (k - off)] = 0.125f * w;
      }
    }
    float trace_p = 0.0f;
    for (std::int32_t r = 0; r < Kf; ++r) {
      for (std::int32_t off = 0; off < 6 && (r - off) >= 0; ++off) {
        const std::int32_t c = r - off;
        float s_val = 0.0f;
        const std::int32_t lo = (r + 1) * I;
        const std::int32_t hi = std::min<std::int32_t>(steps, (r + 7) * I);
        for (std::int32_t st = lo; st < hi; ++st) {
          s_val += bp[static_cast<std::size_t>(st) * Kf + r] * bp[static_cast<std::size_t>(st) * Kf + c];
        }
        path_normal[static_cast<std::size_t>(r) * Kf + c] = s_val;
        path_normal[static_cast<std::size_t>(c) * Kf + r] = s_val;
      }
      trace_p += path_normal[static_cast<std::size_t>(r) * Kf + r];
    }

    std::vector<float> cur_v(static_cast<std::size_t>(SEEDS) * steps * DOF, 0.3f);
    std::vector<float> cur_a(static_cast<std::size_t>(SEEDS) * steps * DOF, 0.5f);
    std::vector<float> bnd_v(static_cast<std::size_t>(SEEDS) * steps * DOF, 0.05f);
    std::vector<float> bnd_a(static_cast<std::size_t>(SEEDS) * steps * DOF, -0.04f);
    std::vector<float> bnd_j(static_cast<std::size_t>(SEEDS) * steps * DOF, 0.02f);
    std::vector<float> cur_knots(static_cast<std::size_t>(SEEDS) * K * DOF, 0.1f);
    std::vector<float> goal_pos(static_cast<std::size_t>(SEEDS) * DOF, 0.75f);

    std::vector<float> dscale(SEEDS, 0.0f);
    vkrobo::seed_fitter_derivative_scale(
        cur_v.data(), cur_a.data(), max_v, max_a, max_j,
        bv.data(), ba.data(), bj.data(),
        SEEDS, steps, DOF, Kf, I, trace_p, 10.0f, irls_eps, dscale.data());
    for (int s = 0; s < SEEDS; ++s) {
      CHECK(std::isfinite(dscale[s]) && dscale[s] > 0.0f, "invalid derivative_scale");
    }

    // Manufactured exact target knots -> compute exact position_residual so H * u_expected = rhs
    std::vector<float> expected_knots(static_cast<std::size_t>(SEEDS) * K * DOF, 0.0f);
    std::vector<float> pos_res(static_cast<std::size_t>(SEEDS) * steps * DOF, 0.0f);
    for (std::int32_t s = 0; s < SEEDS; ++s) {
      for (std::int32_t j = 0; j < DOF; ++j) {
        for (std::int32_t k = 0; k < Kf; ++k) {
          expected_knots[(s * K + k) * DOF + j] =
              0.2f * static_cast<float>(s + 1) + 0.01f * static_cast<float>(k % 17) + 0.05f * j;
        }
        expected_knots[(s * K + Kf) * DOF + j] = goal_pos[s * DOF + j];
      }
    }
    // Solve triangular system bp^T * pos_res = H * u_exp + dscale * bnd_term - trust * diag_scale * u_cur
    // Since bp[st, k] is upper-banded with diagonal 0.6 at st=(k+1)*I, back-substitute from k=Kf-1 down to 0
    for (std::int32_t s = 0; s < SEEDS; ++s) {
      for (std::int32_t j = 0; j < DOF; ++j) {
        const float inv_v2 = 1.0f / (max_v[j] * max_v[j]);
        const float inv_a2 = 1.0f / (max_a[j] * max_a[j]);
        const float inv_j2 = 1.0f / (max_j[j] * max_j[j]);
        const float vr = std::max(0.3f / max_v[j], irls_eps);
        const float ar = std::max(0.5f / max_a[j], irls_eps);
        const float wv = 3.0f * vr * vr * vr * vr * inv_v2;
        const float wa = 1.5f * ar * inv_a2;
        std::vector<float> target_rhs(static_cast<std::size_t>(Kf), 0.0f);
        for (std::int32_t r = 0; r < Kf; ++r) {
          float hu = 0.0f;
          const std::int32_t lo = (r + 1) * I;
          const std::int32_t hi = std::min<std::int32_t>(steps, (r + 7) * I);
          for (std::int32_t c = std::max<std::int32_t>(0, r - 5); c <= std::min<std::int32_t>(Kf - 1, r + 5); ++c) {
            float sd = 0.0f;
            for (std::int32_t st = lo; st < hi; ++st) {
              const std::size_t br = static_cast<std::size_t>(st) * Kf + r;
              const std::size_t bc = static_cast<std::size_t>(st) * Kf + c;
              sd += wv * bv[br] * bv[bc] + wa * ba[br] * ba[bc] + inv_j2 * bj[br] * bj[bc];
            }
            float h_rc = path_normal[static_cast<std::size_t>(r) * Kf + c] + dscale[s] * sd;
            if (r == c) h_rc += (reg + trust) * diag_scale;
            hu += h_rc * expected_knots[(s * K + c) * DOF + j];
          }
          float bnd_t = 0.0f;
          for (std::int32_t st = lo; st < hi; ++st) {
            const std::size_t si = (static_cast<std::size_t>(s) * steps + st) * DOF + j;
            const std::size_t br = static_cast<std::size_t>(st) * Kf + r;
            bnd_t += wv * bnd_v[si] * bv[br] + wa * bnd_a[si] * ba[br] + inv_j2 * bnd_j[si] * bj[br];
          }
          target_rhs[r] = hu + dscale[s] * bnd_t - trust * diag_scale * cur_knots[(s * K + r) * DOF + j];
        }
        // bp[(k+1)*I, k-off] -> row r gets contribution from st=(r+off+1)*I (off=0..3); back-substitute r=Kf-1..0
        for (std::int32_t r = Kf - 1; r >= 0; --r) {
          float rem = target_rhs[r];
          for (int off = 1; off < 4 && (r + off) < Kf; ++off) {
            const std::int32_t st_next = (r + off + 1) * I;
            rem -= bp[static_cast<std::size_t>(st_next) * Kf + r] *
                   pos_res[(static_cast<std::size_t>(s) * steps + st_next) * DOF + j];
          }
          const std::int32_t st_r = (r + 1) * I;
          pos_res[(static_cast<std::size_t>(s) * steps + st_r) * DOF + j] =
              rem / bp[static_cast<std::size_t>(st_r) * Kf + r];
        }
      }
    }

    std::vector<float> actual_knots(static_cast<std::size_t>(SEEDS) * K * DOF, 0.0f);
    for (int replay = 0; replay < 2; ++replay) {
      vkrobo::seed_fitter_solve_irls(
          pos_res.data(), bnd_v.data(), bnd_a.data(), bnd_j.data(),
          cur_v.data(), cur_a.data(), cur_knots.data(), goal_pos.data(),
          max_v, max_a, max_j, bp.data(), bv.data(), ba.data(), bj.data(),
          path_normal.data(), dscale.data(),
          SEEDS, steps, DOF, K, I, reg, trust, diag_scale, irls_eps, actual_knots.data());
      for (std::size_t idx = 0; idx < expected_knots.size(); ++idx) {
        CHECK(std::isfinite(actual_knots[idx]) &&
              std::fabs(actual_knots[idx] - expected_knots[idx]) <= 2.0e-4f,
              "seed_fitter_solve_irls manufactured solution error > 2e-4");
      }
    }
  }
  return true;
}

// Section 4: trajectory_seed_fitter_test.cpp
bool test_seed_fitter_e2e(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 4] trajectory_seed_fitter_test (32x determinism, batch independence, moving start)...\n");
  const std::int32_t D = artifact.num_dof;
  const std::int32_t B = 4, K = 16;
  vkrobo::TrajectorySeedFitterConfig cfg;
  cfg.num_seeds = B;
  cfg.num_knots = K;
  vkrobo::TrajectorySeedFitter fitter(artifact, backend, cfg);
  const std::int32_t T = fitter.native_horizon();
  CHECK(T == 81 && fitter.info().irls_iterations == 2, "unexpected SeedFitter info");

  std::vector<float> sp(B * D), gp(B * D), tp(B * T * D);
  for (std::int32_t b = 0; b < B; ++b) {
    for (std::int32_t j = 0; j < D; ++j) {
      sp[b * D + j] = artifact.default_joint_position[j];
      gp[b * D + j] = artifact.default_joint_position[j] + 0.15f * ((b + j) % 2 == 0 ? 1.0f : -1.0f);
    }
    for (std::int32_t t = 0; t < T; ++t) {
      const float a = static_cast<float>(t) / static_cast<float>(T - 1);
      for (std::int32_t j = 0; j < D; ++j) {
        tp[(b * T + t) * D + j] = sp[b * D + j] + a * (gp[b * D + j] - sp[b * D + j]) +
                                  0.1f * std::sin(3.14159265f * a);
      }
    }
  }

  std::string err;
  std::vector<float> k_ref(B * K * D), dt_ref(B);
  vkrobo::TrajectorySeedFitterRequest req;
  req.target_position = tp.data();
  req.start_position = sp.data();
  req.goal_position = gp.data();
  req.fitted_knots = k_ref.data();
  req.required_dt = dt_ref.data();
  CHECK(fitter.fit(req, err), err.c_str());

  for (std::int32_t b = 0; b < B; ++b) {
    CHECK(std::isfinite(dt_ref[b]) && dt_ref[b] > 0.0f, "SeedFitter required_dt invalid");
    for (std::int32_t j = 0; j < D; ++j) {
      CHECK(std::fabs(k_ref[(b * K + (K - 1)) * D + j] - gp[b * D + j]) <= 1.0e-6f,
            "goal knot not pinned");
    }
  }

  // 32x determinism
  std::vector<float> k_rep(B * K * D), dt_rep(B);
  req.fitted_knots = k_rep.data();
  req.required_dt = dt_rep.data();
  for (int r = 0; r < 32; ++r) {
    CHECK(fitter.fit(req, err), err.c_str());
    CHECK(k_rep == k_ref && dt_rep == dt_ref, "SeedFitter not bit-exact deterministic");
  }

  // Batch independence vs num_seeds=1
  vkrobo::TrajectorySeedFitterConfig cfg1 = cfg;
  cfg1.num_seeds = 1;
  vkrobo::TrajectorySeedFitter fitter1(artifact, backend, cfg1);
  for (std::int32_t b = 0; b < B; ++b) {
    std::vector<float> k1(K * D), dt1(1);
    vkrobo::TrajectorySeedFitterRequest r1;
    r1.target_position = tp.data() + b * T * D;
    r1.start_position = sp.data() + b * D;
    r1.goal_position = gp.data() + b * D;
    r1.fitted_knots = k1.data();
    r1.required_dt = dt1.data();
    CHECK(fitter1.fit(r1, err), err.c_str());
    CHECK(std::fabs(dt1[0] - dt_ref[b]) <= 1.0e-6f, "batch vs single-seed dt mismatch");
    for (int i = 0; i < K * D; ++i) {
      CHECK(std::fabs(k1[i] - k_ref[b * K * D + i]) <= 1.0e-6f, "batch vs single-seed knot mismatch");
    }
  }

  // Non-zero start vel/acc/jerk sensitivity
  std::vector<float> sv(B * D, 0.25f), sa(B * D, -0.4f), sj(B * D, 0.3f);
  std::vector<float> k_mov(B * K * D), dt_mov(B);
  req.start_velocity = sv.data();
  req.start_acceleration = sa.data();
  req.start_jerk = sj.data();
  req.fitted_knots = k_mov.data();
  req.required_dt = dt_mov.data();
  CHECK(fitter.fit(req, err), err.c_str());
  float max_diff = 0.0f;
  for (std::size_t i = 0; i < k_mov.size(); ++i) max_diff = std::max(max_diff, std::fabs(k_mov[i] - k_ref[i]));
  CHECK(max_diff > 1.0e-4f, "moving start did not affect fitted knots");
  return true;
}

// Section 5: timeopt_output_test.cpp
bool test_timeopt_output() {
  std::printf("  [Section 5] timeopt_output_test (gather & spatial boundary reconstruction)...\n");
  constexpr std::int32_t B = 4, K = 16;
  const std::array<std::pair<std::int32_t, std::int32_t>, 2> shapes{{{2, 1}, {81, 7}}};
  constexpr float vc[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
  constexpr float ac[4] = {1.0f / 3.0f, -1.0f / 6.0f, 1.0f / 3.0f, 11.0f / 6.0f};

  for (auto [cap, dof] : shapes) {
    std::vector<float> ip(B * cap * dof), iv(B * cap * dof), ia(B * cap * dof), ij(B * cap * dof);
    std::vector<float> idt(B), idur(B), itc(B * 32), ik(B * K * dof), isp(B * dof), isv(B * dof), isa(B * dof), igp(B * dof), ikdt(B);
    std::vector<std::int32_t> icnt(B);
    std::vector<std::uint8_t> isuc = {1u, 1u, 0u, 1u};
    for (std::int32_t b = 0; b < B; ++b) {
      idt[b] = 0.01f * (b + 1);
      idur[b] = 0.5f * (b + 1);
      icnt[b] = std::min(cap, b + 2);
      ikdt[b] = 0.2f + 0.05f * b;
      for (int i = 0; i < 32; ++i) itc[b * 32 + i] = static_cast<float>(b * 100 + i);
      for (int i = 0; i < cap * dof; ++i) {
        ip[b * cap * dof + i] = static_cast<float>(b * 10 + i);
        iv[b * cap * dof + i] = static_cast<float>(b * 20 + i);
        ia[b * cap * dof + i] = static_cast<float>(b * 30 + i);
        ij[b * cap * dof + i] = static_cast<float>(b * 40 + i);
      }
      for (int j = 0; j < dof; ++j) {
        isp[b * dof + j] = 0.1f * (b + j + 1);
        isv[b * dof + j] = 0.2f * (j + 1);
        isa[b * dof + j] = -0.3f * (b + 1);
        igp[b * dof + j] = 0.9f * (b + 1);
        for (int k = 0; k < K; ++k) ik[(b * K + k) * dof + j] = 0.05f * (k + 1) + 0.1f * b;
      }
    }

    for (std::int32_t sel : {3, 1, 2, -1}) {
      std::vector<float> op(cap * dof, 9.0f), ov(cap * dof, 9.0f), oa(cap * dof, 9.0f), oj(cap * dof, 9.0f);
      std::vector<float> otc(32, 9.0f), osc((K + 6) * dof, 9.0f);
      float odt = 9.0f, odur = 9.0f;
      std::int32_t ocnt = 9;
      vkrobo::gather_timeopt_output(
          ip.data(), iv.data(), ia.data(), ij.data(), idt.data(), idur.data(), icnt.data(),
          itc.data(), isuc.data(), sel, B, cap, dof,
          op.data(), ov.data(), oa.data(), oj.data(), &odt, &odur, &ocnt, otc.data());
      vkrobo::gather_timeopt_spatial_controls(
          ik.data(), isp.data(), isv.data(), isa.data(), igp.data(), ikdt.data(), isuc.data(),
          sel, B, K, dof, osc.data());

      const bool expect_ok = (sel >= 0 && isuc[sel] != 0u);
      if (!expect_ok) {
        CHECK(ocnt == 0 && odt == 0.0f && odur == 0.0f, "invalid seed should zero metadata");
        for (float v : otc) CHECK(v == 0.0f, "invalid seed should zero timing_controls");
        for (float v : osc) CHECK(v == 0.0f, "invalid seed should zero spatial_controls");
      } else {
        CHECK(ocnt == icnt[sel] && odt == idt[sel] && odur == idur[sel], "gather metadata mismatch");
        for (int i = 0; i < 32; ++i) CHECK(otc[i] == itc[sel * 32 + i], "gather timing_controls mismatch");
        const float kdt = ikdt[sel];
        for (int j = 0; j < dof; ++j) {
          for (int i = 0; i < 4; ++i) {
            const float exp_c = isp[sel * dof + j] + vc[i] * isv[sel * dof + j] * kdt +
                                ac[i] * isa[sel * dof + j] * kdt * kdt;
            CHECK(std::fabs(osc[i * dof + j] - exp_c) <= 1.0e-5f, "spatial boundary coeff mismatch");
          }
          for (int i = 0; i < 3; ++i) {
            CHECK(std::fabs(osc[(4 + K - 1 + i) * dof + j] - igp[sel * dof + j]) <= 1.0e-5f,
                  "spatial goal repeat mismatch");
          }
        }
      }
    }
  }
  return true;
}

// Section 6: trajectory_timeopt_test.cpp & test_trajectory_timeopt.py
bool test_timeopt_contracts(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 6] trajectory_timeopt_test (error contracts, aliasing, static no-ref, schema)...\n");
  std::string err;
  CHECK(!vkrobo::validate_timeopt_table_schema(1, err), "schema v1 should be rejected");
  CHECK(!vkrobo::validate_timeopt_table_schema(2, err), "schema v2 should be rejected");
  CHECK(vkrobo::validate_timeopt_table_schema(3, err), "schema v3 should be accepted");

  vkrobo::TrajectoryTimeOptConfig cfg;
  cfg.num_seeds = 2;
  cfg.num_knots = 16;
  cfg.num_intervals = 511;
  cfg.sample_count = 8;
  cfg.reference_timing = false;
  vkrobo::TrajectoryTimeOpt to(artifact, backend, cfg);

  // sample() before timeopt() throws invalid_argument
  bool threw = false;
  float dummy_t[16] = {};
  try { to.sample(dummy_t, 8); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw, "sample() before timeopt() must throw invalid_argument");

  // null request throws invalid_argument
  threw = false;
  vkrobo::TrajectoryTimeOptRequest bad_req;
  try { to.timeopt(bad_req); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw, "null timeopt request must throw invalid_argument");

  // Static no-reference solve + buffer-zeroing aliasing safety
  const std::int32_t D = artifact.num_dof;
  std::vector<float> sp(2 * D), gp(2 * D), knots(2 * 16 * D);
  for (int b = 0; b < 2; ++b) {
    for (int d = 0; d < D; ++d) {
      sp[b * D + d] = artifact.default_joint_position[d];
      gp[b * D + d] = artifact.default_joint_position[d] + (b == 0 ? 0.3f : -0.25f) * (d % 2 == 0 ? 1.0f : -1.0f);
      for (int k = 0; k < 16; ++k) {
        knots[(b * 16 + k) * D + d] = sp[b * D + d] + ((k + 1) / 16.0f) * (gp[b * D + d] - sp[b * D + d]);
      }
    }
  }
  vkrobo::TrajectoryTimeOptRequest req;
  req.knots = knots.data();
  req.start_position = sp.data();
  req.goal_position = gp.data();
  auto res = to.timeopt(req);
  CHECK(res.success[0] == 1u && res.success[1] == 1u && res.duration[0] > 0.0f && res.duration[1] > 0.0f,
        "static no-reference TimeOpt failed");

  // Zero caller knots buffer and verify sample() does not retain dangling pointer
  std::fill(knots.begin(), knots.end(), 0.0f);
  std::vector<float> ts(2 * 8);
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 8; ++i) ts[b * 8 + i] = res.duration[b] * (i / 7.0f);
  }
  auto samp = to.sample(ts.data(), 8);
  for (int d = 0; d < D; ++d) {
    CHECK(std::fabs(samp.position[d] - sp[d]) <= 1.0e-4f, "sample t=0 should match start_position");
    CHECK(std::fabs(samp.position[7 * D + d] - gp[d]) <= 1.0e-4f, "sample t=dur should match goal_position");
  }
  return true;
}

// Section 7: waypoints_test.cpp Part 1 (reference generation & tool-path validation)
bool test_waypoints_reference_and_validation() {
  std::printf("  [Section 7] waypoints_test Part 1 (knots in [12..1024], WAYPOINTS & LINE validation)...\n");
  for (std::int32_t K : {12, 16, 64, 256, 1024}) {
    const auto layout = vkrobo::make_spline_layout(K, 3, 4);
    for (std::int32_t count : {1, 4, 16, 64}) {
      if (count > layout.reference_intervals) continue;
      std::vector<float> wp_p(count * 3), wp_q(count * 4);
      const float sp[3] = {0.3f, -0.2f, 0.4f};
      const float sq[4] = {1.0f, 0.0f, 0.0f, 0.0f};
      for (int c = 0; c < count; ++c) {
        const float f = static_cast<float>(c + 1) / static_cast<float>(count);
        wp_p[c * 3 + 0] = sp[0] + 0.2f * f;
        wp_p[c * 3 + 1] = sp[1] + 0.1f * f;
        wp_p[c * 3 + 2] = sp[2] - 0.15f * f;
        const float ang = 0.5f * f;
        wp_q[c * 4 + 0] = std::cos(0.5f * ang);
        wp_q[c * 4 + 1] = 0.0f;
        wp_q[c * 4 + 2] = 0.0f;
        wp_q[c * 4 + 3] = std::sin(0.5f * ang);
      }
      std::vector<float> ref_p, ref_q;
      vkrobo::build_pose_waypoints_reference(wp_p.data(), wp_q.data(), count, sp, sq, 1, layout, ref_p, ref_q);
      // Endpoint holding: padding region holds start/end
      for (int a = 0; a < 3; ++a) {
        CHECK(std::fabs(ref_p[a] - sp[a]) <= 1.0e-6f, "start padding hold mismatch");
        CHECK(std::fabs(ref_p[(layout.native_horizon - 1) * 3 + a] - wp_p[(count - 1) * 3 + a]) <= 1.0e-6f,
              "end padding hold mismatch");
      }

      // Exact reference passes WAYPOINTS validation; unused capacity ignored
      const std::int32_t H = layout.native_horizon;
      const std::int32_t cap = H + 5;
      std::vector<float> pos(cap * 3, 999.0f), quat(cap * 4, 0.0f);
      for (int i = 0; i < H; ++i) {
        for (int a = 0; a < 3; ++a) pos[i * 3 + a] = ref_p[i * 3 + a];
        for (int a = 0; a < 4; ++a) quat[i * 4 + a] = ref_q[i * 4 + a];
      }
      std::int32_t cnt = H;
      std::vector<float> prog;
      vkrobo::compute_reference_progress(&cnt, 1, cap, layout, prog);
      vkrobo::ToolPathSettings st;
      st.mode = vkrobo::ToolPathMode::kWaypoints;
      st.track_orientation = true;
      st.path_position_tolerance = 0.01f;
      st.path_orientation_tolerance = 0.05f;
      st.final_position_tolerance = 0.005f;
      st.final_orientation_tolerance = 0.02f;
      std::vector<std::int32_t> viol;
      vkrobo::validate_tool_path(pos.data(), quat.data(), ref_p.data(), ref_q.data(), prog.data(), &cnt, st, 1, cap, 1, layout, viol);
      CHECK(viol[0] == 0, "exact reference should pass WAYPOINTS validation");

      // Bad progress (>1.0) rejected
      prog[H / 2] = 1.5f;
      vkrobo::validate_tool_path(pos.data(), quat.data(), ref_p.data(), ref_q.data(), prog.data(), &cnt, st, 1, cap, 1, layout, viol);
      CHECK(viol[0] == 1, "out-of-range progress should fail validation");
      vkrobo::compute_reference_progress(&cnt, 1, cap, layout, prog);

      // Position deviation fails; orientation-only deviation ignored when track_orientation=false
      quat[(H / 2) * 4 + 0] = 0.0f;
      quat[(H / 2) * 4 + 3] = 1.0f;
      vkrobo::validate_tool_path(pos.data(), quat.data(), ref_p.data(), ref_q.data(), prog.data(), &cnt, st, 1, cap, 1, layout, viol);
      CHECK(viol[0] == 1, "orientation error should fail when track_orientation=true");
      st.track_orientation = false;
      vkrobo::validate_tool_path(pos.data(), quat.data(), ref_p.data(), ref_q.data(), prog.data(), &cnt, st, 1, cap, 1, layout, viol);
      CHECK(viol[0] == 0, "orientation error should be ignored when track_orientation=false");
    }
  }

  // LINE mode: axial motion along Z allowed, 2cm perpendicular deviation rejected
  const auto layout16 = vkrobo::make_spline_layout(16, 3, 4);
  const float goal_p[3] = {0.5f, 0.0f, 0.4f};
  const float goal_q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> p_line(6, 0.0f), q_line(8, 0.0f);
  p_line[0] = 0.5f; p_line[1] = 0.0f; p_line[2] = 0.2f;  // 20cm along free Z axis
  p_line[3] = 0.5f; p_line[4] = 0.0f; p_line[5] = 0.4f;  // terminal exact
  q_line[0] = 1.0f; q_line[4] = 1.0f;
  std::int32_t cnt2 = 2;
  std::vector<float> prog2 = {0.5f, 1.0f};
  vkrobo::ToolPathSettings lst;
  lst.mode = vkrobo::ToolPathMode::kLine;
  lst.free_position_direction = {0.0f, 0.0f, 1.0f};
  lst.direction_in_goal_frame = true;
  lst.path_position_tolerance = 0.02f;
  lst.final_position_tolerance = 0.005f;
  std::vector<std::int32_t> lviol;
  vkrobo::validate_tool_path(p_line.data(), q_line.data(), goal_p, goal_q, prog2.data(), &cnt2, lst, 1, 2, 1, layout16, lviol);
  CHECK(lviol[0] == 0, "LINE mode should allow axial motion along free_position_direction");
  p_line[0] = 0.53f;  // 3cm perpendicular error > 2cm tol
  vkrobo::validate_tool_path(p_line.data(), q_line.data(), goal_p, goal_q, prog2.data(), &cnt2, lst, 1, 2, 1, layout16, lviol);
  CHECK(lviol[0] == 1, "LINE mode should reject perpendicular error > 2cm");
  return true;
}

// Section 8 & 10: trajopt_test.cpp + waypoints_test.cpp Part 2
bool test_trajopt_scenarios(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 8 & 10] trajopt_test + waypoints Part 2 (solve, moving start, finetune, mask, cuboid, TimeOpt, speed_scale, outer_iters)...\n");
  const std::int32_t D = artifact.num_dof;
  const std::int32_t K = 16;
  std::string err;

  vkrobo::SceneRuntime scene;
  vkrobo::TrajectoryOptimizationConfig cfg;
  cfg.num_seeds = 4;
  cfg.max_iterations = 25;
  cfg.refinement_iterations = 15;
  cfg.finetune_attempts = 1;
  cfg.check_effort_limits = true;
  cfg.enable_timeopt = true;
  vkrobo::TrajectoryOptimizer opt(artifact, backend, cfg, &scene);
  const std::int32_t H = opt.native_horizon();
  CHECK(H == 81, "expected native_horizon == 81");

  std::vector<float> start_q = artifact.default_joint_position;
  std::vector<float> goal_q = artifact.default_joint_position;
  goal_q[0] += 0.35f;
  goal_q[1] += 0.2f;
  goal_q[3] += 0.25f;

  std::vector<float> out_knots(K * D), out_p(H * D), out_v(H * D), out_a(H * D), out_j(H * D);
  std::uint8_t success = 0;
  float cost = 0.0f, coll_cost = 0.0f, dt = 0.0f;
  std::int32_t sel_seed = -1;

  auto make_req = [&]() {
    vkrobo::TrajectoryOptimizationRequest r;
    r.start_position = start_q.data();
    r.goal_position = goal_q.data();
    r.optimized_knots = out_knots.data();
    r.trajectory_position = out_p.data();
    r.trajectory_velocity = out_v.data();
    r.trajectory_acceleration = out_a.data();
    r.trajectory_jerk = out_j.data();
    r.success = &success;
    r.cost = &cost;
    r.collision_cost = &coll_cost;
    r.trajectory_dt = &dt;
    r.selected_seed = &sel_seed;
    return r;
  };

  // 8a. Basic solve + TimeOpt + boundary precision
  auto req = make_req();
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 1u && coll_cost == 0.0f && dt > 0.0f && sel_seed >= 0, "basic TrajOpt solve failed");
  for (std::int32_t d = 0; d < D; ++d) {
    CHECK(std::fabs(out_p[d] - start_q[d]) <= 1.0e-5f, "start position boundary mismatch");
    CHECK(std::fabs(out_p[(H - 1) * D + d] - goal_q[d]) <= 1.0e-5f, "goal position boundary mismatch");
  }
  auto to_traj = opt.timeopt_trajectory();
  CHECK(to_traj.num_timing_controls == 32 && to_traj.num_spatial_controls == K + 6, "TimeOpt metadata mismatch");
  CHECK(*to_traj.sample_count > 1 && *to_traj.duration > 0.0f, "TimeOpt sample_count/duration invalid");
  CHECK(std::fabs((*to_traj.dt) * static_cast<float>(*to_traj.sample_count - 1) - (*to_traj.duration)) <= 1.0e-4f,
        "TimeOpt dt*(count-1) != duration");

  // 8b. Moving start velocity/acceleration
  std::vector<float> svel(D, 0.0f), sacc(D, 0.0f);
  svel[0] = 0.15f;
  sacc[0] = 0.1f;
  req.start_velocity = svel.data();
  req.start_acceleration = sacc.data();
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 1u, "moving-start TrajOpt failed");
  CHECK(std::fabs(out_v[0] - svel[0]) <= 1.0e-4f, "moving-start velocity boundary mismatch");
  CHECK(std::fabs(out_a[0] - sacc[0]) <= 2.0e-4f, "moving-start acceleration boundary mismatch");

  // 8c. set_execution_speed_scale(0.5), invalid 0.0 and >1.0 throw, and default-config effort check
  bool threw = false;
  try { opt.set_execution_speed_scale(0.0f); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw, "set_execution_speed_scale(0.0) must throw");
  threw = false;
  try { opt.set_execution_speed_scale(1.5f); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw, "set_execution_speed_scale(>1.0) must throw");
  opt.set_execution_speed_scale(0.5f);
  req.start_velocity = nullptr;
  req.start_acceleration = nullptr;
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 1u && *opt.timeopt_trajectory().sample_count > 1, "TrajOpt with execution_speed_scale=0.5 failed");
  opt.set_execution_speed_scale(1.0f);

  // Default config (check_effort_limits=false, enable_timeopt=true) must still enforce effort limits in TimeOpt
  {
    vkrobo::TrajectoryOptimizationConfig def_cfg = cfg;
    def_cfg.check_effort_limits = false;
    def_cfg.enable_timeopt = true;
    def_cfg.max_iterations = 15;
    def_cfg.finetune_attempts = 0;
    vkrobo::TrajectoryOptimizer opt_def(artifact, backend, def_cfg, nullptr);
    vkrobo::LinkInertialUpdate heavy;
    heavy.link_name = "attached_object";
    heavy.has_mass = true;
    heavy.mass = 200.0f;  // Violates Franka joint torque limits
    CHECK(opt_def.update_links_inertial({heavy}, err), err.c_str());
    CHECK(opt_def.optimize(req, err), err.c_str());
    CHECK(success == 0u && sel_seed == -1 && *opt_def.timeopt_trajectory().sample_count == 0,
          "default-config TimeOpt must reject torque-violating trajectory with success=0");
    // Restore original artifact mass on backend
    CHECK(backend.update_dynamics_inertial(artifact.link_masses_com, artifact.link_inertias, err), err.c_str());
  }

  // 8d. Payload inertial update
  vkrobo::LinkInertialUpdate upd;
  upd.link_name = "attached_object";
  upd.has_mass = true;
  upd.mass = 1.5f;
  CHECK(opt.update_links_inertial({upd}, err), err.c_str());
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 1u, "TrajOpt after payload update failed");

  // 8e. All-masked seeds (seed_valid = {0,0,0,0}) clears TimeOpt controls & sets sample_count=0
  std::vector<std::uint8_t> all_zero_mask(4, 0u);
  req.seed_valid = all_zero_mask.data();
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 0u && sel_seed == -1, "all-masked seeds must fail with selected_seed=-1");
  to_traj = opt.timeopt_trajectory();
  CHECK(*to_traj.sample_count == 0, "all-masked seeds must zero TimeOpt sample_count");
  for (int i = 0; i < 32; ++i) CHECK(to_traj.timing_controls[i] == 0.0f, "all-masked seeds must zero timing_controls");
  req.seed_valid = nullptr;

  // 8f. World cuboid obstacle (placed away from endpoints, solvable)
  scene.add_cuboid({0.45f, 0.35f, 0.45f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.15f, 0.15f, 0.15f}, 0xFFFFFFFFu);
  CHECK(opt.optimize(req, err), err.c_str());
  CHECK(success == 1u && coll_cost == 0.0f, "TrajOpt with cuboid obstacle failed");

  // 10. Waypoints Part 2: actual track_waypoints=true & constrain_tool_path=true optimization,
  // outer_iterations budget, & invalid tolerance rejection
  {
    vkrobo::KinematicsOutput fk_end;
    std::vector<float> q_ends;
    q_ends.insert(q_ends.end(), start_q.begin(), start_q.end());
    q_ends.insert(q_ends.end(), goal_q.begin(), goal_q.end());
    CHECK(backend.compute_kinematics(q_ends, 2, fk_end, err), err.c_str());
    const float* sp_t = fk_end.tool_positions.data();
    const float* sq_t = fk_end.tool_quaternions_wxyz.data();
    const float* gp_t = fk_end.tool_positions.data() + 3;
    const float* gq_t = fk_end.tool_quaternions_wxyz.data() + 4;

    std::vector<float> wp_ref_p, wp_ref_q;
    vkrobo::build_pose_waypoints_reference(gp_t, gq_t, 1, sp_t, sq_t, 1, opt.info().spline_layout, wp_ref_p, wp_ref_q);
    auto wreq = make_req();
    wreq.track_waypoints = true;
    wreq.track_orientation = true;
    wreq.goal_tool_positions = wp_ref_p.data();
    wreq.goal_tool_quaternions = wp_ref_q.data();
    wreq.path_position_tolerance = 0.25f;
    wreq.path_orientation_tolerance = 0.5f;
    wreq.final_position_tolerance = 0.05f;
    wreq.final_orientation_tolerance = 0.2f;
    CHECK(opt.optimize(wreq, err), err.c_str());
    CHECK(success == 1u, "TrajOpt with track_waypoints=true failed");

    auto lreq = make_req();
    lreq.constrain_tool_path = true;
    lreq.goal_tool_positions = gp_t;
    lreq.goal_tool_quaternions = gq_t;
    lreq.path_position_tolerance = 0.5f;
    lreq.path_orientation_tolerance = 1.0f;
    lreq.final_position_tolerance = 0.05f;
    lreq.final_orientation_tolerance = 0.2f;
    CHECK(opt.optimize(lreq, err), err.c_str());
    CHECK(success == 1u, "TrajOpt with constrain_tool_path=true (LINE) failed");
  }

  req.path_orientation_tolerance = 4.0f;  // > pi
  CHECK(!opt.optimize(req, err), "orientation tolerance > pi must be rejected");
  req.path_orientation_tolerance = -1.0f;

  // Unreachable/all-masked honors outer_iterations * initial_check_interval
  vkrobo::TrajectoryOptimizationConfig cfg_oi = cfg;
  cfg_oi.initial_check_interval = 5;
  cfg_oi.max_iterations = 10;
  cfg_oi.finetune_attempts = 0;
  cfg_oi.enable_timeopt = false;
  vkrobo::TrajectoryOptimizer opt_oi(artifact, backend, cfg_oi, nullptr);
  req.seed_valid = all_zero_mask.data();
  req.outer_iterations = 3;
  CHECK(opt_oi.optimize(req, err), err.c_str());
  CHECK(*opt_oi.candidates().initial_iterations == 15, "outer_iterations budget mismatch");
  return true;
}

// Section 9: trajopt_parallelism_test.cpp (seeds in {1,4} x finetune in {0,2} x modes)
bool test_trajopt_parallelism(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("  [Section 9] trajopt_parallelism_test (seeds={1,4} x finetune={0,2} x dynamic masks)...\n");
  const std::int32_t D = artifact.num_dof;
  const std::int32_t K = 16;
  std::string err;

  for (std::int32_t num_seeds : {1, 4}) {
    for (std::int32_t ft : {0, 2}) {
      vkrobo::TrajectoryOptimizationConfig cfg;
      cfg.num_seeds = num_seeds;
      cfg.max_iterations = 10;
      cfg.refinement_iterations = 5;
      cfg.finetune_attempts = ft;
      cfg.initial_check_interval = 10;
      cfg.enable_timeopt = false;
      vkrobo::TrajectoryOptimizer opt(artifact, backend, cfg, nullptr);
      const std::int32_t H = opt.native_horizon();

      std::vector<float> sq = artifact.default_joint_position;
      std::vector<float> gq = artifact.default_joint_position;
      gq[0] += 0.25f;

      std::vector<float> ok(K * D), op(H * D), ov(H * D), oa(H * D), oj(H * D);
      std::uint8_t suc = 0;
      float cost = 0.0f, coll = 0.0f, dt = 0.0f;
      std::int32_t sel = -1;

      for (int mode : {0, 1, 2, 0}) {
        std::vector<std::uint8_t> mask(num_seeds, 1u);
        if (mode == 1) {
          std::fill(mask.begin(), mask.end(), 0u);
          mask[num_seeds - 1] = 1u;
        } else if (mode == 2) {
          std::fill(mask.begin(), mask.end(), 0u);
        }
        vkrobo::TrajectoryOptimizationRequest r;
        r.start_position = sq.data();
        r.goal_position = gq.data();
        r.seed_valid = mask.data();
        r.optimized_knots = ok.data();
        r.trajectory_position = op.data();
        r.trajectory_velocity = ov.data();
        r.trajectory_acceleration = oa.data();
        r.trajectory_jerk = oj.data();
        r.success = &suc;
        r.cost = &cost;
        r.collision_cost = &coll;
        r.trajectory_dt = &dt;
        r.selected_seed = &sel;
        CHECK(opt.optimize(r, err), err.c_str());
        if (mode == 2) {
          CHECK(suc == 0u && sel == -1, "mode==2 (all invalid) must fail");
          CHECK(*opt.candidates().initial_iterations == cfg.max_iterations,
                "mode==2 must run full max_iterations");
        } else {
          CHECK(suc == 1u && sel >= 0, "mode 0/1 must succeed");
          if (mode == 1) CHECK(sel == num_seeds - 1, "mode==1 must select last valid seed");
        }
      }
    }
  }
  return true;
}

bool run_all(const char* name, const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  std::printf("=== Phase 3-A Legacy Unit Tests (%s: %s) ===\n", name, backend.device_name().c_str());
  if (!test_rollout_forward(artifact, backend)) return false;
  if (!test_trajectory_gradient(artifact, backend)) return false;
  if (!test_seed_fitter_e2e(artifact, backend)) return false;
  if (!test_timeopt_contracts(artifact, backend)) return false;
  if (!test_trajopt_scenarios(artifact, backend)) return false;
  if (!test_trajopt_parallelism(artifact, backend)) return false;
  if (backend.validation_error_count() != 0u) {
    std::fprintf(stderr, "FAIL [%s]: Vulkan validation_error_count=%u\n",
                 name, backend.validation_error_count());
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <robot_artifact_dir> <phase3a_golden_dir> <spirv_dir>\n", argv[0]);
    return 1;
  }
  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], artifact, err)) {
    std::fprintf(stderr, "FAIL: load_robot_artifact: %s\n", err.c_str());
    return 1;
  }
  if (!vkrobo::load_robot_dynamics_extension(argv[2], artifact, err)) {
    std::fprintf(stderr, "FAIL: load_robot_dynamics_extension: %s\n", err.c_str());
    return 1;
  }

  // Backend-independent kernel/math unit tests (Sections 3, 5, 7)
  if (!test_seed_fitter_kernel_manufactured()) return 1;
  if (!test_timeopt_output()) return 1;
  if (!test_waypoints_reference_and_validation()) return 1;

  auto cpu = vkrobo::create_cpu_backend(artifact);
  if (!run_all("CPU", artifact, *cpu)) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, argv[3], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::fprintf(stderr, "FAIL: create_vulkan_backend: %s\n", err.c_str());
    return 1;
  }
  if (!run_all("Vulkan", artifact, *vk)) return 1;
#endif

  std::printf("ALL PHASE 3-A LEGACY UNIT TESTS (10 UPSTREAM SUITES) PASSED!\n");
  return 0;
}
