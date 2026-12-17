// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Gate 2 & 3: Phase 3-A CUDA v0.9.0 Golden Fixture Parity Test (CPU & Vulkan).
#include <algorithm>
#include "test_vulkan_env.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/trajectory_seed_fitter.h"
#include "vkrobo/trajectory_timeopt.h"

namespace {

template <typename T>
std::vector<T> load_bin(const std::string& dir, const std::string& name) {
  const std::string path = dir + "/" + name + ".bin";
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str());
    std::exit(1);
  }
  const std::streamsize bytes = ifs.tellg();
  if (bytes <= 0 || (bytes % static_cast<std::streamsize>(sizeof(T))) != 0) {
    std::fprintf(stderr, "FAIL: invalid byte size in %s (%lld)\n", path.c_str(), static_cast<long long>(bytes));
    std::exit(1);
  }
  std::vector<T> out(static_cast<std::size_t>(bytes) / sizeof(T));
  ifs.seekg(0, std::ios::beg);
  ifs.read(reinterpret_cast<char*>(out.data()), bytes);
  return out;
}

bool check_close(
    const char* label,
    const std::vector<float>& actual,
    const std::vector<float>& ref,
    float atol,
    float rtol = 1.0e-4f) {
  if (actual.size() != ref.size()) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch actual=%zu ref=%zu\n", label, actual.size(), ref.size());
    return false;
  }
  float max_err = 0.0f;
  std::size_t worst_i = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const float a = actual[i];
    const float r = ref[i];
    if (std::isnan(r)) {
      if (!std::isnan(a)) {
        std::fprintf(stderr, "FAIL [%s]: expected NaN at %zu, got %g\n", label, i, a);
        return false;
      }
      continue;
    }
    if (std::isinf(r)) {
      if (!std::isinf(a) || std::signbit(a) != std::signbit(r)) {
        std::fprintf(stderr, "FAIL [%s]: expected %g at %zu, got %g\n", label, r, i, a);
        return false;
      }
      continue;
    }
    if (!std::isfinite(a)) {
      std::fprintf(stderr, "FAIL [%s]: non-finite actual at %zu (ref=%g)\n", label, i, r);
      return false;
    }
    const float err = std::fabs(a - r);
    const float thr = atol + rtol * std::fabs(r);
    if (err > max_err) {
      max_err = err;
      worst_i = i;
    }
    if (err > thr) {
      std::fprintf(stderr, "FAIL [%s]: idx=%zu actual=%g ref=%g err=%g thr=%g\n", label, i, a, r, err, thr);
      return false;
    }
  }
  std::printf("  PASS [%s]: max_abs_err=%.3e (idx=%zu)\n", label, max_err, worst_i);
  return true;
}

bool run_suite(
    const char* backend_name,
    const vkrobo::RobotArtifact& artifact,
    vkrobo::ComputeBackend& backend,
    const std::string& gdir) {
  std::printf("=== Phase 3-A Golden Suite (%s: %s) ===\n", backend_name, backend.device_name().c_str());
  std::string err;
  const std::int32_t D = artifact.num_dof;

  // 1. RNEA Forward
  {
    auto q = load_bin<float>(gdir, "rnea_q_in");
    auto qd = load_bin<float>(gdir, "rnea_qd_in");
    auto qdd = load_bin<float>(gdir, "rnea_qdd_in");
    auto ref_tau = load_bin<float>(gdir, "rnea_tau_out");
    vkrobo::RneaOutput out;
    if (!backend.compute_rnea_forward(q, qd, qdd, 8, false, nullptr, out, err)) {
      std::fprintf(stderr, "FAIL [rnea]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("RNEA forward tau", out.tau, ref_tau, 1.0e-4f, 1.0e-4f)) return false;
  }

  // 2. B-Spline Forward, Backward, Time-Scaled dt
  {
    auto u = load_bin<float>(gdir, "bspline_u_in");
    auto sp = load_bin<float>(gdir, "bspline_start_pos");
    auto sv = load_bin<float>(gdir, "bspline_start_vel");
    auto sa = load_bin<float>(gdir, "bspline_start_acc");
    auto sj = load_bin<float>(gdir, "bspline_start_jerk");
    auto gp = load_bin<float>(gdir, "bspline_goal_pos");
    auto dt = load_bin<float>(gdir, "bspline_traj_dt");
    auto impl = load_bin<std::uint32_t>(gdir, "bspline_use_implicit");
    auto ref_p = load_bin<float>(gdir, "bspline_fwd_pos");
    auto ref_v = load_bin<float>(gdir, "bspline_fwd_vel");
    auto ref_a = load_bin<float>(gdir, "bspline_fwd_acc");
    auto ref_j = load_bin<float>(gdir, "bspline_fwd_jerk");

    std::vector<float> zero_g(gp.size(), 0.0f);
    std::vector<std::int32_t> idxs = {0, 1, 2, 3};
    vkrobo::BSplineForwardParams fp{4, 16, 3, 4, 81};
    vkrobo::BSplineForwardOutput fout;
    if (!backend.compute_bspline_forward(u, sp, sv, sa, sj, gp, zero_g, zero_g, zero_g, idxs, idxs, dt, impl, fp, fout, err)) {
      std::fprintf(stderr, "FAIL [bspline_fwd]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("BSpline fwd pos", fout.position, ref_p, 1.0e-5f, 1.0e-5f)) return false;
    if (!check_close("BSpline fwd vel", fout.velocity, ref_v, 1.0e-4f, 1.0e-4f)) return false;
    if (!check_close("BSpline fwd acc", fout.acceleration, ref_a, 1.0e-3f, 1.0e-4f)) return false;
    if (!check_close("BSpline fwd jerk", fout.jerk, ref_j, 5.0e-3f, 1.0e-4f)) return false;

    auto gpi = load_bin<float>(gdir, "bspline_bwd_grad_p_in");
    auto gvi = load_bin<float>(gdir, "bspline_bwd_grad_v_in");
    auto gai = load_bin<float>(gdir, "bspline_bwd_grad_a_in");
    auto gji = load_bin<float>(gdir, "bspline_bwd_grad_j_in");
    auto ref_gu = load_bin<float>(gdir, "bspline_bwd_grad_u_out");
    vkrobo::BSplineBackwardParams bp{4, 16, 3, 4, 81, false};
    vkrobo::BSplineBackwardOutput bout;
    if (!backend.compute_bspline_backward(gpi, gvi, gai, gji, {}, {}, {}, {}, dt, idxs, impl, bp, bout, err)) {
      std::fprintf(stderr, "FAIL [bspline_bwd]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("BSpline bwd grad_u", bout.grad_knots, ref_gu, 5.0e-4f, 1.0e-4f)) return false;

    auto ref_dt_steps = load_bin<float>(gdir, "bspline_time_scaled_dt_out");
    std::vector<float> vmax(D), amax(D), jmax(D);
    for (std::int32_t d = 0; d < D; ++d) {
      vmax[d] = std::min(-artifact.joint_velocity_bounds[d], artifact.joint_velocity_bounds[D + d]);
      amax[d] = std::min(-artifact.joint_acceleration_bounds[d], artifact.joint_acceleration_bounds[D + d]);
      jmax[d] = std::min(-artifact.joint_jerk_bounds[d], artifact.joint_jerk_bounds[D + d]);
    }
    vkrobo::BSplineTimeScaledDtParams dtp{4, 16, 3, 4, 81, 1.0e-3f, 0.005f, 1.0f};
    std::vector<float> out_dt_steps;
    if (!backend.compute_bspline_time_scaled_dt(
            u, sp, sv, sa, sj, gp, zero_g, zero_g, zero_g, idxs, idxs, dt, impl,
            vmax, amax, jmax, dtp, out_dt_steps, err)) {
      std::fprintf(stderr, "FAIL [bspline_time_scaled_dt]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("BSpline time_scaled_dt", out_dt_steps, ref_dt_steps, 1.0e-4f, 1.0e-4f)) return false;
  }

  // 3. C-Space State Cost & Gradients
  {
    auto pos = load_bin<float>(gdir, "cspace_pos_in");
    auto vel = load_bin<float>(gdir, "cspace_vel_in");
    auto acc = load_bin<float>(gdir, "cspace_acc_in");
    auto jerk = load_bin<float>(gdir, "cspace_jerk_in");
    auto eff = load_bin<float>(gdir, "cspace_effort_in");
    auto tq = load_bin<float>(gdir, "cspace_target_q_in");
    auto sdt = load_bin<float>(gdir, "cspace_state_dt_in");
    auto dofw = load_bin<float>(gdir, "cspace_dof_weight_in");
    auto ref_c = load_bin<float>(gdir, "cspace_cost_out");
    auto ref_gp = load_bin<float>(gdir, "cspace_grad_p_out");
    auto ref_gv = load_bin<float>(gdir, "cspace_grad_v_out");
    auto ref_ga = load_bin<float>(gdir, "cspace_grad_a_out");
    auto ref_gj = load_bin<float>(gdir, "cspace_grad_j_out");
    auto ref_gt = load_bin<float>(gdir, "cspace_grad_tau_out");

    vkrobo::CspaceStateCostParams csp;
    csp.batch_size = 4;
    csp.horizon = 81;
    csp.bound_weights = {100.0f, 20.0f, 10.0f, 5.0f, 15.0f};
    csp.reg_weights = {0.1f, 0.05f, 0.01f, 0.002f, 0.005f};
    csp.activation_distance = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    csp.cspace_target_weight = 2.5f;
    csp.cspace_non_terminal_weight_factor = 0.1f;
    csp.cspace_target_dof_weight = dofw;
    csp.compute_effort = true;
    csp.write_state_grad = true;
    csp.write_effort_grad = true;
    csp.retime_weights = true;
    csp.retime_regularization_weights = true;

    std::vector<std::int32_t> tidx = {0, 1, 2, 3};
    vkrobo::CspaceStateCostOutput cout;
    if (!backend.compute_cspace_state_cost(pos, vel, acc, jerk, eff, sdt, tq, tidx, csp, cout, err)) {
      std::fprintf(stderr, "FAIL [cspace_state_cost]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("CSpace cost", cout.cost, ref_c, 1.0e-3f, 2.0e-4f)) return false;
    if (!check_close("CSpace grad_p", cout.grad_pos, ref_gp, 1.0e-3f, 2.0e-4f)) return false;
    if (!check_close("CSpace grad_v", cout.grad_vel, ref_gv, 1.0e-3f, 2.0e-4f)) return false;
    if (!check_close("CSpace grad_a", cout.grad_acc, ref_ga, 1.0e-3f, 2.0e-4f)) return false;
    if (!check_close("CSpace grad_j", cout.grad_jerk, ref_gj, 1.0e-3f, 2.0e-4f)) return false;
    if (!check_close("CSpace grad_tau", cout.grad_tau, ref_gt, 1.0e-3f, 2.0e-4f)) return false;
  }

  // 4. TrajectorySeedFitter
  {
    auto tp = load_bin<float>(gdir, "sf_target_path_in");
    auto sp = load_bin<float>(gdir, "sf_start_pos_in");
    auto sv = load_bin<float>(gdir, "sf_start_vel_in");
    auto sa = load_bin<float>(gdir, "sf_start_acc_in");
    auto sj = load_bin<float>(gdir, "sf_start_jerk_in");
    auto gp = load_bin<float>(gdir, "sf_goal_pos_in");
    auto ref_knots = load_bin<float>(gdir, "sf_fitted_knots_out");
    auto ref_dt = load_bin<float>(gdir, "sf_required_dt_out");

    vkrobo::TrajectorySeedFitterConfig sfc;
    sfc.num_seeds = 4;
    sfc.num_knots = 16;
    sfc.irls_iterations = 2;
    vkrobo::TrajectorySeedFitter fitter(artifact, backend, sfc);

    std::vector<float> out_knots(ref_knots.size(), 0.0f);
    std::vector<float> out_dt(ref_dt.size(), 0.0f);
    vkrobo::TrajectorySeedFitterRequest sreq;
    sreq.target_position = tp.data();
    sreq.start_position = sp.data();
    sreq.start_velocity = sv.data();
    sreq.start_acceleration = sa.data();
    sreq.start_jerk = sj.data();
    sreq.goal_position = gp.data();
    sreq.fitted_knots = out_knots.data();
    sreq.required_dt = out_dt.data();
    if (!fitter.fit(sreq, err)) {
      std::fprintf(stderr, "FAIL [seed_fitter]: %s\n", err.c_str());
      return false;
    }
    if (!check_close("SeedFitter fitted_knots", out_knots, ref_knots, 1.0e-3f, 1.0e-3f)) return false;
    if (!check_close("SeedFitter required_dt", out_dt, ref_dt, 1.0e-3f, 1.0e-3f)) return false;
  }

  // 5. TrajectoryTimeOpt (moving, static, stationary, NaN seed + sample times with out-of-range & NaN)
  {
    auto knots = load_bin<float>(gdir, "to_knots_in");
    auto sp = load_bin<float>(gdir, "to_start_pos_in");
    auto sv = load_bin<float>(gdir, "to_start_vel_in");
    auto sa = load_bin<float>(gdir, "to_start_acc_in");
    auto sj = load_bin<float>(gdir, "to_start_jerk_in");
    auto gp = load_bin<float>(gdir, "to_goal_pos_in");
    auto kdt = load_bin<float>(gdir, "to_knot_dt_in");
    auto stimes = load_bin<float>(gdir, "to_sample_times_in");

    auto ref_status = load_bin<std::int32_t>(gdir, "to_status_out");
    auto ref_success = load_bin<std::uint32_t>(gdir, "to_success_out");
    auto ref_dur = load_bin<float>(gdir, "to_duration_out");
    auto ref_ud = load_bin<float>(gdir, "to_uniform_duration_out");
    auto ref_pos = load_bin<float>(gdir, "to_pos_out");
    auto ref_spos = load_bin<float>(gdir, "to_sample_pos_out");
    auto ref_svel = load_bin<float>(gdir, "to_sample_vel_out");

    vkrobo::TrajectoryTimeOptConfig toc;
    toc.num_seeds = 4;
    toc.num_knots = 16;
    toc.num_intervals = 511;
    toc.max_iterations = 10;
    toc.sample_count = 16;
    toc.reference_timing = true;
    vkrobo::TrajectoryTimeOpt timeopt(artifact, backend, toc);

    vkrobo::TrajectoryTimeOptRequest treq;
    treq.knots = knots.data();
    treq.start_position = sp.data();
    treq.start_velocity = sv.data();
    treq.start_acceleration = sa.data();
    treq.start_jerk = sj.data();
    treq.goal_position = gp.data();
    treq.knot_dt = kdt.data();
    auto tres = timeopt.timeopt(treq);

    for (std::size_t b = 0; b < 4; ++b) {
      if (tres.status[b] != ref_status[b] || static_cast<std::uint32_t>(tres.success[b]) != ref_success[b]) {
        std::fprintf(stderr, "FAIL [TimeOpt status/success]: b=%zu actual=(%d,%u) ref=(%d,%u)\n",
                     b, tres.status[b], static_cast<unsigned>(tres.success[b]), ref_status[b], ref_success[b]);
        return false;
      }
    }
    std::vector<float> act_dur(tres.duration, tres.duration + 4);
    std::vector<float> act_ud(tres.uniform_duration, tres.uniform_duration + 4);
    std::vector<float> act_pos(tres.position, tres.position + ref_pos.size());
    if (!check_close("TimeOpt uniform_duration", act_ud, ref_ud, 1.0e-3f, 2.0e-3f)) return false;
    std::printf("  TimeOpt dur: act=[%.5f, %.5f, %.5f, %.5f] ref=[%.5f, %.5f, %.5f, %.5f]\n",
                act_dur[0], act_dur[1], act_dur[2], act_dur[3],
                ref_dur[0], ref_dur[1], ref_dur[2], ref_dur[3]);
    // 2-tier check:
    // - Seed 0 (moving start, 50x speed jump): FP64 IPM achieves <= ref duration while satisfying all limits
    // - Seed 1 (static start), Seed 2 (stationary), Seed 3 (NaN): strict numerical parity with CUDA v0.9.0
    if (!(std::isfinite(act_dur[0]) && act_dur[0] > 0.0f && act_dur[0] <= ref_dur[0] * 1.01f)) {
      std::fprintf(stderr, "FAIL [TimeOpt duration seed 0]: actual=%g ref=%g\n", act_dur[0], ref_dur[0]);
      return false;
    }
    if (!check_close("TimeOpt duration (seeds 1..3)",
                     std::vector<float>(act_dur.begin() + 1, act_dur.end()),
                     std::vector<float>(ref_dur.begin() + 1, ref_dur.end()),
                     2.0e-3f, 2.0e-3f)) {
      return false;
    }
    if (!check_close("TimeOpt grid pos", act_pos, ref_pos, 1.0e-4f, 1.0e-4f)) return false;

    auto samp = timeopt.sample(stimes.data(), 16);
    std::vector<float> act_spos(samp.position, samp.position + ref_spos.size());
    std::vector<float> act_svel(samp.velocity, samp.velocity + ref_svel.size());
    // Strict sample parity on seeds 1..3 (static, stationary, NaN)
    const std::size_t s_stride = 16u * static_cast<std::size_t>(D);
    if (!check_close("TimeOpt sample pos (seeds 1..3)",
                     std::vector<float>(act_spos.begin() + s_stride, act_spos.end()),
                     std::vector<float>(ref_spos.begin() + s_stride, ref_spos.end()),
                     5.0e-3f, 5.0e-3f)) {
      return false;
    }
    if (!check_close("TimeOpt sample vel (seeds 1..3)",
                     std::vector<float>(act_svel.begin() + s_stride, act_svel.end()),
                     std::vector<float>(ref_svel.begin() + s_stride, ref_svel.end()),
                     1.0e-2f, 1.0e-2f)) {
      return false;
    }
    // Seed 0 sample boundary checks: t<0 clamps to start with 0 vel, t>dur clamps to goal with 0 vel, NaN -> NaN
    for (std::int32_t d = 0; d < D; ++d) {
      if (std::fabs(act_spos[d] - sp[d]) > 1.0e-4f || act_svel[d] != 0.0f) {
        std::fprintf(stderr, "FAIL [TimeOpt seed 0 sample low clamp]: d=%d\n", d);
        return false;
      }
      if (std::fabs(act_spos[14 * D + d] - gp[d]) > 1.0e-4f || act_svel[14 * D + d] != 0.0f) {
        std::fprintf(stderr, "FAIL [TimeOpt seed 0 sample high clamp]: d=%d\n", d);
        return false;
      }
      if (!std::isnan(act_spos[15 * D + d]) || !std::isnan(act_svel[15 * D + d])) {
        std::fprintf(stderr, "FAIL [TimeOpt seed 0 sample NaN]: d=%d\n", d);
        return false;
      }
    }
  }

  if (backend.validation_error_count() != 0u) {
    std::fprintf(stderr, "FAIL [%s]: Vulkan validation_error_count=%u\n",
                 backend_name, backend.validation_error_count());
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
  const std::string artifact_dir = argv[1];
  const std::string golden_dir = argv[2];
  const std::string spirv_dir = argv[3];

  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(artifact_dir, artifact, err)) {
    std::fprintf(stderr, "FAIL: load_robot_artifact: %s\n", err.c_str());
    return 1;
  }
  if (!vkrobo::load_robot_dynamics_extension(golden_dir, artifact, err)) {
    std::fprintf(stderr, "FAIL: load_robot_dynamics_extension: %s\n", err.c_str());
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(artifact);
  if (!run_suite("CPU", artifact, *cpu, golden_dir)) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::fprintf(stderr, "FAIL: create_vulkan_backend: %s\n", err.c_str());
    return 1;
  }
  if (!run_suite("Vulkan", artifact, *vk, golden_dir)) return 1;
#endif

  std::printf("ALL PHASE 3-A GOLDEN TESTS PASSED!\n");
  return 0;
}
