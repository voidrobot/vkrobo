// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Phase 4 Legacy Unit Tests — Logical 1:1 port of upstream cuRobo v0.9.0:
//   Suite 1: mpc_continuation_test.cu
//   Suite 2: mpc_shift_test.cpp
//   Suite 3: test_mpc_weights.py (C++ binary/policy checks)
//   Suite 4: mpc_test.cpp (all 8 test groups + FakeQuinticController closed-loop)
#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "fake_quintic_controller.h"
#include "vkrobo/artifact.h"
#include "vkrobo/attachment.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_optimization.h"

namespace {

using vkrobo_mpc_test::DOF;
using vkrobo_mpc_test::FakeQuinticController;
using vkrobo_mpc_test::Joints;
using vkrobo_mpc_test::State;

#define REQUIRE(cond, msg)                                                                \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n";    \
      return false;                                                                       \
    }                                                                                     \
  } while (0)

template <typename T>
std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open: " + path);
  const auto sz = f.tellg();
  f.seekg(0);
  std::vector<T> out(static_cast<std::size_t>(sz) / sizeof(T));
  if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
    throw std::runtime_error("Failed to read: " + path);
  }
  return out;
}

float max_abs_diff(const Joints& a, const Joints& b) {
  float m = 0.0f;
  for (int i = 0; i < DOF; ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

float max_abs_val(const Joints& a) {
  float m = 0.0f;
  for (int i = 0; i < DOF; ++i) m = std::max(m, std::abs(a[i]));
  return m;
}

std::array<float, 3> compute_fk_pos(vkrobo::ComputeBackend& backend, const Joints& q) {
  std::vector<float> qv(q.begin(), q.end());
  vkrobo::KinematicsOutput out;
  std::string err;
  if (!backend.compute_kinematics(qv, 1, out, err)) {
    throw std::runtime_error("FK failed: " + err);
  }
  return {out.tool_positions[0], out.tool_positions[1], out.tool_positions[2]};
}

std::pair<std::array<float, 3>, std::array<float, 4>> compute_fk_pose(
    vkrobo::ComputeBackend& backend, const Joints& q) {
  std::vector<float> qv(q.begin(), q.end());
  vkrobo::KinematicsOutput out;
  std::string err;
  if (!backend.compute_kinematics(qv, 1, out, err)) {
    throw std::runtime_error("FK failed: " + err);
  }
  return {{out.tool_positions[0], out.tool_positions[1], out.tool_positions[2]},
          {out.tool_quaternions_wxyz[0], out.tool_quaternions_wxyz[1],
           out.tool_quaternions_wxyz[2], out.tool_quaternions_wxyz[3]}};
}

bool validate_controller_window(
    vkrobo::MpcController& mpc,
    const FakeQuinticController& ctrl,
    float duration) {
  const auto info = mpc.info();
  const int steps = info.trajectory_steps;
  const float window = 0.004f * static_cast<float>(steps - 1);  // 0.32s for 81 steps
  const float total = std::max(duration, 0.004f);
  std::vector<float> q(static_cast<std::size_t>(steps * DOF));
  std::vector<float> v(static_cast<std::size_t>(steps * DOF));
  std::vector<float> a(static_cast<std::size_t>(steps * DOF));
  std::vector<float> j(static_cast<std::size_t>(steps * DOF));

  for (float t0 = 0.0f; t0 < total - 1.0e-6f; t0 += window) {
    const float span = std::min(window, total - t0);
    const float dt = std::max(span / static_cast<float>(steps - 1), 1.0e-4f);
    for (int s = 0; s < steps; ++s) {
      const State st = ctrl.predict(t0 + static_cast<float>(s) * dt);
      for (int d = 0; d < DOF; ++d) {
        q[static_cast<std::size_t>(s * DOF + d)] = st.q[d];
        v[static_cast<std::size_t>(s * DOF + d)] = st.v[d];
        a[static_cast<std::size_t>(s * DOF + d)] = st.a[d];
        j[static_cast<std::size_t>(s * DOF + d)] = st.jerk[d];
      }
    }
    if (!mpc.validate_trajectory(q.data(), v.data(), a.data(), j.data(), dt)) {
      return false;
    }
  }
  return true;
}

// --- Suite 1: mpc_continuation_test.cu (8 combinations + negative control) ---
bool run_suite1_continuation(vkrobo::ComputeBackend& backend, const vkrobo::RobotArtifact& art) {
  constexpr int K = 16;
  constexpr int SHIFT = 4;
  constexpr int SPK = 4;
  constexpr int H = (K + 3 + 1) * SPK + 1;  // 81
  constexpr int HANDOFF = SHIFT * SPK;      // 16
  constexpr int OVERLAP = H - HANDOFF - 4 * SPK;  // 49
  const int D = art.num_dof;
  const std::array<float, 4> tols{2.0e-5f, 0.001f, 0.2f, 5.0f};

  std::vector<float> knots(static_cast<std::size_t>(K * D), 0.0f);
  std::vector<float> start_q(static_cast<std::size_t>(D), -2.6f);
  std::vector<float> goal_q(static_cast<std::size_t>(D), 0.0f);
  for (int k = 0; k < K; ++k) {
    const float val = -2.6f + 0.00002f * static_cast<float>(k * k * k);
    for (int d = 0; d < D; ++d) knots[static_cast<std::size_t>(k * D + d)] = val;
  }
  for (int d = 0; d < D; ++d) goal_q[static_cast<std::size_t>(d)] = knots[static_cast<std::size_t>((K - 1) * D + d)];

  std::vector<float> shifted(static_cast<std::size_t>(K * D), 0.0f);
  vkrobo::mpc_shift(knots.data(), shifted.data(), goal_q.data(), SHIFT, 1, K, D);

  std::vector<float> zero_d(static_cast<std::size_t>(D), 0.0f);
  std::vector<std::int32_t> zero_idx{0};
  vkrobo::BSplineForwardParams fp;
  fp.batch_size = 1;
  fp.num_knots = K;
  fp.degree = 3;
  fp.interpolation_steps = SPK;
  fp.padded_horizon = H;

  for (float dt : {0.025f, 0.00292936f}) {
    for (bool pinned : {false, true}) {
      for (bool preserve_jerk : {false, true}) {
        std::vector<float> dt_vec{dt};
        std::vector<std::uint32_t> imp{pinned ? 1u : 0u};
        vkrobo::BSplineForwardOutput orig, cont;
        std::string err;
        REQUIRE(backend.compute_bspline_forward(
                    knots, start_q, zero_d, zero_d, zero_d,
                    goal_q, zero_d, zero_d, zero_d,
                    zero_idx, zero_idx, dt_vec, imp, fp, orig, err),
                "orig bspline fwd failed");

        std::vector<float> hq(D), hv(D), ha(D), hj(D, 0.0f);
        for (int d = 0; d < D; ++d) {
          hq[d] = orig.position[static_cast<std::size_t>(HANDOFF * D + d)];
          hv[d] = orig.velocity[static_cast<std::size_t>(HANDOFF * D + d)];
          ha[d] = orig.acceleration[static_cast<std::size_t>(HANDOFF * D + d)];
          hj[d] = preserve_jerk ? orig.jerk[static_cast<std::size_t>(HANDOFF * D + d)] : 0.0f;
        }
        REQUIRE(backend.compute_bspline_forward(
                    shifted, hq, hv, ha, hj,
                    goal_q, zero_d, zero_d, zero_d,
                    zero_idx, zero_idx, dt_vec, imp, fp, cont, err),
                "shifted bspline fwd failed");

        std::array<float, 4> max_err{0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < OVERLAP; ++s) {
          const int os = (s + HANDOFF) * D;
          const int cs = s * D;
          REQUIRE(std::isfinite(cont.position[cs]) && std::isfinite(cont.velocity[cs]) &&
                      std::isfinite(cont.acceleration[cs]) && std::isfinite(cont.jerk[cs]),
                  "non-finite continuation");
          max_err[0] = std::max(max_err[0], std::abs(cont.position[cs] - orig.position[os]));
          max_err[1] = std::max(max_err[1], std::abs(cont.velocity[cs] - orig.velocity[os]));
          max_err[2] = std::max(max_err[2], std::abs(cont.acceleration[cs] - orig.acceleration[os]));
          max_err[3] = std::max(max_err[3], std::abs(cont.jerk[cs] - orig.jerk[os]));
        }
        if (preserve_jerk) {
          for (int t = 0; t < 4; ++t) {
            REQUIRE(max_err[t] <= tols[t], "continuation error exceeded tolerance");
          }
        } else if (dt < 0.01f) {
          REQUIRE(max_err[2] >= tols[2], "negative control: zero-jerk seam should break fast-dt acceleration");
        }
      }
    }
  }
  std::cout << "  [PASS] Suite 1: mpc_continuation_test (8 combos + negative control)\n";
  return true;
}

// --- Suite 2: mpc_shift_test.cpp (all helper kernels) ---
bool run_suite2_shift_helpers() {
  auto check_vec = [](const std::vector<float>& actual, const std::vector<float>& expected) -> bool {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 1.0e-5f) return false;
    }
    return true;
  };

  // Shift & tail
  const std::vector<float> in{1, 2, 3, 4, 5, 6};
  std::vector<float> goal{7, 8};
  std::vector<float> out(6, 0.0f);
  vkrobo::mpc_shift(in.data(), out.data(), goal.data(), 1, 1, 3, 2);
  REQUIRE(check_vec(out, {3, 4, 5, 6, 7, 8}), "shift=1 with goal");
  vkrobo::mpc_shift(in.data(), out.data(), nullptr, 1, 1, 3, 2);
  REQUIRE(check_vec(out, {3, 4, 5, 6, 0, 0}), "shift=1 null goal");
  vkrobo::mpc_shift(in.data(), out.data(), goal.data(), 100, 1, 3, 2);
  REQUIRE(check_vec(out, {7, 8, 7, 8, 7, 8}), "shift=100 clamp");
  vkrobo::mpc_shift(in.data(), out.data(), goal.data(), 0, 1, 3, 2);
  REQUIRE(check_vec(out, {1, 2, 3, 4, 5, 6}), "shift=0");

  vkrobo::mpc_tail(in.data(), goal.data(), 1u, 3, 2);
  REQUIRE(check_vec(goal, {7, 8}), "tail pinned=1 preserves goal");
  vkrobo::mpc_tail(in.data(), goal.data(), 0u, 3, 2);
  REQUIRE(check_vec(goal, {5, 6}), "tail pinned=0 overwrites with last knot");
  goal = {7, 8};
  vkrobo::mpc_tail(in.data(), goal.data(), 1u, 3, 2);
  REQUIRE(check_vec(goal, {7, 8}), "tail pinned=1 again");

  // Pose acceptance (steps=3, tools=2)
  std::vector<float> pos{1, 2, 3, 4, 5, 6};
  std::vector<float> rot{0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f};
  const std::vector<float> gpos{2, 3, 4, -1, 2, 3};
  std::vector<float> cur{
      2.003f, 3.004f, 4.03f, -0.97f, 2.003f, 3.004f,
      2.0f,   3.0f,   4.10f, -0.90f, 2.0f,   3.0f,
      2.006f, 3.0f,   4.3f,  -0.7f,  2.007f, 3.0f};
  const float s05 = std::sqrt(0.5f);
  const std::vector<float> gquat{1, 0, 0, 0, s05, 0, s05, 0};
  std::array<float, 3> dir{0, 0, 1};
  std::vector<std::int32_t> frames{1, 1};

  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 1u, 3, 2);
  REQUIRE(check_vec(pos, {0.005f, 0.005f, 0.0f, 0.0f, 0.006f, 0.007f}), "pose_acceptance goal-frame Z");
  REQUIRE(check_vec(rot, {0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f}), "pose_acceptance rotation unchanged");

  std::fill(pos.begin(), pos.end(), 100.0f);
  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 1u, 3, 2);
  REQUIRE(check_vec(pos, {0.005f, 0.005f, 0.0f, 0.0f, 0.006f, 0.007f}), "pose_acceptance overwrite 100s");

  frames = {0, 0};
  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 1u, 3, 2);
  REQUIRE(check_vec(pos, {0.005f, std::hypot(0.03f, 0.003f), 0.0f, 0.10f, 0.006f, std::hypot(0.3f, 0.007f)}),
          "pose_acceptance world-frame Z");

  dir = {1, 0, 0};
  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 1u, 3, 2);
  REQUIRE(check_vec(pos, {std::hypot(0.004f, 0.03f), 0.005f, 0.10f, 0.0f, 0.3f, 0.007f}),
          "pose_acceptance world-frame X");

  cur[0] = std::numeric_limits<float>::quiet_NaN();
  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 1u, 3, 2);
  REQUIRE(std::isinf(pos[0]) && pos[0] > 0.0f, "pose_acceptance NaN -> +inf");

  vkrobo::mpc_pose_acceptance(pos.data(), rot.data(), cur.data(), gpos.data(), gquat.data(), dir.data(), frames.data(), 0u, 3, 2);
  REQUIRE(check_vec(pos, {0, 0, 0, 0, 0, 0}) && check_vec(rot, {0, 0, 0, 0, 0, 0}), "pose_acceptance enforce=0");

  // Broadcast
  const std::vector<float> b_in{1, 2, 3};
  std::vector<float> b_out(12, 0.0f);
  vkrobo::mpc_broadcast(b_in.data(), b_out.data(), 3, 4);
  REQUIRE(check_vec(b_out, {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}), "broadcast 4 lanes");

  // Validate (4 lanes, steps=2, dof=1, num_spheres=1, max_disp=0.01)
  std::vector<float> q(8, 0.0f), v(8, 0.0f), a(8, 0.0f), j(8, 0.0f);
  std::vector<float> world(8, 0.0f), self(8, 0.0f);
  const std::vector<float> bounds{-1.0f, 1.0f};
  world[2] = 1.0f;  // lane 1 step 0
  a[5] = 2.0f;      // lane 2 step 1
  q[6] = std::numeric_limits<float>::quiet_NaN();  // lane 3 step 0
  std::vector<float> spheres(8 * 4, 0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    for (int st = 0; st < 2; ++st) {
      const int idx = (lane * 2 + st) * 4;
      spheres[idx + 0] = static_cast<float>(lane * 100);
      spheres[idx + 3] = 0.05f;
    }
  }
  std::vector<int> flags(4, 0);
  vkrobo::mpc_validate(
      q.data(), v.data(), a.data(), j.data(),
      bounds.data(), bounds.data(), bounds.data(), bounds.data(),
      world.data(), self.data(), spheres.data(), 1, 0.01f,
      flags.data(), 2, 1, 4);
  REQUIRE(flags[0] == 0 && flags[1] == 16 && flags[2] == 4 && flags[3] == 1, "validate 4-lane flags");

  // Rank
  std::vector<std::uint8_t> succ{1, 1, 1, 1};
  std::vector<float> costs{100.0f, 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f};
  std::vector<float> dts{0.025f, 0.00625f, 0.0125f, 0.02f};
  std::vector<float> ranks(4, 0.0f);
  vkrobo::mpc_rank(succ.data(), costs.data(), dts.data(), ranks.data(), 4);
  REQUIRE(succ[0] == 1 && succ[1] == 1 && succ[2] == 0 && succ[3] == 1, "rank valid flags");
  REQUIRE(std::isinf(ranks[2]) && ranks[0] == 0.025f && ranks[1] == 0.00625f && ranks[3] == 0.02f, "rank values");

  std::cout << "  [PASS] Suite 2: mpc_shift_test (shift/tail/pose_acceptance/broadcast/validate/rank)\n";
  return true;
}

// --- Suite 3: test_mpc_weights.py (C++ binary/policy checks) ---
bool run_suite3_weights(const std::string& p4_dir) {
  const auto w = vkrobo::load_mpc_weights_file(p4_dir + "/mpc_cost_weights.f32");
  REQUIRE(w.state_bound_weight[0] == 1000.0f && w.state_bound_weight[3] == 100.0f && w.state_bound_weight[4] == 0.0f,
          "weights bound");
  REQUIRE(w.state_regularization_weight[1] == 10000.0f && w.cspace_target_weight == 1000.0f &&
              w.world_collision_weight == 10000.0f && w.self_collision_weight == 100000.0f,
          "weights reg/target/coll");

  // Reject missing / truncated / negative files
  bool threw = false;
  try {
    (void)vkrobo::load_mpc_weights_file(p4_dir + "/nonexistent_weights.f32");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  REQUIRE(threw, "missing weights file must throw");

  const std::string bad_path = "/tmp/vkrobo_bad_mpc_weights.f32";
  {
    std::array<float, 19> bad{};
    bad[0] = -1.0f;
    std::ofstream f(bad_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bad.data()), sizeof(bad));
  }
  threw = false;
  try {
    (void)vkrobo::load_mpc_weights_file(bad_path);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  std::remove(bad_path.c_str());
  REQUIRE(threw, "negative weight must throw");

  std::cout << "  [PASS] Suite 3: mpc_weights binary & error guards\n";
  return true;
}

// --- Suite 4: mpc_test.cpp (end-to-end Franka MPC integration) ---
bool run_suite4_mpc_e2e(
    vkrobo::ComputeBackend& backend,
    const vkrobo::RobotArtifact& art,
    const std::string& tag) {
  std::cout << "  Running Suite 4 (mpc_test.cpp) on " << tag << "...\n";

  // Scene setup matching mpc_test.cpp:323-350
  vkrobo::SceneRuntime scene;
  const int vdim = 64;
  std::vector<float> esdf_clear(static_cast<std::size_t>(vdim * vdim * vdim), 2.0f);
  const auto esdf_clear_h = scene.add_voxel_grid({0.3f, 0.0f, 0.5f}, {1.0f, 0.0f, 0.0f, 0.0f}, vdim, vdim, vdim, 0.025f, esdf_clear);
  scene.set_enabled(esdf_clear_h, false);
  const auto blocker_h = scene.add_cuboid({10.0f, 10.0f, 10.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.08f, 0.08f, 0.08f});

  vkrobo::MotionPlanningConfig mp_cfg;
  mp_cfg.trajectory_optimization.num_seeds = 4;
  mp_cfg.trajectory_optimization.finetune_attempts = 0;
  mp_cfg.trajectory_optimization.enable_timeopt = false;
  mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
  mp_cfg.rrt.max_plans = 4;
  vkrobo::MotionPlanner planner(art, backend, mp_cfg, &scene);

  // 4a. check_lift_progress_with_path_validation (mpc_test.cpp:246-316)
  {
    const Joints stopped{0.448016f, 0.424049f, -0.286237f, -2.55736f, 0.828449f, 3.07415f, 0.154869f};
    const auto [start_pos, start_quat] = compute_fk_pose(backend, stopped);
    std::array<float, 3> goal_pos = start_pos;
    goal_pos[2] += 0.0104184f;

    vkrobo::MpcCartesianConfig ccfg;
    REQUIRE(ccfg.along_direction_weight == 1.0f && ccfg.constrain_path == true, "Cartesian defaults");

    vkrobo::MpcConfig mcfg;
    mcfg.trajectory_dt = 0.00496053f;
    vkrobo::MpcController mpc(planner, mcfg);
    const auto info = mpc.info();
    std::vector<float> seed(static_cast<std::size_t>(info.num_knots * DOF));
    for (int k = 0; k < info.num_knots; ++k) {
      std::copy_n(stopped.data(), DOF, seed.data() + k * DOF);
    }
    mpc.reset_cartesian(goal_pos.data(), start_quat.data(), seed.data(), ccfg);

    Joints cq = stopped, cv{}, ca{}, cj{};
    const int advance = 4 * (info.trajectory_steps - 1) / (info.num_knots + 4);
    float max_lat = 0.0f;
    for (int it = 0; it < 25; ++it) {
      const auto res = mpc.step(cq.data(), cv.data(), ca.data(), cj.data(), it ? 4 : 0);
      REQUIRE(res.feasible, "4a lift step feasible");
      mpc.accept();
      for (int d = 0; d < DOF; ++d) {
        cq[d] = res.position[advance * DOF + d];
        cv[d] = res.velocity[advance * DOF + d];
        ca[d] = res.acceleration[advance * DOF + d];
        cj[d] = res.jerk[advance * DOF + d];
      }
      const auto cur_p = compute_fk_pos(backend, cq);
      const float lat = std::hypot(cur_p[0] - start_pos[0], cur_p[1] - start_pos[1]);
      max_lat = std::max(max_lat, lat);
    }
    const auto end_p = compute_fk_pos(backend, cq);
    REQUIRE(std::abs(goal_pos[2] - end_p[2]) < 0.003f, "4a lift z progress");
    REQUIRE(max_lat < 0.005f, "4a lift lateral error < 5mm");
    REQUIRE(mpc.graph_capture_count() == 1, "4a graph_capture_count == 1");

    // Negative controls: lateral +0.02m and yaw 0.2 rad
    auto bad_pos = goal_pos;
    bad_pos[0] += 0.02f;
    mpc.update_cartesian_target(bad_pos.data(), start_quat.data());
    REQUIRE(!mpc.step(cq.data(), cv.data(), ca.data(), cj.data(), 4).feasible, "4a lateral +2cm rejected");

    const float c = std::cos(0.1f), s = std::sin(0.1f);
    std::array<float, 4> bad_q{
        c * start_quat[0] - s * start_quat[3],
        c * start_quat[1] - s * start_quat[2],
        c * start_quat[2] + s * start_quat[1],
        c * start_quat[3] + s * start_quat[0]};
    mpc.update_cartesian_target(goal_pos.data(), bad_q.data());
    REQUIRE(!mpc.step(cq.data(), cv.data(), ca.data(), cj.data(), 0).feasible, "4a yaw 0.2rad rejected");
    REQUIRE(mpc.graph_capture_count() == 1, "4a capture count unchanged");

    // Partial along_direction_weight in (0, 1) + direction_in_goal_frame = true
    vkrobo::MpcCartesianConfig partial_cfg;
    partial_cfg.direction = {0.0f, 0.0f, 1.0f};
    partial_cfg.direction_in_goal_frame = true;
    partial_cfg.along_direction_weight = 0.5f;
    partial_cfg.constrain_path = true;
    mpc.reset_cartesian(goal_pos.data(), start_quat.data(), seed.data(), partial_cfg);
    Joints zj{};
    auto rp = mpc.step(stopped.data(), zj.data(), zj.data(), zj.data(), 0);
    REQUIRE(rp.feasible && mpc.graph_capture_count() == 1, "4a partial along_direction_weight=0.5 feasible");
    std::cout << "    [PASS] 4a: lift progress + path validation + negative controls + partial weight\n";
  }

  // 4b. check_stationary_cartesian_recovery (mpc_test.cpp:195-244)
  {
    const Joints stopped{0.350124f, 0.51522f, -0.17277f, -2.56166f, 0.875876f, 3.03133f, 0.112436f};
    const auto [start_pos, start_quat] = compute_fk_pose(backend, stopped);
    std::array<float, 3> goal_pos = start_pos;
    goal_pos[2] += 0.005f;

    for (float dt : {0.00292936f, 0.00496348f, 0.01f, 0.025f}) {
      vkrobo::MpcConfig mcfg;
      mcfg.trajectory_dt = dt;
      vkrobo::MpcController mpc(planner, mcfg);
      const auto info = mpc.info();
      std::vector<float> seed(static_cast<std::size_t>(info.num_knots * DOF));
      for (int k = 0; k < info.num_knots; ++k) std::copy_n(stopped.data(), DOF, seed.data() + k * DOF);

      vkrobo::MpcCartesianConfig ccfg;
      ccfg.along_direction_weight = 1.0f;
      ccfg.constrain_path = false;
      mpc.reset_cartesian(goal_pos.data(), start_quat.data(), seed.data(), ccfg);

      Joints cq = stopped, cv{}, ca{}, cj{};
      const int advance = 4 * (info.trajectory_steps - 1) / (info.num_knots + 4);
      bool accepted = false;
      for (int it = 0; it < 20; ++it) {
        const auto res = mpc.step(cq.data(), cv.data(), ca.data(), cj.data(), accepted ? 4 : 0);
        if (res.feasible) {
          mpc.accept();
          accepted = true;
          for (int d = 0; d < DOF; ++d) {
            cq[d] = res.position[advance * DOF + d];
            cv[d] = res.velocity[advance * DOF + d];
            ca[d] = res.acceleration[advance * DOF + d];
            cj[d] = res.jerk[advance * DOF + d];
          }
        } else {
          accepted = false;
        }
      }
      const auto end_p = compute_fk_pos(backend, cq);
      const float dz = end_p[2] - start_pos[2];
      REQUIRE(std::abs(dz - 0.005f) < 0.0015f, "4b stationary cartesian recovery dz");
      REQUIRE(mpc.graph_capture_count() == 1, "4b capture count == 1");
    }
    std::cout << "    [PASS] 4b: stationary Cartesian recovery across 4 dts\n";
  }

  // 4c. Initial plan + early accept rejection (mpc_test.cpp:357-436)
  const Joints initial{0.0f, -1.3f, 0.0f, -2.5f, 0.0f, 1.5f, 0.8f};
  const Joints goal_q{0.4f, -0.5f, 0.3f, -1.7f, 0.2f, 1.4f, 0.6f};
  const auto [goal_xyz, goal_quat] = compute_fk_pose(backend, goal_q);
  const auto [start_xyz, start_quat] = compute_fk_pose(backend, initial);

  const auto pinfo = planner.info();
  std::vector<float> init_knots(static_cast<std::size_t>(pinfo.num_knots * DOF));
  std::vector<float> init_pos(static_cast<std::size_t>(pinfo.trajectory_steps * DOF));
  std::vector<float> init_vel(static_cast<std::size_t>(pinfo.trajectory_steps * DOF));
  std::vector<float> init_acc(static_cast<std::size_t>(pinfo.trajectory_steps * DOF));
  std::vector<float> init_jerk(static_cast<std::size_t>(pinfo.trajectory_steps * DOF));
  std::uint8_t planned = 0;
  float planned_dt = 0.025f;
  float planned_cost = 0.0f;
  float planned_coll = 0.0f;
  std::uint8_t planned_used_rrt = 0;
  std::int32_t planned_rrt_it = 0;
  std::int32_t planned_seed = -1;
  {
    vkrobo::MotionPlanningRequest req;
    req.start_position = initial.data();
    req.goal_position = goal_q.data();
    req.optimized_knots = init_knots.data();
    req.trajectory_position = init_pos.data();
    req.trajectory_velocity = init_vel.data();
    req.trajectory_acceleration = init_acc.data();
    req.trajectory_jerk = init_jerk.data();
    req.success = &planned;
    req.cost = &planned_cost;
    req.collision_cost = &planned_coll;
    req.trajectory_dt = &planned_dt;
    req.used_rrt = &planned_used_rrt;
    req.rrt_iterations = &planned_rrt_it;
    req.selected_seed = &planned_seed;
    std::string err;
    const bool ok = planner.plan(req, err);
    if (!ok || planned == 0) {
      std::cerr << "  4c plan failed: ok=" << ok << " planned=" << int(planned) << " err=" << err << "\n";
    }
    REQUIRE(ok && planned != 0, "4c initial plan succeeded");
  }

  vkrobo::MpcConfig mcfg;
  mcfg.trajectory_dt = planned_dt;
  vkrobo::MpcController mpc(planner, mcfg);
  {
    bool threw = false;
    try {
      mpc.accept();
    } catch (const std::logic_error&) {
      threw = true;
    }
    REQUIRE(threw, "4c early accept() must throw logic_error");
    std::cout << "    [PASS] 4c: initial plan + early accept rejection\n";
  }

  // 4d. 5 Closed-Loop FakeQuinticController Scenarios (mpc_test.cpp:446-544)
  const auto phase_timings = mpc.candidate_dts();
  const int spk = (pinfo.trajectory_steps - 1) / (pinfo.num_knots + 4);
  const float knot_dt = mcfg.trajectory_dt * static_cast<float>(spk);
  const float handoff = knot_dt;
  const float period = 4.0f * knot_dt;
  constexpr float STOP_TIME = 0.2f;

  // Build ESDF box helper at goal_xyz (half-extent 0.04)
  std::vector<float> esdf_blocked(static_cast<std::size_t>(vdim * vdim * vdim), 2.0f);
  for (int ix = 0; ix < vdim; ++ix) {
    const float wx = 0.3f + (static_cast<float>(ix) - 0.5f * vdim + 0.5f) * 0.025f;
    for (int iy = 0; iy < vdim; ++iy) {
      const float wy = 0.0f + (static_cast<float>(iy) - 0.5f * vdim + 0.5f) * 0.025f;
      for (int iz = 0; iz < vdim; ++iz) {
        const float wz = 0.5f + (static_cast<float>(iz) - 0.5f * vdim + 0.5f) * 0.025f;
        const float qx = std::abs(wx - goal_xyz[0]) - 0.04f;
        const float qy = std::abs(wy - goal_xyz[1]) - 0.04f;
        const float qz = std::abs(wz - goal_xyz[2]) - 0.04f;
        const float ox = std::max(qx, 0.0f), oy = std::max(qy, 0.0f), oz = std::max(qz, 0.0f);
        const float sdf = std::sqrt(ox * ox + oy * oy + oz * oz) + std::min(std::max({qx, qy, qz}), 0.0f);
        esdf_blocked[static_cast<std::size_t>((ix * vdim + iy) * vdim + iz)] = sdf;
      }
    }
  }

  const auto esdf_blocked_h = scene.add_voxel_grid({0.3f, 0.0f, 0.5f}, {1.0f, 0.0f, 0.0f, 0.0f}, vdim, vdim, vdim, 0.025f, esdf_blocked);
  scene.set_enabled(esdf_blocked_h, false);

  for (const std::string& scen : {"clear", "blocked_then_removed", "esdf_blocked_then_removed",
                                  "permanently_blocked", "late_results"}) {
    scene.update_pose(blocker_h, {10.0f, 10.0f, 10.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    scene.set_enabled(esdf_blocked_h, false);

    FakeQuinticController ctrl(initial);
    ctrl.accept(init_pos, init_vel, init_acc, mcfg.trajectory_dt, spk);
    mpc.reset(goal_q.data(), init_knots.data());

    float cur_period = period;
    float cur_handoff = handoff;
    int accepted = 0, rejected = 0;
    bool reached = false, stopped = false;
    bool previous_accepted = false;

    for (int tick = 0; tick < 80; ++tick) {
      if (scen == "blocked_then_removed") {
        if (tick == 1) scene.update_pose(blocker_h, goal_xyz, {1, 0, 0, 0});
        if (tick == 8) scene.update_pose(blocker_h, {10, 10, 10}, {1, 0, 0, 0});
      } else if (scen == "permanently_blocked") {
        if (tick == 1) scene.update_pose(blocker_h, goal_xyz, {1, 0, 0, 0});
      } else if (scen == "esdf_blocked_then_removed") {
        if (tick == 1) scene.set_enabled(esdf_blocked_h, true);
        if (tick == 8) scene.set_enabled(esdf_blocked_h, false);
      }

      REQUIRE(mpc.candidate_dts() == phase_timings, "4d candidate_dts immutable");
      const State ho = ctrl.predict(cur_handoff);
      const auto cand = mpc.step(
          ho.q.data(), ho.v.data(), ho.a.data(), ho.jerk.data(),
          tick == 0 ? 1 : (previous_accepted ? 4 : 0));

      const bool late = (scen == "late_results" && tick >= 2 && tick <= 5);
      REQUIRE(validate_controller_window(mpc, ctrl, cur_handoff), "4d outgoing prefix safe");
      ctrl.advance(cur_handoff);

      bool executable = false;
      FakeQuinticController replacement = ctrl;
      if (cand.feasible && !late) {
        const std::size_t last = static_cast<std::size_t>((pinfo.trajectory_steps - 1) * DOF);
        for (int d = 0; d < DOF; ++d) {
          REQUIRE(std::abs(cand.position[last + d] - goal_q[d]) < 1.0e-5f, "4d implicit goal pinned");
        }
        std::vector<float> cq(cand.position, cand.position + pinfo.trajectory_steps * DOF);
        std::vector<float> cv(cand.velocity, cand.velocity + pinfo.trajectory_steps * DOF);
        std::vector<float> ca(cand.acceleration, cand.acceleration + pinfo.trajectory_steps * DOF);
        replacement.accept(cq, cv, ca, cand.trajectory_dt, spk);
        executable = validate_controller_window(mpc, replacement, replacement.remaining());
      }
      if (executable) {
        ctrl = std::move(replacement);
        mpc.accept();
        cur_period = 16.0f * cand.trajectory_dt;
        cur_handoff = 4.0f * cand.trajectory_dt;
        ++accepted;
        previous_accepted = true;
      } else {
        previous_accepted = false;
        FakeQuinticController braking = ctrl;
        braking.decelerate(STOP_TIME);
        REQUIRE(validate_controller_window(mpc, braking, braking.remaining()), "4d braking trajectory safe");
        ctrl = std::move(braking);
        ++rejected;
      }
      REQUIRE(validate_controller_window(mpc, ctrl, cur_period - cur_handoff), "4d execution interval safe");

      ctrl.advance(cur_period - cur_handoff);
      const State now = ctrl.predict();
      if (ctrl.stopping() && max_abs_val(now.v) < 1.0e-4f) {
        stopped = true;
        if (scen == "permanently_blocked") break;
      }
      if (max_abs_diff(now.q, goal_q) < 0.005f && max_abs_val(now.v) < 0.01f) {
        reached = true;
        break;
      }
    }

    if (scen == "permanently_blocked") {
      if (!(stopped && !reached && rejected > 0)) {
        std::cerr << "  4d permanently_blocked: stopped=" << stopped << " reached=" << reached
                  << " acc=" << accepted << " rej=" << rejected << "\n";
      }
      REQUIRE(stopped && !reached && rejected > 0, "4d permanently_blocked must stop & reject");
    } else {
      if (!(accepted > 0 && reached)) {
        const State now = ctrl.predict();
        std::cerr << "  4d " << scen << ": acc=" << accepted << " rej=" << rejected
                  << " reached=" << reached << " err_q=" << max_abs_diff(now.q, goal_q)
                  << " max_v=" << max_abs_val(now.v) << "\n";
      }
      REQUIRE(accepted > 0 && reached, ("4d scenario reached: " + scen).c_str());
      if (scen != "clear") {
        REQUIRE(rejected > 0, ("4d scenario had rejections: " + scen).c_str());
      }
    }
  }
  scene.update_pose(blocker_h, {10, 10, 10}, {1, 0, 0, 0});
  scene.set_enabled(esdf_blocked_h, false);
  std::cout << "    [PASS] 4d: 5 closed-loop FakeQuinticController scenarios\n";

  // 4e. Shared attachment, braking collision, swept collision, NaN rejection (mpc_test.cpp:545-633)
  {
    FakeQuinticController hold(initial);
    REQUIRE(validate_controller_window(mpc, hold, 0.1f), "4e free hold validates");

    vkrobo::SphereAttachment big_att;
    big_att.link_name = "attached_object";
    big_att.spheres = {{0.0f, 0.0f, 0.0f, 1.0f}};
    planner.attach_object(big_att);
    REQUIRE(!validate_controller_window(mpc, hold, 0.1f), "4e r=1.0m attachment self-collision rejected");
    planner.detach_object("attached_object");
    REQUIRE(validate_controller_window(mpc, hold, 0.1f), "4e detached hold validates");

    // Obstacle inside stopping distance (mpc_test.cpp:560-590)
    {
      vkrobo::SphereAttachment tiny_att;
      tiny_att.link_name = "attached_object";
      tiny_att.spheres = {{0.0f, 0.0f, 0.0f, 0.002f}};
      planner.attach_object(tiny_att);
      planner.set_collision_mask(0u);
      planner.set_link_collision_mask("attached_object", 1u);

      FakeQuinticController moving(initial);
      moving.accept(init_pos, init_vel, init_acc, mcfg.trajectory_dt, spk);
      moving.advance(0.5f * moving.remaining());
      moving.decelerate(0.4f);
      const State brake_end = moving.predict(moving.remaining());
      const auto brake_xyz = compute_fk_pos(backend, brake_end.q);
      const auto brake_obs = scene.add_cuboid(brake_xyz, {1, 0, 0, 0}, {0.004f, 0.004f, 0.004f});
      REQUIRE(!validate_controller_window(mpc, moving, moving.remaining()),
              "4e obstacle inside stopping distance fails braking validation");
      scene.set_enabled(brake_obs, false);
      REQUIRE(validate_controller_window(mpc, moving, moving.remaining()),
              "4e disabling braking obstacle restores validation");

      // Endpoint-free & swept-collision isolation with tiny attachment (mpc_test.cpp:592-607)
      scene.update_pose(blocker_h, start_xyz, {1, 0, 0, 0});
      REQUIRE(!validate_controller_window(mpc, hold, 0.1f), "4e blocker at start fails hold");
      std::array<float, 3> iso_mid{
          0.5f * (start_xyz[0] + goal_xyz[0]),
          0.5f * (start_xyz[1] + goal_xyz[1]),
          0.5f * (start_xyz[2] + goal_xyz[2])};
      scene.update_pose(blocker_h, iso_mid, {1, 0, 0, 0});
      REQUIRE(validate_controller_window(mpc, hold, 0.1f), "4e start hold free with midpoint blocker");
      FakeQuinticController goal_hold(goal_q);
      REQUIRE(validate_controller_window(mpc, goal_hold, 0.1f), "4e goal hold free with midpoint blocker");
      scene.update_pose(blocker_h, {10, 10, 10}, {1, 0, 0, 0});

      // Step-function swept collision & large sphere displacement guard & NaN
      // Keep tiny_att + attached_object-only collision mask active (mpc_test.cpp:608-630)
      const int H = pinfo.trajectory_steps;
      std::vector<float> step_q(static_cast<std::size_t>(H * DOF)), zero_traj(static_cast<std::size_t>(H * DOF), 0.0f);
      for (int s = 0; s < H; ++s) {
        const Joints& src = (s < H / 2) ? initial : goal_q;
        std::copy_n(src.data(), DOF, step_q.data() + s * DOF);
      }
      scene.update_pose(blocker_h, iso_mid, {1, 0, 0, 0});
      REQUIRE(!mpc.validate_trajectory(step_q.data(), zero_traj.data(), zero_traj.data(), zero_traj.data(), 0.1f),
              "4e step-function rejected with midpoint blocker");
      scene.update_pose(blocker_h, {10, 10, 10}, {1, 0, 0, 0});
      REQUIRE(!mpc.validate_trajectory(step_q.data(), zero_traj.data(), zero_traj.data(), zero_traj.data(), 0.1f),
              "4e step-function rejected by large sphere displacement guard");

      std::vector<float> hold_q(static_cast<std::size_t>(H * DOF));
      for (int s = 0; s < H; ++s) std::copy_n(initial.data(), DOF, hold_q.data() + s * DOF);
      hold_q[0] = std::numeric_limits<float>::quiet_NaN();
      REQUIRE(!mpc.validate_trajectory(hold_q.data(), zero_traj.data(), zero_traj.data(), zero_traj.data(), 0.025f),
              "4e NaN trajectory rejected");

      planner.detach_object("attached_object");
      planner.set_collision_mask(0xFFFFFFFFu);
    }
    std::cout << "    [PASS] 4e: attachment, swept collision, displacement guard, NaN rejection\n";
  }

  // 4f. Relatch, NaN state recovery, Cartesian switch & C-space restore (mpc_test.cpp:635-734)
  {
    std::vector<float> hold_knots(static_cast<std::size_t>(pinfo.num_knots * DOF));
    for (int k = 0; k < pinfo.num_knots; ++k) std::copy_n(initial.data(), DOF, hold_knots.data() + k * DOF);
    Joints zero{};
    mpc.reset(initial.data(), hold_knots.data());
    auto r1 = mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0);
    REQUIRE(r1.feasible, "4f relatch feasible");
    const std::size_t last = static_cast<std::size_t>((pinfo.trajectory_steps - 1) * DOF);
    for (int d = 0; d < DOF; ++d) {
      REQUIRE(std::abs(r1.position[last + d] - initial[d]) < 1.0e-5f, "4f terminal == initial");
    }

    Joints nan_q = initial;
    nan_q[0] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!mpc.step(nan_q.data(), zero.data(), zero.data(), zero.data(), 0).feasible, "4f NaN state infeasible");
    bool threw = false;
    try {
      mpc.accept();
    } catch (const std::logic_error&) {
      threw = true;
    }
    REQUIRE(threw, "4f accept after NaN throws");

    mpc.reset(initial.data(), hold_knots.data());
    REQUIRE(mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0).feasible, "4f recovery after NaN");

    // Switch same instance to Cartesian, move z += 0.01, then restore C-space
    vkrobo::MpcCartesianConfig ccfg;
    ccfg.constrain_path = false;
    mpc.reset_cartesian(start_xyz.data(), start_quat.data(), hold_knots.data(), ccfg);
    REQUIRE(mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0).feasible, "4f Cartesian hold feasible");

    auto target_xyz = start_xyz;
    target_xyz[2] += 0.01f;
    mpc.update_cartesian_target(target_xyz.data(), start_quat.data());
    Joints cq = initial, cv{}, ca{}, cj{};
    const int adv = 4 * spk;
    for (int it = 0; it < 20; ++it) {
      auto rc = mpc.step(cq.data(), cv.data(), ca.data(), cj.data(), it == 0 ? 0 : 4);
      if (rc.feasible) {
        mpc.accept();
        for (int d = 0; d < DOF; ++d) {
          cq[d] = rc.position[adv * DOF + d];
          cv[d] = rc.velocity[adv * DOF + d];
          ca[d] = rc.acceleration[adv * DOF + d];
          cj[d] = rc.jerk[adv * DOF + d];
        }
      }
    }
    const auto end_xyz = compute_fk_pos(backend, cq);
    const float ep_change = std::sqrt(
        (end_xyz[0] - start_xyz[0]) * (end_xyz[0] - start_xyz[0]) +
        (end_xyz[1] - start_xyz[1]) * (end_xyz[1] - start_xyz[1]) +
        (end_xyz[2] - start_xyz[2]) * (end_xyz[2] - start_xyz[2]));
    REQUIRE(ep_change > 1.0e-3f, "4f Cartesian endpoint moved > 1mm");
    const float pos_err = std::sqrt(
        (end_xyz[0] - target_xyz[0]) * (end_xyz[0] - target_xyz[0]) +
        (end_xyz[1] - target_xyz[1]) * (end_xyz[1] - target_xyz[1]) +
        (end_xyz[2] - target_xyz[2]) * (end_xyz[2] - target_xyz[2]));
    REQUIRE(pos_err < 0.005f, "4f Cartesian z+=0.01 tracking < 5mm");

    // Stale Cartesian target + restore C-space
    auto stale_xyz = start_xyz;
    stale_xyz[2] += 1.0f;
    mpc.update_cartesian_target(stale_xyz.data(), start_quat.data());
    mpc.reset(initial.data(), hold_knots.data());
    auto r_rest = mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0);
    REQUIRE(r_rest.feasible, "4f C-space restore feasible");
    for (int d = 0; d < DOF; ++d) {
      REQUIRE(std::abs(r_rest.position[last + d] - initial[d]) < 1.0e-5f, "4f C-space terminal restored");
    }
    std::cout << "    [PASS] 4f: relatch, NaN recovery, Cartesian<->C-space switch\n";
  }

  // 4g. update_dt, fresh-solver parity, out-of-range guards, timing grid (mpc_test.cpp:735-851)
  {
    const float matching_dt = mcfg.trajectory_dt * 0.8f;
    mpc.update_dt(matching_dt);
    Joints zero{};
    bool threw = false;
    try {
      (void)mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0);
    } catch (const std::logic_error&) {
      threw = true;
    }
    REQUIRE(threw, "4g step before reset after update_dt throws logic_error");

    vkrobo::MpcConfig fresh_cfg = mcfg;
    fresh_cfg.trajectory_dt = matching_dt;
    vkrobo::MpcController fresh(planner, fresh_cfg);

    Joints timing_goal = initial;
    timing_goal[0] += 0.05f;
    std::vector<float> hold_knots(static_cast<std::size_t>(pinfo.num_knots * DOF));
    for (int k = 0; k < pinfo.num_knots; ++k) std::copy_n(initial.data(), DOF, hold_knots.data() + k * DOF);
    mpc.reset(timing_goal.data(), hold_knots.data());
    fresh.reset(timing_goal.data(), hold_knots.data());

    for (int bad_shift : {-1, pinfo.num_knots + 1}) {
      threw = false;
      try {
        (void)mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), bad_shift);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE(threw, "4g invalid shift throws invalid_argument");
    }

    for (int elapsed : {0, 2}) {
      auto ra = mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), elapsed);
      auto rb = fresh.step(initial.data(), zero.data(), zero.data(), zero.data(), elapsed);
      REQUIRE(ra.feasible == rb.feasible, "4g fresh parity feasible");
      if (ra.feasible) {
        REQUIRE(std::abs(ra.cost - rb.cost) < 1.0e-3f * (1.0f + std::abs(rb.cost)), "4g fresh parity cost");
        for (int i = 0; i < pinfo.trajectory_steps * DOF; ++i) {
          REQUIRE(std::abs(ra.position[i] - rb.position[i]) < 1.0e-4f, "4g fresh parity q");
          REQUIRE(std::abs(ra.velocity[i] - rb.velocity[i]) < 1.0e-3f * (1.0f + std::abs(rb.velocity[i])), "4g fresh parity v");
          REQUIRE(std::abs(ra.acceleration[i] - rb.acceleration[i]) < 1.0e-3f * (1.0f + std::abs(rb.acceleration[i])), "4g fresh parity a");
          REQUIRE(std::abs(ra.jerk[i] - rb.jerk[i]) < 1.0e-3f * (1.0f + std::abs(rb.jerk[i])), "4g fresh parity j");
        }
        mpc.accept();
        fresh.accept();
      }
    }

    // Invalid dts
    for (float bad_dt : {0.0f, -1.0f, 0.05f, 1000.0f, std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN()}) {
      threw = false;
      try {
        mpc.update_dt(bad_dt);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      REQUIRE(threw, "4g invalid dt throws invalid_argument");
    }
    REQUIRE(mpc.graph_capture_count() == 1, "4g capture count == 1");

    // Timing grid geometry checks
    const auto t0 = mpc.candidate_dts();
    REQUIRE(std::abs(t0[0] - matching_dt) < 1.0e-6f && std::abs(t0[3] - 0.025f) < 1.0e-6f, "4g grid endpoints");
    const float r0 = t0[1] / t0[0];
    REQUIRE(std::abs(t0[2] / t0[1] - r0) < 1.0e-5f && std::abs(t0[3] / t0[2] - r0) < 1.0e-5f, "4g geometric ratio");

    mpc.update_dt(0.002f);
    REQUIRE(std::abs(mpc.candidate_dts()[0] - 0.0025f) < 1.0e-6f, "4g 10ms knot floor clamp");

    mpc.update_dt(0.0375f);
    const auto slow_timings = mpc.candidate_dts();
    REQUIRE(std::abs(slow_timings[0] - 0.0375f) < 1.0e-6f && std::abs(slow_timings[3] - 0.075f) < 1.0e-6f,
            "4g slow 2x grid");
    bool threw_buf = false;
    try {
      mpc.update_dt(0.05f);
    } catch (const std::invalid_argument& e) {
      threw_buf = (std::string(e.what()).find("validation buffer") != std::string::npos);
    }
    REQUIRE(threw_buf, "4g 0.05s exceeds validation buffer");
    REQUIRE(mpc.candidate_dts() == slow_timings, "4g failed update_dt preserves candidate_dts");

    // Slow 0.0375s stationary hold execution + fresh candidate_dts parity (mpc_test.cpp:828-850)
    mpc.reset(initial.data(), hold_knots.data());
    auto r_slow = mpc.step(initial.data(), zero.data(), zero.data(), zero.data(), 0);
    REQUIRE(r_slow.feasible && std::abs(r_slow.trajectory_dt - 0.0375f) < 1.0e-6f, "4g slow hold feasible at 0.0375s");
    REQUIRE(mpc.validate_trajectory(r_slow.position, r_slow.velocity, r_slow.acceleration, r_slow.jerk, r_slow.trajectory_dt),
            "4g slow hold validates");
    REQUIRE(mpc.graph_capture_count() == 1, "4g slow hold capture count == 1");
    vkrobo::MpcConfig slow_cfg = mcfg;
    slow_cfg.trajectory_dt = 0.0375f;
    vkrobo::MpcController slow_fresh(planner, slow_cfg);
    REQUIRE(slow_fresh.candidate_dts() == slow_timings, "4g slow_fresh candidate_dts match");
    std::cout << "    [PASS] 4g: update_dt, fresh parity, timing grid, validation buffer guard, slow hold\n";
  }

  // 4h. check_moving_dt_batch (speed in {0.25, 0.5, 1.0}, idempotence without accept)
  for (float speed : {0.25f, 0.5f, 1.0f}) {
    FakeQuinticController ctrl(initial);
    const float scaled_dt = std::min(mcfg.trajectory_dt / speed, 0.0375f);
    const float eff_speed = mcfg.trajectory_dt / scaled_dt;
    std::vector<float> sv = init_vel, sa = init_acc;
    for (float& x : sv) x *= eff_speed;
    for (float& x : sa) x *= eff_speed * eff_speed;
    ctrl.accept(init_pos, sv, sa, scaled_dt, spk);
    const State pred = ctrl.predict(4.0f * static_cast<float>(spk) * scaled_dt);
    float max_pred_v = 0.0f;
    for (float v : pred.v) max_pred_v = std::max(max_pred_v, std::abs(v));
    REQUIRE(max_pred_v > 0.01f, "4h predicted state must be moving (mpc_test.cpp:138)");

    vkrobo::MpcConfig scfg = mcfg;
    scfg.trajectory_dt = scaled_dt;
    vkrobo::MpcController smpc(planner, scfg);
    std::vector<float> flat_seed(static_cast<std::size_t>(pinfo.num_knots * DOF));
    for (int k = 0; k < pinfo.num_knots; ++k) std::copy_n(pred.q.data(), DOF, flat_seed.data() + k * DOF);
    smpc.reset(goal_q.data(), flat_seed.data());

    const auto r1 = smpc.step(pred.q.data(), pred.v.data(), pred.a.data(), pred.jerk.data(), 0);
    std::vector<float> q1;
    if (r1.feasible) q1.assign(r1.position, r1.position + pinfo.trajectory_steps * DOF);
    // Repeated step without accept must be identical (no warm-start leak)
    const auto r2 = smpc.step(pred.q.data(), pred.v.data(), pred.a.data(), pred.jerk.data(), 0);
    REQUIRE(r1.feasible && r2.feasible && r1.selected_candidate == r2.selected_candidate,
            "4h moving dt batch feasible & idempotent without accept");
    for (std::size_t i = 0; i < q1.size(); ++i) {
      REQUIRE(std::abs(q1[i] - r2.position[i]) < 1.0e-5f, "4h no warm-start leak");
    }
    ctrl.seek(4.0f * static_cast<float>(spk) * scaled_dt);
    std::vector<float> v2(r2.velocity, r2.velocity + pinfo.trajectory_steps * DOF);
    std::vector<float> a2(r2.acceleration, r2.acceleration + pinfo.trajectory_steps * DOF);
    ctrl.accept(q1, v2, a2, r2.trajectory_dt, spk);
    REQUIRE(validate_controller_window(smpc, ctrl, ctrl.remaining()), "4h retimed quintic validates");
    ctrl.advance(ctrl.remaining());
    REQUIRE(max_abs_diff(ctrl.predict().q, goal_q) < 1.0e-4f, "4h endpoint reaches goal < 1e-4");
    smpc.accept();
    REQUIRE(smpc.graph_capture_count() == 1, "4h capture count == 1");
  }
  std::cout << "    [PASS] 4h: check_moving_dt_batch (3 speeds + idempotence)\n";

  REQUIRE(backend.validation_error_count() == 0u, "Vulkan validation errors == 0");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  REQUIRE(!vkrobo::TrajectoryOptimizationConfig{}.line_search_backtracking,
          "TrajectoryOptimizationConfig::line_search_backtracking defaults to false");
  std::cout << std::unitbuf;
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <robot_artifact_dir> <phase3a_golden_dir> <phase4_golden_dir> <spirv_dir>\n";
    return 1;
  }
  const std::string art_dir = argv[1];
  const std::string p3a_dir = argv[2];
  const std::string p4_dir = argv[3];
  const std::string spirv_dir = argv[4];

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(art_dir, art, err)) {
    std::cerr << "load_robot_artifact failed: " << err << "\n";
    return 1;
  }
  art.joint_position_bounds = load_bin<float>(p3a_dir + "/joint_position_bounds.bin");
  art.joint_velocity_bounds = load_bin<float>(p3a_dir + "/joint_velocity_bounds.bin");
  art.joint_acceleration_bounds = load_bin<float>(p3a_dir + "/joint_acceleration_bounds.bin");
  art.joint_jerk_bounds = load_bin<float>(p3a_dir + "/joint_jerk_bounds.bin");
  art.joint_effort_bounds = load_bin<float>(p3a_dir + "/joint_effort_bounds.bin");
  art.link_masses_com = load_bin<float>(p3a_dir + "/link_masses_com.bin");
  art.link_inertias = load_bin<float>(p3a_dir + "/link_inertias.bin");
  art.has_dynamics = true;

  if (vkrobo::InverseKinematicsConfig{}.line_search_backtracking ||
      !vkrobo::MpcConfig{}.line_search_backtracking) {
    std::cerr << "[FAIL] backtracking defaults mismatch\n";
    return 1;
  }
  if (!run_suite2_shift_helpers()) return 1;
  if (!run_suite3_weights(p4_dir)) return 1;

  auto cpu = vkrobo::create_cpu_backend(art);
  if (!run_suite1_continuation(*cpu, art)) return 1;
  if (!run_suite4_mpc_e2e(*cpu, art, "CPU")) return 1;

  auto vk = vkrobo::create_vulkan_backend(art, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!run_suite1_continuation(*vk, art)) return 1;
  if (!run_suite4_mpc_e2e(*vk, art, "Vulkan")) return 1;

  std::cout << "\n[PASS] Phase 4 Legacy Unit Tests PASSED (CPU + Vulkan, 0 validation errors).\n";
  return 0;
}
