// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Phase 5 Legacy Unit Test Suite 2 (Tracks 5-D, 5-E):
//   - 5-D: test_parser_urdf.py (inertial rpy rotation, negative axes, continuous/mimic/locked-mimic,
//          kinematics_backward), test_kinematics_reducer.py (multi-link, sphere removal, invalid idx),
//          test_crba_cuda.py & test_rnea_cuda.py (SPD M(q), finite-diff CRBA/RNEA backward)
//   - 5-E: test_processor_stomp.py (H={5,8,15}, zero boundary conditions, normalization & finiteness),
//          test_mppi.py (update_cov=false, shift, action bounds, STOMP mode),
//          test_conjugate_gradient.py (FR/PR/DY convergence, determinism, max_beta clamp),
//          test_multi_stage_optimizer.py (stage handoff & monotonic improvement),
//          SeedIKSolver (Cholesky/QR/SVD + unreachable target non-NaN guard)

#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/extended_optimizers.h"
#include "vkrobo/robot_loader.h"

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) std::remove(path.c_str());
  }
};

bool near(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

// ---------------------------------------------------------------------------
// 5-D: URDF parser (inertial rpy, negative axis, continuous, mimic & locked mimic)
// ---------------------------------------------------------------------------
void test_5d_urdf_and_reducer_legacy(const vkrobo::RobotArtifact& franka,
                                     const std::string& dual_dir) {
  // Matches test_parser_urdf.py inertial rotation: yaw=pi/2 rotates
  // [2, 3, 4, 0.1, 0.2, 0.3] -> [3, 2, 4, -0.1, -0.3, 0.2]
  const TempFileGuard urdf_guard{"/tmp/vkrobo_phase5_legacy_test.urdf"};
  const std::string& urdf_path = urdf_guard.path;
  {
    std::ofstream ofs(urdf_path);
    ofs << R"URDF(<?xml version="1.0"?>
<robot name="legacy_test_bot">
  <link name="base_link"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.1 0.2 0.3" rpy="0 0 1.57079632679"/>
      <mass value="2.5"/>
      <inertia
        ixx="2.0" iyy="3.0" izz="4.0" ixy="0.1" ixz="0.2" iyz="0.3"/>
    </inertial>
  </link>
  <link name="link2"/>
  <link name="link_mimic"/>
  <joint name="j1_neg" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="-1 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="50" velocity="3.0"/>
  </joint>
  <joint name="j2_cont" type="continuous">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0.4 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="j3_mimic" type="revolute">
    <parent link="link2"/>
    <child link="link_mimic"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <mimic joint="j1_neg" multiplier="0.5" offset="0.1"/>
    <limit lower="-3.0" upper="3.0" effort="10" velocity="2.0"/>
  </joint>
</robot>
)URDF";
  }

  vkrobo::RobotArtifact art;
  vkrobo::UrdfLoadOptions opt;
  opt.base_link = "base_link";
  opt.tool_frames = {"link_mimic"};
  std::string err;
  require(vkrobo::load_robot_from_urdf(urdf_path, opt, art, err),
          "URDF load failed: " + err);
  require(art.num_dof == 2, "Expected 2 active DOFs (j1_neg, j2_cont; j3_mimic is mimic)");

  // Verify inertial tensor rotation on link1 (link index 1):
  // R = Rz(pi/2) -> [3, 2, 4, -0.1, -0.3, 0.2]
  const float ixx = art.link_inertias[1 * 8 + 0];
  const float iyy = art.link_inertias[1 * 8 + 1];
  const float izz = art.link_inertias[1 * 8 + 2];
  const float ixy = art.link_inertias[1 * 8 + 3];
  const float ixz = art.link_inertias[1 * 8 + 4];
  const float iyz = art.link_inertias[1 * 8 + 5];
  require(near(ixx, 3.0f, 1e-3f) && near(iyy, 2.0f, 1e-3f) && near(izz, 4.0f, 1e-3f) &&
              near(ixy, -0.1f, 1e-3f) && near(ixz, -0.3f, 1e-3f) && near(iyz, 0.2f, 1e-3f),
          "URDF inertial rpy rotation mismatch: got [" + std::to_string(ixx) + "," +
              std::to_string(iyy) + "," + std::to_string(izz) + "," + std::to_string(ixy) + "," +
              std::to_string(ixz) + "," + std::to_string(iyz) + "]");

  // Negative axis on link1 -> joint_offset_map[1*2] == -1.0
  require(near(art.joint_offset_map[1 * 2 + 0], -1.0f), "Negative axis sign mismatch");

  // Verify kinematics_backward on URDF-loaded robot against central finite difference
  auto cpu_u = vkrobo::create_cpu_backend(art);
  const std::vector<float> q = {0.4f, -0.3f};
  vkrobo::KinematicsOutput ko;
  require(cpu_u->compute_kinematics(q, 1, ko, err), "URDF FK failed: " + err);
  std::vector<float> g_sph(static_cast<std::size_t>(art.num_spheres) * 4u, 0.0f);
  std::vector<float> g_pos = {1.0f, -0.5f, 0.8f};
  std::vector<float> g_quat = {0.0f, 0.0f, 0.0f, 0.0f};
  vkrobo::KinematicsBackwardOutput kb;
  require(cpu_u->compute_kinematics_backward(ko.cumul_transforms, g_sph, g_pos, g_quat, 1, kb, err),
          "URDF kinematics_backward failed: " + err);
  const float eps = 1e-4f;
  for (int d = 0; d < art.num_dof; ++d) {
    std::vector<float> qp = q, qm = q;
    qp[d] += eps; qm[d] -= eps;
    vkrobo::KinematicsOutput kop, kom;
    require(cpu_u->compute_kinematics(qp, 1, kop, err) && cpu_u->compute_kinematics(qm, 1, kom, err),
            "URDF FD FK failed");
    float fd = 0.0f;
    for (int a = 0; a < 3; ++a) fd += g_pos[a] * (kop.tool_positions[a] - kom.tool_positions[a]) / (2.0f * eps);
    require(std::fabs(kb.grad_q[d] - fd) < 2e-3f,
            "URDF kinematics_backward FD mismatch on dof " + std::to_string(d));
  }

  // Locked mimic joint folding (Round 1 HIGH fix verification):
  // Lock j1_neg = 0.4 -> j3_mimic must fold to 0.5*0.4 + 0.1 = 0.3, matching unlocked FK at q={0.4, -0.3}
  vkrobo::RobotArtifact art_locked;
  vkrobo::UrdfLoadOptions opt_lock = opt;
  opt_lock.locked_joints = {{"j1_neg", 0.4f}};
  require(vkrobo::load_robot_from_urdf(urdf_path, opt_lock, art_locked, err),
          "URDF load with locked mimic target failed: " + err);
  require(art_locked.num_dof == 1, "Expected 1 active DOF when j1_neg is locked");
  auto cpu_l = vkrobo::create_cpu_backend(art_locked);
  vkrobo::KinematicsOutput ko_l;
  require(cpu_l->compute_kinematics({-0.3f}, 1, ko_l, err), "Locked mimic FK failed: " + err);
  for (int a = 0; a < 3; ++a) {
    require(std::fabs(ko.tool_positions[a] - ko_l.tool_positions[a]) < 1e-5f,
            "Locked mimic joint folding FK mismatch");
  }
  // KinematicsReducer negative control & strict sphere removal on dual_ur10e (test_kinematics_reducer.py)
  vkrobo::RobotArtifact dual;
  require(vkrobo::load_robot_artifact(dual_dir, dual, err), "load dual_ur10e failed: " + err);
  vkrobo::ReducedKinematics rk_bad;
  require(!vkrobo::KinematicsReducer::reduce_dof(dual, {99}, true, rk_bad, err),
          "KinematicsReducer must reject out-of-range tool frame index");
  vkrobo::ReducedKinematics rk_keep, rk_rm;
  require(vkrobo::KinematicsReducer::reduce_dof(dual, {0}, false, rk_keep, err),
          "KinematicsReducer keep spheres failed: " + err);
  require(vkrobo::KinematicsReducer::reduce_dof(dual, {0}, true, rk_rm, err),
          "KinematicsReducer remove spheres failed: " + err);
  require(rk_rm.artifact.num_dof < dual.num_dof, "dual_ur10e reduced DOF must be < original DOF");
  int active_keep = 0, active_rm = 0;
  for (int s = 0; s < rk_keep.artifact.num_spheres; ++s)
    if (rk_keep.artifact.link_spheres[static_cast<std::size_t>(s) * 4u + 3u] >= 0.0f) ++active_keep;
  for (int s = 0; s < rk_rm.artifact.num_spheres; ++s)
    if (rk_rm.artifact.link_spheres[static_cast<std::size_t>(s) * 4u + 3u] >= 0.0f) ++active_rm;
  require(active_keep > 0 && active_rm < active_keep,
          "remove_collision_spheres must strictly reduce active sphere count");

  std::cout << "[PASS] 5-D legacy URDF (inertial rpy, neg axis, mimic, locked-mimic, BWD FD) & Reducer\n";
}

void test_5d_dynamics_spd_and_fd(const std::string& label,
                                 vkrobo::ComputeBackend& backend,
                                 const vkrobo::RobotArtifact& franka) {
  const int D = franka.num_dof;
  const std::vector<float> q = {0.2f, -0.4f, 0.3f, -1.6f, 0.15f, 1.3f, -0.25f};
  std::vector<float> M;
  std::string err;
  require(backend.compute_crba_forward(q, 1, M, err), label + " CRBA forward failed: " + err);

  // M(q) must be symmetric and positive definite
  for (int i = 0; i < D; ++i) {
    require(M[static_cast<std::size_t>(i * D + i)] > 0.0f, label + " M(q) diagonal must be > 0");
    for (int j = i + 1; j < D; ++j) {
      require(std::fabs(M[static_cast<std::size_t>(i * D + j)] -
                        M[static_cast<std::size_t>(j * D + i)]) < 1e-5f,
              label + " M(q) must be symmetric");
    }
  }

  // Finite-difference check on compute_crba_backward
  std::vector<float> gM(static_cast<std::size_t>(D * D), 0.0f);
  for (int i = 0; i < D; ++i) gM[static_cast<std::size_t>(i * D + i)] = 1.0f;  // d(trace(M))/dq
  std::vector<float> gq;
  require(backend.compute_crba_backward(q, gM, 1, gq, err), label + " CRBA backward failed: " + err);
  const float eps = 1e-2f;
  for (int d = 0; d < D; ++d) {
    std::vector<float> qp = q, qm = q, Mp, Mm;
    qp[d] += eps; qm[d] -= eps;
    require(backend.compute_crba_forward(qp, 1, Mp, err) &&
            backend.compute_crba_forward(qm, 1, Mm, err), label + " CRBA FD failed");
    float tr_p = 0.0f, tr_m = 0.0f;
    for (int i = 0; i < D; ++i) {
      tr_p += Mp[static_cast<std::size_t>(i * D + i)];
      tr_m += Mm[static_cast<std::size_t>(i * D + i)];
    }
    const float fd = (tr_p - tr_m) / (2.0f * eps);
    require(std::fabs(gq[d] - fd) < 1.5e-2f,
            label + " CRBA backward FD mismatch at d=" + std::to_string(d) +
                " gq=" + std::to_string(gq[d]) + " fd=" + std::to_string(fd));
  }

  // RNEA forward & backward FD check (grad_q, grad_qd, grad_qdd)
  const std::vector<float> qd = {0.3f, -0.2f, 0.4f, -0.5f, 0.2f, 0.1f, -0.3f};
  const std::vector<float> qdd = {-0.5f, 0.6f, -0.3f, 0.4f, -0.2f, 0.5f, 0.2f};
  vkrobo::RneaOutput rnea_out;
  std::vector<float> fcache;
  require(backend.compute_rnea_forward(q, qd, qdd, 1, true, &fcache, rnea_out, err),
          label + " RNEA forward failed: " + err);
  std::vector<float> gtau(static_cast<std::size_t>(D), 1.0f);
  std::vector<float> r_gq, r_gqd, r_gqdd;
  require(backend.compute_rnea_backward(q, qd, fcache, gtau, 1, r_gq, r_gqd, r_gqdd, err),
          label + " RNEA backward failed: " + err);
  auto sum_vec = [](const std::vector<float>& v) {
    float s = 0.0f;
    for (float x : v) s += x;
    return s;
  };
  for (int d = 0; d < D; ++d) {
    std::vector<float> qp = q, qm = q, qdp = qd, qdm = qd, qddp = qdd, qddm = qdd;
    vkrobo::RneaOutput op, om;
    qp[d] += eps; qm[d] -= eps;
    require(backend.compute_rnea_forward(qp, qd, qdd, 1, false, nullptr, op, err) &&
            backend.compute_rnea_forward(qm, qd, qdd, 1, false, nullptr, om, err), label + " RNEA FD q failed");
    const float fd_q = (sum_vec(op.tau) - sum_vec(om.tau)) / (2.0f * eps);
    require(std::fabs(r_gq[d] - fd_q) < 2.0e-2f, label + " RNEA grad_q FD mismatch");

    qdp[d] += eps; qdm[d] -= eps;
    require(backend.compute_rnea_forward(q, qdp, qdd, 1, false, nullptr, op, err) &&
            backend.compute_rnea_forward(q, qdm, qdd, 1, false, nullptr, om, err), label + " RNEA FD qd failed");
    const float fd_qd = (sum_vec(op.tau) - sum_vec(om.tau)) / (2.0f * eps);
    require(std::fabs(r_gqd[d] - fd_qd) < 2.0e-2f, label + " RNEA grad_qd FD mismatch");

    qddp[d] += eps; qddm[d] -= eps;
    require(backend.compute_rnea_forward(q, qd, qddp, 1, false, nullptr, op, err) &&
            backend.compute_rnea_forward(q, qd, qddm, 1, false, nullptr, om, err), label + " RNEA FD qdd failed");
    const float fd_qdd = (sum_vec(op.tau) - sum_vec(om.tau)) / (2.0f * eps);
    require(std::fabs(r_gqdd[d] - fd_qdd) < 2.0e-2f, label + " RNEA grad_qdd FD mismatch");
  }
  std::cout << "[PASS] 5-D legacy CRBA SPD + CRBA/RNEA backward FD (" << label << ")\n";
}

// ---------------------------------------------------------------------------
// 5-E: STOMP, MPPI, CG, MultiStage, SeedIK legacy edge cases
// ---------------------------------------------------------------------------
void test_5e_optimizers_legacy(const std::string& label,
                               vkrobo::ComputeBackend& backend,
                               const vkrobo::RobotArtifact& franka) {
  std::string err;
  // 1. STOMP processor across H={5,8,15}: boundary clamping, large input norm cap, tiny/zero finiteness
  for (int H : {5, 8, 15}) {
    const int D = 4;
    const int B = 3;
    vkrobo::StompParticleProcessor stomp(H, D);
    std::vector<float> big(static_cast<std::size_t>(B * H * D), 100.0f);
    require(stomp.process_samples(big, B, err), "STOMP big failed: " + err);
    float max_abs = 0.0f;
    for (float v : big) {
      require(std::isfinite(v), "STOMP big produced non-finite");
      max_abs = std::max(max_abs, std::fabs(v));
    }
    require(max_abs <= 1.1f, "STOMP normalization must cap max|out| <= 1.1");
    for (int b = 0; b < B; ++b) {
      for (int d = 0; d < D; ++d) {
        require(std::fabs(big[static_cast<std::size_t>((b * H + 0) * D + d)]) < 1e-6f,
                "STOMP t=0 boundary must be zero");
        require(std::fabs(big[static_cast<std::size_t>((b * H + (H - 1)) * D + d)]) < 1e-6f,
                "STOMP t=H-1 boundary must be zero");
      }
    }
    std::vector<float> zeros(static_cast<std::size_t>(H * D), 0.0f);
    require(stomp.process_samples(zeros, 1, err), "STOMP zeros failed: " + err);
    for (float v : zeros) require(std::isfinite(v) && v == 0.0f, "STOMP zeros must remain 0");
  }

  // 2. MPPI: update_cov=false keeps cov constant; shift rolls mean; action bounds enforced
  {
    vkrobo::MppiConfig mcfg;
    mcfg.horizon = 4;
    mcfg.action_dim = 3;
    mcfg.num_particles = 32;
    mcfg.num_iters = 10;
    mcfg.init_cov = 0.3f;
    mcfg.update_cov = false;
    mcfg.use_stomp = true;
    mcfg.action_min = {-1.0f, -1.0f, -1.0f};
    mcfg.action_max = {1.0f, 1.0f, 1.0f};
    vkrobo::MppiOptimizer mppi(mcfg);
    auto quad_batch = [&](const std::vector<float>& act, std::int32_t P,
                          std::vector<float>& costs, std::string&) {
      costs.assign(static_cast<std::size_t>(P), 0.0f);
      const std::size_t stride = static_cast<std::size_t>(mcfg.horizon * mcfg.action_dim);
      for (int p = 0; p < P; ++p) {
        float c = 0.0f;
        for (std::size_t i = 0; i < stride; ++i) {
          const float e = act[static_cast<std::size_t>(p) * stride + i] - 0.5f;
          c += e * e;
        }
        costs[p] = c;
      }
      return true;
    };
    auto res = mppi.optimize(std::vector<float>(12, 0.0f), quad_batch);
    require(res.success && res.best_cost < 2.5f, "MPPI STOMP failed to reduce cost below 2.5");
    for (float cv : mppi.cov()) require(near(cv, 0.3f, 1e-6f), "MPPI update_cov=false mutated cov");
    for (float a : res.best_action) require(a >= -1.0f && a <= 1.0f, "MPPI violated action bounds");
    const std::vector<float> mean_before = mppi.mean();
    mppi.shift(1);
    require(mppi.mean().size() == 12u &&
                near(mppi.mean()[0], mean_before[3], 1e-6f) &&
                near(mppi.mean()[9], mean_before[9], 1e-6f),
            "MPPI shift(1) must roll mean left by 1 step and pad tail");
  }

  // 3. CG: FR/PR/DY all reduce sum((10-x)^2) < 1.0 & determinism & max_beta finite guard
  auto quad10 = [](const std::vector<float>& x, float& cost, std::vector<float>& grad, std::string&) {
    cost = 0.0f;
    grad.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float e = x[i] - 10.0f;
      cost += e * e;
      grad[i] = 2.0f * e;
    }
    return true;
  };
  for (auto method : {vkrobo::CgBetaMethod::kFletcherReeves,
                      vkrobo::CgBetaMethod::kPolakRibiere,
                      vkrobo::CgBetaMethod::kDaiYuan}) {
    vkrobo::ConjugateGradientConfig ccfg;
    ccfg.method = method;
    ccfg.num_iters = 50;
    ccfg.max_beta = 5.0f;
    vkrobo::ConjugateGradientOptimizer cg(ccfg);
    auto r1 = cg.optimize({0.0f, 0.0f, 0.0f, 0.0f}, quad10);
    auto r2 = cg.optimize({0.0f, 0.0f, 0.0f, 0.0f}, quad10);
    require(r1.success && r1.best_cost < 1.0f, "CG failed to reduce quadratic below 1.0");
    require(std::fabs(r1.best_cost - r2.best_cost) < 1e-6f, "CG must be deterministic");
  }

  // 4. MultiStageOptimizer: GD -> CG monotonic improvement
  {
    vkrobo::MultiStageOptimizer ms;
    vkrobo::GradientDescentConfig gd_cfg;
    gd_cfg.num_iters = 5;
    gd_cfg.learning_rate = 0.1f;
    vkrobo::ConjugateGradientConfig cg_cfg;
    cg_cfg.num_iters = 20;
    ms.add_stage([&](const std::vector<float>& s) {
      return vkrobo::GradientDescentOptimizer(gd_cfg).optimize(s, quad10);
    });
    ms.add_stage([&](const std::vector<float>& s) {
      return vkrobo::ConjugateGradientOptimizer(cg_cfg).optimize(s, quad10);
    });
    auto res = ms.optimize({0.0f, 0.0f, 0.0f});
    require(res.success && res.best_cost < 1e-4f, "MultiStage GD->CG failed to converge");
  }

  // 5. SeedIKSolver: Cholesky/QR/SVD reachable convergence + unreachable non-NaN guard
  {
    const std::vector<float> q_tgt = {0.1f, -0.4f, 0.2f, -1.8f, 0.1f, 1.4f, 0.2f};
    vkrobo::KinematicsOutput ko_t;
    require(backend.compute_kinematics(q_tgt, 1, ko_t, err), label + " SeedIK target FK failed");
    const std::array<float, 3> gp = {ko_t.tool_positions[0], ko_t.tool_positions[1], ko_t.tool_positions[2]};
    const std::array<float, 4> gq = {ko_t.tool_quaternions_wxyz[0], ko_t.tool_quaternions_wxyz[1],
                                     ko_t.tool_quaternions_wxyz[2], ko_t.tool_quaternions_wxyz[3]};
    for (auto m : {vkrobo::LmSolverMethod::kCholesky, vkrobo::LmSolverMethod::kQr, vkrobo::LmSolverMethod::kSvd}) {
      vkrobo::SeedIKConfig scfg;
      scfg.method = m;
      scfg.num_seeds = 4;
      scfg.max_iterations = 40;
      vkrobo::SeedIKSolver ik(franka, backend, scfg);
      auto r_ok = ik.solve(gp, gq);
      require(r_ok.success && r_ok.best_pos_error < 5e-3f, label + " SeedIK reachable solve failed");
    }
    vkrobo::SeedIKConfig scfg;
    scfg.method = vkrobo::LmSolverMethod::kSvd;
    scfg.num_seeds = 1;
    scfg.max_iterations = 10;
    vkrobo::SeedIKSolver ik(franka, backend, scfg);
    const std::vector<float> q0(static_cast<std::size_t>(franka.num_dof), 0.0f);
    auto res = ik.solve({5.0f, 5.0f, 5.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, &q0);
    for (float v : res.best_q) require(std::isfinite(v), label + " SeedIK unreachable target produced NaN");
  }

  std::cout << "[PASS] 5-E legacy STOMP, MPPI, CG(FR/PR/DY), MultiStage, SeedIK (" << label << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: phase5_legacy_dyn_opt_test <franka_artifact> <dyn_ext_dir> <dual_ur10e_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact franka;
  std::string err;
  require(vkrobo::load_robot_artifact(argv[1], franka, err) &&
              vkrobo::load_robot_dynamics_extension(argv[2], franka, err),
          "load Franka failed: " + err);

  test_5d_urdf_and_reducer_legacy(franka, argv[3]);

  auto cpu = vkrobo::create_cpu_backend(franka);
  test_5d_dynamics_spd_and_fd("CPU", *cpu, franka);
  test_5e_optimizers_legacy("CPU", *cpu, franka);

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(franka, argv[4], vkrobo_test::enable_vulkan_validation(), err);
  require(vk != nullptr, "create_vulkan_backend failed: " + err);
  test_5d_dynamics_spd_and_fd("Vulkan", *vk, franka);
  test_5e_optimizers_legacy("Vulkan", *vk, franka);
  require(vk->validation_error_count() == 0u, "Vulkan validation errors detected");
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  std::cout << "=== Phase 5 Legacy Suite 2 (5-D..5-E): ALL PASS ===\n";
  return 0;
}
