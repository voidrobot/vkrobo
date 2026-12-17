// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include "test_vulkan_env.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/scene.h"

namespace {

template <typename T>
bool load_bin(const std::string& path, std::vector<T>& out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    std::fprintf(stderr, "Failed to open golden file: %s\n", path.c_str());
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 0 || (static_cast<std::size_t>(sz) % sizeof(T)) != 0u) {
    std::fprintf(stderr, "Invalid golden file size: %s\n", path.c_str());
    return false;
  }
  out.resize(static_cast<std::size_t>(sz) / sizeof(T));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
    std::fprintf(stderr, "Failed to read golden file: %s\n", path.c_str());
    return false;
  }
  return true;
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e30f;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) return 1.0e30f;
    if (d > m) m = d;
  }
  return m;
}

float max_rel_err(const std::vector<float>& a, const std::vector<float>& b, float eps = 1.0f) {
  if (a.size() != b.size()) return 1.0e30f;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]) / std::max(std::fabs(b[i]), eps);
    if (!std::isfinite(d)) return 1.0e30f;
    if (d > m) m = d;
  }
  return m;
}

template <typename T>
bool check_exact_eq(const char* tag, const char* name, const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) {
    std::printf("  [%s] %-32s SIZE MISMATCH (%zu vs %zu) -> FAIL\n", tag, name, a.size(), b.size());
    return false;
  }
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++mismatches;
  }
  const bool ok = (mismatches == 0u);
  std::printf("  [%s] %-32s mismatches=%zu -> %s\n", tag, name, mismatches, ok ? "PASS" : "FAIL");
  return ok;
}

bool check_tol(const char* tag, const char* name, float err, float tol) {
  const bool ok = (err <= tol);
  std::printf("  [%s] %-32s max_err=%.3e (tol=%.1e) -> %s\n", tag, name, err, tol, ok ? "PASS" : "FAIL");
  return ok;
}

bool run_suite(
    const char* tag,
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    const std::string& p2_dir) {
  std::printf("=== Running Phase 2 Golden Suite on %s (%s) ===\n", tag, backend.device_name().c_str());
  bool all_ok = true;
  std::string err;

  // 1. Pose Cost (Single Goal & Goalset=3)
  {
    std::vector<float> q, g_pos, g_quat, ref_cost, ref_pe, ref_oe, ref_grad;
    std::vector<float> gs_pos, gs_quat, ref_gs_cost, ref_gs_pe, ref_gs_oe, ref_gs_grad;
    std::vector<std::int32_t> ref_gs_idx;
    if (!load_bin(p2_dir + "/pose_q.bin", q) ||
        !load_bin(p2_dir + "/pose_goal_pos.bin", g_pos) ||
        !load_bin(p2_dir + "/pose_goal_quat_wxyz.bin", g_quat) ||
        !load_bin(p2_dir + "/pose_cost.bin", ref_cost) ||
        !load_bin(p2_dir + "/pose_pos_err.bin", ref_pe) ||
        !load_bin(p2_dir + "/pose_ori_err.bin", ref_oe) ||
        !load_bin(p2_dir + "/pose_grad_q.bin", ref_grad) ||
        !load_bin(p2_dir + "/pose_gs_pos.bin", gs_pos) ||
        !load_bin(p2_dir + "/pose_gs_quat_wxyz.bin", gs_quat) ||
        !load_bin(p2_dir + "/pose_gs_cost.bin", ref_gs_cost) ||
        !load_bin(p2_dir + "/pose_gs_pos_err.bin", ref_gs_pe) ||
        !load_bin(p2_dir + "/pose_gs_ori_err.bin", ref_gs_oe) ||
        !load_bin(p2_dir + "/pose_gs_idx.bin", ref_gs_idx) ||
        !load_bin(p2_dir + "/pose_gs_grad_q.bin", ref_gs_grad)) {
      return false;
    }

    vkrobo::KinematicsOutput kin{};
    if (!backend.compute_kinematics(q, 5, kin, err)) {
      std::fprintf(stderr, "compute_kinematics failed: %s\n", err.c_str());
      return false;
    }

    vkrobo::PoseCostParams p1{};
    p1.position_weight = 10000.0f;
    p1.orientation_weight = 500.0f;
    p1.num_goalset = 1;
    p1.num_seeds = 1;
    vkrobo::PoseCostOutput o1{};
    if (!backend.compute_pose_cost(
            kin.tool_positions, kin.tool_quaternions_wxyz, kin.tool_jacobians, g_pos, g_quat, 5, p1, o1, err)) {
      std::fprintf(stderr, "compute_pose_cost failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "pose_cost_rel", max_rel_err(o1.costs, ref_cost), 1.0e-4f);
    all_ok &= check_tol(tag, "pose_pos_err", max_abs_err(o1.position_errors, ref_pe), 1.0e-5f);
    all_ok &= check_tol(tag, "pose_ori_err", max_abs_err(o1.orientation_errors, ref_oe), 1.0e-5f);
    all_ok &= check_tol(tag, "pose_grad_q_rel", max_rel_err(o1.grad_q, ref_grad), 1.0e-4f);

    vkrobo::PoseCostParams p3 = p1;
    p3.num_goalset = 3;
    vkrobo::PoseCostOutput o3{};
    if (!backend.compute_pose_cost(
            kin.tool_positions, kin.tool_quaternions_wxyz, kin.tool_jacobians, gs_pos, gs_quat, 5, p3, o3, err)) {
      std::fprintf(stderr, "compute_pose_cost (goalset) failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "pose_gs_cost_rel", max_rel_err(o3.costs, ref_gs_cost), 1.0e-4f);
    all_ok &= check_tol(tag, "pose_gs_pos_err", max_abs_err(o3.position_errors, ref_gs_pe), 1.0e-5f);
    all_ok &= check_tol(tag, "pose_gs_ori_err", max_abs_err(o3.orientation_errors, ref_gs_oe), 1.0e-5f);
    all_ok &= check_exact_eq(tag, "pose_gs_idx", o3.selected_goalset_indices, ref_gs_idx);
    all_ok &= check_tol(tag, "pose_gs_grad_q_rel", max_rel_err(o3.grad_q, ref_gs_grad), 1.0e-4f);
  }

  // 2. Bound / Retract CSpace Cost
  {
    std::vector<float> q, ref_c, ref_g, ref_rc, ref_rg;
    if (!load_bin(p2_dir + "/bound_q.bin", q) ||
        !load_bin(p2_dir + "/bound_cost.bin", ref_c) ||
        !load_bin(p2_dir + "/bound_grad_q.bin", ref_g) ||
        !load_bin(p2_dir + "/bound_retract_cost.bin", ref_rc) ||
        !load_bin(p2_dir + "/bound_retract_grad_q.bin", ref_rg)) {
      return false;
    }
    vkrobo::BoundCostParams bp{};
    bp.bound_weight = 5000.0f;
    bp.activation_distance = 0.01f;
    bp.cspace_target_weight = 0.0f;
    vkrobo::BoundCostOutput bo{};
    if (!backend.compute_bound_cost(q, 5, bp, bo, err)) {
      std::fprintf(stderr, "compute_bound_cost failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "bound_cost_rel", max_rel_err(bo.costs, ref_c), 1.0e-5f);
    all_ok &= check_tol(tag, "bound_grad_q_rel", max_rel_err(bo.grad_q, ref_g), 1.0e-5f);

    bp.cspace_target_weight = 10.0f;
    if (!backend.compute_bound_cost(q, 5, bp, bo, err)) {
      std::fprintf(stderr, "compute_bound_cost (retract) failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "bound_retract_cost_rel", max_rel_err(bo.costs, ref_rc), 1.0e-5f);
    all_ok &= check_tol(tag, "bound_retract_grad_q_rel", max_rel_err(bo.grad_q, ref_rg), 1.0e-5f);
  }

  // 3. Line Search 1-step (APPROX_WOLFE, STRONG_WOLFE, BACKTRACKING)
  {
    std::vector<float> scales, exp_c_in, exp_a_in, exp_g_in, s_dir, s_cost, s_act, s_grad;
    if (!load_bin(p2_dir + "/ls_scales.bin", scales) ||
        !load_bin(p2_dir + "/ls_exp_cost_in.bin", exp_c_in) ||
        !load_bin(p2_dir + "/ls_exp_action_in.bin", exp_a_in) ||
        !load_bin(p2_dir + "/ls_exp_grad_in.bin", exp_g_in) ||
        !load_bin(p2_dir + "/ls_step_dir_in.bin", s_dir) ||
        !load_bin(p2_dir + "/ls_search_cost_in.bin", s_cost) ||
        !load_bin(p2_dir + "/ls_search_action_in.bin", s_act) ||
        !load_bin(p2_dir + "/ls_search_grad_in.bin", s_grad)) {
      return false;
    }
    struct LsCase {
      const char* name;
      vkrobo::LineSearchMode mode;
      bool bt;
    };
    const LsCase cases[3] = {
        {"approx", vkrobo::LineSearchMode::kApproxWolfe, false},
        {"strong", vkrobo::LineSearchMode::kStrongWolfe, false},
        {"backtrack", vkrobo::LineSearchMode::kApproxWolfe, true},
    };
    for (const auto& c : cases) {
      std::vector<float> r_ec, r_ea, r_sc, r_bc, r_ba, r_beta;
      std::vector<std::int32_t> r_idx, r_st;
      std::vector<std::uint32_t> r_cv;
      const std::string pfx = p2_dir + "/ls_" + c.name + "_";
      if (!load_bin(pfx + "exp_cost.bin", r_ec) || !load_bin(pfx + "exp_action.bin", r_ea) ||
          !load_bin(pfx + "sel_cost.bin", r_sc) || !load_bin(pfx + "best_cost.bin", r_bc) ||
          !load_bin(pfx + "best_action.bin", r_ba) || !load_bin(pfx + "index.bin", r_idx) ||
          !load_bin(pfx + "status.bin", r_st) || !load_bin(pfx + "curv_valid.bin", r_cv) ||
          !load_bin(pfx + "beta.bin", r_beta)) {
        return false;
      }
      vkrobo::LineSearchParams lp{};
      lp.mode = c.mode;
      lp.backtracking = c.bt;
      lp.c_1 = 1.0e-5f;
      lp.c_2 = 0.9f;
      lp.convergence_iteration = 10;
      lp.scales = scales;

      vkrobo::LineSearchState st{};
      st.best_cost = exp_c_in;
      st.best_action = exp_a_in;
      st.best_iteration.assign(4, 1);
      st.current_iteration.assign(4, 1);
      st.converged.assign(4, 0u);
      st.exploration_cost = exp_c_in;
      st.exploration_action = exp_a_in;
      st.exploration_gradient = exp_g_in;
      st.beta.assign(4, 1.0f);

      if (!backend.compute_line_search_step(s_cost, s_act, s_grad, s_dir, 4, 7, lp, st, err)) {
        std::fprintf(stderr, "compute_line_search_step (%s) failed: %s\n", c.name, err.c_str());
        return false;
      }
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_exp_cost").c_str(), max_abs_err(st.exploration_cost, r_ec), 1.0e-5f);
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_exp_action").c_str(), max_abs_err(st.exploration_action, r_ea), 1.0e-5f);
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_sel_cost").c_str(), max_abs_err(st.selected_cost, r_sc), 1.0e-5f);
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_best_cost").c_str(), max_abs_err(st.best_cost, r_bc), 1.0e-5f);
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_best_action").c_str(), max_abs_err(st.best_action, r_ba), 1.0e-5f);
      all_ok &= check_exact_eq(tag, (std::string("ls_") + c.name + "_index").c_str(), st.line_search_index, r_idx);
      all_ok &= check_exact_eq(tag, (std::string("ls_") + c.name + "_status").c_str(), st.line_search_status, r_st);
      all_ok &= check_exact_eq(tag, (std::string("ls_") + c.name + "_curv").c_str(), st.curvature_update_valid, r_cv);
      all_ok &= check_tol(tag, (std::string("ls_") + c.name + "_beta").c_str(), max_abs_err(st.beta, r_beta), 1.0e-5f);
    }
  }

  // 4. L-BFGS 2-step (circular history, curvature rejection, STATUS_BACKTRACK)
  {
    std::vector<float> step_max, x0, g0, q1, g1, q2, g2, r_s1_dir, r_s1_cand, r_s2_dir, r_s2_cand, scales;
    std::vector<std::int32_t> r_s1_head, r_s1_cnt, r_s2_head, r_s2_cnt;
    if (!load_bin(p2_dir + "/ls_scales.bin", scales) ||
        !load_bin(p2_dir + "/lbfgs_step_max.bin", step_max) ||
        !load_bin(p2_dir + "/lbfgs_x0.bin", x0) || !load_bin(p2_dir + "/lbfgs_g0.bin", g0) ||
        !load_bin(p2_dir + "/lbfgs_q1.bin", q1) || !load_bin(p2_dir + "/lbfgs_g1.bin", g1) ||
        !load_bin(p2_dir + "/lbfgs_q2.bin", q2) || !load_bin(p2_dir + "/lbfgs_g2.bin", g2) ||
        !load_bin(p2_dir + "/lbfgs_s1_dir.bin", r_s1_dir) || !load_bin(p2_dir + "/lbfgs_s1_cand.bin", r_s1_cand) ||
        !load_bin(p2_dir + "/lbfgs_s1_head.bin", r_s1_head) || !load_bin(p2_dir + "/lbfgs_s1_count.bin", r_s1_cnt) ||
        !load_bin(p2_dir + "/lbfgs_s2_dir.bin", r_s2_dir) || !load_bin(p2_dir + "/lbfgs_s2_cand.bin", r_s2_cand) ||
        !load_bin(p2_dir + "/lbfgs_s2_head.bin", r_s2_head) || !load_bin(p2_dir + "/lbfgs_s2_count.bin", r_s2_cnt)) {
      return false;
    }

    vkrobo::LbfgsParams lp{};
    lp.history_m = 8;
    lp.epsilon = 0.01f;
    lp.stable_mode = true;
    lp.use_geometric_scaling = true;
    lp.scale_step = true;
    lp.step_max = step_max;
    lp.candidate_scales = scales;

    vkrobo::LbfgsState st{};
    st.step_direction.assign(4 * 7, 0.0f);
    st.candidates.assign(4 * 3 * 7, 0.0f);
    st.rho_buffer.assign(8 * 4, 0.0f);
    st.y_buffer.assign(8 * 4 * 7, 0.0f);
    st.s_buffer.assign(8 * 4 * 7, 0.0f);
    st.x_0 = x0;
    st.grad_0 = g0;
    st.history_head.assign(4, 0);
    st.history_count.assign(4, 0);

    const std::vector<std::uint32_t> curv1 = {1u, 1u, 0u, 1u};
    const std::vector<std::int32_t> status1 = {1, 1, 0, 1};
    const std::vector<float> beta1 = {1.0f, 1.0f, 1.0f, 1.0f};
    if (!backend.compute_lbfgs_step(q1, g1, curv1, status1, beta1, 4, 7, lp, st, err)) {
      std::fprintf(stderr, "compute_lbfgs_step (s1) failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "lbfgs_s1_dir", max_abs_err(st.step_direction, r_s1_dir), 1.0e-5f);
    all_ok &= check_tol(tag, "lbfgs_s1_cand", max_abs_err(st.candidates, r_s1_cand), 1.0e-5f);
    all_ok &= check_exact_eq(tag, "lbfgs_s1_head", st.history_head, r_s1_head);
    all_ok &= check_exact_eq(tag, "lbfgs_s1_count", st.history_count, r_s1_cnt);

    const std::vector<std::uint32_t> curv2 = {1u, 1u, 1u, 1u};
    const std::vector<std::int32_t> status2 = {1, 1, 1, 5};
    const std::vector<float> beta2 = {1.0f, 1.0f, 1.0f, 0.1f};
    if (!backend.compute_lbfgs_step(q2, g2, curv2, status2, beta2, 4, 7, lp, st, err)) {
      std::fprintf(stderr, "compute_lbfgs_step (s2) failed: %s\n", err.c_str());
      return false;
    }
    all_ok &= check_tol(tag, "lbfgs_s2_dir", max_abs_err(st.step_direction, r_s2_dir), 1.0e-4f);
    all_ok &= check_tol(tag, "lbfgs_s2_cand", max_abs_err(st.candidates, r_s2_cand), 1.0e-4f);
    all_ok &= check_exact_eq(tag, "lbfgs_s2_head", st.history_head, r_s2_head);
    all_ok &= check_exact_eq(tag, "lbfgs_s2_count", st.history_count, r_s2_cnt);
  }

  // 5. End-to-End Multi-seed IK (Free-space LM+LBFGS, Pure L-BFGS, Collision Cuboid Scene)
  {
    std::vector<float> ik_seeds, ik_gpos, ik_gquat;
    if (!load_bin(p2_dir + "/ik_seeds.bin", ik_seeds) ||
        !load_bin(p2_dir + "/ik_goal_pos.bin", ik_gpos) ||
        !load_bin(p2_dir + "/ik_goal_quat_wxyz.bin", ik_gquat)) {
      return false;
    }

    auto verify_ik_case = [&](const char* case_name, const vkrobo::InverseKinematicsConfig& cfg,
                              const vkrobo::SceneRuntime* scene) -> bool {
      vkrobo::InverseKinematics ik(art, backend, cfg);
      vkrobo::IkSolveRequest req{};
      req.goal_positions = ik_gpos;
      req.goal_quaternions_wxyz = ik_gquat;
      req.seed_positions = ik_seeds;
      req.batch_size = 4;
      req.num_goalset = 1;
      req.num_solutions = 1;
      req.track_orientation = true;

      vkrobo::IkSolveResult res{};
      if (!ik.solve(req, scene, res, err)) {
        std::fprintf(stderr, "InverseKinematics::solve (%s) failed: %s\n", case_name, err.c_str());
        return false;
      }
      int ok_cnt = 0;
      float max_pe = 0.0f, max_oe = 0.0f, max_col = 0.0f;
      bool all_fin = true;
      for (float v : res.solutions) {
        if (!std::isfinite(v)) all_fin = false;
      }
      bool per_batch_ok = true;
      for (int b = 0; b < 4; ++b) {
        const float pe = res.position_errors[b];
        const float oe = res.orientation_errors[b];
        const float col = res.collision_costs[b];
        if (!std::isfinite(pe) || !std::isfinite(oe) || !std::isfinite(col)) {
          all_fin = false;
          per_batch_ok = false;
          continue;
        }
        if (res.success[b] != 0u) ++ok_cnt;
        if (!(pe < 0.005f && oe < 0.05f && col == 0.0f)) per_batch_ok = false;
        max_pe = std::max(max_pe, pe);
        max_oe = std::max(max_oe, oe);
        max_col = std::max(max_col, col);
      }
      const bool pass = (all_fin && per_batch_ok && ok_cnt == 4);
      std::printf("  [%s] %-32s success=%d/4 max_pe=%.3e max_oe=%.3e max_col=%.1e -> %s\n",
                  tag, case_name, ok_cnt, max_pe, max_oe, max_col, pass ? "PASS" : "FAIL");
      return pass;
    };

    // 5a: Free-space Stage 1 LM + Stage 2 L-BFGS
    vkrobo::InverseKinematicsConfig cfg_full{};
    cfg_full.num_seeds = 32;
    all_ok &= verify_ik_case("ik_freespace_lm_lbfgs", cfg_full, nullptr);

    // 5b: Pure L-BFGS (lm_iterations=0) to strictly verify GPU-chained L-BFGS convergence alone!
    vkrobo::InverseKinematicsConfig cfg_lbfgs = cfg_full;
    cfg_lbfgs.lm_iterations = 0;
    cfg_lbfgs.lbfgs_iterations = 80;
    all_ok &= verify_ik_case("ik_freespace_pure_lbfgs", cfg_lbfgs, nullptr);

    // 5c: Collision cuboid scene with L-BFGS collision avoidance
    vkrobo::SceneRuntime scene_rt;
    scene_rt.add_cuboid({0.35f, 0.35f, 0.40f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.16f, 0.16f, 0.30f});
    vkrobo::InverseKinematicsConfig cfg_col = cfg_full;
    cfg_col.exit_early = false;  // force full collision-aware L-BFGS refinement
    all_ok &= verify_ik_case("ik_collision_cuboid_lbfgs", cfg_col, &scene_rt);
  }

  if (backend.kind() == vkrobo::BackendKind::kVulkan) {
    const std::uint32_t v_errs = backend.validation_error_count();
    const bool v_ok = (v_errs == 0u);
    std::printf("  [%s] %-32s count=%u -> %s\n", tag, "validation_errors", v_errs, v_ok ? "PASS" : "FAIL");
    all_ok &= v_ok;
  }
  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <artifact_dir> <phase2_golden_dir> <spirv_dir>\n", argv[0]);
    return 1;
  }
  const std::string art_dir = argv[1];
  const std::string p2_dir = argv[2];
  const std::string spirv_dir = argv[3];

  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(art_dir, artifact, err)) {
    std::fprintf(stderr, "Failed to load artifact: %s\n", err.c_str());
    return 1;
  }
  std::printf("Loaded artifact: %s (dof=%d, tools=%d, spheres=%d)\n",
              artifact.robot_name.c_str(), artifact.num_dof, artifact.num_tool_frames, artifact.num_spheres);

  bool ok = true;
  auto cpu = vkrobo::create_cpu_backend(artifact);
  ok &= run_suite("CPU", artifact, *cpu, p2_dir);

#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(artifact, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  if (!vk || vk->kind() != vkrobo::BackendKind::kVulkan) {
    std::fprintf(stderr, "Failed to create Vulkan backend: %s\n", err.c_str());
    return 1;
  }
  ok &= run_suite("VK ", artifact, *vk, p2_dir);
  ok &= (vk->validation_error_count() == 0u);
#endif

  return ok ? 0 : 1;
}
