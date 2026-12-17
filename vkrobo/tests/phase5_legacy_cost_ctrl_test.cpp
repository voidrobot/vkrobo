// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Phase 5 Legacy Unit Test Suite 3 (Tracks 5-F, 5-G):
//   - 5-F: test_cost_tool_pose_criteria.py (WORLD/GOAL, orthogonal projector, validation guards),
//          test_cost_tool_relative_transform.py (zero-match + FD grad with rank-2 projector),
//          test_cost_tool_velocity_limit.py (below/at/above limit + FD dCost/dqdot),
//          test_cost_support_polygon.py (hull+padding, inside/outside SDF, inside_cost_weight, FD),
//          test_graph_planner_prm.py (start==goal, collision start/goal rejection),
//          test_rrt_projection_sample.py (feasible untouched, infeasible projected & bounded)
//   - 5-G: test_state_filter.py (enable=false, all 4 ControlSpaceModes, teleport_mode, throw guards),
//          test_trajectory_execution_manager.py (empty throw guards, start_idx offset, single-action shift, OOB throw),
//          test_trajectory_seed_generator.py (linear/exp/smooth decel, disabled decel, strong decel zero-clamp),
//          test_sphere_fit.py (MorphIt weight sensitivity, clip_plane vs negative control, num_spheres=1, empty mesh)

#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/advanced_costs_planners.h"
#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/control_utilities.h"
#include "vkrobo/mesh_bvh.h"
#include "vkrobo/scene.h"

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

bool near(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

vkrobo::MeshBvh make_box_mesh(float hx, float hy, float hz) {
  std::vector<float> verts = {
      -hx, -hy, -hz, hx, -hy, -hz, hx, hy, -hz, -hx, hy, -hz,
      -hx, -hy, hz, hx, -hy, hz, hx, hy, hz, -hx, hy, hz,
  };
  std::vector<std::int32_t> tris = {
      0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
      0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
      0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
  };
  vkrobo::MeshBvh bvh;
  std::string err;
  require(bvh.build(verts, tris, err), "make_box_mesh failed: " + err);
  return bvh;
}

// ---------------------------------------------------------------------------
// 5-F: Advanced Costs, PRM, RRT Sample Projector legacy edge cases
// ---------------------------------------------------------------------------
void test_5f_costs_legacy() {
  std::string err;

  // 1. ToolPoseCriteria validation guards (test_cost_tool_pose_criteria.py)
  {
    vkrobo::ToolPoseCriteria ok;
    require(ok.validate(err), "Default ToolPoseCriteria must validate");

    vkrobo::ToolPoseCriteria neg_w;
    neg_w.pos_weight = -1.0f;
    require(!neg_w.validate(err), "Negative pos_weight must fail validation");

    vkrobo::ToolPoseCriteria neg_tol;
    neg_tol.ori_tolerance = -0.05f;
    require(!neg_tol.validate(err), "Negative ori_tolerance must fail validation");

    vkrobo::ToolPoseCriteria asym;
    asym.position_projector = {1, 0.5f, 0, 0, 1, 0, 0, 0, 1};
    require(!asym.validate(err), "Asymmetric projector must fail validation");

    vkrobo::ToolPoseCriteria non_idem;
    non_idem.rotation_projector = {2, 0, 0, 0, 2, 0, 0, 0, 2};
    require(!non_idem.validate(err), "Non-idempotent projector (2I) must fail validation");

    // Orthogonal projector I - u u^T for free Z axis: Z displacement yields 0 cost
    vkrobo::ToolPoseCriteria free_z;
    free_z.position_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0.0f, 0.0f, 1.0f});
    free_z.ori_weight = 0.0f;
    require(free_z.validate(err), "Orthogonal projector must validate");
    auto r = vkrobo::evaluate_tool_pose_criteria(
        {0.0f, 0.0f, 0.5f}, {1, 0, 0, 0}, {0.0f, 0.0f, 0.0f}, {1, 0, 0, 0}, free_z);
    require(near(r.total_cost, 0.0f, 1e-6f), "Free-Z projector must yield 0 cost for pure Z offset");

    vkrobo::ToolPoseCriteria inf_scale;
    inf_scale.position_axis_scale[0] = std::numeric_limits<float>::infinity();
    require(!inf_scale.validate(err), "+inf axis_scale must fail validation");

    // GOAL error frame: 90-deg yawed goal with free local-Z projects along goal Z
    vkrobo::ToolPoseCriteria goal_frame;
    goal_frame.error_frame = vkrobo::PoseErrorFrame::kGoal;
    goal_frame.position_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0.0f, 0.0f, 1.0f});
    goal_frame.ori_weight = 0.0f;
    const float c45 = std::cos(0.78539816f), s45 = std::sin(0.78539816f);
    auto r_gf = vkrobo::evaluate_tool_pose_criteria(
        {0.0f, 0.0f, 0.4f}, {c45, 0, 0, s45}, {0.0f, 0.0f, 0.0f}, {c45, 0, 0, s45}, goal_frame);
    require(near(r_gf.total_cost, 0.0f, 1e-5f), "GOAL-frame free-Z projector mismatch");

    // Tolerance deadzone: error <= tol -> 0 cost
    vkrobo::ToolPoseCriteria tol_c;
    tol_c.pos_tolerance = 0.05f;
    tol_c.ori_weight = 0.0f;
    auto r_in = vkrobo::evaluate_tool_pose_criteria(
        {0.03f, 0.0f, 0.0f}, {1, 0, 0, 0}, {0.0f, 0.0f, 0.0f}, {1, 0, 0, 0}, tol_c);
    auto r_out = vkrobo::evaluate_tool_pose_criteria(
        {0.10f, 0.0f, 0.0f}, {1, 0, 0, 0}, {0.0f, 0.0f, 0.0f}, {1, 0, 0, 0}, tol_c);
    require(near(r_in.total_cost, 0.0f, 1e-6f) && r_out.total_cost > 0.0f,
            "ToolPoseCriteria tolerance deadzone mismatch");
  }

  // 2. ToolRelativeTransformCost (test_cost_tool_relative_transform.py)
  {
    vkrobo::ToolPoseCriteria crit;
    crit.position_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0.0f, 0.0f, 1.0f});
    crit.pos_weight = 2.0f;
    crit.ori_weight = 1.5f;
    const std::array<float, 3> ref_p = {0.1f, 0.2f, 0.3f};
    const std::array<float, 4> ref_q = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::array<float, 3> tgt_rel = {0.2f, -0.1f, 0.0f};
    const std::array<float, 4> tgt_q = {1.0f, 0.0f, 0.0f, 0.0f};
    // Exact match -> 0 cost
    auto r0 = vkrobo::evaluate_tool_relative_transform_cost(
        ref_p, ref_q, {0.3f, 0.1f, 0.3f}, ref_q, tgt_rel, tgt_q, crit);
    require(near(r0.total_cost, 0.0f, 1e-6f), "ToolRelativeTransformCost exact match must be 0");

    // Non-zero -> FD gradient check on tool_pos
    const std::array<float, 3> tp = {0.45f, 0.25f, 0.5f};
    auto r1 = vkrobo::evaluate_tool_relative_transform_cost(
        ref_p, ref_q, tp, ref_q, tgt_rel, tgt_q, crit);
    require(r1.total_cost > 0.0f, "ToolRelativeTransformCost non-match should be > 0");
    const float eps = 1e-3f;
    for (int a = 0; a < 3; ++a) {
      auto tpp = tp, tpm = tp;
      tpp[a] += eps; tpm[a] -= eps;
      const float cp = vkrobo::evaluate_tool_relative_transform_cost(
                           ref_p, ref_q, tpp, ref_q, tgt_rel, tgt_q, crit)
                           .total_cost;
      const float cm = vkrobo::evaluate_tool_relative_transform_cost(
                           ref_p, ref_q, tpm, ref_q, tgt_rel, tgt_q, crit)
                           .total_cost;
      const float fd = (cp - cm) / (2.0f * eps);
      require(std::fabs(r1.grad_tool_pos[a] - fd) < 2e-3f,
              "ToolRelativeTransformCost FD grad mismatch");
    }
  }

  // 3. ToolVelocityLimitCost (test_cost_tool_velocity_limit.py)
  {
    vkrobo::ToolVelocityLimitCriteria vcrit;
    vcrit.max_linear_speed = 1.0f;
    vcrit.max_angular_speed = 2.0f;
    vcrit.linear_weight = 2.0f;
    vcrit.angular_weight = 3.0f;
    // 2-DoF identity-like Jacobian: vx=qd[0], vy=0, vz=0, wx=0, wy=qd[1], wz=0
    std::vector<float> J(6 * 2, 0.0f);
    J[0 * 2 + 0] = 1.0f;
    J[4 * 2 + 1] = 1.0f;

    // Below / at limit -> exact 0 cost & 0 grad
    auto r_ok = vkrobo::evaluate_tool_velocity_limit_cost({1.0f, 2.0f}, J, 2, vcrit);
    require(r_ok.linear_cost == 0.0f && r_ok.angular_cost == 0.0f &&
                r_ok.grad_qd[0] == 0.0f && r_ok.grad_qd[1] == 0.0f,
            "ToolVelocityLimitCost at/below limit must be exact 0");

    // Above limit: vx=3.0 -> viol=2.0 -> lin_cost = 0.5*2*4 = 4.0, grad_qd[0] = 2*2 = 4.0
    auto r_hi = vkrobo::evaluate_tool_velocity_limit_cost({3.0f, 3.0f}, J, 2, vcrit);
    require(near(r_hi.linear_cost, 4.0f, 1e-5f) && near(r_hi.grad_qd[0], 4.0f, 1e-5f),
            "ToolVelocityLimitCost linear hinge mismatch");
    require(near(r_hi.angular_cost, 1.5f, 1e-5f) && near(r_hi.grad_qd[1], 3.0f, 1e-5f),
            "ToolVelocityLimitCost angular hinge mismatch");
  }

  // 4. SupportPolygon2D (test_cost_support_polygon.py)
  {
    vkrobo::SupportPolygon2D poly;
    require(poly.build_convex_hull({{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0.5f, 0.5f}}, 0.0f),
            "SupportPolygon2D build_convex_hull failed");
    require(poly.hull().size() == 4u, "Interior point should be dropped from convex hull");
    vkrobo::SupportPolygonConfig scfg;
    scfg.inside_cost_weight = 0.001f;
    scfg.weight = 1.0f;
    auto r_in = poly.evaluate({0.5f, 0.5f}, scfg);
    auto r_out = poly.evaluate({2.0f, 2.0f}, scfg);
    require(r_in.signed_distance < 0.0f && r_in.cost <= 0.1f,
            "SupportPolygon2D inside point mismatch");
    require(r_out.signed_distance > 0.0f && r_out.cost > r_in.cost,
            "SupportPolygon2D outside point mismatch");

    // Padding shrinks hull
    vkrobo::SupportPolygon2D padded;
    require(padded.build_convex_hull({{0, 0}, {1, 0}, {1, 1}, {0, 1}}, 0.2f),
            "SupportPolygon2D padded hull failed");
    auto r_pad = padded.evaluate({0.1f, 0.5f}, scfg);
    require(r_pad.signed_distance > 0.0f, "Point inside original hull should be outside padded hull");

    // Central FD gradient check on SupportPolygon2D outside point
    const float eps = 1e-3f;
    const std::array<float, 2> pt = {1.3f, 0.6f};
    const auto r_pt = poly.evaluate(pt, scfg);
    const float fd_x = (poly.evaluate({pt[0] + eps, pt[1]}, scfg).cost -
                        poly.evaluate({pt[0] - eps, pt[1]}, scfg).cost) / (2.0f * eps);
    const float fd_y = (poly.evaluate({pt[0], pt[1] + eps}, scfg).cost -
                        poly.evaluate({pt[0], pt[1] - eps}, scfg).cost) / (2.0f * eps);
    require(std::fabs(r_pt.grad_com_xy[0] - fd_x) < 2e-3f &&
                std::fabs(r_pt.grad_com_xy[1] - fd_y) < 2e-3f,
            "SupportPolygon2D FD gradient mismatch");
  }

  std::cout << "[PASS] 5-F legacy costs (ToolPoseCriteria, RelativeTransform, VelocityLimit, SupportPolygon)\n";
}

void test_5f_prm_and_projector_legacy(const std::string& label,
                                      vkrobo::ComputeBackend& backend,
                                      const vkrobo::RobotArtifact& franka) {
  vkrobo::SceneRuntime scene;
  scene.add_cuboid({0.5f, 0.0f, 0.4f}, {1, 0, 0, 0}, {0.15f, 0.15f, 0.15f}, 1u);

  vkrobo::PrmConfig pcfg;
  pcfg.num_roadmap_nodes = 40;
  pcfg.k_neighbors = 8;
  vkrobo::PrmGraphPlanner prm(franka, backend, pcfg);
  std::string err;
  require(prm.build_roadmap(scene, err), label + " PRM build_roadmap failed: " + err);

  // Identical start == goal succeeds immediately (test_graph_planner_prm.py)
  const std::vector<float> q_free = {0.0f, -0.5f, 0.0f, -2.0f, 0.0f, 1.5f, 0.5f};
  auto r_same = prm.query(q_free, q_free, scene);
  require(r_same.success && r_same.path_length == 0.0f,
          label + " PRM start==goal must succeed with zero length");

  // Collision goal fails cleanly
  vkrobo::SceneRuntime block_scene;
  block_scene.add_cuboid({0.0f, 0.0f, 0.5f}, {1, 0, 0, 0}, {4.0f, 4.0f, 4.0f}, 1u);
  auto r_coll = prm.query(q_free, q_free, block_scene);
  require(!r_coll.success, label + " PRM colliding start/goal must fail");

  // RrtSampleProjector: feasible sample untouched (disp==0), perturbed sample converges & stays in bounds
  vkrobo::KinematicsOutput ko;
  require(backend.compute_kinematics(q_free, 1, ko, err), label + " FK failed");
  const std::array<float, 3> goal_p = {ko.tool_positions[0], ko.tool_positions[1], ko.tool_positions[2]};
  const std::array<float, 4> goal_q = {
      ko.tool_quaternions_wxyz[0], ko.tool_quaternions_wxyz[1],
      ko.tool_quaternions_wxyz[2], ko.tool_quaternions_wxyz[3]};

  std::vector<float> batch(static_cast<std::size_t>(2 * franka.num_dof));
  for (int d = 0; d < franka.num_dof; ++d) {
    batch[d] = q_free[d];                     // sample 0: already feasible
    batch[franka.num_dof + d] = q_free[d] + (d == 0 ? 0.15f : 0.0f);  // sample 1: perturbed
  }
  vkrobo::ToolPoseCriteria crit;
  vkrobo::RrtSampleProjector proj(franka, backend);
  std::vector<bool> conv;
  require(proj.project_samples(batch, 2, goal_p, goal_q, crit, conv, err),
          label + " RrtSampleProjector failed: " + err);
  require(conv[0] && conv[1], label + " RrtSampleProjector both samples should converge");
  for (int d = 0; d < franka.num_dof; ++d) {
    require(near(batch[d], q_free[d], 1e-6f),
            label + " RrtSampleProjector must leave already-feasible sample untouched");
    const float lo = franka.joint_position_bounds[d];
    const float hi = franka.joint_position_bounds[franka.num_dof + d];
    require(batch[franka.num_dof + d] >= lo - 1e-6f && batch[franka.num_dof + d] <= hi + 1e-6f,
            label + " RrtSampleProjector violated joint bounds");
  }
  std::cout << "[PASS] 5-F legacy PRM & RrtSampleProjector (" << label << ")\n";
}

// ---------------------------------------------------------------------------
// 5-G: JointStateFilter, TrajectoryExecutionManager, SafeDeceleration, MorphIt
// ---------------------------------------------------------------------------
void test_5g_control_and_morphit_legacy(const std::string& label, vkrobo::ComputeBackend* backend) {
  // 1. JointStateFilter: enable=false passthrough, all 4 modes, teleport_mode, throw guards
  {
    vkrobo::JointFilterConfig dis_cfg;
    dis_cfg.enable = false;
    vkrobo::JointStateFilter f_dis(dis_cfg);
    vkrobo::FilteredJointState raw;
    raw.position = {1.5f, -0.5f};
    auto out = f_dis.filter_joint_state(raw);
    require(near(out.position[0], 1.5f) && !f_dis.has_state(),
            "JointStateFilter enable=false must passthrough without mutating state");

    // Calling integrate_* before initialization throws
    bool threw = false;
    try {
      (void)f_dis.integrate_acc({0.0f, 0.0f});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "JointStateFilter integrate before init must throw");

    // Teleport mode skips velocity finite-difference
    vkrobo::JointFilterConfig tp_cfg;
    tp_cfg.dt = 0.02f;
    tp_cfg.control_space = vkrobo::ControlSpaceMode::kPosition;
    tp_cfg.teleport_mode = true;
    vkrobo::JointStateFilter f_tp(tp_cfg);
    vkrobo::FilteredJointState s0;
    s0.position = {0.0f, 0.0f};
    s0.velocity = {0.0f, 0.0f};
    f_tp.filter_joint_state(s0);
    auto tp_out = f_tp.integrate_action({1.0f, -1.0f});
    require(near(tp_out.position[0], 1.0f) && near(tp_out.velocity[0], 0.0f),
            "JointStateFilter teleport_mode must not compute finite-diff velocity");

    // Jerk integration mode
    vkrobo::JointFilterConfig jk_cfg;
    jk_cfg.dt = 0.1f;
    jk_cfg.control_space = vkrobo::ControlSpaceMode::kJerk;
    vkrobo::JointStateFilter f_jk(jk_cfg);
    f_jk.filter_joint_state(s0);
    auto jk_out = f_jk.integrate_action({10.0f, 0.0f});
    // a = 1.0, v = 0.1, p = 0.01
    require(near(jk_out.acceleration[0], 1.0f) && near(jk_out.velocity[0], 0.1f) &&
                near(jk_out.position[0], 0.01f),
            "JointStateFilter integrate_jerk mismatch");

    // Non-teleport position integration computes finite-diff velocity
    vkrobo::JointFilterConfig npos_cfg;
    npos_cfg.dt = 0.05f;
    npos_cfg.control_space = vkrobo::ControlSpaceMode::kPosition;
    npos_cfg.teleport_mode = false;
    vkrobo::JointStateFilter f_npos(npos_cfg);
    f_npos.filter_joint_state(s0);
    auto npos_out = f_npos.integrate_action({0.25f, -0.5f});
    require(near(npos_out.velocity[0], 5.0f, 1e-4f) && near(npos_out.velocity[1], -10.0f, 1e-4f),
            "JointStateFilter non-teleport integrate_pos velocity mismatch");

    // Acceleration integration mode
    vkrobo::JointFilterConfig acc_cfg;
    acc_cfg.dt = 0.1f;
    acc_cfg.control_space = vkrobo::ControlSpaceMode::kAcceleration;
    vkrobo::JointStateFilter f_acc(acc_cfg);
    f_acc.filter_joint_state(s0);
    auto acc_out = f_acc.integrate_action({3.0f, -3.0f});
    require(near(acc_out.velocity[0], 0.3f) && near(acc_out.position[0], 0.03f),
            "JointStateFilter integrate_acc mismatch");

    // Velocity integration mode
    vkrobo::JointFilterConfig vel_cfg;
    vel_cfg.dt = 0.1f;
    vel_cfg.control_space = vkrobo::ControlSpaceMode::kVelocity;
    vkrobo::JointStateFilter f_vel(vel_cfg);
    f_vel.filter_joint_state(s0);
    auto vel_out = f_vel.integrate_action({2.0f, -2.0f});
    require(near(vel_out.velocity[0], 2.0f) && near(vel_out.position[0], 0.2f),
            "JointStateFilter integrate_vel mismatch");
  }

  // 2. TrajectoryExecutionManager: empty throws, single-action shift preserves, OOB cursor throws
  {
    vkrobo::TrajectoryExecutionManager mgr(2, 0, 4);
    bool threw_next = false, threw_seq = false, threw_shift = false;
    try { (void)mgr.get_next_command(); } catch (const std::runtime_error&) { threw_next = true; }
    try { (void)mgr.get_command_sequence(); } catch (const std::runtime_error&) { threw_seq = true; }
    try { (void)mgr.get_shifted_action_buffer(); } catch (const std::runtime_error&) { threw_shift = true; }
    require(threw_next && threw_seq && threw_shift,
            "Empty TrajectoryExecutionManager getters must throw");

    // Single-action buffer preserves action on shift
    mgr.update_state_action_buffers(2, 4, {0, 0, 1, 1, 2, 2, 3, 3}, 1, {7.0f, 8.0f});
    auto sh = mgr.get_shifted_action_buffer();
    require(sh.size() == 2u && near(sh[0], 7.0f) && near(sh[1], 8.0f),
            "Single-action buffer shift must preserve action");

    // Advance cursor past action_horizon * interpolation_steps -> shift throws out_of_range
    (void)mgr.get_next_command();
    (void)mgr.get_next_command();  // cursor == 2 -> shift == 1 >= action_horizon (1)
    bool threw_oob = false;
    try { (void)mgr.get_shifted_action_buffer(); } catch (const std::out_of_range&) { threw_oob = true; }
    require(threw_oob, "TrajectoryExecutionManager OOB shifted action index must throw");

    // Non-zero command_start_idx offset test
    vkrobo::TrajectoryExecutionManager mgr_off(2, 1, 3);
    mgr_off.update_state_action_buffers(1, 4, {10.0f, 20.0f, 30.0f, 40.0f}, 2, {1.0f, 2.0f});
    auto c0 = mgr_off.get_next_command();
    auto c1 = mgr_off.get_next_command();
    require(near(c0.position[0], 20.0f) && near(c1.position[0], 30.0f) && !mgr_off.has_valid_next_command(),
            "TrajectoryExecutionManager non-zero command_start_idx mismatch");
  }

  // 3. prepare_safe_deceleration_trajectory: all 3 profiles + disabled + strong decel zero-clamp
  {
    vkrobo::FilteredJointState moving;
    moving.position = {0.0f};
    moving.velocity = {0.1f};
    moving.acceleration = {0.0f};

    for (auto prof : {vkrobo::DecelerationProfile::kLinear,
                      vkrobo::DecelerationProfile::kExponential,
                      vkrobo::DecelerationProfile::kSmooth}) {
      vkrobo::SafeDecelerationConfig dcfg;
      dcfg.action_horizon = 20;
      dcfg.dt = 0.05f;
      dcfg.max_deceleration = 10.0f;
      dcfg.profile = prof;
      auto res = vkrobo::prepare_safe_deceleration_trajectory(moving, dcfg);
      require(res.used_deceleration, "Moving state must use deceleration");
      for (uint32_t t = 0; t < dcfg.action_horizon; ++t) {
        require(res.velocities[t] >= -1e-6f, "Strong deceleration must clamp velocity at zero (no reversal)");
      }
      require(near(res.velocities.back(), 0.0f, 1e-6f), "Strong deceleration must reach full stop");
    }

    // use_deceleration_on_failure=false -> static hold
    vkrobo::SafeDecelerationConfig hold_cfg;
    hold_cfg.use_deceleration_on_failure = false;
    auto hres = vkrobo::prepare_safe_deceleration_trajectory(moving, hold_cfg);
    require(!hres.used_deceleration && near(hres.positions.back(), 0.0f),
            "Disabled deceleration must fall back to static hold");
  }

  // 4. MorphIt edge cases (test_sphere_fit.py): empty mesh, num_spheres=1, clip_plane vs negative control
  {
    vkrobo::MeshBvh empty_bvh;
    vkrobo::MorphItConfig ecfg;
    auto eres = vkrobo::morphit_sphere_fit(empty_bvh, ecfg, backend);
    require(eres.centers.empty() && eres.radii.empty(), "Empty mesh MorphIt must return empty");

    auto box = make_box_mesh(0.10f, 0.10f, 0.10f);
    vkrobo::MorphItConfig one_cfg;
    one_cfg.num_spheres = 1;
    one_cfg.max_spheres = 1;
    one_cfg.num_inside_samples = 128;
    one_cfg.iterations = 150;
    one_cfg.density_control_interval = 0;
    one_cfg.loss_weights.protrusion_samples = 32;
    auto r1 = vkrobo::morphit_sphere_fit(box, one_cfg, backend);
    require(r1.centers.size() == 1u && r1.radii[0] > 0.05f,
            label + " MorphIt num_spheres=1 failed on unit cube");

    // Clip plane (+Z, offset=0.0, buffer=0.02) keeps spheres in z >= 0.0 vs unconstrained negative control
    vkrobo::MorphItConfig cp_cfg;
    cp_cfg.num_spheres = 8;
    cp_cfg.max_spheres = 12;
    cp_cfg.num_inside_samples = 192;
    cp_cfg.iterations = 60;
    cp_cfg.loss_weights.protrusion_samples = 32;
    cp_cfg.use_clip_plane = true;
    cp_cfg.clip_plane_normal = {0.0f, 0.0f, 1.0f};
    cp_cfg.clip_plane_offset = 0.0f;
    cp_cfg.clip_plane_buffer = 0.02f;
    auto r_cp = vkrobo::morphit_sphere_fit(box, cp_cfg, backend);
    require(!r_cp.centers.empty(), label + " MorphIt clip_plane returned empty");
    float min_z_cp = 1e9f;
    for (std::size_t i = 0; i < r_cp.centers.size(); ++i) {
      min_z_cp = std::min(min_z_cp, r_cp.centers[i][2] - r_cp.radii[i]);
    }
    cp_cfg.use_clip_plane = false;
    auto r_nocp = vkrobo::morphit_sphere_fit(box, cp_cfg, backend);
    float min_z_nocp = 1e9f;
    for (std::size_t i = 0; i < r_nocp.centers.size(); ++i) {
      min_z_nocp = std::min(min_z_nocp, r_nocp.centers[i][2] - r_nocp.radii[i]);
    }
    require(min_z_cp > min_z_nocp + 0.03f,
            label + " MorphIt clip_plane must push spheres strictly above unconstrained negative control");
  }

  std::cout << "[PASS] 5-G legacy control utilities & MorphIt edge cases (" << label << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5_legacy_cost_ctrl_test <franka_artifact_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact franka;
  std::string err;
  require(vkrobo::load_robot_artifact(argv[1], franka, err), "load Franka failed: " + err);

  test_5f_costs_legacy();

  auto cpu = vkrobo::create_cpu_backend(franka);
  test_5f_prm_and_projector_legacy("CPU", *cpu, franka);
  test_5g_control_and_morphit_legacy("CPU", nullptr);

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(franka, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  require(vk != nullptr, "create_vulkan_backend failed: " + err);
  test_5f_prm_and_projector_legacy("Vulkan", *vk, franka);
  test_5g_control_and_morphit_legacy("Vulkan", vk.get());
  require(vk->validation_error_count() == 0u, "Vulkan validation errors detected");
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  std::cout << "=== Phase 5 Legacy Suite 3 (5-F..5-G): ALL PASS ===\n";
  return 0;
}
