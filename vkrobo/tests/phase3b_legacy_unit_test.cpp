// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Phase 3-B Logical Port of Upstream cuRobo v0.9.0 Unit Tests (7 Suites + C ABI):
//   1. sphere_fit_test.cpp
//   2. grasp_pose_preparation_test.cpp
//   3. grasp_collision_policy_test.cpp
//   4. collision_layers_test.cpp
//   5. rrt_test.cpp
//   6. motion_planner_test.cpp
//   7. planner_ik_model_test.cpp
//   8. C ABI golden & error contract test (api.h / c_api.cpp)
#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/attachment.h"
#include "vkrobo/c_api.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/grasp_collision.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/rrt.h"
#include "vkrobo/scene.h"
#include "vkrobo/sphere_fit.h"
#include "vkrobo/trajectory_optimization.h"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

bool read_bin_f32(const std::string& path, std::vector<float>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.is_open()) return false;
  const std::streamsize sz = f.tellg();
  if (sz < 0 || (sz % 4) != 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<std::size_t>(sz / 4));
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

vkrobo::Mesh make_unit_cube() {
  vkrobo::Mesh m;
  m.vertices = {
      {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f, 1.0f},
  };
  m.triangles = {
      {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
      {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
      {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5},
  };
  return m;
}

// ============================================================================
// Suite 1: sphere_fit_test.cpp
// ============================================================================
void test_sphere_fit_suite() {
  std::cout << "[Suite 1] sphere_fit_test...\n";
  // 1a. Unit cube -> 8 spheres, pitch=0.5, r=0.25
  {
    const auto cube = make_unit_cube();
    vkrobo::SphereFitConfig cfg;
    cfg.num_spheres = 8;
    const auto res = vkrobo::fit_spheres_to_mesh(cube, cfg);
    check(res.spheres.size() == 8u, "cube_fit: 8 spheres");
    check(res.candidate_count == 8, "cube_fit: candidate_count == 8");
    check(std::abs(res.voxel_pitch - 0.5f) < 1.0e-6f, "cube_fit: voxel_pitch == 0.5");
    for (const auto& sp : res.spheres) {
      check(sp.center[0] > 0.0f && sp.center[0] < 1.0f &&
                sp.center[1] > 0.0f && sp.center[1] < 1.0f &&
                sp.center[2] > 0.0f && sp.center[2] < 1.0f,
            "cube_fit: center inside (0,1)^3");
      check(std::abs(sp.radius - 0.25f) < 1.0e-5f, "cube_fit: radius == 0.25");
    }
  }
  // 1b. mesh.pose is not applied
  {
    auto cube = make_unit_cube();
    cube.pose.position = {10.0f, -5.0f, 2.0f};
    const auto res = vkrobo::fit_spheres_to_mesh(cube);
    for (const auto& sp : res.spheres) {
      check(sp.center[0] < 1.0f && sp.center[1] < 1.0f && sp.center[2] < 1.0f,
            "cube_fit: mesh.pose ignored");
    }
  }
  // 1c. Open mesh rejected
  {
    auto open_cube = make_unit_cube();
    open_cube.triangles.pop_back();
    bool threw = false;
    try {
      (void)vkrobo::fit_spheres_to_mesh(open_cube);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "open_mesh_rejected: throws std::invalid_argument");
  }
  // 1d. Link attachment transform and reset
  {
    vkrobo::RobotArtifact art;
    art.num_links = 2;
    art.num_spheres = 3;
    art.link_names = {"base", "attached_object"};
    art.link_sphere_map = {0, 1, 1};
    art.link_spheres = {
        0.0f, 0.0f, 0.0f, 0.1f,
        0.0f, 0.0f, 0.0f, -100.0f,
        0.0f, 0.0f, 0.0f, -100.0f,
    };
    const std::vector<float> orig = art.link_spheres;
    vkrobo::SharedRobotModel model(art, nullptr);
    check(model.attachment_sphere_capacity("attached_object") == 2, "attachment capacity == 2");

    vkrobo::SphereAttachment att;
    att.link_name = "attached_object";
    att.object_in_link.position = {1.0f, 2.0f, 3.0f};
    const float s = std::sqrt(0.5f);
    att.object_in_link.quaternion = {s, 0.0f, 0.0f, s};  // +90 deg Z
    att.spheres = {{{1.0f, 0.0f, 0.0f}, 0.2f}};
    model.attach_object(att);

    const auto& cur = model.link_spheres();
    check(std::abs(cur[4] - 1.0f) < 1.0e-5f &&
              std::abs(cur[5] - 3.0f) < 1.0e-5f &&
              std::abs(cur[6] - 3.0f) < 1.0e-5f &&
              std::abs(cur[7] - 0.2f) < 1.0e-5f,
          "attachment transform +90deg Z -> {1,3,3,0.2}");
    check(cur[11] == -100.0f, "unused attachment slot disabled (-100)");

    model.detach_object("attached_object");
    check(model.link_spheres() == orig, "detach restores exact reference bytes");
  }
}

// ============================================================================
// Suite 2: grasp_pose_preparation_test.cpp
// ============================================================================
void test_grasp_pose_preparation_suite() {
  std::cout << "[Suite 2] grasp_pose_preparation_test...\n";
  // 2 tools, 2 grasps: [tool, grasp, 3/4]
  const std::vector<float> pos = {
      // tool 0: grasp 0, grasp 1
      0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f,
      // tool 1: grasp 0, grasp 1
      0.0f, 0.0f, 0.0f, 4.0f, 5.0f, 6.0f,
  };
  const std::vector<float> quat = {
      1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.0f,
      1.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.0f,
  };
  const std::vector<std::int32_t> goal_idx = {0, 0, 1, 1};

  vkrobo::PrepareGraspPosesParams p;
  p.grasp_positions = pos.data();
  p.grasp_quaternions = quat.data();
  p.goal_indices = goal_idx.data();
  p.selected_seed = 1;
  p.num_tools = 2;
  p.num_grasps = 2;
  p.approach_axis = vkrobo::CartesianAxis::kX;
  p.approach_offset = -0.15f;
  p.approach_in_tool_frame = true;
  p.lift_axis = vkrobo::CartesianAxis::kZ;
  p.lift_offset = 0.15f;
  p.lift_in_tool_frame = false;

  const auto r = vkrobo::prepare_grasp_poses(p);
  check(r.valid && r.selected_index == 1, "prepare_grasp_poses: valid & selected_index==1");
  check(std::abs(r.approach_positions[0] - 1.0f) < 1.0e-5f &&
            std::abs(r.approach_positions[1] - 1.85f) < 1.0e-5f &&
            std::abs(r.approach_positions[2] - 3.0f) < 1.0e-5f,
        "prepare_grasp_poses: tool0 approach rotated +X -> +Y");
  check(std::abs(r.lift_positions[3] - 4.0f) < 1.0e-5f &&
            std::abs(r.lift_positions[4] - 5.0f) < 1.0e-5f &&
            std::abs(r.lift_positions[5] - 6.15f) < 1.0e-5f,
        "prepare_grasp_poses: tool1 lift world +Z");
  check(r.selected_quaternions == r.approach_quaternions &&
            r.selected_quaternions == r.lift_quaternions,
        "prepare_grasp_poses: quats preserved unchanged");

  // Invalid goal index
  const std::vector<std::int32_t> bad_idx = {0, 0, 2, 2};
  p.goal_indices = bad_idx.data();
  const auto r_bad_idx = vkrobo::prepare_grasp_poses(p);
  check(!r_bad_idx.valid && r_bad_idx.selected_index == -1, "prepare_grasp_poses: rejects OOB goal_index");

  // Zero quaternion
  p.goal_indices = goal_idx.data();
  std::vector<float> zero_q = quat;
  zero_q[4] = zero_q[5] = zero_q[6] = zero_q[7] = 0.0f;
  p.grasp_quaternions = zero_q.data();
  check(!vkrobo::prepare_grasp_poses(p).valid, "prepare_grasp_poses: rejects zero quaternion");

  // NaN quaternion
  std::vector<float> nan_q = quat;
  nan_q[4] = std::numeric_limits<float>::quiet_NaN();
  p.grasp_quaternions = nan_q.data();
  check(!vkrobo::prepare_grasp_poses(p).valid, "prepare_grasp_poses: rejects NaN quaternion");
}

// ============================================================================
// Suite 3: grasp_collision_policy_test.cpp
// ============================================================================
void test_grasp_collision_policy_suite() {
  std::cout << "[Suite 3] grasp_collision_policy_test...\n";
  vkrobo::RobotArtifact art;
  art.num_links = 3;
  art.num_spheres = 34;
  art.link_names = {"housing", "finger", "attached_object"};
  art.link_sphere_map.resize(34);
  art.link_sphere_map[0] = 0;
  art.link_sphere_map[1] = 1;
  for (int i = 2; i < 34; ++i) art.link_sphere_map[static_cast<std::size_t>(i)] = 2;
  art.link_spheres.assign(34u * 4u, 0.0f);
  art.link_spheres[3] = 0.05f;
  art.link_spheres[7] = 0.02f;
  art.link_spheres[11] = 0.015f;  // slot 2 initially active
  for (int i = 3; i < 34; ++i) art.link_spheres[static_cast<std::size_t>(i) * 4u + 3u] = -100.0f;

  vkrobo::SharedRobotModel model(art, nullptr);
  model.set_collision_mask(0x80000001u);
  const auto orig_spheres = model.link_spheres();
  const auto orig_masks = model.sphere_collision_mask();

  const std::vector<float> target_pts = {1.0f, 0.0f, 0.0f, 1.04f, 0.04f, 0.04f};
  const float tool_pos[3] = {1.0f, 0.0f, 0.0f};
  const float tool_quat[4] = {1.0f, 0.0f, 0.0f, 1.0f};  // non-unit +90 deg Z

  for (bool throw_during_lift : {false, true}) {
    vkrobo::GraspCollisionPolicy pol;
    pol.enabled = true;
    pol.common_layers = 1u;
    pol.full_layer = 2u;
    pol.without_target_layer = 4u;
    pol.contact_links = {"finger"};
    pol.attachment_link = "attached_object";
    pol.target_points = target_pts.data();
    pol.target_point_count = 2;
    pol.target_voxel_radius = 0.005f;

    try {
      vkrobo::GraspCollisionScope scope(model, pol);
      scope.set_phase(vkrobo::GraspCollisionPhase::kGrasp);
      check(model.sphere_collision_mask()[0] == 3u && model.sphere_collision_mask()[1] == 5u,
            "grasp_policy: Grasp masks housing=3, finger=5");
      check(model.link_spheres()[11] < 0.0f, "grasp_policy: attachment slot disabled before lift");

      scope.set_phase(vkrobo::GraspCollisionPhase::kApproach);
      check(model.sphere_collision_mask()[0] == 3u && model.sphere_collision_mask()[1] == 3u,
            "grasp_policy: Approach masks all=3");

      scope.set_phase(vkrobo::GraspCollisionPhase::kLift);
      check(model.sphere_collision_mask()[0] == 5u && model.sphere_collision_mask()[1] == 5u,
            "grasp_policy: Lift masks all=5");
      check(model.link_spheres()[11] < 0.0f, "grasp_policy: attachment still disabled before activate_lift");

      scope.activate_lift(tool_pos, tool_quat);
      // Verify fitted spheres cover rotated points {0,0,0} and {0.04,-0.04,0.04}
      const std::array<std::array<float, 3>, 2> expected_local = {{
          {0.0f, 0.0f, 0.0f},
          {0.04f, -0.04f, 0.04f},
      }};
      for (const auto& ep : expected_local) {
        bool covered = false;
        for (int s = 2; s < 34; ++s) {
          const float* sp = model.link_spheres().data() + static_cast<std::size_t>(s) * 4u;
          const float dx = ep[0] - sp[0], dy = ep[1] - sp[1], dz = ep[2] - sp[2];
          if (std::sqrt(dx * dx + dy * dy + dz * dz) <= sp[3] + 1.0e-6f) {
            covered = true;
            break;
          }
        }
        check(covered, "grasp_policy: activate_lift 32-sphere grid covers rotated point");
      }
      if (throw_during_lift) throw std::runtime_error("simulated lift error");
    } catch (const std::runtime_error&) {
    }
    check(model.link_spheres() == orig_spheres, "grasp_policy: post-scope spheres restored");
    check(model.sphere_collision_mask() == orig_masks, "grasp_policy: post-scope masks restored");
  }

  // Objects-only contact_layer=4, target_points=nullptr
  {
    vkrobo::GraspCollisionPolicy pol;
    pol.enabled = true;
    pol.common_layers = 1u;
    pol.full_layer = 2u;
    pol.without_target_layer = 8u;
    pol.contact_layer = 4u;
    pol.contact_links = {"finger"};
    pol.target_points = nullptr;
    pol.target_point_count = 0;

    {
      vkrobo::GraspCollisionScope scope(model, pol);
      scope.set_phase(vkrobo::GraspCollisionPhase::kGrasp);
      check(model.sphere_collision_mask()[0] == 3u && model.sphere_collision_mask()[1] == 4u,
            "grasp_policy objects-only: Grasp housing=3, finger=4");
      scope.set_phase(vkrobo::GraspCollisionPhase::kLift);
      check(model.sphere_collision_mask()[0] == 3u && model.sphere_collision_mask()[1] == 4u,
            "grasp_policy objects-only: Lift housing=3, finger=4");
      scope.set_phase(vkrobo::GraspCollisionPhase::kApproach);
      check(model.sphere_collision_mask()[0] == 3u && model.sphere_collision_mask()[1] == 3u,
            "grasp_policy objects-only: Approach all=3");
    }
    check(model.link_spheres() == orig_spheres && model.sphere_collision_mask() == orig_masks,
          "grasp_policy objects-only: restored on exit");
  }

  // Combined contact_layer=8 + target_points != nullptr + NaN rejection
  {
    vkrobo::GraspCollisionPolicy pol;
    pol.enabled = true;
    pol.common_layers = 1u;
    pol.full_layer = 2u;
    pol.without_target_layer = 4u;
    pol.contact_layer = 8u;
    pol.contact_links = {"finger"};
    pol.target_points = target_pts.data();
    pol.target_point_count = 2;

    {
      vkrobo::GraspCollisionScope scope(model, pol);
      scope.activate_lift(tool_pos, tool_quat);
      check(model.sphere_collision_mask()[0] == 5u && model.sphere_collision_mask()[1] == 8u,
            "grasp_policy combined: Lift housing=5, finger=8");
    }

    std::vector<float> nan_pts = target_pts;
    nan_pts[1] = std::numeric_limits<float>::quiet_NaN();
    pol.target_points = nan_pts.data();
    bool threw = false;
    try {
      vkrobo::GraspCollisionScope scope(model, pol);
      scope.activate_lift(tool_pos, tool_quat);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "grasp_policy: NaN target_points throws std::invalid_argument");
    check(model.link_spheres() == orig_spheres && model.sphere_collision_mask() == orig_masks,
          "grasp_policy: NaN exception restores exact geometry and masks");
  }
}

// ============================================================================
// Suites 4-7: Backend-parameterized tests (CPU & Vulkan)
// ============================================================================
void run_backend_suites(
    const std::string& backend_label,
    const vkrobo::RobotArtifact& base_art,
    vkrobo::ComputeBackend& backend) {
  std::cout << "=== Running Phase 3-B Suites on [" << backend_label << "] ===\n";
  const std::int32_t D = base_art.num_dof;
  const std::vector<float> q_home = base_art.default_joint_position;
  std::vector<float> q_goal = q_home;
  q_goal[0] += 0.35f;
  q_goal[1] += 0.20f;
  q_goal[3] += 0.25f;

  std::string err;

  // --- Suite 4: collision_layers_test.cpp ---
  {
    std::cout << "  [Suite 4] collision_layers_test (" << backend_label << ")...\n";
    vkrobo::SceneRuntime scene;
    const auto h_box = scene.add_cuboid({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
                                        {20.0f, 20.0f, 20.0f}, 0x80000004u);

    auto shared = std::make_shared<vkrobo::SharedRobotModel>(base_art, &backend);
    shared->set_collision_mask(1u);  // default does not overlap 0x80000004u

    vkrobo::InverseKinematicsConfig ik_cfg;
    ik_cfg.num_seeds = 4;
    ik_cfg.lm_iterations = 8;
    ik_cfg.lbfgs_iterations = 20;
    vkrobo::InverseKinematics ik(shared, backend, ik_cfg, &scene);

    vkrobo::RrtConfig rrt_cfg;
    rrt_cfg.max_plans = 4;
    vkrobo::RrtPlanner rrt(shared, backend, rrt_cfg, &scene);

    vkrobo::TrajectoryOptimizationConfig to_cfg;
    to_cfg.num_seeds = 2;
    to_cfg.enable_timeopt = false;
    vkrobo::TrajectoryOptimizer trajopt(shared, backend, to_cfg, &scene);

    // Mask propagation across shared components
    rrt.set_link_collision_mask("panda_hand", 0x1234u);
    const auto hand_slots = shared->link_sphere_slots("panda_hand");
    check(shared->sphere_collision_mask()[static_cast<std::size_t>(hand_slots[0])] == 0x1234u,
          backend_label + " collision_layers: rrt mask updates shared model");
    trajopt.set_link_collision_mask("panda_hand", 1u);
    check(shared->sphere_collision_mask()[static_cast<std::size_t>(hand_slots[0])] == 1u,
          backend_label + " collision_layers: trajopt mask updates shared model");

    // Attachment propagation
    const auto orig_spheres = shared->link_spheres();
    vkrobo::SphereAttachment att;
    att.link_name = "attached_object";
    att.spheres = {{{0.0f, 0.0f, 0.1f}, 0.05f}};
    shared->attach_object(att);
    check(shared->link_spheres() != orig_spheres, backend_label + " collision_layers: attach mutates spheres");
    rrt.detach_object("attached_object");
    check(shared->link_spheres() == orig_spheres, backend_label + " collision_layers: rrt detach restores");

    // FK of q_home -> IK goal
    vkrobo::KinematicsOutput fk0{};
    check(backend.compute_kinematics(q_home, 1, fk0, err), backend_label + " collision_layers: FK");

    vkrobo::IkSolveRequest ik_req;
    ik_req.goal_positions = fk0.tool_positions;
    ik_req.goal_quaternions_wxyz = fk0.tool_quaternions_wxyz;
    ik_req.current_positions = q_home;
    ik_req.batch_size = 1;
    ik_req.num_goalset = 1;
    ik_req.num_solutions = 1;

    vkrobo::IkSolveResult ik_res{};
    check(ik.solve(ik_req, ik_res, err), backend_label + " collision_layers: IK solve (miss)");
    check(ik_res.collision_costs[0] == 0.0f, backend_label + " collision_layers: non-matching mask -> cost 0");

    // Match bit 31 (0x80000000u)
    shared->set_collision_mask(0x80000000u);
    vkrobo::SceneCollisionOptions sc_opt;
    sc_opt.sum_distance = true;
    sc_opt.sphere_collision_mask = shared->sphere_collision_mask();
    vkrobo::SceneCollisionOutput sc_hit1{}, sc_hit2{}, sc_miss{};
    check(backend.compute_scene_collision(fk0.robot_spheres, 1, scene, 1.0f, 0.0f, sc_opt, sc_hit1, err),
          backend_label + " collision_layers: hit1");
    check(sc_hit1.distances[0] > 1.0f, backend_label + " collision_layers: matching bit 31 hits (>1.0)");

    // Match 2 bits (0x80000004u) -> must NOT double-count
    shared->set_collision_mask(0x80000004u);
    sc_opt.sphere_collision_mask = shared->sphere_collision_mask();
    check(backend.compute_scene_collision(fk0.robot_spheres, 1, scene, 1.0f, 0.0f, sc_opt, sc_hit2, err),
          backend_label + " collision_layers: hit2");
    check(std::abs(sc_hit2.distances[0] - sc_hit1.distances[0]) < 1.0e-4f,
          backend_label + " collision_layers: multi-bit match does not double-count");

    // Change obstacle layer to 2u -> miss again
    scene.set_layers(h_box, 2u);
    check(backend.compute_scene_collision(fk0.robot_spheres, 1, scene, 1.0f, 0.0f, sc_opt, sc_miss, err),
          backend_label + " collision_layers: layer 2 miss");
    check(sc_miss.distances[0] == 0.0f, backend_label + " collision_layers: layer 2u -> cost 0");
  }

  // --- Suite 5: rrt_test.cpp ---
  {
    std::cout << "  [Suite 5] rrt_test (" << backend_label << ")...\n";
    vkrobo::SceneRuntime scene;
    vkrobo::RrtConfig rcfg;
    rcfg.max_iterations = 32;
    rcfg.max_plans = 4;
    rcfg.check_self_collision = true;
    rcfg.check_effort_limits = true;

    vkrobo::RrtPlanner rrt(base_art, backend, rcfg, &scene);
    const auto rinfo = rrt.info();
    check(rinfo.num_dof == 7 && rinfo.samples_per_iteration == 24,
          backend_label + " rrt: info dimensions");

    vkrobo::LinkInertialUpdate iu;
    iu.link_name = "attached_object";
    iu.has_mass = true;
    iu.mass = 0.1f;
    iu.has_com = true;
    iu.com = {0.0f, 0.0f, 0.1f};
    rrt.update_link_inertial(iu);

    std::vector<float> path(static_cast<std::size_t>(4) * rinfo.max_path_nodes * D, 0.0f);
    std::vector<std::int32_t> pcount(4, 0), iters(4, 0);
    std::vector<std::uint8_t> succ(4, 0u);

    // 5a. Direct collision-free path
    vkrobo::RrtRequest req;
    req.start_position = q_home.data();
    req.goal_position = q_goal.data();
    req.path = path.data();
    req.path_count = pcount.data();
    req.success = succ.data();
    req.iterations = iters.data();
    req.num_plans = 1;
    check(rrt.plan(req, err), backend_label + " rrt direct: plan ok");
    check(succ[0] == 1u && pcount[0] == 2 && iters[0] == 0,
          backend_label + " rrt direct: success=1, count=2, iter=0");
    for (int j = 0; j < D; ++j) {
      check(std::abs(path[j] - q_home[j]) < 1.0e-5f &&
                std::abs(path[D + j] - q_goal[j]) < 1.0e-5f,
            backend_label + " rrt direct: endpoints match");
    }

    // 5b. Identical start & goal
    req.goal_position = q_home.data();
    check(rrt.plan(req, err) && succ[0] == 1u && pcount[0] == 2,
          backend_label + " rrt identical: success=1, count=2");

    // 5c. Long direct edge (> max_extension_distance=1.24)
    std::vector<float> q_long = q_home;
    q_long[6] = -0.8f;  // delta = 1.6 > 1.24
    req.goal_position = q_long.data();
    check(rrt.plan(req, err) && succ[0] == 1u && pcount[0] == 2 && iters[0] == 0,
          backend_label + " rrt long direct: uncapped by max_extension_distance");

    // 5d. Paired batched candidates & plan_valid mask
    std::vector<float> b_start(2 * D), b_goal(2 * D);
    std::copy(q_home.begin(), q_home.end(), b_start.begin());
    b_start[0] = 100.0f;  // invalid joint limit
    std::copy(q_home.begin(), q_home.end(), b_start.begin() + D);
    std::copy(q_goal.begin(), q_goal.end(), b_goal.begin());
    std::copy(q_goal.begin(), q_goal.end(), b_goal.begin() + D);
    std::vector<std::uint8_t> pvalid = {0u, 1u};
    req.start_position = b_start.data();
    req.goal_position = b_goal.data();
    req.num_plans = 2;
    req.plan_valid = pvalid.data();
    check(rrt.plan(req, err) && succ[0] == 0u && succ[1] == 1u && pcount[0] == 0 && pcount[1] == 2,
          backend_label + " rrt batched masked {0,1}");

    b_start[0] = q_home[0];
    pvalid = {1u, 1u};
    check(rrt.plan(req, err) && succ[0] == 1u && succ[1] == 1u && pcount[0] == 2 && pcount[1] == 2,
          backend_label + " rrt batched {1,1}");

    // 5e. Obstacle planning + determinism + edge-by-edge collision validity
    // Uses exact upstream rrt_test.cpp:92-95,213-216 start, goal, and mid_path_obstacle.
    const std::vector<float> rrt_start = {0.0f, -1.3f, 0.0f, -2.5f, 0.0f, 1.5f, 0.8f};
    const std::vector<float> rrt_goal = {0.4f, -0.5f, 0.3f, -1.7f, 0.2f, 1.4f, 0.6f};
    scene.add_cuboid(
        {0.218f, 0.126f, 0.723f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.02f, 0.02f, 0.02f},
        1u);

    req.start_position = rrt_start.data();
    req.goal_position = rrt_goal.data();
    req.num_plans = 1;
    req.plan_valid = nullptr;
    rrt.reset_seed();
    check(rrt.plan(req, err), backend_label + " rrt obstacle plan 1");
    check(succ[0] == 1u && pcount[0] > 2 && iters[0] > 0,
          backend_label + " rrt obstacle: success=" + std::to_string(succ[0]) +
              " count=" + std::to_string(pcount[0]) + " iter=" + std::to_string(iters[0]));
    const std::int32_t saved_cnt = pcount[0];
    const std::int32_t saved_it = iters[0];

    // Determinism after reset_seed
    rrt.reset_seed();
    check(rrt.plan(req, err) && succ[0] == 1u && pcount[0] == saved_cnt && iters[0] == saved_it,
          backend_label + " rrt obstacle: reset_seed deterministic replay");

    // Verify every consecutive edge (p[e], p[e+1]) is directly collision-free
    std::vector<float> edge_path(static_cast<std::size_t>(rinfo.max_path_nodes) * D, 0.0f);
    std::int32_t ecnt = 0, eiter = 0;
    std::uint8_t esucc = 0u;
    for (std::int32_t e = 0; e + 1 < saved_cnt; ++e) {
      vkrobo::RrtRequest ereq;
      ereq.start_position = path.data() + static_cast<std::size_t>(e) * D;
      ereq.goal_position = path.data() + static_cast<std::size_t>(e + 1) * D;
      ereq.path = edge_path.data();
      ereq.path_count = &ecnt;
      ereq.success = &esucc;
      ereq.iterations = &eiter;
      ereq.num_plans = 1;
      check(rrt.plan(ereq, err) && esucc == 1u && ecnt == 2,
            backend_label + " rrt obstacle: edge " + std::to_string(e) + " collision-free");
    }
  }

  // --- Suite 6: motion_planner_test.cpp ---
  {
    std::cout << "  [Suite 6] motion_planner_test (" << backend_label << ")...\n";
    // 6a. Default config assertions
    vkrobo::MotionPlanningConfig def_cfg;
    check(def_cfg.trajectory_optimization.max_iterations == 50 &&
              def_cfg.trajectory_optimization.initial_check_interval == 50 &&
              def_cfg.trajectory_optimization.refinement_iterations == 25 &&
              def_cfg.trajectory_optimization.finetune_attempts == 1 &&
              def_cfg.trajectory_optimization.enable_timeopt == true &&
              std::abs(def_cfg.trajectory_optimization.initial_dt_scale - 1.25f) < 1e-6f &&
              std::abs(def_cfg.trajectory_optimization.finetune_dt_scale - 0.6f) < 1e-6f &&
              def_cfg.trajectory_optimization.constraint_tolerance == 0.0f,
          backend_label + " motion_planner: default TrajOpt config");
    check(vkrobo::PoseMotionPlanningRequest{}.finetune_attempts == 1 &&
              vkrobo::PoseMotionPlanningRequest{}.max_attempts == 20 &&
              std::abs(def_cfg.inverse_kinematics.cspace_rank_weight - 5.0f) < 1e-6f,
          backend_label + " motion_planner: default Pose/IK config");

    vkrobo::SceneRuntime scene;
    vkrobo::MotionPlanningConfig cfg;
    cfg.trajectory_optimization.num_seeds = 4;
    cfg.trajectory_optimization.enable_timeopt = true;
    cfg.rrt.max_plans = 4;
    cfg.inverse_kinematics.num_seeds = 8;

    vkrobo::MotionPlanner planner(base_art, backend, cfg, &scene);
    const auto pinfo = planner.info();
    check(pinfo.num_dof == 7 && pinfo.num_knots == 16 && pinfo.trajectory_steps == 81 &&
              pinfo.max_rrt_path_nodes >= 2,
          backend_label + " motion_planner: info dimensions");

    // Attachment & inertial update
    vkrobo::SphereAttachment att;
    att.link_name = "attached_object";
    att.spheres = {{{0.0f, 0.0f, 0.1f}, 0.01f}};
    planner.attach_object(att);
    vkrobo::LinkInertialUpdate iu;
    iu.link_name = "attached_object";
    iu.has_mass = true;
    iu.mass = 0.1f;
    planner.update_link_inertial(iu);

    std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots) * D, 0.0f);
    std::vector<float> tpos(static_cast<std::size_t>(pinfo.trajectory_steps) * D, 0.0f);
    std::vector<float> tvel(static_cast<std::size_t>(pinfo.trajectory_steps) * D, 0.0f);
    std::vector<float> tacc(static_cast<std::size_t>(pinfo.trajectory_steps) * D, 0.0f);
    std::vector<float> tjerk(static_cast<std::size_t>(pinfo.trajectory_steps) * D, 0.0f);
    std::uint8_t ok = 0u, used_rrt = 0u;
    std::int32_t rrt_it = 0, sel_seed = -1, plan_att = 0;
    float cost = 0.0f, ccost = 0.0f, dt = 0.0f, perr = 0.0f, oerr = 0.0f;

    // 6b. Direct joint-space plan()
    vkrobo::MotionPlanningRequest mreq;
    mreq.start_position = q_home.data();
    mreq.goal_position = q_goal.data();
    mreq.optimized_knots = knots.data();
    mreq.trajectory_position = tpos.data();
    mreq.trajectory_velocity = tvel.data();
    mreq.trajectory_acceleration = tacc.data();
    mreq.trajectory_jerk = tjerk.data();
    mreq.success = &ok;
    mreq.cost = &cost;
    mreq.collision_cost = &ccost;
    mreq.trajectory_dt = &dt;
    mreq.used_rrt = &used_rrt;
    mreq.rrt_iterations = &rrt_it;
    mreq.selected_seed = &sel_seed;

    check(planner.plan(mreq, err) && ok == 1u && used_rrt == 0u && rrt_it == 0 &&
              ccost == 0.0f && dt > 0.0f && planner.last_rrt_calls() == 0,
          backend_label + " motion_planner: direct plan()");

    // TimeOpt timing controls
    const auto to_traj = planner.timeopt_trajectory();
    check(to_traj.timing_controls != nullptr && to_traj.num_timing_controls == 32,
          backend_label + " motion_planner: TimeOpt 32 timing controls");
    bool tc_ok = true;
    for (int i = 0; i < 32; ++i) {
      if (!std::isfinite(to_traj.timing_controls[i]) || to_traj.timing_controls[i] <= 0.0f) {
        tc_ok = false;
      }
    }
    check(tc_ok, backend_label + " motion_planner: TimeOpt timing controls finite > 0");

    // 6c. Non-static start velocity/acceleration & reset to static
    std::vector<float> svel(D, 0.0f), sacc(D, 0.0f);
    svel[0] = 0.1f;
    sacc[0] = 0.05f;
    mreq.start_velocity = svel.data();
    mreq.start_acceleration = sacc.data();
    check(planner.plan(mreq, err) && ok == 1u, backend_label + " motion_planner: non-static start");
    check(std::abs(tvel[0] - 0.1f) < 1.0e-4f && std::abs(tacc[0] - 0.05f) < 1.0e-3f,
          backend_label + " motion_planner: non-static start vel/acc preserved");

    mreq.start_velocity = nullptr;
    mreq.start_acceleration = nullptr;
    planner.detach_object("attached_object");
    check(planner.plan(mreq, err) && ok == 1u && used_rrt == 0u &&
              std::abs(tvel[0]) < 1.0e-5f && std::abs(tacc[0]) < 1.0e-4f,
          backend_label + " motion_planner: reset to static & post-detach replay");

    // 6d. plan_pose() with FK goal & RRT fallback
    vkrobo::KinematicsOutput fk_goal{};
    check(backend.compute_kinematics(q_goal, 1, fk_goal, err), backend_label + " motion_planner: goal FK");

    std::vector<float> sel_goal(D, 0.0f);
    vkrobo::PoseMotionPlanningRequest preq;
    preq.goal_positions = fk_goal.tool_positions.data();
    preq.goal_quaternions = fk_goal.tool_quaternions_wxyz.data();
    preq.current_position = q_home.data();
    preq.optimized_knots = knots.data();
    preq.trajectory_position = tpos.data();
    preq.trajectory_velocity = tvel.data();
    preq.trajectory_acceleration = tacc.data();
    preq.trajectory_jerk = tjerk.data();
    preq.success = &ok;
    preq.cost = &cost;
    preq.collision_cost = &ccost;
    preq.trajectory_dt = &dt;
    preq.used_rrt = &used_rrt;
    preq.rrt_iterations = &rrt_it;
    preq.selected_goal_position = sel_goal.data();
    preq.position_error = &perr;
    preq.orientation_error = &oerr;
    preq.selected_seed = &sel_seed;
    preq.planning_attempts = &plan_att;

    check(planner.plan_pose(preq, err) && ok == 1u && used_rrt == 0u && plan_att == 1 &&
              perr <= cfg.inverse_kinematics.position_tolerance &&
              oerr <= cfg.inverse_kinematics.orientation_tolerance,
          backend_label + " motion_planner: plan_pose() direct");

    // RRT fallback policy (enable_graph_attempt = 0)
    preq.enable_graph_attempt = 0;
    check(planner.plan_pose(preq, err) && ok == 1u && used_rrt == 1u &&
              plan_att == 1 && planner.last_rrt_calls() == 1 && planner.last_rrt_time() > 0.0,
          backend_label + " motion_planner: plan_pose() RRT fallback");

    // 6e. Larger LM seed pool staging (num_seeds=4, lm_num_seeds=32)
    {
      vkrobo::MotionPlanningConfig lm_cfg = cfg;
      lm_cfg.inverse_kinematics.num_seeds = 4;
      lm_cfg.inverse_kinematics.lm_num_seeds = 32;
      lm_cfg.inverse_kinematics.lm_iterations = 2;
      lm_cfg.inverse_kinematics.lbfgs_iterations = 2;
      vkrobo::MotionPlanner lm_planner(base_art, backend, lm_cfg, &scene);
      std::vector<float> seeds32(32u * D, 0.5f);
      std::copy(q_goal.begin(), q_goal.end(), seeds32.begin() + 31u * D);
      vkrobo::PoseMotionPlanningRequest lpreq = preq;
      lpreq.enable_graph_attempt = 1;
      lpreq.ik_seed_positions = seeds32.data();
      check(lm_planner.plan_pose(lpreq, err) && ok == 1u,
            backend_label + " motion_planner: LM 32-seed pool staging");
    }

    // 6f. plan_pose_waypoints()
    {
      vkrobo::WaypointMotionPlanningRequest wreq;
      wreq.motion = preq;
      wreq.motion.enable_graph_attempt = 1;
      wreq.positions = fk_goal.tool_positions.data();
      wreq.quaternions = fk_goal.tool_quaternions_wxyz.data();
      wreq.num_waypoints = 1;
      wreq.outer_iterations = 1;
      check(planner.plan_pose_waypoints(wreq, err) && ok == 1u,
            backend_label + " motion_planner: plan_pose_waypoints()");
    }

    // 6g. plan_grasp() — unreachable + 2-grasp full 3-phase
    {
      std::vector<float> gpos = {
          10.0f, 10.0f, 10.0f,  // grasp 0: unreachable
          fk_goal.tool_positions[0], fk_goal.tool_positions[1], fk_goal.tool_positions[2],
      };
      std::vector<float> gquat = {
          1.0f, 0.0f, 0.0f, 0.0f,
          fk_goal.tool_quaternions_wxyz[0], fk_goal.tool_quaternions_wxyz[1],
          fk_goal.tool_quaternions_wxyz[2], fk_goal.tool_quaternions_wxyz[3],
      };

      struct PhaseBuf {
        std::vector<float> k, p, v, a, j;
        std::uint8_t s = 0u, ur = 0u;
        std::int32_t ri = 0, ss = -1, pa = 0;
        float c = 0.0f, cc = 0.0f, dt = 0.0f;
        vkrobo::GraspPhaseOutput view(std::int32_t K, std::int32_t H, std::int32_t Dof) {
          k.assign(static_cast<std::size_t>(K) * Dof, 0.0f);
          p.assign(static_cast<std::size_t>(H) * Dof, 0.0f);
          v.assign(static_cast<std::size_t>(H) * Dof, 0.0f);
          a.assign(static_cast<std::size_t>(H) * Dof, 0.0f);
          j.assign(static_cast<std::size_t>(H) * Dof, 0.0f);
          vkrobo::GraspPhaseOutput o;
          o.optimized_knots = k.data();
          o.trajectory_position = p.data();
          o.trajectory_velocity = v.data();
          o.trajectory_acceleration = a.data();
          o.trajectory_jerk = j.data();
          o.success = &s;
          o.cost = &c;
          o.collision_cost = &cc;
          o.trajectory_dt = &dt;
          o.used_rrt = &ur;
          o.rrt_iterations = &ri;
          o.selected_seed = &ss;
          o.planning_attempts = &pa;
          return o;
        }
      };

      PhaseBuf pb_app, pb_grasp, pb_lift;
      std::uint8_t g_ok = 0u, gs_ok = 0u;
      std::int32_t gs_idx = -1;
      std::vector<float> gs_q(D, 0.0f);

      vkrobo::GraspPlanningRequest greq;
      greq.grasp_positions = gpos.data();
      greq.grasp_quaternions = gquat.data();
      greq.current_position = q_home.data();
      greq.num_grasps = 1;  // only unreachable candidate 0
      greq.approach = pb_app.view(pinfo.num_knots, pinfo.trajectory_steps, D);
      greq.grasp = pb_grasp.view(pinfo.num_knots, pinfo.trajectory_steps, D);
      greq.lift = pb_lift.view(pinfo.num_knots, pinfo.trajectory_steps, D);
      greq.success = &g_ok;
      greq.goalset_success = &gs_ok;
      greq.goalset_index = &gs_idx;
      greq.selected_grasp_configuration = gs_q.data();
      greq.grasp_approach_offset = -0.02f;
      greq.grasp_lift_offset = 0.02f;
      greq.grasp_lift_in_tool_frame = false;

      const auto st_unreach = planner.plan_grasp(greq, err);
      check(st_unreach == vkrobo::GraspPlanningStatus::kGoalsetUnreachable && g_ok == 0u,
            backend_label + " motion_planner: plan_grasp unreachable -> kGoalsetUnreachable");

      // 2 grasps -> selects index 1 and completes Approach + Grasp + Lift
      greq.num_grasps = 2;
      greq.phase_execution_speed_scales = {0.5f, 0.0f, 0.8f};
      const auto st_ok = planner.plan_grasp(greq, err);
      check(st_ok == vkrobo::GraspPlanningStatus::kSuccess && g_ok == 1u && gs_ok == 1u &&
                gs_idx == 1 && pb_app.s == 1u && pb_grasp.s == 1u && pb_lift.s == 1u,
            backend_label + " motion_planner: plan_grasp 3-phase SUCCESS (idx=1)");
      check(std::abs(planner.config().trajectory_optimization.execution_speed_scale - 1.0f) < 1.0e-6f,
            backend_label + " motion_planner: plan_grasp restores execution_speed_scale");

      // TrajOpt goalset selection + optional goalset_success == nullptr
      greq.use_trajopt_for_goalset_selection = true;
      greq.goalset_success = nullptr;
      const auto st_to_sel = planner.plan_grasp(greq, err);
      check(st_to_sel == vkrobo::GraspPlanningStatus::kSuccess && g_ok == 1u && gs_idx == 1,
            backend_label + " motion_planner: plan_grasp use_trajopt_for_goalset_selection");

      // RAII exception safety: disable_collision_links + speed scale restored when inertial update throws
      greq.use_trajopt_for_goalset_selection = false;
      greq.disable_collision_links = {"panda_leftfinger"};
      vkrobo::LinkInertialUpdate bad_iu;
      bad_iu.link_name = "nonexistent_link";
      bad_iu.has_mass = true;
      bad_iu.mass = 1.0f;
      greq.phase_inertial_updates = {{bad_iu}};
      const auto finger_slots = planner.shared_model()->link_sphere_slots("panda_leftfinger");
      const float orig_finger_r =
          planner.shared_model()->link_spheres()[static_cast<std::size_t>(finger_slots[0]) * 4u + 3u];
      bool threw_inertial = false;
      try {
        (void)planner.plan_grasp(greq, err);
      } catch (const std::invalid_argument&) {
        threw_inertial = true;
      }
      check(threw_inertial, backend_label + " motion_planner: bad phase_inertial_updates throws");
      const float restored_finger_r =
          planner.shared_model()->link_spheres()[static_cast<std::size_t>(finger_slots[0]) * 4u + 3u];
      check(restored_finger_r == orig_finger_r,
            backend_label + " motion_planner: disable_collision_links restored on exception");
    }

    // 6h. Paired per-seed seed_valid = {0,0,0,1}
    {
      std::vector<float> s_starts(4 * D, 0.0f), s_goals(4 * D, 0.0f);
      for (int s = 0; s < 4; ++s) {
        std::copy(q_home.begin(), q_home.end(), s_starts.begin() + s * D);
        std::copy(q_goal.begin(), q_goal.end(), s_goals.begin() + s * D);
      }
      // Seed 3 has start == goal == q_goal
      std::copy(q_goal.begin(), q_goal.end(), s_starts.begin() + 3 * D);
      std::vector<std::uint8_t> svalid = {0u, 0u, 0u, 1u};
      vkrobo::MotionPlanningRequest sreq = mreq;
      sreq.seed_start_positions = s_starts.data();
      sreq.seed_goal_positions = s_goals.data();
      sreq.seed_valid = svalid.data();
      check(planner.plan(sreq, err) && ok == 1u && sel_seed == 3,
            backend_label + " motion_planner: seed_valid {0,0,0,1} -> selected_seed==3");
    }

    // 6i. Grasp rejection without direct TrajOpt + RRT-seeded planning around obstacle
    // Uses exact upstream motion_planner_test.cpp:796-842 mid_path_obstacle.
    {
      vkrobo::MotionPlanningConfig rrt_only_cfg = cfg;
      rrt_only_cfg.attempt_direct_trajectory_optimization = false;
      const std::vector<float> obs_start = {0.0f, -1.3f, 0.0f, -2.5f, 0.0f, 1.5f, 0.8f};
      const std::vector<float> obs_goal = {0.4f, -0.5f, 0.3f, -1.7f, 0.2f, 1.4f, 0.6f};
      vkrobo::SceneRuntime obs_scene;
      obs_scene.add_cuboid(
          {0.218f, 0.126f, 0.723f},
          {1.0f, 0.0f, 0.0f, 0.0f},
          {0.02f, 0.02f, 0.02f},
          1u);

      vkrobo::MotionPlanner rrt_planner(base_art, backend, rrt_only_cfg, &obs_scene);
      bool threw_grasp = false;
      try {
        vkrobo::GraspPlanningRequest dummy;
        dummy.plan_approach_to_grasp = true;
        (void)rrt_planner.plan_grasp(dummy, err);
      } catch (const std::invalid_argument&) {
        threw_grasp = true;
      }
      check(threw_grasp, backend_label + " motion_planner: plan_grasp throws when !attempt_direct");

      std::vector<std::uint8_t> obs_svalid = {0u, 0u, 0u, 1u};
      vkrobo::MotionPlanningRequest oreq = mreq;
      oreq.start_position = obs_start.data();
      oreq.goal_position = obs_goal.data();
      oreq.seed_valid = obs_svalid.data();
      oreq.attempt_direct_trajectory_optimization = false;
      check(rrt_planner.plan(oreq, err) && ok == 1u && used_rrt == 1u && rrt_it > 0 &&
                sel_seed == 3 && ccost == 0.0f,
            backend_label + " motion_planner: RRT-seeded obstacle avoidance (ok=" +
                std::to_string(ok) + " used_rrt=" + std::to_string(used_rrt) +
                " rrt_it=" + std::to_string(rrt_it) + " sel=" + std::to_string(sel_seed) +
                " ccost=" + std::to_string(ccost) + ")");
    }
  }

  // --- Suite 7: planner_ik_model_test.cpp ---
  {
    std::cout << "  [Suite 7] planner_ik_model_test (" << backend_label << ")...\n";
    vkrobo::SceneRuntime scene;
    vkrobo::MotionPlanningConfig cfg;
    cfg.trajectory_optimization.num_seeds = 4;
    cfg.rrt.max_plans = 4;
    cfg.inverse_kinematics.num_seeds = 8;
    cfg.inverse_kinematics.check_effort_limits = true;

    vkrobo::MotionPlanner planner(base_art, backend, cfg, &scene);
    auto shared_ik = planner.create_inverse_kinematics(cfg.inverse_kinematics);

    vkrobo::KinematicsOutput fk_home{};
    check(backend.compute_kinematics(q_home, 1, fk_home, err), backend_label + " planner_ik_model: FK");

    vkrobo::IkSolveRequest req;
    req.goal_positions = fk_home.tool_positions;
    req.goal_quaternions_wxyz = fk_home.tool_quaternions_wxyz;
    req.current_positions = q_home;
    req.batch_size = 1;
    req.num_goalset = 1;
    req.num_solutions = 1;

    vkrobo::IkSolveResult res{};
    // 1. Empty scene -> succeeds
    check(shared_ik->solve(req, res, err) && res.success[0] == 1u,
          backend_label + " planner_ik_model: 1. empty scene succeeds");

    // 2. Blocking cuboid -> fails
    const auto h_block = scene.add_cuboid({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
                                          {4.0f, 4.0f, 4.0f}, 1u);
    check(shared_ik->solve(req, res, err) && res.success[0] == 0u,
          backend_label + " planner_ik_model: 2. blocking cuboid fails");

    // 3. Disable obstacle -> recovers
    scene.set_enabled(h_block, false);
    check(shared_ik->solve(req, res, err) && res.success[0] == 1u,
          backend_label + " planner_ik_model: 3. disable cuboid recovers");

    // 4. Add distant small obstacle & attach huge radius=10 sphere -> fails
    scene.add_cuboid({2.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.2f, 0.2f, 0.2f}, 1u);
    vkrobo::SphereAttachment huge_att;
    huge_att.link_name = "attached_object";
    huge_att.spheres = {{{0.0f, 0.0f, 0.0f}, 10.0f}};
    planner.attach_object(huge_att);
    check(shared_ik->solve(req, res, err) && res.success[0] == 0u,
          backend_label + " planner_ik_model: 4. huge attach_object fails");

    // 5. Detach -> recovers
    planner.detach_object("attached_object");
    check(shared_ik->solve(req, res, err) && res.success[0] == 1u,
          backend_label + " planner_ik_model: 5. detach_object recovers");

    // 6. Heavy inertial payload (mass=1000, com={0.5,0,0.1}) -> fails effort limit
    vkrobo::LinkInertialUpdate heavy;
    heavy.link_name = "attached_object";
    heavy.has_mass = true;
    heavy.mass = 1000.0f;
    heavy.has_com = true;
    heavy.com = {0.5f, 0.0f, 0.1f};
    planner.update_link_inertial(heavy);
    check(shared_ik->solve(req, res, err) && res.success[0] == 0u,
          backend_label + " planner_ik_model: 6. heavy payload fails effort limit");

    // 7. Light inertial payload (mass=0.1) -> recovers
    heavy.mass = 0.1f;
    planner.update_link_inertial(heavy);
    check(shared_ik->solve(req, res, err) && res.success[0] == 1u,
          backend_label + " planner_ik_model: 7. light payload recovers");
  }
}

// ============================================================================
// Suite 8: C ABI Golden & Error Contract Test (CPU & Vulkan)
// ============================================================================
void test_c_api_suite(const std::string& phase1_dir, const std::string& spirv_dir) {
  std::cout << "[Suite 8] c_api_test (CPU & Vulkan vs Phase 1 CUDA v0.9.0 golden)...\n";
  const std::string art_dir = phase1_dir + "/robot_artifact";

  std::vector<float> q_in, ref_pos, ref_quat, ref_jac;
  check(read_bin_f32(phase1_dir + "/q_input.bin", q_in), "c_api: load q_input.bin");
  check(read_bin_f32(phase1_dir + "/fk_tool_position.bin", ref_pos), "c_api: load fk_tool_position.bin");
  check(read_bin_f32(phase1_dir + "/fk_tool_quaternion_wxyz.bin", ref_quat), "c_api: load fk_tool_quaternion_wxyz.bin");
  check(read_bin_f32(phase1_dir + "/fk_jacobian.bin", ref_jac), "c_api: load fk_jacobian.bin");

  // Error contracts
  VkroboRobotRuntime* null_rt = nullptr;
  check(vkrobo_robot_create(nullptr, VKROBO_BACKEND_CPU, nullptr, &null_rt) == -1 &&
            std::strlen(vkrobo_last_error()) > 0u,
        "c_api: null artifact_dir fails with error");
  check(vkrobo_robot_create(art_dir.c_str(), 99, nullptr, &null_rt) == -1,
        "c_api: invalid backend kind fails");
  vkrobo_robot_destroy(nullptr);  // must be null-safe

  const std::array<int, 2> backends = {VKROBO_BACKEND_CPU, VKROBO_BACKEND_VULKAN};
  for (int bk : backends) {
    VkroboRobotRuntime* rt = nullptr;
    const int rc = vkrobo_robot_create(
        art_dir.c_str(), bk, bk == VKROBO_BACKEND_VULKAN ? spirv_dir.c_str() : nullptr, &rt);
    if (bk == VKROBO_BACKEND_VULKAN && rc != 0) {
      std::cout << "  [c_api] Vulkan skipped: " << vkrobo_last_error() << "\n";
      continue;
    }
    check(rc == 0 && rt != nullptr, "c_api: create runtime");

    VkroboRobotInfo info{};
    check(vkrobo_robot_get_info(rt, &info) == 0 &&
              info.num_links == 13 && info.num_dof == 7 && info.num_tool_frames == 1,
          "c_api: get_info matches Franka");
    check(std::string(vkrobo_robot_joint_name(rt, 0)) == "panda_joint1", "c_api: joint_name(0)");
    check(vkrobo_robot_joint_name(rt, 99) == nullptr, "c_api: OOB joint_name returns NULL");
    check(std::string(vkrobo_robot_tool_frame_name(rt, 0)) == "panda_hand", "c_api: tool_frame_name(0)");
    check(vkrobo_robot_tool_frame_name(rt, -1) == nullptr, "c_api: OOB tool_frame_name returns NULL");

    const int B = static_cast<int>(q_in.size()) / info.num_dof;
    std::vector<float> out_pos(ref_pos.size(), 0.0f);
    std::vector<float> out_quat(ref_quat.size(), 0.0f);
    std::vector<float> out_jac(ref_jac.size(), 0.0f);

    VkroboKinematicsRequest kreq{};
    kreq.joint_positions = q_in.data();
    kreq.link_positions = out_pos.data();
    kreq.link_quaternions = out_quat.data();
    kreq.link_jacobians = out_jac.data();
    kreq.batch_size = B;
    kreq.horizon = 1;

    check(vkrobo_robot_compute_kinematics(rt, &kreq) == 0, "c_api: compute_kinematics");

    float max_pos_err = 0.0f, max_jac_err = 0.0f;
    for (std::size_t i = 0; i < ref_pos.size(); ++i) {
      max_pos_err = std::max(max_pos_err, std::abs(out_pos[i] - ref_pos[i]));
    }
    for (std::size_t i = 0; i < ref_jac.size(); ++i) {
      max_jac_err = std::max(max_jac_err, std::abs(out_jac[i] - ref_jac[i]));
    }
    float max_quat_err = 0.0f;
    for (int b = 0; b < B; ++b) {
      float dot = 0.0f;
      for (int c = 0; c < 4; ++c) dot += out_quat[b * 4 + c] * ref_quat[b * 4 + c];
      max_quat_err = std::max(max_quat_err, std::abs(1.0f - std::abs(dot)));
    }
    check(max_pos_err < 1.0e-5f && max_quat_err < 1.0e-5f && max_jac_err < 1.0e-4f,
          "c_api: FK/Jacobian matches CUDA v0.9.0 golden");

    kreq.batch_size = 0;
    check(vkrobo_robot_compute_kinematics(rt, &kreq) == -1, "c_api: batch_size=0 fails");
    vkrobo_robot_destroy(rt);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0]
              << " <phase1_golden_dir> <phase3a_golden_dir> <spirv_dir>\n";
    return 2;
  }
  const std::string phase1_dir = argv[1];
  const std::string phase3a_dir = argv[2];
  const std::string spirv_dir = argv[3];

  test_sphere_fit_suite();
  test_grasp_pose_preparation_suite();
  test_grasp_collision_policy_suite();
  test_c_api_suite(phase1_dir, spirv_dir);

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(phase1_dir + "/robot_artifact", art, err)) {
    std::cerr << "[FAIL] load_robot_artifact: " << err << "\n";
    return 1;
  }
  if (!vkrobo::load_robot_dynamics_extension(phase3a_dir, art, err)) {
    std::cerr << "[FAIL] load_robot_dynamics_extension: " << err << "\n";
    return 1;
  }

  // CPU backend
  {
    auto cpu = vkrobo::create_cpu_backend(art);
    run_backend_suites("CPU", art, *cpu);
  }

  // Vulkan backend with VK_LAYER_KHRONOS_validation
  {
    auto vk = vkrobo::create_vulkan_backend(art, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
    if (!vk) {
      std::cerr << "[FAIL] create_vulkan_backend: " << err << "\n";
      return 1;
    }
    run_backend_suites("Vulkan", art, *vk);
    check(vk->validation_error_count() == 0u,
          "Vulkan validation_error_count == 0 (got " +
              std::to_string(vk->validation_error_count()) + ")");
  }

  if (g_failures > 0) {
    std::cerr << "Phase 3-B legacy unit test FAILED with " << g_failures << " failure(s).\n";
    return 1;
  }
  std::cout << "ALL Phase 3-B legacy unit tests (7 upstream suites + C ABI) PASSED!\n";
  return 0;
}
