// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Deterministic QA hardening tests for C++ Critical-CRAP and 0%-coverage core modules:
// c_api, attachment (SharedRobotModel), grasp_collision, rrt (obstacle-blocked BiRRT),
// mapper3d (cpu_pba3d_fallback), and Vulkan vs CPU parity on bound_cost & rnea_forward.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/advanced_costs_planners.h"
#include "vkrobo/artifact.h"
#include "vkrobo/attachment.h"
#include "vkrobo/c_api.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/grasp_collision.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/rrt.h"
#include "vkrobo/scene.h"
#include "test_vulkan_env.h"

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

// ---------------------------------------------------------------------------
// 1. c_api.cpp (was 0.0% coverage)
// ---------------------------------------------------------------------------
void test_c_api(const std::string& artifact_dir, const std::string& spirv_dir) {
  // Null / invalid creation errors
  VkroboRobotRuntime* rt = nullptr;
  CHECK(vkrobo_robot_create(nullptr, VKROBO_BACKEND_CPU, nullptr, &rt) != 0,
        "c_api: null artifact_dir must fail");
  CHECK(vkrobo_robot_create(artifact_dir.c_str(), VKROBO_BACKEND_CPU, nullptr, nullptr) != 0,
        "c_api: null runtime out ptr must fail");
  CHECK(vkrobo_robot_create("/nonexistent/dir", VKROBO_BACKEND_CPU, nullptr, &rt) != 0,
        "c_api: nonexistent artifact_dir must fail");
  CHECK(std::strlen(vkrobo_last_error()) > 0, "c_api: last_error must be populated");
  CHECK(vkrobo_robot_create(artifact_dir.c_str(), 99, nullptr, &rt) != 0,
        "c_api: invalid backend enum must fail");
  vkrobo_robot_destroy(nullptr);  // must be safe no-op

  // Vulkan backend with null or empty spirv_dir must fail
  CHECK(vkrobo_robot_create(artifact_dir.c_str(), VKROBO_BACKEND_VULKAN, nullptr, &rt) != 0,
        "c_api: Vulkan with null spirv_dir must fail");
  CHECK(vkrobo_robot_create(artifact_dir.c_str(), VKROBO_BACKEND_VULKAN, "", &rt) != 0,
        "c_api: Vulkan with empty spirv_dir must fail");

  // Valid CPU creation + info + names
  CHECK(vkrobo_robot_create(artifact_dir.c_str(), VKROBO_BACKEND_CPU, nullptr, &rt) == 0 && rt != nullptr,
        "c_api: CPU create must succeed");
  VkroboRobotInfo info{};
  CHECK(vkrobo_robot_get_info(nullptr, &info) != 0, "c_api: get_info null rt fails");
  CHECK(vkrobo_robot_get_info(rt, nullptr) != 0, "c_api: get_info null out fails");
  CHECK(vkrobo_robot_get_info(rt, &info) == 0, "c_api: get_info succeeds");
  CHECK(info.num_dof == 7 && info.num_tool_frames >= 1 && info.num_links > 7,
        "c_api: franka dimensions match spec");

  CHECK(vkrobo_robot_joint_name(rt, 0) != nullptr, "c_api: joint_name(0) valid");
  CHECK(vkrobo_robot_joint_name(rt, -1) == nullptr, "c_api: joint_name(-1) null");
  CHECK(vkrobo_robot_joint_name(rt, info.num_dof) == nullptr, "c_api: joint_name(D) null");
  CHECK(vkrobo_robot_tool_frame_name(rt, 0) != nullptr, "c_api: tool_frame_name(0) valid");
  CHECK(vkrobo_robot_tool_frame_name(rt, -1) == nullptr, "c_api: tool_frame_name(-1) null");
  CHECK(vkrobo_robot_tool_frame_name(rt, info.num_tool_frames) == nullptr, "c_api: tool_frame_name(T) null");

  // Kinematics request error guards (test batch_size == 0 and horizon == 0 with all non-null buffers)
  CHECK(vkrobo_robot_compute_kinematics(nullptr, nullptr) != 0, "c_api: null rt/req fails");
  float dummy_q[7] = {};
  float dummy_p[3] = {};
  float dummy_quat[4] = {};
  float dummy_j[42] = {};
  VkroboKinematicsRequest bad_req{};
  bad_req.joint_positions = dummy_q;
  bad_req.link_positions = dummy_p;
  bad_req.link_quaternions = dummy_quat;
  bad_req.link_jacobians = dummy_j;
  bad_req.batch_size = 0;
  bad_req.horizon = 1;
  CHECK(vkrobo_robot_compute_kinematics(rt, &bad_req) != 0, "c_api: batch_size=0 fails");
  bad_req.batch_size = 1;
  bad_req.horizon = 0;
  CHECK(vkrobo_robot_compute_kinematics(rt, &bad_req) != 0, "c_api: horizon=0 fails");

  // Valid CPU kinematics with B=2, H=2 (so B*H != B/H)
  const int B = 2, H = 2, D = info.num_dof, T = info.num_tool_frames;
  std::vector<float> q = {
      0.0f, -0.785f, 0.0f, -2.356f, 0.0f, 1.571f, 0.785f,
      0.2f, -0.600f, 0.1f, -2.100f, -0.1f, 1.500f, 0.600f,
      0.3f, -0.500f, 0.1f, -2.000f, -0.2f, 1.400f, 0.500f,
     -0.3f, -0.400f, -0.2f, -1.800f, 0.3f, 1.300f, 0.400f,
  };
  std::vector<float> pos_cpu(static_cast<std::size_t>(B * H * T * 3), 0.0f);
  std::vector<float> quat_cpu(static_cast<std::size_t>(B * H * T * 4), 0.0f);
  std::vector<float> jac_cpu(static_cast<std::size_t>(B * H * T * 6 * D), 0.0f);
  VkroboKinematicsRequest req{};
  req.joint_positions = q.data();
  req.link_positions = pos_cpu.data();
  req.link_quaternions = quat_cpu.data();
  req.link_jacobians = jac_cpu.data();
  req.batch_size = B;
  req.horizon = H;
  CHECK(vkrobo_robot_compute_kinematics(rt, &req) == 0, "c_api: CPU compute_kinematics succeeds");

  for (int i = 0; i < B * H; ++i) {
    const float* qb = &quat_cpu[static_cast<std::size_t>(i * T * 4)];
    const float norm = std::sqrt(qb[0]*qb[0] + qb[1]*qb[1] + qb[2]*qb[2] + qb[3]*qb[3]);
    CHECK(std::fabs(norm - 1.0f) < 1e-4f, "c_api: output quaternion must be unit norm");
  }
  // Verify distinct joint states produce distinct end-effector positions and non-zero Jacobian
  const float dp03 = std::fabs(pos_cpu[0] - pos_cpu[3 * T * 3]) +
                     std::fabs(pos_cpu[1] - pos_cpu[3 * T * 3 + 1]) +
                     std::fabs(pos_cpu[2] - pos_cpu[3 * T * 3 + 2]);
  CHECK(dp03 > 1e-2f, "c_api: distinct B*H states produce distinct EE positions");
  float jac_norm = 0.0f;
  for (float v : jac_cpu) jac_norm += std::fabs(v);
  CHECK(jac_norm > 1.0f, "c_api: Jacobian output is non-zero");
  vkrobo_robot_destroy(rt);

  // Vulkan C API parity (when Vulkan available)
  VkroboRobotRuntime* rt_vk = nullptr;
  if (vkrobo_robot_create(artifact_dir.c_str(), VKROBO_BACKEND_VULKAN, spirv_dir.c_str(), &rt_vk) == 0 && rt_vk) {
    std::vector<float> pos_vk(pos_cpu.size(), 0.0f);
    std::vector<float> quat_vk(quat_cpu.size(), 0.0f);
    std::vector<float> jac_vk(jac_cpu.size(), 0.0f);
    VkroboKinematicsRequest req_vk = req;
    req_vk.link_positions = pos_vk.data();
    req_vk.link_quaternions = quat_vk.data();
    req_vk.link_jacobians = jac_vk.data();
    CHECK(vkrobo_robot_compute_kinematics(rt_vk, &req_vk) == 0, "c_api: Vulkan compute_kinematics succeeds");
    float max_pos_diff = 0.0f;
    for (std::size_t i = 0; i < pos_cpu.size(); ++i) {
      max_pos_diff = std::max(max_pos_diff, std::fabs(pos_cpu[i] - pos_vk[i]));
    }
    CHECK(max_pos_diff < 1e-4f, "c_api: Vulkan vs CPU FK position parity < 1e-4m");
    vkrobo_robot_destroy(rt_vk);
  }
}

// ---------------------------------------------------------------------------
// 2. attachment.cpp (was 8.1% coverage)
// ---------------------------------------------------------------------------
void test_attachment(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  vkrobo::SharedRobotModel model(artifact, &backend);
  const auto& ref_sph = model.reference_spheres();
  CHECK(ref_sph.size() == static_cast<std::size_t>(artifact.num_spheres) * 4u, "attachment: ref spheres size");

  // Capacity & attach/detach on attached_object
  const std::int32_t cap = model.attachment_sphere_capacity("attached_object");
  CHECK(cap >= 1, "attachment: franka has attached_object sphere slots");

  vkrobo::SphereAttachment att;
  att.link_name = "attached_object";
  att.object_in_link.position = {0.1f, 0.2f, 0.3f};
  // 90 deg rotation around Z: (x, y, z) -> (-y, x, z)
  att.object_in_link.quaternion = {0.70710678f, 0.0f, 0.0f, 0.70710678f};
  att.spheres.push_back({{0.01f, 0.02f, 0.03f}, 0.045f});
  if (cap >= 2) {
    att.spheres.push_back({{-0.02f, 0.04f, -0.01f}, 0.030f});
  }
  model.attach_object(att);

  const auto& slots = model.link_sphere_slots("attached_object");
  CHECK(!slots.empty(), "attachment: slots non-empty");
  const std::size_t s0 = static_cast<std::size_t>(slots[0]) * 4u;
  // Rotated (0.01, 0.02, 0.03) -> (-0.02, 0.01, 0.03), plus (0.1, 0.2, 0.3) -> (0.08, 0.21, 0.33)
  CHECK(std::fabs(model.link_spheres()[s0 + 0] - 0.08f) < 1e-4f &&
        std::fabs(model.link_spheres()[s0 + 1] - 0.21f) < 1e-4f &&
        std::fabs(model.link_spheres()[s0 + 2] - 0.33f) < 1e-4f &&
        std::fabs(model.link_spheres()[s0 + 3] - 0.045f) < 1e-5f,
        "attachment: attached sphere rotated & translated into link frame");
  if (slots.size() >= 3) {
    const std::size_t s2 = static_cast<std::size_t>(slots[2]) * 4u;
    CHECK(model.link_spheres()[s2 + 3] < 0.0f, "attachment: unused trailing slot disabled");
  }

  // Exceeding capacity throws
  bool threw_cap = false;
  try {
    vkrobo::SphereAttachment over = att;
    over.spheres.assign(static_cast<std::size_t>(cap + 1), {{0.0f, 0.0f, 0.0f}, 0.01f});
    model.attach_object(over);
  } catch (const std::exception&) {
    threw_cap = true;
  }
  CHECK(threw_cap, "attachment: exceeding sphere capacity throws");

  // Disable/enable link collision
  model.set_link_collision_enabled("attached_object", false);
  CHECK(model.link_spheres()[s0 + 3] < 0.0f, "attachment: disabled link has negative radius");
  model.set_link_collision_enabled("attached_object", true);
  CHECK(std::fabs(model.link_spheres()[s0 + 3] - 0.045f) < 1e-5f, "attachment: re-enabled link restores radius");

  // Collision masks
  model.set_collision_mask(0x03u);
  CHECK(model.sphere_collision_mask()[slots[0]] == 0x03u, "attachment: global collision mask applied");
  model.set_link_collision_mask("attached_object", 0x05u);
  CHECK(model.sphere_collision_mask()[slots[0]] == 0x05u, "attachment: link collision mask applied");

  // Detach restores reference spheres
  model.detach_object("attached_object");
  CHECK(model.link_spheres()[s0 + 3] == ref_sph[s0 + 3], "attachment: detach restores reference sphere");

  // Inertial updates (single & batch + error on unknown link)
  vkrobo::LinkInertialUpdate upd;
  upd.link_name = "panda_hand";
  upd.has_mass = true;
  upd.mass = 1.25f;
  upd.has_com = true;
  upd.com = {0.0f, 0.0f, 0.05f};
  upd.has_inertia = true;
  upd.inertia = {0.01f, 0.01f, 0.01f, 0.0f, 0.0f, 0.0f};
  model.update_link_inertial(upd);

  vkrobo::LinkInertialUpdates batch_upd;
  batch_upd.push_back(upd);
  model.update_links_inertial(batch_upd);

  bool threw = false;
  try {
    vkrobo::LinkInertialUpdate bad = upd;
    bad.link_name = "nonexistent_link";
    model.update_link_inertial(bad);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw, "attachment: unknown link inertial update throws");
}

// ---------------------------------------------------------------------------
// 3. grasp_collision.cpp (was 35.0% coverage)
// ---------------------------------------------------------------------------
void test_grasp_collision(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  // fit_grasp_attachment_spheres error guards
  std::vector<float> out_sph;
  const float tool_p[3] = {0.5f, 0.0f, 0.3f};
  const float tool_q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const float zero_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float nan_pt[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
  CHECK(!vkrobo::fit_grasp_attachment_spheres(nullptr, 1, tool_p, tool_q, 0.01f, out_sph),
        "grasp: null points returns false");
  CHECK(!vkrobo::fit_grasp_attachment_spheres(nan_pt, 1, tool_p, tool_q, 0.01f, out_sph),
        "grasp: NaN point returns false");
  CHECK(!vkrobo::fit_grasp_attachment_spheres(tool_p, 1, tool_p, zero_q, 0.01f, out_sph),
        "grasp: zero quaternion returns false");

  // Valid point cloud fit -> 32 spheres (128 floats)
  std::vector<float> pts = {
      0.48f, -0.02f, 0.28f,
      0.52f,  0.02f, 0.32f,
      0.50f,  0.00f, 0.30f,
      0.51f, -0.01f, 0.31f,
  };
  CHECK(vkrobo::fit_grasp_attachment_spheres(pts.data(), 4, tool_p, tool_q, 0.015f, out_sph),
        "grasp: valid target point cloud fits");
  CHECK(out_sph.size() == 32u * 4u, "grasp: produces 32 spheres");
  int active_count = 0;
  for (std::size_t i = 0; i < 32u; ++i) {
    if (out_sph[i * 4u + 3u] > 0.0f) ++active_count;
  }
  CHECK(active_count > 0, "grasp: at least one fitted sphere has positive radius");

  // GraspCollisionScope RAII save/restore + set_phase + activate_lift
  // Ensure attachment_link has exactly 32 sphere slots (as required by GraspCollisionPolicy spec)
  vkrobo::RobotArtifact grasp_art = artifact;
  std::int32_t att_link_idx = -1;
  for (std::size_t i = 0; i < grasp_art.link_names.size(); ++i) {
    if (grasp_art.link_names[i] == "attached_object") {
      att_link_idx = static_cast<std::int32_t>(i);
      break;
    }
  }
  if (att_link_idx >= 0) {
    int existing = 0;
    for (std::int32_t l : grasp_art.link_sphere_map) {
      if (l == att_link_idx) ++existing;
    }
    if (existing != 32) {
      // First verify spec error guard on non-32-slot artifact
      vkrobo::SharedRobotModel bad_model(artifact, &backend);
      vkrobo::GraspCollisionPolicy bad_pol;
      bad_pol.enabled = true;
      bad_pol.attachment_link = "attached_object";
      bad_pol.target_points = pts.data();
      bad_pol.target_point_count = 4;
      bad_pol.target_voxel_radius = 0.015f;
      bool threw_slots = false;
      try {
        vkrobo::GraspCollisionScope bad_scope(bad_model, bad_pol);
      } catch (const std::invalid_argument&) {
        threw_slots = true;
      }
      CHECK(threw_slots, "grasp: non-32-slot attachment_link throws invalid_argument");

      // Pad to exactly 32 slots for full lifecycle test
      for (int k = existing; k < 32; ++k) {
        grasp_art.link_sphere_map.push_back(att_link_idx);
        grasp_art.link_spheres.insert(grasp_art.link_spheres.end(), {0.0f, 0.0f, 0.0f, -100.0f});
        grasp_art.self_collision_offsets.push_back(0.0f);
      }
      grasp_art.num_spheres = static_cast<std::int32_t>(grasp_art.link_sphere_map.size());
    }
  }
  auto grasp_backend = vkrobo::create_cpu_backend(grasp_art);
  vkrobo::SharedRobotModel model(grasp_art, grasp_backend.get());
  const auto orig_sph = model.link_spheres();
  const auto orig_mask = model.sphere_collision_mask();
  {
    vkrobo::GraspCollisionPolicy pol;
    pol.enabled = true;
    pol.common_layers = 1u;
    pol.full_layer = 2u;
    pol.without_target_layer = 4u;
    pol.contact_layer = 8u;
    pol.contact_links = {"panda_hand"};
    pol.attachment_link = "attached_object";
    pol.target_points = pts.data();
    pol.target_point_count = 4;
    pol.target_voxel_radius = 0.015f;

    vkrobo::GraspCollisionScope scope(model, pol);
    CHECK(scope.active(), "grasp: scope active");
    const auto& att_slots = model.link_sphere_slots("attached_object");
    const auto& hand_slots = model.link_sphere_slots("panda_hand");
    // Constructor disables attached_object slots before lift
    CHECK(model.link_spheres()[static_cast<std::size_t>(att_slots[0]) * 4u + 3u] < 0.0f,
          "grasp: ctor disables attached_object slots");

    // kApproach: all links use common | full (1 | 2 = 3)
    scope.set_phase(vkrobo::GraspCollisionPhase::kApproach);
    if (!hand_slots.empty()) {
      CHECK(model.sphere_collision_mask()[hand_slots[0]] == (1u | 2u),
            "grasp: kApproach sets common|full mask on hand");
    }

    // kGrasp: contact_links (panda_hand) use contact_layer (8) when contact_layer != 0
    scope.set_phase(vkrobo::GraspCollisionPhase::kGrasp);
    if (!hand_slots.empty()) {
      CHECK(model.sphere_collision_mask()[hand_slots[0]] == 8u,
            "grasp: kGrasp sets contact_layer on contact link");
    }

    // activate_lift installs exact fitted target spheres into all 32 attached_object slots
    scope.activate_lift(tool_p, tool_q);
    int lift_active = 0;
    float max_lift_diff = 0.0f;
    for (std::size_t i = 0; i < 32u && i < att_slots.size(); ++i) {
      const std::size_t dst = static_cast<std::size_t>(att_slots[i]) * 4u;
      if (model.link_spheres()[dst + 3u] > 0.0f) ++lift_active;
      for (std::size_t c = 0; c < 4u; ++c) {
        max_lift_diff = std::max(max_lift_diff, std::fabs(model.link_spheres()[dst + c] - out_sph[i * 4u + c]));
      }
    }
    CHECK(lift_active > 0 && max_lift_diff < 1e-5f,
          "grasp: activate_lift installs exact fitted spheres into all 32 slots");

    // kLift: non-contact links use common | without_target (1 | 4 = 5), contact links keep contact_layer (8)
    scope.set_phase(vkrobo::GraspCollisionPhase::kLift);
    CHECK(model.sphere_collision_mask()[att_slots[0]] == (1u | 4u),
          "grasp: kLift sets common|without_target on non-contact link");
    if (!hand_slots.empty()) {
      CHECK(model.sphere_collision_mask()[hand_slots[0]] == 8u,
            "grasp: kLift preserves contact_layer on contact link");
    }
  }
  CHECK(model.link_spheres() == orig_sph, "grasp: RAII destructor restores spheres");
  CHECK(model.sphere_collision_mask() == orig_mask, "grasp: RAII destructor restores masks");

  // prepare_grasp_poses (tool-frame & world-frame)
  const float gpos[3] = {0.5f, 0.1f, 0.4f};
  const float gquat[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const std::int32_t gidx[1] = {0};
  vkrobo::PrepareGraspPosesParams pp;
  pp.grasp_positions = gpos;
  pp.grasp_quaternions = gquat;
  pp.goal_indices = gidx;
  pp.approach_axis = vkrobo::CartesianAxis::kZ;
  pp.approach_offset = -0.10f;
  pp.lift_axis = vkrobo::CartesianAxis::kZ;
  pp.lift_offset = 0.12f;
  pp.lift_in_tool_frame = false;
  auto pres = vkrobo::prepare_grasp_poses(pp);
  CHECK(pres.valid && std::fabs(pres.approach_positions[2] - 0.30f) < 1e-5f &&
        std::fabs(pres.lift_positions[2] - 0.52f) < 1e-5f,
        "grasp: prepare_grasp_poses offsets match");
}

// ---------------------------------------------------------------------------
// 4. rrt.cpp (CRAP=11886.9 -> exercise obstacle-blocked BiRRT + shortcutting)
// ---------------------------------------------------------------------------
void test_rrt_hardening(const vkrobo::RobotArtifact& artifact, vkrobo::ComputeBackend& backend) {
  vkrobo::SceneRuntime scene;
  // Place a central pillar directly blocking straight-line C-space interpolation
  scene.add_cuboid({0.42f, 0.0f, 0.38f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.16f, 0.16f, 0.55f});

  vkrobo::RrtConfig cfg;
  cfg.max_iterations = 64;
  cfg.max_plans = 4;
  cfg.samples_per_iteration = 32;
  cfg.check_self_collision = true;
  vkrobo::RrtPlanner rrt(artifact, backend, cfg, &scene);
  rrt.reset_seed();

  const int D = artifact.num_dof;
  std::string err;

  // Null pointer guard
  vkrobo::RrtRequest bad_req{};
  CHECK(!rrt.plan(bad_req, err), "rrt: null request fails");

  // Multi-plan with plan_valid mask: plan 0 goes around pillar, plan 1 masked out
  const std::vector<float> q_start = {
      -0.9f, -0.4f, 0.0f, -2.0f, 0.0f, 1.6f, 0.785f,
       0.0f, -0.785f, 0.0f, -2.356f, 0.0f, 1.571f, 0.785f,
  };
  const std::vector<float> q_goal = {
       0.9f, -0.4f, 0.0f, -2.0f, 0.0f, 1.6f, 0.785f,
       0.0f, -0.785f, 0.0f, -2.356f, 0.0f, 1.571f, 0.785f,
  };
  std::vector<float> path(static_cast<std::size_t>(2 * cfg.max_path_nodes * D), 0.0f);
  std::vector<std::int32_t> path_count(2, 0);
  std::vector<std::uint8_t> success(2, 0);
  std::vector<std::int32_t> iters(2, 0);
  const std::vector<std::uint8_t> plan_valid = {1u, 0u};

  vkrobo::RrtRequest req{};
  req.start_position = q_start.data();
  req.goal_position = q_goal.data();
  req.path = path.data();
  req.path_count = path_count.data();
  req.success = success.data();
  req.iterations = iters.data();
  req.num_plans = 2;
  req.plan_valid = plan_valid.data();

  CHECK(rrt.plan(req, err), "rrt: plan() call succeeds");
  CHECK(success[0] == 1u && path_count[0] >= 2, "rrt: obstacle-blocked BiRRT finds collision-free path");
  CHECK(success[1] == 0u && path_count[1] == 0, "rrt: masked-out plan_valid=0 skipped");

  // Verify endpoints match start & goal
  if (success[0] == 1u && path_count[0] >= 2) {
    float start_err = 0.0f, goal_err = 0.0f;
    for (int d = 0; d < D; ++d) {
      start_err = std::max(start_err, std::fabs(path[d] - q_start[d]));
      goal_err = std::max(goal_err, std::fabs(path[(path_count[0] - 1) * D + d] - q_goal[d]));
    }
    CHECK(start_err < 1e-4f && goal_err < 1e-4f, "rrt: path endpoints match start and goal");
  }
}

// ---------------------------------------------------------------------------
// 5. mapper3d.cpp cpu_pba3d_fallback (was 0.0% coverage) + Vulkan bound/rnea
// ---------------------------------------------------------------------------
void test_mapper_cpu_pba3d_and_vulkan_ops(
    const vkrobo::RobotArtifact& artifact,
    vkrobo::ComputeBackend& cpu_backend,
    const std::string& spirv_dir) {
  vkrobo::Mapper3DConfig mcfg;
  mcfg.voxel_size = 0.05f;
  mcfg.esdf_voxel_size = 0.05f;
  mcfg.esdf_grid_shape = {16, 16, 16};
  mcfg.origin = {0.0f, 0.0f, 0.0f};
  vkrobo::Mapper3D mapper(mcfg, &cpu_backend);
  mapper.stamp_cuboid({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.2f, 0.2f, 0.2f});

  std::vector<float> esdf;
  std::string err;
  CHECK(mapper.compute_esdf(esdf, nullptr, err), "mapper3d: CPU PBA3D ESDF succeeds");
  CHECK(esdf.size() == 16u * 16u * 16u, "mapper3d: ESDF grid size matches");
  // Center voxel (8,8,8) is inside cuboid -> <= 0; corner voxel (0,0,0) is outside -> > 0
  const float d_center = esdf[(8 * 16 + 8) * 16 + 8];
  const float d_corner = esdf[0];
  CHECK(std::isfinite(d_center) && std::isfinite(d_corner), "mapper3d: ESDF finite");
  CHECK(d_center <= 0.0f && d_corner > 0.05f, "mapper3d: ESDF sign invariant (inside<=0, outside>0)");

  // Vulkan vs CPU parity on compute_bound_cost & compute_rnea_forward (using fresh CPU backend matching artifact)
  auto fresh_cpu = vkrobo::create_cpu_backend(artifact);
  std::string vk_err;
  auto vk_backend = vkrobo::create_vulkan_backend(
      artifact, spirv_dir, vkrobo_test::enable_vulkan_validation(), vk_err);
  if (vk_backend) {
    const int B = 4, D = artifact.num_dof;
    std::vector<float> q(static_cast<std::size_t>(B * D), 0.1f);
    std::vector<float> qd(static_cast<std::size_t>(B * D), 0.05f);
    std::vector<float> qdd(static_cast<std::size_t>(B * D), 0.02f);
    // Push seed 1 outside joint bound to exercise active bound gradient
    q[D + 0] = 3.5f;
    vkrobo::BoundCostParams bp;
    bp.bound_weight = 5000.0f;
    bp.activation_distance = 0.01f;
    bp.cspace_target_weight = 1.0f;
    vkrobo::BoundCostOutput bc_cpu, bc_vk;
    CHECK(fresh_cpu->compute_bound_cost(q, B, bp, bc_cpu, err), "cpu bound_cost ok");
    CHECK(vk_backend->compute_bound_cost(q, B, bp, bc_vk, err), "vulkan bound_cost ok");
    float max_bc = 0.0f;
    for (std::size_t i = 0; i < bc_cpu.costs.size(); ++i) {
      max_bc = std::max(max_bc, std::fabs(bc_cpu.costs[i] - bc_vk.costs[i]));
    }
    CHECK(max_bc < 1e-3f, "bound_cost: Vulkan vs CPU parity < 1e-3");
    CHECK(bc_cpu.costs[1] > bc_cpu.costs[0], "bound_cost: out-of-bounds seed has higher cost");

    if (!artifact.link_masses_com.empty()) {
      vkrobo::RneaOutput r_cpu, r_vk;
      CHECK(fresh_cpu->compute_rnea_forward(q, qd, qdd, B, false, nullptr, r_cpu, err), "cpu rnea_forward ok");
      CHECK(vk_backend->compute_rnea_forward(q, qd, qdd, B, false, nullptr, r_vk, err), "vulkan rnea_forward ok");
      float max_tau = 0.0f;
      for (std::size_t i = 0; i < r_cpu.tau.size(); ++i) {
        max_tau = std::max(max_tau, std::fabs(r_cpu.tau[i] - r_vk.tau[i]));
      }
      CHECK(max_tau < 1e-3f, "rnea_forward: Vulkan vs CPU parity < 1e-3");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <franka_artifact_dir> <spirv_dir>\n", argv[0]);
    return 2;
  }
  const std::string artifact_dir = argv[1];
  const std::string spirv_dir = argv[2];

  vkrobo::RobotArtifact artifact;
  std::string err;
  if (!vkrobo::load_robot_artifact(artifact_dir, artifact, err)) {
    std::fprintf(stderr, "Failed to load artifact: %s\n", err.c_str());
    return 1;
  }
  vkrobo::load_robot_dynamics_extension(artifact_dir, artifact, err);
  auto cpu_backend = vkrobo::create_cpu_backend(artifact);

  test_c_api(artifact_dir, spirv_dir);
  test_attachment(artifact, *cpu_backend);
  test_grasp_collision(artifact, *cpu_backend);
  test_rrt_hardening(artifact, *cpu_backend);
  test_mapper_cpu_pba3d_and_vulkan_ops(artifact, *cpu_backend, spirv_dir);

  if (g_failures > 0) {
    std::fprintf(stderr, "[FAIL] qa_hardening_core_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("[PASS] qa_hardening_core_test: all suites passed\n");
  return 0;
}
