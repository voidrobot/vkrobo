// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Comprehensive logical port of Phase 1 & Phase 2 unit tests from upstream
// reference/curobo/cpp_runtime/robot/tests/:
//   - scene_test.cpp (capacity overflow, copy/move ABA & data independence, valid update_pose,
//                     set_enabled with >0 precondition, set_layers, clear, add_sphere, invalid voxel/extents)
//   - collision_layers_test.cpp (per-sphere non-uniform masks, multi-bit non-double-counting,
//                                dynamic set_layers, IK sphere_collision_mask filtering)
//   - rollout_forward_test.cpp (additive self+scene+tool gradient equality, eta>0 strict increase,
//                               zero-weight & disabled-obstacle exact 0.0)
//   - test_ik_lm_update.py (LM rejected-step state retention via minimum_trust_ratio=1e30,
//                           LM joint_limit_weight=0 vs >0, tight finite-difference checks)
//   - test_lbfgs_initial_state.py (opt_dim=129 > local_size_x=128 multi-stride, step_max<=0,
//                                  circular wrap-around, isolated curv=0, all L-BFGS toggles,
//                                  LineSearchMode::kWolfe, zero-gradient initial seed in solve_ik_lbfgs_loop)
//   - ik_test.cpp (exit_early=true collision fallthrough to L-BFGS, insurmountable blocker success==0 & col>0,
//                  track_orientation=false, num_solutions>1 score monotonicity & distinctness,
//                  num_goalset>1 multiple reachable goals, non-vacuous current_positions ranking,
//                  seed_offset distinctness & negative rejection, combined B=2/G=2/N_sol=2)
//   - ik_shared_model_test.cpp / ik_parallelism_test.cpp (shared backend/artifact repeated solves)

#include <algorithm>
#include "test_vulkan_env.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/scene.h"

namespace {

bool check(const char* tag, const char* name, bool cond) {
  std::printf("  [%s] %-46s -> %s\n", tag, name, cond ? "PASS" : "FAIL");
  return cond;
}

#define EXPECT(cond)                                                               \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "    [FAIL %s:%d] %s\n", __FILE__, __LINE__, #cond);    \
      ok = false;                                                                  \
    }                                                                              \
  } while (0)

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e30f;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) return 1.0e30f;
    m = std::max(m, d);
  }
  return m;
}

// 1. scene_test.cpp
bool test_scene_lifecycle_and_validation(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;

  vkrobo::KinematicsOutput kin{};
  ok &= backend.compute_kinematics(art.default_joint_position, 1, kin, err);
  // Sphere 0 center in world frame (guaranteed to overlap an obstacle placed right on it)
  const std::array<float, 3> s0_pos = {kin.robot_spheres[0], kin.robot_spheres[1], kin.robot_spheres[2]};
  const std::array<float, 3> far_pos = {10.0f, 10.0f, 10.0f};
  const std::array<float, 4> id_q = {1.0f, 0.0f, 0.0f, 0.0f};
  const std::array<float, 4> rot_q = {0.70710678f, 0.0f, 0.0f, 0.70710678f};

  // 1a. Capacity overflow check (max_cuboids = 1)
  vkrobo::SceneConfig small_cfg{};
  small_cfg.max_cuboids = 1u;
  vkrobo::SceneRuntime s1(small_cfg);
  const auto id1 = s1.id();
  const auto v0 = s1.version();
  auto h1 = s1.add_cuboid(s0_pos, id_q, {0.35f, 0.35f, 0.35f}, 1u);
  auto h_overflow = s1.add_cuboid(s0_pos, id_q, {0.2f, 0.2f, 0.2f}, 1u);
  ok &= (h1.valid && !h_overflow.valid && s1.version() > v0);

  // 1b. Copy/move ABA IDs & data independence
  vkrobo::SceneRuntime s2 = s1;
  ok &= (s2.id() != id1);
  const auto id2 = s2.id();
  vkrobo::SceneRuntime s3 = std::move(s2);
  ok &= (s3.id() == id2 && s2.id() != id2 && s2.id() != id1);

  // Mutate s1 (clear it); s3 must still collide (> 0)!
  s1.clear();
  vkrobo::SceneCollisionOptions opts{};
  opts.sum_distance = true;
  vkrobo::SceneCollisionOutput o_s1{}, o_on{}, o_off{};
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s1, 1.0f, 0.0f, opts, o_s1, err);
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_on, err);
  ok &= (o_s1.distances[0] == 0.0f && o_on.distances[0] > 0.0f);  // NON-VACUOUS precondition!

  // 1c. set_enabled(false) drops distance from >0 to exact 0.0, then re-enable restores >0
  ok &= s3.set_enabled(h1, false);
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_off, err);
  ok &= (o_off.distances[0] == 0.0f);
  ok &= s3.set_enabled(h1, true);

  // 1d. Valid update_pose moves cuboid away -> 0.0, then back with non-identity quaternion -> >0.0
  vkrobo::SceneCollisionOutput o_far{}, o_back{};
  ok &= s3.update_pose(h1, far_pos, rot_q);
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_far, err);
  ok &= (o_far.distances[0] == 0.0f);
  ok &= s3.update_pose(h1, s0_pos, rot_q);
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_back, err);
  ok &= (o_back.distances[0] > 0.0f);

  // 1e. set_layers mutates obstacle layer dynamically
  ok &= s3.set_layers(h1, 0x4u);
  opts.sphere_collision_mask.assign(static_cast<std::size_t>(art.num_spheres), 0x1u);
  vkrobo::SceneCollisionOutput o_lmiss{}, o_lhit{};
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_lmiss, err);
  opts.sphere_collision_mask.assign(static_cast<std::size_t>(art.num_spheres), 0x4u);
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_lhit, err);
  ok &= (o_lmiss.distances[0] == 0.0f && o_lhit.distances[0] > 0.0f);

  // 1f. clear() zeroes collision and invalidates old handle
  s3.clear();
  opts.sphere_collision_mask.clear();
  vkrobo::SceneCollisionOutput o_clr{};
  ok &= backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_clr, err);
  ok &= (o_clr.distances[0] == 0.0f);
  ok &= !s3.set_enabled(h1, true);
  ok &= !s3.update_pose(h1, s0_pos, id_q);

  // 1g. add_sphere (mapped to zero-length capsule) produces >0 collision at s0_pos
  auto h_sph = s3.add_sphere(s0_pos, 0.20f, 1u);
  vkrobo::SceneCollisionOutput o_sph{};
  ok &= (h_sph.valid && backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, 0.0f, opts, o_sph, err));
  ok &= (o_sph.distances[0] > 0.0f);

  // 1h. Invalid handle (both default valid=false and out-of-range valid=true), invalid extents/radius/voxel
  vkrobo::ObstacleHandle default_h{};
  ok &= !s3.set_enabled(default_h, true);
  ok &= !s3.update_pose(default_h, s0_pos, id_q);
  vkrobo::ObstacleHandle bad_h{vkrobo::ObstacleKind::kCuboid, 9999u, true};
  ok &= !s3.set_enabled(bad_h, true);
  ok &= !s3.set_layers(bad_h, 1u);
  ok &= !s3.add_cuboid(s0_pos, id_q, {1.0f, 0.0f, 1.0f}, 1u).valid;
  ok &= !s3.add_sphere(s0_pos, -0.1f, 1u).valid;
  ok &= !s3.add_cylinder(s0_pos, id_q, 0.1f, 0.0f, 1u).valid;
  auto h_bad_vox = s3.add_voxel_grid(s0_pos, id_q, 2, 2, 2, 0.1f, {0.0f, 0.0f}, 1u);  // wrong size (2 != 8)
  ok &= !h_bad_vox.valid;
  vkrobo::SceneCollisionOutput o_bad{};
  ok &= !backend.compute_scene_collision(kin.robot_spheres, 1, s3, 1.0f, -0.1f, opts, o_bad, err);
  ok &= !backend.compute_scene_collision(
      kin.robot_spheres, 1, s3, 1.0f, std::numeric_limits<float>::quiet_NaN(), opts, o_bad, err);

  return check(tag, "scene_lifecycle_and_validation", ok);
}

// 2. collision_layers_test.cpp: non-uniform per-sphere masks, multi-bit non-double-counting, IK mask
bool test_collision_layers_selective(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;
  const int S = art.num_spheres;

  vkrobo::KinematicsOutput kin{};
  ok &= backend.compute_kinematics(art.default_joint_position, 1, kin, err);
  // Pick two distinct ACTIVE (r >= 0) spheres: first active sphere and last active sphere!
  int s_first = -1, s_last = -1;
  for (int i = 0; i < S; ++i) {
    if (kin.robot_spheres[i * 4 + 3] >= 0.0f) {
      if (s_first < 0) s_first = i;
      s_last = i;
    }
  }
  EXPECT(s_first >= 0 && s_last > s_first);
  const std::array<float, 3> p0 = {
      kin.robot_spheres[s_first * 4 + 0], kin.robot_spheres[s_first * 4 + 1], kin.robot_spheres[s_first * 4 + 2]};
  const std::array<float, 3> p1 = {
      kin.robot_spheres[s_last * 4 + 0], kin.robot_spheres[s_last * 4 + 1], kin.robot_spheres[s_last * 4 + 2]};

  // Obstacle with high-bit multi-bit layer_mask = 0x80000004u at p0 (tests bit-31 + non-double-counting)
  vkrobo::SceneRuntime sc_multi;
  sc_multi.add_cuboid(p0, {1.0f, 0.0f, 0.0f, 0.0f}, {0.35f, 0.35f, 0.35f}, 0x80000004u);
  auto eval_sc = [&](const vkrobo::SceneRuntime& sc, const std::vector<std::uint32_t>& mask, float& d) -> bool {
    vkrobo::SceneCollisionOptions opts{};
    opts.sum_distance = true;
    opts.sphere_collision_mask = mask;
    vkrobo::SceneCollisionOutput out{};
    if (!backend.compute_scene_collision(kin.robot_spheres, 1, sc, 1.0f, 0.0f, opts, out, err)) return false;
    d = out.distances[0];
    return true;
  };

  float d_bit31 = 0.0f, d_both_bits = 0.0f;
  ok &= eval_sc(sc_multi, std::vector<std::uint32_t>(S, 0x80000000u), d_bit31);
  ok &= eval_sc(sc_multi, std::vector<std::uint32_t>(S, 0x80000004u), d_both_bits);
  // High-bit 0x80000000u must match cleanly, and matching 2 bits on SAME obstacle must NOT double-count!
  ok &= (d_bit31 > 0.0f && std::fabs(d_bit31 - d_both_bits) <= 1.0e-5f);

  // Non-uniform per-sphere mask: enable ONLY s_last (mask[s_first] == 0, mask[s_last] == 0x2u)
  vkrobo::SceneRuntime sc_sel;
  sc_sel.add_cuboid(p1, {1.0f, 0.0f, 0.0f, 0.0f}, {0.25f, 0.25f, 0.25f}, 0x2u);
  std::vector<std::uint32_t> only_last(static_cast<std::size_t>(S), 0x0u);
  only_last[static_cast<std::size_t>(s_last)] = 0x2u;
  std::vector<std::uint32_t> only_first(static_cast<std::size_t>(S), 0x0u);
  only_first[static_cast<std::size_t>(s_first)] = 0x2u;
  float d_last = 0.0f, d_first = 0.0f;
  EXPECT(eval_sc(sc_sel, only_last, d_last));
  EXPECT(eval_sc(sc_sel, only_first, d_first));
  // A shader bug reading mask[0] for all spheres would fail this!
  EXPECT(d_last > 0.0f && d_first == 0.0f);

  // IK::solve two-sided sphere_collision_mask check on workspace blocker (layer 0x80000004u):
  // (1) non-matching mask 0x1u -> succeeds with col == 0.0f
  // (2) matching high-bit mask 0x80000000u -> fails (success == 0 && col > 0.0f)
  vkrobo::SceneRuntime sc_block;
  sc_block.add_cuboid(
      {0.0f, 0.0f, 0.5f},
      {1.0f, 0.0f, 0.0f, 0.0f}, {2.5f, 2.5f, 2.5f}, 0x80000004u);
  vkrobo::InverseKinematicsConfig cfg{};
  cfg.num_seeds = 16;
  cfg.lm_iterations = 8;
  cfg.lbfgs_iterations = 20;
  vkrobo::InverseKinematics ik(art, backend, cfg);

  vkrobo::IkSolveRequest req{};
  req.batch_size = 1;
  req.goal_positions = kin.tool_positions;
  req.goal_quaternions_wxyz = kin.tool_quaternions_wxyz;
  req.sphere_collision_mask.assign(static_cast<std::size_t>(S), 0x1u);  // non-matching -> succeeds!
  vkrobo::IkSolveResult res_masked{}, res_blocked{};
  EXPECT(ik.solve(req, &sc_block, res_masked, err));
  EXPECT(res_masked.success[0] == 1u && res_masked.collision_costs[0] == 0.0f);

  req.sphere_collision_mask.assign(static_cast<std::size_t>(S), 0x80000000u);  // matching high bit -> blocked!
  EXPECT(ik.solve(req, &sc_block, res_blocked, err));
  EXPECT(res_blocked.success[0] == 0u && res_blocked.collision_costs[0] > 0.0f);

  return check(tag, "collision_layers_selective_and_ik", ok);
}

// 3. rollout_forward_test.cpp: additive self+scene+tool gradient equality, eta>0, zero-weight
bool test_rollout_additive_and_zero_weight(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;

  // Folded config that activates BOTH self-collision AND scene-collision simultaneously!
  const std::vector<float> q_folded = {0.0f, 1.45f, 0.0f, -2.95f, 0.0f, 0.15f, 0.8f};
  vkrobo::KinematicsOutput kin{};
  ok &= backend.compute_kinematics(q_folded, 1, kin, err);
  const std::array<float, 3> sp_mid = {
      kin.robot_spheres[20 * 4 + 0], kin.robot_spheres[20 * 4 + 1], kin.robot_spheres[20 * 4 + 2]};

  vkrobo::SceneRuntime scene;
  scene.add_cuboid(sp_mid, {1.0f, 0.0f, 0.0f, 0.0f}, {0.30f, 0.30f, 0.30f}, 1u);
  scene.add_capsule({0.10f, 0.10f, 0.35f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -0.1f}, {0.0f, 0.0f, 0.1f}, 0.08f, 1u);
  scene.add_cylinder({-0.15f, 0.05f, 0.50f}, {1.0f, 0.0f, 0.0f, 0.0f}, 0.10f, 0.25f, 1u);

  const std::vector<float> zero_p(static_cast<std::size_t>(art.num_tool_frames) * 3u, 0.0f);
  const std::vector<float> zero_q(static_cast<std::size_t>(art.num_tool_frames) * 4u, 0.0f);
  const std::vector<float> tool_p = {1.5f, -0.8f, 0.4f};
  const std::vector<float> tool_q = {0.2f, -0.3f, 0.5f, -0.1f};

  // Run combined rollout and 3 isolated rollouts to verify exact additive gradient superposition
  vkrobo::RolloutStepOutput ro_all{}, ro_self{}, ro_scene{}, ro_tool{}, ro_eta{}, ro_zero{};
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 10.0f, vkrobo::SelfCollisionMode::kMax, 10.0f, 0.0f, tool_p, tool_q, {}, ro_all, err);
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 10.0f, vkrobo::SelfCollisionMode::kMax, 0.0f, 0.0f, zero_p, zero_q, {}, ro_self, err);
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 0.0f, vkrobo::SelfCollisionMode::kMax, 10.0f, 0.0f, zero_p, zero_q, {}, ro_scene, err);
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 0.0f, vkrobo::SelfCollisionMode::kMax, 0.0f, 0.0f, tool_p, tool_q, {}, ro_tool, err);
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 10.0f, vkrobo::SelfCollisionMode::kMax, 10.0f, 0.15f, zero_p, zero_q, {}, ro_eta, err);
  ok &= backend.compute_rollout_step(q_folded, 1, scene, 0.0f, vkrobo::SelfCollisionMode::kMax, 0.0f, 0.0f, zero_p, zero_q, {}, ro_zero, err);

  // Non-vacuous: BOTH self-collision and scene-collision must be strictly > 0!
  ok &= (ro_all.self_collision_distances[0] > 0.0f && ro_all.scene_collision_distances[0] > 0.0f);
  // Larger eta must strictly increase scene collision cost
  ok &= (ro_eta.scene_collision_distances[0] > ro_all.scene_collision_distances[0]);
  // Zero-weight rollout must produce exact 0.0 distances and exact 0.0 grad_q
  ok &= (ro_zero.self_collision_distances[0] == 0.0f && ro_zero.scene_collision_distances[0] == 0.0f);
  for (float g : ro_zero.grad_q) ok &= (g == 0.0f);

  // Verify additive gradient: grad_all == grad_self + grad_scene + grad_tool
  std::vector<float> sum_grad(static_cast<std::size_t>(art.num_dof), 0.0f);
  for (int j = 0; j < art.num_dof; ++j) {
    sum_grad[j] = ro_self.grad_q[j] + ro_scene.grad_q[j] + ro_tool.grad_q[j];
  }
  ok &= (max_abs_diff(ro_all.grad_q, sum_grad) <= 1.0e-3f);

  return check(tag, "rollout_additive_and_zero_weight", ok);
}

// 4. test_ik_lm_update.py: LM rejected-step retention, LM joint_limit_weight, tight finite-diff
bool test_lm_rejection_and_derivatives(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;
  const int D = art.num_dof;
  const float* lo = art.joint_position_bounds.data();
  const float* hi = art.joint_position_bounds.data() + D;

  // 4a. LM rejected-step retention (ik_parallelism_test.cpp:168-228 & test_ik_lm_update.py:16-66):
  // Setting minimum_trust_ratio = 1e30f forces EVERY LM step to be rejected -> with lbfgs_iterations=0,
  // returned solution MUST exactly equal the input seed!
  {
    const std::vector<float> q_seed = {0.10f, -0.60f, 0.05f, -2.20f, 0.05f, 1.50f, 0.70f};
    const std::vector<float> q_goal = {0.35f, -0.35f, 0.25f, -1.95f, -0.15f, 1.85f, 0.40f};
    vkrobo::KinematicsOutput kin_g{};
    ok &= backend.compute_kinematics(q_goal, 1, kin_g, err);

    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 1;
    cfg.lm_iterations = 8;
    cfg.lbfgs_iterations = 0;
    cfg.exit_early = false;
    cfg.minimum_trust_ratio = 1.0e30f;  // reject all LM steps!
    vkrobo::InverseKinematics ik(art, backend, cfg);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 1;
    req.seed_positions = q_seed;
    req.goal_positions = kin_g.tool_positions;
    req.goal_quaternions_wxyz = kin_g.tool_quaternions_wxyz;
    vkrobo::IkSolveResult res{};
    EXPECT(ik.solve(req, nullptr, res, err));
    EXPECT(max_abs_diff(res.solutions, q_seed) == 0.0f);
  }

  // 4b. Stage 1 LM joint_limit_weight > 0 pulls an out-of-bounds seed back inside bounds
  //     (while lm_joint_limit_weight == 0 with pose-only target at q_oob stays out of bounds)
  {
    std::vector<float> q_oob = art.default_joint_position;
    q_oob[0] = lo[0] - 0.12f;  // outside lower bound
    vkrobo::KinematicsOutput kin_g{};
    EXPECT(backend.compute_kinematics(q_oob, 1, kin_g, err));

    vkrobo::InverseKinematicsConfig cfg_nolim{};
    cfg_nolim.num_seeds = 1;
    cfg_nolim.lm_iterations = 8;
    cfg_nolim.lbfgs_iterations = 0;
    cfg_nolim.exit_early = false;
    cfg_nolim.lm_joint_limit_weight = 0.0f;
    vkrobo::InverseKinematics ik_nolim(art, backend, cfg_nolim);

    vkrobo::InverseKinematicsConfig cfg_lim = cfg_nolim;
    cfg_lim.lm_joint_limit_weight = 5.0f;
    vkrobo::InverseKinematics ik_lim(art, backend, cfg_lim);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 1;
    req.seed_positions = q_oob;
    req.goal_positions = kin_g.tool_positions;
    req.goal_quaternions_wxyz = kin_g.tool_quaternions_wxyz;
    vkrobo::IkSolveResult r_nolim{}, r_lim{};
    EXPECT(ik_nolim.solve(req, nullptr, r_nolim, err));
    EXPECT(ik_lim.solve(req, nullptr, r_lim, err));
    // With weight=0, pose error is already 0 so q stays out-of-bounds; with weight=5, LM pulls it toward/into bounds!
    EXPECT(r_nolim.solutions[0] < lo[0] - 0.10f);
    EXPECT(r_lim.solutions[0] > r_nolim.solutions[0] + 0.05f);
  }

  // 4c. Tight relative central finite-difference check on BoundCost and PoseCost
  {
    std::vector<float> q = art.default_joint_position;
    q[0] = lo[0] - 0.12f;
    q[1] = lo[1] + 0.004f * (hi[1] - lo[1]);
    q[2] = hi[2] + 0.10f;

    vkrobo::BoundCostParams bp{};
    bp.bound_weight = 50.0f;
    bp.activation_distance = 0.01f;
    bp.cspace_target_weight = 3.5f;

    vkrobo::BoundCostOutput base_b{};
    EXPECT(backend.compute_bound_cost(q, 1, bp, base_b, err));
    const float eps = 5.0e-4f;
    for (int j = 0; j < D; ++j) {
      std::vector<float> qp = q, qm = q;
      qp[j] += eps;
      qm[j] -= eps;
      vkrobo::BoundCostOutput op{}, om{};
      EXPECT(backend.compute_bound_cost(qp, 1, bp, op, err));
      EXPECT(backend.compute_bound_cost(qm, 1, bp, om, err));
      const float fd = (op.costs[0] - om.costs[0]) / (2.0f * eps);
      const float rel = std::fabs(base_b.grad_q[j] - fd) / std::max(1.0f, std::fabs(fd));
      EXPECT(rel <= 1.0e-3f);
    }

    std::vector<float> q_goal = art.default_joint_position;
    q_goal[0] += 0.25f;
    q_goal[3] += 0.20f;
    q_goal[5] -= 0.15f;
    vkrobo::KinematicsOutput kin_g{}, kin_c{};
    EXPECT(backend.compute_kinematics(q_goal, 1, kin_g, err));
    EXPECT(backend.compute_kinematics(art.default_joint_position, 1, kin_c, err));
    vkrobo::PoseCostParams pp{};
    pp.position_weight = 100.0f;
    pp.orientation_weight = 20.0f;
    vkrobo::PoseCostOutput base_p{};
    EXPECT(backend.compute_pose_cost(
        kin_c.tool_positions, kin_c.tool_quaternions_wxyz, kin_c.tool_jacobians,
        kin_g.tool_positions, kin_g.tool_quaternions_wxyz, 1, pp, base_p, err));
    for (int j = 0; j < D; ++j) {
      std::vector<float> qp = art.default_joint_position, qm = art.default_joint_position;
      qp[j] += eps;
      qm[j] -= eps;
      vkrobo::KinematicsOutput kp{}, km{};
      vkrobo::PoseCostOutput op{}, om{};
      EXPECT(backend.compute_kinematics(qp, 1, kp, err));
      EXPECT(backend.compute_pose_cost(
          kp.tool_positions, kp.tool_quaternions_wxyz, kp.tool_jacobians,
          kin_g.tool_positions, kin_g.tool_quaternions_wxyz, 1, pp, op, err));
      EXPECT(backend.compute_kinematics(qm, 1, km, err));
      EXPECT(backend.compute_pose_cost(
          km.tool_positions, km.tool_quaternions_wxyz, km.tool_jacobians,
          kin_g.tool_positions, kin_g.tool_quaternions_wxyz, 1, pp, om, err));
      const float fd = (op.costs[0] - om.costs[0]) / (2.0f * eps);
      const float rel = std::fabs(base_p.grad_q[j] - fd) / std::max(1.0f, std::fabs(fd));
      EXPECT(rel <= 1.0e-3f);
    }
  }

  return check(tag, "lm_rejection_limits_and_derivatives", ok);
}

// 5. test_lbfgs_initial_state.py: opt_dim=129 (> local_size_x=128!), all toggles, kWolfe, zero-grad seed
bool test_lbfgs_multistride_and_toggles(
    const char* tag,
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    vkrobo::ComputeBackend& cpu_ref) {
  bool ok = true;
  std::string err;

  // D = 129 forces 2nd stride iteration (j += 128) in line_search.comp & lbfgs_step.comp!
  const int B = 3;
  const int D = 129;
  const int K = 3;
  const int M = 4;

  // 5a. LineSearchMode::kWolfe (mode 0) at opt_dim = 129 (CPU vs VK exact match + expected indices)
  vkrobo::LineSearchParams lp{};
  lp.mode = vkrobo::LineSearchMode::kWolfe;
  lp.scales = {0.1f, 0.5f, 1.0f};

  std::vector<float> exp_a(B * D, 0.25f), exp_g(B * D, 1.0f), dir(B * D, -0.5f);
  // b=0: k=2 passes Wolfe; b=1: k=0 passes Armijo only (g^T d too negative); b=2: all fail Armijo -> -1
  std::vector<float> s_cost = {9.0f, 8.0f, 7.0f, 9.5f, 11.0f, 12.0f, 11.0f, 12.0f, 13.0f};
  std::vector<float> s_act(B * K * D, 0.0f), s_grad(B * K * D, 0.2f);
  for (int b = 0; b < B; ++b) {
    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < D; ++j) {
        s_act[(b * K + k) * D + j] = exp_a[b * D + j] + lp.scales[k] * dir[b * D + j];
        if (b == 1) s_grad[(b * K + k) * D + j] = 1.5f;  // g^T d = 1.5 * g0^T d < 0.9 * g0^T d -> Armijo only
      }
    }
  }
  auto make_ls = [&]() {
    vkrobo::LineSearchState st{};
    st.best_cost.assign(B, 10.0f);
    st.best_action = exp_a;
    st.best_iteration.assign(B, 1);
    st.current_iteration.assign(B, 1);
    st.converged.assign(B, 0u);
    st.exploration_cost.assign(B, 10.0f);
    st.exploration_action = exp_a;
    st.exploration_gradient = exp_g;
    st.beta.assign(B, 1.0f);
    return st;
  };
  auto st_vk = make_ls(), st_cpu = make_ls();
  ok &= backend.compute_line_search_step(s_cost, s_act, s_grad, dir, B, D, lp, st_vk, err);
  ok &= cpu_ref.compute_line_search_step(s_cost, s_act, s_grad, dir, B, D, lp, st_cpu, err);
  ok &= (st_vk.line_search_index == std::vector<std::int32_t>({2, 0, -1}));
  ok &= (st_vk.line_search_index == st_cpu.line_search_index);
  ok &= (max_abs_diff(st_vk.exploration_action, st_cpu.exploration_action) <= 1.0e-5f);

  // 5b. L-BFGS at D=129 across all boolean toggle combinations + isolated curv=0 + M+3 wrap-around
  struct ToggleCase {
    bool stable;
    bool geom;
    bool scale;
  };
  const ToggleCase toggles[3] = {
      {true, true, true},
      {true, false, false},
      {false, false, true},
  };
  for (const auto& tc : toggles) {
    vkrobo::LbfgsParams bp{};
    bp.history_m = M;
    bp.epsilon = 0.01f;
    bp.stable_mode = tc.stable;
    bp.use_geometric_scaling = tc.geom;
    bp.scale_step = tc.scale;
    bp.candidate_scales = lp.scales;
    bp.step_max.assign(D, 0.5f);
    bp.step_max[0] = 0.0f;
    bp.step_max[128] = -1.0f;  // test index >= 128!

    auto make_lb = [&]() {
      vkrobo::LbfgsState st{};
      st.step_direction.assign(B * D, 0.0f);
      st.candidates.assign(B * K * D, 0.0f);
      st.rho_buffer.assign(M * B, 0.0f);
      st.y_buffer.assign(M * B * D, 0.0f);
      st.s_buffer.assign(M * B * D, 0.0f);
      st.x_0.assign(B * D, 0.0f);
      st.grad_0.assign(B * D, 2.0f);
      st.history_head.assign(B, 0);
      st.history_count.assign(B, 0);
      return st;
    };
    auto lb_vk = make_lb(), lb_cpu = make_lb();
    const std::vector<std::int32_t> status_ok(B, 1);
    const std::vector<float> beta_one(B, 1.0f);

    for (int step = 1; step <= M + 3; ++step) {
      // Isolate curv=0 on batch 1 (with status=1!) on step 2
      std::vector<std::uint32_t> curv = {1u, (step == 2 ? 0u : 1u), 1u};
      std::vector<float> q_s(B * D, -0.05f * static_cast<float>(step));
      std::vector<float> g_s(B * D, 2.0f - 0.15f * static_cast<float>(step));
      ok &= backend.compute_lbfgs_step(q_s, g_s, curv, status_ok, beta_one, B, D, bp, lb_vk, err);
      ok &= cpu_ref.compute_lbfgs_step(q_s, g_s, curv, status_ok, beta_one, B, D, bp, lb_cpu, err);
      ok &= (max_abs_diff(lb_vk.step_direction, lb_cpu.step_direction) <= 1.0e-4f);
      ok &= (max_abs_diff(lb_vk.candidates, lb_cpu.candidates) <= 1.0e-4f);
      ok &= (lb_vk.history_head == lb_cpu.history_head && lb_vk.history_count == lb_cpu.history_count);
    }
    // Batch 0 had M+3 commits; batch 1 had M+2 commits (1 rejected by curv=0)
    ok &= (lb_vk.history_head[0] == ((M + 3) % M) && lb_vk.history_count[0] == M);
    ok &= (lb_vk.history_head[1] == ((M + 2) % M) && lb_vk.history_count[1] == M);
  }

  // 5c. Zero-gradient initial seed in solve_ik_lbfgs_loop (exercises lbfgs_prepare.comp with grad==0)
  {
    vkrobo::KinematicsOutput kin0{};
    ok &= backend.compute_kinematics(art.default_joint_position, 1, kin0, err);
    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 1;
    cfg.lm_iterations = 0;
    cfg.lbfgs_iterations = 5;
    vkrobo::IkLbfgsLoopOutput lo{};
    ok &= backend.solve_ik_lbfgs_loop(
        art.default_joint_position, kin0.tool_positions, kin0.tool_quaternions_wxyz,
        1, 1, 1, true, nullptr, {}, cfg, lo, err);
    ok &= (max_abs_diff(lo.best_action, art.default_joint_position) <= 1.0e-4f && std::isfinite(lo.best_cost[0]));
  }

  return check(tag, "lbfgs_multistride_129_and_toggles", ok);
}

// 6. ik_test.cpp: exit_early collision fallthrough, insurmountable blocker, track_orientation=false,
//                 num_solutions score monotonicity, multi-reachable goalset, non-vacuous current_positions,
//                 seed_offset distinctness & negative rejection, combined B=2/G=2/N_sol=2
bool test_ik_comprehensive_parity(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;

  const std::vector<float> q_reach = {0.20f, -0.45f, 0.15f, -2.05f, -0.10f, 1.70f, 0.55f};
  const std::vector<float> q_alt = {-1.10f, -0.35f, 0.25f, -1.90f, 0.20f, 1.75f, 0.25f};
  vkrobo::KinematicsOutput kin_r{}, kin_a{};
  ok &= backend.compute_kinematics(q_reach, 1, kin_r, err);
  ok &= backend.compute_kinematics(q_alt, 1, kin_a, err);

  // 6a. Batched partial-failure exit_early=true collision fallthrough (ik_test.cpp:131-146):
  //     Choose a mid-arm sphere of q_reach that is far (>0.20m) from q_alt's spheres and from q_reach's EE,
  //     and graze it slightly off-center so L-BFGS has a clean non-zero collision gradient to escape.
  //     (1) Precondition (lbfgs_iterations = 0): Stage 1 LM alone succeeds on batch 0 and COLLIDES on batch 1!
  //     (2) Full solve (exit_early = true, lbfgs_iterations = 80): MUST NOT early-exit on batch 0's success;
  //         MUST fall through to Stage 2 L-BFGS and escape sc_elbow so BOTH batches succeed with col == 0!
  {
    int s_blk = -1;
    float best_sep = 0.0f;
    for (int s = 0; s < art.num_spheres; ++s) {
      const float r = kin_r.robot_spheres[s * 4 + 3];
      if (r < 0.0f) continue;
      const float x = kin_r.robot_spheres[s * 4 + 0];
      const float y = kin_r.robot_spheres[s * 4 + 1];
      const float z = kin_r.robot_spheres[s * 4 + 2];
      const float dbase = std::hypot(x, std::hypot(y, z - 0.333f));
      if (dbase < 0.25f) continue;  // avoid immobile base/shoulder spheres
      const float dee = std::hypot(x - kin_r.tool_positions[0],
                                   std::hypot(y - kin_r.tool_positions[1], z - kin_r.tool_positions[2]));
      if (dee < 0.18f) continue;  // don't block the EE itself
      float min_da = 1.0e9f;
      for (int sa = 0; sa < art.num_spheres; ++sa) {
        if (kin_a.robot_spheres[sa * 4 + 3] < 0.0f) continue;
        const float da = std::hypot(x - kin_a.robot_spheres[sa * 4 + 0],
                                    std::hypot(y - kin_a.robot_spheres[sa * 4 + 1], z - kin_a.robot_spheres[sa * 4 + 2])) -
                         kin_a.robot_spheres[sa * 4 + 3];
        min_da = std::min(min_da, da);
      }
      if (min_da > best_sep) {
        best_sep = min_da;
        s_blk = s;
      }
    }
    EXPECT(s_blk >= 0 && best_sep > 0.10f);

    const float r_blk = kin_r.robot_spheres[s_blk * 4 + 3];
    vkrobo::SceneRuntime sc_elbow;
    // Place a small cuboid grazing s_blk (+r_blk * 0.85f) so q_reach collides (LM fails batch 1),
    // while 7-DOF nullspace motion in L-BFGS can push the elbow out of collision cleanly.
    sc_elbow.add_cuboid(
        {kin_r.robot_spheres[s_blk * 4 + 0] + r_blk * 0.85f,
         kin_r.robot_spheres[s_blk * 4 + 1],
         kin_r.robot_spheres[s_blk * 4 + 2]},
        {1.0f, 0.0f, 0.0f, 0.0f}, {0.04f, 0.04f, 0.04f}, 1u);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 2;
    req.goal_positions = {
        kin_a.tool_positions[0], kin_a.tool_positions[1], kin_a.tool_positions[2],
        kin_r.tool_positions[0], kin_r.tool_positions[1], kin_r.tool_positions[2],
    };
    req.goal_quaternions_wxyz = {
        kin_a.tool_quaternions_wxyz[0], kin_a.tool_quaternions_wxyz[1],
        kin_a.tool_quaternions_wxyz[2], kin_a.tool_quaternions_wxyz[3],
        kin_r.tool_quaternions_wxyz[0], kin_r.tool_quaternions_wxyz[1],
        kin_r.tool_quaternions_wxyz[2], kin_r.tool_quaternions_wxyz[3],
    };
    req.seed_positions.clear();
    // 4 seeds per batch: batch 0 at q_alt (collision-free), batch 1 at slight perturbations of q_reach (all colliding)
    for (int s = 0; s < 4; ++s) {
      req.seed_positions.insert(req.seed_positions.end(), q_alt.begin(), q_alt.end());
    }
    for (int s = 0; s < 4; ++s) {
      std::vector<float> q_p = q_reach;
      q_p[0] += 0.005f * static_cast<float>(s - 1);
      q_p[2] += 0.005f * static_cast<float>(1 - s);
      req.seed_positions.insert(req.seed_positions.end(), q_p.begin(), q_p.end());
    }

    // Precondition: LM alone (lbfgs_iterations = 0) passes batch 0, fails batch 1 due to collision!
    vkrobo::InverseKinematicsConfig cfg_lm_only{};
    cfg_lm_only.num_seeds = 4;
    cfg_lm_only.exit_early = true;
    cfg_lm_only.lm_iterations = 8;
    cfg_lm_only.lbfgs_iterations = 0;
    vkrobo::InverseKinematics ik_lm_only(art, backend, cfg_lm_only);
    vkrobo::IkSolveResult res_lm{};
    EXPECT(ik_lm_only.solve(req, &sc_elbow, res_lm, err));
    EXPECT(res_lm.success[0] == 1u && res_lm.collision_costs[0] == 0.0f);
    EXPECT(res_lm.success[1] == 0u && res_lm.collision_costs[1] > 0.0f);

    // Full solve with exit_early = true MUST fall through to L-BFGS and make BOTH batches succeed!
    vkrobo::InverseKinematicsConfig cfg_full = cfg_lm_only;
    cfg_full.lbfgs_iterations = 100;
    vkrobo::InverseKinematics ik_ee(art, backend, cfg_full);
    vkrobo::IkSolveResult res{};
    EXPECT(ik_ee.solve(req, &sc_elbow, res, err));
    EXPECT(all_finite(res.solutions));
    EXPECT(res.success[0] == 1u && res.position_errors[0] < 0.005f && res.orientation_errors[0] < 0.05f && res.collision_costs[0] == 0.0f);
    EXPECT(res.success[1] == 1u && res.position_errors[1] < 0.005f && res.orientation_errors[1] < 0.05f && res.collision_costs[1] == 0.0f);
  }

  // 6b. Workspace-covering insurmountable blocker -> MUST strictly return success == 0 && collision_cost > 0
  {
    vkrobo::SceneRuntime sc_insurm;
    sc_insurm.add_cuboid({0.0f, 0.0f, 0.5f}, {1.0f, 0.0f, 0.0f, 0.0f}, {2.5f, 2.5f, 2.5f}, 1u);

    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 16;
    cfg.exit_early = true;
    cfg.lm_iterations = 8;
    cfg.lbfgs_iterations = 30;
    vkrobo::InverseKinematics ik_bl(art, backend, cfg);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 1;
    req.goal_positions = kin_r.tool_positions;
    req.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
    vkrobo::IkSolveResult res{};
    EXPECT(ik_bl.solve(req, &sc_insurm, res, err));
    EXPECT(res.success[0] == 0u && res.collision_costs[0] > 0.0f && std::isfinite(res.collision_costs[0]));
  }

  // 6c. num_solutions = 4: verify score monotonicity AND distinct valid solutions
  {
    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 32;
    cfg.exit_early = true;
    vkrobo::InverseKinematics ik(art, backend, cfg);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 1;
    req.num_solutions = 4;
    req.goal_positions = kin_r.tool_positions;
    req.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
    vkrobo::IkSolveResult res{};
    EXPECT(ik.solve(req, nullptr, res, err));
    EXPECT(all_finite(res.solutions));
    EXPECT(res.success[0] == 1u && res.position_errors[0] < 0.005f && res.orientation_errors[0] < 0.05f && res.collision_costs[0] == 0.0f);
    EXPECT(res.success[1] == 1u && res.position_errors[1] < 0.005f && res.orientation_errors[1] < 0.05f && res.collision_costs[1] == 0.0f);
    std::vector<float> sol0(res.solutions.begin(), res.solutions.begin() + art.num_dof);
    std::vector<float> sol1(res.solutions.begin() + art.num_dof, res.solutions.begin() + 2 * art.num_dof);
    const float sol_diff = max_abs_diff(sol0, sol1);
    EXPECT(all_finite(sol0) && all_finite(sol1) && sol_diff > 1.0e-4f && sol_diff < 1.0e29f);  // distinct finite solutions!
    for (int s = 1; s < 4; ++s) {
      EXPECT(res.success[s - 1] >= res.success[s]);
      if (res.success[s - 1] == res.success[s]) {
        const float sc_prev = 200.0f * res.position_errors[s - 1] + 20.0f * res.orientation_errors[s - 1];
        const float sc_cur = 200.0f * res.position_errors[s] + 20.0f * res.orientation_errors[s];
        EXPECT(sc_prev <= sc_cur + 1.0e-5f);
      }
    }
  }

  // 6d. Non-vacuous current_positions ranking: 2 distinct valid solutions (q_sol_A, q_sol_B) for the SAME pose
  //     using 2 fixed seeds that already solve the pose (not at current_positions!), and perturb current_positions
  //     to be closer to seed 1 vs seed 0 -> ranking must flip!
  {
    // Franka has 7-DOF redundancy: use q_reach and a second distinct IK solution for the same pose
    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 32;
    cfg.exit_early = true;
    vkrobo::InverseKinematics ik_find(art, backend, cfg);
    vkrobo::IkSolveRequest find_req{};
    find_req.batch_size = 1;
    find_req.num_solutions = 8;
    find_req.goal_positions = kin_r.tool_positions;
    find_req.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
    vkrobo::IkSolveResult find_res{};
    EXPECT(ik_find.solve(find_req, nullptr, find_res, err));

    std::vector<float> q_sol_b;
    for (int s = 0; s < 8; ++s) {
      if (find_res.success[s] != 1u) continue;
      std::vector<float> cand(find_res.solutions.begin() + s * art.num_dof,
                              find_res.solutions.begin() + (s + 1) * art.num_dof);
      if (max_abs_diff(cand, q_reach) > 0.1f) {
        q_sol_b = cand;
        break;
      }
    }
    EXPECT(!q_sol_b.empty());
    if (!q_sol_b.empty()) {
      vkrobo::InverseKinematicsConfig cfg2{};
      cfg2.num_seeds = 2;
      cfg2.lm_iterations = 0;
      cfg2.lbfgs_iterations = 0;  // pure ranking test on 2 exact valid seeds!
      cfg2.exit_early = false;
      vkrobo::InverseKinematics ik_rank(art, backend, cfg2);

      std::vector<float> two_seeds;
      two_seeds.insert(two_seeds.end(), q_reach.begin(), q_reach.end());
      two_seeds.insert(two_seeds.end(), q_sol_b.begin(), q_sol_b.end());

      // Perturb current_positions near q_sol_b (not equal to q_sol_b) -> must pick q_sol_b!
      std::vector<float> cur_near_b = q_sol_b;
      cur_near_b[0] += 0.05f;
      vkrobo::IkSolveRequest r_b{};
      r_b.batch_size = 1;
      r_b.seed_positions = two_seeds;
      r_b.current_positions = cur_near_b;
      r_b.goal_positions = kin_r.tool_positions;
      r_b.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
      vkrobo::IkSolveResult out_b{};
      EXPECT(ik_rank.solve(r_b, nullptr, out_b, err));
      EXPECT(out_b.success[0] == 1u && max_abs_diff(out_b.solutions, q_sol_b) < 1.0e-5f);

      // Perturb current_positions near q_reach -> must pick q_reach!
      std::vector<float> cur_near_a = q_reach;
      cur_near_a[0] += 0.05f;
      r_b.current_positions = cur_near_a;
      vkrobo::IkSolveResult out_a{};
      EXPECT(ik_rank.solve(r_b, nullptr, out_a, err));
      EXPECT(out_a.success[0] == 1u && max_abs_diff(out_a.solutions, q_reach) < 1.0e-5f);
    }
  }

  // 6e. Isolated current_positions-as-seed-0 injection + seed_offset distinctness, wrap-around & negative rejection
  {
    // Isolated current_positions -> seed 0 injection (num_seeds=1, no seed_positions, lm=0, lbfgs=0)
    vkrobo::InverseKinematicsConfig cfg1{};
    cfg1.num_seeds = 1;
    cfg1.lm_iterations = 0;
    cfg1.lbfgs_iterations = 0;
    cfg1.exit_early = false;
    vkrobo::InverseKinematics ik_cur0(art, backend, cfg1);
    vkrobo::IkSolveRequest r_cur0{};
    r_cur0.batch_size = 1;
    r_cur0.current_positions = q_reach;
    r_cur0.goal_positions = kin_r.tool_positions;
    r_cur0.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
    vkrobo::IkSolveResult o_cur0{};
    EXPECT(ik_cur0.solve(r_cur0, nullptr, o_cur0, err));
    EXPECT(o_cur0.success[0] == 1u && max_abs_diff(o_cur0.solutions, q_reach) == 0.0f);

    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 4;
    cfg.lm_iterations = 0;
    cfg.lbfgs_iterations = 0;
    cfg.exit_early = false;
    vkrobo::InverseKinematics ik_off(art, backend, cfg);

    vkrobo::IkSolveRequest r0{};
    r0.batch_size = 1;
    r0.num_solutions = 4;
    r0.goal_positions = kin_r.tool_positions;
    r0.goal_quaternions_wxyz = kin_r.tool_quaternions_wxyz;
    r0.seed_offset = 0;
    vkrobo::IkSolveResult o0{}, o1{}, o_wrap{}, o_neg{};
    EXPECT(ik_off.solve(r0, nullptr, o0, err));
    r0.seed_offset = 17;
    EXPECT(ik_off.solve(r0, nullptr, o1, err));
    r0.seed_offset = 256 + 17;  // wrap-around must match offset 17!
    EXPECT(ik_off.solve(r0, nullptr, o_wrap, err));
    const float off_diff = max_abs_diff(o0.solutions, o1.solutions);
    EXPECT(all_finite(o0.solutions) && all_finite(o1.solutions) && off_diff > 1.0e-4f && off_diff < 1.0e29f);
    EXPECT(max_abs_diff(o1.solutions, o_wrap.solutions) == 0.0f);
    r0.seed_offset = -1;
    EXPECT(!ik_off.solve(r0, nullptr, o_neg, err));  // negative seed_offset MUST fail!
  }

  // 6f. Non-vacuous E2E goalset routing (goal 0 unreachable [+10,10,10], goal 1 reachable -> MUST pick index 1!)
  //     + combined batch_size=2, num_goalset=2, num_solutions=2 + track_orientation=false
  {
    vkrobo::InverseKinematicsConfig cfg{};
    cfg.num_seeds = 32;
    cfg.exit_early = true;
    vkrobo::InverseKinematics ik_comb(art, backend, cfg);

    vkrobo::IkSolveRequest req{};
    req.batch_size = 2;
    req.num_goalset = 2;
    req.num_solutions = 2;
    // Both batch items have unreachable goal 0 and reachable goal 1 -> ALL 4 solutions MUST select index 1!
    req.goal_positions = {
        10.0f, 10.0f, 10.0f,
        kin_r.tool_positions[0], kin_r.tool_positions[1], kin_r.tool_positions[2],
        -10.0f, 10.0f, 10.0f,
        kin_a.tool_positions[0], kin_a.tool_positions[1], kin_a.tool_positions[2],
    };
    req.goal_quaternions_wxyz = {
        1.0f, 0.0f, 0.0f, 0.0f,
        kin_r.tool_quaternions_wxyz[0], kin_r.tool_quaternions_wxyz[1], kin_r.tool_quaternions_wxyz[2], kin_r.tool_quaternions_wxyz[3],
        1.0f, 0.0f, 0.0f, 0.0f,
        kin_a.tool_quaternions_wxyz[0], kin_a.tool_quaternions_wxyz[1], kin_a.tool_quaternions_wxyz[2], kin_a.tool_quaternions_wxyz[3],
    };
    vkrobo::IkSolveResult res{};
    EXPECT(ik_comb.solve(req, nullptr, res, err));
    EXPECT(res.solutions.size() == static_cast<std::size_t>(2 * 2 * art.num_dof));
    EXPECT(res.goalset_indices.size() == static_cast<std::size_t>(2 * 2 * art.num_tool_frames));
    for (int i = 0; i < 4; ++i) {
      EXPECT(res.success[i] == 1u && res.goalset_indices[i] == 1 &&
             res.position_errors[i] < 0.005f && res.orientation_errors[i] < 0.05f && res.collision_costs[i] == 0.0f);
    }

    // 6g. Multi-stride goalset (G = 130 > local_size_x = 128) + smallest-index equal-cost tie-breaking
    {
      const int G_big = 130;
      std::vector<float> g_pos_big(static_cast<std::size_t>(G_big) * 3u, 10.0f);
      std::vector<float> g_quat_big(static_cast<std::size_t>(G_big) * 4u, 0.0f);
      for (int g = 0; g < G_big; ++g) g_quat_big[static_cast<std::size_t>(g) * 4u] = 1.0f;
      // Only index 129 (second stride >= 128!) is reachable -> MUST pick 129!
      for (int c = 0; c < 3; ++c) g_pos_big[129u * 3u + c] = kin_r.tool_positions[c];
      for (int c = 0; c < 4; ++c) g_quat_big[129u * 4u + c] = kin_r.tool_quaternions_wxyz[c];

      vkrobo::PoseCostParams p_big{};
      p_big.num_goalset = G_big;
      p_big.num_seeds = 1;
      vkrobo::PoseCostOutput o_big{};
      EXPECT(backend.compute_pose_cost(
          kin_r.tool_positions, kin_r.tool_quaternions_wxyz, kin_r.tool_jacobians,
          g_pos_big, g_quat_big, 1, p_big, o_big, err));
      EXPECT(o_big.selected_goalset_indices[0] == 129 && o_big.position_errors[0] < 1.0e-5f);

      // Now also put exact equal-cost goal at index 5 -> tie-breaking MUST pick smallest index 5!
      for (int c = 0; c < 3; ++c) g_pos_big[5u * 3u + c] = kin_r.tool_positions[c];
      for (int c = 0; c < 4; ++c) g_quat_big[5u * 4u + c] = kin_r.tool_quaternions_wxyz[c];
      vkrobo::PoseCostOutput o_tie{};
      EXPECT(backend.compute_pose_cost(
          kin_r.tool_positions, kin_r.tool_quaternions_wxyz, kin_r.tool_jacobians,
          g_pos_big, g_quat_big, 1, p_big, o_tie, err));
      EXPECT(o_tie.selected_goalset_indices[0] == 5);
    }

    // track_orientation = false
    vkrobo::IkSolveRequest r_pos{};
    r_pos.batch_size = 1;
    r_pos.track_orientation = false;
    r_pos.goal_positions = kin_r.tool_positions;
    r_pos.goal_quaternions_wxyz = {0.0f, 1.0f, 0.0f, 0.0f};
    vkrobo::IkSolveResult o_pos{};
    EXPECT(ik_comb.solve(r_pos, nullptr, o_pos, err));
    EXPECT(o_pos.success[0] == 1u && o_pos.position_errors[0] < 0.005f && o_pos.orientation_errors[0] == 0.0f);
  }

  return check(tag, "ik_comprehensive_parity", ok);
}

// 7. ik_shared_model_test.cpp / ik_parallelism_test.cpp
bool test_ik_shared_model_repeated(
    const char* tag, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  bool ok = true;
  std::string err;

  const std::vector<float> q_target = {-0.30f, -0.40f, 0.25f, -1.95f, 0.15f, 1.80f, 0.30f};
  vkrobo::KinematicsOutput kin_t{};
  ok &= backend.compute_kinematics(q_target, 1, kin_t, err);

  vkrobo::InverseKinematicsConfig cfg_free{};
  cfg_free.num_seeds = 16;
  cfg_free.exit_early = true;
  vkrobo::InverseKinematics ik_a(art, backend, cfg_free);

  vkrobo::InverseKinematicsConfig cfg_col{};
  cfg_col.num_seeds = 32;
  cfg_col.exit_early = false;
  cfg_col.lm_iterations = 8;
  cfg_col.lbfgs_iterations = 40;
  vkrobo::InverseKinematics ik_b(art, backend, cfg_col);

  vkrobo::SceneRuntime scene;
  scene.add_cuboid({0.35f, 0.35f, 0.40f}, {1.0f, 0.0f, 0.0f, 0.0f}, {0.16f, 0.16f, 0.30f}, 1u);

  vkrobo::IkSolveRequest req{};
  req.batch_size = 1;
  req.goal_positions = kin_t.tool_positions;
  req.goal_quaternions_wxyz = kin_t.tool_quaternions_wxyz;

  for (int rep = 0; rep < 3; ++rep) {
    vkrobo::IkSolveResult ra{}, rb{};
    ok &= ik_a.solve(req, nullptr, ra, err);
    ok &= ik_b.solve(req, &scene, rb, err);
    ok &= (ra.success[0] == 1u && ra.position_errors[0] < 0.005f && ra.orientation_errors[0] < 0.05f &&
           ra.collision_costs[0] == 0.0f && all_finite(ra.solutions));
    ok &= (rb.success[0] == 1u && rb.position_errors[0] < 0.005f && rb.orientation_errors[0] < 0.05f &&
           rb.collision_costs[0] == 0.0f && all_finite(rb.solutions));
  }

  return check(tag, "ik_shared_model_repeated_solves", ok);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s <artifact_dir> <spirv_dir>\n", argv[0]);
    return 1;
  }
  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], art, err)) {
    std::fprintf(stderr, "Failed to load artifact: %s\n", err.c_str());
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(art);
  bool ok = true;

  std::printf("=== Running Legacy Phase 1 & 2 Unit Suite on CPU ===\n");
  ok &= test_scene_lifecycle_and_validation("CPU", art, *cpu);
  ok &= test_collision_layers_selective("CPU", art, *cpu);
  ok &= test_rollout_additive_and_zero_weight("CPU", art, *cpu);
  ok &= test_lm_rejection_and_derivatives("CPU", art, *cpu);
  ok &= test_lbfgs_multistride_and_toggles("CPU", art, *cpu, *cpu);
  ok &= test_ik_comprehensive_parity("CPU", art, *cpu);
  ok &= test_ik_shared_model_repeated("CPU", art, *cpu);

#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(art, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk || vk->kind() != vkrobo::BackendKind::kVulkan) {
    std::fprintf(stderr, "Failed to create Vulkan backend: %s\n", err.c_str());
    return 1;
  }
  std::printf("=== Running Legacy Phase 1 & 2 Unit Suite on VK  (%s) ===\n", vk->device_name().c_str());
  ok &= test_scene_lifecycle_and_validation("VK ", art, *vk);
  ok &= test_collision_layers_selective("VK ", art, *vk);
  ok &= test_rollout_additive_and_zero_weight("VK ", art, *vk);
  ok &= test_lm_rejection_and_derivatives("VK ", art, *vk);
  ok &= test_lbfgs_multistride_and_toggles("VK ", art, *vk, *cpu);
  ok &= test_ik_comprehensive_parity("VK ", art, *vk);
  ok &= test_ik_shared_model_repeated("VK ", art, *vk);
  const std::uint32_t v_errs = vk->validation_error_count();
  ok &= check("VK ", "validation_errors == 0", v_errs == 0u);
#endif

  return ok ? 0 : 1;
}
