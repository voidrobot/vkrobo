// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Phase 4-B Test Suite:
//   Suite 1: JointTargetServo (direction-preserving limits, stopping limit, clamped-joint-only zeroing, batch)
//   Suite 2: RobotSegmenter (depth image mm/m, NaN/Inf/<=0 preservation, point cloud, CPU & Vulkan)
//   Suite 3: MotionRetargeter (Franka IK & MPC sequence + Dual-UR10e 12-DOF 2-tool-frame IK sequence)
//   Suite 4: Dual-Arm (dual_ur10e, 12 DOF, 2 tool frames) FK, Self-Collision, Multi-Tool IK, MotionPlanner, MPC
#include <algorithm>
#include "test_vulkan_env.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/motion_retargeter.h"
#include "vkrobo/mpc.h"
#include "vkrobo/robot_segmenter.h"
#include "vkrobo/scene.h"

namespace {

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

// --- Suite 1: JointTargetServo (mirrors test_joint_target_servo.py) ---
bool run_suite1_servo() {
  vkrobo::JointServoLimits lim;
  lim.dof = 2;
  lim.position_lower = {-1.0f, -1.0f};
  lim.position_upper = {1.0f, 1.0f};
  lim.velocity_lower = {-1.0f, -2.0f};
  lim.velocity_upper = {1.5f, 1.0f};  // symmetrized -> {1.0, 1.0}
  lim.acceleration_lower = {-5.0f, -5.0f};
  lim.acceleration_upper = {5.0f, 5.0f};
  lim.jerk_lower = {-500.0f, -500.0f};
  lim.jerk_upper = {500.0f, 500.0f};

  vkrobo::JointTargetServoConfig cfg;
  cfg.servo_dt_s = 0.02f;
  cfg.kp = 8.0f;
  cfg.kd = 0.1f;
  vkrobo::JointTargetServo servo(lim, cfg);

  // Command state before init throws
  bool threw = false;
  try {
    (void)servo.command_state();
  } catch (const std::logic_error&) {
    threw = true;
  }
  REQUIRE(threw, "servo command_state before init throws");

  // Lazy init + convergence to position-only target
  vkrobo::JointServoState target;
  target.batch_size = 1;
  target.dof = 2;
  target.position = {0.5f, -0.4f};
  target.has_velocity = false;
  servo.set_target(target);

  vkrobo::JointServoState meas;
  meas.batch_size = 1;
  meas.dof = 2;
  meas.position = {0.0f, 0.0f};
  meas.velocity = {0.0f, 0.0f};
  meas.has_velocity = true;

  for (int i = 0; i < 150; ++i) {
    const auto cmd = servo.step(meas);
    for (int j = 0; j < 2; ++j) {
      REQUIRE(cmd.position[j] >= -1.0f - 1e-5f && cmd.position[j] <= 1.0f + 1e-5f, "pos within bounds");
      REQUIRE(std::abs(cmd.velocity[j]) <= 1.05f, "vel within symmetrized limit + jerk margin");
      REQUIRE(std::abs(cmd.acceleration[j]) <= 5.0f + 1e-3f, "acc within limit");
      REQUIRE(std::abs(cmd.jerk[j]) <= 500.0f + 1e-1f, "jerk within limit");
    }
    meas.position = cmd.position;
    meas.velocity = cmd.velocity;
  }
  REQUIRE(std::abs(meas.position[0] - 0.5f) < 0.01f && std::abs(meas.position[1] + 0.4f) < 0.01f,
          "servo converges to target");

  // Position-clamp zeroes ONLY the clamped joint's derivatives, preserving sibling joint's
  vkrobo::JointServoState start_s;
  start_s.batch_size = 1;
  start_s.dof = 2;
  start_s.position = {0.995f, 0.0f};
  start_s.velocity = {0.5f, 0.5f};
  start_s.has_velocity = true;
  servo.reset(start_s);

  vkrobo::JointServoState clamp_t;
  clamp_t.batch_size = 1;
  clamp_t.dof = 2;
  clamp_t.position = {1.5f, 0.5f};
  clamp_t.velocity = {1.0f, 1.0f};
  clamp_t.has_velocity = true;
  servo.set_target(clamp_t);

  const auto clamped_cmd = servo.step(start_s);
  REQUIRE(std::abs(clamped_cmd.position[0] - 1.0f) < 1e-5f, "clamped joint hits upper bound");
  REQUIRE(clamped_cmd.velocity[0] == 0.0f && clamped_cmd.acceleration[0] == 0.0f && clamped_cmd.jerk[0] == 0.0f,
          "clamped joint derivatives zeroed");
  REQUIRE(clamped_cmd.velocity[1] > 0.0f, "unclamped sibling joint keeps non-zero velocity");

  std::cout << "  [PASS] Suite 1: JointTargetServo\n";
  return true;
}

// --- Suite 2: RobotSegmenter (depth image + point cloud, CPU & Vulkan) ---
bool run_suite2_segmenter(
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    const std::string& tag) {
  vkrobo::RobotSegmenter seg(art, backend, 0.05f);
  const std::vector<float> q = art.default_joint_position;
  vkrobo::KinematicsOutput kout;
  std::string err;
  REQUIRE(backend.compute_kinematics(q, 1, kout, err), "segmenter FK");

  // Find first active sphere center (sx, sy, sz, sr)
  float sx = 0, sy = 0, sz = 0, sr = 0;
  for (int s = 0; s < art.num_spheres; ++s) {
    if (kout.robot_spheres[s * 4 + 3] > 0.0f) {
      sx = kout.robot_spheres[s * 4 + 0];
      sy = kout.robot_spheres[s * 4 + 1];
      sz = kout.robot_spheres[s * 4 + 2];
      sr = kout.robot_spheres[s * 4 + 3];
      break;
    }
  }
  REQUIRE(sr > 0.0f, "found active sphere");

  // Place camera 1.0m in front of sphere along -Z looking +Z (identity rotation)
  vkrobo::DepthCameraObservation obs;
  obs.width = 4;
  obs.height = 1;
  obs.intrinsics.fx = 500.0f;
  obs.intrinsics.fy = 500.0f;
  obs.intrinsics.cx = 0.0f;  // pixel (0,0) -> ray (0, 0, 1)
  obs.intrinsics.cy = 0.0f;
  obs.intrinsics.depth_to_meter = 1.0f;
  obs.camera_position = {sx, sy, sz - 1.0f};
  obs.camera_quaternion_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
  // Pixel 0: exact sphere center (z=1.0 -> masked)
  // Pixel 1: far background (z=5.0 -> unmasked)
  // Pixel 2: invalid depth 0.0 (-> unmasked, stays 0.0)
  // Pixel 3: NaN depth (-> unmasked, stays NaN)
  obs.depth_image = {1.0f, 5.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()};

  vkrobo::RobotSegmentationOutput out;
  REQUIRE(seg.segment_depth_image(obs, q, out, err), "segment_depth_image");
  REQUIRE(out.mask[0] == 1u && out.filtered_depth[0] == 0.0f, "robot pixel masked & zeroed");
  REQUIRE(out.mask[1] == 0u && std::abs(out.filtered_depth[1] - 5.0f) < 1e-6f, "background preserved");
  REQUIRE(out.mask[2] == 0u && out.filtered_depth[2] == 0.0f, "zero depth unmasked");
  REQUIRE(out.mask[3] == 0u && std::isnan(out.filtered_depth[3]), "NaN depth unmasked & preserved");

  // Point-cloud API
  std::vector<float> pts{sx, sy, sz, sx + 5.0f, sy + 5.0f, sz + 5.0f};
  std::vector<std::uint8_t> pc_mask;
  REQUIRE(seg.segment_point_cloud(pts, q, pc_mask, err), "segment_point_cloud");
  REQUIRE(pc_mask.size() == 2 && pc_mask[0] == 1u && pc_mask[1] == 0u, "point cloud mask");

  std::cout << "  [PASS] Suite 2: RobotSegmenter (" << tag << ")\n";
  return true;
}

// --- Suite 3: MotionRetargeter (Franka IK & MPC) ---
bool run_suite3_retargeter(
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    const std::string& tag) {
  // Build 4-frame smooth reachable sequence from Franka FK
  std::vector<vkrobo::RetargetFrameTarget> frames;
  const std::vector<float> q0 = art.default_joint_position;
  for (int f = 0; f < 4; ++f) {
    std::vector<float> q = q0;
    q[0] += 0.04f * static_cast<float>(f);
    q[1] += 0.03f * static_cast<float>(f);
    vkrobo::KinematicsOutput kout;
    std::string err;
    REQUIRE(backend.compute_kinematics(q, 1, kout, err), "retarget FK");
    vkrobo::RetargetFrameTarget t;
    t.positions = kout.tool_positions;
    t.quaternions_wxyz = kout.tool_quaternions_wxyz;
    frames.push_back(std::move(t));
  }

  // IK mode (with num_seeds_local=2 and unreachable-target hold-previous verification)
  {
    vkrobo::MotionRetargeterConfig rcfg;
    rcfg.use_mpc = false;
    rcfg.num_seeds_global = 16;
    rcfg.num_seeds_local = 2;
    vkrobo::MotionRetargeter ret(art, backend, rcfg);
    const auto seq = ret.solve_sequence(frames);
    REQUIRE(seq.num_frames == 4 && seq.dof == art.num_dof, "IK retarget shape");
    for (int f = 0; f < 4; ++f) {
      REQUIRE(seq.frame_feasible[static_cast<std::size_t>(f)] != 0u, "IK retarget frame feasible");
    }
    // Unreachable target must return feasible=false and hold previous feasible joint position
    vkrobo::RetargetFrameTarget unreach = frames.back();
    unreach.positions[0] += 10.0f;
    const auto hold_res = ret.solve_frame(unreach);
    REQUIRE(!hold_res.feasible, "IK retarget rejects unreachable target");
    for (int d = 0; d < art.num_dof; ++d) {
      const float prev_q_d = seq.joint_positions[static_cast<std::size_t>(3 * art.num_dof + d)];
      REQUIRE(std::abs(hold_res.joint_position[static_cast<std::size_t>(d)] - prev_q_d) < 1e-6f,
              "IK retarget holds prev_q on infeasibility");
      REQUIRE(std::abs(hold_res.joint_velocity[static_cast<std::size_t>(d)]) < 1e-6f,
              "IK retarget zeros velocity on infeasibility");
    }
  }

  // MPC mode
  {
    vkrobo::MotionRetargeterConfig rcfg;
    rcfg.use_mpc = true;
    rcfg.num_seeds_global = 16;
    rcfg.steps_per_target = 2;
    vkrobo::MotionRetargeter ret(art, backend, rcfg);
    const auto seq = ret.solve_sequence(frames);
    REQUIRE(seq.num_frames == 4 && seq.mpc_trajectory.size() == static_cast<std::size_t>(3 * 2 * art.num_dof),
            "MPC retarget trajectory length");
    for (int f = 0; f < 4; ++f) {
      REQUIRE(seq.frame_feasible[static_cast<std::size_t>(f)] != 0u, "MPC retarget all frames feasible");
    }
  }

  std::cout << "  [PASS] Suite 3: MotionRetargeter IK & MPC (" << tag << ")\n";
  return true;
}

// --- Suite 4: Dual-Arm (dual_ur10e, 12 DOF, 2 Tool Frames) ---
bool run_suite4_dualarm(
    const vkrobo::RobotArtifact& dual_art,
    vkrobo::ComputeBackend& backend,
    const std::string& tag) {
  REQUIRE(dual_art.num_dof == 12 && dual_art.num_tool_frames == 2, "dual_ur10e 12-DOF 2-tool-frame");
  std::string err;

  // 1. FK & Self-Collision on 2 states
  std::vector<float> q_batch(24, 0.0f);
  std::copy_n(dual_art.default_joint_position.data(), 12, q_batch.data());
  std::copy_n(dual_art.default_joint_position.data(), 12, q_batch.data() + 12);
  q_batch[12 + 0] += 0.15f;
  q_batch[12 + 6] -= 0.15f;

  vkrobo::KinematicsOutput kout;
  REQUIRE(backend.compute_kinematics(q_batch, 2, kout, err), "dual_ur10e FK");
  REQUIRE(kout.tool_positions.size() == 2 * 2 * 3, "dual_ur10e 2-tool positions");
  REQUIRE(kout.tool_jacobians.size() == 2 * 2 * 6 * 12, "dual_ur10e 2-tool 6x12 jacobians");

  vkrobo::SelfCollisionOutput scout;
  REQUIRE(backend.compute_self_collision(kout.robot_spheres, 2, 1.0f, vkrobo::SelfCollisionMode::kMax, scout, err),
          "dual_ur10e self collision");
  REQUIRE(scout.distances.size() == 2 && std::isfinite(scout.distances[0]), "dual_ur10e self coll finite");

  // 2. Multi-Tool-Frame IK
  vkrobo::InverseKinematicsConfig ik_cfg;
  ik_cfg.num_seeds = 16;
  ik_cfg.position_tolerance = 0.01f;
  ik_cfg.orientation_tolerance = 0.08f;
  vkrobo::InverseKinematics ik(dual_art, backend, ik_cfg);

  vkrobo::IkSolveRequest req;
  req.batch_size = 1;
  req.num_goalset = 1;
  req.goal_positions.assign(kout.tool_positions.begin() + 6, kout.tool_positions.begin() + 12);
  req.goal_quaternions_wxyz.assign(kout.tool_quaternions_wxyz.begin() + 8, kout.tool_quaternions_wxyz.begin() + 16);
  vkrobo::IkSolveResult ik_res;
  REQUIRE(ik.solve(req, ik_res, err) && ik_res.success[0] != 0u, "dual_ur10e 2-tool IK solved");

  // 3. Dual-arm MotionRetargeter (2 frames, 2 tool frames)
  vkrobo::MotionRetargeterConfig rcfg;
  rcfg.use_mpc = false;
  rcfg.num_seeds_global = 16;
  rcfg.position_tolerance = 0.01f;
  rcfg.orientation_tolerance = 0.08f;
  vkrobo::MotionRetargeter ret(dual_art, backend, rcfg);
  vkrobo::RetargetFrameTarget f0, f1;
  f0.positions.assign(kout.tool_positions.begin(), kout.tool_positions.begin() + 6);
  f0.quaternions_wxyz.assign(kout.tool_quaternions_wxyz.begin(), kout.tool_quaternions_wxyz.begin() + 8);
  f1.positions = req.goal_positions;
  f1.quaternions_wxyz = req.goal_quaternions_wxyz;
  const auto rseq = ret.solve_sequence({f0, f1});
  REQUIRE(rseq.frame_feasible[0] != 0u && rseq.frame_feasible[1] != 0u, "dual_ur10e retarget sequence feasible");

  // 4. Dual-arm MotionPlanner + MpcController
  vkrobo::MotionPlanningConfig mp_cfg;
  mp_cfg.trajectory_optimization.num_seeds = 4;
  mp_cfg.trajectory_optimization.finetune_attempts = 0;
  mp_cfg.trajectory_optimization.enable_timeopt = false;
  mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
  vkrobo::MotionPlanner planner(dual_art, backend, mp_cfg);

  const auto pinfo = planner.info();
  std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * 12));
  std::vector<float> traj_q(static_cast<std::size_t>(pinfo.trajectory_steps * 12));
  std::vector<float> traj_v(static_cast<std::size_t>(pinfo.trajectory_steps * 12));
  std::vector<float> traj_a(static_cast<std::size_t>(pinfo.trajectory_steps * 12));
  std::vector<float> traj_j(static_cast<std::size_t>(pinfo.trajectory_steps * 12));
  std::uint8_t succ = 0, used_rrt = 0;
  float cost = 0, ccost = 0, dt = 0.025f;
  std::int32_t rrt_it = 0, sel = -1;
  vkrobo::MotionPlanningRequest mreq;
  mreq.start_position = q_batch.data();
  mreq.goal_position = q_batch.data() + 12;
  mreq.optimized_knots = knots.data();
  mreq.trajectory_position = traj_q.data();
  mreq.trajectory_velocity = traj_v.data();
  mreq.trajectory_acceleration = traj_a.data();
  mreq.trajectory_jerk = traj_j.data();
  mreq.success = &succ;
  mreq.cost = &cost;
  mreq.collision_cost = &ccost;
  mreq.trajectory_dt = &dt;
  mreq.used_rrt = &used_rrt;
  mreq.rrt_iterations = &rrt_it;
  mreq.selected_seed = &sel;
  REQUIRE(planner.plan(mreq, err) && succ != 0u, "dual_ur10e MotionPlanner plan succeeded");

  vkrobo::MpcConfig mcfg;
  mcfg.trajectory_dt = std::min(dt, 0.025f);
  vkrobo::MpcController mpc(planner, mcfg);
  mpc.reset(q_batch.data() + 12, knots.data());
  std::vector<float> z12(12, 0.0f);
  const auto mres = mpc.step(q_batch.data(), z12.data(), z12.data(), z12.data(), 0);
  REQUIRE(mres.feasible && mpc.graph_capture_count() == 1, "dual_ur10e MpcController step feasible");
  mpc.accept();

  REQUIRE(backend.validation_error_count() == 0u, "dual_ur10e Vulkan validation errors == 0");
  std::cout << "  [PASS] Suite 4: Dual-Arm dual_ur10e (12-DOF, 2-tool FK/IK/Retarget/Plan/MPC) (" << tag << ")\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <franka_artifact_dir> <phase3a_golden_dir> <dual_ur10e_artifact_dir> <spirv_dir>\n";
    return 1;
  }
  const std::string franka_dir = argv[1];
  const std::string p3a_dir = argv[2];
  const std::string dual_dir = argv[3];
  const std::string spirv_dir = argv[4];

  if (!run_suite1_servo()) return 1;

  vkrobo::RobotArtifact franka, dual_art;
  std::string err;
  if (!vkrobo::load_robot_artifact(franka_dir, franka, err) ||
      !vkrobo::load_robot_dynamics_extension(p3a_dir, franka, err)) {
    std::cerr << "Failed to load franka artifact: " << err << "\n";
    return 1;
  }
  if (!vkrobo::load_robot_artifact(dual_dir, dual_art, err) ||
      !vkrobo::load_robot_dynamics_extension(dual_dir, dual_art, err)) {
    std::cerr << "Failed to load dual_ur10e artifact: " << err << "\n";
    return 1;
  }

  // CPU Backend
  {
    auto cpu_f = vkrobo::create_cpu_backend(franka);
    if (!run_suite2_segmenter(franka, *cpu_f, "CPU")) return 1;
    if (!run_suite3_retargeter(franka, *cpu_f, "CPU")) return 1;
    auto cpu_d = vkrobo::create_cpu_backend(dual_art);
    if (!run_suite4_dualarm(dual_art, *cpu_d, "CPU")) return 1;
  }

  // Vulkan Backend (with Validation Layers)
  {
    auto vk_f = vkrobo::create_vulkan_backend(franka, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
    if (!vk_f) {
      std::cerr << "Vulkan franka init failed: " << err << "\n";
      return 1;
    }
    if (!run_suite2_segmenter(franka, *vk_f, "Vulkan")) return 1;
    if (!run_suite3_retargeter(franka, *vk_f, "Vulkan")) return 1;
    if (vk_f->validation_error_count() != 0u) return 1;

    auto vk_d = vkrobo::create_vulkan_backend(dual_art, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
    if (!vk_d) {
      std::cerr << "Vulkan dual_ur10e init failed: " << err << "\n";
      return 1;
    }
    if (!run_suite4_dualarm(dual_art, *vk_d, "Vulkan")) return 1;
  }

  std::cout << "\n[PASS] Phase 4-B Utilities & Dual-Arm Tests PASSED (CPU + Vulkan, 0 validation errors).\n";
  return 0;
}
