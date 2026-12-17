// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Verifies that promoted Config parameters take effect, >16-DoF Halton sampling
// uses distinct primes without wrapping, and invalid Config values are rejected.

#include <cmath>
#include "test_vulkan_env.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/advanced_costs_planners.h"
#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/control_utilities.h"
#include "vkrobo/extended_optimizers.h"
#include "vkrobo/halton_utils.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/motion_retargeter.h"
#include "vkrobo/mpc.h"
#include "vkrobo/pose_calibration.h"
#include "vkrobo/robot_loader.h"
#include "vkrobo/rrt.h"
#include "vkrobo/scene.h"
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/trajectory_timeopt.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_fail;
  }
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const std::invalid_argument&) {
    return true;
  }
}

struct TempFileGuard {
  std::string path;
  ~TempFileGuard() {
    if (!path.empty()) std::remove(path.c_str());
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <artifact_dir> <dynamics_dir> <spirv_dir>\n";
    return 2;
  }
  const std::string artifact_dir = argv[1];
  const std::string dynamics_dir = argv[2];
  const std::string spirv_dir = argv[3];

  // 1. Dynamic prime generation (> 16 DoF, no wrapping)
  {
    const std::vector<int> primes = vkrobo::generate_primes(24);
    check(primes.size() == 24u, "generate_primes(24) returns 24 primes");
    check(primes[0] == 2 && primes[15] == 53, "first 16 primes match standard table");
    check(primes[16] == 59 && primes[23] == 89, "primes beyond 16th are distinct and accurate");
    const float h0 = vkrobo::halton_radical_inverse(7, primes[0]);
    const float h16 = vkrobo::halton_radical_inverse(7, primes[16]);
    check(std::fabs(h0 - h16) > 1.0e-3f, "Halton dim 0 and dim 16 no longer collide");
  }

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(artifact_dir, art, err)) {
    std::cerr << "Failed to load artifact: " << err << "\n";
    return 1;
  }
  if (!vkrobo::load_robot_dynamics_extension(dynamics_dir, art, err)) {
    std::cerr << "Failed to load dynamics: " << err << "\n";
    return 1;
  }
  auto cpu = vkrobo::create_cpu_backend(art);
  auto vk = vkrobo::create_vulkan_backend(art, spirv_dir, vkrobo_test::enable_vulkan_validation(), err);
  check(vk != nullptr, "Vulkan backend initialized with validation layer");

  const int D = art.num_dof;

  // 2. RrtConfig overrides & validation guards
  {
    vkrobo::RrtConfig rcfg;
    rcfg.max_iterations = 8;
    rcfg.max_plans = 4;
    rcfg.samples_per_iteration = 12;
    rcfg.max_nodes_per_tree = 256;
    rcfg.max_path_nodes = 128;
    rcfg.fixed_steer_steps = 32;
    rcfg.direct_steer_steps = 64;
    rcfg.shortcut_path_capacity = 10;
    rcfg.shortcut_state_capacity = 512;
    rcfg.sample_buffer_size = 512;
    rcfg.cspace_resolution = 0.05f;
    rcfg.max_extension_distance = 0.8f;
    rcfg.similarity_threshold = 5.0e-4f;
    rcfg.distance_weight.assign(static_cast<std::size_t>(D), 1.5f);

    vkrobo::RrtPlanner planner(art, *cpu, rcfg);
    const auto info = planner.info();
    check(info.samples_per_iteration == 12, "RrtConfig::samples_per_iteration reflected in info()");
    check(info.max_nodes_per_tree == 256, "RrtConfig::max_nodes_per_tree reflected in info()");
    check(info.max_path_nodes == 128, "RrtConfig::max_path_nodes reflected in info()");

    std::vector<float> q_start = art.default_joint_position;
    std::vector<float> q_goal = art.default_joint_position;
    q_goal[0] += 0.2f;
    std::vector<float> path(static_cast<std::size_t>(info.max_path_nodes) * D, 0.0f);
    std::int32_t path_count = 0;
    std::uint8_t success = 0;
    std::int32_t iters = 0;
    vkrobo::RrtRequest req;
    req.start_position = q_start.data();
    req.goal_position = q_goal.data();
    req.path = path.data();
    req.path_count = &path_count;
    req.success = &success;
    req.iterations = &iters;
    req.num_plans = 1;
    check(planner.plan(req, err) && success == 1u && path_count >= 2,
          "RrtPlanner succeeds with custom RrtConfig");

    vkrobo::RrtConfig bad1 = rcfg;
    bad1.cspace_resolution = 0.0f;
    check(expect_throws([&] { vkrobo::RrtPlanner p(art, *cpu, bad1); }),
          "RrtPlanner rejects cspace_resolution <= 0");

    vkrobo::RrtConfig bad2 = rcfg;
    bad2.fixed_steer_steps = 2;
    check(expect_throws([&] { vkrobo::RrtPlanner p(art, *cpu, bad2); }),
          "RrtPlanner rejects fixed_steer_steps < 3");

    vkrobo::RrtConfig bad3 = rcfg;
    bad3.distance_weight = {1.0f};
    check(expect_throws([&] { vkrobo::RrtPlanner p(art, *cpu, bad3); }),
          "RrtPlanner rejects mismatched distance_weight size");
  }

  // 3. InverseKinematicsConfig overrides on CPU & Vulkan
  {
    vkrobo::KinematicsOutput fk;
    check(cpu->compute_kinematics(art.default_joint_position, 1, fk, err), "FK for IK goal");

    vkrobo::InverseKinematicsConfig icfg;
    icfg.num_seeds = 8;
    icfg.lbfgs_iterations = 20;
    icfg.num_seed_samples = 64;
    icfg.convergence_iteration = 5;
    icfg.cost_delta_threshold = 1.0e-5f;
    icfg.cost_relative_threshold = 1.0e-4f;
    icfg.cspace_target_weight = 1.0f;
    icfg.cspace_target_dof_weight.assign(static_cast<std::size_t>(D), 2.0f);
    icfg.cspace_rank_dof_weight.assign(static_cast<std::size_t>(D), 1.5f);

    vkrobo::IkSolveRequest ireq;
    ireq.batch_size = 1;
    ireq.num_goalset = 1;
    ireq.num_solutions = 1;
    ireq.goal_positions = fk.tool_positions;
    ireq.goal_quaternions_wxyz = fk.tool_quaternions_wxyz;
    ireq.current_positions = art.default_joint_position;

    vkrobo::InverseKinematics ik_cpu(art, *cpu, icfg);
    vkrobo::IkSolveResult res_cpu;
    check(ik_cpu.solve(ireq, nullptr, res_cpu, err) && res_cpu.success[0] == 1u,
          "CPU IK succeeds with custom InverseKinematicsConfig");

    if (vk != nullptr) {
      vkrobo::InverseKinematics ik_vk(art, *vk, icfg);
      vkrobo::IkSolveResult res_vk;
      check(ik_vk.solve(ireq, nullptr, res_vk, err) && res_vk.success[0] == 1u,
            "Vulkan IK succeeds with custom InverseKinematicsConfig");
    }
  }

  // 4. TrajectoryOptimizationConfig overrides & validation guards
  {
    vkrobo::TrajectoryOptimizationConfig tcfg;
    tcfg.num_seeds = 2;
    tcfg.max_iterations = 15;
    tcfg.refinement_iterations = 5;
    tcfg.finetune_attempts = 0;
    tcfg.interpolation_buffer_size = 256;
    tcfg.timeopt_num_intervals = 127;
    tcfg.timeopt_max_iterations = 6;
    tcfg.lbfgs_history_m = 8;
    tcfg.lbfgs_epsilon = 0.05f;
    tcfg.lbfgs_initial_step_scale = 0.05f;
    tcfg.lbfgs_step_scale = 0.3f;
    tcfg.line_search_scales = {0.0f, 0.25f, 1.0f};
    tcfg.state_bound_weight = {150.0f, 60.0f, 60.0f, 25.0f, 25.0f};
    tcfg.world_collision_weight = 250.0f;
    tcfg.self_collision_weight = 60.0f;
    tcfg.rank_horizon_trim = 4;

    vkrobo::TrajectoryOptimizer opt(art, *cpu, tcfg);
    check(opt.timeopt_trajectory().capacity == 256,
          "TrajectoryOptimizationConfig::interpolation_buffer_size controls timeopt capacity");

    std::vector<float> q0 = art.default_joint_position;
    std::vector<float> q1 = art.default_joint_position;
    q1[0] += 0.15f;
    const auto info = opt.info();
    std::vector<float> knots(static_cast<std::size_t>(info.num_knots) * D, 0.0f);
    std::vector<float> pos(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
    std::vector<float> vel(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
    std::vector<float> acc(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
    std::vector<float> jrk(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
    std::uint8_t ok = 0;
    float cost_out = 0.0f;
    float coll_out = 0.0f;
    float dt_out = 0.0f;
    std::int32_t sel_seed = -1;
    vkrobo::TrajectoryOptimizationRequest req;
    req.start_position = q0.data();
    req.goal_position = q1.data();
    req.optimized_knots = knots.data();
    req.trajectory_position = pos.data();
    req.trajectory_velocity = vel.data();
    req.trajectory_acceleration = acc.data();
    req.trajectory_jerk = jrk.data();
    req.success = &ok;
    req.cost = &cost_out;
    req.collision_cost = &coll_out;
    req.trajectory_dt = &dt_out;
    req.selected_seed = &sel_seed;
    check(opt.optimize(req, err) && ok == 1u,
          "TrajectoryOptimizer succeeds with custom TrajectoryOptimizationConfig");

    vkrobo::TrajectoryOptimizationConfig bad = tcfg;
    bad.lbfgs_history_m = 0;
    check(expect_throws([&] { vkrobo::TrajectoryOptimizer o(art, *cpu, bad); }),
          "TrajectoryOptimizer rejects lbfgs_history_m <= 0");
  }

  // 5. MpcConfig & MotionPlanningConfig overrides
  {
    vkrobo::MotionPlanningConfig mpcfg;
    mpcfg.trajectory_optimization.num_seeds = 2;
    mpcfg.trajectory_optimization.finetune_attempts = 0;
    mpcfg.trajectory_optimization.enable_timeopt = false;
    mpcfg.rrt.max_plans = 4;
    mpcfg.inverse_kinematics.num_seeds = 4;
    mpcfg.max_waypoints = 64;
    mpcfg.linear_phase_max_attempts = 8;
    mpcfg.seed_fitter.irls_iterations = 3;
    vkrobo::MotionPlanner mp(art, *cpu, mpcfg);

    vkrobo::MpcConfig mcfg;
    mcfg.iterations = 5;
    mcfg.minimum_dt = 0.002f;
    mcfg.validation_interpolation_dt = 0.005f;
    mcfg.max_sphere_step_scale = 2.5f;
    mcfg.lbfgs_history_m = 10;
    mcfg.lbfgs_epsilon = 0.02f;
    mcfg.lbfgs_initial_step_scale = 0.02f;
    mcfg.line_search_scales = {0.05f, 0.5f, 1.0f};
    vkrobo::MpcController mpc(mp, mcfg);
    const auto minfo = mpc.info();
    std::vector<float> seed_knots(static_cast<std::size_t>(minfo.num_knots) * D, 0.0f);
    for (int k = 0; k < minfo.num_knots; ++k) {
      for (int d = 0; d < D; ++d) {
        seed_knots[static_cast<std::size_t>(k) * D + d] = art.default_joint_position[static_cast<std::size_t>(d)];
      }
    }
    mpc.reset(art.default_joint_position.data(), seed_knots.data());
    std::vector<float> zeros(static_cast<std::size_t>(D), 0.0f);
    const auto mres = mpc.step(art.default_joint_position.data(), zeros.data(), zeros.data(), zeros.data(), 0);
    check(mres.feasible, "MpcController succeeds with custom MpcConfig");

    vkrobo::MpcConfig bad_mcfg = mcfg;
    bad_mcfg.lbfgs_history_m = 0;
    check(expect_throws([&] { vkrobo::MpcController m(mp, bad_mcfg); }),
          "MpcController rejects lbfgs_history_m <= 0");
  }

  // 6. UrdfLoadOptions, JointServoLimits, StompParticleProcessor, Mapper3DConfig, PrmConfig
  {
    TempFileGuard tmp{"/tmp/vkrobo_cfg_override_test.urdf"};
    {
      std::ofstream f(tmp.path);
      f << "<robot name=\"cfg_bot\">"
        << "<link name=\"base\"/>"
        << "<link name=\"link1\"><inertial><mass value=\"1.0\"/>"
        << "<inertia ixx=\"0.01\" ixy=\"0\" ixz=\"0\" iyy=\"0.01\" iyz=\"0\" izz=\"0.01\"/></inertial></link>"
        << "<joint name=\"j1\" type=\"revolute\"><parent link=\"base\"/><child link=\"link1\"/>"
        << "<origin xyz=\"0 0 0.5\" rpy=\"0 0 0\"/><axis xyz=\"0 0 1\"/></joint>"
        << "</robot>\n";
    }
    vkrobo::UrdfLoadOptions uopts;
    uopts.default_joint_lower = -1.5f;
    uopts.default_joint_upper = 2.5f;
    uopts.default_velocity_limit = 3.5f;
    uopts.default_acceleration_limit = 7.5f;
    uopts.default_jerk_limit = 75.0f;
    uopts.default_effort_limit = 42.0f;
    uopts.gravity = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.72f};
    uopts.placeholder_sphere_radius = 0.12f;

    vkrobo::RobotArtifact u_art;
    check(vkrobo::load_robot_from_urdf(tmp.path, uopts, u_art, err), "load_robot_from_urdf succeeds");
    check(std::fabs(u_art.joint_position_bounds[0] - (-1.5f)) < 1e-5f, "UrdfLoadOptions::default_joint_lower");
    check(std::fabs(u_art.joint_position_bounds[1] - 2.5f) < 1e-5f, "UrdfLoadOptions::default_joint_upper");
    check(std::fabs(u_art.joint_velocity_bounds[1] - 3.5f) < 1e-5f, "UrdfLoadOptions::default_velocity_limit");
    check(std::fabs(u_art.joint_acceleration_bounds[1] - 7.5f) < 1e-5f, "UrdfLoadOptions::default_acceleration_limit");
    check(std::fabs(u_art.joint_jerk_bounds[1] - 75.0f) < 1e-5f, "UrdfLoadOptions::default_jerk_limit");
    check(std::fabs(u_art.joint_effort_bounds[1] - 42.0f) < 1e-5f, "UrdfLoadOptions::default_effort_limit");
    check(std::fabs(u_art.gravity[5] - 3.72f) < 1e-5f, "UrdfLoadOptions::gravity");
    check(std::fabs(u_art.link_spheres[3] - 0.12f) < 1e-5f, "UrdfLoadOptions::placeholder_sphere_radius");

    // JointServoLimits fallback override
    vkrobo::RobotArtifact no_acc_art = u_art;
    no_acc_art.joint_acceleration_bounds.clear();
    no_acc_art.joint_jerk_bounds.clear();
    const auto lim = vkrobo::JointServoLimits::from_artifact(no_acc_art, 8.0f, 120.0f);
    check(std::fabs(lim.acceleration_upper[0] - 8.0f) < 1e-5f &&
              std::fabs(lim.jerk_upper[0] - 120.0f) < 1e-5f,
          "JointServoLimits::from_artifact honors custom fallback accel/jerk");

    // StompParticleProcessor custom regularization
    vkrobo::StompParticleProcessor stomp(12, 3, 1.0e-2);
    std::vector<float> samples(2 * 12 * 3, 0.5f);
    check(stomp.process_samples(samples, 2, err), "StompParticleProcessor accepts custom regularization");

    // Mapper3DConfig custom esdf_default_distance
    vkrobo::Mapper3DConfig map_cfg;
    map_cfg.esdf_grid_shape = {8, 8, 8};
    map_cfg.esdf_default_distance = 42.0f;
    vkrobo::Mapper3D mapper(map_cfg, cpu.get());
    std::vector<float> esdf;
    check(mapper.compute_esdf(esdf, nullptr, err) && !esdf.empty() &&
              std::fabs(esdf[0] - 42.0f) < 1e-4f,
          "Mapper3DConfig::esdf_default_distance applied on empty grid");

    // PrmConfig overrides
    vkrobo::PrmConfig pcfg;
    pcfg.num_roadmap_nodes = 12;
    pcfg.k_neighbors = 4;
    pcfg.collision_tolerance = 2.0e-5f;
    pcfg.max_sampling_attempt_multiplier = 4;
    pcfg.query_neighbor_multiplier = 3;
    vkrobo::PrmGraphPlanner prm(art, *cpu, pcfg);
    vkrobo::SceneRuntime empty_scene;
    check(prm.build_roadmap(empty_scene, err) && prm.node_count() == 12u,
          "PrmGraphPlanner succeeds with custom PrmConfig");

    // 7. Regression guards for Round-1 blind audit findings (OOB / overflow / hang / NaN)
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    check(expect_throws([&] { (void)vkrobo::generate_primes(5000); }),
          "generate_primes rejects excessive count");
    {
      vkrobo::RrtConfig bad_rrt;
      bad_rrt.max_plans = 4;
      bad_rrt.samples_per_iteration = 64;
      bad_rrt.sample_buffer_size = 16;  // 2*16 < 4*64
      check(expect_throws([&] { vkrobo::RrtPlanner p(art, *cpu, bad_rrt); }),
            "RrtPlanner rejects sample_buffer_size smaller than max_plans * samples_per_iteration");
      vkrobo::RrtConfig neg_ext;
      neg_ext.max_extension_distance = -0.5f;
      check(expect_throws([&] { vkrobo::RrtPlanner p(art, *cpu, neg_ext); }),
            "RrtPlanner rejects negative max_extension_distance");
      vkrobo::RrtConfig tiny_res;
      tiny_res.max_iterations = 2;
      tiny_res.max_plans = 1;
      tiny_res.samples_per_iteration = 4;
      tiny_res.fixed_steer_steps = 8;
      tiny_res.direct_steer_steps = 8;
      tiny_res.cspace_resolution = 1.0e-12f;  // Must clamp in double without float->int32 overflow UB
      vkrobo::RrtPlanner p_tiny(art, *cpu, tiny_res);
      std::vector<float> q0 = art.default_joint_position;
      std::vector<float> q1 = q0;
      q1[0] += 0.1f;
      std::vector<float> path_buf(static_cast<std::size_t>(p_tiny.info().max_path_nodes) * D, 0.0f);
      std::int32_t pc = 0, it = 0;
      std::uint8_t ok_tiny = 0;
      vkrobo::RrtRequest req_tiny{};
      req_tiny.start_position = q0.data();
      req_tiny.goal_position = q1.data();
      req_tiny.path = path_buf.data();
      req_tiny.path_count = &pc;
      req_tiny.success = &ok_tiny;
      req_tiny.iterations = &it;
      req_tiny.num_plans = 1;
      check(p_tiny.plan(req_tiny, err), "RrtPlanner handles tiny cspace_resolution without float->int overflow UB");
    }
    {
      vkrobo::TrajectoryOptimizationConfig huge_trim;
      huge_trim.num_seeds = 2;
      huge_trim.max_iterations = 5;
      huge_trim.refinement_iterations = 2;
      huge_trim.finetune_attempts = 0;
      huge_trim.enable_timeopt = false;
      huge_trim.rank_horizon_trim = 10000;  // >= H must clamp safely, never OOB
      vkrobo::TrajectoryOptimizer opt_trim(art, *cpu, huge_trim);
      const auto info = opt_trim.info();
      std::vector<float> q0 = art.default_joint_position;
      std::vector<float> knots(static_cast<std::size_t>(info.num_knots) * D, 0.0f);
      std::vector<float> pos(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
      std::vector<float> vel(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
      std::vector<float> acc(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
      std::vector<float> jrk(static_cast<std::size_t>(info.trajectory_steps) * D, 0.0f);
      std::uint8_t ok = 0;
      float c_out = 0.0f, col_out = 0.0f, dt_out = 0.0f;
      std::int32_t sel = -1;
      vkrobo::TrajectoryOptimizationRequest treq;
      treq.start_position = q0.data();
      treq.goal_position = q0.data();
      treq.optimized_knots = knots.data();
      treq.trajectory_position = pos.data();
      treq.trajectory_velocity = vel.data();
      treq.trajectory_acceleration = acc.data();
      treq.trajectory_jerk = jrk.data();
      treq.success = &ok;
      treq.cost = &c_out;
      treq.collision_cost = &col_out;
      treq.trajectory_dt = &dt_out;
      treq.selected_seed = &sel;
      check(opt_trim.optimize(treq, err), "TrajectoryOptimizer handles rank_horizon_trim >= H without OOB");

      vkrobo::TrajectoryOptimizationConfig nan_cfg;
      nan_cfg.dt_epsilon = kNan;
      check(expect_throws([&] { vkrobo::TrajectoryOptimizer o(art, *cpu, nan_cfg); }),
            "TrajectoryOptimizer rejects NaN dt_epsilon");
    }
    {
      vkrobo::Mapper3DConfig bad_map;
      bad_map.raycast_min_step_voxels = 0.0f;
      check(expect_throws([&] { vkrobo::Mapper3D m(bad_map, cpu.get()); }),
            "Mapper3D rejects raycast_min_step_voxels <= 0");
    }
    {
      vkrobo::TrajectoryTimeOptConfig bad_to;
      bad_to.fraction_to_boundary = 1.5;
      check(expect_throws([&] { vkrobo::TrajectoryTimeOpt t(art, *cpu, bad_to); }),
            "TrajectoryTimeOpt rejects invalid fraction_to_boundary");
    }
    {
      vkrobo::InverseKinematicsConfig bad_ik;
      bad_ik.cspace_target_dof_weight = {1.0f};
      check(expect_throws([&] { vkrobo::InverseKinematics ik(art, *cpu, bad_ik); }),
            "InverseKinematics rejects mismatched cspace_target_dof_weight size");
      vkrobo::InverseKinematicsConfig nan_ik;
      nan_ik.cost_delta_threshold = kNan;
      check(expect_throws([&] { vkrobo::InverseKinematics ik(art, *cpu, nan_ik); }),
            "InverseKinematics rejects NaN cost_delta_threshold");
    }
    {
      vkrobo::PoseCalibrationConfig bad_pc;
      bad_pc.surface_lambda_factor = 0.5f;
      check(expect_throws([&] { vkrobo::PoseCalibration pc(bad_pc, cpu.get()); }),
            "PoseCalibration rejects surface_lambda_factor <= 1");
    }
    {
      vkrobo::MotionRetargeterConfig bad_mr;
      bad_mr.mpc_max_trajectory_dt = kNan;
      check(expect_throws([&] { vkrobo::MotionRetargeter mr(art, *cpu, bad_mr); }),
            "MotionRetargeter rejects NaN mpc_max_trajectory_dt");
    }
    {
      vkrobo::PrmConfig bad_prm;
      bad_prm.collision_tolerance = kNan;
      check(expect_throws([&] { vkrobo::PrmGraphPlanner prm_bad(art, *cpu, bad_prm); }),
            "PrmGraphPlanner rejects NaN collision_tolerance");
    }
  }

  if (g_fail == 0) {
    std::cout << "[PASS] vkrobo_config_overrides_test: all checks passed\n";
    return 0;
  }
  std::cerr << "[FAIL] vkrobo_config_overrides_test: " << g_fail << " failures\n";
  return 1;
}
