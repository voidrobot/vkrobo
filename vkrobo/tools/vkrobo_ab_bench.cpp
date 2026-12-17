// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Host Live A/B Benchmark Runner for libvkrobo (CPU vs Vulkan, validation OFF).
// Outputs JSON metrics for FK, Swept World Collision, Multi-seed IK, TrajOpt, and MPC.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/extended_optimizers.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/motion_retargeter.h"
#include "vkrobo/mpc.h"
#include "vkrobo/pose_calibration.h"
#include "vkrobo/robot_segmenter.h"
#include "vkrobo/rrt.h"
#include "vkrobo/scene.h"
#include "vkrobo/sphere_fit.h"
#include "vkrobo/trajectory_seed_fitter.h"
#include "vkrobo/trajectory_timeopt.h"

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double measure_ms(int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  const auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) fn();
  const auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

struct BenchResult {
  std::vector<float> fk_tool_pos;
  std::vector<float> swept_dist;
};

vkrobo::Mesh make_unit_cube_mesh(float half_extent = 0.08f) {
  vkrobo::Mesh m;
  const float h = half_extent;
  m.vertices = {
      {-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h},
      {-h, -h, h},  {h, -h, h},  {h, h, h},  {-h, h, h},
  };
  m.triangles = {
      {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
      {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
      {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5},
  };
  return m;
}

BenchResult run_backend_bench(
    const vkrobo::RobotArtifact& art,
    vkrobo::ComputeBackend& backend,
    const std::string& label,
    const BenchResult* ref,
    bool full_mode,
    bool trailing_comma) {
  const int D = art.num_dof;
  const int B = 4, H = 81;
  std::string err;

  // 1. FK [B*H = 324 states]
  std::vector<float> q_batch(static_cast<std::size_t>(B * H * D));
  for (int s = 0; s < B * H; ++s) {
    std::copy_n(art.default_joint_position.data(), D, q_batch.data() + s * D);
  }
  vkrobo::KinematicsOutput kout;
  const double fk_ms = measure_ms(3, 20, [&] {
    if (!backend.compute_kinematics(q_batch, B * H, kout, err)) {
      throw std::runtime_error("FK failed: " + err);
    }
  });

  // 2. Swept World Collision [B=4, H=81, speed metric ON]
  vkrobo::SceneRuntime scene;
  scene.add_cuboid({0.3f, 0.0f, 0.5f}, {1, 0, 0, 0}, {0.12f, 0.12f, 0.12f});
  vkrobo::SweptSceneCollisionOptions sw_opts;
  sw_opts.sum_distance = true;
  sw_opts.enable_speed_metric = true;
  sw_opts.speed_dt = {0.025f, 0.025f, 0.025f, 0.025f};
  vkrobo::SceneCollisionOutput scout;
  const double swept_ms = measure_ms(3, 20, [&] {
    if (!backend.compute_scene_collision_swept(kout.robot_spheres, B, H, scene, 10000.0f, 0.005f, sw_opts, scout, err)) {
      throw std::runtime_error("Swept failed: " + err);
    }
  });

  // 3. Multi-seed IK (32 seeds)
  std::vector<float> q_goal = art.default_joint_position;
  if (D > 0) q_goal[0] += 0.35f;
  if (D > 1) q_goal[1] += 0.25f;
  if (D > 3) q_goal[3] += 0.30f;
  vkrobo::KinematicsOutput gk;
  backend.compute_kinematics(q_goal, 1, gk, err);

  vkrobo::InverseKinematicsConfig ik_cfg;
  ik_cfg.num_seeds = 32;
  vkrobo::InverseKinematics ik(art, backend, ik_cfg);
  vkrobo::IkSolveRequest ik_req;
  ik_req.batch_size = 1;
  ik_req.num_goalset = 1;
  ik_req.goal_positions = gk.tool_positions;
  ik_req.goal_quaternions_wxyz = gk.tool_quaternions_wxyz;
  vkrobo::IkSolveResult ik_res;
  const double ik_ms = measure_ms(1, 5, [&] {
    if (!ik.solve(ik_req, ik_res, err)) throw std::runtime_error("IK failed: " + err);
  });

  // 4. TrajOpt (4 seeds)
  vkrobo::MotionPlanningConfig mp_cfg;
  mp_cfg.trajectory_optimization.num_seeds = 4;
  mp_cfg.trajectory_optimization.finetune_attempts = 0;
  mp_cfg.trajectory_optimization.enable_timeopt = false;
  mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
  vkrobo::MotionPlanner planner(art, backend, mp_cfg);
  const auto pinfo = planner.info();
  std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * D));
  std::vector<float> tq(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> tv(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> ta(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::vector<float> tj(static_cast<std::size_t>(pinfo.trajectory_steps * D));
  std::uint8_t succ = 0, used_rrt = 0;
  float cost = 0, ccost = 0, dt = 0.025f;
  std::int32_t rrt_it = 0, sel = -1;
  vkrobo::MotionPlanningRequest mreq;
  mreq.start_position = art.default_joint_position.data();
  mreq.goal_position = q_goal.data();
  mreq.optimized_knots = knots.data();
  mreq.trajectory_position = tq.data();
  mreq.trajectory_velocity = tv.data();
  mreq.trajectory_acceleration = ta.data();
  mreq.trajectory_jerk = tj.data();
  mreq.success = &succ;
  mreq.cost = &cost;
  mreq.collision_cost = &ccost;
  mreq.trajectory_dt = &dt;
  mreq.used_rrt = &used_rrt;
  mreq.rrt_iterations = &rrt_it;
  mreq.selected_seed = &sel;
  const double trajopt_ms = measure_ms(1, 3, [&] {
    if (!planner.plan(mreq, err)) throw std::runtime_error("Plan failed: " + err);
  });

  // 5. MPC 1-step (4 timing candidates, 50 L-BFGS iters; reset outside timed region)
  vkrobo::MpcConfig mcfg;
  mcfg.trajectory_dt = std::min(dt, 0.025f);
  vkrobo::MpcController mpc(planner, mcfg);
  std::vector<float> zd(static_cast<std::size_t>(D), 0.0f);
  mpc.reset(q_goal.data(), knots.data());
  vkrobo::MpcResult mres;
  const double mpc_ms = measure_ms(1, 3, [&] {
    mres = mpc.step(art.default_joint_position.data(), zd.data(), zd.data(), zd.data(), 0);
  });

  const bool ik_ok = !ik_res.success.empty() && ik_res.success[0] != 0u;
  const float ik_err = !ik_res.position_errors.empty() ? ik_res.position_errors[0] : -1.0f;
  double fk_ref_diff = 0.0;
  double swept_ref_diff = 0.0;
  if (ref != nullptr) {
    const std::size_t nf = std::min(ref->fk_tool_pos.size(), kout.tool_positions.size());
    for (std::size_t i = 0; i < nf; ++i) {
      fk_ref_diff = std::max(fk_ref_diff, static_cast<double>(std::abs(ref->fk_tool_pos[i] - kout.tool_positions[i])));
    }
    const std::size_t ns = std::min(ref->swept_dist.size(), scout.distances.size());
    for (std::size_t i = 0; i < ns; ++i) {
      swept_ref_diff = std::max(swept_ref_diff, static_cast<double>(std::abs(ref->swept_dist[i] - scout.distances[i])));
    }
  }

  double rnea_64_ms = -1.0, crba_64_ms = -1.0, mesh_coll_64_ms = -1.0;
  double timeopt_4_ms = -1.0, seed_fitter_4_ms = -1.0, servo_ms = -1.0;
  double plan_wall_ms = -1.0, rrt_ms = -1.0, mppi_64_ms = -1.0, sphere_fit_ms = -1.0;
  double mapper_ms = -1.0, seg_ms = -1.0, calib_ms = -1.0, retarget_ms = -1.0;

  if (full_mode) {
    // D1: RNEA + CRBA [batch=64]
    const int B64 = 64;
    std::vector<float> q64(static_cast<std::size_t>(B64 * D), 0.0f);
    std::vector<float> qd64(static_cast<std::size_t>(B64 * D), 0.1f);
    std::vector<float> qdd64(static_cast<std::size_t>(B64 * D), 0.05f);
    for (int i = 0; i < B64; ++i) {
      std::copy_n(art.default_joint_position.data(), D, q64.data() + i * D);
    }
    vkrobo::RneaOutput rnea_o;
    rnea_64_ms = measure_ms(2, 10, [&] {
      if (!backend.compute_rnea_forward(q64, qd64, qdd64, B64, false, nullptr, rnea_o, err)) {
        throw std::runtime_error("RNEA failed: " + err);
      }
    });
    std::vector<float> mass_mat;
    crba_64_ms = measure_ms(2, 10, [&] {
      if (!backend.compute_crba_forward(q64, B64, mass_mat, err)) {
        throw std::runtime_error("CRBA failed: " + err);
      }
    });

    // D1: Mesh SDF collision [batch=64]
    vkrobo::SceneRuntime mesh_scene;
    vkrobo::Mesh cube = make_unit_cube_mesh(0.08f);
    std::vector<float> flat_verts;
    flat_verts.reserve(cube.vertices.size() * 3u);
    for (const auto& v : cube.vertices) {
      flat_verts.push_back(v[0]);
      flat_verts.push_back(v[1]);
      flat_verts.push_back(v[2]);
    }
    std::vector<int> flat_tris;
    flat_tris.reserve(cube.triangles.size() * 3u);
    for (const auto& t : cube.triangles) {
      flat_tris.push_back(t[0]);
      flat_tris.push_back(t[1]);
      flat_tris.push_back(t[2]);
    }
    mesh_scene.add_mesh({0.35f, 0.0f, 0.45f}, {1, 0, 0, 0}, flat_verts, flat_tris);
    vkrobo::KinematicsOutput k64;
    backend.compute_kinematics(q64, B64, k64, err);
    vkrobo::SceneCollisionOptions mopt;
    mopt.sum_distance = true;
    vkrobo::SceneCollisionOutput mscout;
    mesh_coll_64_ms = measure_ms(2, 10, [&] {
      if (!backend.compute_scene_collision(k64.robot_spheres, B64, mesh_scene, 1.0f, 0.02f, mopt, mscout, err)) {
        throw std::runtime_error("Mesh coll failed: " + err);
      }
    });

    // D2: TimeOpt + SeedFitter (4 seeds)
    vkrobo::TrajectoryTimeOptConfig to_cfg;
    to_cfg.num_seeds = 4;
    to_cfg.num_knots = pinfo.num_knots;
    vkrobo::TrajectoryTimeOpt timeopt(art, backend, to_cfg);
    std::vector<float> knots4(static_cast<std::size_t>(4 * pinfo.num_knots * D));
    for (int s = 0; s < 4; ++s) std::copy_n(knots.data(), pinfo.num_knots * D, knots4.data() + s * pinfo.num_knots * D);
    std::vector<float> s4(static_cast<std::size_t>(4 * D)), g4(static_cast<std::size_t>(4 * D));
    for (int s = 0; s < 4; ++s) {
      std::copy_n(art.default_joint_position.data(), D, s4.data() + s * D);
      std::copy_n(q_goal.data(), D, g4.data() + s * D);
    }
    std::vector<float> dt4(4, dt);
    vkrobo::TrajectoryTimeOptRequest toreq;
    toreq.knots = knots4.data();
    toreq.start_position = s4.data();
    toreq.goal_position = g4.data();
    toreq.knot_dt = dt4.data();
    timeopt_4_ms = measure_ms(1, 5, [&] {
      auto tores = timeopt.timeopt(toreq);
      (void)tores;
    });

    vkrobo::TrajectorySeedFitterConfig sf_fit_cfg;
    sf_fit_cfg.num_seeds = 4;
    sf_fit_cfg.num_knots = pinfo.num_knots;
    sf_fit_cfg.interpolation_steps = mp_cfg.trajectory_optimization.interpolation_steps;
    vkrobo::TrajectorySeedFitter fitter(art, backend, sf_fit_cfg);
    const int fit_steps = fitter.info().trajectory_steps;
    std::vector<float> tq4(static_cast<std::size_t>(4 * fit_steps * D), 0.0f);
    for (int s = 0; s < 4; ++s) {
      const int copy_steps = std::min(fit_steps, pinfo.trajectory_steps);
      std::copy_n(tq.data(), copy_steps * D, tq4.data() + s * fit_steps * D);
    }
    std::vector<float> fit_out(static_cast<std::size_t>(4 * pinfo.num_knots * D));
    std::vector<float> fit_dt(4, dt);
    vkrobo::TrajectorySeedFitterRequest freq;
    freq.target_position = tq4.data();
    freq.start_position = s4.data();
    freq.goal_position = g4.data();
    freq.fitted_knots = fit_out.data();
    freq.required_dt = fit_dt.data();
    seed_fitter_4_ms = measure_ms(1, 5, [&] {
      if (!fitter.fit(freq, err)) throw std::runtime_error("SeedFitter failed: " + err);
    });

    // D3: JointTargetServo (1-step)
    vkrobo::JointTargetServo servo(vkrobo::JointServoLimits::from_artifact(art));
    vkrobo::JointServoState st0;
    st0.batch_size = 1;
    st0.dof = D;
    st0.position = art.default_joint_position;
    st0.velocity.assign(static_cast<std::size_t>(D), 0.0f);
    st0.acceleration.assign(static_cast<std::size_t>(D), 0.0f);
    st0.jerk.assign(static_cast<std::size_t>(D), 0.0f);
    st0.has_velocity = true;
    vkrobo::JointServoState stg = st0;
    stg.position = q_goal;
    servo.reset(st0);
    servo.set_target(stg);
    servo_ms = measure_ms(5, 200, [&] {
      auto cmd = servo.step(st0);
      (void)cmd;
    });

    // D4: MotionPlanner (table + wall) + RRT-Connect
    vkrobo::SceneRuntime wall_scene;
    wall_scene.add_cuboid({0.0f, 0.0f, -0.05f}, {1, 0, 0, 0}, {1.6f, 1.6f, 0.1f});
    wall_scene.add_cuboid({0.42f, 0.0f, 0.35f}, {1, 0, 0, 0}, {0.06f, 0.50f, 0.50f});
    vkrobo::MotionPlanner wall_planner(art, backend, mp_cfg, &wall_scene);
    plan_wall_ms = measure_ms(1, 2, [&] {
      if (!wall_planner.plan(mreq, err)) throw std::runtime_error("Wall plan failed: " + err);
    });

    vkrobo::RrtConfig rcfg;
    vkrobo::RrtPlanner rrt(art, backend, rcfg, &wall_scene);
    const int max_nodes = rrt.info().max_path_nodes;
    std::vector<float> rrt_path(static_cast<std::size_t>(max_nodes * D));
    std::int32_t rrt_cnt = 0, rrt_iters = 0;
    std::uint8_t rrt_ok = 0;
    vkrobo::RrtRequest rreq;
    rreq.start_position = art.default_joint_position.data();
    rreq.goal_position = q_goal.data();
    rreq.path = rrt_path.data();
    rreq.path_count = &rrt_cnt;
    rreq.success = &rrt_ok;
    rreq.iterations = &rrt_iters;
    rreq.num_plans = 1;
    rrt_ms = measure_ms(1, 3, [&] {
      rrt.reset_seed();
      if (!rrt.plan(rreq, err)) throw std::runtime_error("RRT failed: " + err);
    });

    // D4: MPPI (64 particles)
    vkrobo::MppiConfig mppi_cfg;
    mppi_cfg.num_particles = 64;
    mppi_cfg.num_iters = 5;
    mppi_cfg.action_dim = D;
    vkrobo::MppiOptimizer mppi(mppi_cfg);
    mppi_64_ms = measure_ms(1, 5, [&] {
      auto res = mppi.optimize(art.default_joint_position, [&](const std::vector<float>& samples, std::int32_t n, std::vector<float>& costs, std::string& cerr) -> bool {
        vkrobo::KinematicsOutput ko;
        if (!backend.compute_kinematics(samples, n, ko, cerr)) return false;
        costs.assign(static_cast<std::size_t>(n), 0.0f);
        for (int i = 0; i < n; ++i) {
          float dx = ko.tool_positions[i * 3 + 0] - gk.tool_positions[0];
          float dy = ko.tool_positions[i * 3 + 1] - gk.tool_positions[1];
          float dz = ko.tool_positions[i * 3 + 2] - gk.tool_positions[2];
          costs[i] = dx * dx + dy * dy + dz * dz;
        }
        return true;
      });
      (void)res;
    });

    // D4: SphereFit
    vkrobo::SphereFitConfig sf_cfg;
    sf_cfg.num_spheres = 8;
    sphere_fit_ms = measure_ms(1, 5, [&] {
      auto sfr = vkrobo::fit_spheres_to_mesh(cube, sf_cfg);
      (void)sfr;
    });

    // D5: Mapper3D (depth 320x240 -> TSDF -> 64^3 ESDF)
    const int W = 320, DH = 240;
    std::vector<float> depth_img(static_cast<std::size_t>(W * DH), 1.2f);
    vkrobo::Mapper3DConfig map_cfg;
    map_cfg.esdf_grid_shape = {64, 64, 64};
    map_cfg.enable_rgb = false;
    vkrobo::Mapper3D mapper(map_cfg, &backend);
    std::vector<float> esdf_out;
    mapper_ms = measure_ms(1, 3, [&] {
      mapper.reset();
      if (!mapper.integrate_depth(depth_img, DH, W, {250.0f, 250.0f, 160.0f, 120.0f},
                                  {0.0f, 0.0f, 1.5f}, {1.0f, 0.0f, 0.0f, 0.0f},
                                  nullptr, nullptr, nullptr, err) ||
          !mapper.compute_esdf(esdf_out, nullptr, err)) {
        throw std::runtime_error("Mapper3D failed: " + err);
      }
    });

    // D5: RobotSegmenter (320x240)
    vkrobo::RobotSegmenter seg(art, backend, 0.05f);
    vkrobo::DepthCameraObservation obs;
    obs.width = W;
    obs.height = DH;
    obs.intrinsics = {250.0f, 250.0f, 160.0f, 120.0f, 1.0f};
    obs.camera_position = {0.0f, 0.0f, 1.5f};
    obs.depth_image = depth_img;
    vkrobo::RobotSegmentationOutput seg_out;
    seg_ms = measure_ms(1, 5, [&] {
      if (!seg.segment_depth_image(obs, art.default_joint_position, seg_out, err)) {
        throw std::runtime_error("RobotSegmenter failed: " + err);
      }
    });

    // D5: PoseCalibration (512 observed pts, seed provided)
    vkrobo::PoseCalibrationConfig ccfg;
    ccfg.rotation_samples = 4;
    ccfg.coarse_mesh_points = 128;
    ccfg.fine_mesh_points = 256;
    ccfg.coarse_observed_points = 512;
    ccfg.fine_observed_points = 512;
    ccfg.surface_points = 256;
    ccfg.coarse_iterations = 10;
    ccfg.fine_iterations = 10;
    ccfg.surface_iterations = 5;
    vkrobo::PoseCalibration calib(ccfg, &backend);
    vkrobo::CalibrationMesh cmesh;
    cmesh.vertices = cube.vertices;
    cmesh.triangles = cube.triangles;
    std::vector<std::array<float, 3>> obs_pts;
    obs_pts.reserve(512);
    for (int i = 0; i < 512; ++i) {
      float u = -0.08f + 0.16f * (static_cast<float>(i % 16) / 15.0f);
      float v = -0.08f + 0.16f * (static_cast<float>((i / 16) % 16) / 15.0f);
      obs_pts.push_back({u, v, 0.08f});
    }
    std::array<float, 16> seed_tf = {1, 0, 0, 0.01f, 0, 1, 0, 0.0f, 0, 0, 1, 0.0f, 0, 0, 0, 1};
    calib_ms = measure_ms(1, 3, [&] {
      auto cres = calib.detect(cmesh, obs_pts, seed_tf);
      (void)cres;
    });

    // D6: MotionRetargeter (1 frame)
    vkrobo::MotionRetargeterConfig ret_cfg;
    ret_cfg.use_mpc = false;
    ret_cfg.num_seeds_global = 16;
    vkrobo::MotionRetargeter retargeter(art, backend, ret_cfg);
    vkrobo::RetargetFrameTarget rtgt;
    rtgt.positions = gk.tool_positions;
    rtgt.quaternions_wxyz = gk.tool_quaternions_wxyz;
    retarget_ms = measure_ms(1, 5, [&] {
      auto rres = retargeter.solve_frame(rtgt);
      (void)rres;
    });
  }

  std::cout << std::fixed << std::setprecision(3)
            << "  \"" << label << "\": {\n"
            << "    \"device\": \"" << backend.device_name() << "\",\n"
            << "    \"fk_324_ms\": " << fk_ms << ",\n"
            << "    \"swept_324_ms\": " << swept_ms << ",\n"
            << "    \"ik_32seed_ms\": " << ik_ms << ",\n"
            << "    \"ik_success\": " << (ik_ok ? "true" : "false") << ",\n"
            << "    \"ik_pos_err_m\": " << std::setprecision(6) << ik_err << ",\n"
            << "    \"trajopt_4seed_ms\": " << std::setprecision(3) << trajopt_ms << ",\n"
            << "    \"trajopt_success\": " << (succ ? "true" : "false") << ",\n"
            << "    \"mpc_1step_ms\": " << mpc_ms << ",\n"
            << "    \"mpc_feasible\": " << (mres.feasible ? "true" : "false") << ",\n"
            << "    \"mpc_hz\": " << (1000.0 / std::max(mpc_ms, 1e-3)) << ",\n";
  if (full_mode) {
    std::cout << "    \"rnea_64_ms\": " << rnea_64_ms << ",\n"
              << "    \"crba_64_ms\": " << crba_64_ms << ",\n"
              << "    \"mesh_coll_64_ms\": " << mesh_coll_64_ms << ",\n"
              << "    \"timeopt_4_ms\": " << timeopt_4_ms << ",\n"
              << "    \"seed_fitter_4_ms\": " << seed_fitter_4_ms << ",\n"
              << "    \"servo_1step_ms\": " << std::setprecision(5) << servo_ms << ",\n"
              << std::setprecision(3)
              << "    \"plan_table_wall_ms\": " << plan_wall_ms << ",\n"
              << "    \"rrt_connect_ms\": " << rrt_ms << ",\n"
              << "    \"mppi_64_ms\": " << mppi_64_ms << ",\n"
              << "    \"sphere_fit_ms\": " << sphere_fit_ms << ",\n"
              << "    \"mapper3d_esdf_ms\": " << mapper_ms << ",\n"
              << "    \"robot_segmenter_ms\": " << seg_ms << ",\n"
              << "    \"pose_calibration_ms\": " << calib_ms << ",\n"
              << "    \"retarget_1frame_ms\": " << retarget_ms << ",\n";
  }
  std::cout << "    \"fk_vs_cpu_max_err_m\": " << std::scientific << fk_ref_diff << ",\n"
            << "    \"swept_vs_cpu_max_err\": " << swept_ref_diff << "\n"
            << std::fixed
            << "  }" << (trailing_comma ? "," : "") << "\n";
  return BenchResult{kout.tool_positions, scout.distances};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <artifact_dir> <dynamics_dir> <spirv_dir> [--full]\n";
    return 1;
  }
  bool full_mode = false;
  for (int i = 4; i < argc; ++i) {
    if (std::string(argv[i]) == "--full") full_mode = true;
  }
  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], art, err) ||
      !vkrobo::load_robot_dynamics_extension(argv[2], art, err)) {
    std::cerr << "Artifact load failed: " << err << "\n";
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(art);
  auto vk = vkrobo::create_vulkan_backend(art, argv[3], false, err);  // validation OFF for real perf
  if (!vk) {
    std::cerr << "Vulkan init failed: " << err << "\n";
    return 1;
  }

  std::cout << "{\n";
  const BenchResult cpu_res = run_backend_bench(art, *cpu, "vkrobo_cpu", nullptr, full_mode, true);
  run_backend_bench(art, *vk, "vkrobo_vulkan", &cpu_res, full_mode, false);
  std::cout << "}\n";
  return 0;
}
