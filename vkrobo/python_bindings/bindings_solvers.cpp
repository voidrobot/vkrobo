// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "bindings_common.h"

#include "vkrobo/control_utilities.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/motion_retargeter.h"
#include "vkrobo/mpc.h"
#include "vkrobo/rrt.h"
#include "vkrobo/trajectory_optimization.h"
#include "vkrobo/trajectory_timeopt.h"

namespace vkrobo_py {

struct PyInverseKinematics {
  std::shared_ptr<PyBackend> backend;
  std::shared_ptr<vkrobo::SceneRuntime> scene;
  std::unique_ptr<vkrobo::InverseKinematics> solver;
};

struct PyTrajectoryOptimizer {
  std::shared_ptr<PyBackend> backend;
  std::shared_ptr<vkrobo::SceneRuntime> scene;
  std::unique_ptr<vkrobo::TrajectoryOptimizer> solver;
};

struct PyTrajectoryTimeOpt {
  std::shared_ptr<PyBackend> backend;
  std::unique_ptr<vkrobo::TrajectoryTimeOpt> solver;
};

struct PyRrtPlanner {
  std::shared_ptr<PyBackend> backend;
  std::shared_ptr<vkrobo::SceneRuntime> scene;
  std::unique_ptr<vkrobo::RrtPlanner> solver;
};

struct PyMotionPlanner {
  std::shared_ptr<PyBackend> backend;
  std::shared_ptr<vkrobo::SceneRuntime> scene;
  std::unique_ptr<vkrobo::MotionPlanner> planner;
};

struct PyMpcController {
  std::shared_ptr<PyMotionPlanner> planner;
  std::unique_ptr<vkrobo::MpcController> controller;
};

struct PyMotionRetargeter {
  std::shared_ptr<PyBackend> backend;
  std::shared_ptr<vkrobo::SceneRuntime> scene;
  std::unique_ptr<vkrobo::MotionRetargeter> retargeter;
};

void bind_solvers(py::module_& m) {
  // --- InverseKinematics ---
  py::class_<vkrobo::InverseKinematicsConfig>(m, "InverseKinematicsConfig")
      .def(py::init<>())
      .def_readwrite("num_seeds", &vkrobo::InverseKinematicsConfig::num_seeds)
      .def_readwrite("lm_num_seeds", &vkrobo::InverseKinematicsConfig::lm_num_seeds)
      .def_readwrite("lm_iterations", &vkrobo::InverseKinematicsConfig::lm_iterations)
      .def_readwrite("lbfgs_iterations", &vkrobo::InverseKinematicsConfig::lbfgs_iterations)
      .def_readwrite("exit_early", &vkrobo::InverseKinematicsConfig::exit_early)
      .def_readwrite("position_tolerance", &vkrobo::InverseKinematicsConfig::position_tolerance)
      .def_readwrite("orientation_tolerance", &vkrobo::InverseKinematicsConfig::orientation_tolerance)
      .def_readwrite("position_weight", &vkrobo::InverseKinematicsConfig::position_weight)
      .def_readwrite("orientation_weight", &vkrobo::InverseKinematicsConfig::orientation_weight)
      .def_readwrite("cspace_target_weight", &vkrobo::InverseKinematicsConfig::cspace_target_weight)
      .def_readwrite("self_collision_weight", &vkrobo::InverseKinematicsConfig::self_collision_weight)
      .def_readwrite("scene_collision_weight", &vkrobo::InverseKinematicsConfig::scene_collision_weight)
      .def_readwrite("optimizer_collision_activation_distance",
                     &vkrobo::InverseKinematicsConfig::optimizer_collision_activation_distance)
      .def_readwrite("collision_activation_distance",
                     &vkrobo::InverseKinematicsConfig::collision_activation_distance)
      .def_readwrite("check_self_collision", &vkrobo::InverseKinematicsConfig::check_self_collision)
      .def_readwrite("position_rank_weight", &vkrobo::InverseKinematicsConfig::position_rank_weight)
      .def_readwrite("orientation_rank_weight", &vkrobo::InverseKinematicsConfig::orientation_rank_weight)
      .def_readwrite("cspace_rank_weight", &vkrobo::InverseKinematicsConfig::cspace_rank_weight);

  py::class_<PyInverseKinematics, std::shared_ptr<PyInverseKinematics>>(m, "InverseKinematics")
      .def(py::init([](std::shared_ptr<PyBackend> backend,
                       const vkrobo::InverseKinematicsConfig& cfg,
                       std::shared_ptr<vkrobo::SceneRuntime> scene) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyInverseKinematics>();
        h->backend = std::move(backend);
        h->scene = std::move(scene);
        h->solver = std::make_unique<vkrobo::InverseKinematics>(*h->backend->artifact, *h->backend->backend, cfg);
        return h;
      }), py::arg("backend"), py::arg("config") = vkrobo::InverseKinematicsConfig{}, py::arg("scene") = nullptr)
      .def("solve", [](PyInverseKinematics& h,
                       const ArrayF32& goal_positions,
                       const ArrayF32& goal_quaternions_wxyz,
                       std::int32_t batch_size,
                       std::int32_t num_goalset,
                       std::int32_t num_solutions,
                       const py::object& current_positions_obj,
                       const py::object& seed_positions_obj,
                       std::shared_ptr<vkrobo::SceneRuntime> scene_override,
                       bool track_orientation,
                       std::int32_t seed_offset) {
        vkrobo::IkSolveRequest req;
        req.goal_positions = to_f32_vec(goal_positions);
        req.goal_quaternions_wxyz = to_f32_vec(goal_quaternions_wxyz);
        req.batch_size = batch_size;
        req.num_goalset = num_goalset;
        req.num_solutions = num_solutions;
        req.track_orientation = track_orientation;
        req.seed_offset = seed_offset;
        if (!current_positions_obj.is_none()) {
          req.current_positions = to_f32_vec(current_positions_obj.cast<ArrayF32>());
        }
        if (!seed_positions_obj.is_none()) {
          req.seed_positions = to_f32_vec(seed_positions_obj.cast<ArrayF32>());
        }
        const vkrobo::SceneRuntime* active_scene = scene_override ? scene_override.get() : h.scene.get();
        vkrobo::IkSolveResult res;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.solver->solve(req, active_scene, res, err);
        }
        if (!ok) throw std::runtime_error("InverseKinematics::solve failed: " + err);
        const auto B = static_cast<py::ssize_t>(batch_size);
        const auto S = static_cast<py::ssize_t>(num_solutions);
        const auto D = static_cast<py::ssize_t>(h.backend->artifact->num_dof);
        const auto T = static_cast<py::ssize_t>(h.backend->artifact->num_tool_frames);
        py::dict out;
        out["solutions"] = vec_to_np(res.solutions, {B, S, D});
        out["success"] = u8_to_np_bool(res.success, {B, S});
        out["position_errors"] = vec_to_np(res.position_errors, {B, S});
        out["orientation_errors"] = vec_to_np(res.orientation_errors, {B, S});
        out["collision_costs"] = vec_to_np(res.collision_costs, {B, S});
        out["goalset_indices"] = vec_to_np(res.goalset_indices, {B, S, T});
        return out;
      }, py::arg("goal_positions"), py::arg("goal_quaternions_wxyz"),
         py::arg("batch_size") = 1, py::arg("num_goalset") = 1, py::arg("num_solutions") = 1,
         py::arg("current_positions") = py::none(), py::arg("seed_positions") = py::none(),
         py::arg("scene") = nullptr, py::arg("track_orientation") = true, py::arg("seed_offset") = 0);

  // --- TrajectoryOptimization ---
  py::class_<vkrobo::TrajectoryOptimizationConfig>(m, "TrajectoryOptimizationConfig")
      .def(py::init<>())
      .def_readwrite("num_seeds", &vkrobo::TrajectoryOptimizationConfig::num_seeds)
      .def_readwrite("num_knots", &vkrobo::TrajectoryOptimizationConfig::num_knots)
      .def_readwrite("finetune_attempts", &vkrobo::TrajectoryOptimizationConfig::finetune_attempts)
      .def_readwrite("minimum_dt", &vkrobo::TrajectoryOptimizationConfig::minimum_dt)
      .def_readwrite("maximum_dt", &vkrobo::TrajectoryOptimizationConfig::maximum_dt)
      .def_readwrite("interpolation_dt", &vkrobo::TrajectoryOptimizationConfig::interpolation_dt)
      .def_readwrite("position_tolerance", &vkrobo::TrajectoryOptimizationConfig::position_tolerance)
      .def_readwrite("orientation_tolerance", &vkrobo::TrajectoryOptimizationConfig::orientation_tolerance)
      .def_readwrite("collision_activation_distance",
                     &vkrobo::TrajectoryOptimizationConfig::collision_activation_distance)
      .def_readwrite("enable_timeopt", &vkrobo::TrajectoryOptimizationConfig::enable_timeopt)
      .def_readwrite("timeopt_max_iterations", &vkrobo::TrajectoryOptimizationConfig::timeopt_max_iterations);

  py::class_<vkrobo::RrtConfig>(m, "RrtConfig")
      .def(py::init<>())
      .def_readwrite("max_iterations", &vkrobo::RrtConfig::max_iterations)
      .def_readwrite("max_nodes_per_tree", &vkrobo::RrtConfig::max_nodes_per_tree)
      .def_readwrite("max_path_nodes", &vkrobo::RrtConfig::max_path_nodes)
      .def_readwrite("cspace_resolution", &vkrobo::RrtConfig::cspace_resolution)
      .def_readwrite("max_extension_distance", &vkrobo::RrtConfig::max_extension_distance)
      .def_readwrite("collision_activation_distance", &vkrobo::RrtConfig::collision_activation_distance);

  py::class_<vkrobo::MotionPlanningConfig>(m, "MotionPlanningConfig")
      .def(py::init<>())
      .def_readwrite("trajectory_optimization", &vkrobo::MotionPlanningConfig::trajectory_optimization)
      .def_readwrite("rrt", &vkrobo::MotionPlanningConfig::rrt)
      .def_readwrite("attempt_direct_trajectory_optimization",
                     &vkrobo::MotionPlanningConfig::attempt_direct_trajectory_optimization)
      .def_readwrite("inverse_kinematics", &vkrobo::MotionPlanningConfig::inverse_kinematics)
      .def_readwrite("max_waypoints", &vkrobo::MotionPlanningConfig::max_waypoints);

  py::class_<PyTrajectoryOptimizer, std::shared_ptr<PyTrajectoryOptimizer>>(m, "TrajectoryOptimizer")
      .def(py::init([](std::shared_ptr<PyBackend> backend,
                       const vkrobo::TrajectoryOptimizationConfig& cfg,
                       std::shared_ptr<vkrobo::SceneRuntime> scene) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyTrajectoryOptimizer>();
        h->backend = std::move(backend);
        h->scene = std::move(scene);
        h->solver = std::make_unique<vkrobo::TrajectoryOptimizer>(
            *h->backend->artifact, *h->backend->backend, cfg, h->scene.get());
        return h;
      }), py::arg("backend"), py::arg("config") = vkrobo::TrajectoryOptimizationConfig{}, py::arg("scene") = nullptr)
      .def("info", [](const PyTrajectoryOptimizer& h) {
        const auto info = h.solver->info();
        py::dict d;
        d["num_dof"] = info.num_dof;
        d["num_knots"] = info.num_knots;
        d["trajectory_steps"] = info.trajectory_steps;
        d["native_horizon"] = info.native_horizon();
        return d;
      })
      .def("solve_cspace", [](PyTrajectoryOptimizer& h,
                              const ArrayF32& start_pos,
                              const ArrayF32& goal_pos,
                              std::int32_t finetune_attempts) {
        const auto info = h.solver->info();
        const int D = info.num_dof;
        const int K = info.num_knots;
        const int H = info.trajectory_steps;
        auto s_vec = to_f32_vec(start_pos);
        auto g_vec = to_f32_vec(goal_pos);
        if (static_cast<int>(s_vec.size()) != D || static_cast<int>(g_vec.size()) != D) {
          throw std::invalid_argument("start_pos and goal_pos must have size num_dof");
        }
        std::vector<float> knots(K * D), pos(H * D), vel(H * D), acc(H * D), jrk(H * D);
        std::uint8_t success = 0;
        float cost = 0.0f, coll = 0.0f, dt = 0.0f;
        std::int32_t selected = 0;
        vkrobo::TrajectoryOptimizationRequest req;
        req.start_position = s_vec.data();
        req.goal_position = g_vec.data();
        req.optimized_knots = knots.data();
        req.trajectory_position = pos.data();
        req.trajectory_velocity = vel.data();
        req.trajectory_acceleration = acc.data();
        req.trajectory_jerk = jrk.data();
        req.success = &success;
        req.cost = &cost;
        req.collision_cost = &coll;
        req.trajectory_dt = &dt;
        req.selected_seed = &selected;
        req.finetune_attempts = finetune_attempts;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.solver->optimize(req, err);
        }
        if (!ok) throw std::runtime_error("TrajectoryOptimizer::optimize failed: " + err);
        py::dict out;
        out["success"] = (success != 0u);
        out["cost"] = cost;
        out["collision_cost"] = coll;
        out["trajectory_dt"] = dt;
        out["selected_seed"] = selected;
        out["optimized_knots"] = vec_to_np(knots, {K, D});
        out["position"] = vec_to_np(pos, {H, D});
        out["velocity"] = vec_to_np(vel, {H, D});
        out["acceleration"] = vec_to_np(acc, {H, D});
        out["jerk"] = vec_to_np(jrk, {H, D});
        return out;
      }, py::arg("start_position"), py::arg("goal_position"), py::arg("finetune_attempts") = -1);

  // --- TrajectoryTimeOpt ---
  py::class_<vkrobo::TrajectoryTimeOptConfig>(m, "TrajectoryTimeOptConfig")
      .def(py::init<>())
      .def_readwrite("num_seeds", &vkrobo::TrajectoryTimeOptConfig::num_seeds)
      .def_readwrite("num_knots", &vkrobo::TrajectoryTimeOptConfig::num_knots)
      .def_readwrite("num_intervals", &vkrobo::TrajectoryTimeOptConfig::num_intervals)
      .def_readwrite("max_iterations", &vkrobo::TrajectoryTimeOptConfig::max_iterations)
      .def_readwrite("sample_count", &vkrobo::TrajectoryTimeOptConfig::sample_count)
      .def_readwrite("limit_scale", &vkrobo::TrajectoryTimeOptConfig::limit_scale)
      .def_readwrite("jerk_limit_scale", &vkrobo::TrajectoryTimeOptConfig::jerk_limit_scale)
      .def_readwrite("reference_timing", &vkrobo::TrajectoryTimeOptConfig::reference_timing);

  py::class_<PyTrajectoryTimeOpt, std::shared_ptr<PyTrajectoryTimeOpt>>(m, "TrajectoryTimeOpt")
      .def(py::init([](std::shared_ptr<PyBackend> backend, const vkrobo::TrajectoryTimeOptConfig& cfg) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyTrajectoryTimeOpt>();
        h->backend = std::move(backend);
        h->solver = std::make_unique<vkrobo::TrajectoryTimeOpt>(*h->backend->artifact, *h->backend->backend, cfg);
        return h;
      }), py::arg("backend"), py::arg("config") = vkrobo::TrajectoryTimeOptConfig{})
      .def("solve", [](PyTrajectoryTimeOpt& h,
                       const ArrayF32& knots,
                       const ArrayF32& start_pos,
                       const ArrayF32& goal_pos,
                       const py::object& knot_dt_obj) {
        const auto cfg = h.solver->config();
        const int B = cfg.num_seeds;
        const int K = cfg.num_knots;
        const int D = h.backend->artifact->num_dof;
        const int N = cfg.num_intervals + 1;
        auto kv = to_f32_vec(knots);
        auto sv = to_f32_vec(start_pos);
        auto gv = to_f32_vec(goal_pos);
        std::vector<float> dtv;
        if (!knot_dt_obj.is_none()) {
          dtv = to_f32_vec(knot_dt_obj.cast<ArrayF32>());
          if (static_cast<int>(dtv.size()) != B) {
            throw std::invalid_argument("TrajectoryTimeOpt::solve knot_dt size must equal num_seeds");
          }
        }
        if (static_cast<std::int64_t>(kv.size()) != static_cast<std::int64_t>(B) * K * D ||
            static_cast<std::int64_t>(sv.size()) != static_cast<std::int64_t>(B) * D ||
            static_cast<std::int64_t>(gv.size()) != static_cast<std::int64_t>(B) * D) {
          throw std::invalid_argument("TrajectoryTimeOpt::solve input shape mismatch");
        }
        vkrobo::TrajectoryTimeOptRequest req;
        req.knots = kv.data();
        req.start_position = sv.data();
        req.goal_position = gv.data();
        req.knot_dt = dtv.empty() ? nullptr : dtv.data();
        vkrobo::TrajectoryTimeOptResult res{};
        {
          py::gil_scoped_release release;
          res = h.solver->timeopt(req);
        }
        if (!res.duration) throw std::runtime_error("TrajectoryTimeOpt::timeopt returned empty result");
        py::dict out;
        out["duration"] = vec_to_np(std::vector<float>(res.duration, res.duration + B), {B});
        out["uniform_duration"] = vec_to_np(std::vector<float>(res.uniform_duration, res.uniform_duration + B), {B});
        out["success"] = u8_to_np_bool(std::vector<std::uint8_t>(res.success, res.success + B), {B});
        out["status"] = vec_to_np(std::vector<std::int32_t>(res.status, res.status + B), {B});
        out["time"] = vec_to_np(std::vector<float>(res.time, res.time + B * N), {B, N});
        out["position"] = vec_to_np(std::vector<float>(res.position, res.position + B * N * D), {B, N, D});
        out["velocity"] = vec_to_np(std::vector<float>(res.velocity, res.velocity + B * N * D), {B, N, D});
        out["acceleration"] = vec_to_np(std::vector<float>(res.acceleration, res.acceleration + B * N * D), {B, N, D});
        out["jerk"] = vec_to_np(std::vector<float>(res.jerk, res.jerk + B * N * D), {B, N, D});
        out["torque"] = vec_to_np(std::vector<float>(res.torque, res.torque + B * N * D), {B, N, D});
        return out;
      }, py::arg("knots"), py::arg("start_position"), py::arg("goal_position"), py::arg("knot_dt") = py::none());

  // --- MotionPlanner ---
  py::enum_<vkrobo::CartesianAxis>(m, "CartesianAxis")
      .value("X", vkrobo::CartesianAxis::kX)
      .value("Y", vkrobo::CartesianAxis::kY)
      .value("Z", vkrobo::CartesianAxis::kZ);

  py::class_<PyMotionPlanner, std::shared_ptr<PyMotionPlanner>>(m, "MotionPlanner")
      .def(py::init([](std::shared_ptr<PyBackend> backend,
                       const vkrobo::MotionPlanningConfig& cfg,
                       std::shared_ptr<vkrobo::SceneRuntime> scene) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyMotionPlanner>();
        h->backend = std::move(backend);
        h->scene = std::move(scene);
        h->planner = std::make_unique<vkrobo::MotionPlanner>(
            *h->backend->artifact, *h->backend->backend, cfg, h->scene.get());
        return h;
      }), py::arg("backend"), py::arg("config") = vkrobo::MotionPlanningConfig{}, py::arg("scene") = nullptr)
      .def("info", [](const PyMotionPlanner& h) {
        const auto info = h.planner->info();
        py::dict d;
        d["num_dof"] = info.num_dof;
        d["num_knots"] = info.num_knots;
        d["trajectory_steps"] = info.trajectory_steps;
        d["max_rrt_path_nodes"] = info.max_rrt_path_nodes;
        d["native_horizon"] = info.native_horizon();
        return d;
      })
      .def_property_readonly("last_rrt_time", [](const PyMotionPlanner& h) { return h.planner->last_rrt_time(); })
      .def_property_readonly("last_ik_time", [](const PyMotionPlanner& h) { return h.planner->last_ik_time(); })
      .def_property_readonly("last_rrt_calls", [](const PyMotionPlanner& h) { return h.planner->last_rrt_calls(); })
      .def("set_link_collision_mask", [](PyMotionPlanner& h, const std::string& link, std::uint32_t mask) {
        h.planner->set_link_collision_mask(link, mask);
      })
      .def("set_collision_mask", [](PyMotionPlanner& h, std::uint32_t mask) {
        h.planner->set_collision_mask(mask);
      })
      .def("plan_cspace", [](PyMotionPlanner& h,
                             const ArrayF32& start_pos,
                             const ArrayF32& goal_pos,
                             bool attempt_direct,
                             bool allow_rrt,
                             std::int32_t finetune_attempts) {
        const auto info = h.planner->info();
        const int D = info.num_dof;
        const int K = info.num_knots;
        const int H = info.trajectory_steps;
        auto sv = to_f32_vec(start_pos);
        auto gv = to_f32_vec(goal_pos);
        if (static_cast<int>(sv.size()) != D || static_cast<int>(gv.size()) != D) {
          throw std::invalid_argument("start/goal size must equal num_dof");
        }
        std::vector<float> knots(K * D), pos(H * D), vel(H * D), acc(H * D), jrk(H * D);
        std::uint8_t success = 0, used_rrt = 0;
        float cost = 0.0f, coll = 0.0f, dt = 0.0f;
        std::int32_t rrt_iters = 0, selected = 0;
        vkrobo::MotionPlanningRequest req;
        req.start_position = sv.data();
        req.goal_position = gv.data();
        req.optimized_knots = knots.data();
        req.trajectory_position = pos.data();
        req.trajectory_velocity = vel.data();
        req.trajectory_acceleration = acc.data();
        req.trajectory_jerk = jrk.data();
        req.success = &success;
        req.cost = &cost;
        req.collision_cost = &coll;
        req.trajectory_dt = &dt;
        req.used_rrt = &used_rrt;
        req.rrt_iterations = &rrt_iters;
        req.selected_seed = &selected;
        req.attempt_direct_trajectory_optimization = attempt_direct;
        req.allow_rrt = allow_rrt;
        req.finetune_attempts = finetune_attempts;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.planner->plan(req, err);
        }
        if (!ok) throw std::runtime_error("MotionPlanner::plan failed: " + err);
        py::dict out;
        out["success"] = (success != 0u);
        out["used_rrt"] = (used_rrt != 0u);
        out["rrt_iterations"] = rrt_iters;
        out["cost"] = cost;
        out["collision_cost"] = coll;
        out["trajectory_dt"] = dt;
        out["selected_seed"] = selected;
        out["optimized_knots"] = vec_to_np(knots, {K, D});
        out["position"] = vec_to_np(pos, {H, D});
        out["velocity"] = vec_to_np(vel, {H, D});
        out["acceleration"] = vec_to_np(acc, {H, D});
        out["jerk"] = vec_to_np(jrk, {H, D});
        return out;
      }, py::arg("start_position"), py::arg("goal_position"),
         py::arg("attempt_direct") = true, py::arg("allow_rrt") = true, py::arg("finetune_attempts") = -1)
      .def("plan_pose", [](PyMotionPlanner& h,
                           const ArrayF32& goal_positions,
                           const ArrayF32& goal_quaternions_wxyz,
                           const ArrayF32& current_position,
                           std::int32_t max_attempts,
                           std::int32_t enable_graph_attempt,
                           std::int32_t finetune_attempts,
                           std::int32_t outer_iterations) {
        const auto info = h.planner->info();
        const int D = info.num_dof;
        const int K = info.num_knots;
        const int H = info.trajectory_steps;
        const int T = h.backend->artifact->num_tool_frames;
        auto gp = to_f32_vec(goal_positions);
        auto gq = to_f32_vec(goal_quaternions_wxyz);
        auto cp = to_f32_vec(current_position);
        if (static_cast<int>(gp.size()) != T * 3 || static_cast<int>(gq.size()) != T * 4 ||
            static_cast<int>(cp.size()) != D) {
          throw std::invalid_argument("plan_pose input shape mismatch");
        }
        std::vector<float> knots(K * D), pos(H * D), vel(H * D), acc(H * D), jrk(H * D), sel_goal(D);
        std::uint8_t success = 0, used_rrt = 0;
        float cost = 0.0f, coll = 0.0f, dt = 0.0f, pos_err = 0.0f, ori_err = 0.0f;
        std::int32_t rrt_iters = 0, sel_seed = 0, attempts = 0;
        vkrobo::PoseMotionPlanningRequest req;
        req.goal_positions = gp.data();
        req.goal_quaternions = gq.data();
        req.current_position = cp.data();
        req.optimized_knots = knots.data();
        req.trajectory_position = pos.data();
        req.trajectory_velocity = vel.data();
        req.trajectory_acceleration = acc.data();
        req.trajectory_jerk = jrk.data();
        req.success = &success;
        req.cost = &cost;
        req.collision_cost = &coll;
        req.trajectory_dt = &dt;
        req.used_rrt = &used_rrt;
        req.rrt_iterations = &rrt_iters;
        req.selected_goal_position = sel_goal.data();
        req.position_error = &pos_err;
        req.orientation_error = &ori_err;
        req.selected_seed = &sel_seed;
        req.planning_attempts = &attempts;
        req.max_attempts = max_attempts;
        req.enable_graph_attempt = enable_graph_attempt;
        req.finetune_attempts = finetune_attempts;
        req.outer_iterations = outer_iterations;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.planner->plan_pose(req, err);
        }
        if (!ok) throw std::runtime_error("MotionPlanner::plan_pose failed: " + err);
        py::dict out;
        out["success"] = (success != 0u);
        out["used_rrt"] = (used_rrt != 0u);
        out["rrt_iterations"] = rrt_iters;
        out["cost"] = cost;
        out["collision_cost"] = coll;
        out["trajectory_dt"] = dt;
        out["position_error"] = pos_err;
        out["orientation_error"] = ori_err;
        out["planning_attempts"] = attempts;
        out["selected_goal_position"] = vec_to_np(sel_goal, {D});
        out["optimized_knots"] = vec_to_np(knots, {K, D});
        out["position"] = vec_to_np(pos, {H, D});
        out["velocity"] = vec_to_np(vel, {H, D});
        out["acceleration"] = vec_to_np(acc, {H, D});
        out["jerk"] = vec_to_np(jrk, {H, D});
        return out;
      }, py::arg("goal_positions"), py::arg("goal_quaternions_wxyz"), py::arg("current_position"),
         py::arg("max_attempts") = 20, py::arg("enable_graph_attempt") = 1,
         py::arg("finetune_attempts") = 1, py::arg("outer_iterations") = 1)
      .def("plan_pose_waypoints", [](PyMotionPlanner& h,
                                     const ArrayF32& waypoint_positions,
                                     const ArrayF32& waypoint_quaternions_wxyz,
                                     std::int32_t waypoint_count,
                                     const ArrayF32& current_position,
                                     float path_pos_tol,
                                     float path_ori_tol,
                                     float final_pos_tol,
                                     float final_ori_tol,
                                     bool track_orientation,
                                     std::int32_t max_attempts,
                                     std::int32_t outer_iterations) {
        const auto info = h.planner->info();
        const int D = info.num_dof;
        const int K = info.num_knots;
        const int H = info.trajectory_steps;
        const int T = h.backend->artifact->num_tool_frames;
        auto wp = to_f32_vec(waypoint_positions);
        auto wq = to_f32_vec(waypoint_quaternions_wxyz);
        auto cp = to_f32_vec(current_position);
        if (waypoint_count <= 0 || T <= 0 || D <= 0 ||
            static_cast<std::int64_t>(wp.size()) != static_cast<std::int64_t>(waypoint_count) * T * 3 ||
            static_cast<std::int64_t>(wq.size()) != static_cast<std::int64_t>(waypoint_count) * T * 4 ||
            static_cast<std::int64_t>(cp.size()) != static_cast<std::int64_t>(D)) {
          throw std::invalid_argument("plan_pose_waypoints input shape mismatch");
        }
        std::vector<float> knots(K * D), pos(H * D), vel(H * D), acc(H * D), jrk(H * D), sel_goal(D);
        std::uint8_t success = 0, used_rrt = 0;
        float cost = 0.0f, coll = 0.0f, dt = 0.0f, pos_err = 0.0f, ori_err = 0.0f;
        std::int32_t rrt_iters = 0, sel_seed = 0, attempts = 0;
        vkrobo::WaypointMotionPlanningRequest req;
        req.positions = wp.data();
        req.quaternions = wq.data();
        req.num_waypoints = waypoint_count;
        req.motion.current_position = cp.data();
        req.motion.optimized_knots = knots.data();
        req.motion.trajectory_position = pos.data();
        req.motion.trajectory_velocity = vel.data();
        req.motion.trajectory_acceleration = acc.data();
        req.motion.trajectory_jerk = jrk.data();
        req.motion.success = &success;
        req.motion.cost = &cost;
        req.motion.collision_cost = &coll;
        req.motion.trajectory_dt = &dt;
        req.motion.used_rrt = &used_rrt;
        req.motion.rrt_iterations = &rrt_iters;
        req.motion.selected_goal_position = sel_goal.data();
        req.motion.position_error = &pos_err;
        req.motion.orientation_error = &ori_err;
        req.motion.selected_seed = &sel_seed;
        req.motion.planning_attempts = &attempts;
        req.motion.max_attempts = max_attempts;
        req.path_position_tolerance = path_pos_tol;
        req.path_orientation_tolerance = path_ori_tol;
        req.final_position_tolerance = final_pos_tol;
        req.final_orientation_tolerance = final_ori_tol;
        req.track_orientation = track_orientation;
        req.outer_iterations = outer_iterations;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.planner->plan_pose_waypoints(req, err);
        }
        if (!ok) throw std::runtime_error("MotionPlanner::plan_pose_waypoints failed: " + err);
        py::dict out;
        out["success"] = (success != 0u);
        out["cost"] = cost;
        out["collision_cost"] = coll;
        out["trajectory_dt"] = dt;
        out["position_error"] = pos_err;
        out["orientation_error"] = ori_err;
        out["position"] = vec_to_np(pos, {H, D});
        out["velocity"] = vec_to_np(vel, {H, D});
        out["acceleration"] = vec_to_np(acc, {H, D});
        out["jerk"] = vec_to_np(jrk, {H, D});
        return out;
      }, py::arg("waypoint_positions"), py::arg("waypoint_quaternions_wxyz"), py::arg("waypoint_count"),
         py::arg("current_position"), py::arg("path_position_tolerance") = 0.02f,
         py::arg("path_orientation_tolerance") = 0.174533f, py::arg("final_position_tolerance") = 0.005f,
         py::arg("final_orientation_tolerance") = 0.05f, py::arg("track_orientation") = true,
         py::arg("max_attempts") = 20, py::arg("outer_iterations") = 4)
      .def("plan_grasp", [](PyMotionPlanner& h,
                            const ArrayF32& grasp_positions,
                            const ArrayF32& grasp_quaternions_wxyz,
                            std::int32_t num_grasps,
                            const ArrayF32& current_position,
                            vkrobo::CartesianAxis approach_axis,
                            float approach_offset,
                            bool approach_in_tool,
                            vkrobo::CartesianAxis lift_axis,
                            float lift_offset,
                            bool lift_in_tool,
                            bool plan_approach_to_grasp,
                            bool plan_grasp_to_lift,
                            bool double_pass) {
        const auto info = h.planner->info();
        const int D = info.num_dof;
        const int K = info.num_knots;
        const int H = info.trajectory_steps;
        const int T = h.backend->artifact->num_tool_frames;
        auto gp = to_f32_vec(grasp_positions);
        auto gq = to_f32_vec(grasp_quaternions_wxyz);
        auto cp = to_f32_vec(current_position);
        if (num_grasps <= 0 || T <= 0 || D <= 0 ||
            static_cast<std::int64_t>(gp.size()) != static_cast<std::int64_t>(T) * num_grasps * 3 ||
            static_cast<std::int64_t>(gq.size()) != static_cast<std::int64_t>(T) * num_grasps * 4 ||
            static_cast<std::int64_t>(cp.size()) != static_cast<std::int64_t>(D)) {
          throw std::invalid_argument("plan_grasp input shape mismatch");
        }
        auto alloc_phase = [&]() {
          struct Buf {
            std::vector<float> knots, pos, vel, acc, jrk;
            std::uint8_t ok = 0, used_rrt = 0;
            float cost = 0, coll = 0, dt = 0;
            std::int32_t rrt_iters = 0, sel_seed = 0, attempts = 0;
          };
          Buf b;
          b.knots.resize(K * D);
          b.pos.resize(H * D);
          b.vel.resize(H * D);
          b.acc.resize(H * D);
          b.jrk.resize(H * D);
          return b;
        };
        auto app = alloc_phase();
        auto grp = alloc_phase();
        auto lft = alloc_phase();
        std::uint8_t success = 0, gs_success = 0;
        std::int32_t gs_idx = 0;
        vkrobo::GraspPlanningRequest req;
        req.grasp_positions = gp.data();
        req.grasp_quaternions = gq.data();
        req.current_position = cp.data();
        req.num_grasps = num_grasps;
        req.success = &success;
        req.goalset_success = &gs_success;
        req.goalset_index = &gs_idx;
        req.grasp_approach_axis = approach_axis;
        req.grasp_approach_offset = approach_offset;
        req.grasp_approach_in_tool_frame = approach_in_tool;
        req.grasp_lift_axis = lift_axis;
        req.grasp_lift_offset = lift_offset;
        req.grasp_lift_in_tool_frame = lift_in_tool;
        req.plan_approach_to_grasp = plan_approach_to_grasp;
        req.plan_grasp_to_lift = plan_grasp_to_lift;
        req.use_double_pass_trajopt_for_constrained_phases = double_pass;
        auto wire = [](auto& b, vkrobo::GraspPhaseOutput& p) {
          p.optimized_knots = b.knots.data();
          p.trajectory_position = b.pos.data();
          p.trajectory_velocity = b.vel.data();
          p.trajectory_acceleration = b.acc.data();
          p.trajectory_jerk = b.jrk.data();
          p.success = &b.ok;
          p.cost = &b.cost;
          p.collision_cost = &b.coll;
          p.trajectory_dt = &b.dt;
          p.used_rrt = &b.used_rrt;
          p.rrt_iterations = &b.rrt_iters;
          p.selected_seed = &b.sel_seed;
          p.planning_attempts = &b.attempts;
        };
        wire(app, req.approach);
        wire(grp, req.grasp);
        wire(lft, req.lift);
        std::string err;
        vkrobo::GraspPlanningStatus status{};
        {
          py::gil_scoped_release release;
          status = h.planner->plan_grasp(req, err);
        }
        auto pack = [&](const auto& b) {
          py::dict d;
          d["success"] = (b.ok != 0u);
          d["dt"] = b.dt;
          d["steps"] = H;
          d["position"] = vec_to_np(b.pos, {H, D});
          d["velocity"] = vec_to_np(b.vel, {H, D});
          d["acceleration"] = vec_to_np(b.acc, {H, D});
          return d;
        };
        py::dict out;
        out["success"] = (success != 0u);
        out["goalset_index"] = gs_idx;
        out["status"] = static_cast<int>(status);
        out["error"] = err;
        out["approach"] = pack(app);
        out["grasp"] = pack(grp);
        out["lift"] = pack(lft);
        return out;
      }, py::arg("grasp_positions"), py::arg("grasp_quaternions_wxyz"), py::arg("num_grasps"),
         py::arg("current_position"), py::arg("approach_axis") = vkrobo::CartesianAxis::kZ,
         py::arg("approach_offset") = -0.15f, py::arg("approach_in_tool") = true,
         py::arg("lift_axis") = vkrobo::CartesianAxis::kZ, py::arg("lift_offset") = -0.15f,
         py::arg("lift_in_tool") = true, py::arg("plan_approach_to_grasp") = true,
         py::arg("plan_grasp_to_lift") = true, py::arg("double_pass") = false);

  // --- MpcController ---
  py::class_<vkrobo::MpcConfig>(m, "MpcConfig")
      .def(py::init<>())
      .def_readwrite("iterations", &vkrobo::MpcConfig::iterations)
      .def_readwrite("line_search_backtracking", &vkrobo::MpcConfig::line_search_backtracking)
      .def_readwrite("trajectory_dt", &vkrobo::MpcConfig::trajectory_dt)
      .def_readwrite("collision_activation_distance", &vkrobo::MpcConfig::collision_activation_distance)
      .def_readwrite("tool_pose_weight", &vkrobo::MpcConfig::tool_pose_weight);

  py::class_<vkrobo::MpcCartesianConfig>(m, "MpcCartesianConfig")
      .def(py::init<>())
      .def_readwrite("direction", &vkrobo::MpcCartesianConfig::direction)
      .def_readwrite("direction_in_goal_frame", &vkrobo::MpcCartesianConfig::direction_in_goal_frame)
      .def_readwrite("along_direction_weight", &vkrobo::MpcCartesianConfig::along_direction_weight)
      .def_readwrite("constrain_path", &vkrobo::MpcCartesianConfig::constrain_path);

  py::class_<PyMpcController, std::shared_ptr<PyMpcController>>(m, "MpcController")
      .def(py::init([](std::shared_ptr<PyMotionPlanner> planner, const vkrobo::MpcConfig& cfg) {
        if (!planner) throw std::invalid_argument("planner is null");
        auto h = std::make_shared<PyMpcController>();
        h->planner = std::move(planner);
        h->controller = std::make_unique<vkrobo::MpcController>(*h->planner->planner, cfg);
        return h;
      }), py::arg("planner"), py::arg("config") = vkrobo::MpcConfig{})
      .def("info", [](const PyMpcController& h) {
        const auto info = h.controller->info();
        py::dict d;
        d["num_dof"] = info.num_dof;
        d["num_knots"] = info.num_knots;
        d["trajectory_steps"] = info.trajectory_steps;
        return d;
      })
      .def("reset", [](PyMpcController& h, const ArrayF32& goal, const ArrayF32& seed_knots) {
        const auto info = h.controller->info();
        auto g = to_f32_vec(goal);
        auto sk = to_f32_vec(seed_knots);
        if (static_cast<std::int64_t>(g.size()) != static_cast<std::int64_t>(info.num_dof) ||
            static_cast<std::int64_t>(sk.size()) != static_cast<std::int64_t>(info.num_knots) * info.num_dof) {
          throw std::invalid_argument("MpcController::reset input shape mismatch");
        }
        h.controller->reset(g.data(), sk.data());
      })
      .def("reset_cartesian", [](PyMpcController& h, const ArrayF32& pos, const ArrayF32& quat,
                                 const ArrayF32& seed_knots, const vkrobo::MpcCartesianConfig& cfg) {
        const auto info = h.controller->info();
        const int T = h.planner->backend->artifact->num_tool_frames;
        auto p = to_f32_vec(pos);
        auto q = to_f32_vec(quat);
        auto sk = to_f32_vec(seed_knots);
        if (static_cast<std::int64_t>(p.size()) != static_cast<std::int64_t>(T) * 3 ||
            static_cast<std::int64_t>(q.size()) != static_cast<std::int64_t>(T) * 4 ||
            static_cast<std::int64_t>(sk.size()) != static_cast<std::int64_t>(info.num_knots) * info.num_dof) {
          throw std::invalid_argument("MpcController::reset_cartesian input shape mismatch");
        }
        h.controller->reset_cartesian(p.data(), q.data(), sk.data(), cfg);
      }, py::arg("positions"), py::arg("quaternions_wxyz"), py::arg("seed_knots"),
         py::arg("config") = vkrobo::MpcCartesianConfig{})
      .def("update_cartesian_target", [](PyMpcController& h, const ArrayF32& pos, const ArrayF32& quat) {
        const int T = h.planner->backend->artifact->num_tool_frames;
        auto p = to_f32_vec(pos);
        auto q = to_f32_vec(quat);
        if (static_cast<std::int64_t>(p.size()) != static_cast<std::int64_t>(T) * 3 ||
            static_cast<std::int64_t>(q.size()) != static_cast<std::int64_t>(T) * 4) {
          throw std::invalid_argument("MpcController::update_cartesian_target input shape mismatch");
        }
        h.controller->update_cartesian_target(p.data(), q.data());
      })
      .def("step", [](PyMpcController& h, const ArrayF32& pos, const ArrayF32& vel,
                      const ArrayF32& acc, const ArrayF32& jrk, int executed_knots) {
        const auto info = h.controller->info();
        const int D = info.num_dof;
        auto pv = to_f32_vec(pos);
        auto vv = to_f32_vec(vel);
        auto av = to_f32_vec(acc);
        auto jv = to_f32_vec(jrk);
        if (static_cast<int>(pv.size()) != D || static_cast<int>(vv.size()) != D ||
            static_cast<int>(av.size()) != D || static_cast<int>(jv.size()) != D) {
          throw std::invalid_argument("MpcController::step requires pos/vel/acc/jerk of size num_dof");
        }
        vkrobo::MpcResult res{};
        {
          py::gil_scoped_release release;
          res = h.controller->step(pv.data(), vv.data(), av.data(), jv.data(), executed_knots);
        }
        const int H = info.trajectory_steps;
        py::dict out;
        out["feasible"] = res.feasible;
        out["cost"] = res.cost;
        out["collision_cost"] = res.collision_cost;
        out["trajectory_dt"] = res.trajectory_dt;
        out["selected_candidate"] = res.selected_candidate;
        if (res.position) {
          out["position"] = vec_to_np(std::vector<float>(res.position, res.position + H * D), {H, D});
          out["velocity"] = vec_to_np(std::vector<float>(res.velocity, res.velocity + H * D), {H, D});
          out["acceleration"] = vec_to_np(std::vector<float>(res.acceleration, res.acceleration + H * D), {H, D});
          out["jerk"] = vec_to_np(std::vector<float>(res.jerk, res.jerk + H * D), {H, D});
        }
        return out;
      }, py::arg("position"), py::arg("velocity"), py::arg("acceleration"), py::arg("jerk"),
         py::arg("executed_knots") = 1)
      .def("accept", [](PyMpcController& h) { h.controller->accept(); });

  // --- JointTargetServo ---
  py::class_<vkrobo::JointServoLimits>(m, "JointServoLimits")
      .def(py::init<>())
      .def_readwrite("dof", &vkrobo::JointServoLimits::dof)
      .def_readwrite("position_lower", &vkrobo::JointServoLimits::position_lower)
      .def_readwrite("position_upper", &vkrobo::JointServoLimits::position_upper)
      .def_readwrite("velocity_lower", &vkrobo::JointServoLimits::velocity_lower)
      .def_readwrite("velocity_upper", &vkrobo::JointServoLimits::velocity_upper)
      .def_readwrite("acceleration_lower", &vkrobo::JointServoLimits::acceleration_lower)
      .def_readwrite("acceleration_upper", &vkrobo::JointServoLimits::acceleration_upper)
      .def_readwrite("jerk_lower", &vkrobo::JointServoLimits::jerk_lower)
      .def_readwrite("jerk_upper", &vkrobo::JointServoLimits::jerk_upper)
      .def_static("from_artifact", [](std::shared_ptr<vkrobo::RobotArtifact> a, float acc, float jrk) {
        if (!a) throw std::invalid_argument("artifact is null");
        return vkrobo::JointServoLimits::from_artifact(*a, acc, jrk);
      }, py::arg("artifact"), py::arg("default_max_acceleration") = 15.0f, py::arg("default_max_jerk") = 500.0f);

  py::class_<vkrobo::JointTargetServoConfig>(m, "JointTargetServoConfig")
      .def(py::init<>())
      .def_readwrite("servo_dt_s", &vkrobo::JointTargetServoConfig::servo_dt_s)
      .def_readwrite("kp", &vkrobo::JointTargetServoConfig::kp)
      .def_readwrite("kd", &vkrobo::JointTargetServoConfig::kd);

  py::class_<vkrobo::JointTargetServo>(m, "JointTargetServo")
      .def(py::init<const vkrobo::JointServoLimits&, const vkrobo::JointTargetServoConfig&>(),
           py::arg("limits"), py::arg("config") = vkrobo::JointTargetServoConfig{})
      .def_property_readonly("dof", &vkrobo::JointTargetServo::dof)
      .def_property_readonly("batch_size", &vkrobo::JointTargetServo::batch_size)
      .def("reset", [](vkrobo::JointTargetServo& s, const ArrayF32& pos, const py::object& vel_obj) {
        const auto buf = pos.request();
        const int D = s.dof();
        if (D <= 0 || buf.size <= 0 || (buf.size % D) != 0) {
          throw std::invalid_argument("JointTargetServo::reset position size must be positive multiple of dof");
        }
        const int B = static_cast<int>(buf.size / D);
        vkrobo::JointServoState st;
        st.batch_size = B;
        st.dof = D;
        st.position = to_f32_vec(pos);
        if (!vel_obj.is_none()) {
          st.velocity = to_f32_vec(vel_obj.cast<ArrayF32>());
          if (st.velocity.size() != st.position.size()) {
            throw std::invalid_argument("JointTargetServo::reset velocity size mismatch");
          }
          st.has_velocity = true;
        }
        s.reset(st);
      }, py::arg("position"), py::arg("velocity") = py::none())
      .def("set_target", [](vkrobo::JointTargetServo& s, const ArrayF32& pos, const py::object& vel_obj) {
        const auto buf = pos.request();
        const int D = s.dof();
        if (D <= 0 || buf.size <= 0 || (buf.size % D) != 0) {
          throw std::invalid_argument("JointTargetServo::set_target position size must be positive multiple of dof");
        }
        const int B = static_cast<int>(buf.size / D);
        vkrobo::JointServoState st;
        st.batch_size = B;
        st.dof = D;
        st.position = to_f32_vec(pos);
        if (!vel_obj.is_none()) {
          st.velocity = to_f32_vec(vel_obj.cast<ArrayF32>());
          if (st.velocity.size() != st.position.size()) {
            throw std::invalid_argument("JointTargetServo::set_target velocity size mismatch");
          }
          st.has_velocity = true;
        }
        s.set_target(st);
      }, py::arg("position"), py::arg("velocity") = py::none())
      .def("step", [](vkrobo::JointTargetServo& s, const ArrayF32& pos, const py::object& vel_obj) {
        const auto buf = pos.request();
        const int D = s.dof();
        if (D <= 0 || buf.size <= 0 || (buf.size % D) != 0) {
          throw std::invalid_argument("JointTargetServo::step position size must be positive multiple of dof");
        }
        const int B = static_cast<int>(buf.size / D);
        vkrobo::JointServoState st;
        st.batch_size = B;
        st.dof = D;
        st.position = to_f32_vec(pos);
        if (!vel_obj.is_none()) {
          st.velocity = to_f32_vec(vel_obj.cast<ArrayF32>());
          if (st.velocity.size() != st.position.size()) {
            throw std::invalid_argument("JointTargetServo::step velocity size mismatch");
          }
          st.has_velocity = true;
        }
        auto out = s.step(st);
        py::dict d;
        d["position"] = vec_to_np(out.position, {out.batch_size, out.dof});
        d["velocity"] = vec_to_np(out.velocity, {out.batch_size, out.dof});
        d["acceleration"] = vec_to_np(out.acceleration, {out.batch_size, out.dof});
        d["jerk"] = vec_to_np(out.jerk, {out.batch_size, out.dof});
        return d;
      }, py::arg("position"), py::arg("velocity") = py::none())
      .def("command_state", [](const vkrobo::JointTargetServo& s) {
        auto out = s.command_state();
        py::dict d;
        d["position"] = vec_to_np(out.position, {out.batch_size, out.dof});
        d["velocity"] = vec_to_np(out.velocity, {out.batch_size, out.dof});
        d["acceleration"] = vec_to_np(out.acceleration, {out.batch_size, out.dof});
        d["jerk"] = vec_to_np(out.jerk, {out.batch_size, out.dof});
        return d;
      });

  // --- MotionRetargeter ---
  py::class_<vkrobo::MotionRetargeterConfig>(m, "MotionRetargeterConfig")
      .def(py::init<>())
      .def_readwrite("use_mpc", &vkrobo::MotionRetargeterConfig::use_mpc)
      .def_readwrite("self_collision_check", &vkrobo::MotionRetargeterConfig::self_collision_check)
      .def_readwrite("optimization_dt", &vkrobo::MotionRetargeterConfig::optimization_dt)
      .def_readwrite("num_seeds_global", &vkrobo::MotionRetargeterConfig::num_seeds_global)
      .def_readwrite("num_seeds_local", &vkrobo::MotionRetargeterConfig::num_seeds_local)
      .def_readwrite("position_tolerance", &vkrobo::MotionRetargeterConfig::position_tolerance)
      .def_readwrite("orientation_tolerance", &vkrobo::MotionRetargeterConfig::orientation_tolerance)
      .def_readwrite("steps_per_target", &vkrobo::MotionRetargeterConfig::steps_per_target)
      .def_readwrite("track_orientation", &vkrobo::MotionRetargeterConfig::track_orientation);

  py::class_<PyMotionRetargeter, std::shared_ptr<PyMotionRetargeter>>(m, "MotionRetargeter")
      .def(py::init([](std::shared_ptr<PyBackend> backend,
                       const vkrobo::MotionRetargeterConfig& cfg,
                       std::shared_ptr<vkrobo::SceneRuntime> scene) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyMotionRetargeter>();
        h->backend = std::move(backend);
        h->scene = std::move(scene);
        h->retargeter = std::make_unique<vkrobo::MotionRetargeter>(
            *h->backend->artifact, *h->backend->backend, cfg, h->scene.get());
        return h;
      }), py::arg("backend"), py::arg("config") = vkrobo::MotionRetargeterConfig{}, py::arg("scene") = nullptr)
      .def("reset", [](PyMotionRetargeter& h) { h.retargeter->reset(); })
      .def("solve_frame", [](PyMotionRetargeter& h, const ArrayF32& pos, const ArrayF32& quat) {
        const int T = h.backend->artifact->num_tool_frames;
        const int D = h.backend->artifact->num_dof;
        if (T <= 0 || D <= 0) throw std::runtime_error("invalid artifact dimensions");
        vkrobo::RetargetFrameTarget t;
        t.positions = to_f32_vec(pos);
        t.quaternions_wxyz = to_f32_vec(quat);
        if (static_cast<int>(t.positions.size()) != T * 3 || static_cast<int>(t.quaternions_wxyz.size()) != T * 4) {
          throw std::invalid_argument("MotionRetargeter::solve_frame input shape mismatch");
        }
        vkrobo::RetargetFrameResult r;
        {
          py::gil_scoped_release release;
          r = h.retargeter->solve_frame(t);
        }
        py::dict out;
        out["feasible"] = r.feasible;
        out["joint_position"] = vec_to_np(r.joint_position, {D});
        out["joint_velocity"] = vec_to_np(r.joint_velocity, {D});
        if (!r.mpc_trajectory.empty()) {
          const int S = static_cast<int>(r.mpc_trajectory.size()) / D;
          out["mpc_trajectory"] = vec_to_np(r.mpc_trajectory, {S, D});
        }
        return out;
      })
      .def("solve_sequence", [](PyMotionRetargeter& h, const ArrayF32& pos_seq, const ArrayF32& quat_seq) {
        const auto pbuf = pos_seq.request();
        const int T = h.backend->artifact->num_tool_frames;
        if (T <= 0 || pbuf.ndim < 2 || pbuf.size <= 0 || (pbuf.size % (static_cast<py::ssize_t>(T) * 3)) != 0) {
          throw std::invalid_argument("pos_seq shape mismatch");
        }
        const auto F = static_cast<std::int64_t>(pbuf.size / (static_cast<py::ssize_t>(T) * 3));
        auto pv = to_f32_vec(pos_seq);
        auto qv = to_f32_vec(quat_seq);
        if (static_cast<std::int64_t>(qv.size()) != F * T * 4) {
          throw std::invalid_argument("quat_seq shape mismatch");
        }
        std::vector<vkrobo::RetargetFrameTarget> frames(static_cast<std::size_t>(F));
        for (std::int64_t f = 0; f < F; ++f) {
          frames[f].positions.assign(pv.begin() + f * T * 3, pv.begin() + (f + 1) * T * 3);
          frames[f].quaternions_wxyz.assign(qv.begin() + f * T * 4, qv.begin() + (f + 1) * T * 4);
        }
        vkrobo::RetargetSequenceResult r;
        {
          py::gil_scoped_release release;
          r = h.retargeter->solve_sequence(frames);
        }
        py::dict out;
        out["feasible"] = u8_to_np_bool(r.frame_feasible, {r.num_frames});
        out["joint_positions"] = vec_to_np(r.joint_positions, {r.num_frames, r.dof});
        if (!r.mpc_trajectory.empty() && r.dof > 0) {
          const int S = static_cast<int>(r.mpc_trajectory.size()) / r.dof;
          out["mpc_trajectory"] = vec_to_np(r.mpc_trajectory, {S, r.dof});
        }
        return out;
      });

  // --- JointStateFilter & TrajectoryExecutionManager ---
  py::class_<vkrobo::JointFilterCoeff>(m, "JointFilterCoeff")
      .def(py::init<>())
      .def_readwrite("position", &vkrobo::JointFilterCoeff::position)
      .def_readwrite("velocity", &vkrobo::JointFilterCoeff::velocity)
      .def_readwrite("acceleration", &vkrobo::JointFilterCoeff::acceleration)
      .def_readwrite("jerk", &vkrobo::JointFilterCoeff::jerk);

  py::class_<vkrobo::JointFilterConfig>(m, "JointFilterConfig")
      .def(py::init<>())
      .def_readwrite("coeff", &vkrobo::JointFilterConfig::coeff)
      .def_readwrite("dt", &vkrobo::JointFilterConfig::dt)
      .def_readwrite("enable", &vkrobo::JointFilterConfig::enable)
      .def_readwrite("teleport_mode", &vkrobo::JointFilterConfig::teleport_mode);

  py::class_<vkrobo::JointStateFilter>(m, "JointStateFilter")
      .def(py::init<const vkrobo::JointFilterConfig&>(), py::arg("config") = vkrobo::JointFilterConfig{})
      .def("reset", &vkrobo::JointStateFilter::reset)
      .def("filter_joint_state", [](vkrobo::JointStateFilter& f, const ArrayF32& pos,
                                    const py::object& vel_obj, const py::object& acc_obj) {
        vkrobo::FilteredJointState raw;
        raw.position = to_f32_vec(pos);
        const int D = static_cast<int>(raw.position.size());
        if (D <= 0) throw std::invalid_argument("JointStateFilter::filter_joint_state position must be non-empty");
        raw.velocity = vel_obj.is_none() ? std::vector<float>(D, 0.0f) : to_f32_vec(vel_obj.cast<ArrayF32>());
        raw.acceleration = acc_obj.is_none() ? std::vector<float>(D, 0.0f) : to_f32_vec(acc_obj.cast<ArrayF32>());
        if (static_cast<int>(raw.velocity.size()) != D || static_cast<int>(raw.acceleration.size()) != D) {
          throw std::invalid_argument("JointStateFilter::filter_joint_state velocity/acceleration size mismatch");
        }
        raw.jerk.assign(D, 0.0f);
        auto out = f.filter_joint_state(raw);
        py::dict d;
        d["position"] = vec_to_np(out.position, {D});
        d["velocity"] = vec_to_np(out.velocity, {D});
        d["acceleration"] = vec_to_np(out.acceleration, {D});
        d["jerk"] = vec_to_np(out.jerk, {D});
        return d;
      }, py::arg("position"), py::arg("velocity") = py::none(), py::arg("acceleration") = py::none());

  py::class_<vkrobo::TrajectoryExecutionManager>(m, "TrajectoryExecutionManager")
      .def(py::init<std::uint32_t, std::uint32_t, std::uint32_t>(),
           py::arg("interpolation_steps"), py::arg("command_start_idx") = 0u, py::arg("command_end_idx") = 0u)
      .def("update_state_action_buffers", [](vkrobo::TrajectoryExecutionManager& mgr,
                                             std::uint32_t dof,
                                             std::uint32_t state_horizon,
                                             const ArrayF32& state_pos,
                                             std::uint32_t action_horizon,
                                             const ArrayF32& action_traj) {
        auto sp = to_f32_vec(state_pos);
        auto at = to_f32_vec(action_traj);
        if (dof == 0u || state_horizon == 0u || action_horizon == 0u) {
          throw std::invalid_argument("update_state_action_buffers: dof/horizons must be positive");
        }
        if (sp.size() != static_cast<std::size_t>(dof) * state_horizon ||
            at.size() != static_cast<std::size_t>(dof) * action_horizon) {
          throw std::invalid_argument("update_state_action_buffers: buffer size mismatch");
        }
        mgr.update_state_action_buffers(dof, state_horizon, sp, action_horizon, at);
      })
      .def("has_valid_next_command", &vkrobo::TrajectoryExecutionManager::has_valid_next_command)
      .def("get_next_command", [](vkrobo::TrajectoryExecutionManager& mgr) {
        auto out = mgr.get_next_command();
        const auto D = static_cast<py::ssize_t>(out.position.size());
        py::dict d;
        d["position"] = vec_to_np(out.position, {D});
        return d;
      });

  py::class_<vkrobo::SafeDecelerationConfig>(m, "SafeDecelerationConfig")
      .def(py::init<>())
      .def_readwrite("action_horizon", &vkrobo::SafeDecelerationConfig::action_horizon)
      .def_readwrite("dt", &vkrobo::SafeDecelerationConfig::dt)
      .def_readwrite("max_deceleration", &vkrobo::SafeDecelerationConfig::max_deceleration)
      .def_readwrite("deceleration_time", &vkrobo::SafeDecelerationConfig::deceleration_time);

  m.def("prepare_safe_deceleration_trajectory", [](const ArrayF32& pos, const ArrayF32& vel,
                                                   const vkrobo::SafeDecelerationConfig& cfg) {
    if (cfg.action_horizon == 0u) {
      throw std::invalid_argument("prepare_safe_deceleration_trajectory: action_horizon must be positive");
    }
    vkrobo::FilteredJointState st;
    st.position = to_f32_vec(pos);
    st.velocity = to_f32_vec(vel);
    const int D = static_cast<int>(st.position.size());
    if (D <= 0 || static_cast<int>(st.velocity.size()) != D) {
      throw std::invalid_argument("prepare_safe_deceleration_trajectory: pos/vel size mismatch");
    }
    st.acceleration.assign(D, 0.0f);
    st.jerk.assign(D, 0.0f);
    auto r = vkrobo::prepare_safe_deceleration_trajectory(st, cfg);
    const auto H = static_cast<py::ssize_t>(cfg.action_horizon);
    py::dict d;
    d["used_deceleration"] = r.used_deceleration;
    d["positions"] = vec_to_np(r.positions, {H, static_cast<py::ssize_t>(D)});
    d["velocities"] = vec_to_np(r.velocities, {H, static_cast<py::ssize_t>(D)});
    return d;
  });
}

}  // namespace vkrobo_py
