// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Lightweight ROS 2 Jazzy E2E closed-loop controller node consuming installed find_package(vkrobo).
// Connects to Isaac Sim 6.2.0 (/joint_states -> /joint_command) over FastDDS (local or LAN UDP),
// plans obstacle-free trajectories with MotionPlanner + MpcController + JointTargetServo, and
// logs closed-loop tracking error, collision count, and control rate (Hz).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"

namespace {

using Clock = std::chrono::steady_clock;

class VkroboE2ENode final : public rclcpp::Node {
 public:
  VkroboE2ENode(
      const std::string& artifact_dir,
      const std::string& dynamics_dir,
      const std::string& spirv_dir,
      bool use_vulkan,
      int max_ticks,
      int goal_idx)
      : Node("vkrobo_ros2_e2e_node"), max_ticks_(max_ticks) {
    std::string err;
    if (!vkrobo::load_robot_artifact(artifact_dir, artifact_, err) ||
        !vkrobo::load_robot_dynamics_extension(dynamics_dir, artifact_, err)) {
      throw std::runtime_error("Artifact load failed: " + err);
    }
    if (use_vulkan) {
      backend_ = vkrobo::create_vulkan_backend(artifact_, spirv_dir, false, err);
    } else {
      backend_ = vkrobo::create_cpu_backend(artifact_);
    }
    if (!backend_) {
      throw std::runtime_error("Backend creation failed: " + err);
    }

    // Mirror static obstacles from isaac_sim_franka_scene.py:23-28
    scene_.add_cuboid({0.55f, 0.0f, 0.20f}, {1, 0, 0, 0}, {0.50f, 0.90f, 0.40f});   // table
    scene_.add_cuboid({0.45f, 0.30f, 0.60f}, {1, 0, 0, 0}, {0.12f, 0.12f, 0.40f});  // pillar_left
    dyn_obs_ = scene_.add_cuboid({0.45f, -0.25f, 0.55f}, {1, 0, 0, 0}, {0.14f, 0.14f, 0.14f});

    vkrobo::MotionPlanningConfig mp_cfg;
    mp_cfg.trajectory_optimization.num_seeds = 4;
    mp_cfg.trajectory_optimization.finetune_attempts = 0;
    mp_cfg.trajectory_optimization.enable_timeopt = false;
    mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
    planner_ = std::make_unique<vkrobo::MotionPlanner>(artifact_, *backend_, mp_cfg, &scene_);

    vkrobo::MpcConfig mpc_cfg;
    mpc_cfg.trajectory_dt = 0.025f;
    mpc_cfg.iterations = 25;
    mpc_ = std::make_unique<vkrobo::MpcController>(*planner_, mpc_cfg);

    vkrobo::JointTargetServoConfig scfg;
    scfg.servo_dt_s = 0.02f;
    scfg.kp = 15.0f;
    scfg.kd = 0.2f;
    servo_ = std::make_unique<vkrobo::JointTargetServo>(
        vkrobo::JointServoLimits::from_artifact(artifact_), scfg);

    // Goal joint configurations (collision-free reaches above table, around pillar & dynamic cube)
    demo_waypoints_ = {
        { 1.05f, -0.45f,  0.20f, -1.65f, -0.30f, 1.85f,  0.80f},  // W0: wide left high
        { 0.00f, -0.55f,  0.00f, -1.75f,  0.00f, 1.75f,  0.78f},  // W1: high center forward above table
        {-1.05f, -0.35f, -0.20f, -1.70f,  0.30f, 1.85f,  0.80f},  // W2: wide right sweep
        { 0.70f, -0.55f,  0.25f, -1.60f, -0.20f, 1.65f,  0.50f},  // W3: high left arc clear of blue pillar
        { 0.00f, -1.20f,  0.00f, -2.45f,  0.00f, 1.50f,  0.80f},  // W4: home tuck
    };
    demo_mode_ = (goal_idx < 0);
    if (demo_mode_) {
      waypoint_idx_ = 0;
      goal_q_ = demo_waypoints_[0];
    } else if (goal_idx == 1) {
      goal_q_ = {-0.20f, -1.15f, -0.10f, -2.35f, -0.05f, 1.55f, 0.80f};
    } else {
      goal_q_ = {0.15f, -0.90f, 0.05f, -2.10f, 0.05f, 1.50f, 0.75f};
    }
    meas_q_.assign(static_cast<std::size_t>(artifact_.num_dof), 0.0f);
    meas_v_.assign(static_cast<std::size_t>(artifact_.num_dof), 0.0f);

    pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_command", 10);
    sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10,
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_state(*msg); });
    clock_sub_ = create_subscription<rosgraph_msgs::msg::Clock>(
        "/clock", 10,
        [this](const rosgraph_msgs::msg::Clock::SharedPtr msg) {
          sim_time_s_ = static_cast<float>(msg->clock.sec) +
                        static_cast<float>(msg->clock.nanosec) * 1.0e-9f;
          have_clock_ = true;
        });
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this]() { on_control_tick(); });

    RCLCPP_INFO(get_logger(), "vkrobo_ros2_e2e_node started (backend=%s, dof=%d)",
                backend_->device_name().c_str(), artifact_.num_dof);
  }

  bool done() const noexcept { return done_; }
  bool succeeded() const noexcept { return succeeded_; }

 private:
  void on_joint_state(const sensor_msgs::msg::JointState& msg) {
    const int D = artifact_.num_dof;
    int matched = 0;
    for (int d = 0; d < D; ++d) {
      const auto& jn = artifact_.joint_names[static_cast<std::size_t>(d)];
      for (std::size_t i = 0; i < msg.name.size(); ++i) {
        if (msg.name[i] == jn) {
          if (i < msg.position.size()) meas_q_[static_cast<std::size_t>(d)] = static_cast<float>(msg.position[i]);
          if (i < msg.velocity.size()) meas_v_[static_cast<std::size_t>(d)] = static_cast<float>(msg.velocity[i]);
          ++matched;
          break;
        }
      }
    }
    if (matched == D) {
      have_state_ = true;
    }
  }

  void on_control_tick() {
    if (!have_state_ || done_) return;
    const int D = artifact_.num_dof;

    // First tick: plan initial collision-free trajectory & initialize MPC + Servo
    if (!planned_) {
      const auto pinfo = planner_->info();
      std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * D));
      std::vector<float> tq(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::vector<float> tv(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::vector<float> ta(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::vector<float> tj(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::uint8_t succ = 0, used_rrt = 0;
      float cost = 0, ccost = 0, dt = 0.025f;
      std::int32_t rrt_it = 0, sel = -1;
      vkrobo::MotionPlanningRequest mreq;
      mreq.start_position = meas_q_.data();
      mreq.goal_position = goal_q_.data();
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
      std::string err;
      if (!planner_->plan(mreq, err) || succ == 0u) {
        RCLCPP_ERROR(get_logger(), "Initial MotionPlanner::plan failed: %s", err.c_str());
        done_ = true;
        succeeded_ = false;
        return;
      }
      mpc_->reset(goal_q_.data(), knots.data());
      vkrobo::JointServoState init_s;
      init_s.batch_size = 1;
      init_s.dof = D;
      init_s.position = meas_q_;
      init_s.velocity = meas_v_;
      init_s.has_velocity = true;
      servo_->reset(init_s);
      planned_ = true;
      t_start_ = Clock::now();
      RCLCPP_INFO(get_logger(), "Initial plan succeeded (cost=%.2f, ccost=%.4f, dt=%.4f, rrt=%u)",
                  cost, ccost, dt, unsigned(used_rrt));
    }

    // Update dynamic obstacle pose synchronized to Isaac Sim /clock (mirrors isaac_sim_franka_scene.py:335-339)
    const float sim_t = have_clock_ ? sim_time_s_ : (static_cast<float>(tick_) * 0.02f);
    scene_.update_pose(dyn_obs_, {0.45f, -0.25f + 0.15f * std::sin(1.5f * sim_t), 0.55f}, {1, 0, 0, 0});

    // Check current measured state for BOTH self-collision and scene collision via ComputeBackend
    vkrobo::KinematicsOutput kout;
    std::string err;
    if (backend_->compute_kinematics(meas_q_, 1, kout, err)) {
      bool collided = false;
      vkrobo::SelfCollisionOutput self_out;
      if (backend_->compute_self_collision(
              kout.robot_spheres, 1, 1.0f, vkrobo::SelfCollisionMode::kMax, self_out, err)) {
        if (!self_out.distances.empty() && self_out.distances[0] > 0.0f) collided = true;
      }
      vkrobo::SceneCollisionOptions sc_opts;
      sc_opts.sum_distance = true;
      vkrobo::SceneCollisionOutput scout;
      if (backend_->compute_scene_collision(kout.robot_spheres, 1, scene_, 1.0f, 0.0f, sc_opts, scout, err)) {
        if (!scout.distances.empty() && scout.distances[0] > 0.0f) collided = true;
      }
      if (collided) ++collision_ticks_;
    }

    // Run MPC every 5 ticks (10 Hz MPC outer loop -> 50 Hz JointTargetServo inner loop)
    if (tick_ % 5 == 0) {
      const auto t0 = Clock::now();
      std::vector<float> zero_d(static_cast<std::size_t>(D), 0.0f);
      const auto mres = mpc_->step(meas_q_.data(), zero_d.data(), zero_d.data(), zero_d.data(), prev_mpc_acc_ ? 4 : 0);
      const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      mpc_ms_sum_ += step_ms;
      ++mpc_calls_;
      const int look = std::min(24, mpc_->info().trajectory_steps - 1);
      if (mres.feasible) {
        mpc_->accept();
        prev_mpc_acc_ = true;
        vkrobo::JointServoState tgt;
        tgt.batch_size = 1;
        tgt.dof = D;
        tgt.position.assign(mres.position + look * D, mres.position + (look + 1) * D);
        tgt.has_velocity = false;
        servo_->set_target(tgt);
      } else {
        prev_mpc_acc_ = false;
      }
      if (tick_ % 25 == 0 && D >= 4) {
        RCLCPP_INFO(
            get_logger(),
            "tick=%d mpc_feas=%d dt=%.4f cost=%.2f meas_q3=%.3f mpc_q3=%.3f mpc_end_q3=%.3f",
            tick_, int(mres.feasible), mres.trajectory_dt, mres.cost,
            meas_q_[3], mres.position[look * D + 3],
            mres.position[(mpc_->info().trajectory_steps - 1) * D + 3]);
      }
    }

    vkrobo::JointServoState meas;
    meas.batch_size = 1;
    meas.dof = D;
    meas.position = meas_q_;
    meas.velocity = meas_v_;
    meas.has_velocity = true;
    const auto cmd = servo_->step(meas);

    sensor_msgs::msg::JointState out_msg;
    out_msg.header.stamp = now();
    out_msg.name = artifact_.joint_names;
    out_msg.position.assign(cmd.position.begin(), cmd.position.end());
    pub_->publish(out_msg);

    float max_err = 0.0f;
    for (int d = 0; d < D; ++d) {
      max_err = std::max(max_err, std::abs(meas_q_[static_cast<std::size_t>(d)] - goal_q_[static_cast<std::size_t>(d)]));
    }
    ++tick_;
    ++wp_ticks_;

    if (demo_mode_) {
      if ((max_err < 0.06f || wp_ticks_ >= 120) && tick_ < max_ticks_) {
        RCLCPP_INFO(
            get_logger(),
            "[DEMO] Waypoint %zu reached (err=%.4f rad, ticks=%d, collisions=%d) -> next waypoint",
            waypoint_idx_, max_err, wp_ticks_, collision_ticks_);
        waypoint_idx_ = (waypoint_idx_ + 1) % demo_waypoints_.size();
        goal_q_ = demo_waypoints_[waypoint_idx_];
        planned_ = false;
        prev_mpc_acc_ = false;
        wp_ticks_ = 0;
      }
      if (tick_ >= max_ticks_) {
        const double elapsed_s = std::chrono::duration<double>(Clock::now() - t_start_).count();
        const double avg_mpc_ms = (mpc_calls_ > 0) ? (mpc_ms_sum_ / static_cast<double>(mpc_calls_)) : 0.0;
        const double ctrl_hz = (elapsed_s > 0.0) ? (static_cast<double>(tick_) / elapsed_s) : 0.0;
        RCLCPP_INFO(
            get_logger(),
            "[E2E DEMO RESULT] ticks=%d max_joint_err=%.4f rad collisions=%d avg_mpc_ms=%.2f ctrl_hz=%.1f",
            tick_, max_err, collision_ticks_, avg_mpc_ms, ctrl_hz);
        succeeded_ = (collision_ticks_ == 0);
        done_ = true;
      }
      return;
    }

    if (max_err < 0.03f || tick_ >= max_ticks_) {
      const double elapsed_s = std::chrono::duration<double>(Clock::now() - t_start_).count();
      const double avg_mpc_ms = (mpc_calls_ > 0) ? (mpc_ms_sum_ / static_cast<double>(mpc_calls_)) : 0.0;
      const double ctrl_hz = (elapsed_s > 0.0) ? (static_cast<double>(tick_) / elapsed_s) : 0.0;
      RCLCPP_INFO(
          get_logger(),
          "[E2E RESULT] ticks=%d max_joint_err=%.4f rad collisions=%d avg_mpc_ms=%.2f ctrl_hz=%.1f",
          tick_, max_err, collision_ticks_, avg_mpc_ms, ctrl_hz);
      succeeded_ = (collision_ticks_ == 0 && max_err < 0.08f);
      done_ = true;
    }
  }

  vkrobo::RobotArtifact artifact_;
  std::unique_ptr<vkrobo::ComputeBackend> backend_;
  vkrobo::SceneRuntime scene_;
  vkrobo::ObstacleHandle dyn_obs_{};
  std::unique_ptr<vkrobo::MotionPlanner> planner_;
  std::unique_ptr<vkrobo::MpcController> mpc_;
  std::unique_ptr<vkrobo::JointTargetServo> servo_;

  std::vector<float> goal_q_;
  std::vector<std::vector<float>> demo_waypoints_;
  bool demo_mode_ = false;
  std::size_t waypoint_idx_ = 0;
  int wp_ticks_ = 0;
  std::vector<float> meas_q_;
  std::vector<float> meas_v_;
  bool have_state_ = false;
  bool have_clock_ = false;
  float sim_time_s_ = 0.0f;
  bool planned_ = false;
  bool prev_mpc_acc_ = false;
  int tick_ = 0;
  int max_ticks_ = 250;
  int collision_ticks_ = 0;
  int mpc_calls_ = 0;
  double mpc_ms_sum_ = 0.0;
  Clock::time_point t_start_{};
  bool done_ = false;
  bool succeeded_ = false;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_;
  rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr clock_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <artifact_dir> <dynamics_dir> <spirv_dir> <cpu|vulkan> [max_ticks]\n";
    return 1;
  }
  const std::string art_dir = argv[1];
  const std::string dyn_dir = argv[2];
  const std::string spirv_dir = argv[3];
  const bool use_vulkan = (std::string(argv[4]) == "vulkan");
  const int max_ticks = (argc >= 6) ? std::stoi(argv[5]) : 250;
  const int goal_idx = (argc >= 7) ? std::stoi(argv[6]) : 0;

  auto node = std::make_shared<VkroboE2ENode>(art_dir, dyn_dir, spirv_dir, use_vulkan, max_ticks, goal_idx);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  while (rclcpp::ok() && !node->done()) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  const bool ok = node->succeeded();
  rclcpp::shutdown();
  return ok ? 0 : 1;
}
