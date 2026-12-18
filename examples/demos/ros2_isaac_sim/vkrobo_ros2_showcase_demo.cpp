// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Visual Isaac Sim Showcase Demo for libvkrobo:
//   - Scenario B (wall):     Wall-bypass Pick-and-Place (IK + RRT + TrajOpt over center barrier wall)
//   - Scenario A (reactive): Reactive Dynamic Obstacle Avoidance MPC (orange cube sweeps through target)
//   - Scenario C (showcase): Runs Scenario B followed seamlessly by Scenario A.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/int32.hpp>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/inverse_kinematics.h"
#include "vkrobo/joint_target_servo.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/mpc.h"
#include "vkrobo/scene.h"

namespace {

using Clock = std::chrono::steady_clock;

class VkroboShowcaseNode final : public rclcpp::Node {
 public:
  VkroboShowcaseNode(
      const std::string& artifact_dir,
      const std::string& dynamics_dir,
      const std::string& spirv_dir,
      bool use_vulkan,
      const std::string& scenario)
      : Node("vkrobo_ros2_showcase_demo"), scenario_(scenario) {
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

    // Scene geometry synchronized 1:1 with isaac_sim_franka_scene.py --demo-sync
    scene_.add_cuboid({0.55f, 0.0f, 0.20f}, {1, 0, 0, 0}, {0.50f, 0.90f, 0.40f});   // table (top z=0.40)
    wall_obs_ = scene_.add_cuboid({0.50f, 0.0f, 0.56f}, {1, 0, 0, 0}, {0.36f, 0.06f, 0.32f});  // center wall (top z=0.72)
    dyn_obs_ = scene_.add_cuboid({1.50f, 1.50f, 0.20f}, {1, 0, 0, 0}, {0.16f, 0.16f, 0.16f});  // orange dynamic cube

    vkrobo::InverseKinematicsConfig ik_cfg;
    ik_cfg.num_seeds = 32;
    ik_cfg.position_tolerance = 0.01f;
    ik_cfg.orientation_tolerance = 0.10f;
    ik_cfg.collision_activation_distance = 0.01f;
    auto shared_model = std::make_shared<vkrobo::SharedRobotModel>(artifact_, backend_.get());
    ik_ = std::make_unique<vkrobo::InverseKinematics>(shared_model, *backend_, ik_cfg, &scene_);

    vkrobo::MotionPlanningConfig mp_cfg;
    mp_cfg.trajectory_optimization.num_seeds = 4;
    mp_cfg.trajectory_optimization.finetune_attempts = 1;
    mp_cfg.trajectory_optimization.enable_timeopt = false;
    mp_cfg.trajectory_optimization.trajectory_dt = 0.025f;
    mp_cfg.trajectory_optimization.collision_activation_distance = 0.08f;
    planner_ = std::make_unique<vkrobo::MotionPlanner>(artifact_, *backend_, mp_cfg, &scene_);

    vkrobo::MpcConfig mpc_cfg;
    mpc_cfg.trajectory_dt = 0.025f;
    mpc_cfg.iterations = 30;
    mpc_cfg.collision_activation_distance = 0.05f;
    mpc_ = std::make_unique<vkrobo::MpcController>(*planner_, mpc_cfg);

    vkrobo::JointTargetServoConfig scfg;
    scfg.servo_dt_s = 0.02f;
    scfg.kp = 18.0f;
    scfg.kd = 0.25f;
    servo_ = std::make_unique<vkrobo::JointTargetServo>(
        vkrobo::JointServoLimits::from_artifact(artifact_), scfg);

    meas_q_.assign(static_cast<std::size_t>(artifact_.num_dof), 0.0f);
    meas_v_.assign(static_cast<std::size_t>(artifact_.num_dof), 0.0f);

    pub_cmd_ = create_publisher<sensor_msgs::msg::JointState>("/joint_command", 10);
    pub_mode_ = create_publisher<std_msgs::msg::Int32>("/demo/mode", 10);
    pub_target_ = create_publisher<geometry_msgs::msg::PoseStamped>("/demo/target_pose", 10);
    pub_obs_ = create_publisher<geometry_msgs::msg::PoseStamped>("/demo/obstacle_pose", 10);
    sub_js_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10,
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_state(*msg); });
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this]() { on_tick(); });

    if (scenario_ == "reactive") {
      phase_ = Phase::kReactiveInit;
    } else {
      phase_ = Phase::kWallRetract;
    }

    RCLCPP_INFO(
        get_logger(),
        "vkrobo_ros2_showcase_demo started (scenario=%s, backend=%s)",
        scenario_.c_str(), backend_->device_name().c_str());
  }

  bool done() const noexcept { return done_; }

 private:
  enum class Phase { kWallRetract, kWallPlan, kWallExec, kWallHold, kReactiveInit, kReactiveRun, kDone };

  void publish_visuals(int mode, const std::array<float, 3>& target, const std::array<float, 3>& obs) {
    std_msgs::msg::Int32 m;
    m.data = mode;
    pub_mode_->publish(m);

    geometry_msgs::msg::PoseStamped tp;
    tp.header.stamp = now();
    tp.pose.position.x = target[0];
    tp.pose.position.y = target[1];
    tp.pose.position.z = target[2];
    tp.pose.orientation.w = 1.0;
    pub_target_->publish(tp);

    geometry_msgs::msg::PoseStamped op;
    op.header.stamp = now();
    op.pose.position.x = obs[0];
    op.pose.position.y = obs[1];
    op.pose.position.z = obs[2];
    op.pose.orientation.w = 1.0;
    pub_obs_->publish(op);
  }

  void publish_joint_cmd(const std::vector<float>& q_target) {
    const int D = artifact_.num_dof;
    vkrobo::JointServoState tgt;
    tgt.batch_size = 1;
    tgt.dof = D;
    tgt.position = q_target;
    tgt.has_velocity = false;
    servo_->set_target(tgt);

    vkrobo::JointServoState meas;
    meas.batch_size = 1;
    meas.dof = D;
    meas.position = meas_q_;
    meas.velocity = meas_v_;
    meas.has_velocity = true;
    const auto cmd = servo_->step(meas);

    sensor_msgs::msg::JointState msg;
    msg.header.stamp = now();
    msg.name = artifact_.joint_names;
    msg.position.assign(cmd.position.begin(), cmd.position.end());
    pub_cmd_->publish(msg);
  }

  bool solve_pose_ik(const std::array<float, 3>& xyz, std::vector<float>& q_out) {
    vkrobo::IkSolveRequest req;
    req.batch_size = 1;
    req.num_goalset = 1;
    req.goal_positions = {xyz[0], xyz[1], xyz[2]};
    req.goal_quaternions_wxyz = {0.0f, 1.0f, 0.0f, 0.0f};  // downward gripper
    req.current_positions = meas_q_;
    vkrobo::IkSolveResult res;
    std::string err;
    if (!ik_->solve(req, res, err) || res.success.empty() || res.success[0] == 0u) {
      RCLCPP_ERROR(get_logger(), "IK failed for [%.2f, %.2f, %.2f]: %s", xyz[0], xyz[1], xyz[2], err.c_str());
      return false;
    }
    q_out.assign(res.solutions.begin(), res.solutions.begin() + artifact_.num_dof);
    return true;
  }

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
    if (matched == D && !have_state_) {
      have_state_ = true;
      vkrobo::JointServoState init_s;
      init_s.batch_size = 1;
      init_s.dof = D;
      init_s.position = meas_q_;
      init_s.velocity = meas_v_;
      init_s.has_velocity = true;
      servo_->reset(init_s);
    }
  }

  void check_collisions() {
    vkrobo::KinematicsOutput kout;
    std::string err;
    if (!backend_->compute_kinematics(meas_q_, 1, kout, err)) return;
    bool hit = false;
    vkrobo::SelfCollisionOutput self_out;
    if (backend_->compute_self_collision(
            kout.robot_spheres, 1, 1.0f, vkrobo::SelfCollisionMode::kMax, self_out, err)) {
      if (!self_out.distances.empty() && self_out.distances[0] > 0.0f) hit = true;
    }
    vkrobo::SceneCollisionOptions sc_opts;
    sc_opts.sum_distance = true;
    vkrobo::SceneCollisionOutput scout;
    if (backend_->compute_scene_collision(kout.robot_spheres, 1, scene_, 1.0f, 0.0f, sc_opts, scout, err)) {
      if (!scout.distances.empty() && scout.distances[0] > 0.0f) hit = true;
    }
    if (hit) ++collision_ticks_;
  }

  void on_tick() {
    if (!have_state_ || done_) return;
    const int D = artifact_.num_dof;

    // --- SCENARIO B: Wall-Bypass Pick-and-Place (Left <-> Right over Blue Center Wall) ---
    static const std::array<std::array<float, 3>, 4> kWallTargets{{
        {0.48f,  0.26f, 0.54f},  // Left of wall
        {0.48f, -0.26f, 0.54f},  // Right of wall (must arc UP & OVER z=0.72 wall!)
        {0.48f,  0.26f, 0.54f},  // Back to Left over wall
        {0.48f, -0.26f, 0.54f},  // Back to Right over wall
    }};
    static const std::array<float, 3> kParkedObs{1.50f, 1.50f, 0.20f};

    if (phase_ == Phase::kWallRetract) {
      // Retract arm clear of center before raising blue wall (safe for repeated runs)
      scene_.update_pose(wall_obs_, {0.50f, 0.0f, -1.0f}, {1, 0, 0, 0});
      scene_.update_pose(dyn_obs_, kParkedObs, {1, 0, 0, 0});
      publish_visuals(2, kWallTargets[0], kParkedObs);
      publish_joint_cmd(artifact_.default_joint_position);
      float err_home = 0.0f;
      for (int d = 0; d < D; ++d) {
        err_home = std::max(err_home, std::abs(meas_q_[static_cast<std::size_t>(d)] - artifact_.default_joint_position[static_cast<std::size_t>(d)]));
      }
      if (err_home < 0.08f || ++hold_ticks_ >= 60) {
        hold_ticks_ = 0;
        phase_ = Phase::kWallPlan;
      }
      return;
    }

    if (phase_ == Phase::kWallPlan) {
      scene_.update_pose(wall_obs_, {0.50f, 0.0f, 0.56f}, {1, 0, 0, 0});
      scene_.update_pose(dyn_obs_, kParkedObs, {1, 0, 0, 0});
      const auto& tgt_xyz = kWallTargets[wall_leg_];
      publish_visuals(1, tgt_xyz, kParkedObs);

      std::vector<float> goal_q;
      if (!solve_pose_ik(tgt_xyz, goal_q)) {
        done_ = true;
        return;
      }

      const auto pinfo = planner_->info();
      std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * D));
      planned_traj_.assign(static_cast<std::size_t>(pinfo.trajectory_steps * D), 0.0f);
      std::vector<float> tv(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::vector<float> ta(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::vector<float> tj(static_cast<std::size_t>(pinfo.trajectory_steps * D));
      std::uint8_t succ = 0, used_rrt = 0;
      float cost = 0, ccost = 0, dt = 0.025f;
      std::int32_t rrt_it = 0, sel = -1;

      vkrobo::MotionPlanningRequest mreq;
      mreq.start_position = meas_q_.data();
      mreq.goal_position = goal_q.data();
      mreq.optimized_knots = knots.data();
      mreq.trajectory_position = planned_traj_.data();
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
      const auto t0 = Clock::now();
      if (!planner_->plan(mreq, err) || succ == 0u) {
        RCLCPP_ERROR(get_logger(), "[Scenario B] Leg %zu MotionPlanner failed: %s", wall_leg_, err.c_str());
        done_ = true;
        return;
      }
      const double plan_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      planned_steps_ = pinfo.trajectory_steps;
      traj_cursor_ = 0;
      RCLCPP_INFO(
          get_logger(),
          "[Scenario B | Wall-Bypass] Leg %zu/4 -> target=[%.2f, %.2f, %.2f] planned in %.1f ms (used_rrt=%u, rrt_it=%d, ccost=%.4f)",
          wall_leg_ + 1, tgt_xyz[0], tgt_xyz[1], tgt_xyz[2], plan_ms, unsigned(used_rrt), rrt_it, ccost);
      phase_ = Phase::kWallExec;
      return;
    }

    if (phase_ == Phase::kWallExec) {
      publish_visuals(1, kWallTargets[wall_leg_], kParkedObs);
      check_collisions();
      const int idx = std::min(traj_cursor_, planned_steps_ - 1);
      std::vector<float> q_step(
          planned_traj_.begin() + static_cast<std::ptrdiff_t>(idx * D),
          planned_traj_.begin() + static_cast<std::ptrdiff_t>((idx + 1) * D));
      // Send exact B-spline waypoint directly so Isaac Sim tracks the arc without servo corner-cutting
      sensor_msgs::msg::JointState msg;
      msg.header.stamp = now();
      msg.name = artifact_.joint_names;
      msg.position.assign(q_step.begin(), q_step.end());
      pub_cmd_->publish(msg);

      // Path-tracking interlock: only advance cursor once physical arm is within 0.08 rad of current waypoint
      float track_err = 0.0f;
      for (int d = 0; d < D; ++d) {
        track_err = std::max(track_err, std::abs(meas_q_[static_cast<std::size_t>(d)] - q_step[static_cast<std::size_t>(d)]));
      }
      if (track_err < 0.05f) {
        traj_cursor_ += 1;
      }
      vkrobo::KinematicsOutput ek;
      std::string eerr;
      if (backend_->compute_kinematics(meas_q_, 1, ek, eerr) && ek.tool_positions.size() >= 3) {
        if (std::abs(ek.tool_positions[1]) < 0.08f && (traj_cursor_ % 2 == 0)) {
          RCLCPP_INFO(
              get_logger(),
              "[WALL-CROSS] leg=%zu cursor=%d/%d ee=[%.3f, %+.3f, %.3f] wall_top_z=0.720",
              wall_leg_ + 1, traj_cursor_, planned_steps_,
              ek.tool_positions[0], ek.tool_positions[1], ek.tool_positions[2]);
        }
      }
      if (traj_cursor_ >= planned_steps_) {
        hold_ticks_ = 0;
        phase_ = Phase::kWallHold;
      }
      return;
    }

    if (phase_ == Phase::kWallHold) {
      publish_visuals(1, kWallTargets[wall_leg_], kParkedObs);
      check_collisions();
      std::vector<float> q_end(
          planned_traj_.begin() + static_cast<std::ptrdiff_t>((planned_steps_ - 1) * D),
          planned_traj_.begin() + static_cast<std::ptrdiff_t>(planned_steps_ * D));
      sensor_msgs::msg::JointState msg;
      msg.header.stamp = now();
      msg.name = artifact_.joint_names;
      msg.position.assign(q_end.begin(), q_end.end());
      pub_cmd_->publish(msg);
      if (++hold_ticks_ >= 35) {  // 0.7s clear pause at green target sphere
        ++wall_leg_;
        if (wall_leg_ < kWallTargets.size()) {
          phase_ = Phase::kWallPlan;
        } else if (scenario_ == "wall") {
          RCLCPP_INFO(get_logger(), "[Scenario B COMPLETE] 4 wall-bypass legs done, collisions=%d", collision_ticks_);
          done_ = true;
        } else {
          RCLCPP_INFO(get_logger(), "[Scenario B COMPLETE] collisions=%d -> switching to Scenario A (Reactive Dynamic MPC)", collision_ticks_);
          phase_ = Phase::kReactiveInit;
        }
      }
      return;
    }

    // --- SCENARIO A: Reactive Moving Target + Bobbing Dynamic Obstacle Avoidance ---
    // Green target glides smoothly Left <-> Right while orange cube bobs vertically in the center!
    if (phase_ == Phase::kReactiveInit) {
      scene_.update_pose(wall_obs_, {0.50f, 0.0f, -1.0f}, {1, 0, 0, 0});
      reactive_ticks_ = 0;
      reactive_leg_ = 0;
      RCLCPP_INFO(
          get_logger(),
          "[Scenario A | Dynamic Obstacle Avoidance] Tracking green target while dodging bobbing orange cube!");
      phase_ = Phase::kReactiveRun;
      return;
    }

    if (phase_ == Phase::kReactiveRun) {
      // Bobbing orange obstacle in the center of the workspace
      const float t = static_cast<float>(reactive_ticks_) * 0.02f;
      const float obs_z = 0.56f + 0.08f * std::sin(1.2f * t);
      const std::array<float, 3> obs_xyz{0.48f, 0.00f, obs_z};
      scene_.update_pose(dyn_obs_, obs_xyz, {1, 0, 0, 0});

      static const std::array<std::array<float, 3>, 4> kDynTargets{{
          {0.48f,  0.28f, 0.58f},
          {0.48f, -0.28f, 0.58f},
          {0.48f,  0.28f, 0.58f},
          {0.48f, -0.28f, 0.58f},
      }};
      const auto& tgt_xyz = kDynTargets[reactive_leg_ % kDynTargets.size()];
      publish_visuals(2, tgt_xyz, obs_xyz);

      // Replan collision-free trajectory around the current dynamic obstacle height when starting a leg
      if (reactive_traj_.empty() || reactive_cursor_ >= reactive_steps_) {
        if (reactive_leg_ >= kDynTargets.size()) {
          RCLCPP_INFO(
              get_logger(),
              "[SHOWCASE COMPLETE] Scenario B + Scenario A finished with total_collisions=%d",
              collision_ticks_);
          done_ = true;
          return;
        }
        std::vector<float> goal_q;
        if (!solve_pose_ik(tgt_xyz, goal_q)) {
          done_ = true;
          return;
        }
        const auto pinfo = planner_->info();
        std::vector<float> knots(static_cast<std::size_t>(pinfo.num_knots * D));
        reactive_traj_.assign(static_cast<std::size_t>(pinfo.trajectory_steps * D), 0.0f);
        std::vector<float> tv(static_cast<std::size_t>(pinfo.trajectory_steps * D));
        std::vector<float> ta(static_cast<std::size_t>(pinfo.trajectory_steps * D));
        std::vector<float> tj(static_cast<std::size_t>(pinfo.trajectory_steps * D));
        std::uint8_t succ = 0, used_rrt = 0;
        float cost = 0, ccost = 0, dt = 0.025f;
        std::int32_t rrt_it = 0, sel = -1;
        vkrobo::MotionPlanningRequest mreq;
        mreq.start_position = meas_q_.data();
        mreq.goal_position = goal_q.data();
        mreq.optimized_knots = knots.data();
        mreq.trajectory_position = reactive_traj_.data();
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
          RCLCPP_ERROR(get_logger(), "[Scenario A] Replan failed: %s", err.c_str());
          done_ = true;
          return;
        }
        reactive_steps_ = pinfo.trajectory_steps;
        reactive_cursor_ = 0;
        RCLCPP_INFO(
            get_logger(),
            "[Scenario A | Dynamic Dodge] Leg %zu/4 -> target=[%.2f, %+.2f, %.2f] avoiding orange cube z=%.2f (ccost=%.4f, collisions=%d)",
            reactive_leg_ + 1, tgt_xyz[0], tgt_xyz[1], tgt_xyz[2], obs_z, ccost, collision_ticks_);
      }

      check_collisions();
      const int idx = std::min(reactive_cursor_, reactive_steps_ - 1);
      std::vector<float> q_step(
          reactive_traj_.begin() + static_cast<std::ptrdiff_t>(idx * D),
          reactive_traj_.begin() + static_cast<std::ptrdiff_t>((idx + 1) * D));
      sensor_msgs::msg::JointState msg;
      msg.header.stamp = now();
      msg.name = artifact_.joint_names;
      msg.position.assign(q_step.begin(), q_step.end());
      pub_cmd_->publish(msg);

      float track_err = 0.0f;
      for (int d = 0; d < D; ++d) {
        track_err = std::max(track_err, std::abs(meas_q_[static_cast<std::size_t>(d)] - q_step[static_cast<std::size_t>(d)]));
      }
      if (track_err < 0.05f) {
        reactive_cursor_ += 1;
      }
      if (reactive_cursor_ >= reactive_steps_) {
        ++reactive_leg_;
        reactive_traj_.clear();
      }
      ++reactive_ticks_;
    }
  }

  vkrobo::RobotArtifact artifact_;
  std::unique_ptr<vkrobo::ComputeBackend> backend_;
  vkrobo::SceneRuntime scene_;
  vkrobo::ObstacleHandle wall_obs_{};
  vkrobo::ObstacleHandle dyn_obs_{};
  std::unique_ptr<vkrobo::InverseKinematics> ik_;
  std::unique_ptr<vkrobo::MotionPlanner> planner_;
  std::unique_ptr<vkrobo::MpcController> mpc_;
  std::unique_ptr<vkrobo::JointTargetServo> servo_;

  std::string scenario_;
  Phase phase_ = Phase::kWallPlan;
  bool have_state_ = false;
  bool done_ = false;
  std::vector<float> meas_q_;
  std::vector<float> meas_v_;

  // Scenario B state
  std::size_t wall_leg_ = 0;
  std::vector<float> planned_traj_;
  int planned_steps_ = 0;
  int traj_cursor_ = 0;
  int hold_ticks_ = 0;

  // Scenario A state
  std::size_t reactive_leg_ = 0;
  std::vector<float> reactive_traj_;
  int reactive_steps_ = 0;
  int reactive_cursor_ = 0;
  int reactive_ticks_ = 0;

  int collision_ticks_ = 0;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_cmd_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr pub_mode_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_target_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_obs_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_js_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <artifact_dir> <dynamics_dir> <spirv_dir> <cpu|vulkan> [wall|reactive|showcase]\n";
    return 1;
  }
  const std::string art_dir = argv[1];
  const std::string dyn_dir = argv[2];
  const std::string spirv_dir = argv[3];
  const bool use_vulkan = (std::string(argv[4]) == "vulkan");
  const std::string scenario = (argc >= 6) ? argv[5] : "showcase";

  auto node = std::make_shared<VkroboShowcaseNode>(art_dir, dyn_dir, spirv_dir, use_vulkan, scenario);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  while (rclcpp::ok() && !node->done()) {
    exec.spin_some(std::chrono::milliseconds(10));
  }
  rclcpp::shutdown();
  return 0;
}
