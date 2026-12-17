// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/motion/motion_retargeter.py.
#include "vkrobo/motion_retargeter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vkrobo {

MotionRetargeter::MotionRetargeter(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const MotionRetargeterConfig& config,
    const SceneRuntime* scene)
    : artifact_(artifact), backend_(backend), config_(config), scene_(scene) {
  if (config_.num_seeds_global <= 0 || config_.num_seeds_local <= 0 ||
      !std::isfinite(config_.optimization_dt) || config_.optimization_dt <= 0.0f ||
      !std::isfinite(config_.mpc_max_trajectory_dt) || config_.mpc_max_trajectory_dt <= 0.0f ||
      !std::isfinite(config_.local_ik_cspace_weight) || config_.local_ik_cspace_weight < 0.0f ||
      config_.mpc_num_seeds <= 0 ||
      config_.steps_per_target <= 0) {
    throw std::invalid_argument("MotionRetargeter: invalid configuration");
  }

  InverseKinematicsConfig gcfg;
  gcfg.num_seeds = config_.num_seeds_global;
  gcfg.position_tolerance = config_.position_tolerance;
  gcfg.orientation_tolerance = config_.orientation_tolerance;
  gcfg.collision_activation_distance = config_.collision_activation_distance;
  gcfg.check_self_collision = config_.self_collision_check;
  auto shared_model = std::make_shared<SharedRobotModel>(artifact_, &backend_);
  global_ik_ = std::make_unique<InverseKinematics>(shared_model, backend_, gcfg, scene_);

  InverseKinematicsConfig lcfg;
  lcfg.num_seeds = config_.num_seeds_local;
  lcfg.lm_iterations = 0;
  lcfg.exit_early = false;
  lcfg.position_tolerance = config_.position_tolerance;
  lcfg.orientation_tolerance = config_.orientation_tolerance;
  lcfg.collision_activation_distance = config_.collision_activation_distance;
  lcfg.check_self_collision = config_.self_collision_check;
  lcfg.cspace_target_weight = config_.local_ik_cspace_weight;
  local_ik_ = std::make_unique<InverseKinematics>(shared_model, backend_, lcfg, scene_);

  if (config_.use_mpc) {
    const float mpc_dt = std::min(config_.optimization_dt, config_.mpc_max_trajectory_dt);
    MotionPlanningConfig mpc_plan_cfg;
    mpc_plan_cfg.trajectory_optimization.num_seeds = std::max<std::int32_t>(1, config_.mpc_num_seeds);
    mpc_plan_cfg.trajectory_optimization.finetune_attempts = 0;
    mpc_plan_cfg.trajectory_optimization.enable_timeopt = false;
    mpc_plan_cfg.trajectory_optimization.trajectory_dt = mpc_dt;
    planner_ = std::make_unique<MotionPlanner>(artifact_, backend_, mpc_plan_cfg, scene_);

    MpcConfig mcfg;
    mcfg.trajectory_dt = mpc_dt;
    mcfg.collision_activation_distance = config_.collision_activation_distance;
    mpc_ = std::make_unique<MpcController>(*planner_, mcfg);
  }
}

void MotionRetargeter::reset() {
  has_prev_ = false;
  mpc_initialized_ = false;
  mpc_prev_accepted_ = false;
  prev_q_.clear();
  prev_v_.clear();
  prev_a_.clear();
  prev_j_.clear();
}

RetargetFrameResult MotionRetargeter::solve_frame(const RetargetFrameTarget& target) {
  const std::int32_t D = artifact_.num_dof;
  const std::int32_t T = artifact_.num_tool_frames;
  if (static_cast<std::int32_t>(target.positions.size()) != T * 3 ||
      static_cast<std::int32_t>(target.quaternions_wxyz.size()) != T * 4) {
    throw std::invalid_argument("MotionRetargeter::solve_frame: target pose size mismatch");
  }

  RetargetFrameResult out;
  std::string err;

  // Frame 0: global multi-seed IK (motion_retargeter.py:227-249)
  if (!has_prev_) {
    IkSolveRequest req;
    req.goal_positions = target.positions;
    req.goal_quaternions_wxyz = target.quaternions_wxyz;
    req.batch_size = 1;
    req.num_goalset = 1;
    req.track_orientation = config_.track_orientation;
    IkSolveResult res;
    if (!global_ik_->solve(req, res, err) || res.success.empty() || res.success[0] == 0u) {
      throw std::runtime_error("MotionRetargeter: Frame 0 global IK failed: " + err);
    }
    prev_q_.assign(res.solutions.begin(), res.solutions.begin() + D);
    prev_v_.assign(static_cast<std::size_t>(D), 0.0f);
    prev_a_.assign(static_cast<std::size_t>(D), 0.0f);
    prev_j_.assign(static_cast<std::size_t>(D), 0.0f);
    has_prev_ = true;

    if (config_.use_mpc && mpc_) {
      const auto minfo = mpc_->info();
      if (minfo.num_knots <= 0 || minfo.trajectory_steps <= 0) {
        throw std::runtime_error("MotionRetargeter: invalid MPC info dimensions");
      }
      std::vector<float> seed(static_cast<std::size_t>(minfo.num_knots * D));
      for (int k = 0; k < minfo.num_knots; ++k) {
        std::copy_n(prev_q_.data(), D, seed.data() + k * D);
      }
      MpcCartesianConfig ccfg;
      ccfg.constrain_path = false;
      mpc_->reset_cartesian(target.positions.data(), target.quaternions_wxyz.data(), seed.data(), ccfg);
      mpc_initialized_ = true;
      mpc_prev_accepted_ = false;
    }

    out.feasible = true;
    out.joint_position = prev_q_;
    out.joint_velocity = prev_v_;
    return out;
  }

  // Frame 1+ in MPC mode (motion_retargeter.py:307-364)
  if (config_.use_mpc && mpc_ && mpc_initialized_) {
    mpc_->update_cartesian_target(target.positions.data(), target.quaternions_wxyz.data());
    const auto minfo = mpc_->info();
    const int adv = (minfo.trajectory_steps - 1) / (minfo.num_knots + 4);  // 1 knot interval
    out.mpc_trajectory.reserve(static_cast<std::size_t>(config_.steps_per_target * D));
    bool any_feasible = false;
    for (int st = 0; st < config_.steps_per_target; ++st) {
      const auto mres = mpc_->step(
          prev_q_.data(), prev_v_.data(), prev_a_.data(), prev_j_.data(), mpc_prev_accepted_ ? 1 : 0);
      if (mres.feasible) {
        mpc_->accept();
        any_feasible = true;
        mpc_prev_accepted_ = true;
        for (int d = 0; d < D; ++d) {
          prev_q_[static_cast<std::size_t>(d)] = mres.position[adv * D + d];
          prev_v_[static_cast<std::size_t>(d)] = mres.velocity[adv * D + d];
          prev_a_[static_cast<std::size_t>(d)] = mres.acceleration[adv * D + d];
          prev_j_[static_cast<std::size_t>(d)] = mres.jerk[adv * D + d];
        }
      } else {
        mpc_prev_accepted_ = false;
      }
      out.mpc_trajectory.insert(out.mpc_trajectory.end(), prev_q_.begin(), prev_q_.end());
    }
    out.feasible = any_feasible;
    out.joint_position = prev_q_;
    out.joint_velocity = prev_v_;
    return out;
  }

  // Frame 1+ in IK mode: warm-start local IK + bound repair + infeasibility hold (motion_retargeter.py:251-305)
  IkSolveRequest req;
  req.goal_positions = target.positions;
  req.goal_quaternions_wxyz = target.quaternions_wxyz;
  req.batch_size = 1;
  req.num_goalset = 1;
  req.track_orientation = config_.track_orientation;
  req.current_positions = prev_q_;
  req.seed_positions.resize(static_cast<std::size_t>(config_.num_seeds_local * D));
  for (std::int32_t s = 0; s < config_.num_seeds_local; ++s) {
    std::copy_n(prev_q_.data(), D, req.seed_positions.data() + static_cast<std::size_t>(s * D));
  }

  IkSolveResult res;
  bool ok = local_ik_->solve(req, res, err) && !res.success.empty() && res.success[0] != 0u;
  std::vector<float> candidate_q = (!res.solutions.empty())
                                       ? std::vector<float>(res.solutions.begin(), res.solutions.begin() + D)
                                       : prev_q_;

  // Bound-repair + collision & pose-tolerance re-validation fallback if infeasible (motion_retargeter.py:266-290)
  if (!ok) {
    std::vector<float> repaired(static_cast<std::size_t>(D));
    for (int d = 0; d < D; ++d) {
      float lo = artifact_.joint_position_bounds[static_cast<std::size_t>(d)];
      float hi = artifact_.joint_position_bounds[static_cast<std::size_t>(D + d)];
      if (config_.optimization_dt > 0.0f &&
          artifact_.joint_velocity_bounds.size() == static_cast<std::size_t>(2 * D)) {
        lo = std::max(lo, prev_q_[static_cast<std::size_t>(d)] +
                              artifact_.joint_velocity_bounds[static_cast<std::size_t>(d)] * config_.optimization_dt);
        hi = std::min(hi, prev_q_[static_cast<std::size_t>(d)] +
                              artifact_.joint_velocity_bounds[static_cast<std::size_t>(D + d)] * config_.optimization_dt);
      }
      // Matches torch.maximum(torch.minimum(position, upper), lower) — safe even if lo > hi
      repaired[static_cast<std::size_t>(d)] = std::max(std::min(candidate_q[static_cast<std::size_t>(d)], hi), lo);
    }
    // Check FK pose tolerance and collision feasibility (fail closed on backend error)
    KinematicsOutput kin_out;
    bool coll_free = backend_.compute_kinematics(repaired, 1, kin_out, err);
    bool pose_ok = coll_free;
    if (pose_ok) {
      for (std::int32_t t = 0; t < T; ++t) {
        const float dx = kin_out.tool_positions[static_cast<std::size_t>(t * 3 + 0)] -
                         target.positions[static_cast<std::size_t>(t * 3 + 0)];
        const float dy = kin_out.tool_positions[static_cast<std::size_t>(t * 3 + 1)] -
                         target.positions[static_cast<std::size_t>(t * 3 + 1)];
        const float dz = kin_out.tool_positions[static_cast<std::size_t>(t * 3 + 2)] -
                         target.positions[static_cast<std::size_t>(t * 3 + 2)];
        const float pos_err = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!std::isfinite(pos_err) || pos_err > config_.position_tolerance) {
          pose_ok = false;
          break;
        }
        if (config_.track_orientation) {
          const float w0 = kin_out.tool_quaternions_wxyz[static_cast<std::size_t>(t * 4 + 0)];
          const float x0 = kin_out.tool_quaternions_wxyz[static_cast<std::size_t>(t * 4 + 1)];
          const float y0 = kin_out.tool_quaternions_wxyz[static_cast<std::size_t>(t * 4 + 2)];
          const float z0 = kin_out.tool_quaternions_wxyz[static_cast<std::size_t>(t * 4 + 3)];
          const float w1 = target.quaternions_wxyz[static_cast<std::size_t>(t * 4 + 0)];
          const float x1 = target.quaternions_wxyz[static_cast<std::size_t>(t * 4 + 1)];
          const float y1 = target.quaternions_wxyz[static_cast<std::size_t>(t * 4 + 2)];
          const float z1 = target.quaternions_wxyz[static_cast<std::size_t>(t * 4 + 3)];
          const float dot = std::min(1.0f, std::abs(w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1));
          const float ori_err = 2.0f * std::acos(dot);
          if (!std::isfinite(ori_err) || ori_err > config_.orientation_tolerance) {
            pose_ok = false;
            break;
          }
        }
      }
    }
    if (coll_free && pose_ok && config_.self_collision_check) {
      SelfCollisionOutput sc_out;
      if (!backend_.compute_self_collision(kin_out.robot_spheres, 1, 1.0f, SelfCollisionMode::kMax, sc_out, err) ||
          (!sc_out.distances.empty() && sc_out.distances[0] > 0.0f)) {
        coll_free = false;
      }
    }
    if (coll_free && pose_ok && scene_ != nullptr) {
      SceneCollisionOptions sc_opts;
      sc_opts.sum_distance = true;
      SceneCollisionOutput w_out;
      if (!backend_.compute_scene_collision(kin_out.robot_spheres, 1, *scene_, 1.0f, 0.0f, sc_opts, w_out, err) ||
          (!w_out.distances.empty() && w_out.distances[0] > 0.0f)) {
        coll_free = false;
      }
    }
    if (coll_free && pose_ok) {
      candidate_q = repaired;
      ok = true;
    }
  }

  if (ok) {
    for (int d = 0; d < D; ++d) {
      prev_v_[static_cast<std::size_t>(d)] =
          (candidate_q[static_cast<std::size_t>(d)] - prev_q_[static_cast<std::size_t>(d)]) / config_.optimization_dt;
    }
    prev_q_ = candidate_q;
    out.feasible = true;
  } else {
    // Hold previous feasible solution & zero velocity on infeasibility
    std::fill(prev_v_.begin(), prev_v_.end(), 0.0f);
    out.feasible = false;
  }
  out.joint_position = prev_q_;
  out.joint_velocity = prev_v_;
  return out;
}

RetargetSequenceResult MotionRetargeter::solve_sequence(const std::vector<RetargetFrameTarget>& frames) {
  reset();
  RetargetSequenceResult seq;
  seq.num_frames = static_cast<std::int32_t>(frames.size());
  seq.dof = artifact_.num_dof;
  seq.frame_feasible.reserve(frames.size());
  seq.joint_positions.reserve(frames.size() * static_cast<std::size_t>(artifact_.num_dof));
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto fr = solve_frame(frames[i]);
    seq.frame_feasible.push_back(fr.feasible ? 1u : 0u);
    seq.joint_positions.insert(seq.joint_positions.end(), fr.joint_position.begin(), fr.joint_position.end());
    if (config_.use_mpc && !fr.mpc_trajectory.empty()) {
      seq.mpc_trajectory.insert(seq.mpc_trajectory.end(), fr.mpc_trajectory.begin(), fr.mpc_trajectory.end());
    }
  }
  return seq;
}

}  // namespace vkrobo
