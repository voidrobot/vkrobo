// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/util/joint_target_servo.py.
#include "vkrobo/joint_target_servo.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace vkrobo {
namespace {

void scale_to_limit(
    const float* values,
    const float* limits,
    float* out,
    std::int32_t batch_size,
    std::int32_t dof) noexcept {
  for (std::int32_t b = 0; b < batch_size; ++b) {
    float min_ratio = 1.0f;
    for (std::int32_t j = 0; j < dof; ++j) {
      const float v = std::abs(values[static_cast<std::size_t>(b * dof + j)]);
      const float denom = std::max(v, 1.0e-8f);
      const float ratio = limits[static_cast<std::size_t>(j)] / denom;
      if (ratio < min_ratio) min_ratio = ratio;
    }
    const float scale = std::clamp(min_ratio, 0.0f, 1.0f);
    for (std::int32_t j = 0; j < dof; ++j) {
      out[static_cast<std::size_t>(b * dof + j)] = scale * values[static_cast<std::size_t>(b * dof + j)];
    }
  }
}

void scale_to_limit_per_row(
    const float* values,
    const float* limits_batch,
    float* out,
    std::int32_t batch_size,
    std::int32_t dof) noexcept {
  for (std::int32_t b = 0; b < batch_size; ++b) {
    float min_ratio = 1.0f;
    for (std::int32_t j = 0; j < dof; ++j) {
      const std::size_t idx = static_cast<std::size_t>(b * dof + j);
      const float v = std::abs(values[idx]);
      const float denom = std::max(v, 1.0e-8f);
      const float ratio = limits_batch[idx] / denom;
      if (ratio < min_ratio) min_ratio = ratio;
    }
    const float scale = std::clamp(min_ratio, 0.0f, 1.0f);
    for (std::int32_t j = 0; j < dof; ++j) {
      const std::size_t idx = static_cast<std::size_t>(b * dof + j);
      out[idx] = scale * values[idx];
    }
  }
}

}  // namespace

JointServoLimits JointServoLimits::from_artifact(
    const RobotArtifact& artifact,
    float default_max_acceleration,
    float default_max_jerk) {
  if (!std::isfinite(default_max_acceleration) || default_max_acceleration <= 0.0f ||
      !std::isfinite(default_max_jerk) || default_max_jerk <= 0.0f) {
    throw std::invalid_argument("JointServoLimits::from_artifact: fallback accel/jerk limits must be finite > 0");
  }
  const std::int32_t D = artifact.num_dof;
  if (D <= 0 ||
      artifact.joint_position_bounds.size() != static_cast<std::size_t>(2 * D) ||
      artifact.joint_velocity_bounds.size() != static_cast<std::size_t>(2 * D)) {
    throw std::invalid_argument("JointServoLimits::from_artifact: missing position/velocity bounds");
  }
  JointServoLimits lim;
  lim.dof = D;
  lim.position_lower.assign(artifact.joint_position_bounds.begin(), artifact.joint_position_bounds.begin() + D);
  lim.position_upper.assign(artifact.joint_position_bounds.begin() + D, artifact.joint_position_bounds.end());
  lim.velocity_lower.assign(artifact.joint_velocity_bounds.begin(), artifact.joint_velocity_bounds.begin() + D);
  lim.velocity_upper.assign(artifact.joint_velocity_bounds.begin() + D, artifact.joint_velocity_bounds.end());
  if (artifact.joint_acceleration_bounds.size() == static_cast<std::size_t>(2 * D)) {
    lim.acceleration_lower.assign(artifact.joint_acceleration_bounds.begin(), artifact.joint_acceleration_bounds.begin() + D);
    lim.acceleration_upper.assign(artifact.joint_acceleration_bounds.begin() + D, artifact.joint_acceleration_bounds.end());
  } else {
    lim.acceleration_lower.assign(static_cast<std::size_t>(D), -default_max_acceleration);
    lim.acceleration_upper.assign(static_cast<std::size_t>(D), default_max_acceleration);
  }
  if (artifact.joint_jerk_bounds.size() == static_cast<std::size_t>(2 * D)) {
    lim.jerk_lower.assign(artifact.joint_jerk_bounds.begin(), artifact.joint_jerk_bounds.begin() + D);
    lim.jerk_upper.assign(artifact.joint_jerk_bounds.begin() + D, artifact.joint_jerk_bounds.end());
  } else {
    lim.jerk_lower.assign(static_cast<std::size_t>(D), -default_max_jerk);
    lim.jerk_upper.assign(static_cast<std::size_t>(D), default_max_jerk);
  }
  return lim;
}

JointTargetServo::JointTargetServo(const JointServoLimits& limits, const JointTargetServoConfig& config)
    : dof_(limits.dof), config_(config) {
  if (dof_ <= 0) throw std::invalid_argument("JointTargetServo: dof must be positive");
  if (!std::isfinite(config.servo_dt_s) || config.servo_dt_s <= 0.0f ||
      !std::isfinite(config.kp) || config.kp < 0.0f ||
      !std::isfinite(config.kd) || config.kd < 0.0f) {
    throw std::invalid_argument("JointTargetServo: invalid config");
  }
  validate_vec(limits.position_lower, dof_, "position_lower");
  validate_vec(limits.position_upper, dof_, "position_upper");
  validate_vec(limits.velocity_lower, dof_, "velocity_lower");
  validate_vec(limits.velocity_upper, dof_, "velocity_upper");
  validate_vec(limits.acceleration_lower, dof_, "acceleration_lower");
  validate_vec(limits.acceleration_upper, dof_, "acceleration_upper");
  validate_vec(limits.jerk_lower, dof_, "jerk_lower");
  validate_vec(limits.jerk_upper, dof_, "jerk_upper");

  q_min_ = limits.position_lower;
  q_max_ = limits.position_upper;
  qd_max_.resize(static_cast<std::size_t>(dof_));
  qdd_max_.resize(static_cast<std::size_t>(dof_));
  jerk_max_.resize(static_cast<std::size_t>(dof_));
  for (std::int32_t j = 0; j < dof_; ++j) {
    const auto idx = static_cast<std::size_t>(j);
    if (q_min_[idx] > q_max_[idx]) {
      throw std::invalid_argument("JointTargetServo: position_lower > position_upper");
    }
    qd_max_[idx] = std::min(std::abs(limits.velocity_lower[idx]), std::abs(limits.velocity_upper[idx]));
    qdd_max_[idx] = std::min(std::abs(limits.acceleration_lower[idx]), std::abs(limits.acceleration_upper[idx]));
    jerk_max_[idx] = std::min(std::abs(limits.jerk_lower[idx]), std::abs(limits.jerk_upper[idx]));
    if (!(qd_max_[idx] > 0.0f) || !(qdd_max_[idx] > 0.0f) || !(jerk_max_[idx] > 0.0f)) {
      throw std::invalid_argument("JointTargetServo: velocity/acceleration/jerk limits must be positive");
    }
  }
}

void JointTargetServo::validate_vec(
    const std::vector<float>& v, std::int32_t expected, const char* name) const {
  if (static_cast<std::int32_t>(v.size()) != expected) {
    throw std::invalid_argument(std::string("JointTargetServo: size mismatch for ") + name);
  }
  for (float x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(std::string("JointTargetServo: non-finite value in ") + name);
    }
  }
}

std::int32_t JointTargetServo::batch_size() const {
  if (!has_cmd_) throw std::logic_error("JointTargetServo: command state not initialized");
  return batch_size_;
}

void JointTargetServo::reset(const JointServoState& command_state) {
  if (command_state.batch_size <= 0 || command_state.dof != dof_) {
    throw std::invalid_argument("JointTargetServo::reset: invalid batch_size or dof");
  }
  const std::int32_t n = command_state.batch_size * dof_;
  validate_vec(command_state.position, n, "reset.position");
  if (command_state.has_velocity) {
    validate_vec(command_state.velocity, n, "reset.velocity");
  }
  batch_size_ = command_state.batch_size;
  q_cmd_ = command_state.position;
  qd_cmd_ = command_state.has_velocity ? command_state.velocity : std::vector<float>(static_cast<std::size_t>(n), 0.0f);
  qdd_cmd_.assign(static_cast<std::size_t>(n), 0.0f);
  jerk_cmd_.assign(static_cast<std::size_t>(n), 0.0f);
  q_target_ = q_cmd_;
  qd_target_ = qd_cmd_;
  target_has_velocity_ = command_state.has_velocity;
  has_cmd_ = true;
  has_target_ = true;
}

void JointTargetServo::set_target(const JointServoState& target_state) {
  if (target_state.batch_size <= 0 || target_state.dof != dof_) {
    throw std::invalid_argument("JointTargetServo::set_target: invalid batch_size or dof");
  }
  if ((has_cmd_ || has_target_) && target_state.batch_size != batch_size_) {
    throw std::invalid_argument("JointTargetServo::set_target: batch_size mismatch");
  }
  const std::int32_t n = target_state.batch_size * dof_;
  validate_vec(target_state.position, n, "target.position");
  if (target_state.has_velocity) {
    validate_vec(target_state.velocity, n, "target.velocity");
  }
  batch_size_ = target_state.batch_size;
  q_target_ = target_state.position;
  qd_target_ = target_state.has_velocity ? target_state.velocity : std::vector<float>(static_cast<std::size_t>(n), 0.0f);
  target_has_velocity_ = target_state.has_velocity;
  has_target_ = true;
}

JointServoState JointTargetServo::step(const JointServoState& measured_state) {
  if (!has_target_) throw std::logic_error("JointTargetServo::step: call set_target or reset first");
  if (measured_state.batch_size != batch_size_ || measured_state.dof != dof_ || !measured_state.has_velocity) {
    throw std::invalid_argument("JointTargetServo::step: measured_state requires matching batch/dof and velocity");
  }
  const std::int32_t n = batch_size_ * dof_;
  validate_vec(measured_state.position, n, "measured.position");
  validate_vec(measured_state.velocity, n, "measured.velocity");

  // Lazy initialization from clamped measured state (joint_target_servo.py:363-376)
  if (!has_cmd_) {
    q_cmd_.resize(static_cast<std::size_t>(n));
    for (std::int32_t b = 0; b < batch_size_; ++b) {
      for (std::int32_t j = 0; j < dof_; ++j) {
        const auto idx = static_cast<std::size_t>(b * dof_ + j);
        q_cmd_[idx] = std::clamp(measured_state.position[idx], q_min_[static_cast<std::size_t>(j)],
                                 q_max_[static_cast<std::size_t>(j)]);
      }
    }
    qd_cmd_ = measured_state.velocity;
    qdd_cmd_.assign(static_cast<std::size_t>(n), 0.0f);
    jerk_cmd_.assign(static_cast<std::size_t>(n), 0.0f);
    has_cmd_ = true;
  }

  const float dt = config_.servo_dt_s;
  std::vector<float> q_err(static_cast<std::size_t>(n));
  std::vector<float> qd_des(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    q_err[idx] = q_target_[idx] - measured_state.position[idx];
    qd_des[idx] = qd_target_[idx] + config_.kp * q_err[idx] - config_.kd * measured_state.velocity[idx];
  }

  // Position-only stopping limit (joint_target_servo.py:391-392, 448-459)
  if (!target_has_velocity_) {
    std::vector<float> qd_stop(static_cast<std::size_t>(n));
    for (std::int32_t b = 0; b < batch_size_; ++b) {
      for (std::int32_t j = 0; j < dof_; ++j) {
        const auto idx = static_cast<std::size_t>(b * dof_ + j);
        qd_stop[idx] = std::sqrt(std::max(2.0f * qdd_max_[static_cast<std::size_t>(j)] * std::abs(q_err[idx]), 0.0f));
      }
    }
    scale_to_limit_per_row(qd_des.data(), qd_stop.data(), qd_des.data(), batch_size_, dof_);
  }

  // Velocity -> Acceleration -> Jerk limiting (joint_target_servo.py:461-481)
  scale_to_limit(qd_des.data(), qd_max_.data(), qd_des.data(), batch_size_, dof_);

  std::vector<float> qdd_des(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    qdd_des[idx] = (qd_des[idx] - qd_cmd_[idx]) / dt;
  }
  scale_to_limit(qdd_des.data(), qdd_max_.data(), qdd_des.data(), batch_size_, dof_);

  std::vector<float> jerk_des(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    jerk_des[idx] = (qdd_des[idx] - qdd_cmd_[idx]) / dt;
  }
  scale_to_limit(jerk_des.data(), jerk_max_.data(), jerk_des.data(), batch_size_, dof_);

  std::vector<float> qd_lim(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    const float qdd_lim = qdd_cmd_[idx] + dt * jerk_des[idx];
    qd_lim[idx] = qd_cmd_[idx] + dt * qdd_lim;
  }

  // Uniform position-boundary scaling (joint_target_servo.py:483-507)
  std::vector<float> q_next(static_cast<std::size_t>(n));
  std::vector<std::uint8_t> clamped(static_cast<std::size_t>(n), 0u);
  for (std::int32_t b = 0; b < batch_size_; ++b) {
    float row_scale = 1.0f;
    for (std::int32_t j = 0; j < dof_; ++j) {
      const auto idx = static_cast<std::size_t>(b * dof_ + j);
      const float dq = dt * qd_lim[idx];
      const float q_cand = q_cmd_[idx] + dq;
      const float lo = q_min_[static_cast<std::size_t>(j)];
      const float hi = q_max_[static_cast<std::size_t>(j)];
      if (q_cand > hi) {
        clamped[idx] = 1u;
        const float r = (hi - q_cmd_[idx]) / std::max(dq, 1.0e-8f);
        if (r < row_scale) row_scale = r;
      } else if (q_cand < lo) {
        clamped[idx] = 1u;
        const float r = (lo - q_cmd_[idx]) / std::min(dq, -1.0e-8f);
        if (r < row_scale) row_scale = r;
      }
    }
    row_scale = std::clamp(row_scale, 0.0f, 1.0f);
    for (std::int32_t j = 0; j < dof_; ++j) {
      const auto idx = static_cast<std::size_t>(b * dof_ + j);
      q_next[idx] = q_cmd_[idx] + row_scale * (dt * qd_lim[idx]);
    }
  }

  // Post-clamp derivatives & clamped-joint-only zeroing (joint_target_servo.py:399-409)
  std::vector<float> qd_next(static_cast<std::size_t>(n));
  std::vector<float> qdd_next(static_cast<std::size_t>(n));
  std::vector<float> jerk_next(static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    if (clamped[idx] != 0u) {
      qd_next[idx] = 0.0f;
      qdd_next[idx] = 0.0f;
      jerk_next[idx] = 0.0f;
    } else {
      qd_next[idx] = (q_next[idx] - q_cmd_[idx]) / dt;
      qdd_next[idx] = (qd_next[idx] - qd_cmd_[idx]) / dt;
      jerk_next[idx] = (qdd_next[idx] - qdd_cmd_[idx]) / dt;
    }
  }

  q_cmd_ = std::move(q_next);
  qd_cmd_ = std::move(qd_next);
  qdd_cmd_ = std::move(qdd_next);
  jerk_cmd_ = std::move(jerk_next);
  return command_state();
}

JointServoState JointTargetServo::command_state() const {
  if (!has_cmd_) throw std::logic_error("JointTargetServo: command state not initialized");
  JointServoState out;
  out.batch_size = batch_size_;
  out.dof = dof_;
  out.position = q_cmd_;
  out.velocity = qd_cmd_;
  out.acceleration = qdd_cmd_;
  out.jerk = jerk_cmd_;
  out.has_velocity = true;
  return out;
}

}  // namespace vkrobo
