// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 curobo/_src/util/joint_target_servo.py.
#pragma once

#include <cstdint>
#include <vector>

#include "vkrobo/artifact.h"

namespace vkrobo {

struct JointServoLimits {
  std::int32_t dof = 0;
  std::vector<float> position_lower;      // [dof]
  std::vector<float> position_upper;      // [dof]
  std::vector<float> velocity_lower;      // [dof]
  std::vector<float> velocity_upper;      // [dof]
  std::vector<float> acceleration_lower;  // [dof]
  std::vector<float> acceleration_upper;  // [dof]
  std::vector<float> jerk_lower;          // [dof]
  std::vector<float> jerk_upper;          // [dof]

  static JointServoLimits from_artifact(
      const RobotArtifact& artifact,
      float default_max_acceleration = 15.0f,
      float default_max_jerk = 500.0f);
};

struct JointTargetServoConfig {
  float servo_dt_s = 0.02f;
  float kp = 8.0f;
  float kd = 0.1f;
};

struct JointServoState {
  std::int32_t batch_size = 1;
  std::int32_t dof = 0;
  std::vector<float> position;      // [batch_size * dof]
  std::vector<float> velocity;      // [batch_size * dof] (optional for target)
  std::vector<float> acceleration;  // [batch_size * dof]
  std::vector<float> jerk;          // [batch_size * dof]
  bool has_velocity = false;
};

// Direction-preserving, limit-safe joint-space target servo
// (1:1 port of cuRobo v0.9.0 JointTargetServo).
class JointTargetServo final {
 public:
  JointTargetServo(const JointServoLimits& limits, const JointTargetServoConfig& config = {});

  std::int32_t dof() const noexcept { return dof_; }
  std::int32_t batch_size() const;
  bool initialized() const noexcept { return has_cmd_; }

  void reset(const JointServoState& command_state);
  void set_target(const JointServoState& target_state);
  JointServoState step(const JointServoState& measured_state);
  JointServoState command_state() const;

 private:
  void validate_vec(const std::vector<float>& v, std::int32_t expected, const char* name) const;

  std::int32_t dof_ = 0;
  std::int32_t batch_size_ = 0;
  JointTargetServoConfig config_{};

  std::vector<float> q_min_;
  std::vector<float> q_max_;
  std::vector<float> qd_max_;
  std::vector<float> qdd_max_;
  std::vector<float> jerk_max_;

  bool has_cmd_ = false;
  bool has_target_ = false;
  bool target_has_velocity_ = false;

  std::vector<float> q_cmd_;
  std::vector<float> qd_cmd_;
  std::vector<float> qdd_cmd_;
  std::vector<float> jerk_cmd_;
  std::vector<float> q_target_;
  std::vector<float> qd_target_;
};

}  // namespace vkrobo
