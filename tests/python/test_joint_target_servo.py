# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""JointTargetServo unit tests (1:1 port of test_joint_target_servo.py)."""

from __future__ import annotations

import numpy as np
import pytest

from vkrobo.kinematics import KinematicsCfg
from vkrobo.servo import JointTargetServo
from vkrobo.types import JointState


def test_joint_target_servo_converges_within_limits() -> None:
    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
    limits = kin_cfg.get_joint_limits()
    servo = JointTargetServo(joint_limits=limits, servo_dt_s=0.02, kp=8.0, kd=0.1)
    dof = servo.dof
    assert dof == 7

    q_def = np.asarray(kin_cfg.artifact.default_joint_position, dtype=np.float32)
    q0 = JointState.from_position(q_def[None, :], joint_names=limits.joint_names)
    q_tgt_arr = np.clip(q_def + 0.15, limits.position[0] + 0.05, limits.position[1] - 0.05).astype(np.float32)
    q_target = JointState.from_position(q_tgt_arr[None, :], joint_names=limits.joint_names)
    servo.reset(q0)
    servo.set_target(q_target)

    cur = q0
    for _ in range(150):
        cur = servo.step(cur)
        assert np.all(cur.position >= limits.position[0] - 1e-4)
        assert np.all(cur.position <= limits.position[1] + 1e-4)
        assert np.all(np.abs(cur.velocity) <= limits.velocity[1] + 1e-3)

    assert np.allclose(cur.position, q_target.position, atol=2e-2)
    cmd = servo.command_state()
    assert cmd.position.shape == (1, dof)
