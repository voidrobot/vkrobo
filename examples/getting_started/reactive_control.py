# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Reactive MPC control example (1:1 port of curobo/examples/getting_started/reactive_control.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.servo import JointTargetServo
from vkrobo.types import GoalToolPose, Pose


def reactive_control_example(num_steps: int = 20) -> bool:
    config = ModelPredictiveControlCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        optimization_dt=0.025,
        interpolation_steps=4,
    )
    mpc = ModelPredictiveControl(config)
    current_state = mpc.default_joint_state
    servo = JointTargetServo(joint_limits=mpc.kinematics.get_joint_limits(), servo_dt_s=config.optimization_dt)
    servo.reset(current_state)
    mpc.setup(current_state)

    ee_link = mpc.tool_frames[0]
    ee_pose = mpc.compute_kinematics(current_state).tool_poses.get_link_pose(ee_link)
    goal_pose = Pose(position=ee_pose.position + np.array([[0.0, 0.10, 0.0]], dtype=np.float32),
                     quaternion=ee_pose.quaternion)
    mpc.update_goal_tool_poses_with_graph_seed(GoalToolPose.from_poses({ee_link: goal_pose}), current_state=current_state)

    initial_err = None
    final_err = None
    for step in range(num_steps):
        res = mpc.optimize_action_sequence(current_state)
        err = float(res.position_error.item())
        if initial_err is None:
            initial_err = err
        final_err = err
        servo.set_target(res.next_action)
        current_state = servo.step(current_state)
        assert np.all(np.isfinite(current_state.position))

    print(f"[reactive_control] PASS: steps={num_steps}, err {initial_err:.4f} -> {final_err:.4f} m")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    assert reactive_control_example(args.num_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
