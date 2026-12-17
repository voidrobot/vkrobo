# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-seed inverse kinematics example (1:1 port of curobo/examples/getting_started/inverse_kinematics.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.scene import Cuboid, Scene
from vkrobo.servo import JointTargetServo
from vkrobo.types import GoalToolPose, JointState, Pose


def single_ik_example() -> bool:
    config = InverseKinematicsCfg.create(robot="franka.yml", num_seeds=32)
    ik = InverseKinematics(config)
    target_link = ik.tool_frames[0]
    fk0 = ik.compute_kinematics(ik.default_joint_state).tool_poses.get_link_pose(target_link)
    goal_pose = Pose(position=fk0.position + np.array([[0.05, 0.0, -0.05]], dtype=np.float32),
                     quaternion=fk0.quaternion)
    result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}, num_goalset=1))
    assert bool(result.success.item()), f"Single IK failed: pos_err={result.position_error}"
    print(f"[inverse_kinematics] Single IK PASS: pos_err={result.position_error.item()*1000:.3f} mm")
    return True


def batched_ik_example() -> bool:
    n_poses = 16
    config = InverseKinematicsCfg.create(robot="franka.yml", num_seeds=32, max_batch_size=n_poses)
    ik = InverseKinematics(config)
    target_link = ik.tool_frames[0]
    rng = np.random.default_rng(7)
    q_rand = ik.default_joint_position[None, :] + rng.uniform(-0.25, 0.25, size=(n_poses, ik.action_dim)).astype(np.float32)
    fk = ik.compute_kinematics(JointState.from_position(q_rand, joint_names=ik.joint_names))
    goal_pose = fk.tool_poses.get_link_pose(target_link)
    result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}, num_goalset=1))
    solved = int(np.sum(result.success))
    assert solved >= int(0.8 * n_poses), f"Batched IK solved only {solved}/{n_poses}"
    print(f"[inverse_kinematics] Batched IK PASS: {solved}/{n_poses} solved")
    return True


def collision_free_ik_example() -> bool:
    config = InverseKinematicsCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        self_collision_check=True,
        num_seeds=32,
    )
    ik = InverseKinematics(config)
    target_link = ik.tool_frames[0]
    fk0 = ik.compute_kinematics(ik.default_joint_state).tool_poses.get_link_pose(target_link)
    goal = GoalToolPose.from_poses({target_link: fk0}, num_goalset=1)
    res1 = ik.solve_pose(goal)
    assert bool(res1.success.item())

    # Runtime world update + JointTargetServo smoke
    new_obs = Cuboid(name="box_1", pose=[0.8, 0.4, 0.3, 1.0, 0.0, 0.0, 0.0], dims=[0.1, 0.3, 0.2])
    ik.update_world(Scene(cuboid=[new_obs]))
    res2 = ik.solve_pose(goal)
    assert bool(res2.success.item())

    servo = JointTargetServo(joint_limits=ik.kinematics.get_joint_limits(), servo_dt_s=0.02)
    servo.reset(ik.default_joint_state)
    servo.set_target(res2.js_solution)
    cmd = servo.step(ik.default_joint_state)
    assert np.all(np.isfinite(cmd.position))
    print("[inverse_kinematics] Collision-Free + Dynamic Scene + Servo PASS")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "batch", "collision_free", "all"], default="all")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test or args.mode in ("single", "all"):
        assert single_ik_example()
    if args.test or args.mode in ("batch", "all"):
        assert batched_ik_example()
    if args.test or args.mode in ("collision_free", "all"):
        assert collision_free_ik_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
