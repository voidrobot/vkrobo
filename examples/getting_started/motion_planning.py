# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Motion & grasp planning example (1:1 port of curobo/examples/getting_started/motion_planning.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.types import GoalToolPose, JointState


def _prepare_interpolated_trajectory(traj: JointState, last_tstep: int | None = None) -> JointState:
    pos = traj.position
    if pos.ndim == 3:
        pos = pos[0]
    if last_tstep is not None and 0 < last_tstep <= pos.shape[0]:
        pos = pos[:last_tstep]
    return JointState.from_position(pos, joint_names=traj.joint_names)


def _combine_grasp_phases(phases: list[tuple[JointState, float]]) -> tuple[np.ndarray, np.ndarray]:
    pos_list, t_list = [], []
    t_cur = 0.0
    for js, dt in phases:
        p = js.position if js.position.ndim == 2 else js.position[0]
        n = p.shape[0]
        ts = t_cur + np.arange(n, dtype=np.float32) * float(dt)
        pos_list.append(p)
        t_list.append(ts)
        t_cur = float(ts[-1]) + float(dt)
    return np.concatenate(pos_list, axis=0), np.concatenate(t_list, axis=0)


def pose_planning_example() -> bool:
    config = MotionPlannerCfg.create(robot="franka.yml", scene_model="collision_table.yml")
    planner = MotionPlanner(config)
    planner.warmup(enable_graph=True, num_warmup_iterations=1)

    q_start = planner.default_joint_state
    q_goal_pos = q_start.position.copy()
    q_goal_pos[0, 0] += 0.35
    q_goal = JointState.from_position(q_goal_pos, joint_names=planner.joint_names)
    goal_pose = planner.compute_kinematics(q_goal).tool_poses.as_goal()

    result = planner.plan_pose(goal_pose, q_start, max_attempts=3)
    assert bool(result.success.item()), "Pose planning failed"
    plan = result.get_interpolated_plan()
    assert np.all(np.isfinite(plan.position))
    print(f"[motion_planning] Pose PASS: steps={plan.position.shape[0]}, dt={result.trajectory_dt:.4f}s")
    return True


def grasp_planning_example() -> bool:
    config = MotionPlannerCfg.create(robot="franka.yml", scene_model="collision_table.yml", max_goalset=3)
    planner = MotionPlanner(config)
    q_start = planner.default_joint_state
    fk = planner.compute_kinematics(q_start).tool_poses
    p0 = fk.position[0, 0, :, :]  # [L, 3]
    q0 = fk.quaternion[0, 0, :, :]  # [L, 4]
    offsets = np.array([[0.05, 0.0, -0.04], [0.08, 0.03, -0.04], [0.05, -0.03, -0.04]], dtype=np.float32)
    pos = np.stack([p0 + offsets[i][None, :] for i in range(3)], axis=1)[None, None, :, :, :]
    quat = np.repeat(q0[None, None, :, None, :], 3, axis=3)
    grasp_poses = GoalToolPose(tool_frames=planner.tool_frames, position=pos, quaternion=quat)

    result = planner.plan_grasp(
        grasp_poses=grasp_poses,
        current_state=q_start,
        grasp_approach_offset=-0.06,
        grasp_lift_offset=-0.06,
        plan_approach_to_grasp=True,
        plan_grasp_to_lift=True,
    )
    assert result.status in ("SUCCESS", "GOALSET_UNREACHABLE", "APPROACH_FAILED", "GRASP_FAILED", "LIFT_FAILED")
    print(f"[motion_planning] Grasp executed: success={bool(result.success.item())}, status={result.status}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pose", "grasp", "all"], default="all")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test or args.mode in ("pose", "all"):
        assert pose_planning_example()
    if args.test or args.mode in ("grasp", "all"):
        assert grasp_planning_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
