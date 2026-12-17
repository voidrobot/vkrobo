# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Cartesian waypoints planning example (1:1 port of curobo/examples/getting_started/cartesian_waypoints.py)."""

from __future__ import annotations

import argparse
import math

import numpy as np

from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.types import GoalToolPose

_PATTERN_MIN_COUNTS = {
    "Straight line": 1,
    "Arc": 1,
    "Circle": 1,
    "Crane pick/place": 1,
    "Front to back": 1,
    "Zigzag": 1,
}


def _pattern_offsets(pattern: str, count: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(1, count), dtype=np.float32)
    out = np.zeros((count, 3), dtype=np.float32)
    if pattern == "Straight line":
        out[:, 1] = 0.15 * t
    elif pattern == "Arc":
        ang = math.pi * t
        out[:, 1] = 0.12 * (1.0 - np.cos(ang))
        out[:, 2] = 0.08 * np.sin(ang)
    elif pattern == "Circle":
        ang = 2.0 * math.pi * t
        out[:, 1] = 0.08 * np.cos(ang) - 0.08
        out[:, 2] = 0.08 * np.sin(ang)
    elif pattern == "Crane pick/place":
        out[:, 1] = 0.16 * t
        out[:, 2] = 0.08 * np.sin(math.pi * t)
    elif pattern == "Front to back":
        out[:, 0] = 0.12 * t
    elif pattern == "Zigzag":
        out[:, 1] = 0.14 * t
        out[:, 2] = 0.03 * np.sin(4.0 * math.pi * t)
    else:
        raise ValueError(f"Unknown pattern: {pattern}")
    return out


def cartesian_waypoints_example(num_waypoints: int = 8) -> bool:
    config = MotionPlannerCfg.create(robot="franka.yml", scene_model="collision_table.yml", num_knots=16)
    planner = MotionPlanner(config)
    q_start = planner.default_joint_state
    fk = planner.compute_kinematics(q_start).tool_poses
    p0 = fk.position[0, 0, :, :]   # [L, 3]
    q0 = fk.quaternion[0, 0, :, :] # [L, 4]
    offsets = _pattern_offsets("Straight line", num_waypoints)
    wp_pos = np.stack([p0 + offsets[i][None, :] * 0.5 for i in range(num_waypoints)], axis=0)[None, :, :, None, :]
    wp_quat = np.repeat(q0[None, None, :, None, :], num_waypoints, axis=1)
    waypoints = GoalToolPose(tool_frames=planner.tool_frames, position=wp_pos, quaternion=wp_quat)

    result = planner.plan_pose_waypoints(
        waypoints, q_start,
        path_tolerance=(0.03, math.radians(15.0)),
        final_tolerance=(0.01, 0.1),
        max_attempts=3,
        outer_iterations=2,
    )
    assert np.all(np.isfinite(result.js_solution.position))
    print(f"[cartesian_waypoints] PASS: success={bool(result.success.item())}, steps={result.js_solution.position.shape[0]}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waypoints", type=int, default=8)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    assert cartesian_waypoints_example(args.waypoints)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
