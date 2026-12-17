# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics example (1:1 port of curobo/examples/getting_started/forward_kinematics.py)."""

from __future__ import annotations

import argparse
import time

import numpy as np

from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.types import JointState


def forward_kinematics_example() -> bool:
    config = KinematicsCfg.from_robot_yaml_file("franka.yml")
    robot = Kinematics(config)
    dof = robot.get_dof()
    ee_link = robot.tool_frames[0]

    # 1. Single FK
    q = np.zeros((1, dof), dtype=np.float32)
    state = robot.compute_kinematics(JointState.from_position(q, joint_names=robot.joint_names))
    ee_pose = state.tool_poses.get_link_pose(ee_link)
    assert np.all(np.isfinite(ee_pose.position))
    assert np.all(np.isfinite(ee_pose.quaternion))

    # 2. Batched FK (1000 poses)
    rng = np.random.default_rng(42)
    q_batch = rng.uniform(-0.5, 0.5, size=(1000, dof)).astype(np.float32)
    t0 = time.perf_counter()
    state_batch = robot.compute_kinematics(JointState.from_position(q_batch, joint_names=robot.joint_names))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert state_batch.tool_poses.position.shape == (1000, 1, len(robot.tool_frames), 3)

    # 3. Analytic Jacobian gradient check (replaces torch.autograd loss.backward)
    target_pos = np.array([[0.4, 0.0, 0.5]], dtype=np.float32)
    err = ee_pose.position - target_pos  # [1, 3]
    jac_lin = state.tool_jacobians[0, 0, 0, :3, :]  # [3, dof]
    grad_q = 2.0 * (err[0] @ jac_lin)
    assert grad_q.shape == (dof,) and np.all(np.isfinite(grad_q))
    print(f"[forward_kinematics] PASS: batch=1000 in {elapsed_ms:.2f} ms, |grad_q|={np.linalg.norm(grad_q):.4f}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert forward_kinematics_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
