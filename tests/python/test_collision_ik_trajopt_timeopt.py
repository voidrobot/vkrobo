# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Collision, IK, TrajOpt, TimeOpt, and DLPack tests (_src/collision, _src/solver, _src/trajectory)."""

from __future__ import annotations

import numpy as np
import pytest

from vkrobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.kinematics import KinematicsCfg
from vkrobo.scene import Cuboid, Scene
from vkrobo.trajectory_optimizer import TrajectoryOptimizer, TrajectoryOptimizerCfg
from vkrobo.trajectory_timeopt import TrajectoryTimeOpt, TrajectoryTimeOptCfg
from vkrobo.types import DeviceCfg, GoalToolPose, JointState


def test_collision_checker_self_and_scene() -> None:
    cfg = RobotCollisionCheckerCfg.load_from_config(robot_config="franka.yml", scene_model="collision_table.yml")
    cc = RobotCollisionChecker(cfg)
    q = cc.kinematics.default_joint_position[None, :]
    w_d, s_d = cc.get_scene_self_collision_distance_from_joints(q)
    assert w_d.shape == (1,) and s_d.shape == (1,)
    assert np.all(np.isfinite(w_d)) and np.all(np.isfinite(s_d))
    valid = cc.validate(q)
    assert valid.dtype == bool

    # Adding obstacle directly on robot base increases collision distance
    cc.update_world(Scene(cuboid=[Cuboid(name="hit", dims=[2.0, 2.0, 2.0], pose=[0, 0, 0.5, 1, 0, 0, 0])]))
    w_hit, _ = cc.get_scene_self_collision_distance_from_joints(q)
    assert float(w_hit[0]) > 0.0


@pytest.mark.parametrize("backend", ["cpu", "vulkan"])
def test_ik_single_and_goalset(backend: str) -> None:
    cfg = InverseKinematicsCfg.create(
        robot="franka.yml",
        num_seeds=32,
        device_cfg=DeviceCfg(device=backend),
    )
    ik = InverseKinematics(cfg)
    q0 = ik.default_joint_state
    fk = ik.compute_kinematics(q0).tool_poses.as_goal()
    res = ik.solve_pose(fk, current_state=q0)
    assert bool(res.success.item())
    assert float(res.position_error.item()) < 5e-3


def test_trajopt_cspace_and_pose() -> None:
    cfg = TrajectoryOptimizerCfg.create(robot="franka.yml", scene_model="collision_table.yml", num_seeds=4)
    to = TrajectoryOptimizer(cfg)
    q0 = to.default_joint_state
    q1 = JointState.from_position(q0.position + np.array([[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                                  joint_names=to.joint_names)
    res_c = to.solve_cspace(q1, q0)
    assert bool(res_c.success.item())
    assert float(res_c.motion_time().item()) > 0.0

    goal = to.compute_kinematics(q1).tool_poses.as_goal()
    res_p = to.solve_pose(goal, q0)
    assert bool(res_p.success.item())


def test_standalone_timeopt() -> None:
    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
    cfg = TrajectoryTimeOptCfg(robot=kin_cfg, batch_size=1, n_knots=16)
    to = TrajectoryTimeOpt(cfg)
    q0 = np.asarray(kin_cfg.artifact.default_joint_position, dtype=np.float32)
    q1 = q0.copy()
    q1[0] += 0.3
    knots = np.linspace(q0, q1, 16, dtype=np.float32)[None, :, :]
    res = to.timeopt(knots, q0, q1)
    assert res.duration.shape == (1,)
    assert float(res.duration[0]) > 0.0
    assert np.all(np.isfinite(res.joint_state.position))


def test_dlpack_buffer_protocol_acceptance() -> None:
    arr = np.zeros((1, 7), dtype=np.float32)

    class _DlPackWrapper:
        def __dlpack__(self, stream=None):
            return arr.__dlpack__(stream=stream)

        def __dlpack_device__(self):
            return arr.__dlpack_device__()

    js = JointState.from_position(_DlPackWrapper())
    assert js.position.shape == (1, 7) and js.position.dtype == np.float32
