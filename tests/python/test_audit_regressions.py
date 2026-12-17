# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Round 1 blind audit findings (C++ binding bounds, API parity, state transitions)."""

from __future__ import annotations

import numpy as np
import pytest

from vkrobo._native import create_backend, load_robot_artifact_auto, native
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.perception import RobotSegmenter
from vkrobo.scene import Mesh
from vkrobo.sphere_fit import fit_spheres_to_mesh
from vkrobo.types import CameraObservation, GoalToolPose, Pose, SequenceGoalToolPose


def test_sequence_goal_tool_pose_get_frame_shapes() -> None:
    # 3D [F, L, 3]
    s3 = SequenceGoalToolPose(["ee"], np.zeros((4, 1, 3), dtype=np.float32),
                              np.tile([1, 0, 0, 0], (4, 1, 1)).astype(np.float32))
    f3 = s3.get_frame(2)
    assert f3.position.shape == (1, 1, 1, 1, 3)

    # 4D [F, B, L, 3]
    s4 = SequenceGoalToolPose(["ee1", "ee2"], np.zeros((4, 3, 2, 3), dtype=np.float32),
                              np.tile([1, 0, 0, 0], (4, 3, 2, 1)).astype(np.float32))
    f4 = s4.get_frame(1)
    assert f4.position.shape == (3, 1, 2, 1, 3)

    # 5D [F, B, L, G, 3]
    s5 = SequenceGoalToolPose(["ee1", "ee2"], np.zeros((4, 2, 2, 5, 3), dtype=np.float32),
                              np.tile([1, 0, 0, 0], (4, 2, 2, 5, 1)).astype(np.float32))
    f5 = s5.get_frame(0)
    assert f5.position.shape == (2, 1, 2, 5, 3)


def test_mpc_run_ik_false_after_setup_does_not_crash() -> None:
    mpc = ModelPredictiveControl(ModelPredictiveControlCfg.create(robot="franka.yml"))
    cur = mpc.default_joint_state
    mpc.setup(cur)
    ee = mpc.tool_frames[0]
    p0 = mpc.compute_kinematics(cur).tool_poses.get_link_pose(ee)
    goal = Pose(position=p0.position + np.array([[0.0, 0.05, 0.0]], dtype=np.float32), quaternion=p0.quaternion)
    assert mpc.update_goal_tool_poses(GoalToolPose.from_poses({ee: goal}), run_ik=False)
    res = mpc.optimize_action_sequence(cur)
    assert np.all(np.isfinite(res.next_action.position))
    # Subsequent update_cartesian_target fast path
    goal2 = Pose(position=p0.position + np.array([[0.0, 0.08, 0.0]], dtype=np.float32), quaternion=p0.quaternion)
    assert mpc.update_goal_tool_poses(GoalToolPose.from_poses({ee: goal2}), run_ik=False)
    res2 = mpc.optimize_action_sequence(cur)
    assert np.all(np.isfinite(res2.next_action.position))


def test_robot_segmenter_from_robot_file_and_depth_mask() -> None:
    seg = RobotSegmenter.from_robot_file("franka.yml", distance_threshold=0.05)
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml"))
    depth = np.full((16, 16), 1.0, dtype=np.float32)
    intr = np.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    obs = CameraObservation(depth_image=depth, intrinsics=intr, pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]))
    mask, filtered = seg.get_robot_mask(obs, kin.default_joint_state)
    assert mask.shape == (16, 16) and mask.dtype == bool
    assert filtered.shape == (16, 16) and filtered.dtype == np.float32
    pts = seg.get_pointcloud_from_depth(obs)
    assert pts.shape == (256, 3)


def test_ik_multi_goalset_and_return_seeds() -> None:
    ik = InverseKinematics(InverseKinematicsCfg.create(robot="franka.yml", num_seeds=16, max_goalset=2))
    fk = ik.compute_kinematics(ik.default_joint_state).tool_poses
    pos = np.repeat(fk.position[:, :, :, None, :], 2, axis=3)
    quat = np.repeat(fk.quaternion[:, :, :, None, :], 2, axis=3)
    goal = GoalToolPose(ik.tool_frames, pos, quat)
    res = ik.solve_pose(goal, return_seeds=2)
    assert res.solution.shape == (1, 2, 7)
    assert res.success.shape == (1, 2)
    assert bool(np.any(res.success))


def test_cpp_binding_input_validation_guards() -> None:
    art = load_robot_artifact_auto("franka.yml")
    bk = create_backend(art, "cpu")
    with pytest.raises(ValueError):
        bk.compute_crba_forward(np.zeros((3,), dtype=np.float32))
    with pytest.raises(ValueError):
        bk.compute_rnea_forward(np.zeros((7,), dtype=np.float32), np.zeros((5,), dtype=np.float32), np.zeros((7,), dtype=np.float32))

    mp = native.MotionPlanner(bk)
    mpc = native.MpcController(mp)
    with pytest.raises(ValueError):
        mpc.reset(np.zeros((3,), dtype=np.float32), np.zeros((16, 7), dtype=np.float32))
    with pytest.raises(ValueError):
        mpc.step(np.zeros((3,), dtype=np.float32), np.zeros((7,), dtype=np.float32),
                 np.zeros((7,), dtype=np.float32), np.zeros((7,), dtype=np.float32), 1)

    v = np.array([
        [-0.05, -0.05, -0.05], [0.05, -0.05, -0.05], [0.05, 0.05, -0.05], [-0.05, 0.05, -0.05],
        [-0.05, -0.05, 0.05], [0.05, -0.05, 0.05], [0.05, 0.05, 0.05], [-0.05, 0.05, 0.05],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    res_auto = fit_spheres_to_mesh(Mesh(name="c", vertices=v, faces=f), num_spheres=None, sphere_density=1.0)
    assert res_auto.num_spheres > 0
