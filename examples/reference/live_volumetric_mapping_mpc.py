# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Live volumetric mapping + MPC example (1:1 port of curobo/examples/reference/live_volumetric_mapping_mpc.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.perception import FilterDepth, Mapper, MapperCfg
from vkrobo.scene import Scene
from vkrobo.servo import JointTargetServo
from vkrobo.types import CameraObservation, GoalToolPose, Pose


def live_volumetric_mapping_mpc_example() -> bool:
    mcfg = MapperCfg(
        voxel_size=0.05,
        extent_meters_xyz=(1.2, 1.2, 1.2),
        truncation_distance=0.15,
        esdf_voxel_size=0.05,
        grid_center=(0.6, 0.0, 0.5),
    )
    mapper = Mapper(mcfg)
    filt = FilterDepth(image_shape=(24, 24), depth_minimum_distance=0.1, depth_maximum_distance=3.0)
    depth = np.full((24, 24), 0.9, dtype=np.float32)
    intr = np.array([[25.0, 0.0, 12.0], [0.0, 25.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    f_depth, _ = filt(depth)
    mapper.integrate(camera_observation=CameraObservation(
        depth_image=f_depth, intrinsics=intr, pose=Pose.from_list([0.0, 0.0, 0.5, 1, 0, 0, 0])
    ))
    voxel_grid = mapper.compute_esdf()

    mpc_cfg = ModelPredictiveControlCfg.create(
        robot="franka.yml",
        scene_model=Scene(voxel=[voxel_grid]),
        optimization_dt=0.025,
        interpolation_steps=4,
    )
    mpc = ModelPredictiveControl(mpc_cfg)
    cur = mpc.default_joint_state
    servo = JointTargetServo(mpc.kinematics.get_joint_limits(), servo_dt_s=0.025)
    servo.reset(cur)
    mpc.setup(cur)

    ee = mpc.tool_frames[0]
    p0 = mpc.compute_kinematics(cur).tool_poses.get_link_pose(ee)
    goal = Pose(position=p0.position + np.array([[0.0, 0.05, 0.0]], dtype=np.float32), quaternion=p0.quaternion)
    mpc.update_goal_tool_poses(GoalToolPose.from_poses({ee: goal}), run_ik=True, current_state=cur)
    for _ in range(5):
        res = mpc.optimize_action_sequence(cur)
        servo.set_target(res.next_action)
        cur = servo.step(cur)
        assert np.all(np.isfinite(cur.position))

    print("[live_volumetric_mapping_mpc] PASS: ESDF -> MPC 5-step loop completed")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert live_volumetric_mapping_mpc_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
