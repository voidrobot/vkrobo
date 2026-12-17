# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Robot 6D pose calibration example (1:1 port of curobo/examples/reference/robot_pose_calibration.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.perception import DetectorCfg, PoseDetector, RobotMesh, SDFDetectorCfg, SDFPoseDetector
from vkrobo.types import Pose


def robot_pose_calibration_example() -> bool:
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", load_tool_frames_with_mesh=True))
    q = kin.default_joint_position
    robot_mesh = RobotMesh.from_kinematics(kin)
    robot_mesh.update(q)
    assert robot_mesh.n_vertices > 0 and robot_mesh.n_faces > 0

    gt_pose = Pose.from_list([0.12, -0.08, 0.05, 0.9961947, 0.0, 0.0, 0.0871557])
    pts_base = robot_mesh.sample_surface_points(400, seed=7)
    rng = np.random.default_rng(7)
    obs_pts = gt_pose.transform_points(pts_base) + rng.normal(0.0, 0.001, size=pts_base.shape).astype(np.float32)

    icp = PoseDetector(robot_mesh, DetectorCfg(rotation_samples=8, coarse_iterations=25, fine_iterations=25))
    r_icp = icp.detect_from_points(obs_pts, config=q, initial_pose=gt_pose)
    assert r_icp.success

    sdf = SDFPoseDetector(robot_mesh, SDFDetectorCfg(rotation_samples=8, fine_iterations=20, surface_iterations=8))
    r_sdf = sdf.detect_from_points(obs_pts, config=q, initial_pose=r_icp.pose)
    assert r_sdf.success
    lin_err = float(r_sdf.pose.linear_distance(gt_pose).item())
    assert lin_err < 0.05, f"Calibration linear error too large: {lin_err}"
    print(f"[robot_pose_calibration] PASS: lin_err={lin_err*1000:.2f} mm")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert robot_pose_calibration_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
