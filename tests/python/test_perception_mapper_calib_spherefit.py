# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Perception, Mapper3D, FilterDepth, PoseCalibration, RobotSegmenter, SphereFit tests."""

from __future__ import annotations

import numpy as np

from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.perception import (
    DetectorCfg,
    FilterDepth,
    Mapper,
    MapperCfg,
    PoseDetector,
    RobotMesh,
    RobotSegmenter,
    SDFDetectorCfg,
    SDFPoseDetector,
)
from vkrobo.scene import Mesh
from vkrobo.sphere_fit import SphereFitType, estimate_sphere_count, fit_spheres_to_mesh
from vkrobo.types import CameraObservation, Pose


def test_filter_depth_and_mapper_lifecycle() -> None:
    filt = FilterDepth(image_shape=(24, 24), depth_minimum_distance=0.1, depth_maximum_distance=4.0)
    depth = np.full((24, 24), 1.0, dtype=np.float32)
    depth[0, 0] = 0.01  # below min -> filtered
    out, mask = filt(depth)
    assert out.shape == (24, 24) and mask.dtype == bool
    assert not bool(mask[0, 0])

    mapper = Mapper(MapperCfg(
        voxel_size=0.05, truncation_distance=0.15, extent_meters_xyz=(1.2, 1.2, 1.2), grid_center=(0, 0, 0.8)
    ))
    intr = np.array([[25.0, 0.0, 12.0], [0.0, 25.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    mapper.integrate(camera_observation=CameraObservation(out, intr, Pose.from_list([0, 0, 0, 1, 0, 0, 0])))
    assert mapper.active_block_count() > 0
    assert mapper.memory_usage_mb() > 0.0
    occ = mapper.extract_occupied_voxels()
    assert occ.centers.shape[0] > 0
    mapper.reset()
    assert mapper.active_block_count() == 0


def test_robot_segmenter_point_cloud() -> None:
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml"))
    q = kin.default_joint_position
    sph = kin.compute_kinematics(q[None, :]).robot_spheres.reshape(-1, 4)
    valid_sph = sph[sph[:, 3] > 0.0]
    pts = np.vstack([valid_sph[:3, :3], np.array([[5.0, 5.0, 5.0]], dtype=np.float32)])
    seg = RobotSegmenter("franka.yml", distance_threshold=0.05)
    mask = seg.segment_point_cloud(pts, q)
    assert bool(np.all(mask[:3]))
    assert not bool(mask[3])


def test_pose_calibration_and_sphere_fit() -> None:
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml"))
    rm = RobotMesh.from_kinematics(kin)
    gt = Pose.from_list([0.05, -0.05, 0.02, 1.0, 0.0, 0.0, 0.0])
    obs = gt.transform_points(rm.sample_surface_points(300, seed=1))
    det = PoseDetector(rm, DetectorCfg(rotation_samples=4, coarse_iterations=15, fine_iterations=15))
    r = det.detect_from_points(obs, config=kin.default_joint_position, initial_pose=gt)
    assert r.success
    assert float(r.pose.linear_distance(gt).item()) < 0.05

    v = np.array([
        [-0.05, -0.05, -0.05], [0.05, -0.05, -0.05], [0.05, 0.05, -0.05], [-0.05, 0.05, -0.05],
        [-0.05, -0.05, 0.05], [0.05, -0.05, 0.05], [0.05, 0.05, 0.05], [-0.05, 0.05, 0.05],
    ], dtype=np.float32)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    mesh = Mesh(name="cube", vertices=v, faces=f)
    assert estimate_sphere_count(mesh) >= 2
    s_res = fit_spheres_to_mesh(mesh, num_spheres=4, fit_type=SphereFitType.VOXEL)
    assert s_res.num_spheres > 0
