# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Types, Scene, Geometry, Config I/O, and State tests (_src/types, _src/state, _src/geom, _src/util)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from vkrobo.config_io import (
    file_exists,
    get_filename,
    is_file_xrdf,
    join_path,
    load_yaml,
    merge_dict_a_into_b,
    write_yaml,
)
from vkrobo.logging import log_and_raise, setup_logger
from vkrobo.scene import Capsule, Cuboid, Cylinder, Mesh, Scene, SceneData, Sphere, VoxelGrid
from vkrobo.types import (
    CameraObservation,
    DeviceCfg,
    GoalToolPose,
    JointState,
    LidarObservation,
    Pose,
    PoseErrorFrame,
    SequenceGoalToolPose,
    SplineLayout,
    ToolPose,
    ToolPoseCriteria,
)


def test_pose_se3_algebra_and_xyzw() -> None:
    p1 = Pose.from_list([0.3, -0.2, 0.5, 1.0, 0.0, 0.0, 0.0])
    p2 = Pose.from_euler_xyz(np.array([0.1, -0.2, 0.3], dtype=np.float32), np.array([0.1, 0.2, -0.1], dtype=np.float32))
    comp = p1.multiply(p2)
    back = comp.multiply(p2.inverse())
    assert float(back.linear_distance(p1).item()) < 1e-5
    assert float(back.angular_distance(p1).item()) < 1e-4

    # Roundtrip matrix & xyzw conversion
    M = p2.get_matrix()
    p2_rt = Pose.from_matrix(M)
    assert float(p2_rt.linear_distance(p2).item()) < 1e-5
    assert float(p2_rt.angular_distance(p2).item()) < 1e-4
    lst_xyzw = p2.to_list(q_xyzw=True)
    p2_from_xyzw = Pose.from_list(lst_xyzw, q_xyzw=True)
    assert float(p2_from_xyzw.angular_distance(p2).item()) < 1e-4

    # Point transformation
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    pts_tf = p2.transform_points(pts)
    pts_back = p2.inverse().transform_points(pts_tf)
    assert np.allclose(pts, pts_back, atol=1e-5)


def test_joint_state_and_tool_pose_containers() -> None:
    js = JointState.zeros((2, 7), joint_names=[f"j{i}" for i in range(7)])
    js.position[0] = np.arange(7, dtype=np.float32)
    rev_names = [f"j{i}" for i in reversed(range(7))]
    reordered = js.reorder(rev_names)
    assert np.allclose(reordered.position[0], np.arange(6, -1, -1, dtype=np.float32))
    assert js.unsqueeze(1).position.shape == (2, 1, 7)
    assert js.unsqueeze(1).squeeze(1).position.shape == (2, 7)

    p = Pose.from_list([0.4, 0.0, 0.5, 1, 0, 0, 0])
    gtp = GoalToolPose.from_poses({"ee": p})
    assert gtp.batch_size == 1 and gtp.num_links == 1 and gtp.num_goalset == 1
    assert np.allclose(gtp.get_link_pose("ee").position, p.position)

    seq = SequenceGoalToolPose(["ee"], np.zeros((5, 1, 3), dtype=np.float32), np.tile([1, 0, 0, 0], (5, 1, 1)).astype(np.float32))
    assert seq.num_frames == 5 and seq.get_frame(2).num_links == 1

    crit = ToolPoseCriteria.linear_motion()
    assert crit.error_frame == PoseErrorFrame.GOAL
    assert SplineLayout(num_knots=16).native_horizon == 61


def test_scene_crud_and_runtime_upload() -> None:
    sc = Scene.create("collision_table.yml")
    assert sc.cuboid and len(sc.cuboid) >= 1
    sc.add_obstacle(Sphere(name="s1", radius=0.05, pose=[0.5, 0.0, 0.5, 1, 0, 0, 0]))
    sc.add_obstacle(Capsule(name="cap1", radius=0.04, base=[0, 0, 0], tip=[0, 0, 0.2]))
    sc.add_obstacle(Cylinder(name="cyl1", radius=0.04, height=0.2))
    assert sc.get_obstacle("s1") is not None
    sd = SceneData(sc)
    assert sd.update_obstacle_pose("s1", [0.6, 0.1, 0.5, 1, 0, 0, 0])
    assert sc.remove_obstacle("s1")
    assert sc.get_obstacle("s1") is None


def test_config_io_and_logging() -> None:
    setup_logger("warning")
    with pytest.raises(ValueError):
        log_and_raise("expected error")
    merged = merge_dict_a_into_b({"a": {"x": 2}}, {"a": {"x": 1, "y": 3}})
    assert merged == {"a": {"x": 2, "y": 3}}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.xrdf"
        write_yaml({"format": "xrdf", "format_version": 1.0}, p)
        assert file_exists(p) and is_file_xrdf(p)
        assert get_filename(p, remove_extension=True) == "test"
        assert load_yaml(p)["format"] == "xrdf"
        assert join_path(tmp, "a.yml").endswith("a.yml")
