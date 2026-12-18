# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic QA hardening tests for Python API high-CRAP & 0%-coverage modules."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from vkrobo import config_io
from vkrobo._native import create_backend, load_robot_artifact_auto
from vkrobo.content import get_assets_path, get_robot_configs_path
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.motion_retargeter import MotionRetargeter, MotionRetargeterCfg, SequenceGoalToolPose
from vkrobo.perception import Mapper, MapperCfg
from vkrobo.profiling import CudaEventTimer
from vkrobo.robot_builder import RobotBuilder, RobotDebugger
from vkrobo.robot_parser import UrdfRobotParser
from vkrobo.scene import Capsule, Cuboid, Cylinder, Mesh, Scene, SceneData, Sphere, VoxelGrid
from vkrobo.types import CameraObservation, JointState, LidarObservation, Pose, ToolPoseCriteria


def _franka_urdf() -> Path:
    return Path(get_assets_path()) / "robots" / "franka_description" / "franka_panda.urdf"


# ---------------------------------------------------------------------------
# 1. profiling.py
# ---------------------------------------------------------------------------
def test_cuda_event_timer_invariants() -> None:
    t = CudaEventTimer()
    assert t.elapsed_s == 0.0
    assert t.elapsed_ms == 0.0
    with t as entered:
        assert entered is t
        time.sleep(0.005)
    assert t.elapsed_s >= 0.004
    assert np.isclose(t.elapsed_ms, t.elapsed_s * 1000.0, rtol=1e-6)

    t2 = CudaEventTimer()
    assert t2.start() is t2
    time.sleep(0.002)
    dt = t2.stop()
    assert dt == t2.elapsed_s and dt >= 0.001


# ---------------------------------------------------------------------------
# 2. config_io.py
# ---------------------------------------------------------------------------
def test_config_io_paths_filters_yaml_and_merge(tmp_path: Path) -> None:
    assert config_io.join_path(Path("/a/b"), Path("c.yml")) == "/a/b/c.yml"
    assert config_io.join_path("/a/b", "/abs/c.yml") == "/abs/c.yml"

    f1 = tmp_path / "alpha_robot.yml"
    f2 = tmp_path / "beta_scene.yaml"
    f3 = tmp_path / "notes.txt"
    sub = tmp_path / "subdir"
    sub.mkdir()
    config_io.write_yaml({"z_last": 1, "a_first": 2, "nested": {"x": 10}}, f1)
    assert f1.read_text(encoding="utf-8").index("z_last") < f1.read_text(encoding="utf-8").index("a_first")
    config_io.write_yaml({"b": 2}, f2)
    f3.write_text("hello", encoding="utf-8")

    assert config_io.file_exists(f1) is True
    assert config_io.file_exists(tmp_path / "missing.yml") is False
    assert config_io.get_filename(f1) == "alpha_robot.yml"
    assert config_io.get_filename(f1, remove_extension=False) == "alpha_robot.yml"
    assert config_io.get_filename(f1, remove_extension=True) == "alpha_robot"
    assert config_io.get_path_of_dir(f1) == str(tmp_path)

    assert config_io.get_files_from_dir(tmp_path / "nonexistent") == []
    assert config_io.get_files_from_dir(tmp_path) == ["alpha_robot.yml", "beta_scene.yaml", "notes.txt"]
    assert config_io.get_files_from_dir(tmp_path, extension=".yml") == ["alpha_robot.yml"]
    assert config_io.get_files_from_dir(tmp_path, extension=[".yml", ".yaml"]) == [
        "alpha_robot.yml",
        "beta_scene.yaml",
    ]
    assert config_io.get_files_from_dir(tmp_path, contains="scene") == ["beta_scene.yaml"]

    # Empty YAML returns {}
    empty_yml = tmp_path / "empty.yml"
    empty_yml.write_text("", encoding="utf-8")
    assert config_io.load_yaml(empty_yml) == {}

    # XRDF detection
    xrdf_by_ext = tmp_path / "test.xrdf"
    assert config_io.is_file_xrdf(xrdf_by_ext) is True
    xrdf_by_content = tmp_path / "test_xrdf.yml"
    config_io.write_yaml({"format": "xrdf", "format_version": 1.0}, xrdf_by_content)
    assert config_io.is_file_xrdf(xrdf_by_content) is True
    assert config_io.is_file_xrdf(f1) is False
    assert config_io.is_file_xrdf(tmp_path / "missing.yml") is False

    # Copy file (deep nested parent creation + overwrite in existing dir)
    copied = config_io.copy_file_to_path(f1, tmp_path / "a" / "b" / "copied.yml")
    assert Path(copied).is_file()
    assert config_io.load_yaml(copied) == {"z_last": 1, "a_first": 2, "nested": {"x": 10}}
    copied2 = config_io.copy_file_to_path(f2, tmp_path / "a" / "b" / "copied.yml")
    assert config_io.load_yaml(copied2) == {"b": 2}

    # Deep merge without mutating inputs (including scalar->dict and dict->scalar replacement)
    a = {"nested": {"y": 20}, "k": [1, 2], "scalar_to_dict": {"d": 1}, "dict_to_scalar": 42}
    b = {"nested": {"x": 10}, "orig": True, "scalar_to_dict": 5, "dict_to_scalar": {"old": 1}}
    merged = config_io.merge_dict_a_into_b(a, b)
    assert merged == {
        "nested": {"x": 10, "y": 20},
        "orig": True,
        "k": [1, 2],
        "scalar_to_dict": {"d": 1},
        "dict_to_scalar": 42,
    }
    merged["k"].append(3)
    assert a["k"] == [1, 2]
    assert "y" not in b["nested"]

    # resolve_config
    d_in = {"x": 1}
    d_out = config_io.resolve_config(d_in)
    assert d_out == {"x": 1} and d_out is not d_in
    assert config_io.resolve_config(f1) == {"z_last": 1, "a_first": 2, "nested": {"x": 10}}
    assert config_io.resolve_config("alpha_robot.yml", search_dir=tmp_path) == {
        "z_last": 1,
        "a_first": 2,
        "nested": {"x": 10},
    }
    with pytest.raises(FileNotFoundError, match="no_such_file.yml"):
        config_io.resolve_config("no_such_file.yml", search_dir=tmp_path)


# ---------------------------------------------------------------------------
# 3. robot_parser.py
# ---------------------------------------------------------------------------
def test_urdf_robot_parser_franka_hierarchy_and_meshes() -> None:
    urdf = _franka_urdf()
    parser = UrdfRobotParser(urdf)
    links = parser.get_link_names_from_urdf()
    assert "panda_link0" in links
    assert "panda_hand" in links

    parents = parser.build_link_parent()
    assert parents["panda_link1"] == "panda_link0"
    assert parents["panda_link7"] == "panda_link6"

    # Link with .obj collision mesh
    m0 = parser.get_link_geometry("panda_link0")
    assert m0 is not None
    v0, f0 = m0.get_mesh_data()
    assert v0.ndim == 2 and v0.shape[1] == 3 and v0.shape[0] > 0
    assert f0.ndim == 2 and f0.shape[1] == 3 and f0.shape[0] > 0

    # Link without .obj mesh returns centered 0.08m unit-cube proxy (8 verts, 12 tris, closed volume)
    m_ee = parser.get_link_geometry("panda_link8")
    assert m_ee is not None and m_ee.name == "panda_link8"
    ve, fe = m_ee.get_mesh_data()
    assert ve.shape == (8, 3) and fe.shape == (12, 3)
    np.testing.assert_allclose(ve.min(axis=0), [-0.04, -0.04, -0.04], atol=1e-6)
    np.testing.assert_allclose(ve.max(axis=0), [0.04, 0.04, 0.04], atol=1e-6)
    np.testing.assert_allclose(ve.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-6)
    assert int(fe.min()) == 0 and int(fe.max()) == 7
    # Signed volume of closed 0.08m cube = 0.08^3 = 0.000512 m^3
    v0s, v1s, v2s = ve[fe[:, 0]], ve[fe[:, 1]], ve[fe[:, 2]]
    vol = abs(float(np.sum(np.einsum("ij,ij->i", v0s, np.cross(v1s, v2s)))) / 6.0)
    assert np.isclose(vol, 0.08 ** 3, rtol=1e-4)

    # Nonexistent link returns None
    assert parser.get_link_geometry("nonexistent_link") is None


# ---------------------------------------------------------------------------
# 4. robot_builder.py
# ---------------------------------------------------------------------------
def test_robot_builder_urdf_config_spheres_and_export(tmp_path: Path) -> None:
    urdf = _franka_urdf()
    builder = RobotBuilder(urdf, tool_frames=["panda_hand"])
    assert builder.num_spheres == 0
    assert "panda_hand" in builder.tool_frames

    # Refit single link + unknown link error
    builder.refit_link_spheres("panda_link0", sphere_density=0.5)
    assert "panda_link0" in builder.collision_link_names
    assert builder.num_spheres >= 2
    for s in builder.collision_spheres["panda_link0"]:
        assert len(s["center"]) == 3 and s["radius"] > 0.0
    with pytest.raises(ValueError, match="Link not found"):
        builder.refit_link_spheres("does_not_exist")

    # Collision matrix & ignore deduplication
    builder.add_collision_ignore("panda_link0", "panda_link1")
    builder.add_collision_ignore("panda_link0", "panda_link1")
    assert builder.collision_matrix["panda_link0"].count("panda_link1") == 1
    cm = builder.compute_collision_matrix()
    assert "panda_link1" in cm["panda_link0"]

    # Fit all links with metrics
    spheres = builder.fit_collision_spheres(sphere_density=0.5, compute_metrics=True)
    assert len(spheres) >= 7
    assert builder.num_spheres >= 14

    # Build, save YAML, save XRDF
    cfg = builder.build()
    assert cfg["robot_cfg"]["kinematics"]["ee_link"] == "panda_hand"
    yml_out = tmp_path / "built_franka.yml"
    xrdf_out = tmp_path / "built_franka.xrdf"
    builder.save(cfg, yml_out)
    builder.save_xrdf(cfg, xrdf_out)
    assert config_io.is_file_xrdf(xrdf_out) is True
    assert config_io.load_yaml(xrdf_out)["format"] == "xrdf"

    # from_config with relative urdf_path in bundled franka.yml
    franka_yml = Path(get_robot_configs_path()) / "franka.yml"
    b_from_cfg = RobotBuilder.from_config(franka_yml)
    assert b_from_cfg.num_spheres > 0
    assert len(b_from_cfg.collision_matrix) > 0

    dbg = RobotDebugger(cfg)
    assert dbg.robot_config is cfg


# ---------------------------------------------------------------------------
# 5. _native.py (load_robot_artifact_auto & create_backend error/branch paths)
# ---------------------------------------------------------------------------
def test_native_loader_branches_and_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_robot_artifact_auto("")

    # Direct URDF loading with custom tool_frames (raw URDF has 7 arm + 2 finger DOFs)
    art_urdf = load_robot_artifact_auto(_franka_urdf(), tool_frames=["panda_hand"])
    assert art_urdf.num_dof == 9
    assert art_urdf.tool_frames == ["panda_hand"]
    assert art_urdf.base_link == "base_link"
    assert len(art_urdf.joint_names) == 9
    # Passthrough of existing RobotArtifact
    assert load_robot_artifact_auto(art_urdf) is art_urdf

    # Direct artifact directory path
    art_dir = Path(get_assets_path()) / "artifacts" / "franka"
    art_from_dir = load_robot_artifact_auto(art_dir)
    assert art_from_dir.num_dof == 7

    # YAML missing urdf_path
    bad_yml = tmp_path / "no_urdf.yml"
    config_io.write_yaml({"robot_cfg": {"kinematics": {}}}, bad_yml)
    with pytest.raises(ValueError, match="urdf_path"):
        load_robot_artifact_auto(bad_yml)

    # YAML with nonexistent urdf_path
    missing_urdf_yml = tmp_path / "missing_urdf.yml"
    config_io.write_yaml({"robot_cfg": {"kinematics": {"urdf_path": "nope/missing.urdf"}}}, missing_urdf_yml)
    with pytest.raises(FileNotFoundError):
        load_robot_artifact_auto(missing_urdf_yml)

    # Explicit urdf_path override on YAML
    art_override = load_robot_artifact_auto(bad_yml, urdf_path=_franka_urdf(), tool_frames=["panda_hand"])
    assert art_override.num_dof == 9

    # Invalid backend name
    with pytest.raises(ValueError, match="Unsupported vkrobo backend"):
        create_backend(art_urdf, backend_kind="tpu")


# ---------------------------------------------------------------------------
# 6. scene.py (_load_obj_mesh, all obstacle types, SceneData)
# ---------------------------------------------------------------------------
def test_scene_all_obstacles_obj_loader_and_runtime(tmp_path: Path) -> None:
    # OBJ mesh with quad face (triangulated into 2 tris) + v/vt/vn syntax
    obj_path = tmp_path / "quad.obj"
    obj_path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    m = Mesh(name="quad_mesh", file_path=str(obj_path), pose=[0.5, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0])
    verts, faces = m.get_mesh_data()
    assert verts.shape == (4, 3)
    assert faces.shape == (2, 3)

    # Round-trip save_as_mesh
    saved_obj = tmp_path / "saved.obj"
    m.save_as_mesh(saved_obj)
    v2, f2 = Mesh(name="reloaded", file_path=str(saved_obj)).get_mesh_data()
    np.testing.assert_allclose(v2, verts, atol=1e-5)
    np.testing.assert_array_equal(f2, faces)

    # Error paths for Mesh
    with pytest.raises(ValueError):
        Mesh(name="empty_mesh").get_mesh_data()
    with pytest.raises(FileNotFoundError):
        Mesh(name="missing", file_path=str(tmp_path / "no.obj")).get_mesh_data()
    bad_obj = tmp_path / "empty.obj"
    bad_obj.write_text("# comment only\n", encoding="utf-8")
    v_empty, f_empty = Mesh(name="empty_obj", file_path=str(bad_obj)).get_mesh_data()
    assert v_empty.shape == (0, 3) and f_empty.shape == (0, 3)

    # VoxelGrid shape & clone
    vg = VoxelGrid(
        name="vg",
        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        dims=[0.2, 0.2, 0.2],
        voxel_size=0.05,
        feature_tensor=np.ones((4, 4, 4), dtype=np.float32) * 0.5,
    )
    assert vg.get_grid_shape() == (4, 4, 4)
    vg_clone = vg.clone()
    assert vg_clone.feature_tensor is not vg.feature_tensor
    vg_no_tensor = VoxelGrid(name="vg2", dims=[0.2, 0.3, 0.4], voxel_size=0.1)
    assert vg_no_tensor.get_grid_shape() == (2, 3, 4)

    # Scene with all 6 obstacle types -> SceneData -> update_obstacle_pose -> clear_cache
    sc = Scene()
    sc.add_obstacle(Cuboid(name="c1", pose=[0.5, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], dims=[0.1, 0.1, 0.1]))
    sc.add_obstacle(Sphere(name="s1", position=[0.6, 0.1, 0.2], radius=0.05))
    sc.add_obstacle(Capsule(name="cap1", base=[0.0, 0.0, 0.0], tip=[0.0, 0.0, 0.1], radius=0.03))
    sc.add_obstacle(Cylinder(name="cyl1", pose=[0.4, 0.2, 0.2, 1.0, 0.0, 0.0, 0.0], radius=0.04, height=0.2))
    sc.add_obstacle(m)
    sc.add_obstacle(vg)

    sd = SceneData(sc)
    assert len(sd.handles) == 6
    assert sd.update_obstacle_pose("c1", Pose.from_list([0.6, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0])) is True
    assert sd.update_obstacle_pose("nonexistent", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]) is False
    sd.clear_cache()
    assert len(sd.handles) == 0


# ---------------------------------------------------------------------------
# 7. perception.py (update_static_obstacles, Lidar integrate, feature voxels)
# ---------------------------------------------------------------------------
def test_mapper_static_obstacles_lidar_and_features() -> None:
    from vkrobo.types import DeviceCfg

    cfg = MapperCfg(
        extent_meters_xyz=(1.0, 1.0, 1.0),
        voxel_size=0.05,
        grid_center=(0.0, 0.0, 0.0),
        feature_dim=3,
        device_cfg=DeviceCfg(device="cpu"),
    )
    mapper = Mapper(cfg)
    sc = Scene(
        cuboid=[Cuboid(name="box", pose=[0.2, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0], dims=[0.2, 0.2, 0.2])],
        sphere=[Sphere(name="ball", position=[-0.2, 0.1, 0.1], radius=0.08)],
    )
    mapper.update_static_obstacles(sc)

    # Lidar integration
    range_img = np.full((8, 16), 0.5, dtype=np.float32)
    lidar_obs = LidarObservation(range_image=range_img, pose=Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    mapper.integrate(lidar_observation=lidar_obs)
    esdf = mapper.compute_esdf()
    assert esdf.feature_tensor is not None
    assert np.isfinite(esdf.feature_tensor).all()

    # Camera integration with feature_image + extract_matching_feature_voxels
    H, W = 8, 8
    depth = np.full((H, W), 0.5, dtype=np.float32)
    intr = np.array([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    feat = np.zeros((H, W, 3), dtype=np.float32)
    feat[:, :, 0] = 1.0
    cam_obs = CameraObservation(
        depth_image=depth,
        intrinsics=intr,
        pose=Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        feature_grid=feat,
    )
    mapper.integrate(cam_obs)
    matched = mapper.extract_matching_feature_voxels(np.array([1.0, 0.0, 0.0], dtype=np.float32), min_similarity=0.9)
    assert matched.voxels.centers.ndim == 2 and matched.voxels.centers.shape[1] == 3
    assert matched.voxels.centers.shape[0] > 0


# ---------------------------------------------------------------------------
# 8. motion_retargeter.py (solve_sequence) + types/kinematics/IK
# ---------------------------------------------------------------------------
def test_motion_retargeter_solve_sequence_and_pose_invariants() -> None:
    # Pose mathematical invariants: T * T^-1 = I
    p = Pose.from_list([0.3, -0.2, 0.5, 0.70710678, 0.0, 0.70710678, 0.0])
    ident = p.multiply(p.inverse())
    np.testing.assert_allclose(ident.position[0], [0.0, 0.0, 0.0], atol=1e-5)
    assert float(ident.angular_distance(Pose.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))[0]) < 1e-4
    lst_xyzw = p.to_list(q_xyzw=True)
    assert np.isclose(lst_xyzw[6], 0.70710678, atol=1e-5)

    # JointState.copy_
    js1 = JointState.from_position(np.zeros((1, 7), dtype=np.float32))
    js2 = JointState.from_position(np.ones((1, 7), dtype=np.float32))
    js1.copy_(js2)
    np.testing.assert_allclose(js1.position, np.ones((1, 7), dtype=np.float32))

    # Kinematics.get_link_poses + IK.update_tool_pose_criteria
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", use_vulkan=False))
    q0 = kin.default_joint_position.reshape(1, -1)
    p_single = kin.get_link_poses(q0, [kin.tool_frames[0]])
    assert p_single.position.shape[-1] == 3

    ik = InverseKinematics(InverseKinematicsCfg.create(robot="franka.yml", use_vulkan=False))
    ik.update_tool_pose_criteria({kin.tool_frames[0]: ToolPoseCriteria.track_position()})

    # MotionRetargeter.solve_sequence (3D shape)
    mr = MotionRetargeter(MotionRetargeterCfg.create(robot="franka.yml", use_vulkan=False))
    fk = kin.compute_kinematics(q0)
    assert fk.tool_poses is not None
    seq_pos = np.repeat(fk.tool_poses.position[:, 0, :, :], 3, axis=0)  # [3, T, 3]
    seq_quat = np.repeat(fk.tool_poses.quaternion[:, 0, :, :], 3, axis=0)  # [3, T, 4]
    seq_goal = SequenceGoalToolPose(kin.tool_frames, seq_pos, seq_quat)
    res = mr.solve_sequence(seq_goal)
    assert res.joint_state.position.shape == (3, 7)
    assert res.feasible.shape == (3,)
    assert bool(np.all(res.feasible))
