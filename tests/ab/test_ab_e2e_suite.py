# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive 15-domain Python Live A/B Test Suite.

Modes (via VKROBO_AB_MODE):
  - curobo_vs_vkrobo: Side A = original NVIDIA cuRobo (CUDA), Side B = vkrobo (Vulkan)
  - cpu_vs_vulkan:    Side A = vkrobo (CPU reference),        Side B = vkrobo (Vulkan)
  - auto (default):   curobo_vs_vkrobo if curobo+CUDA is available, else cpu_vs_vulkan
"""

from __future__ import annotations

import importlib
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vkrobo._native import create_backend, load_robot_artifact_auto, native
from vkrobo.batch_motion_planner import BatchMotionPlanner
from vkrobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from vkrobo.content import get_assets_path
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.motion_retargeter import MotionRetargeter, MotionRetargeterCfg, SequenceGoalToolPose
from vkrobo.optim import (
    EvolutionStrategies,
    EvolutionStrategiesCfg,
    LBFGSOpt,
    LBFGSOptCfg,
    MPPI,
    MPPICfg,
    MultiStageOptimizer,
    ScipyOpt,
    ScipyOptCfg,
)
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
from vkrobo.robot_builder import RobotBuilder
from vkrobo.robot_parser import UrdfRobotParser
from vkrobo.rollout import RosenbrockCfg, RosenbrockRollout
from vkrobo.scene import Capsule, Cuboid, Cylinder, Mesh, Scene, Sphere, VoxelGrid
from vkrobo.servo import JointTargetServo
from vkrobo.sphere_fit import SphereFitType, estimate_sphere_count, fit_spheres_to_mesh
from vkrobo.trajectory_optimizer import TrajectoryOptimizer, TrajectoryOptimizerCfg
from vkrobo.trajectory_timeopt import TrajectoryTimeOpt, TrajectoryTimeOptCfg
from vkrobo.types import (
    CameraObservation,
    DeviceCfg,
    GoalToolPose,
    JointState,
    LidarObservation,
    Pose,
    ToolPoseCriteria,
)


def _detect_ab_mode() -> str:
    requested = os.environ.get("VKROBO_AB_MODE", "auto").strip().lower()
    if requested not in ("auto", "curobo_vs_vkrobo", "cpu_vs_vulkan"):
        raise ValueError(f"Unsupported VKROBO_AB_MODE={requested!r}")
    has_curobo_cuda = False
    try:
        import torch  # type: ignore
        import curobo  # type: ignore  # noqa: F401
        has_curobo_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_curobo_cuda = False
    if requested == "curobo_vs_vkrobo":
        if not has_curobo_cuda:
            raise RuntimeError("VKROBO_AB_MODE=curobo_vs_vkrobo requested, but curobo + CUDA is not available")
        return "curobo_vs_vkrobo"
    if requested == "auto" and has_curobo_cuda:
        return "curobo_vs_vkrobo"
    return "cpu_vs_vulkan"


AB_MODE = _detect_ab_mode()
if AB_MODE == "cpu_vs_vulkan":
    # Guarantee Pure GPU shader comparison rather than comparing CPU vs auto-hybrid CPU.
    os.environ.setdefault("VKROBO_EXEC_POLICY", "gpu_only")
AB_RECORDS: List[Tuple[str, str, float, float, str]] = []


def _record(domain: str, metric: str, t_a_ms: float, t_b_ms: float, note: str = "") -> None:
    AB_RECORDS.append((domain, metric, t_a_ms, t_b_ms, note or AB_MODE))


def _is_curobo_mode() -> bool:
    return AB_MODE == "curobo_vs_vkrobo"


def _mod_a(submodule: str) -> Any:
    prefix = "curobo" if _is_curobo_mode() else "vkrobo"
    return importlib.import_module(f"{prefix}.{submodule}")


def _device_a() -> Any:
    if _is_curobo_mode():
        return _mod_a("types").DeviceCfg()
    return DeviceCfg("cpu")


def _arr_a(x: np.ndarray, dtype: Any = np.float32) -> Any:
    arr = np.asarray(x, dtype=dtype)
    if _is_curobo_mode():
        import torch  # type: ignore

        dtype_map = {
            np.float32: torch.float32,
            np.float16: torch.float16,
            np.int32: torch.int32,
            np.uint8: torch.uint8,
        }
        return torch.tensor(arr, device="cuda", dtype=dtype_map[dtype])
    return arr


def _sync_a() -> None:
    if _is_curobo_mode():
        import torch  # type: ignore

        torch.cuda.synchronize()


def _to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _to_bool(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(bool)
    return np.asarray(x, dtype=bool)


def _quat_ang_err(q1: np.ndarray, q2: np.ndarray) -> float:
    q1d = np.asarray(q1, dtype=np.float64)
    q2d = np.asarray(q2, dtype=np.float64)
    q1n = q1d / np.maximum(np.linalg.norm(q1d, axis=-1, keepdims=True), 1e-12)
    q2n = q2d / np.maximum(np.linalg.norm(q2d, axis=-1, keepdims=True), 1e-12)
    dot = np.sum(q1n * q2n, axis=-1, keepdims=True)
    q2_aligned = np.where(dot < 0.0, -q2n, q2n)
    half_chord = 0.5 * np.linalg.norm(q1n - q2_aligned, axis=-1)
    return float(np.max(2.0 * np.arcsin(np.clip(half_chord, 0.0, 1.0))))


def _make_box_mesh(center: Tuple[float, float, float], half_ext: float) -> Tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    h = float(half_ext)
    verts = np.array([
        [cx - h, cy - h, cz - h],
        [cx + h, cy - h, cz - h],
        [cx + h, cy + h, cz - h],
        [cx - h, cy + h, cz - h],
        [cx - h, cy - h, cz + h],
        [cx + h, cy - h, cz + h],
        [cx + h, cy + h, cz + h],
        [cx - h, cy + h, cz + h],
    ], dtype=np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return verts, faces


def _build_all_modality_scene(scene_mod: Any, center: Tuple[float, float, float] = (0.0, 0.0, 0.45)) -> Any:
    verts, faces = _make_box_mesh((0.35, 0.25, 0.45), 0.12)
    esdf_grid = np.full((8, 8, 8), 0.25, dtype=np.float32)
    esdf_grid[3:5, 3:5, 3:5] = -0.05
    return scene_mod.Scene(
        cuboid=[scene_mod.Cuboid(name="box1", dims=[0.5, 0.5, 0.5], pose=[center[0], center[1], center[2], 1, 0, 0, 0])],
        sphere=[scene_mod.Sphere(name="sph1", radius=0.12, pose=[center[0], center[1], center[2], 1, 0, 0, 0])],
        capsule=[scene_mod.Capsule(name="cap1", radius=0.08, base=[0.0, 0.0, -0.1], tip=[0.0, 0.0, 0.1],
                                   pose=[-0.35, 0.25, 0.4, 1, 0, 0, 0])],
        cylinder=[scene_mod.Cylinder(name="cyl1", radius=0.08, height=0.25,
                                     pose=[0.25, -0.35, 0.4, 1, 0, 0, 0])],
        mesh=[scene_mod.Mesh(name="mesh1", vertices=verts, faces=faces, pose=[0, 0, 0, 1, 0, 0, 0])],
        voxel=[scene_mod.VoxelGrid(name="vox1", dims=[0.4, 0.4, 0.4], voxel_size=0.05,
                                   pose=[0.0, 0.0, 0.5, 1, 0, 0, 0],
                                   feature_tensor=_arr_a(esdf_grid, dtype=np.float16) if scene_mod.__name__.startswith("curobo") else esdf_grid)],
    )


# ---------------------------------------------------------------------------
# 1. Kinematics (FK, Batched FK, Jacobian, Robot Spheres)
# ---------------------------------------------------------------------------
def test_ab_01_kinematics_fk_jacobian_spheres() -> None:
    kin_b = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg("vulkan")))
    q0 = kin_b.default_joint_position
    rng = np.random.default_rng(101)
    q_batch = np.clip(q0[None, :] + rng.uniform(-0.3, 0.3, size=(16, kin_b.dof)), -2.5, 2.5).astype(np.float32)

    t0 = time.perf_counter()
    st_b = kin_b.compute_kinematics(JointState.from_position(q_batch, joint_names=kin_b.joint_names))
    t_b = (time.perf_counter() - t0) * 1000.0

    km_a = _mod_a("kinematics")
    tm_a = _mod_a("types")
    if _is_curobo_mode():
        kin_a = km_a.Kinematics(km_a.KinematicsCfg.from_robot_yaml_file("franka.yml"), compute_jacobian=True)
    else:
        kin_a = km_a.Kinematics(km_a.KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=_device_a()))

    t0 = time.perf_counter()
    st_a = kin_a.compute_kinematics(tm_a.JointState.from_position(_arr_a(q_batch), joint_names=kin_a.joint_names))
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0

    pos_err = float(np.max(np.abs(_to_np(st_a.tool_poses.position) - st_b.tool_poses.position)))
    ang_err = _quat_ang_err(_to_np(st_a.tool_poses.quaternion), st_b.tool_poses.quaternion)
    sph_err = float(np.max(np.abs(_to_np(st_a.robot_spheres) - st_b.robot_spheres)))
    jac_err = float(np.max(np.abs(_to_np(st_a.tool_jacobians) - st_b.tool_jacobians)))
    assert pos_err < 2e-4 and ang_err < 5e-4 and sph_err < 2e-4 and jac_err < 5e-4
    assert kin_b.backend.validation_error_count == 0
    _record("01_Kinematics", f"pos={pos_err:.2e}, ang={ang_err:.2e}, jac={jac_err:.2e}", t_a, t_b)


# ---------------------------------------------------------------------------
# 2. Dynamics (RNEA Forward/Backward & CRBA Forward/Backward)
# ---------------------------------------------------------------------------
def test_ab_02_dynamics_rnea_crba_forward_backward() -> None:
    art = load_robot_artifact_auto("franka.yml")
    bk_cpu = create_backend(art, "cpu")
    bk_vk = create_backend(art, "vulkan")
    q = np.stack([art.default_joint_position, art.default_joint_position + 0.12], axis=0).astype(np.float32)
    qd = np.full_like(q, 0.15)
    qdd = np.full_like(q, -0.05)
    grad_tau = np.linspace(0.2, 0.8, q.size, dtype=np.float32).reshape(q.shape)
    grad_M = np.eye(art.num_dof, dtype=np.float32)[None, :, :].repeat(q.shape[0], axis=0)

    t0 = time.perf_counter()
    tau_a, cache_a = bk_cpu.compute_rnea_forward(q, qd, qdd, save_for_backward=True)
    gq_a, gqd_a, gqdd_a = bk_cpu.compute_rnea_backward(q, qd, cache_a, grad_tau)
    M_a = bk_cpu.compute_crba_forward(q)
    gMq_a = bk_cpu.compute_crba_backward(q, grad_M)
    t_a = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    tau_b, cache_b = bk_vk.compute_rnea_forward(q, qd, qdd, save_for_backward=True)
    gq_b, gqd_b, gqdd_b = bk_vk.compute_rnea_backward(q, qd, cache_b, grad_tau)
    M_b = bk_vk.compute_crba_forward(q)
    gMq_b = bk_vk.compute_crba_backward(q, grad_M)
    t_b = (time.perf_counter() - t0) * 1000.0

    tau_err = float(np.max(np.abs(tau_a - tau_b)))
    m_err = float(np.max(np.abs(M_a - M_b)))
    rnea_bw_err = max(
        float(np.max(np.abs(gq_a - gq_b))),
        float(np.max(np.abs(gqd_a - gqd_b))),
        float(np.max(np.abs(gqdd_a - gqdd_b))),
    )
    crba_bw_err = float(np.max(np.abs(gMq_a - gMq_b)))
    assert tau_err < 5e-4 and m_err < 1e-3 and rnea_bw_err < 1e-3 and crba_bw_err < 1e-3
    assert np.all(np.linalg.eigvalsh(M_b[0]) > 0.0)
    # Finite-difference spot check on RNEA backward grad_qdd[0, 0]
    eps = 1e-3
    qdd_p = qdd.copy()
    qdd_p[0, 0] += eps
    qdd_m = qdd.copy()
    qdd_m[0, 0] -= eps
    fd = float(np.sum((bk_vk.compute_rnea_forward(q, qd, qdd_p)[0] - bk_vk.compute_rnea_forward(q, qd, qdd_m)[0]) * grad_tau[0]) / (2.0 * eps))
    assert abs(fd - float(gqdd_b[0, 0])) < 5e-2
    assert bk_vk.validation_error_count == 0
    _record("02_Dynamics", f"tau={tau_err:.2e}, M={m_err:.2e}, bw={max(rnea_bw_err, crba_bw_err):.2e}", t_a, t_b, "cpu_vs_vulkan")


# ---------------------------------------------------------------------------
# 3. Collision Checking (Self + Cuboid/Sphere/Capsule/Cylinder/Mesh/VoxelGrid + Dynamic Update)
# ---------------------------------------------------------------------------
def test_ab_03_collision_all_modalities_and_dynamic_update() -> None:
    cc_mod_a = _mod_a("collision_checking")
    sc_mod_a = _mod_a("scene")
    cc_a = cc_mod_a.RobotCollisionChecker(cc_mod_a.RobotCollisionCheckerCfg.load_from_config(
        "franka.yml", "collision_table.yml", device_cfg=_device_a()
    ))
    cc_b = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
        "franka.yml", "collision_table.yml", device_cfg=DeviceCfg("vulkan")
    ))
    q_np = cc_b.kinematics.default_joint_position[None, None, :]

    t0 = time.perf_counter()
    wa, sa = cc_a.get_scene_self_collision_distance_from_joints(_arr_a(q_np))
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    wb, sb = cc_b.get_scene_self_collision_distance_from_joints(q_np)
    t_b = (time.perf_counter() - t0) * 1000.0
    wa_cmp = _to_np(wa).sum(axis=-1).reshape(-1) if _is_curobo_mode() else _to_np(wa).reshape(-1)
    assert np.allclose(wa_cmp, wb.reshape(-1), atol=5e-4)
    assert np.allclose(_to_np(sa).reshape(-1), sb.reshape(-1), atol=5e-4)

    # All obstacle modalities: Cuboid, Sphere, Capsule, Cylinder, Mesh (BVH), VoxelGrid (ESDF)
    all_scene_a = _build_all_modality_scene(sc_mod_a)
    if _is_curobo_mode():
        from curobo._src.geom.collision.collision_scene import SceneCollisionCfg, create_scene_collision  # type: ignore

        sc_checker_a = create_scene_collision(SceneCollisionCfg(
            device_cfg=_device_a(),
            scene_model=all_scene_a,
            cache={
                "primitive": 10,
                "capsule": 10,
                "cylinder": 10,
                "mesh": 10,
                "voxel": {"layers": 1, "dims": [0.4, 0.4, 0.4], "voxel_size": 0.05},
            },
        ))
        cc_a_all = cc_mod_a.RobotCollisionChecker(cc_mod_a.RobotCollisionCheckerCfg.load_from_config(
            "franka.yml", scene_collision_checker=sc_checker_a, device_cfg=_device_a()
        ))
    else:
        cc_a.update_world(all_scene_a)
        cc_a_all = cc_a
    cc_b.update_world(_build_all_modality_scene(importlib.import_module("vkrobo.scene")))
    wa_all, sa_all = cc_a_all.get_scene_self_collision_distance_from_joints(_arr_a(q_np))
    _sync_a()
    wb_all, sb_all = cc_b.get_scene_self_collision_distance_from_joints(q_np)
    assert float(_to_np(wa_all).reshape(-1)[0]) > 0.0 and float(wb_all.reshape(-1)[0]) > 0.0
    assert np.allclose(_to_np(sa_all).reshape(-1), sb_all.reshape(-1), atol=5e-4)
    if not _is_curobo_mode():
        assert np.allclose(_to_np(wa_all).reshape(-1), wb_all.reshape(-1), atol=5e-4)

    # Dynamic overlapping obstacle
    cc_a.update_world(sc_mod_a.Scene(cuboid=[sc_mod_a.Cuboid(name="blk", dims=[2.0, 2.0, 2.0], pose=[0, 0, 0.5, 1, 0, 0, 0])]))
    cc_b.update_world(Scene(cuboid=[Cuboid(name="blk", dims=[2.0, 2.0, 2.0], pose=[0, 0, 0.5, 1, 0, 0, 0])]))
    wa2, _ = cc_a.get_scene_self_collision_distance_from_joints(_arr_a(q_np))
    _sync_a()
    wb2, _ = cc_b.get_scene_self_collision_distance_from_joints(q_np)
    assert float(_to_np(wa2).reshape(-1)[0]) > 0.0 and float(wb2.reshape(-1)[0]) > 0.0
    wa2_cmp = _to_np(wa2).sum(axis=-1).reshape(-1) if _is_curobo_mode() else _to_np(wa2).reshape(-1)
    assert np.allclose(wa2_cmp, wb2.reshape(-1), atol=5e-4)
    assert cc_b.backend.validation_error_count == 0
    _record("03_Collision", f"all6_modalities_err={float(np.max(np.abs(wa2_cmp - wb2.reshape(-1)))):.2e}", t_a, t_b)


# ---------------------------------------------------------------------------
# 4. Inverse Kinematics (Single, Multi-Batch, Multi-Goalset, Criteria, Sample)
# ---------------------------------------------------------------------------
def test_ab_04_inverse_kinematics_batch_goalset_criteria_sample() -> None:
    ik_mod_a = _mod_a("inverse_kinematics")
    tm_a = _mod_a("types")
    ik_a = ik_mod_a.InverseKinematics(ik_mod_a.InverseKinematicsCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", num_seeds=32,
        max_batch_size=4, max_goalset=2, device_cfg=_device_a()
    ))
    ik_b = InverseKinematics(InverseKinematicsCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", num_seeds=32,
        max_batch_size=4, max_goalset=2, device_cfg=DeviceCfg("vulkan")
    ))
    q0_b = ik_b.default_joint_state
    q0_a = tm_a.JointState.from_position(_arr_a(q0_b.position), joint_names=ik_a.joint_names)
    q0_b4 = JointState.from_position(np.repeat(q0_b.position, 4, axis=0), joint_names=ik_b.joint_names)
    q0_a4 = tm_a.JointState.from_position(_arr_a(np.repeat(q0_b.position, 4, axis=0)), joint_names=ik_a.joint_names)

    # Multi-problem batch (B=4) + multi-goalset (G=2)
    rng = np.random.default_rng(404)
    q_targets = np.clip(q0_b.position + rng.uniform(-0.2, 0.2, size=(4, ik_b.action_dim)), -2.2, 2.2).astype(np.float32)
    fk_b = ik_b.compute_kinematics(JointState.from_position(q_targets, joint_names=ik_b.joint_names)).tool_poses
    pos_g = np.repeat(fk_b.position[:, :, :, None, :], 2, axis=3)
    quat_g = np.repeat(fk_b.quaternion[:, :, :, None, :], 2, axis=3)
    goal_b = GoalToolPose(ik_b.tool_frames, pos_g, quat_g)
    goal_a = tm_a.GoalToolPose(ik_a.tool_frames, _arr_a(pos_g), _arr_a(quat_g))

    t0 = time.perf_counter()
    ra = ik_a.solve_goalset(goal_a, current_state=q0_a4, return_seeds=2)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = ik_b.solve_goalset(goal_b, current_state=q0_b4, return_seeds=2)
    t_b = (time.perf_counter() - t0) * 1000.0

    assert bool(np.all(np.any(_to_bool(ra.success), axis=-1)))
    assert bool(np.all(np.any(rb.success, axis=-1)))
    assert float(np.max(np.min(_to_np(ra.position_error), axis=-1))) < 1e-2
    assert float(np.max(np.min(rb.position_error, axis=-1))) < 1e-2

    # sample_configs + update_tool_pose_criteria (position-only)
    s_a = _to_np(ik_a.sample_configs(8))
    s_b = ik_b.sample_configs(8)
    assert s_a.shape == (8, ik_b.action_dim) and s_b.shape == (8, ik_b.action_dim)
    ik_a.update_tool_pose_criteria({ik_a.tool_frames[0]: tm_a.ToolPoseCriteria.track_position()})
    ik_b.update_tool_pose_criteria({ik_b.tool_frames[0]: ToolPoseCriteria.track_position()})
    ra_p = ik_a.solve_pose(tm_a.GoalToolPose(ik_a.tool_frames, _arr_a(pos_g[:1, :, :, :1, :]), _arr_a(quat_g[:1, :, :, :1, :])), current_state=q0_a)
    _sync_a()
    rb_p = ik_b.solve_pose(GoalToolPose(ik_b.tool_frames, pos_g[:1, :, :, :1, :], quat_g[:1, :, :, :1, :]), current_state=q0_b)
    assert bool(np.any(_to_bool(ra_p.success))) and bool(np.any(rb_p.success))
    assert ik_b.backend.validation_error_count == 0
    _record("04_IK", f"B=4,G=2 errB={float(np.max(np.min(rb.position_error, axis=-1)))*1e3:.2f}mm", t_a, t_b)


# ---------------------------------------------------------------------------
# 5. TrajectoryOptimizer (C-Space & Pose)
# ---------------------------------------------------------------------------
def test_ab_05_trajectory_optimizer_cspace_and_pose() -> None:
    to_mod_a = _mod_a("trajectory_optimizer")
    tm_a = _mod_a("types")
    to_a = to_mod_a.TrajectoryOptimizer(to_mod_a.TrajectoryOptimizerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", num_seeds=4, device_cfg=_device_a()
    ))
    to_b = TrajectoryOptimizer(TrajectoryOptimizerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", num_seeds=4, device_cfg=DeviceCfg("vulkan")
    ))
    q0_np = to_b.default_joint_state.position
    q1_np = q0_np + np.array([[0.25, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    q0_a = tm_a.JointState.from_position(_arr_a(q0_np), joint_names=to_a.joint_names)
    q1_a = tm_a.JointState.from_position(_arr_a(q1_np), joint_names=to_a.joint_names)
    q0_b = JointState.from_position(q0_np, joint_names=to_b.joint_names)
    q1_b = JointState.from_position(q1_np, joint_names=to_b.joint_names)

    t0 = time.perf_counter()
    ra_c = to_a.solve_cspace(q1_a, q0_a)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb_c = to_b.solve_cspace(q1_b, q0_b)
    t_b = (time.perf_counter() - t0) * 1000.0
    assert bool(_to_bool(ra_c.success).item()) and bool(rb_c.success.item())
    assert float(_to_np(ra_c.motion_time()).item()) > 0.0 and float(rb_c.motion_time().item()) > 0.0

    # Pose trajectory optimization (fresh solver for Side A so cspace solve state does not carry over)
    to_a_pose = to_mod_a.TrajectoryOptimizer(to_mod_a.TrajectoryOptimizerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", num_seeds=4, device_cfg=_device_a()
    )) if _is_curobo_mode() else to_a
    fk_b = to_b.compute_kinematics(q1_b).tool_poses
    goal_b = fk_b.as_goal()
    goal_a = tm_a.GoalToolPose(to_a_pose.tool_frames, _arr_a(goal_b.position), _arr_a(goal_b.quaternion))
    ra_p = to_a_pose.solve_pose(goal_a, q0_a)
    _sync_a()
    rb_p = to_b.solve_pose(goal_b, q0_b)
    assert bool(_to_bool(ra_p.success).item()) and bool(rb_p.success.item())
    assert to_b.backend.validation_error_count == 0
    _record("05_TrajOpt", f"cspace+pose T_b={rb_c.motion_time().item():.3f}s", t_a, t_b)


# ---------------------------------------------------------------------------
# 6. TrajectoryTimeOpt (Standalone IPM)
# ---------------------------------------------------------------------------
def test_ab_06_trajectory_timeopt_standalone() -> None:
    km_a = _mod_a("kinematics")
    tt_mod_a = _mod_a("trajectory_timeopt")
    kc_a = km_a.KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=_device_a())
    kc_b = KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg("vulkan"))
    to_a = tt_mod_a.TrajectoryTimeOpt(tt_mod_a.TrajectoryTimeOptCfg(robot=kc_a, batch_size=1, n_knots=16))
    to_b = TrajectoryTimeOpt(TrajectoryTimeOptCfg(robot=kc_b, batch_size=1, n_knots=16))
    q0 = np.asarray(kc_b.artifact.default_joint_position, dtype=np.float32)
    q1 = q0.copy()
    q1[0] += 0.3
    knots = np.linspace(q0, q1, 16, dtype=np.float32)[None, :, :]
    q0_2d = q0[None, :]
    q1_2d = q1[None, :]

    t0 = time.perf_counter()
    ra = to_a.timeopt(_arr_a(knots), _arr_a(q0_2d), _arr_a(q1_2d))
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = to_b.timeopt(knots, q0_2d, q1_2d)
    t_b = (time.perf_counter() - t0) * 1000.0

    dur_a = float(_to_np(ra.duration).reshape(-1)[0])
    dur_b = float(rb.duration.reshape(-1)[0])
    assert dur_a > 0.0 and dur_b > 0.0 and abs(dur_a - dur_b) < 2e-2
    _record("06_TimeOpt", f"dur_diff={abs(dur_a-dur_b):.2e}s", t_a, t_b)


# ---------------------------------------------------------------------------
# 7. MotionPlanner (C-Space, Pose, RRT) + BatchMotionPlanner (CPU & Vulkan)
# ---------------------------------------------------------------------------
def test_ab_07_motion_planner_cspace_pose_and_batch_vulkan() -> None:
    mp_mod_a = _mod_a("motion_planner")
    bmp_mod_a = _mod_a("batch_motion_planner")
    tm_a = _mod_a("types")
    mp_a = mp_mod_a.MotionPlanner(mp_mod_a.MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=_device_a()
    ))
    mp_b = MotionPlanner(MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=DeviceCfg("vulkan")
    ))
    q0_np = mp_b.default_joint_state.position
    q1_np = q0_np + np.array([[0.3, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    q0_a = tm_a.JointState.from_position(_arr_a(q0_np), joint_names=mp_a.joint_names)
    q1_a = tm_a.JointState.from_position(_arr_a(q1_np), joint_names=mp_a.joint_names)
    q0_b = JointState.from_position(q0_np, joint_names=mp_b.joint_names)
    q1_b = JointState.from_position(q1_np, joint_names=mp_b.joint_names)

    # C-space plan
    ra_c = mp_a.plan_cspace(q1_a, q0_a, max_attempts=3)
    _sync_a()
    rb_c = mp_b.plan_cspace(q1_b, q0_b, max_attempts=3)
    assert bool(_to_bool(ra_c.success).item()) and bool(rb_c.success.item())

    # Pose plan
    goal_b = mp_b.compute_kinematics(q1_b).tool_poses.as_goal()
    goal_a = tm_a.GoalToolPose(mp_a.tool_frames, _arr_a(goal_b.position), _arr_a(goal_b.quaternion))
    t0 = time.perf_counter()
    ra = mp_a.plan_pose(goal_a, q0_a, max_attempts=3)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = mp_b.plan_pose(goal_b, q0_b, max_attempts=3)
    t_b = (time.perf_counter() - t0) * 1000.0
    assert bool(_to_bool(ra.success).item()) and bool(rb.success.item())

    # BatchMotionPlanner on BOTH Side A and Side B (Vulkan)
    bmp_a = bmp_mod_a.BatchMotionPlanner(mp_mod_a.MotionPlannerCfg.create(
        robot="franka.yml", max_batch_size=2, device_cfg=_device_a()
    ))
    bmp_b = BatchMotionPlanner(MotionPlannerCfg.create(
        robot="franka.yml", max_batch_size=2, device_cfg=DeviceCfg("vulkan")
    ))
    g2_pos = np.concatenate([goal_b.position, goal_b.position], axis=0)
    g2_quat = np.concatenate([goal_b.quaternion, goal_b.quaternion], axis=0)
    q0_a2 = tm_a.JointState.from_position(_arr_a(np.repeat(q0_np, 2, axis=0)), joint_names=mp_a.joint_names)
    q0_b2 = JointState.from_position(np.repeat(q0_np, 2, axis=0), joint_names=mp_b.joint_names)
    ra_batch = bmp_a.plan_pose(tm_a.GoalToolPose(mp_a.tool_frames, _arr_a(g2_pos), _arr_a(g2_quat)), q0_a2, max_attempts=2)
    _sync_a()
    rb_batch = bmp_b.plan_pose(GoalToolPose(mp_b.tool_frames, g2_pos, g2_quat), q0_b2, max_attempts=2)
    assert bool(np.all(_to_bool(ra_batch.success))) and bool(np.all(rb_batch.success))
    assert mp_b.backend.validation_error_count == 0
    _record("07_MotionPlanner", "cspace+pose+batch(vk)_ok", t_a, t_b)


# ---------------------------------------------------------------------------
# 8. MotionPlanner Waypoints (Cartesian Path)
# ---------------------------------------------------------------------------
def test_ab_08_motion_planner_waypoints() -> None:
    mp_mod_a = _mod_a("motion_planner")
    tm_a = _mod_a("types")
    mp_a = mp_mod_a.MotionPlanner(mp_mod_a.MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=_device_a()
    ))
    mp_b = MotionPlanner(MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=DeviceCfg("vulkan")
    ))
    q0_b = mp_b.default_joint_state
    q0_a = tm_a.JointState.from_position(_arr_a(q0_b.position), joint_names=mp_a.joint_names)
    fk = mp_b.compute_kinematics(q0_b).tool_poses
    W = 6
    wp_pos = np.stack([fk.position[0, 0] + np.array([[0.0, 0.012 * i, 0.0]], dtype=np.float32) for i in range(W)], axis=0)[None, :, :, None, :]
    wp_quat = np.repeat(fk.quaternion[0, 0][None, None, :, None, :], W, axis=1)
    wps_b = GoalToolPose(mp_b.tool_frames, wp_pos, wp_quat)
    wps_a = tm_a.GoalToolPose(mp_a.tool_frames, _arr_a(wp_pos), _arr_a(wp_quat))

    t0 = time.perf_counter()
    ra = mp_a.plan_pose_waypoints(wps_a, q0_a, path_tolerance=(0.03, math.radians(15.0)), final_tolerance=(0.015, 0.15), max_attempts=3, outer_iterations=2)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = mp_b.plan_pose_waypoints(wps_b, q0_b, path_tolerance=(0.03, math.radians(15.0)), final_tolerance=(0.015, 0.15), max_attempts=3, outer_iterations=2)
    t_b = (time.perf_counter() - t0) * 1000.0

    pos_a = _to_np(ra.js_solution.position)
    pos_b = rb.js_solution.position
    assert np.all(np.isfinite(pos_a)) and np.all(np.isfinite(pos_b))
    assert bool(_to_bool(ra.success).item()) and bool(rb.success.item())
    end_fk = mp_b.compute_kinematics(pos_b[-1]).tool_poses.position[0, 0, 0]
    end_err = float(np.linalg.norm(end_fk - wp_pos[0, -1, 0, 0]))
    assert end_err < 0.03
    assert mp_b.backend.validation_error_count == 0
    _record("08_Waypoints", f"okA={bool(_to_bool(ra.success).item())}, okB={bool(rb.success.item())}, end_err={end_err*1e3:.1f}mm", t_a, t_b)


# ---------------------------------------------------------------------------
# 9. MotionPlanner Grasp (3-Phase) + Link Collision Masking
# ---------------------------------------------------------------------------
def test_ab_09_motion_planner_grasp_3phase_and_link_mask() -> None:
    mp_mod_a = _mod_a("motion_planner")
    tm_a = _mod_a("types")
    mp_a = mp_mod_a.MotionPlanner(mp_mod_a.MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", max_goalset=2, device_cfg=_device_a()
    ))
    mp_b = MotionPlanner(MotionPlannerCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", max_goalset=2, device_cfg=DeviceCfg("vulkan")
    ))
    # Verify link collision enable/disable API on both A and B
    mp_a.disable_link_collision(["panda_hand"])
    mp_a.enable_link_collision(["panda_hand"])
    mp_b.disable_link_collision(["panda_hand"])
    mp_b.enable_link_collision(["panda_hand"])

    q0_b = mp_b.default_joint_state
    q0_a = tm_a.JointState.from_position(_arr_a(q0_b.position), joint_names=mp_a.joint_names)
    fk = mp_b.compute_kinematics(q0_b).tool_poses
    pos = np.repeat(fk.position[:, :, :, None, :], 2, axis=3)
    quat = np.repeat(fk.quaternion[:, :, :, None, :], 2, axis=3)
    grasps_b = GoalToolPose(mp_b.tool_frames, pos, quat)
    grasps_a = tm_a.GoalToolPose(mp_a.tool_frames, _arr_a(pos), _arr_a(quat))

    t0 = time.perf_counter()
    ra = mp_a.plan_grasp(grasps_a, q0_a, grasp_approach_offset=-0.05, grasp_lift_offset=-0.05)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = mp_b.plan_grasp(grasps_b, q0_b, grasp_approach_offset=-0.05, grasp_lift_offset=-0.05)
    t_b = (time.perf_counter() - t0) * 1000.0

    assert ra.status and rb.status
    assert bool(_to_bool(ra.success).item()) and bool(rb.success.item())
    assert rb.grasp_interpolated_trajectory is not None
    assert np.all(np.isfinite(rb.grasp_interpolated_trajectory.position))
    assert mp_b.backend.validation_error_count == 0
    _record("09_Grasp3Phase", f"statusA={ra.status}, statusB={rb.status}", t_a, t_b)


# ---------------------------------------------------------------------------
# 10. MPC Closed-Loop (Cartesian + C-Space + Reset + NextAction) + JointTargetServo
# ---------------------------------------------------------------------------
def test_ab_10_mpc_closed_loop_cspace_reset_and_servo() -> None:
    mpc_mod_a = _mod_a("model_predictive_control")
    tm_a = _mod_a("types")
    mpc_a = mpc_mod_a.ModelPredictiveControl(mpc_mod_a.ModelPredictiveControlCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=_device_a()
    ))
    mpc_b = ModelPredictiveControl(ModelPredictiveControlCfg.create(
        robot="franka.yml", scene_model="collision_table.yml", device_cfg=DeviceCfg("vulkan")
    ))
    cur_b = mpc_b.default_joint_state
    cur_a = tm_a.JointState.from_position(_arr_a(cur_b.position), joint_names=mpc_a.joint_names)
    mpc_a.setup(cur_a)
    mpc_b.setup(cur_b)

    ee = mpc_b.tool_frames[0]
    p0 = mpc_b.compute_kinematics(cur_b).tool_poses.get_link_pose(ee)
    target_pos = p0.position + np.array([[0.0, 0.06, 0.0]], dtype=np.float32)
    goal_b = GoalToolPose.from_poses({ee: Pose(target_pos, p0.quaternion)})
    goal_a = tm_a.GoalToolPose.from_poses({ee: tm_a.Pose(_arr_a(target_pos), _arr_a(p0.quaternion))})
    mpc_a.update_goal_tool_poses(goal_a, run_ik=False)
    mpc_b.update_goal_tool_poses(goal_b, run_ik=False)

    servo_b = JointTargetServo(mpc_b.kinematics.get_joint_limits(), servo_dt_s=0.025)
    servo_b.reset(cur_b)
    t0 = time.perf_counter()
    for _ in range(8):
        ra = mpc_a.optimize_next_action(cur_a)
        _sync_a()
        cur_a = ra.next_action
    t_a = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(8):
        rb = mpc_b.optimize_action_sequence(cur_b)
        servo_b.set_target(rb.next_action)
        cur_b = servo_b.step(cur_b)
    t_b = (time.perf_counter() - t0) * 1000.0

    ra_seq = mpc_a.optimize_action_sequence(cur_a)
    _sync_a()
    assert ra_seq.action_sequence is not None and rb.action_sequence is not None

    err_a = float(_to_np(ra.position_error).item())
    err_b = float(rb.position_error.item())
    assert np.all(np.isfinite(_to_np(cur_a.position))) and np.all(np.isfinite(cur_b.position))
    assert err_a < 0.045 and err_b < 0.045

    # C-space update_goal_state + optimize_next_action + reset_robot
    q_goal_np = mpc_b.default_joint_state.position + np.array([[0.15, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    q0_mpc_a = tm_a.JointState.from_position(_arr_a(mpc_b.default_joint_state.position), joint_names=mpc_a.joint_names)
    mpc_a.reset_robot(q0_mpc_a)
    mpc_b.reset_robot(mpc_b.default_joint_state)
    mpc_a.update_goal_state(tm_a.JointState.from_position(_arr_a(q_goal_np), joint_names=mpc_a.joint_names))
    mpc_b.update_goal_state(JointState.from_position(q_goal_np, joint_names=mpc_b.joint_names))
    ra_n = mpc_a.optimize_next_action(q0_mpc_a)
    _sync_a()
    rb_n = mpc_b.optimize_next_action(mpc_b.default_joint_state)
    assert np.all(np.isfinite(_to_np(ra_n.next_action.position))) and np.all(np.isfinite(rb_n.next_action.position))
    if not _is_curobo_mode():
        assert np.allclose(_to_np(ra_n.next_action.position), rb_n.next_action.position, atol=2e-2)
    _record("10_MPC+Servo", f"errA={err_a*1e3:.1f}mm, errB={err_b*1e3:.1f}mm", t_a, t_b)


# ---------------------------------------------------------------------------
# 11. MotionRetargeter (Dual-Arm Multi-Tool)
# ---------------------------------------------------------------------------
def test_ab_11_motion_retargeter_dual_arm() -> None:
    rt_mod_a = _mod_a("motion_retargeter")
    tm_a = _mod_a("types")
    dual_art = load_robot_artifact_auto("dual_ur10e.yml")
    criteria_b = {f: ToolPoseCriteria.track_pose() for f in dual_art.tool_frames}
    criteria_a = {f: tm_a.ToolPoseCriteria.track_pose() for f in dual_art.tool_frames}
    rt_a = rt_mod_a.MotionRetargeter(rt_mod_a.MotionRetargeterCfg.create(
        robot="dual_ur10e.yml", tool_pose_criteria=criteria_a, num_seeds_global=16, device_cfg=_device_a()
    ))
    rt_b = MotionRetargeter(MotionRetargeterCfg.create(
        robot="dual_ur10e.yml", tool_pose_criteria=criteria_b, num_seeds_global=16, device_cfg=DeviceCfg("vulkan")
    ))
    q0_rt = rt_b.default_joint_state.position[0]
    dq = np.zeros_like(q0_rt)
    dq[0] = 0.06
    dq[6] = -0.06
    q_seq_gt = np.stack([q0_rt, q0_rt + 0.5 * dq, q0_rt + dq], axis=0).astype(np.float32)
    fk_seq = rt_b.kinematics.compute_kinematics(q_seq_gt).tool_poses
    # 5D SequenceGoalToolPose with non-zero reachable displacement: (F=3, B=1, L, G=1, 3/4)
    pos_seq_3d = fk_seq.position[:, 0, :, :]
    quat_seq_3d = fk_seq.quaternion[:, 0, :, :]
    pos_seq_5d = pos_seq_3d[:, None, :, None, :]
    quat_seq_5d = quat_seq_3d[:, None, :, None, :]
    seq_b = SequenceGoalToolPose(rt_b.tool_frames, pos_seq_5d, quat_seq_5d)
    seq_a = rt_mod_a.SequenceGoalToolPose(rt_a.tool_frames, _arr_a(pos_seq_5d), _arr_a(quat_seq_5d))

    t0 = time.perf_counter()
    ra = rt_a.solve_sequence(seq_a)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = rt_b.solve_sequence(seq_b)
    t_b = (time.perf_counter() - t0) * 1000.0

    q_a = _to_np(ra.joint_state.position).reshape(-1, rt_b.num_dof)
    q_b = rb.joint_state.position.reshape(-1, rt_b.num_dof)
    assert q_a.shape == q_b.shape == (3, rt_b.num_dof)
    if getattr(ra, "feasible", None) is not None:
        assert bool(np.all(_to_bool(ra.feasible)))
    assert bool(np.all(rb.feasible))
    if _is_curobo_mode():
        # Reorder Side A joints from rt_a.joint_names to rt_b.joint_names before FK comparison
        idx_map = [list(rt_a.joint_names).index(jn) for jn in rt_b.joint_names]
        q_a_aligned = q_a[:, idx_map]
    else:
        q_a_aligned = q_a
    fk_check_a = rt_b.kinematics.compute_kinematics(q_a_aligned).tool_poses.position[:, 0, :, :]
    fk_check_b = rt_b.kinematics.compute_kinematics(q_b).tool_poses.position[:, 0, :, :]
    retarget_err_a = float(np.max(np.linalg.norm(fk_check_a - pos_seq_3d, axis=-1)))
    retarget_err_b = float(np.max(np.linalg.norm(fk_check_b - pos_seq_3d, axis=-1)))
    assert retarget_err_a < 1.5e-2 and retarget_err_b < 1.5e-2
    assert rt_b.backend.validation_error_count == 0
    _record("11_Retargeter", f"dof={rt_b.num_dof}, errB={retarget_err_b*1e3:.2f}mm", t_a, t_b)


# ---------------------------------------------------------------------------
# 12. Mapper3D + FilterDepth + Static Obstacles + ESDF->Collision Integration
# ---------------------------------------------------------------------------
def test_ab_12_mapper3d_rgbd_lidar_esdf_mesh_features_and_collision() -> None:
    pm_a = _mod_a("perception")
    tm_a = _mod_a("types")
    sc_mod_a = _mod_a("scene")
    if _is_curobo_mode():
        cfg_a = pm_a.MapperCfg(
            voxel_size=0.05, truncation_distance=0.15, extent_meters_xyz=(1.2, 1.2, 1.2),
            extent_esdf_meters_xyz=(1.2, 1.2, 1.2), grid_center=(0, 0, 0.8),
            image_height=24, image_width=24, feature_dim=4, feature_grid_height=24, feature_grid_width=24,
            enable_static=True, device="cuda:0",
        )
        fa = pm_a.FilterDepth(image_shape=(24, 24), device="cuda")
    else:
        cfg_a = pm_a.MapperCfg(
            voxel_size=0.05, truncation_distance=0.15, extent_meters_xyz=(1.2, 1.2, 1.2),
            grid_center=(0, 0, 0.8), feature_dim=4, device_cfg=_device_a(),
        )
        fa = pm_a.FilterDepth(image_shape=(24, 24), device_cfg=_device_a())
    cfg_b = MapperCfg(
        voxel_size=0.05, truncation_distance=0.15, extent_meters_xyz=(1.2, 1.2, 1.2),
        grid_center=(0, 0, 0.8), feature_dim=4, device_cfg=DeviceCfg("vulkan"),
    )
    ma, mb = pm_a.Mapper(cfg_a), Mapper(cfg_b)
    fb = FilterDepth(image_shape=(24, 24), device_cfg=DeviceCfg("vulkan"))

    depth_3d = np.full((1, 24, 24), 1.0, dtype=np.float32)
    rgb_4d = np.full((1, 24, 24, 3), 128, dtype=np.uint8)
    intr = np.array([[25, 0, 12], [0, 25, 12], [0, 0, 1]], dtype=np.float32)
    feats = np.zeros((24, 24, 4), dtype=np.float32)
    feats[:, :, 0] = 1.0

    # Static obstacle stamping (use Cuboid so cuRobo SceneData.from_scene_cfg and vkrobo both stamp identically)
    static_sc_a = sc_mod_a.Scene(cuboid=[sc_mod_a.Cuboid(name="c0", dims=[0.2, 0.2, 0.2], pose=[0, 0, 0.7, 1, 0, 0, 0])])
    if _is_curobo_mode():
        sd_a = sc_mod_a.SceneData.from_scene_cfg(static_sc_a, device_cfg=_device_a())
        ma.update_static_obstacles(sd_a)
    else:
        ma.update_static_obstacles(static_sc_a)
    mb.update_static_obstacles(Scene(cuboid=[Cuboid(name="c0", dims=[0.2, 0.2, 0.2], pose=[0, 0, 0.7, 1, 0, 0, 0])]))

    t0 = time.perf_counter()
    da, _ = fa(_arr_a(depth_3d))
    if _is_curobo_mode():
        import torch  # type: ignore
        obs_a = tm_a.CameraObservation(
            rgb_image=_arr_a(rgb_4d, dtype=np.uint8),
            depth_image=da,
            intrinsics=_arr_a(intr[None, :, :]),
            pose=tm_a.Pose.from_list([0, 0, 0, 1, 0, 0, 0]),
            feature_grid=_arr_a(feats[None, :, :, :]).to(torch.float16),
        )
    else:
        obs_a = tm_a.CameraObservation(
            rgb_image=rgb_4d,
            depth_image=da,
            intrinsics=intr,
            pose=tm_a.Pose.from_list([0, 0, 0, 1, 0, 0, 0]),
            feature_grid=feats,
        )
    ma.integrate(obs_a)
    ea = _to_np(ma.compute_esdf().feature_tensor)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    db, _ = fb(depth_3d)
    mb.integrate(CameraObservation(
        rgb_image=rgb_4d, depth_image=db, intrinsics=intr, pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]), feature_grid=feats
    ))
    esdf_vg = mb.compute_esdf()
    eb = esdf_vg.feature_tensor
    t_b = (time.perf_counter() - t0) * 1000.0

    if _is_curobo_mode():
        free_mask = (ea > 0.0) & (eb > 0.0)
        assert bool(np.any(free_mask))
        esdf_err = float(np.max(np.abs(ea[free_mask] - eb[free_mask])))
        assert esdf_err < 0.12
    else:
        esdf_err = float(np.max(np.abs(ea - eb)))
        assert esdf_err < 1e-3
    assert mb.extract_mesh().vertices.shape[0] > 0
    assert mb.render(16, 16, intr, Pose.from_list([0, 0, 0, 1, 0, 0, 0])).depth.shape == (16, 16)
    matched = mb.extract_matching_feature_voxels(np.array([1, 0, 0, 0], dtype=np.float32))
    assert matched.voxels.centers.shape[0] > 0

    # Feed Mapper ESDF VoxelGrid directly into RobotCollisionChecker (Vulkan)
    cc_esdf = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config("franka.yml", device_cfg=DeviceCfg("vulkan")))
    cc_esdf.update_world(Scene(voxel=[esdf_vg]))
    wd, _ = cc_esdf.get_scene_self_collision_distance_from_joints(cc_esdf.kinematics.default_joint_position[None, None, :])
    assert np.all(np.isfinite(wd))

    # LiDAR integration + checkpoint roundtrip + decay_and_recycle
    mb.integrate(lidar_observation=LidarObservation(np.full((8, 32), 1.0, dtype=np.float32), Pose.from_list([0, 0, 0, 1, 0, 0, 0])))
    blocks_after_lidar = mb.active_block_count()
    assert blocks_after_lidar > 0
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "m.vkmc"
        mb.save_blocks(ckpt)
        mb2 = Mapper.load_blocks(ckpt, cfg_b)
        assert mb2.active_block_count() == blocks_after_lidar
    mb._native.decay_and_recycle(0.5, 0.01)
    assert mb.active_block_count() <= blocks_after_lidar
    assert mb._backend.validation_error_count == 0
    _record("12_Mapper3D", f"esdf_err={esdf_err:.2e}, blocks={blocks_after_lidar}", t_a, t_b)


# ---------------------------------------------------------------------------
# 13. PoseCalibration (ICP-only PoseDetector & Mesh-SDF SDFPoseDetector)
# ---------------------------------------------------------------------------
def test_ab_13_pose_calibration_icp_and_sdf() -> None:
    km_a = _mod_a("kinematics")
    pm_a = _mod_a("perception")
    tm_a = _mod_a("types")
    if _is_curobo_mode():
        ka = km_a.Kinematics(km_a.KinematicsCfg.from_robot_yaml_file(
            "franka.yml", load_tool_frames_with_mesh=True, device_cfg=_device_a()
        ))
    else:
        ka = km_a.Kinematics(km_a.KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=_device_a()))
    kb = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg("vulkan")))
    rma, rmb = pm_a.RobotMesh.from_kinematics(ka), RobotMesh.from_kinematics(kb)
    gt_b = Pose.from_list([0.08, -0.06, 0.04, 1.0, 0.0, 0.0, 0.0])
    gt_a = tm_a.Pose.from_list([0.08, -0.06, 0.04, 1.0, 0.0, 0.0, 0.0])
    # Perturbed initial guess (~4.7 cm offset from GT) to verify real convergence
    init_list = [0.11, -0.09, 0.06, 1.0, 0.0, 0.0, 0.0]
    init_b = Pose.from_list(init_list)
    init_a = tm_a.Pose.from_list(init_list)
    init_err = float(init_b.linear_distance(gt_b).item())
    assert init_err > 0.04
    obs_b = gt_b.transform_points(rmb.sample_surface_points(300, seed=3))
    if _is_curobo_mode():
        rma.update(ka.default_joint_position)
        sampled_a = rma.sample_surface_points(300)
        pts_a = sampled_a[0] if isinstance(sampled_a, tuple) else sampled_a
        obs_a = gt_a.transform_points(pts_a)
    else:
        obs_a = _arr_a(obs_b)

    # 1) ICP-only PoseDetector
    if _is_curobo_mode():
        icp_cfg_a = pm_a.DetectorCfg(n_rotation_samples=4, n_iterations_fine=20, distance_threshold_fine=0.1)
        sdf_cfg_a = pm_a.SDFDetectorCfg(max_iterations=25)
    else:
        icp_cfg_a = pm_a.DetectorCfg(rotation_samples=4, fine_iterations=20)
        sdf_cfg_a = pm_a.SDFDetectorCfg(rotation_samples=4, fine_iterations=20, surface_iterations=8)
    icp_a = pm_a.PoseDetector(rma, icp_cfg_a)
    icp_b = PoseDetector(rmb, DetectorCfg(rotation_samples=4, fine_iterations=20))
    ra_icp = icp_a.detect_from_points(obs_a, ka.default_joint_position, init_a)
    _sync_a()
    rb_icp = icp_b.detect_from_points(obs_b, kb.default_joint_position, init_b)
    err_icp_a = float(_to_np(ra_icp.pose.linear_distance(gt_a)).item())
    err_icp_b = float(rb_icp.pose.linear_distance(gt_b).item())
    assert rb_icp.success and math.isfinite(float(ra_icp.alignment_error))
    assert err_icp_a < init_err * 0.5 and err_icp_b < init_err * 0.5

    # 2) ICP + Mesh-SDF SDFPoseDetector
    t0 = time.perf_counter()
    ra = pm_a.SDFPoseDetector(rma, sdf_cfg_a).detect_from_points(obs_a, ka.default_joint_position, init_a)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rb = SDFPoseDetector(rmb, SDFDetectorCfg(rotation_samples=4, fine_iterations=20, surface_iterations=8)).detect_from_points(
        obs_b, kb.default_joint_position, init_b
    )
    t_b = (time.perf_counter() - t0) * 1000.0
    err_sdf_a = float(_to_np(ra.pose.linear_distance(gt_a)).item())
    err_sdf_b = float(rb.pose.linear_distance(gt_b).item())
    assert rb.success and math.isfinite(float(ra.alignment_error))
    assert err_sdf_a < init_err * 0.5 and err_sdf_b < init_err * 0.5
    _record("13_PoseCalib", f"init={init_err*1e3:.1f}mm->sdfB={err_sdf_b*1e3:.2f}mm", t_a, t_b)


# ---------------------------------------------------------------------------
# 14. RobotSegmenter (Depth Mask, Point Cloud Unprojection & Segmentation)
# ---------------------------------------------------------------------------
def test_ab_14_robot_segmenter_depth_and_pointcloud() -> None:
    pm_a = _mod_a("perception")
    tm_a = _mod_a("types")
    sa = pm_a.RobotSegmenter.from_robot_file("franka.yml", distance_threshold=0.05, device_cfg=_device_a())
    if _is_curobo_mode():
        import torch  # type: ignore
        if getattr(sa, "_ops_dtype", None) == torch.bfloat16:
            sa._ops_dtype = torch.float32
    sb = RobotSegmenter.from_robot_file("franka.yml", distance_threshold=0.05, device_cfg=DeviceCfg("vulkan"))
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml"))
    q = kin.default_joint_position
    js_a = tm_a.JointState.from_position(_arr_a(q[None, :]), joint_names=kin.joint_names)
    js_b = JointState.from_position(q[None, :], joint_names=kin.joint_names)
    depth_3d = np.full((1, 16, 16), 1.0, dtype=np.float32)
    intr_3d = np.array([[[20, 0, 8], [0, 20, 8], [0, 0, 1]]], dtype=np.float32)
    obs_a = tm_a.CameraObservation(
        depth_image=_arr_a(depth_3d), intrinsics=_arr_a(intr_3d),
        pose=tm_a.Pose.from_list([0, 0, 0, 1, 0, 0, 0]), depth_to_meter=1.0,
    )
    obs_b = CameraObservation(
        depth_image=depth_3d, intrinsics=intr_3d,
        pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]), depth_to_meter=1.0,
    )

    t0 = time.perf_counter()
    ma, fa = sa.get_robot_mask(obs_a, js_a)
    _sync_a()
    t_a = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    mb, fb = sb.get_robot_mask(obs_b, js_b)
    t_b = (time.perf_counter() - t0) * 1000.0
    tol = 2e-2 if _is_curobo_mode() else 1e-4
    assert np.array_equal(_to_bool(ma).reshape(16, 16), mb.reshape(16, 16))
    assert np.allclose(_to_np(fa).reshape(16, 16), fb.reshape(16, 16), atol=tol)

    # Point cloud unprojection + point cloud segmentation
    pc_a = _to_np(sa.get_pointcloud_from_depth(obs_a)).reshape(-1, 3)
    pc_b = sb.get_pointcloud_from_depth(obs_b).reshape(-1, 3)
    assert pc_a.shape == pc_b.shape and np.allclose(pc_a, pc_b, atol=tol)
    if not _is_curobo_mode():
        pm_cpu = sa.segment_point_cloud(pc_b, q)
        pm_vk = sb.segment_point_cloud(pc_b, q)
        assert np.array_equal(pm_cpu, pm_vk)
    _record("14_Segmenter", "depth+pc_exact_match", t_a, t_b)


# ---------------------------------------------------------------------------
# 15. SphereFit, RobotBuilder, DOF Locking/Reduction, Control Utils & General Optimizers
# ---------------------------------------------------------------------------
def test_ab_15_sphere_fit_builder_dof_reduction_control_and_optimizers() -> None:
    urdf = Path(get_assets_path()) / "robots" / "franka_description" / "franka_panda.urdf"
    parser = UrdfRobotParser(urdf)
    mesh = parser.get_link_geometry(parser.get_link_names_from_urdf()[0])
    assert mesh is not None
    assert estimate_sphere_count(mesh) >= 2
    r_vox = fit_spheres_to_mesh(mesh, num_spheres=4, fit_type=SphereFitType.VOXEL)
    r_mor = fit_spheres_to_mesh(mesh, num_spheres=4, fit_type=SphereFitType.MORPHIT, iterations=15)
    assert r_vox.num_spheres > 0 and r_mor.num_spheres > 0

    b = RobotBuilder(urdf, urdf.parent, ["panda_hand"])
    b.fit_collision_spheres(sphere_density=0.5)
    assert b.num_spheres > 0

    # lock_robot_joints (7 DOF -> 5 DOF) & FK parity
    art7 = load_robot_artifact_auto("franka.yml")
    q7 = art7.default_joint_position.copy()
    art5, active_map = native.lock_robot_joints(art7, [(5, float(q7[5])), (6, float(q7[6]))])
    assert art5.num_dof == 5 and len(active_map) == 5
    q5 = q7[np.asarray(active_map, dtype=np.int32)]
    fk7 = create_backend(art7, "vulkan").compute_kinematics(q7[None, :])
    fk5 = create_backend(art5, "vulkan").compute_kinematics(q5[None, :])
    assert np.allclose(fk7["tool_positions"], fk5["tool_positions"], atol=1e-4)

    # reduce_kinematics_dof (dual_ur10e 12 DOF -> single tool frame 6 DOF)
    dual_art = load_robot_artifact_auto("dual_ur10e.yml")
    red = native.reduce_kinematics_dof(dual_art, [0], False)
    assert red["artifact"].num_dof < dual_art.num_dof and red["artifact"].num_dof > 0

    # JointStateFilter (step response) + TrajectoryExecutionManager + SafeDeceleration
    jf_cfg = native.JointFilterConfig()
    jf_cfg.enable = True
    jf_cfg.teleport_mode = False
    jf_cfg.coeff.position = 0.5
    jf = native.JointStateFilter(jf_cfg)
    _ = jf.filter_joint_state(np.zeros((7,), dtype=np.float32))
    fout = jf.filter_joint_state(np.full((7,), 0.5, dtype=np.float32))
    assert fout["position"].shape == (7,)
    assert 0.0 < float(fout["position"][0]) <= 0.5

    mgr = native.TrajectoryExecutionManager(2, 0, 4)
    st_traj = np.linspace(0.0, 0.3, 4 * 7, dtype=np.float32)
    act_traj = np.linspace(0.0, 0.3, 2 * 7, dtype=np.float32)
    mgr.update_state_action_buffers(7, 4, st_traj, 2, act_traj)
    assert mgr.has_valid_next_command()
    cmd = mgr.get_next_command()
    assert cmd["position"].shape == (7,) and np.all(np.isfinite(cmd["position"]))

    sdec_cfg = native.SafeDecelerationConfig()
    sdec_cfg.action_horizon = 12
    sdec_cfg.dt = 0.02
    sdec_cfg.max_deceleration = 8.0
    sdec_cfg.deceleration_time = 0.24
    sdec = native.prepare_safe_deceleration_trajectory(
        np.zeros((7,), dtype=np.float32), np.full((7,), 1.0, dtype=np.float32), sdec_cfg
    )
    assert sdec["used_deceleration"] is True
    assert sdec["positions"].shape == (12, 7) and sdec["velocities"].shape == (12, 7)
    assert float(np.max(np.abs(sdec["velocities"][-1]))) < float(np.max(np.abs(sdec["velocities"][0])))

    # General Optimizers (MPPI, LBFGSOpt, EvolutionStrategies, ScipyOpt, MultiStageOptimizer)
    rb = RosenbrockRollout(RosenbrockCfg(a=1.0, b=100.0, dimensions=2))
    x0 = np.array([[[-0.5, 0.5]]], dtype=np.float32)
    c0 = float(rb.evaluate_action(x0).costs_and_constraints.get_sum_cost()[0])
    x_opt = MultiStageOptimizer([
        MPPI(MPPICfg(num_iters=5, num_particles=16), [rb]),
        LBFGSOpt(LBFGSOptCfg(num_iters=30), [rb]),
    ]).optimize(x0)
    assert float(rb.evaluate_action(x_opt).costs_and_constraints.get_sum_cost()[0]) < c0
    x_es = EvolutionStrategies(EvolutionStrategiesCfg(num_iters=15, num_particles=32), [rb]).optimize(x0)
    assert float(rb.evaluate_action(x_es).costs_and_constraints.get_sum_cost()[0]) < c0
    assert float(rb.evaluate_action(ScipyOpt(ScipyOptCfg(maxiter=30), [rb]).optimize(x0)).costs_and_constraints.get_sum_cost()[0]) < 1e-2
    _record("15_Utils+Optim", f"spheres={r_vox.num_spheres}/{r_mor.num_spheres}, dof5/red_ok", 0.0, 0.0)
