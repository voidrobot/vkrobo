# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Kinematics, Jacobian FD, Dynamics (RNEA/CRBA), URDF/Reducer tests (_src/robot, CPU & Vulkan)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vkrobo._native import native
from vkrobo.content import get_assets_path
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.types import DeviceCfg, JointState


@pytest.mark.parametrize("backend", ["cpu", "vulkan"])
def test_kinematics_fk_and_jacobian_fd(backend: str) -> None:
    cfg = KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg(device=backend))
    kin = Kinematics(cfg)
    assert kin.dof == 7
    assert len(kin.tool_frames) >= 1

    q = kin.default_joint_position.copy()
    st = kin.compute_kinematics(JointState.from_position(q[None, :], joint_names=kin.joint_names))
    p0 = st.tool_poses.position[0, 0, 0]
    jac = st.tool_jacobians[0, 0, 0, :3, :]  # [3, 7]

    eps = 1e-4
    fd_jac = np.zeros_like(jac)
    for j in range(kin.dof):
        qp = q.copy()
        qm = q.copy()
        qp[j] += eps
        qm[j] -= eps
        pp = kin.compute_kinematics(qp[None, :]).tool_poses.position[0, 0, 0]
        pm = kin.compute_kinematics(qm[None, :]).tool_poses.position[0, 0, 0]
        fd_jac[:, j] = (pp - pm) / (2.0 * eps)

    assert np.allclose(jac, fd_jac, atol=2e-3)
    if backend == "vulkan":
        assert kin.backend.validation_error_count == 0


def test_cpu_vs_vulkan_fk_and_dynamics_parity() -> None:
    kin_cpu = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg(device="cpu")))
    kin_vk = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg(device="vulkan")))

    q = np.stack([kin_cpu.default_joint_position, kin_cpu.default_joint_position + 0.1], axis=0).astype(np.float32)
    st_c = kin_cpu.compute_kinematics(q)
    st_v = kin_vk.compute_kinematics(q)
    assert np.allclose(st_c.tool_poses.position, st_v.tool_poses.position, atol=1e-4)
    assert np.allclose(st_c.robot_spheres, st_v.robot_spheres, atol=1e-4)

    # CRBA mass matrix SPD & symmetry
    M_c = kin_cpu.backend.compute_crba_forward(q)
    M_v = kin_vk.backend.compute_crba_forward(q)
    assert M_c.shape == (2, 7, 7)
    assert np.allclose(M_c, np.transpose(M_c, (0, 2, 1)), atol=1e-5)
    assert np.all(np.linalg.eigvalsh(M_c[0]) > 0.0)
    assert np.allclose(M_c, M_v, atol=1e-3)

    # RNEA forward dynamics
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    tau_c = kin_cpu.backend.compute_rnea_forward(q, qd, qdd)
    tau_v = kin_vk.backend.compute_rnea_forward(q, qd, qdd)
    assert tau_c.shape == (2, 7)
    assert np.allclose(tau_c, tau_v, atol=5e-4)


def test_urdf_loader_lock_joints_and_reducer() -> None:
    urdf = Path(get_assets_path()) / "robots" / "franka_description" / "franka_panda.urdf"
    cfg = KinematicsCfg.from_basic_urdf(urdf, base_link="panda_link0", tool_frames=["panda_hand"])
    assert cfg.dof >= 7

    art = cfg.artifact
    locked_art, active_map = native.lock_robot_joints(art, [(0, 0.1)])
    assert locked_art.num_dof == art.num_dof - 1
    assert len(active_map) == locked_art.num_dof

    red = native.reduce_kinematics_dof(art, [0], False)
    assert red["artifact"].num_dof <= art.num_dof
