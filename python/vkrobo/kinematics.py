# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics and Jacobian module (1:1 Top-Down API compatible with curobo.kinematics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from vkrobo._native import as_f32, create_backend, load_robot_artifact_auto, native
from vkrobo.servo import JointLimits
from vkrobo.types import ContentPath, DeviceCfg, JointState, Pose, ToolPose


@dataclass
class KinematicsState:
    tool_poses: Optional[ToolPose] = None
    tool_jacobians: Optional[np.ndarray] = None
    robot_spheres: Optional[np.ndarray] = None
    robot_com: Optional[np.ndarray] = None
    cumul_transforms: Optional[np.ndarray] = None

    @property
    def tool_frames(self) -> List[str]:
        return [] if self.tool_poses is None else list(self.tool_poses.tool_frames)

    def get_link_spheres(self) -> Optional[np.ndarray]:
        return self.robot_spheres

    def clone(self) -> "KinematicsState":
        return KinematicsState(
            tool_poses=None if self.tool_poses is None else self.tool_poses.clone(),
            tool_jacobians=None if self.tool_jacobians is None else self.tool_jacobians.copy(),
            robot_spheres=None if self.robot_spheres is None else self.robot_spheres.copy(),
            robot_com=None if self.robot_com is None else self.robot_com.copy(),
            cumul_transforms=None if self.cumul_transforms is None else self.cumul_transforms.copy(),
        )

    def detach(self) -> "KinematicsState":
        return self.clone()


@dataclass
class KinematicsCfg:
    artifact: Any
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    robot_file: Optional[str] = None
    urdf_path: Optional[str] = None
    load_tool_frames_with_mesh: bool = False

    @classmethod
    def from_robot_yaml_file(
        cls,
        file_path: str | Path,
        tool_frames: Optional[List[str]] = None,
        device_cfg: Optional[DeviceCfg] = None,
        urdf_path: Optional[str | Path] = None,
        load_tool_frames_with_mesh: bool = False,
        **kwargs,
    ) -> "KinematicsCfg":
        art = load_robot_artifact_auto(file_path, tool_frames=tool_frames, urdf_path=urdf_path)
        return cls(
            artifact=art,
            device_cfg=device_cfg or DeviceCfg(),
            robot_file=str(file_path),
            urdf_path=None if urdf_path is None else str(urdf_path),
            load_tool_frames_with_mesh=load_tool_frames_with_mesh,
        )

    @classmethod
    def from_basic_urdf(
        cls,
        urdf_path: str | Path,
        base_link: str,
        tool_frames: List[str],
        device_cfg: Optional[DeviceCfg] = None,
    ) -> "KinematicsCfg":
        opts = native.UrdfLoadOptions()
        opts.base_link = base_link
        opts.tool_frames = list(tool_frames)
        art = native.load_robot_from_urdf(str(urdf_path), opts)
        return cls(artifact=art, device_cfg=device_cfg or DeviceCfg(), urdf_path=str(urdf_path))

    @classmethod
    def from_content_path(
        cls,
        content_path: ContentPath,
        tool_frames: Optional[List[str]] = None,
        device_cfg: Optional[DeviceCfg] = None,
        **kwargs,
    ) -> "KinematicsCfg":
        if not content_path.robot_config_file:
            raise ValueError("ContentPath.robot_config_file is required")
        return cls.from_robot_yaml_file(content_path.robot_config_file, tool_frames=tool_frames,
                                        device_cfg=device_cfg, **kwargs)

    @classmethod
    def from_config_file(cls, file_path: str | Path, tool_frames: Optional[List[str]] = None,
                         device_cfg: Optional[DeviceCfg] = None, urdf_path: Optional[str | Path] = None) -> "KinematicsCfg":
        return cls.from_robot_yaml_file(file_path, tool_frames=tool_frames, device_cfg=device_cfg, urdf_path=urdf_path)

    @property
    def dof(self) -> int:
        return int(self.artifact.num_dof)

    def get_joint_limits(self) -> JointLimits:
        return JointLimits.from_artifact(self.artifact)


class Kinematics:
    """Batched forward kinematics, Jacobians, and robot spheres backed by libvkrobo."""

    def __init__(
        self,
        config: KinematicsCfg,
        compute_jacobian: bool = True,
        compute_spheres: bool = True,
        compute_com: bool = False,
        backend: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.artifact = config.artifact
        self.compute_jacobian_flag = compute_jacobian
        self.compute_spheres_flag = compute_spheres
        self.compute_com_flag = compute_com
        self.backend = backend if backend is not None else create_backend(self.artifact, config.device_cfg.backend)

    def get_dof(self) -> int:
        return int(self.artifact.num_dof)

    @property
    def dof(self) -> int:
        return int(self.artifact.num_dof)

    @property
    def joint_names(self) -> List[str]:
        return list(self.artifact.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        return list(self.artifact.tool_frames)

    @property
    def base_link(self) -> str:
        return str(self.artifact.base_link)

    @property
    def total_spheres(self) -> int:
        return int(self.artifact.num_spheres)

    @property
    def default_joint_position(self) -> np.ndarray:
        return np.array(self.artifact.default_joint_position, dtype=np.float32)

    @property
    def default_joint_state(self) -> JointState:
        return JointState.from_position(self.default_joint_position[None, :], joint_names=self.joint_names)

    def get_joint_limits(self) -> JointLimits:
        return JointLimits.from_artifact(self.artifact)

    def get_active_js(self, full_js: JointState) -> JointState:
        if full_js.joint_names and full_js.joint_names != self.joint_names:
            return full_js.reorder(self.joint_names)
        return full_js.clone()

    def get_full_js(self, joint_state: JointState) -> JointState:
        return joint_state.clone()

    def compute_kinematics(self, joint_state: JointState | np.ndarray, idxs_env: Any = None) -> KinematicsState:
        q = joint_state.position if isinstance(joint_state, JointState) else as_f32(joint_state)
        if q.ndim == 1:
            B, H = 1, 1
            q_flat = q[None, :]
        elif q.ndim == 2:
            B, H = int(q.shape[0]), 1
            q_flat = q
        elif q.ndim == 3:
            B, H = int(q.shape[0]), int(q.shape[1])
            q_flat = q.reshape(B * H, -1)
        else:
            raise ValueError(f"Unsupported joint_state position ndim={q.ndim}")

        raw = self.backend.compute_kinematics(q_flat)
        T = int(self.artifact.num_tool_frames)
        S = int(self.artifact.num_spheres)
        D = int(self.artifact.num_dof)
        pos = raw["tool_positions"].reshape(B, H, T, 3)
        quat = raw["tool_quaternions_wxyz"].reshape(B, H, T, 4)
        jac = raw["tool_jacobians"].reshape(B, H, T, 6, D) if self.compute_jacobian_flag else None
        spheres = raw["robot_spheres"].reshape(B, H, S, 4) if self.compute_spheres_flag else None
        cumul = raw["cumul_transforms"].reshape(B, H, int(self.artifact.num_links), 3, 4)
        return KinematicsState(
            tool_poses=ToolPose(self.tool_frames, pos, quat),
            tool_jacobians=jac,
            robot_spheres=spheres,
            cumul_transforms=cumul,
        )

    def get_link_poses(self, joint_position: np.ndarray, query_link_names: List[str]) -> Pose:
        st = self.compute_kinematics(joint_position)
        assert st.tool_poses is not None
        if len(query_link_names) == 1:
            return st.tool_poses.get_link_pose(query_link_names[0])
        poses = [st.tool_poses.get_link_pose(ln) for ln in query_link_names]
        pos = np.stack([p.position for p in poses], axis=1)
        quat = np.stack([p.quaternion for p in poses], axis=1)
        return Pose(position=pos, quaternion=quat, name=query_link_names[0])

    def get_robot_as_spheres(self, q: np.ndarray, filter_valid: bool = True) -> np.ndarray:
        st = self.compute_kinematics(q)
        sph = st.robot_spheres
        if filter_valid and sph is not None:
            return sph[sph[..., 3] > 0.0]
        return sph


__all__ = ["Kinematics", "KinematicsCfg", "KinematicsState"]
