# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Common data types (1:1 Top-Down API compatible with curobo.types, zero PyTorch)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vkrobo._native import as_f32


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, norm, 1.0)
    out = q / safe
    return np.where(norm > 1e-12, out, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1).astype(np.float32)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return np.stack([
        np.stack([r00, r01, r02], axis=-1),
        np.stack([r10, r11, r12], axis=-1),
        np.stack([r20, r21, r22], axis=-1),
    ], axis=-2).astype(np.float32)


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    lead = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    out = np.zeros((Rf.shape[0], 4), dtype=np.float64)
    for i, m in enumerate(Rf):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            out[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            out[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            out[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            out[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return _quat_normalize(out.reshape(*lead, 4).astype(np.float32))


@dataclass
class DeviceCfg:
    """Backend/dtype descriptor compatible with curobo.types.DeviceCfg (zero PyTorch)."""

    device: str = "cpu"
    dtype: Any = np.float32
    collision_geometry_dtype: Any = np.float32
    collision_gradient_dtype: Any = np.float32
    collision_distance_dtype: Any = np.float32

    @classmethod
    def from_basic(cls, device: str = "cpu", dev_id: int = 0) -> "DeviceCfg":
        return cls(device=device)

    def cpu(self) -> "DeviceCfg":
        return DeviceCfg(device="cpu", dtype=self.dtype)

    def to_device(self, data: Any) -> np.ndarray:
        return as_f32(data)

    @property
    def backend(self) -> str:
        d = str(self.device).lower()
        return "vulkan" if d in ("vulkan", "gpu", "cuda", "cuda:0") else "cpu"


@dataclass
class ContentPath:
    robot_config_root_path: Optional[str] = None
    robot_urdf_root_path: Optional[str] = None
    robot_asset_root_path: Optional[str] = None
    scene_config_root_path: Optional[str] = None
    robot_config_file: Optional[str] = None
    scene_config_file: Optional[str] = None


@dataclass
class SplineLayout:
    num_knots: int = 16
    control_space: str = "BSPLINE_3"
    interpolation_steps: int = 4

    @property
    def degree(self) -> int:
        if "4" in str(self.control_space):
            return 4
        return 3

    @property
    def padding(self) -> int:
        return self.degree

    @property
    def reference_intervals(self) -> int:
        return max(1, (self.num_knots - 1) * self.interpolation_steps)

    @property
    def native_horizon(self) -> int:
        return self.reference_intervals + 1


@dataclass
class Pose:
    """3D rigid pose with position (xyz) and unit quaternion (wxyz)."""

    position: Optional[np.ndarray] = None
    quaternion: Optional[np.ndarray] = None
    rotation: Optional[np.ndarray] = None
    batch_size: int = 1
    name: str = "ee_link"
    normalize_rotation: bool = False

    def __post_init__(self) -> None:
        if self.position is not None:
            self.position = as_f32(self.position)
            if self.position.ndim == 1:
                self.position = self.position[None, :]
            self.batch_size = int(self.position.shape[0])
        if self.quaternion is not None:
            self.quaternion = as_f32(self.quaternion)
            if self.quaternion.ndim == 1:
                self.quaternion = self.quaternion[None, :]
            if self.normalize_rotation:
                self.quaternion = _quat_normalize(self.quaternion)
        elif self.rotation is not None:
            self.rotation = as_f32(self.rotation)
            self.quaternion = _rotmat_to_quat(self.rotation)
            if self.quaternion.ndim == 1:
                self.quaternion = self.quaternion[None, :]
        elif self.position is not None:
            q = np.zeros((self.batch_size, 4), dtype=np.float32)
            q[:, 0] = 1.0
            self.quaternion = q

    @classmethod
    def from_list(cls, pose: Sequence[float], device_cfg: Optional[DeviceCfg] = None,
                  q_xyzw: bool = False, name: str = "ee_link") -> "Pose":
        arr = as_f32(pose).reshape(-1)
        if arr.size != 7:
            raise ValueError(f"Expected 7-element pose [x,y,z,qw,qx,qy,qz], got {arr.size}")
        pos = arr[:3][None, :]
        q = arr[3:7]
        if q_xyzw:
            q = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)
        return cls(position=pos, quaternion=q[None, :], name=name, normalize_rotation=True)

    @classmethod
    def from_batch_list(cls, poses: Sequence[Sequence[float]], device_cfg: Optional[DeviceCfg] = None,
                        q_xyzw: bool = False, name: str = "ee_link") -> "Pose":
        arr = as_f32(poses)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[-1] != 7:
            raise ValueError(f"Expected [..., 7] pose batch, got {arr.shape}")
        pos = arr[..., :3]
        q = arr[..., 3:7]
        if q_xyzw:
            q = np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)
        return cls(position=pos, quaternion=q, name=name, normalize_rotation=True)

    @classmethod
    def from_numpy(cls, position: np.ndarray, quaternion: np.ndarray,
                   device_cfg: Optional[DeviceCfg] = None, name: str = "ee_link") -> "Pose":
        return cls(position=as_f32(position), quaternion=as_f32(quaternion), name=name)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, name: str = "ee_link") -> "Pose":
        M = as_f32(matrix)
        if M.ndim == 2:
            M = M[None, :, :]
        pos = M[:, :3, 3]
        quat = _rotmat_to_quat(M[:, :3, :3])
        return cls(position=pos, quaternion=quat, name=name)

    @classmethod
    def from_euler_xyz(cls, euler_xyz: np.ndarray, position: Optional[np.ndarray] = None) -> "Pose":
        e = as_f32(euler_xyz)
        if e.ndim == 1:
            e = e[None, :]
        cx, sx = np.cos(0.5 * e[:, 0]), np.sin(0.5 * e[:, 0])
        cy, sy = np.cos(0.5 * e[:, 1]), np.sin(0.5 * e[:, 1])
        cz, sz = np.cos(0.5 * e[:, 2]), np.sin(0.5 * e[:, 2])
        # Extrinsic XYZ: Rz * Ry * Rx
        qw = cz * cy * cx + sz * sy * sx
        qx = cz * cy * sx - sz * sy * cx
        qy = cz * sy * cx + sz * cy * sx
        qz = sz * cy * cx - cz * sy * sx
        q = np.stack([qw, qx, qy, qz], axis=-1).astype(np.float32)
        pos = np.zeros((e.shape[0], 3), dtype=np.float32) if position is None else as_f32(position)
        return cls(position=pos, quaternion=q)

    @classmethod
    def from_euler_xyz_intrinsic(cls, euler_xyz: np.ndarray, position: Optional[np.ndarray] = None) -> "Pose":
        e = as_f32(euler_xyz)
        if e.ndim == 1:
            e = e[None, :]
        cx, sx = np.cos(0.5 * e[:, 0]), np.sin(0.5 * e[:, 0])
        cy, sy = np.cos(0.5 * e[:, 1]), np.sin(0.5 * e[:, 1])
        cz, sz = np.cos(0.5 * e[:, 2]), np.sin(0.5 * e[:, 2])
        # Intrinsic XYZ: Rx * Ry * Rz
        qw = cx * cy * cz - sx * sy * sz
        qx = sx * cy * cz + cx * sy * sz
        qy = cx * sy * cz - sx * cy * sz
        qz = cx * cy * sz + sx * sy * cz
        q = np.stack([qw, qx, qy, qz], axis=-1).astype(np.float32)
        pos = np.zeros((e.shape[0], 3), dtype=np.float32) if position is None else as_f32(position)
        return cls(position=pos, quaternion=q)

    def get_rotation_matrix(self) -> np.ndarray:
        return _quat_to_rotmat(self.quaternion)

    def get_matrix(self) -> np.ndarray:
        R = self.get_rotation_matrix()
        lead = R.shape[:-2]
        M = np.zeros((*lead, 4, 4), dtype=np.float32)
        M[..., :3, :3] = R
        M[..., :3, 3] = self.position
        M[..., 3, 3] = 1.0
        return M

    def to_list(self, q_xyzw: bool = False) -> List[float]:
        assert self.position is not None and self.quaternion is not None
        p = self.position.reshape(-1, 3)[0]
        q = self.quaternion.reshape(-1, 4)[0]
        if q_xyzw:
            q = np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)
        return [float(x) for x in np.concatenate([p, q])]

    def clone(self) -> "Pose":
        return Pose(
            position=None if self.position is None else self.position.copy(),
            quaternion=None if self.quaternion is None else self.quaternion.copy(),
            name=self.name,
        )

    def to(self, device_cfg: Optional[DeviceCfg] = None, device: Any = None) -> "Pose":
        return self.clone()

    def inverse(self) -> "Pose":
        q_inv = _quat_conj(_quat_normalize(self.quaternion))
        R_inv = _quat_to_rotmat(q_inv)
        p_inv = -np.einsum("...ij,...j->...i", R_inv, self.position)
        return Pose(position=p_inv.astype(np.float32), quaternion=q_inv, name=self.name)

    def multiply(self, other: "Pose") -> "Pose":
        R1 = self.get_rotation_matrix()
        pos = self.position + np.einsum("...ij,...j->...i", R1, other.position)
        quat = _quat_mul(self.quaternion, other.quaternion)
        return Pose(position=pos.astype(np.float32), quaternion=_quat_normalize(quat), name=self.name)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        assert self.position is not None
        pts = as_f32(points)
        R = self.get_rotation_matrix()
        if pts.ndim == 2 and R.ndim == 3 and R.shape[0] == 1:
            return (pts @ R[0].T + self.position[0]).astype(np.float32)
        return (np.einsum("...ij,...nj->...ni", R, pts) + self.position[..., None, :]).astype(np.float32)

    def linear_distance(self, other: "Pose") -> np.ndarray:
        assert self.position is not None and other.position is not None
        return np.linalg.norm(self.position - other.position, axis=-1).astype(np.float32)

    def angular_distance(self, other: "Pose") -> np.ndarray:
        q1 = _quat_normalize(self.quaternion)
        q2 = _quat_normalize(other.quaternion)
        dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
        return (2.0 * np.arccos(dot)).astype(np.float32)

    def distance(self, other: "Pose", use_phi3: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        return self.linear_distance(other), self.angular_distance(other)


@dataclass
class JointState:
    """Joint state container compatible with curobo.types.JointState."""

    position: np.ndarray
    velocity: Optional[np.ndarray] = None
    acceleration: Optional[np.ndarray] = None
    joint_names: Optional[List[str]] = None
    jerk: Optional[np.ndarray] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    dt: Optional[np.ndarray] = None
    aux_data: Dict[str, Any] = field(default_factory=dict)
    knot: Optional[np.ndarray] = None
    knot_dt: Optional[np.ndarray] = None
    control_space: Optional[str] = None

    def __post_init__(self) -> None:
        self.position = as_f32(self.position)
        if self.velocity is not None:
            self.velocity = as_f32(self.velocity)
        if self.acceleration is not None:
            self.acceleration = as_f32(self.acceleration)
        if self.jerk is not None:
            self.jerk = as_f32(self.jerk)
        if self.dt is not None:
            self.dt = as_f32(self.dt)

    @classmethod
    def from_position(cls, position: Any, joint_names: Optional[List[str]] = None) -> "JointState":
        return cls(position=as_f32(position), joint_names=list(joint_names) if joint_names else None)

    @classmethod
    def from_numpy(cls, joint_names: Optional[List[str]], position: np.ndarray,
                   velocity: Optional[np.ndarray] = None, acceleration: Optional[np.ndarray] = None,
                   jerk: Optional[np.ndarray] = None, device_cfg: Optional[DeviceCfg] = None) -> "JointState":
        return cls(
            position=as_f32(position),
            velocity=None if velocity is None else as_f32(velocity),
            acceleration=None if acceleration is None else as_f32(acceleration),
            jerk=None if jerk is None else as_f32(jerk),
            joint_names=list(joint_names) if joint_names else None,
            device_cfg=device_cfg or DeviceCfg(),
        )

    @classmethod
    def from_list(cls, position: Sequence[float], velocity: Optional[Sequence[float]] = None,
                  acceleration: Optional[Sequence[float]] = None,
                  device_cfg: Optional[DeviceCfg] = None) -> "JointState":
        return cls(
            position=as_f32(position),
            velocity=None if velocity is None else as_f32(velocity),
            acceleration=None if acceleration is None else as_f32(acceleration),
            device_cfg=device_cfg or DeviceCfg(),
        )

    @classmethod
    def zeros(cls, size: Tuple[int, ...], device_cfg: Optional[DeviceCfg] = None,
              joint_names: Optional[List[str]] = None) -> "JointState":
        z = np.zeros(size, dtype=np.float32)
        return cls(
            position=z.copy(),
            velocity=z.copy(),
            acceleration=z.copy(),
            jerk=z.copy(),
            joint_names=list(joint_names) if joint_names else None,
            device_cfg=device_cfg or DeviceCfg(),
        )

    def clone(self) -> "JointState":
        return JointState(
            position=self.position.copy(),
            velocity=None if self.velocity is None else self.velocity.copy(),
            acceleration=None if self.acceleration is None else self.acceleration.copy(),
            jerk=None if self.jerk is None else self.jerk.copy(),
            joint_names=None if self.joint_names is None else list(self.joint_names),
            device_cfg=self.device_cfg,
            dt=None if self.dt is None else self.dt.copy(),
            aux_data=copy.deepcopy(self.aux_data),
        )

    def to(self, device_cfg: Optional[DeviceCfg] = None) -> "JointState":
        out = self.clone()
        if device_cfg is not None:
            out.device_cfg = device_cfg
        return out

    def copy_(self, other: "JointState", allow_clone: bool = True) -> "JointState":
        self.position = other.position.copy()
        self.velocity = None if other.velocity is None else other.velocity.copy()
        self.acceleration = None if other.acceleration is None else other.acceleration.copy()
        self.jerk = None if other.jerk is None else other.jerk.copy()
        if other.joint_names is not None:
            self.joint_names = list(other.joint_names)
        return self

    def unsqueeze(self, dim: int = 0) -> "JointState":
        return JointState(
            position=np.expand_dims(self.position, axis=dim),
            velocity=None if self.velocity is None else np.expand_dims(self.velocity, axis=dim),
            acceleration=None if self.acceleration is None else np.expand_dims(self.acceleration, axis=dim),
            jerk=None if self.jerk is None else np.expand_dims(self.jerk, axis=dim),
            joint_names=None if self.joint_names is None else list(self.joint_names),
            device_cfg=self.device_cfg,
            dt=self.dt,
        )

    def squeeze(self, dim: int = 0) -> "JointState":
        def _sq(x: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if x is None:
                return None
            if x.ndim > abs(dim) and x.shape[dim] == 1:
                return np.squeeze(x, axis=dim)
            return x
        return JointState(
            position=_sq(self.position),
            velocity=_sq(self.velocity),
            acceleration=_sq(self.acceleration),
            jerk=_sq(self.jerk),
            joint_names=None if self.joint_names is None else list(self.joint_names),
            device_cfg=self.device_cfg,
            dt=self.dt,
        )

    def reorder(self, target_joint_names: List[str]) -> "JointState":
        if self.joint_names is None:
            raise ValueError("Cannot reorder JointState without joint_names")
        idx = [self.joint_names.index(n) for n in target_joint_names]
        return JointState(
            position=self.position[..., idx],
            velocity=None if self.velocity is None else self.velocity[..., idx],
            acceleration=None if self.acceleration is None else self.acceleration[..., idx],
            jerk=None if self.jerk is None else self.jerk[..., idx],
            joint_names=list(target_joint_names),
            device_cfg=self.device_cfg,
            dt=self.dt,
        )

    def reindex(self, target_joint_names: List[str]) -> "JointState":
        return self.reorder(target_joint_names)

    def __getitem__(self, idx: Any) -> "JointState":
        return JointState(
            position=self.position[idx],
            velocity=None if self.velocity is None else self.velocity[idx],
            acceleration=None if self.acceleration is None else self.acceleration[idx],
            jerk=None if self.jerk is None else self.jerk[idx],
            joint_names=None if self.joint_names is None else list(self.joint_names),
            device_cfg=self.device_cfg,
            dt=self.dt,
        )


@dataclass
class ToolPose:
    """Multi-link tool poses with shape [B, H, L, 3] and [B, H, L, 4] (wxyz)."""

    tool_frames: List[str]
    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self) -> None:
        self.tool_frames = list(self.tool_frames)
        self.position = as_f32(self.position)
        self.quaternion = as_f32(self.quaternion)
        if self.position.ndim == 3:
            self.position = self.position[:, None, :, :]
        if self.quaternion.ndim == 3:
            self.quaternion = self.quaternion[:, None, :, :]

    @property
    def batch_size(self) -> int:
        return int(self.position.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.position.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.position.shape[2])

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.position.shape)

    def get_link_pose(self, link_name: str, make_contiguous: bool = False) -> Pose:
        idx = self.tool_frames.index(link_name)
        pos = self.position[:, :, idx, :]
        quat = self.quaternion[:, :, idx, :]
        if pos.shape[1] == 1:
            pos = pos[:, 0, :]
            quat = quat[:, 0, :]
        return Pose(position=np.ascontiguousarray(pos), quaternion=np.ascontiguousarray(quat), name=link_name)

    def to_dict(self, make_contiguous: bool = True) -> Dict[str, Pose]:
        return {name: self.get_link_pose(name, make_contiguous=make_contiguous) for name in self.tool_frames}

    def reorder_links(self, ordered_tool_frames: List[str]) -> "ToolPose":
        idx = [self.tool_frames.index(n) for n in ordered_tool_frames]
        return ToolPose(
            tool_frames=list(ordered_tool_frames),
            position=self.position[:, :, idx, :],
            quaternion=self.quaternion[:, :, idx, :],
        )

    def as_goal(self, ordered_tool_frames: Optional[List[str]] = None) -> "GoalToolPose":
        tp = self.reorder_links(ordered_tool_frames) if ordered_tool_frames else self
        return GoalToolPose(
            tool_frames=list(tp.tool_frames),
            position=tp.position[:, :, :, None, :],
            quaternion=tp.quaternion[:, :, :, None, :],
        )

    def clone(self) -> "ToolPose":
        return ToolPose(list(self.tool_frames), self.position.copy(), self.quaternion.copy())


@dataclass
class GoalToolPose:
    """Goalset tool poses with shape [B, H, L, G, 3] and [B, H, L, G, 4] (wxyz)."""

    tool_frames: List[str]
    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self) -> None:
        self.tool_frames = list(self.tool_frames)
        self.position = as_f32(self.position)
        self.quaternion = as_f32(self.quaternion)
        if self.position.ndim == 4:
            self.position = self.position[:, None, :, :, :]
        if self.quaternion.ndim == 4:
            self.quaternion = self.quaternion[:, None, :, :, :]

    @classmethod
    def from_poses(
        cls,
        pose_dict: Dict[str, Pose],
        ordered_tool_frames: Optional[List[str]] = None,
        num_goalset: int = 1,
    ) -> "GoalToolPose":
        frames = list(ordered_tool_frames) if ordered_tool_frames else list(pose_dict.keys())
        pos_list, quat_list = [], []
        for name in frames:
            p = pose_dict[name]
            pos = as_f32(p.position)
            quat = as_f32(p.quaternion)
            if pos.ndim == 1:
                pos = pos[None, None, None, :]
            elif pos.ndim == 2:
                B = pos.shape[0]
                if num_goalset > 1 and B % num_goalset == 0:
                    pos = pos.reshape(B // num_goalset, 1, num_goalset, 3)
                else:
                    pos = pos[:, None, None, :]
            elif pos.ndim == 3:
                pos = pos[:, None, :, :]
            if quat.ndim == 1:
                quat = quat[None, None, None, :]
            elif quat.ndim == 2:
                B = quat.shape[0]
                if num_goalset > 1 and B % num_goalset == 0:
                    quat = quat.reshape(B // num_goalset, 1, num_goalset, 4)
                else:
                    quat = quat[:, None, None, :]
            elif quat.ndim == 3:
                quat = quat[:, None, :, :]
            pos_list.append(pos)
            quat_list.append(quat)
        pos_arr = np.stack(pos_list, axis=2)
        quat_arr = np.stack(quat_list, axis=2)
        return cls(tool_frames=frames, position=pos_arr, quaternion=quat_arr)

    @property
    def batch_size(self) -> int:
        return int(self.position.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.position.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.position.shape[2])

    @property
    def num_goalset(self) -> int:
        return int(self.position.shape[3])

    def get_link_pose(self, link_name: str) -> Pose:
        idx = self.tool_frames.index(link_name)
        return Pose(position=self.position[:, 0, idx, 0, :], quaternion=self.quaternion[:, 0, idx, 0, :], name=link_name)

    def to_dict(self) -> Dict[str, Pose]:
        return {name: self.get_link_pose(name) for name in self.tool_frames}

    def reorder_links(self, ordered_tool_frames: List[str]) -> "GoalToolPose":
        idx = [self.tool_frames.index(n) for n in ordered_tool_frames]
        return GoalToolPose(
            tool_frames=list(ordered_tool_frames),
            position=self.position[:, :, idx, :, :],
            quaternion=self.quaternion[:, :, idx, :, :],
        )

    def clone(self) -> "GoalToolPose":
        return GoalToolPose(list(self.tool_frames), self.position.copy(), self.quaternion.copy())


@dataclass
class SequenceGoalToolPose:
    """Sequence of multi-link tool poses across time frames [F, B, L, 3/4] or [F, L, 3/4]."""

    tool_frames: List[str]
    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self) -> None:
        self.tool_frames = list(self.tool_frames)
        self.position = as_f32(self.position)
        self.quaternion = as_f32(self.quaternion)

    @property
    def num_frames(self) -> int:
        return int(self.position.shape[0])

    @property
    def num_envs(self) -> int:
        return int(self.position.shape[1]) if self.position.ndim >= 4 else 1

    @property
    def num_links(self) -> int:
        return len(self.tool_frames)

    @property
    def num_goalset(self) -> int:
        return int(self.position.shape[-2]) if self.position.ndim == 5 else 1

    def get_frame(self, t: int) -> GoalToolPose:
        p = self.position[t]
        q = self.quaternion[t]
        if p.ndim == 2:
            # [L, 3] -> [1, 1, L, 1, 3]
            p = p[None, None, :, None, :]
            q = q[None, None, :, None, :]
        elif p.ndim == 3:
            # [B, L, 3] -> [B, 1, L, 1, 3]
            p = p[:, None, :, None, :]
            q = q[:, None, :, None, :]
        elif p.ndim == 4:
            # [B, L, G, 3] -> [B, 1, L, G, 3]
            p = p[:, None, :, :, :]
            q = q[:, None, :, :, :]
        else:
            raise ValueError(f"Unsupported SequenceGoalToolPose frame ndim={p.ndim}")
        return GoalToolPose(self.tool_frames, p, q)

    def clone(self) -> "SequenceGoalToolPose":
        return SequenceGoalToolPose(list(self.tool_frames), self.position.copy(), self.quaternion.copy())


class PoseErrorFrame(IntEnum):
    WORLD = 0
    GOAL = 1


@dataclass
class ToolPoseCriteria:
    xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    rpy: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    non_terminal_scale: float = 0.1
    error_frame: PoseErrorFrame = PoseErrorFrame.WORLD
    terminal_tolerance: Optional[Tuple[float, float]] = None
    path_tolerance: Optional[Tuple[float, float]] = None
    enforce_path_tolerance: bool = False
    enforce_terminal_tolerance: bool = False
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    @classmethod
    def track_position(cls, xyz=(1.0, 1.0, 1.0), *, error_frame=PoseErrorFrame.WORLD,
                       device_cfg: Optional[DeviceCfg] = None) -> "ToolPoseCriteria":
        return cls(xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])), rpy=(0.0, 0.0, 0.0),
                   error_frame=error_frame, device_cfg=device_cfg or DeviceCfg())

    @classmethod
    def track_orientation(cls, rpy=(0.001, 0.001, 0.001), non_terminal_scale: float = 1.0, *,
                          error_frame=PoseErrorFrame.WORLD,
                          device_cfg: Optional[DeviceCfg] = None) -> "ToolPoseCriteria":
        return cls(xyz=(0.0, 0.0, 0.0), rpy=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                   non_terminal_scale=float(non_terminal_scale),
                   error_frame=error_frame, device_cfg=device_cfg or DeviceCfg())

    @classmethod
    def track_pose(cls, xyz=(1.0, 1.0, 1.0), rpy=(1.0, 1.0, 1.0), non_terminal_scale: float = 0.1, *,
                   error_frame=PoseErrorFrame.WORLD,
                   device_cfg: Optional[DeviceCfg] = None) -> "ToolPoseCriteria":
        return cls(xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                   rpy=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                   non_terminal_scale=float(non_terminal_scale),
                   error_frame=error_frame, device_cfg=device_cfg or DeviceCfg())

    @classmethod
    def track_position_and_orientation(cls, xyz=(1.0, 1.0, 1.0), rpy=(1.0, 1.0, 1.0),
                                       non_terminal_scale: float = 0.1, **kwargs) -> "ToolPoseCriteria":
        return cls.track_pose(xyz=xyz, rpy=rpy, non_terminal_scale=non_terminal_scale, **kwargs)

    @classmethod
    def linear_motion(cls, axis: Optional[int] = None, non_terminal_scale: float = 1.0,
                      project_distance_to_goal: Optional[float] = None, *,
                      direction: Optional[Sequence[float]] = None,
                      rotation_axis: Optional[int] = None,
                      error_frame: Optional[PoseErrorFrame] = None,
                      device_cfg: Optional[DeviceCfg] = None) -> "ToolPoseCriteria":
        return cls(xyz=(1.0, 1.0, 1.0), rpy=(1.0, 1.0, 1.0),
                   non_terminal_scale=float(non_terminal_scale),
                   error_frame=error_frame or PoseErrorFrame.GOAL,
                   device_cfg=device_cfg or DeviceCfg())

    @classmethod
    def disabled(cls, *, device_cfg: Optional[DeviceCfg] = None) -> "ToolPoseCriteria":
        return cls(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), non_terminal_scale=0.0,
                   device_cfg=device_cfg or DeviceCfg())


@dataclass
class ToolRelativeTransformTarget:
    reference_frame: str
    target_frame: str
    target_pose: Pose


@dataclass
class ToolRelativeTransformCriteria:
    position_weight: float = 1.0
    orientation_weight: float = 1.0


@dataclass
class ToolVelocityLimitCriteria:
    max_linear_velocity: float = 1.0
    max_angular_velocity: float = 2.0


@dataclass
class RobotState:
    joint_state: JointState
    joint_torque: Optional[np.ndarray] = None
    cuda_robot_model_state: Optional[Any] = None

    @property
    def tool_poses(self) -> Optional[ToolPose]:
        return None if self.cuda_robot_model_state is None else self.cuda_robot_model_state.tool_poses

    @property
    def robot_spheres(self) -> Optional[np.ndarray]:
        return None if self.cuda_robot_model_state is None else self.cuda_robot_model_state.robot_spheres

    def clone(self) -> "RobotState":
        return RobotState(
            joint_state=self.joint_state.clone(),
            joint_torque=None if self.joint_torque is None else self.joint_torque.copy(),
            cuda_robot_model_state=self.cuda_robot_model_state,
        )


@dataclass
class CameraObservation:
    depth_image: np.ndarray
    intrinsics: np.ndarray
    pose: Pose
    rgb_image: Optional[np.ndarray] = None
    feature_grid: Optional[np.ndarray] = None
    instance_image: Optional[np.ndarray] = None
    image_segmentation: Optional[np.ndarray] = None
    depth_to_meter: float = 1.0

    def __post_init__(self) -> None:
        self.depth_image = as_f32(self.depth_image)
        self.intrinsics = as_f32(self.intrinsics)


@dataclass
class LidarObservation:
    range_image: np.ndarray
    pose: Pose
    rgb_image: Optional[np.ndarray] = None
    valid_range_m: Tuple[float, float] = (0.1, 50.0)
    elevation_range_rad: Tuple[float, float] = (-0.523599, 0.523599)
    azimuth_range_rad: Tuple[float, float] = (-3.14159265, 3.14159265)
    feature_grid: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.range_image = as_f32(self.range_image)


__all__ = [
    "JointState",
    "RobotState",
    "Pose",
    "ToolPose",
    "GoalToolPose",
    "SequenceGoalToolPose",
    "ToolRelativeTransformTarget",
    "ToolRelativeTransformCriteria",
    "ToolVelocityLimitCriteria",
    "ToolPoseCriteria",
    "PoseErrorFrame",
    "CameraObservation",
    "LidarObservation",
    "ContentPath",
    "DeviceCfg",
    "SplineLayout",
]
