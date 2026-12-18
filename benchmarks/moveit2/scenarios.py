# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for S1-S4 MoveIt 2 vs vkrobo A/B benchmark scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

FRANKA_JOINTS: List[str] = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]

# Panda default ready pose matching Isaac Sim & MoveIt
Q_HOME: List[float] = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]


@dataclass(frozen=True)
class BoxObstacle:
    name: str
    # [x, y, z, qw, qx, qy, qz]
    pose: Tuple[float, float, float, float, float, float, float]
    # [dx, dy, dz]
    dims: Tuple[float, float, float]


@dataclass(frozen=True)
class JointTask:
    name: str
    q_start: Tuple[float, ...]
    q_goal: Tuple[float, ...]


@dataclass(frozen=True)
class PoseTask:
    name: str
    q_start: Tuple[float, ...]
    # Target panda_hand pose in panda_link0 frame: [x, y, z, qw, qx, qy, qz]
    goal_pose: Tuple[float, float, float, float, float, float, float]


# ---------------------------------------------------------------------------
# S1: Static Wall Avoidance (Table + Center Divider Wall, 6 consecutive moves)
# ---------------------------------------------------------------------------
S1_OBSTACLES: List[BoxObstacle] = [
    BoxObstacle("table", (0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0), (2.0, 2.0, 0.10)),
    BoxObstacle("center_wall", (0.42, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0), (0.06, 0.10, 0.36)),
]

S1_WAYPOINTS: List[Tuple[float, ...]] = [
    (-0.55, -0.60, 0.0, -2.10, 0.0, 1.65, 0.785),  # Left-low
    (0.55, -0.60, 0.0, -2.10, 0.0, 1.65, 0.785),   # Right-low (must clear wall)
    (-0.45, -0.40, 0.15, -1.95, 0.0, 1.55, 0.785), # Left-mid
    (0.45, -0.40, -0.15, -1.95, 0.0, 1.55, 0.785), # Right-mid
    (-0.60, -0.70, 0.0, -2.25, 0.0, 1.70, 0.785),  # Left-back
    (0.60, -0.70, 0.0, -2.25, 0.0, 1.70, 0.785),   # Right-back
]

S1_TASKS: List[JointTask] = [
    JointTask(f"s1_leg_{i+1}", S1_WAYPOINTS[i], S1_WAYPOINTS[(i + 1) % len(S1_WAYPOINTS)])
    for i in range(len(S1_WAYPOINTS))
]

# ---------------------------------------------------------------------------
# S2: Cluttered Multi-Obstacle Workspace (Table + 5 obstacles, 8 task pairs)
# ---------------------------------------------------------------------------
S2_OBSTACLES: List[BoxObstacle] = [
    BoxObstacle("table", (0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0), (2.0, 2.0, 0.10)),
    BoxObstacle("pillar_center", (0.42, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0), (0.08, 0.08, 0.50)),
    BoxObstacle("pillar_left", (0.32, 0.28, 0.22, 1.0, 0.0, 0.0, 0.0), (0.08, 0.08, 0.44)),
    BoxObstacle("pillar_right", (0.32, -0.28, 0.22, 1.0, 0.0, 0.0, 0.0), (0.08, 0.08, 0.44)),
    BoxObstacle("top_bar", (0.48, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0), (0.12, 0.65, 0.06)),
    BoxObstacle("front_box", (0.58, 0.18, 0.14, 1.0, 0.0, 0.0, 0.0), (0.12, 0.12, 0.28)),
]

S2_TASKS: List[JointTask] = [
    JointTask("s2_1", (-0.65, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785), (0.65, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785)),
    JointTask("s2_2", (0.65, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785), (-0.30, -0.35, -0.25, -2.00, 0.0, 1.60, 0.785)),
    JointTask("s2_3", (-0.30, -0.35, -0.25, -2.00, 0.0, 1.60, 0.785), (0.30, -0.35, 0.25, -2.00, 0.0, 1.60, 0.785)),
    JointTask("s2_4", (0.30, -0.35, 0.25, -2.00, 0.0, 1.60, 0.785), (-0.75, -0.75, 0.10, -2.35, 0.0, 1.70, 0.785)),
    JointTask("s2_5", (-0.75, -0.75, 0.10, -2.35, 0.0, 1.70, 0.785), (0.75, -0.75, -0.10, -2.35, 0.0, 1.70, 0.785)),
    JointTask("s2_6", (0.75, -0.75, -0.10, -2.35, 0.0, 1.70, 0.785), (0.0, -0.95, 0.0, -2.45, 0.0, 1.55, 0.785)),
    JointTask("s2_7", (0.0, -0.95, 0.0, -2.45, 0.0, 1.55, 0.785), (-0.50, -0.45, 0.20, -1.90, 0.0, 1.55, 0.785)),
    JointTask("s2_8", (-0.50, -0.45, 0.20, -1.90, 0.0, 1.55, 0.785), (0.50, -0.45, -0.20, -1.90, 0.0, 1.55, 0.785)),
]

# ---------------------------------------------------------------------------
# S3: Dynamic Obstacle Reactive Avoidance
# ---------------------------------------------------------------------------
S3_STATIC_OBSTACLES: List[BoxObstacle] = [
    BoxObstacle("table", (0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0), (2.0, 2.0, 0.10)),
]
S3_DYN_DIMS: Tuple[float, float, float] = (0.14, 0.14, 0.28)
S3_Q_START: Tuple[float, ...] = (-0.45, -0.55, 0.0, -2.10, 0.0, 1.60, 0.785)
S3_Q_GOAL: Tuple[float, ...] = (0.45, -0.55, 0.0, -2.10, 0.0, 1.60, 0.785)
S3_DT: float = 0.025
S3_NUM_STEPS: int = 80
S3_MAX_JOINT_VEL: float = 1.5  # rad/s fair cap for both engines


def s3_dynamic_obstacle_at(step: int) -> BoxObstacle:
    t = step * S3_DT
    y = 0.24 * math.sin(2.0 * math.pi * 0.4 * t)
    return BoxObstacle(
        name="moving_box",
        pose=(0.42, y, 0.34, 1.0, 0.0, 0.0, 0.0),
        dims=S3_DYN_DIMS,
    )


# ---------------------------------------------------------------------------
# S5: 6-DoF Pose-Space Planning in Cluttered Multi-Obstacle Workspace
#     (Tests KDL IK + OMPL vs 32-seed collision-aware vkrobo IK + TrajOpt)
# ---------------------------------------------------------------------------
S5_OBSTACLES: List[BoxObstacle] = S2_OBSTACLES

# 8 reachable 6-DoF panda_hand poses (top-down / angled grasp orientations, wxyz)
# around the cluttered pillars and top bar.
S5_POSE_TASKS: List[PoseTask] = [
    PoseTask("s5_1", tuple(Q_HOME), (0.45, -0.22, 0.45, 0.0, 1.0, 0.0, 0.0)),
    PoseTask("s5_2", tuple(Q_HOME), (0.45,  0.22, 0.45, 0.0, 1.0, 0.0, 0.0)),
    PoseTask("s5_3", tuple(Q_HOME), (0.55, -0.18, 0.35, 0.0, 1.0, 0.0, 0.0)),
    PoseTask("s5_4", tuple(Q_HOME), (0.55,  0.18, 0.55, 0.0, 1.0, 0.0, 0.0)),
    PoseTask("s5_5", tuple(Q_HOME), (0.35, -0.42, 0.42, 0.0, 0.9239, -0.3827, 0.0)),
    PoseTask("s5_6", tuple(Q_HOME), (0.35,  0.42, 0.42, 0.0, 0.9239,  0.3827, 0.0)),
    PoseTask("s5_7", tuple(Q_HOME), (0.52,  0.00, 0.62, 0.0, 1.0, 0.0, 0.0)),
    PoseTask("s5_8", tuple(Q_HOME), (0.28,  0.00, 0.60, 0.0, 1.0, 0.0, 0.0)),
]

# ---------------------------------------------------------------------------
# S6: High-Resolution Depth (320x240, 2 cm voxels) 3D Mapping + Pose Planning
# ---------------------------------------------------------------------------
S6_GROUND_TRUTH_OBSTACLES: List[BoxObstacle] = [
    BoxObstacle("s6_wall_center", (0.44, 0.00, 0.28, 1.0, 0.0, 0.0, 0.0), (0.14, 0.36, 0.42)),
    BoxObstacle("s6_block_left",  (0.36, 0.32, 0.22, 1.0, 0.0, 0.0, 0.0), (0.18, 0.18, 0.36)),
    BoxObstacle("s6_block_right", (0.36, -0.32, 0.22, 1.0, 0.0, 0.0, 0.0), (0.18, 0.18, 0.36)),
]
S6_Q_START: Tuple[float, ...] = (-0.50, -0.60, 0.0, -2.15, 0.0, 1.65, 0.785)
S6_Q_GOAL: Tuple[float, ...] = (0.50, -0.60, 0.0, -2.15, 0.0, 1.65, 0.785)
S6_CAM_W = 320
S6_CAM_H = 240
S6_FX = 280.0
S6_FY = 280.0
S6_CX = 160.0
S6_CY = 120.0


# ---------------------------------------------------------------------------
# S4: Synthetic Depth Camera 3D Mapping + Obstacle Avoidance
# ---------------------------------------------------------------------------
S4_GROUND_TRUTH_OBSTACLES: List[BoxObstacle] = [
    BoxObstacle("s4_block_1", (0.44, 0.02, 0.24, 1.0, 0.0, 0.0, 0.0), (0.14, 0.16, 0.30)),
    BoxObstacle("s4_block_2", (0.34, -0.26, 0.20, 1.0, 0.0, 0.0, 0.0), (0.12, 0.12, 0.26)),
]
S4_Q_START: Tuple[float, ...] = (-0.50, -0.60, 0.0, -2.15, 0.0, 1.65, 0.785)
S4_Q_GOAL: Tuple[float, ...] = (0.50, -0.60, 0.0, -2.15, 0.0, 1.65, 0.785)

# Virtual depth camera intrinsics & pose looking from +X toward robot workspace
S4_CAM_W = 160
S4_CAM_H = 120
S4_FX = 140.0
S4_FY = 140.0
S4_CX = 80.0
S4_CY = 60.0
# Camera located at (1.15, 0.0, 0.45), looking along -X (world -X = cam +Z)
# Rotation matrix R_wc (columns are cam X, Y, Z in world):
# cam +Z = [-1, 0, 0], cam +X = [0, 1, 0], cam +Y = [0, 0, -1]
S4_CAM_POS = np.array([1.15, 0.0, 0.45], dtype=np.float32)
S4_CAM_R_WC = np.array(
    [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)
# Quaternion (wxyz) corresponding to S4_CAM_R_WC:
# trace = -1 -> q = (0.5, -0.5, -0.5, 0.5) check: let's compute exact from R_wc
def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / np.linalg.norm(q)


S4_CAM_QUAT_WXYZ = _rotmat_to_quat_wxyz(S4_CAM_R_WC)


def _synthesize_depth_generic(
    obstacles: List[BoxObstacle], w: int, h: int, fx: float, fy: float, cx: float, cy: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    dirs_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ S4_CAM_R_WC.T
    orig = S4_CAM_POS[None, None, :]

    t_best = np.full((h, w), np.inf, dtype=np.float32)
    for obs in obstacles:
        c = np.array(obs.pose[:3], dtype=np.float32)
        half = np.array(obs.dims, dtype=np.float32) * 0.5
        bmin = c - half
        bmax = c + half
        inv_d = np.where(np.abs(dirs_w) > 1e-7, 1.0 / np.where(np.abs(dirs_w) > 1e-7, dirs_w, 1.0), np.inf)
        t1 = (bmin - orig) * inv_d
        t2 = (bmax - orig) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)

    valid = np.isfinite(t_best) & (t_best < 3.0)
    t_safe = np.where(valid, t_best, 0.0)
    depth_m = t_safe.astype(np.float32)
    pts_w = (orig + dirs_w * t_safe[..., None])[valid].astype(np.float32)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return depth_m, K, pts_w


def synthesize_s4_depth_and_points() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _synthesize_depth_generic(S4_GROUND_TRUTH_OBSTACLES, S4_CAM_W, S4_CAM_H, S4_FX, S4_FY, S4_CX, S4_CY)


def synthesize_s6_depth_and_points() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _synthesize_depth_generic(S6_GROUND_TRUTH_OBSTACLES, S6_CAM_W, S6_CAM_H, S6_FX, S6_FY, S6_CX, S6_CY)


def trajectory_metrics(traj: np.ndarray, dt: float) -> Dict[str, float]:
    """Compute fair kinematic path metrics from an (N, 7) joint trajectory."""
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 2:
        return {"path_length_rad": 0.0, "max_vel_rad_s": 0.0, "max_acc_rad_s2": 0.0, "duration_s": 0.0}
    dq = np.diff(arr, axis=0)
    path_len = float(np.sum(np.linalg.norm(dq, axis=1)))
    vel = dq / max(dt, 1e-6)
    max_vel = float(np.max(np.abs(vel)))
    acc = np.diff(vel, axis=0) / max(dt, 1e-6) if len(vel) >= 2 else np.zeros((0, arr.shape[1]))
    max_acc = float(np.max(np.abs(acc))) if len(acc) >= 1 else 0.0
    jerk = np.diff(acc, axis=0) / max(dt, 1e-6) if len(acc) >= 2 else np.zeros((0, arr.shape[1]))
    max_jerk = float(np.max(np.abs(jerk))) if len(jerk) >= 1 else 0.0
    return {
        "path_length_rad": round(path_len, 4),
        "max_vel_rad_s": round(max_vel, 4),
        "max_acc_rad_s2": round(max_acc, 4),
        "max_jerk_rad_s3": round(max_jerk, 2),
        "duration_s": round((len(arr) - 1) * dt, 4),
    }
