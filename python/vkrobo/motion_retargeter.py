# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-tool IK/MPC motion retargeter (1:1 Top-Down API compatible with curobo.motion_retargeter)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vkrobo._native import create_backend, load_robot_artifact_auto, native
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.scene import Scene, SceneData
from vkrobo.types import DeviceCfg, GoalToolPose, JointState, SequenceGoalToolPose, ToolPoseCriteria


@dataclass
class RetargetResult:
    joint_state: JointState
    trajectory: Optional[JointState] = None
    feasible: Optional[np.ndarray] = None


@dataclass
class MotionRetargeterCfg:
    robot: Any = "dual_ur10e.yml"
    tool_pose_criteria: Dict[str, ToolPoseCriteria] = field(default_factory=dict)
    num_envs: int = 1
    use_mpc: bool = False
    self_collision_check: bool = True
    scene_model: Optional[Any] = None
    optimization_dt: float = 0.05
    num_seeds_global: int = 32
    num_seeds_local: int = 1
    steps_per_target: int = 4
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    @property
    def tool_frames(self) -> List[str]:
        return list(self.tool_pose_criteria.keys())

    @classmethod
    def create(
        cls,
        robot: str | Path | Any,
        tool_pose_criteria: Optional[Dict[str, ToolPoseCriteria]] = None,
        num_envs: int = 1,
        use_mpc: bool = False,
        self_collision_check: bool = True,
        scene_model: Optional[Any] = None,
        optimization_dt: float = 0.05,
        num_seeds_global: int = 32,
        num_seeds_local: int = 1,
        steps_per_target: int = 4,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        device_cfg: Optional[DeviceCfg] = None,
        **kwargs,
    ) -> "MotionRetargeterCfg":
        return cls(
            robot=robot,
            tool_pose_criteria=dict(tool_pose_criteria or {}),
            num_envs=int(num_envs),
            use_mpc=bool(use_mpc),
            self_collision_check=bool(self_collision_check),
            scene_model=scene_model,
            optimization_dt=float(optimization_dt),
            num_seeds_global=int(num_seeds_global),
            num_seeds_local=int(num_seeds_local),
            steps_per_target=int(steps_per_target),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            device_cfg=device_cfg or DeviceCfg(),
        )


class MotionRetargeter:
    """Multi-tool-frame IK/MPC retargeter backed by C++17 + Vulkan libvkrobo."""

    def __init__(self, config: MotionRetargeterCfg) -> None:
        self.config = config
        self.artifact = load_robot_artifact_auto(config.robot)
        self.backend = create_backend(self.artifact, config.device_cfg.backend)
        self.kinematics = Kinematics(KinematicsCfg(self.artifact, config.device_cfg), backend=self.backend)
        self._scene_data = SceneData(Scene.create(config.scene_model) if config.scene_model is not None else Scene())

        rcfg = native.MotionRetargeterConfig()
        rcfg.use_mpc = bool(config.use_mpc)
        rcfg.self_collision_check = bool(config.self_collision_check)
        rcfg.optimization_dt = float(config.optimization_dt)
        rcfg.num_seeds_global = int(config.num_seeds_global)
        rcfg.num_seeds_local = int(config.num_seeds_local)
        rcfg.position_tolerance = float(config.position_tolerance)
        rcfg.orientation_tolerance = float(config.orientation_tolerance)
        rcfg.steps_per_target = int(config.steps_per_target)
        self._native = native.MotionRetargeter(self.backend, rcfg, self._scene_data.runtime)

    @property
    def joint_names(self) -> List[str]:
        return list(self.artifact.joint_names)

    @property
    def num_dof(self) -> int:
        return int(self.artifact.num_dof)

    @property
    def action_dim(self) -> int:
        return self.num_dof

    @property
    def tool_frames(self) -> List[str]:
        return list(self.artifact.tool_frames)

    @property
    def default_joint_state(self) -> JointState:
        return self.kinematics.default_joint_state

    def reset(self) -> None:
        self._native.reset()

    def solve_frame(self, goal_tool_poses: GoalToolPose) -> RetargetResult:
        if goal_tool_poses.tool_frames != self.tool_frames:
            goal_tool_poses = goal_tool_poses.reorder_links(self.tool_frames)
        pos = np.ascontiguousarray(goal_tool_poses.position[0, 0, :, 0, :], dtype=np.float32)
        quat = np.ascontiguousarray(goal_tool_poses.quaternion[0, 0, :, 0, :], dtype=np.float32)
        raw = self._native.solve_frame(pos.reshape(-1), quat.reshape(-1))
        js = JointState(
            position=raw["joint_position"][None, :],
            velocity=raw["joint_velocity"][None, :],
            joint_names=self.joint_names,
        )
        traj = None
        if "mpc_trajectory" in raw:
            traj = JointState.from_position(raw["mpc_trajectory"], joint_names=self.joint_names)
        return RetargetResult(joint_state=js, trajectory=traj, feasible=np.array([bool(raw["feasible"])], dtype=bool))

    def solve_sequence(self, tool_poses: SequenceGoalToolPose) -> RetargetResult:
        pos = tool_poses.position
        quat = tool_poses.quaternion
        if pos.ndim == 5:
            pos = pos[:, 0, :, 0, :]
            quat = quat[:, 0, :, 0, :]
        elif pos.ndim == 4:
            pos = pos[:, 0, :, :]
            quat = quat[:, 0, :, :]
        if tool_poses.tool_frames != self.tool_frames:
            idx = [tool_poses.tool_frames.index(n) for n in self.tool_frames]
            pos = pos[:, idx, :]
            quat = quat[:, idx, :]
        raw = self._native.solve_sequence(np.ascontiguousarray(pos, dtype=np.float32),
                                          np.ascontiguousarray(quat, dtype=np.float32))
        js = JointState.from_position(raw["joint_positions"], joint_names=self.joint_names)
        traj = None
        if "mpc_trajectory" in raw:
            traj = JointState.from_position(raw["mpc_trajectory"], joint_names=self.joint_names)
        return RetargetResult(joint_state=js, trajectory=traj, feasible=raw["feasible"])


__all__ = ["GoalToolPose", "MotionRetargeter", "MotionRetargeterCfg", "RetargetResult", "SequenceGoalToolPose"]
