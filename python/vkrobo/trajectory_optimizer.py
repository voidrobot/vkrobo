# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""B-spline trajectory optimizer (1:1 Top-Down API compatible with curobo.trajectory_optimizer)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vkrobo._native import as_f32, create_backend, load_robot_artifact_auto, native
from vkrobo.kinematics import Kinematics, KinematicsCfg, KinematicsState
from vkrobo.scene import Scene, SceneData
from vkrobo.types import DeviceCfg, GoalToolPose, JointState, Pose, SplineLayout


@dataclass
class TrajectoryOptimizerResult:
    success: np.ndarray
    solution: np.ndarray
    js_solution: JointState
    interpolated_trajectory: Optional[JointState] = None
    interpolated_last_tstep: Optional[np.ndarray] = None
    position_error: Optional[np.ndarray] = None
    rotation_error: Optional[np.ndarray] = None
    trajectory_dt: float = 0.025
    trajectory_source: str = "trajopt"
    solve_time: float = 0.0
    total_time: float = 0.0
    collision_cost: Optional[np.ndarray] = None
    cost: Optional[np.ndarray] = None
    path_position_error: Optional[np.ndarray] = None
    path_rotation_error: Optional[np.ndarray] = None
    debug_info: Dict[str, Any] = field(default_factory=dict)

    def get_interpolated_plan(self) -> JointState:
        return self.interpolated_trajectory if self.interpolated_trajectory is not None else self.js_solution

    def motion_time(self) -> np.ndarray:
        steps = int(self.js_solution.position.shape[-2]) if self.js_solution.position.ndim >= 2 else 1
        return np.array([max(0, steps - 1) * float(self.trajectory_dt)], dtype=np.float32)

    def clone(self) -> "TrajectoryOptimizerResult":
        return TrajectoryOptimizerResult(
            success=self.success.copy(),
            solution=self.solution.copy(),
            js_solution=self.js_solution.clone(),
            interpolated_trajectory=None if self.interpolated_trajectory is None else self.interpolated_trajectory.clone(),
            interpolated_last_tstep=None if self.interpolated_last_tstep is None else self.interpolated_last_tstep.copy(),
            position_error=None if self.position_error is None else self.position_error.copy(),
            rotation_error=None if self.rotation_error is None else self.rotation_error.copy(),
            trajectory_dt=self.trajectory_dt,
            trajectory_source=self.trajectory_source,
            solve_time=self.solve_time,
            total_time=self.total_time,
        )


@dataclass
class TrajectoryOptimizerCfg:
    robot: Any = "franka.yml"
    scene_model: Optional[Any] = None
    self_collision_check: bool = True
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    num_seeds: int = 4
    num_knots: int = 16
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    minimum_trajectory_dt: float = 0.002
    maximum_trajectory_dt: float = 0.2
    interpolation_dt: float = 0.025
    optimizer_collision_activation_distance: float = 0.01
    enable_timeopt: bool = True
    use_cuda_graph: bool = False

    @classmethod
    def create(
        cls,
        robot: str | Path | Any = "franka.yml",
        scene_model: Optional[Any] = None,
        self_collision_check: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
        num_seeds: int = 4,
        num_knots: Optional[int] = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        minimum_trajectory_dt: float = 0.002,
        maximum_trajectory_dt: float = 0.2,
        interpolation_dt: float = 0.025,
        optimizer_collision_activation_distance: float = 0.01,
        enable_timeopt: bool = True,
        **kwargs,
    ) -> "TrajectoryOptimizerCfg":
        return cls(
            robot=robot,
            scene_model=scene_model,
            self_collision_check=self_collision_check,
            device_cfg=device_cfg or DeviceCfg(),
            num_seeds=int(num_seeds),
            num_knots=16 if num_knots is None else int(num_knots),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            minimum_trajectory_dt=float(minimum_trajectory_dt),
            maximum_trajectory_dt=float(maximum_trajectory_dt),
            interpolation_dt=float(interpolation_dt),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            enable_timeopt=bool(enable_timeopt),
        )


class TrajectoryOptimizer:
    """B-spline trajectory optimizer backed by C++17 + Vulkan libvkrobo."""

    def __init__(self, config: TrajectoryOptimizerCfg, scene_collision_checker: Optional[Any] = None) -> None:
        self.config = config
        self.artifact = load_robot_artifact_auto(config.robot)
        self.backend = create_backend(self.artifact, config.device_cfg.backend)
        self.kinematics = Kinematics(KinematicsCfg(self.artifact, config.device_cfg), backend=self.backend)
        self._scene_data = SceneData(Scene.create(config.scene_model) if config.scene_model is not None else Scene())

        ncfg = native.TrajectoryOptimizationConfig()
        ncfg.num_seeds = int(config.num_seeds)
        ncfg.num_knots = int(config.num_knots)
        ncfg.minimum_dt = float(config.minimum_trajectory_dt)
        ncfg.maximum_dt = float(config.maximum_trajectory_dt)
        ncfg.interpolation_dt = float(config.interpolation_dt)
        ncfg.position_tolerance = float(config.position_tolerance)
        ncfg.orientation_tolerance = float(config.orientation_tolerance)
        ncfg.collision_activation_distance = float(config.optimizer_collision_activation_distance)
        ncfg.enable_timeopt = bool(config.enable_timeopt)
        self._native = native.TrajectoryOptimizer(self.backend, ncfg, self._scene_data.runtime)
        self._info = self._native.info()

    @property
    def action_dim(self) -> int:
        return int(self._info["num_dof"])

    @property
    def action_horizon(self) -> int:
        return int(self._info["num_knots"])

    @property
    def horizon(self) -> int:
        return int(self._info["trajectory_steps"])

    @property
    def native_horizon(self) -> int:
        return int(self._info["native_horizon"])

    @property
    def spline_layout(self) -> SplineLayout:
        return SplineLayout(num_knots=self.action_horizon)

    @property
    def joint_names(self) -> List[str]:
        return list(self.artifact.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        return list(self.artifact.tool_frames)

    @property
    def default_joint_state(self) -> JointState:
        return self.kinematics.default_joint_state

    def compute_kinematics(self, state: JointState | np.ndarray) -> KinematicsState:
        return self.kinematics.compute_kinematics(state)

    def reset_seed(self) -> None:
        pass

    def destroy(self) -> None:
        pass

    def solve_cspace(
        self,
        goal_state: JointState,
        current_state: JointState,
        finetune_attempts: int = -1,
        **kwargs,
    ) -> TrajectoryOptimizerResult:
        t0 = time.perf_counter()
        s = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        g = as_f32(goal_state.position).reshape(-1)[: self.action_dim]
        raw = self._native.solve_cspace(s, g, int(finetune_attempts))
        dt = time.perf_counter() - t0
        traj_dt = float(raw["trajectory_dt"])
        js = JointState(
            position=raw["position"],
            velocity=raw["velocity"],
            acceleration=raw["acceleration"],
            jerk=raw["jerk"],
            joint_names=self.joint_names,
            dt=np.array([traj_dt], dtype=np.float32),
        )
        H = int(raw["position"].shape[0])
        return TrajectoryOptimizerResult(
            success=np.array([bool(raw["success"])], dtype=bool),
            solution=raw["position"][None, None, :, :],
            js_solution=js,
            interpolated_trajectory=js.clone(),
            interpolated_last_tstep=np.array([H], dtype=np.int32),
            trajectory_dt=traj_dt,
            solve_time=dt,
            total_time=dt,
            cost=np.array([float(raw["cost"])], dtype=np.float32),
            collision_cost=np.array([float(raw["collision_cost"])], dtype=np.float32),
        )

    def solve_pose(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        current_state: JointState,
        finetune_attempts: int = 1,
        **kwargs,
    ) -> TrajectoryOptimizerResult:
        from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        ik = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=self.artifact,
                scene_model=self._scene_data.scene,
                device_cfg=self.config.device_cfg,
            )
        )
        ik_res = ik.solve_pose(goal_tool_poses, current_state=current_state)
        if not bool(np.any(ik_res.success)):
            H = self.horizon
            z = np.zeros((H, self.action_dim), dtype=np.float32)
            js = JointState.from_position(z, joint_names=self.joint_names)
            return TrajectoryOptimizerResult(
                success=np.array([False], dtype=bool),
                solution=z[None, None, :, :],
                js_solution=js,
                interpolated_trajectory=js,
                interpolated_last_tstep=np.array([0], dtype=np.int32),
                position_error=ik_res.position_error,
                rotation_error=ik_res.rotation_error,
            )
        res = self.solve_cspace(ik_res.js_solution, current_state, finetune_attempts=finetune_attempts)
        res.position_error = ik_res.position_error
        res.rotation_error = ik_res.rotation_error
        return res


__all__ = ["TrajectoryOptimizer", "TrajectoryOptimizerCfg", "TrajectoryOptimizerResult"]
