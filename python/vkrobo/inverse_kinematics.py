# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-seed inverse kinematics (1:1 Top-Down API compatible with curobo.inverse_kinematics)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vkrobo._native import as_f32, create_backend, load_robot_artifact_auto, native
from vkrobo.kinematics import Kinematics, KinematicsCfg, KinematicsState
from vkrobo.scene import Scene, SceneData
from vkrobo.types import DeviceCfg, GoalToolPose, JointState, Pose, ToolPoseCriteria


@dataclass
class InverseKinematicsResult:
    success: np.ndarray
    solution: np.ndarray
    js_solution: JointState
    position_error: np.ndarray
    rotation_error: np.ndarray
    goalset_index: np.ndarray
    collision_cost: Optional[np.ndarray] = None
    solve_time: float = 0.0
    total_time: float = 0.0
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    batch_size: int = 1
    num_seeds: int = 1

    def clone(self) -> "InverseKinematicsResult":
        return InverseKinematicsResult(
            success=self.success.copy(),
            solution=self.solution.copy(),
            js_solution=self.js_solution.clone(),
            position_error=self.position_error.copy(),
            rotation_error=self.rotation_error.copy(),
            goalset_index=self.goalset_index.copy(),
            collision_cost=None if self.collision_cost is None else self.collision_cost.copy(),
            solve_time=self.solve_time,
            total_time=self.total_time,
            position_tolerance=self.position_tolerance,
            orientation_tolerance=self.orientation_tolerance,
            batch_size=self.batch_size,
            num_seeds=self.num_seeds,
        )


@dataclass
class InverseKinematicsCfg:
    robot: Any = "franka.yml"
    scene_model: Optional[Any] = None
    self_collision_check: bool = True
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    num_seeds: int = 32
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.01
    position_rank_weight: float = 200.0
    orientation_rank_weight: float = 20.0
    cspace_rank_weight: float = 1.0
    max_batch_size: int = 1
    max_goalset: int = 1
    random_seed: int = 123
    use_cuda_graph: bool = False  # accepted for API compatibility

    @classmethod
    def create(
        cls,
        robot: str | Path | Any = "franka.yml",
        scene_model: Optional[Any] = None,
        self_collision_check: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
        num_seeds: int = 32,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        optimizer_collision_activation_distance: float = 0.01,
        max_batch_size: int = 1,
        max_goalset: int = 1,
        cspace_rank_weight: float = 1.0,
        position_rank_weight: Optional[float] = None,
        orientation_rank_weight: Optional[float] = None,
        **kwargs,
    ) -> "InverseKinematicsCfg":
        return cls(
            robot=robot,
            scene_model=scene_model,
            self_collision_check=self_collision_check,
            device_cfg=device_cfg or DeviceCfg(),
            num_seeds=int(num_seeds),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            max_batch_size=int(max_batch_size),
            max_goalset=int(max_goalset),
            cspace_rank_weight=float(cspace_rank_weight),
            position_rank_weight=200.0 if position_rank_weight is None else float(position_rank_weight),
            orientation_rank_weight=20.0 if orientation_rank_weight is None else float(orientation_rank_weight),
        )


class InverseKinematics:
    """Multi-seed collision-free IK solver backed by C++17 + Vulkan libvkrobo."""

    def __init__(self, config: InverseKinematicsCfg, scene_collision_checker: Optional[Any] = None) -> None:
        self.config = config
        self.artifact = load_robot_artifact_auto(config.robot)
        self.backend = create_backend(self.artifact, config.device_cfg.backend)
        self.kinematics = Kinematics(KinematicsCfg(self.artifact, config.device_cfg), backend=self.backend)
        self.scene_collision_checker = scene_collision_checker
        self._scene_data = SceneData(Scene.create(config.scene_model) if config.scene_model is not None else Scene())
        self._track_orientation = True
        self._seed_offset = 0

        ncfg = native.InverseKinematicsConfig()
        ncfg.num_seeds = int(config.num_seeds)
        ncfg.position_tolerance = float(config.position_tolerance)
        ncfg.orientation_tolerance = float(config.orientation_tolerance)
        ncfg.check_self_collision = bool(config.self_collision_check)
        ncfg.optimizer_collision_activation_distance = float(config.optimizer_collision_activation_distance)
        ncfg.collision_activation_distance = float(config.optimizer_collision_activation_distance)
        ncfg.position_rank_weight = float(config.position_rank_weight)
        ncfg.orientation_rank_weight = float(config.orientation_rank_weight)
        ncfg.cspace_rank_weight = float(config.cspace_rank_weight)
        self._native = native.InverseKinematics(self.backend, ncfg, self._scene_data.runtime)

    @property
    def action_dim(self) -> int:
        return int(self.artifact.num_dof)

    @property
    def joint_names(self) -> List[str]:
        return list(self.artifact.joint_names)

    @property
    def tool_frames(self) -> List[str]:
        return list(self.artifact.tool_frames)

    @property
    def default_joint_position(self) -> np.ndarray:
        return self.kinematics.default_joint_position

    @property
    def default_joint_state(self) -> JointState:
        return self.kinematics.default_joint_state

    def update_world(self, scene_cfg: Scene | Dict[str, Any] | str | Path) -> None:
        sc = Scene.create(scene_cfg)
        self._scene_data.scene = sc
        self._scene_data.runtime, self._scene_data.handles = sc.to_runtime(self._scene_data.runtime)

    def update_tool_pose_criteria(self, criteria: Dict[str, ToolPoseCriteria] | ToolPoseCriteria) -> None:
        if isinstance(criteria, ToolPoseCriteria):
            self._track_orientation = any(v > 0.0 for v in criteria.rpy)
        elif isinstance(criteria, dict) and criteria:
            first = next(iter(criteria.values()))
            self._track_orientation = any(v > 0.0 for v in first.rpy)

    def compute_kinematics(self, state: JointState | np.ndarray) -> KinematicsState:
        return self.kinematics.compute_kinematics(state)

    def get_active_js(self, full_js: JointState) -> JointState:
        return self.kinematics.get_active_js(full_js)

    def get_full_js(self, active_js: JointState) -> JointState:
        return self.kinematics.get_full_js(active_js)

    def reset_seed(self) -> None:
        self._seed_offset = 0

    def destroy(self) -> None:
        pass

    def sample_configs(self, num_samples: int, rejection_ratio: int = 10) -> np.ndarray:
        rng = np.random.default_rng(self.config.random_seed)
        bounds = np.asarray(self.artifact.joint_position_bounds, dtype=np.float32)
        return rng.uniform(bounds[0], bounds[1], size=(num_samples, self.action_dim)).astype(np.float32)

    def solve_pose(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        current_state: Optional[JointState] = None,
        seed_config: Optional[np.ndarray] = None,
        return_seeds: int = 1,
        run_optimizer: bool = True,
        tool_relative_transform_target: Any = None,
    ) -> InverseKinematicsResult:
        t0 = time.perf_counter()
        if isinstance(goal_tool_poses, Pose):
            goal_tool_poses = GoalToolPose.from_poses({self.tool_frames[0]: goal_tool_poses})
        if goal_tool_poses.tool_frames != self.tool_frames:
            goal_tool_poses = goal_tool_poses.reorder_links(self.tool_frames)

        B = goal_tool_poses.batch_size
        G = goal_tool_poses.num_goalset
        pos = np.ascontiguousarray(goal_tool_poses.position[:, 0, :, :, :], dtype=np.float32)
        quat = np.ascontiguousarray(goal_tool_poses.quaternion[:, 0, :, :, :], dtype=np.float32)

        cur_pos = None
        if current_state is not None:
            cp = as_f32(current_state.position)
            if cp.ndim == 1:
                cp = np.broadcast_to(cp[None, :], (B, self.action_dim)).copy()
            elif cp.shape[0] == 1 and B > 1:
                cp = np.broadcast_to(cp, (B, self.action_dim)).copy()
            cur_pos = np.ascontiguousarray(cp, dtype=np.float32)

        seed_arr = None if seed_config is None else as_f32(seed_config)
        raw = self._native.solve(
            pos.reshape(-1),
            quat.reshape(-1),
            B,
            G,
            int(return_seeds),
            cur_pos,
            seed_arr,
            self._scene_data.runtime,
            self._track_orientation,
            self._seed_offset,
        )
        dt = time.perf_counter() - t0
        sol = raw["solutions"]  # [B, S, D]
        succ = raw["success"]   # [B, S]
        pos_err = raw["position_errors"]
        ori_err = raw["orientation_errors"]
        gs_idx = raw["goalset_indices"]
        js = JointState.from_position(sol[:, 0, :] if return_seeds == 1 else sol, joint_names=self.joint_names)
        T = int(self.artifact.num_tool_frames)
        gs_out = (gs_idx[:, 0, 0] if T == 1 else gs_idx[:, 0, :]) if return_seeds == 1 else gs_idx
        return InverseKinematicsResult(
            success=succ[:, 0] if return_seeds == 1 else succ,
            solution=sol,
            js_solution=js,
            position_error=pos_err[:, 0] if return_seeds == 1 else pos_err,
            rotation_error=ori_err[:, 0] if return_seeds == 1 else ori_err,
            goalset_index=gs_out,
            collision_cost=raw["collision_costs"],
            solve_time=dt,
            total_time=dt,
            position_tolerance=self.config.position_tolerance,
            orientation_tolerance=self.config.orientation_tolerance,
            batch_size=B,
            num_seeds=int(return_seeds),
        )

    def solve_goalset(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        seed_config: Optional[np.ndarray] = None,
        return_seeds: int = 1,
        run_optimizer: bool = True,
    ) -> InverseKinematicsResult:
        return self.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            seed_config=seed_config,
            return_seeds=return_seeds,
            run_optimizer=run_optimizer,
        )


__all__ = ["InverseKinematics", "InverseKinematicsCfg", "InverseKinematicsResult"]
