# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Model Predictive Control solver (1:1 Top-Down API compatible with curobo.model_predictive_control)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vkrobo._native import as_f32, native
from vkrobo.kinematics import KinematicsState
from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.scene import Scene
from vkrobo.types import DeviceCfg, GoalToolPose, JointState, Pose


@dataclass
class ModelPredictiveControlResult:
    success: np.ndarray
    next_action: JointState
    action_sequence: JointState
    position_error: np.ndarray
    rotation_error: np.ndarray
    action_dt: float = 0.025
    solve_time: float = 0.0
    total_time: float = 0.0
    cost: float = 0.0
    collision_cost: float = 0.0


@dataclass
class ModelPredictiveControlCfg:
    robot: Any = "franka.yml"
    scene_model: Optional[Any] = None
    self_collision_check: bool = True
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    optimization_dt: float = 0.025
    interpolation_steps: int = 4
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.005
    warm_start_optimization_num_iters: int = 50
    cold_start_optimization_num_iters: int = 50
    num_seeds: int = 1
    use_graph_seed: bool = False
    use_cuda_graph: bool = False

    @classmethod
    def create(
        cls,
        robot: str | Path | Any = "franka.yml",
        scene_model: Optional[Any] = None,
        self_collision_check: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
        optimization_dt: float = 0.025,
        interpolation_steps: int = 4,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        optimizer_collision_activation_distance: float = 0.005,
        num_seeds: int = 1,
        use_graph_seed: bool = False,
        **kwargs,
    ) -> "ModelPredictiveControlCfg":
        return cls(
            robot=robot,
            scene_model=scene_model,
            self_collision_check=self_collision_check,
            device_cfg=device_cfg or DeviceCfg(),
            optimization_dt=float(optimization_dt),
            interpolation_steps=int(interpolation_steps),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            num_seeds=int(num_seeds),
            use_graph_seed=bool(use_graph_seed),
        )


class ModelPredictiveControl:
    """Receding-horizon MPC controller backed by C++17 + Vulkan MpcController."""

    def __init__(self, config: ModelPredictiveControlCfg, scene_collision_checker: Optional[Any] = None) -> None:
        self.config = config
        mp_cfg = MotionPlannerCfg.create(
            robot=config.robot,
            scene_model=config.scene_model,
            self_collision_check=config.self_collision_check,
            device_cfg=config.device_cfg,
            interpolation_dt=config.optimization_dt,
            position_tolerance=config.position_tolerance,
            orientation_tolerance=config.orientation_tolerance,
            optimizer_collision_activation_distance=config.optimizer_collision_activation_distance,
        )
        self._planner = MotionPlanner(mp_cfg)
        self.kinematics = self._planner.kinematics
        self.scene_collision_checker = self._planner.scene_collision_checker

        mpc_cfg = native.MpcConfig()
        mpc_cfg.iterations = int(config.warm_start_optimization_num_iters)
        mpc_cfg.trajectory_dt = float(config.optimization_dt)
        mpc_cfg.collision_activation_distance = float(config.optimizer_collision_activation_distance)
        self._native = native.MpcController(self._planner._native, mpc_cfg)
        self._info = self._native.info()
        self._initialized = False
        self._cartesian_initialized = False
        self._last_setup_q: Optional[np.ndarray] = None
        self._goal_pos: Optional[np.ndarray] = None
        self._goal_quat: Optional[np.ndarray] = None
        self.last_graph_seed_time: float = 0.0
        self.last_graph_seed_ik_time: float = 0.0
        self.last_graph_seed_graph_time: float = 0.0
        self.last_graph_seed_fit_time: float = 0.0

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
    def interpolation_steps(self) -> int:
        return int(self.config.interpolation_steps)

    @property
    def joint_names(self) -> List[str]:
        return self._planner.joint_names

    @property
    def tool_frames(self) -> List[str]:
        return self._planner.tool_frames

    @property
    def default_joint_state(self) -> JointState:
        return self._planner.default_joint_state

    def compute_kinematics(self, state: JointState | np.ndarray) -> KinematicsState:
        return self.kinematics.compute_kinematics(state)

    def warmup_graph_seed(self) -> None:
        self._planner.warmup()

    def setup(self, current_state: JointState, tool_frames: Optional[List[str]] = None,
              dt: Optional[float] = None, **kwargs) -> None:
        q0 = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        seed = np.tile(q0[None, :], (self.action_horizon, 1)).astype(np.float32)
        self._native.reset(q0, seed)
        self._last_setup_q = q0.copy()
        self._initialized = True
        self._cartesian_initialized = False

    def reset_robot(self, current_state: JointState) -> None:
        self.setup(current_state)

    def update_goal_state(self, goal_state: JointState, robot_ids: Any = None) -> None:
        g = as_f32(goal_state.position).reshape(-1)[: self.action_dim]
        seed = np.tile(g[None, :], (self.action_horizon, 1)).astype(np.float32)
        self._native.reset(g, seed)
        self._goal_pos = None
        self._goal_quat = None
        self._initialized = True
        self._cartesian_initialized = False

    def update_goal_tool_poses(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        robot_ids: Any = None,
        run_ik: bool = True,
        use_ik_goal: bool = True,
        use_best_effort_ik: bool = False,
        current_state: Optional[JointState] = None,
    ) -> bool:
        if isinstance(goal_tool_poses, Pose):
            goal_tool_poses = GoalToolPose.from_poses({self.tool_frames[0]: goal_tool_poses})
        if goal_tool_poses.tool_frames != self.tool_frames:
            goal_tool_poses = goal_tool_poses.reorder_links(self.tool_frames)
        gp = np.ascontiguousarray(goal_tool_poses.position[0, 0, :, 0, :], dtype=np.float32)
        gq = np.ascontiguousarray(goal_tool_poses.quaternion[0, 0, :, 0, :], dtype=np.float32)
        self._goal_pos = gp
        self._goal_quat = gq

        if not self._cartesian_initialized or run_ik:
            if current_state is not None:
                q_seed = as_f32(current_state.position).reshape(-1)[: self.action_dim]
            elif self._last_setup_q is not None:
                q_seed = self._last_setup_q
            else:
                q_seed = self.default_joint_state.position.reshape(-1)[: self.action_dim]
            seed = np.tile(q_seed[None, :], (self.action_horizon, 1)).astype(np.float32)
            ccfg = native.MpcCartesianConfig()
            ccfg.constrain_path = False
            self._native.reset_cartesian(gp.reshape(-1), gq.reshape(-1), seed, ccfg)
            self._initialized = True
            self._cartesian_initialized = True
        else:
            self._native.update_cartesian_target(gp.reshape(-1), gq.reshape(-1))
        return True

    def update_goal_tool_poses_with_graph_seed(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        current_state: JointState,
        **kwargs,
    ) -> bool:
        t0 = time.perf_counter()
        ok = self.update_goal_tool_poses(goal_tool_poses, run_ik=True, current_state=current_state)
        self.last_graph_seed_time = time.perf_counter() - t0
        return ok

    def optimize_action_sequence(self, current_state: JointState) -> ModelPredictiveControlResult:
        t0 = time.perf_counter()
        D = self.action_dim
        pos = as_f32(current_state.position).reshape(-1)[:D]
        vel = np.zeros(D, dtype=np.float32) if current_state.velocity is None else as_f32(current_state.velocity).reshape(-1)[:D]
        acc = np.zeros(D, dtype=np.float32) if current_state.acceleration is None else as_f32(current_state.acceleration).reshape(-1)[:D]
        jrk = np.zeros(D, dtype=np.float32) if current_state.jerk is None else as_f32(current_state.jerk).reshape(-1)[:D]
        raw = self._native.step(pos, vel, acc, jrk, 1)
        if raw["feasible"]:
            self._native.accept()
        dt = time.perf_counter() - t0

        seq_p = raw.get("position", np.tile(pos[None, :], (self.horizon, 1)))
        seq_v = raw.get("velocity", np.zeros_like(seq_p))
        seq_a = raw.get("acceleration", np.zeros_like(seq_p))
        seq_j = raw.get("jerk", np.zeros_like(seq_p))
        H = int(seq_p.shape[0])
        knot_stride = max(1, (H - 1) // max(self.action_horizon, 1))
        next_idx = min(knot_stride + max(0, self.interpolation_steps), H - 1)
        k_steps = min(next_idx + 1, H)
        act_seq = JointState(
            position=seq_p[None, :k_steps, :],
            velocity=seq_v[None, :k_steps, :],
            acceleration=seq_a[None, :k_steps, :],
            jerk=seq_j[None, :k_steps, :],
            joint_names=self.joint_names,
            dt=np.array([float(raw["trajectory_dt"])], dtype=np.float32),
        )
        next_act = JointState(
            position=seq_p[None, next_idx, :],
            velocity=seq_v[None, next_idx, :],
            acceleration=seq_a[None, next_idx, :],
            jerk=seq_j[None, next_idx, :],
            joint_names=self.joint_names,
        )

        # Compute actual FK error against Cartesian target if set
        pos_err = np.array([0.0], dtype=np.float32)
        ori_err = np.array([0.0], dtype=np.float32)
        if self._goal_pos is not None:
            fk = self.compute_kinematics(next_act)
            ee_p = fk.tool_poses.position[0, 0, :, :]
            ee_q = fk.tool_poses.quaternion[0, 0, :, :]
            pos_err = np.array([float(np.max(np.linalg.norm(ee_p - self._goal_pos, axis=-1)))], dtype=np.float32)
            dot = np.clip(np.abs(np.sum(ee_q * self._goal_quat, axis=-1)), 0.0, 1.0)
            ori_err = np.array([float(np.max(2.0 * np.arccos(dot)))], dtype=np.float32)

        return ModelPredictiveControlResult(
            success=np.array([bool(raw["feasible"])], dtype=bool),
            next_action=next_act,
            action_sequence=act_seq,
            position_error=pos_err,
            rotation_error=ori_err,
            action_dt=float(raw["trajectory_dt"]),
            solve_time=dt,
            total_time=dt,
            cost=float(raw["cost"]),
            collision_cost=float(raw["collision_cost"]),
        )

    def optimize_next_action(self, current_state: JointState) -> ModelPredictiveControlResult:
        return self.optimize_action_sequence(current_state)

    def destroy(self) -> None:
        pass


__all__ = ["ModelPredictiveControl", "ModelPredictiveControlCfg", "ModelPredictiveControlResult"]
