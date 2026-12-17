# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Integrated motion planner (1:1 Top-Down API compatible with curobo.motion_planner)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vkrobo._native import as_f32, create_backend, load_robot_artifact_auto, native
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.kinematics import Kinematics, KinematicsCfg, KinematicsState
from vkrobo.scene import Scene, SceneData
from vkrobo.trajectory_optimizer import TrajectoryOptimizerResult
from vkrobo.types import DeviceCfg, GoalToolPose, JointState, Pose, SplineLayout, ToolPoseCriteria


@dataclass
class GraspPlanResult:
    success: np.ndarray
    approach_success: np.ndarray
    grasp_success: np.ndarray
    lift_success: np.ndarray
    approach_interpolated_trajectory: Optional[JointState] = None
    approach_interpolated_last_tstep: Optional[np.ndarray] = None
    grasp_interpolated_trajectory: Optional[JointState] = None
    grasp_interpolated_last_tstep: Optional[np.ndarray] = None
    lift_interpolated_trajectory: Optional[JointState] = None
    lift_interpolated_last_tstep: Optional[np.ndarray] = None
    status: str = ""
    planning_time: float = 0.0
    goalset_index: int = 0


@dataclass
class MotionPlannerCfg:
    robot: Any = "franka.yml"
    scene_model: Optional[Any] = None
    self_collision_check: bool = True
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    num_ik_seeds: int = 32
    num_trajopt_seeds: int = 4
    num_knots: int = 16
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    interpolation_dt: float = 0.025
    optimizer_collision_activation_distance: float = 0.01
    ik_cspace_rank_weight: float = 5.0
    graph_planner_algorithm: str = "rrt"
    always_run_trajopt: bool = True
    run_trajopt_on_graph_seed: bool = True
    enable_trajopt: bool = True
    enable_timeopt: bool = True
    max_batch_size: int = 1
    max_goalset: int = 1
    use_cuda_graph: bool = False

    @property
    def spline_layout(self) -> SplineLayout:
        return SplineLayout(num_knots=self.num_knots)

    @classmethod
    def create(
        cls,
        robot: str | Path | Any = "franka.yml",
        scene_model: Optional[Any] = None,
        self_collision_check: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
        num_ik_seeds: Optional[int] = None,
        num_trajopt_seeds: Optional[int] = None,
        num_knots: Optional[int] = None,
        position_tolerance: float = 0.005,
        orientation_tolerance: float = 0.05,
        interpolation_dt: float = 0.025,
        optimizer_collision_activation_distance: float = 0.01,
        ik_cspace_rank_weight: float = 5.0,
        graph_planner_algorithm: str = "rrt",
        always_run_trajopt: bool = True,
        run_trajopt_on_graph_seed: bool = True,
        enable_trajopt: bool = True,
        enable_timeopt: bool = True,
        max_batch_size: int = 1,
        max_goalset: int = 1,
        **kwargs,
    ) -> "MotionPlannerCfg":
        return cls(
            robot=robot,
            scene_model=scene_model,
            self_collision_check=self_collision_check,
            device_cfg=device_cfg or DeviceCfg(),
            num_ik_seeds=32 if num_ik_seeds is None else int(num_ik_seeds),
            num_trajopt_seeds=4 if num_trajopt_seeds is None else int(num_trajopt_seeds),
            num_knots=16 if num_knots is None else int(num_knots),
            position_tolerance=float(position_tolerance),
            orientation_tolerance=float(orientation_tolerance),
            interpolation_dt=float(interpolation_dt),
            optimizer_collision_activation_distance=float(optimizer_collision_activation_distance),
            ik_cspace_rank_weight=float(ik_cspace_rank_weight),
            graph_planner_algorithm=str(graph_planner_algorithm),
            always_run_trajopt=bool(always_run_trajopt),
            run_trajopt_on_graph_seed=bool(run_trajopt_on_graph_seed),
            enable_trajopt=bool(enable_trajopt),
            enable_timeopt=bool(enable_timeopt),
            max_batch_size=int(max_batch_size),
            max_goalset=int(max_goalset),
        )


def _axis_enum(axis: str) -> Any:
    a = axis.strip().lower()
    if a in ("x", "+x", "-x"):
        return native.CartesianAxis.X
    if a in ("y", "+y", "-y"):
        return native.CartesianAxis.Y
    return native.CartesianAxis.Z


class MotionPlanner:
    """Integrated IK + BiRRT + B-spline TrajOpt + Grasp planner backed by libvkrobo."""

    def __init__(self, config: MotionPlannerCfg) -> None:
        self.config = config
        self.device_cfg = config.device_cfg
        self.artifact = load_robot_artifact_auto(config.robot)
        self.backend = create_backend(self.artifact, config.device_cfg.backend)
        self.kinematics = Kinematics(KinematicsCfg(self.artifact, config.device_cfg), backend=self.backend)
        self._scene_data = SceneData(Scene.create(config.scene_model) if config.scene_model is not None else Scene())
        self.scene_collision_checker = self._scene_data

        mp_cfg = native.MotionPlanningConfig()
        mp_cfg.attempt_direct_trajectory_optimization = bool(config.enable_trajopt)
        mp_cfg.inverse_kinematics.num_seeds = int(config.num_ik_seeds)
        mp_cfg.inverse_kinematics.position_tolerance = float(config.position_tolerance)
        mp_cfg.inverse_kinematics.orientation_tolerance = float(config.orientation_tolerance)
        mp_cfg.inverse_kinematics.cspace_rank_weight = float(config.ik_cspace_rank_weight)
        mp_cfg.inverse_kinematics.check_self_collision = bool(config.self_collision_check)
        mp_cfg.trajectory_optimization.num_seeds = int(config.num_trajopt_seeds)
        mp_cfg.trajectory_optimization.num_knots = int(config.num_knots)
        mp_cfg.trajectory_optimization.interpolation_dt = float(config.interpolation_dt)
        mp_cfg.trajectory_optimization.position_tolerance = float(config.position_tolerance)
        mp_cfg.trajectory_optimization.orientation_tolerance = float(config.orientation_tolerance)
        mp_cfg.trajectory_optimization.collision_activation_distance = float(
            config.optimizer_collision_activation_distance
        )
        mp_cfg.trajectory_optimization.enable_timeopt = bool(config.enable_timeopt)
        self._native = native.MotionPlanner(self.backend, mp_cfg, self._scene_data.runtime)
        self._info = self._native.info()

        self.ik_solver = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=self.artifact,
                scene_model=self._scene_data.scene,
                device_cfg=config.device_cfg,
                num_seeds=config.num_ik_seeds,
                cspace_rank_weight=config.ik_cspace_rank_weight,
            )
        )

    @property
    def joint_names(self) -> List[str]:
        return list(self.artifact.joint_names)

    @property
    def action_dim(self) -> int:
        return int(self._info["num_dof"])

    @property
    def tool_frames(self) -> List[str]:
        return list(self.artifact.tool_frames)

    @property
    def default_joint_state(self) -> JointState:
        return self.kinematics.default_joint_state

    @property
    def native_horizon(self) -> int:
        return int(self._info["native_horizon"])

    @property
    def last_graph_time(self) -> float:
        return float(self._native.last_rrt_time)

    def compute_kinematics(self, state: JointState | np.ndarray) -> KinematicsState:
        return self.kinematics.compute_kinematics(state)

    def update_world(self, scene_cfg: Scene | Dict[str, Any] | str | Path) -> None:
        sc = Scene.create(scene_cfg)
        self._scene_data.scene = sc
        self._scene_data.runtime, self._scene_data.handles = sc.to_runtime(self._scene_data.runtime)
        self.ik_solver.update_world(sc)

    def clear_scene_cache(self) -> None:
        self._scene_data.clear_cache()
        self.ik_solver._scene_data.clear_cache()

    def enable_link_collision(self, links: Sequence[str]) -> None:
        for ln in links:
            self._native.set_link_collision_mask(ln, 0xFFFFFFFF)

    def disable_link_collision(self, links: Sequence[str]) -> None:
        for ln in links:
            self._native.set_link_collision_mask(ln, 0)

    def update_tool_pose_criteria(self, criteria: Any) -> None:
        self.ik_solver.update_tool_pose_criteria(criteria)

    def reset_seed(self) -> None:
        self.ik_solver.reset_seed()

    def destroy(self) -> None:
        pass

    def warmup(self, enable_graph: bool = True, num_warmup_iterations: int = 1, **kwargs) -> bool:
        q0 = self.default_joint_state
        _ = self.compute_kinematics(q0)
        return True

    def plan_cspace(
        self,
        goal_state: JointState,
        current_state: JointState,
        max_attempts: int = 20,
        enable_graph_attempt: int = 1,
        finetune_attempts: int = 1,
    ) -> TrajectoryOptimizerResult:
        t0 = time.perf_counter()
        s = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        g = as_f32(goal_state.position).reshape(-1)[: self.action_dim]
        raw = self._native.plan_cspace(s, g, True, enable_graph_attempt >= 0, int(finetune_attempts))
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
            trajectory_source="rrt_trajopt" if raw["used_rrt"] else "trajopt",
            solve_time=dt,
            total_time=dt,
            cost=np.array([float(raw["cost"])], dtype=np.float32),
            collision_cost=np.array([float(raw["collision_cost"])], dtype=np.float32),
        )

    def plan_pose(
        self,
        goal_tool_poses: GoalToolPose | Pose,
        current_state: JointState,
        use_implicit_goal: bool = True,
        max_attempts: int = 20,
        enable_graph_attempt: int = 1,
        tool_relative_transform_target: Any = None,
        finetune_attempts: int = 1,
        outer_iterations: int = 1,
    ) -> TrajectoryOptimizerResult:
        t0 = time.perf_counter()
        if isinstance(goal_tool_poses, Pose):
            goal_tool_poses = GoalToolPose.from_poses({self.tool_frames[0]: goal_tool_poses})
        if goal_tool_poses.tool_frames != self.tool_frames:
            goal_tool_poses = goal_tool_poses.reorder_links(self.tool_frames)
        gp = np.ascontiguousarray(goal_tool_poses.position[0, 0, :, 0, :], dtype=np.float32)
        gq = np.ascontiguousarray(goal_tool_poses.quaternion[0, 0, :, 0, :], dtype=np.float32)
        cp = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        raw = self._native.plan_pose(
            gp.reshape(-1), gq.reshape(-1), cp,
            int(max_attempts), int(enable_graph_attempt), int(finetune_attempts), int(outer_iterations)
        )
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
            position_error=np.array([float(raw["position_error"])], dtype=np.float32),
            rotation_error=np.array([float(raw["orientation_error"])], dtype=np.float32),
            trajectory_dt=traj_dt,
            trajectory_source="rrt_trajopt" if raw["used_rrt"] else "trajopt",
            solve_time=dt,
            total_time=dt,
            cost=np.array([float(raw["cost"])], dtype=np.float32),
            collision_cost=np.array([float(raw["collision_cost"])], dtype=np.float32),
        )

    def plan_pose_waypoints(
        self,
        waypoints: GoalToolPose,
        current_state: JointState,
        *,
        path_tolerance: Tuple[float, float] = (0.02, math.radians(10.0)),
        final_tolerance: Tuple[float, float] = (0.005, 0.05),
        max_attempts: int = 20,
        finetune_attempts: int = 1,
        track_orientation: bool = True,
        outer_iterations: int = 4,
    ) -> TrajectoryOptimizerResult:
        t0 = time.perf_counter()
        if waypoints.tool_frames != self.tool_frames:
            waypoints = waypoints.reorder_links(self.tool_frames)
        W = waypoints.horizon
        wp = np.ascontiguousarray(waypoints.position[0, :, :, 0, :], dtype=np.float32)
        wq = np.ascontiguousarray(waypoints.quaternion[0, :, :, 0, :], dtype=np.float32)
        cp = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        raw = self._native.plan_pose_waypoints(
            wp.reshape(-1), wq.reshape(-1), W, cp,
            float(path_tolerance[0]), float(path_tolerance[1]),
            float(final_tolerance[0]), float(final_tolerance[1]),
            bool(track_orientation), int(max_attempts), int(outer_iterations),
        )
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
        ok = bool(raw["success"])
        return TrajectoryOptimizerResult(
            success=np.array([ok], dtype=bool),
            solution=raw["position"][None, None, :, :],
            js_solution=js,
            interpolated_trajectory=js.clone(),
            interpolated_last_tstep=np.array([H], dtype=np.int32),
            position_error=np.array([float(raw["position_error"])], dtype=np.float32),
            rotation_error=np.array([float(raw["orientation_error"])], dtype=np.float32),
            path_position_error=np.array([float(raw["position_error"])], dtype=np.float32),
            path_rotation_error=np.array([float(raw["orientation_error"])], dtype=np.float32),
            trajectory_dt=traj_dt,
            solve_time=dt,
            total_time=dt,
            debug_info={
                "validation": {
                    "path_valid": ok,
                    "collision_valid": float(raw["collision_cost"]) <= 1e-4,
                    "limits_and_dynamics_valid": ok,
                }
            },
        )

    def plan_grasp(
        self,
        grasp_poses: GoalToolPose,
        current_state: JointState,
        grasp_approach_axis: str = "z",
        grasp_approach_offset: float = -0.15,
        grasp_approach_in_tool_frame: bool = True,
        grasp_lift_axis: str = "z",
        grasp_lift_offset: float = -0.15,
        grasp_lift_in_tool_frame: bool = True,
        plan_approach_to_grasp: bool = True,
        plan_grasp_to_lift: bool = True,
        disable_collision_links: Optional[List[str]] = None,
        use_trajopt_for_goalset_selection: bool = False,
        use_double_pass_trajopt_for_constrained_phases: bool = False,
        **kwargs,
    ) -> GraspPlanResult:
        t0 = time.perf_counter()
        if grasp_poses.tool_frames != self.tool_frames:
            grasp_poses = grasp_poses.reorder_links(self.tool_frames)
        G = grasp_poses.num_goalset
        gp = np.ascontiguousarray(grasp_poses.position[0, 0, :, :, :], dtype=np.float32)
        gq = np.ascontiguousarray(grasp_poses.quaternion[0, 0, :, :, :], dtype=np.float32)
        cp = as_f32(current_state.position).reshape(-1)[: self.action_dim]
        raw = self._native.plan_grasp(
            gp.reshape(-1), gq.reshape(-1), G, cp,
            _axis_enum(grasp_approach_axis), float(grasp_approach_offset), bool(grasp_approach_in_tool_frame),
            _axis_enum(grasp_lift_axis), float(grasp_lift_offset), bool(grasp_lift_in_tool_frame),
            bool(plan_approach_to_grasp), bool(plan_grasp_to_lift),
            bool(use_double_pass_trajopt_for_constrained_phases),
        )

        def _mk_js(pdict: Dict[str, Any]) -> Tuple[Optional[JointState], Optional[np.ndarray]]:
            if not pdict["success"]:
                return None, None
            js = JointState(
                position=pdict["position"],
                velocity=pdict["velocity"],
                acceleration=pdict["acceleration"],
                joint_names=self.joint_names,
                dt=np.array([float(pdict["dt"])], dtype=np.float32),
            )
            return js, np.array([int(pdict["steps"])], dtype=np.int32)

        app_js, app_t = _mk_js(raw["approach"])
        grp_js, grp_t = _mk_js(raw["grasp"])
        lft_js, lft_t = _mk_js(raw["lift"])
        status_names = {0: "SUCCESS", 1: "GOALSET_UNREACHABLE", 2: "APPROACH_FAILED", 3: "GRASP_FAILED", 4: "LIFT_FAILED"}
        return GraspPlanResult(
            success=np.array([bool(raw["success"])], dtype=bool),
            approach_success=np.array([bool(raw["approach"]["success"])], dtype=bool),
            grasp_success=np.array([bool(raw["grasp"]["success"])], dtype=bool),
            lift_success=np.array([bool(raw["lift"]["success"])], dtype=bool),
            approach_interpolated_trajectory=app_js,
            approach_interpolated_last_tstep=app_t,
            grasp_interpolated_trajectory=grp_js,
            grasp_interpolated_last_tstep=grp_t,
            lift_interpolated_trajectory=lft_js,
            lift_interpolated_last_tstep=lft_t,
            status=status_names.get(int(raw["status"]), str(raw["status"])),
            planning_time=time.perf_counter() - t0,
            goalset_index=int(raw["goalset_index"]),
        )


__all__ = ["MotionPlanner", "MotionPlannerCfg", "GraspPlanResult"]
