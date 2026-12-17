# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Standalone trajectory time optimization (1:1 Top-Down API compatible with curobo.trajectory_timeopt)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from vkrobo._native import as_f32, create_backend, native
from vkrobo.kinematics import KinematicsCfg
from vkrobo.types import JointState


@dataclass
class TrajectoryTimeOptCfg:
    robot: KinematicsCfg
    batch_size: int = 1
    n_knots: int = 16
    timing_controls: int = 32
    num_intervals: int = 511
    max_iterations: int = 10
    limit_scale: float = 0.95
    jerk_limit_scale: float = 0.95
    reference_timing: bool = True
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    use_cuda_graph: bool = False


@dataclass
class TrajectoryTimeOptResult:
    time: np.ndarray
    joint_state: JointState
    torque: np.ndarray
    success: np.ndarray
    status: np.ndarray
    uniform_duration: np.ndarray
    _duration: np.ndarray

    @property
    def duration(self) -> np.ndarray:
        return self._duration

    def clone(self) -> "TrajectoryTimeOptResult":
        return TrajectoryTimeOptResult(
            time=self.time.copy(),
            joint_state=self.joint_state.clone(),
            torque=self.torque.copy(),
            success=self.success.copy(),
            status=self.status.copy(),
            uniform_duration=self.uniform_duration.copy(),
            _duration=self._duration.copy(),
        )


class TrajectoryTimeOpt:
    """Interior-point time-optimal trajectory parameterization backed by libvkrobo."""

    def __init__(self, config: TrajectoryTimeOptCfg) -> None:
        self.config = config
        self.artifact = config.robot.artifact
        self.backend = create_backend(self.artifact, config.robot.device_cfg.backend)
        ncfg = native.TrajectoryTimeOptConfig()
        ncfg.num_seeds = int(config.batch_size)
        ncfg.num_knots = int(config.n_knots)
        ncfg.num_intervals = int(config.num_intervals)
        ncfg.max_iterations = int(config.max_iterations)
        ncfg.limit_scale = float(config.limit_scale)
        ncfg.jerk_limit_scale = float(config.jerk_limit_scale)
        ncfg.reference_timing = bool(config.reference_timing)
        self._native = native.TrajectoryTimeOpt(self.backend, ncfg)

    def timeopt(
        self,
        controls: np.ndarray,
        start: JointState | np.ndarray,
        goal: JointState | np.ndarray,
        knot_dt: Optional[np.ndarray] = None,
    ) -> TrajectoryTimeOptResult:
        c = as_f32(controls)
        if c.ndim == 2:
            c = c[None, :, :]
        s = as_f32(start.position if isinstance(start, JointState) else start)
        if s.ndim == 1:
            s = s[None, :]
        g = as_f32(goal.position if isinstance(goal, JointState) else goal)
        if g.ndim == 1:
            g = g[None, :]
        dt_arr = None
        if knot_dt is not None:
            dt_arr = as_f32(knot_dt).reshape(-1)
        elif self.config.reference_timing:
            dt_arr = np.full((c.shape[0],), 0.1, dtype=np.float32)

        raw = self._native.solve(c, s, g, dt_arr)
        js = JointState(
            position=raw["position"],
            velocity=raw["velocity"],
            acceleration=raw["acceleration"],
            jerk=raw["jerk"],
            joint_names=list(self.artifact.joint_names),
        )
        return TrajectoryTimeOptResult(
            time=raw["time"],
            joint_state=js,
            torque=raw["torque"],
            success=raw["success"],
            status=raw["status"],
            uniform_duration=raw["uniform_duration"],
            _duration=raw["duration"],
        )

    def reset_cuda_graph(self) -> None:
        pass


__all__ = ["TrajectoryTimeOpt", "TrajectoryTimeOptCfg", "TrajectoryTimeOptResult"]
