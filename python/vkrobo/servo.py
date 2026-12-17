# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Joint-space command smoothing servo (1:1 Top-Down API compatible with curobo.servo)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from vkrobo._native import as_f32, native
from vkrobo.types import JointState


@dataclass
class JointLimits:
    joint_names: List[str]
    position: np.ndarray      # [2, D]
    velocity: np.ndarray      # [2, D]
    acceleration: np.ndarray  # [2, D]
    jerk: np.ndarray          # [2, D]
    effort: Optional[np.ndarray] = None

    @classmethod
    def from_artifact(cls, artifact: Any) -> "JointLimits":
        n_lim = native.JointServoLimits.from_artifact(artifact)
        pos = np.stack([n_lim.position_lower, n_lim.position_upper], axis=0).astype(np.float32)
        vel = np.stack([n_lim.velocity_lower, n_lim.velocity_upper], axis=0).astype(np.float32)
        acc = np.stack([n_lim.acceleration_lower, n_lim.acceleration_upper], axis=0).astype(np.float32)
        jrk = np.stack([n_lim.jerk_lower, n_lim.jerk_upper], axis=0).astype(np.float32)
        eff = np.asarray(artifact.joint_effort_bounds, dtype=np.float32)
        return cls(
            joint_names=list(artifact.joint_names),
            position=pos,
            velocity=vel,
            acceleration=acc,
            jerk=jrk,
            effort=eff if eff.size > 0 else None,
        )

    def to_native(self) -> Any:
        lim = native.JointServoLimits()
        lim.dof = int(self.position.shape[-1])
        lim.position_lower = [float(x) for x in self.position[0]]
        lim.position_upper = [float(x) for x in self.position[1]]
        lim.velocity_lower = [float(x) for x in self.velocity[0]]
        lim.velocity_upper = [float(x) for x in self.velocity[1]]
        lim.acceleration_lower = [float(x) for x in self.acceleration[0]]
        lim.acceleration_upper = [float(x) for x in self.acceleration[1]]
        lim.jerk_lower = [float(x) for x in self.jerk[0]]
        lim.jerk_upper = [float(x) for x in self.jerk[1]]
        return lim


class JointTargetServo:
    """Direction-preserving, limit-safe joint-space servo backed by C++17 libvkrobo."""

    def __init__(
        self,
        joint_limits: JointLimits,
        servo_dt_s: float = 0.02,
        kp: float = 8.0,
        kd: float = 0.1,
    ) -> None:
        self.joint_limits = joint_limits
        cfg = native.JointTargetServoConfig()
        cfg.servo_dt_s = float(servo_dt_s)
        cfg.kp = float(kp)
        cfg.kd = float(kd)
        self._native = native.JointTargetServo(joint_limits.to_native(), cfg)
        self._joint_names = list(joint_limits.joint_names)

    @property
    def dof(self) -> int:
        return int(self._native.dof)

    @property
    def batch_size(self) -> int:
        return int(self._native.batch_size)

    def reset(self, command_state: JointState) -> None:
        pos = as_f32(command_state.position)
        if pos.ndim == 1:
            pos = pos[None, :]
        vel = None if command_state.velocity is None else as_f32(command_state.velocity).reshape(pos.shape)
        self._native.reset(pos, vel)

    def set_target(self, target_state: JointState) -> None:
        pos = as_f32(target_state.position)
        if pos.ndim == 1:
            pos = pos[None, :]
        vel = None if target_state.velocity is None else as_f32(target_state.velocity).reshape(pos.shape)
        self._native.set_target(pos, vel)

    def step(self, measured_state: JointState) -> JointState:
        pos = as_f32(measured_state.position)
        squeeze = pos.ndim == 1
        if squeeze:
            pos = pos[None, :]
        vel = np.zeros_like(pos) if measured_state.velocity is None else as_f32(measured_state.velocity).reshape(pos.shape)
        out = self._native.step(pos, vel)
        js = JointState(
            position=out["position"],
            velocity=out["velocity"],
            acceleration=out["acceleration"],
            jerk=out["jerk"],
            joint_names=list(self._joint_names),
        )
        return js.squeeze(0) if squeeze else js

    def command_state(self) -> JointState:
        out = self._native.command_state()
        return JointState(
            position=out["position"],
            velocity=out["velocity"],
            acceleration=out["acceleration"],
            jerk=out["jerk"],
            joint_names=list(self._joint_names),
        )


__all__ = ["JointLimits", "JointTargetServo"]
