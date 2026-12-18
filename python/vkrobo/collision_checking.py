# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Robot-scene collision checking (1:1 Top-Down API compatible with curobo.collision_checking)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vkrobo._native import as_f32, create_backend, load_robot_artifact_auto, native
from vkrobo.kinematics import Kinematics, KinematicsCfg, KinematicsState
from vkrobo.scene import Scene, SceneData
from vkrobo.types import DeviceCfg, JointState


@dataclass
class RobotCollisionCheckerCfg:
    robot_config: str | Path | Any = ""
    scene_model: Optional[str | Path | Dict[str, Any] | Scene] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)
    collision_activation_distance: float = 0.2
    self_collision_activation_distance: float = 0.0

    @classmethod
    def load_from_config(
        cls,
        robot_config: str | Path,
        scene_model: Optional[str | Path | Dict[str, Any] | Scene] = None,
        device_cfg: Optional[DeviceCfg] = None,
        collision_activation_distance: float = 0.2,
        self_collision_activation_distance: float = 0.0,
        **kwargs,
    ) -> "RobotCollisionCheckerCfg":
        return cls(
            robot_config=robot_config,
            scene_model=scene_model,
            device_cfg=device_cfg or DeviceCfg(),
            collision_activation_distance=collision_activation_distance,
            self_collision_activation_distance=self_collision_activation_distance,
        )


class RobotCollisionChecker:
    """Self-collision and robot-scene collision checker backed by libvkrobo."""

    def __init__(self, config: RobotCollisionCheckerCfg) -> None:
        self.config = config
        self.artifact = load_robot_artifact_auto(config.robot_config)
        self.backend = create_backend(self.artifact, config.device_cfg.backend)
        self.kinematics = Kinematics(KinematicsCfg(self.artifact, config.device_cfg), backend=self.backend)
        self.scene_data = SceneData(Scene.create(config.scene_model) if config.scene_model is not None else Scene())

    @property
    def tool_frames(self) -> List[str]:
        return self.kinematics.tool_frames

    def update_world(self, scene_cfg: Scene | Dict[str, Any] | str | Path) -> None:
        sc = Scene.create(scene_cfg)
        self.scene_data = SceneData(sc)

    def clear_scene_cache(self) -> None:
        self.scene_data.clear_cache()

    def get_kinematics(self, joint_position: np.ndarray | JointState) -> KinematicsState:
        return self.kinematics.compute_kinematics(joint_position)

    def get_self_collision_distance(self, x_sph: np.ndarray) -> np.ndarray:
        res = self.backend.compute_self_collision(as_f32(x_sph), 1.0, native.SelfCollisionMode.MAX)
        return res["distances"]

    def get_collision_distance(self, x_sph: np.ndarray, env_query_idx: Any = None) -> np.ndarray:
        res = self.backend.compute_scene_collision(
            as_f32(x_sph), self.scene_data.runtime, 1.0,
            float(self.config.collision_activation_distance), True
        )
        return res["distances"]

    def get_scene_self_collision_distance_from_joints(
        self, q: np.ndarray | JointState, env_query_idx: Any = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        st = self.get_kinematics(q)
        assert st.robot_spheres is not None
        sph = st.robot_spheres.reshape(-1, int(self.artifact.num_spheres), 4)
        world_d = self.get_collision_distance(sph, env_query_idx)
        self_d = self.get_self_collision_distance(sph)
        return world_d, self_d

    def validate(self, q: np.ndarray | JointState, env_query_idx: Any = None) -> np.ndarray:
        world_d, self_d = self.get_scene_self_collision_distance_from_joints(q, env_query_idx)
        return (world_d <= 0.0) & (self_d <= 0.0)

    def sample(self, n: int, mask_valid: bool = True, env_query_idx: Any = None) -> np.ndarray:
        rng = np.random.default_rng(123)
        bounds = np.asarray(self.artifact.joint_position_bounds, dtype=np.float32)
        q = rng.uniform(bounds[0], bounds[1], size=(n, int(self.artifact.num_dof))).astype(np.float32)
        if mask_valid:
            valid = self.validate(q, env_query_idx)
            return q[valid]
        return q


__all__ = ["RobotCollisionChecker", "RobotCollisionCheckerCfg"]
