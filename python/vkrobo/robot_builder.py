# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Robot YAML/XRDF builder (1:1 Top-Down API compatible with curobo.robot_builder)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from vkrobo._native import native
from vkrobo.config_io import load_yaml, write_yaml
from vkrobo.content import get_assets_path
from vkrobo.robot_parser import UrdfRobotParser
from vkrobo.sphere_fit import SphereFitMetrics, SphereFitType, fit_spheres_to_mesh


class RobotBuilder:
    """Builds cuRobo-compatible robot YAML/XRDF configs from URDF using C++17 libvkrobo."""

    def __init__(
        self,
        urdf_path: str | Path,
        asset_path: Optional[str | Path] = None,
        tool_frames: Optional[List[str]] = None,
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.asset_path = Path(asset_path) if asset_path is not None else self.urdf_path.parent
        opts = native.UrdfLoadOptions()
        if tool_frames:
            opts.tool_frames = list(tool_frames)
        self.artifact = native.load_robot_from_urdf(str(self.urdf_path), opts)
        self.parser = UrdfRobotParser(self.urdf_path, mesh_root=self.asset_path)
        self.tool_frames: List[str] = list(self.artifact.tool_frames)
        self.collision_spheres: Dict[str, List[Dict[str, Any]]] = {}
        self.collision_matrix: Dict[str, List[str]] = {}
        self.link_metrics: Dict[str, SphereFitMetrics] = {}

    @classmethod
    def from_config(cls, config_path: str | Path) -> "RobotBuilder":
        cfg_p = Path(config_path)
        data = load_yaml(cfg_p)
        kin = data.get("robot_cfg", data).get("kinematics", {})
        raw_urdf = kin.get("urdf_path")
        if not raw_urdf:
            raise ValueError(f"Robot config {cfg_p} does not specify kinematics.urdf_path")
        urdf: Optional[Path] = None
        for cand in (
            Path(raw_urdf),
            cfg_p.parent / raw_urdf,
            Path(get_assets_path()) / "robots" / str(raw_urdf).replace("robot/", "", 1),
            Path(get_assets_path()) / raw_urdf,
        ):
            if cand.is_file():
                urdf = cand
                break
        if urdf is None:
            raise FileNotFoundError(f"URDF '{raw_urdf}' referenced by {cfg_p} not found")
        raw_asset = kin.get("asset_root_path")
        asset = Path(raw_asset) if raw_asset and Path(raw_asset).is_dir() else urdf.parent
        ee = [kin["ee_link"]] if kin.get("ee_link") else None
        b = cls(urdf_path=urdf, asset_path=asset, tool_frames=ee)
        if isinstance(kin.get("collision_spheres"), dict):
            b.collision_spheres = dict(kin["collision_spheres"])
        if isinstance(kin.get("self_collision_ignore"), dict):
            b.collision_matrix = {k: list(v) for k, v in kin["self_collision_ignore"].items()}
        return b

    @property
    def num_spheres(self) -> int:
        return sum(len(v) for v in self.collision_spheres.values())

    @property
    def collision_link_names(self) -> List[str]:
        return list(self.collision_spheres.keys())

    def fit_collision_spheres(
        self,
        sphere_density: float = 1.0,
        coverage_weight: float = 1000.0,
        protrusion_weight: float = 10.0,
        compute_metrics: bool = False,
        clip_links: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        n_per_link = max(2, int(round(4 * sphere_density)))
        links = list(self.artifact.link_names) or self.parser.get_link_names_from_urdf()
        for ln in links:
            mesh = self.parser.get_link_geometry(ln)
            if mesh is None:
                continue
            try:
                res = fit_spheres_to_mesh(mesh, num_spheres=n_per_link, fit_type=SphereFitType.VOXEL)
            except ValueError:
                res = fit_spheres_to_mesh(mesh, num_spheres=n_per_link, fit_type=SphereFitType.MORPHIT, iterations=20)
            self.collision_spheres[ln] = [
                {"center": [float(c[0]), float(c[1]), float(c[2])], "radius": float(r)}
                for c, r in zip(res.centers, res.radii)
            ]
            if compute_metrics and res.metrics is not None:
                self.link_metrics[ln] = res.metrics
        return self.collision_spheres

    def refit_link_spheres(self, link_name: str, sphere_density: float = 1.0, **kwargs) -> None:
        mesh = self.parser.get_link_geometry(link_name)
        if mesh is None:
            raise ValueError(f"Link not found: {link_name}")
        n = max(2, int(round(4 * sphere_density)))
        try:
            res = fit_spheres_to_mesh(mesh, num_spheres=n, fit_type=SphereFitType.VOXEL)
        except ValueError:
            res = fit_spheres_to_mesh(mesh, num_spheres=n, fit_type=SphereFitType.MORPHIT, iterations=20)
        self.collision_spheres[link_name] = [
            {"center": [float(c[0]), float(c[1]), float(c[2])], "radius": float(r)}
            for c, r in zip(res.centers, res.radii)
        ]

    def add_collision_ignore(self, link_a: str, link_b: str) -> None:
        self.collision_matrix.setdefault(link_a, [])
        if link_b not in self.collision_matrix[link_a]:
            self.collision_matrix[link_a].append(link_b)

    def compute_collision_matrix(self, prune_collisions: bool = True, num_samples: int = 100) -> Dict[str, List[str]]:
        parents = self.parser.build_link_parent()
        for child, parent in parents.items():
            self.add_collision_ignore(parent, child)
        return self.collision_matrix

    def build(self) -> Dict[str, Any]:
        return {
            "robot_cfg": {
                "kinematics": {
                    "urdf_path": str(self.urdf_path),
                    "asset_root_path": str(self.asset_path),
                    "base_link": str(self.artifact.base_link),
                    "ee_link": self.tool_frames[0] if self.tool_frames else "",
                    "collision_link_names": self.collision_link_names,
                    "collision_spheres": self.collision_spheres,
                    "self_collision_ignore": self.collision_matrix,
                    "cspace": {
                        "joint_names": list(self.artifact.joint_names),
                        "retract_config": [float(x) for x in self.artifact.default_joint_position],
                    },
                }
            }
        }

    def save(self, config: Dict[str, Any], path: str | Path) -> None:
        write_yaml(config, path)

    def save_xrdf(self, config: Dict[str, Any], path: str | Path) -> None:
        kin = config.get("robot_cfg", config).get("kinematics", {})
        xrdf = {
            "format": "xrdf",
            "format_version": 1.0,
            "default_joint_positions": dict(zip(kin.get("cspace", {}).get("joint_names", []),
                                                kin.get("cspace", {}).get("retract_config", []))),
            "collision_spheres": kin.get("collision_spheres", {}),
            "self_collision": {"ignore": kin.get("self_collision_ignore", {})},
        }
        write_yaml(xrdf, path)


class RobotDebugger:
    def __init__(self, robot_config: str | Path | Dict[str, Any]) -> None:
        self.robot_config = robot_config


__all__ = ["RobotBuilder", "RobotDebugger"]
