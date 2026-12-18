# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Scene and obstacle representations (1:1 Top-Down API compatible with curobo.scene)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vkrobo._native import as_f32, as_i32, native, resolve_scene_config_path
from vkrobo.config_io import load_yaml
from vkrobo.types import DeviceCfg, Pose


def _pose_to_pos_quat(pose: Optional[Pose | Sequence[float]]) -> Tuple[List[float], List[float]]:
    if pose is None:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    if isinstance(pose, Pose):
        lst = pose.to_list()
        return lst[:3], lst[3:7]
    arr = [float(x) for x in pose]
    if len(arr) == 3:
        return arr, [1.0, 0.0, 0.0, 0.0]
    if len(arr) != 7:
        raise ValueError(f"Expected 7-element pose [x,y,z,qw,qx,qy,qz], got {len(arr)}")
    return arr[:3], arr[3:7]


@dataclass
class Obstacle:
    name: str
    pose: Optional[List[float]] = None
    scale: Optional[List[float]] = None
    color: Optional[List[float]] = None
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self) -> None:
        if self.pose is None:
            self.pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        elif isinstance(self.pose, Pose):
            self.pose = self.pose.to_list()
        else:
            self.pose = [float(x) for x in self.pose]

    def get_transform_matrix(self) -> np.ndarray:
        assert self.pose is not None
        return Pose.from_list(self.pose).get_matrix()[0]


@dataclass
class Cuboid(Obstacle):
    dims: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1])


@dataclass
class Sphere(Obstacle):
    radius: float = 0.05
    position: Optional[List[float]] = None

    def __post_init__(self) -> None:
        if self.position is not None and self.pose is None:
            p = [float(x) for x in self.position]
            self.pose = [p[0], p[1], p[2], 1.0, 0.0, 0.0, 0.0]
        super().__post_init__()
        if self.position is None:
            assert self.pose is not None
            self.position = list(self.pose[:3])


@dataclass
class Capsule(Obstacle):
    radius: float = 0.05
    base: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tip: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.1])


@dataclass
class Cylinder(Obstacle):
    radius: float = 0.05
    height: float = 0.1


@dataclass
class Mesh(Obstacle):
    file_path: Optional[str] = None
    vertices: Optional[np.ndarray] = None
    faces: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    vertex_colors: Optional[np.ndarray] = None

    def get_mesh_data(self, process: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.vertices is not None and self.faces is not None:
            return as_f32(self.vertices), as_i32(self.faces)
        if self.file_path:
            return _load_obj_mesh(self.file_path)
        raise ValueError(f"Mesh '{self.name}' has neither vertices/faces nor file_path")

    def save_as_mesh(self, file_path: str | Path) -> None:
        verts, faces = self.get_mesh_data()
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for tri in faces:
                f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


@dataclass
class VoxelGrid(Obstacle):
    dims: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    voxel_size: float = 0.02
    feature_tensor: Optional[np.ndarray] = None
    xyzr_tensor: Optional[np.ndarray] = None
    feature_dtype: Any = np.float32

    def get_grid_shape(self) -> Tuple[int, int, int]:
        if self.feature_tensor is not None and np.asarray(self.feature_tensor).ndim == 3:
            s = np.asarray(self.feature_tensor).shape
            return int(s[0]), int(s[1]), int(s[2])
        g = [max(1, int(round(d / self.voxel_size))) for d in self.dims]
        return g[0], g[1], g[2]

    def clone(self) -> "VoxelGrid":
        assert self.pose is not None
        return VoxelGrid(
            name=self.name,
            pose=list(self.pose),
            dims=list(self.dims),
            voxel_size=float(self.voxel_size),
            feature_tensor=None if self.feature_tensor is None else np.array(self.feature_tensor, copy=True),
            xyzr_tensor=None if self.xyzr_tensor is None else np.array(self.xyzr_tensor, copy=True),
        )


def _load_obj_mesh(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                for i in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[i], idx[i + 1]])
    return np.asarray(verts, dtype=np.float32).reshape(-1, 3), np.asarray(faces, dtype=np.int32).reshape(-1, 3)


@dataclass
class Scene:
    """Scene container (1:1 with curobo.scene.Scene / SceneCfg)."""

    cuboid: Optional[List[Cuboid]] = None
    sphere: Optional[List[Sphere]] = None
    capsule: Optional[List[Capsule]] = None
    cylinder: Optional[List[Cylinder]] = None
    mesh: Optional[List[Mesh]] = None
    voxel: Optional[List[VoxelGrid]] = None
    objects: Optional[List[Obstacle]] = None

    @classmethod
    def create(cls, data: str | Path | Dict[str, Any] | "Scene") -> "Scene":
        if isinstance(data, Scene):
            return data.clone()
        if isinstance(data, (str, Path)):
            p = resolve_scene_config_path(data)
            data = load_yaml(p)
        if not isinstance(data, dict):
            raise TypeError(f"Unsupported Scene.create input: {type(data)}")

        def _parse_group(key: str, ctor) -> Optional[List[Any]]:
            raw = data.get(key)
            if not raw:
                return None
            out = []
            if isinstance(raw, dict):
                for name, item in raw.items():
                    kw = dict(item)
                    kw.setdefault("name", name)
                    out.append(ctor(**kw))
            elif isinstance(raw, list):
                for item in raw:
                    out.append(item if isinstance(item, ctor) else ctor(**item))
            return out

        return cls(
            cuboid=_parse_group("cuboid", Cuboid),
            sphere=_parse_group("sphere", Sphere),
            capsule=_parse_group("capsule", Capsule),
            cylinder=_parse_group("cylinder", Cylinder),
            mesh=_parse_group("mesh", Mesh),
            voxel=_parse_group("voxel", VoxelGrid),
        )

    def add_obstacle(self, obstacle: Obstacle) -> None:
        if isinstance(obstacle, Cuboid):
            self.cuboid = (self.cuboid or []) + [obstacle]
        elif isinstance(obstacle, Sphere):
            self.sphere = (self.sphere or []) + [obstacle]
        elif isinstance(obstacle, Capsule):
            self.capsule = (self.capsule or []) + [obstacle]
        elif isinstance(obstacle, Cylinder):
            self.cylinder = (self.cylinder or []) + [obstacle]
        elif isinstance(obstacle, Mesh):
            self.mesh = (self.mesh or []) + [obstacle]
        elif isinstance(obstacle, VoxelGrid):
            self.voxel = (self.voxel or []) + [obstacle]
        else:
            self.objects = (self.objects or []) + [obstacle]

    def get_obstacle(self, name: str) -> Optional[Obstacle]:
        for grp in (self.cuboid, self.sphere, self.capsule, self.cylinder, self.mesh, self.voxel, self.objects):
            if not grp:
                continue
            for ob in grp:
                if ob.name == name:
                    return ob
        return None

    def remove_obstacle(self, name: str) -> bool:
        removed = False
        for attr in ("cuboid", "sphere", "capsule", "cylinder", "mesh", "voxel", "objects"):
            grp = getattr(self, attr)
            if grp:
                kept = [ob for ob in grp if ob.name != name]
                if len(kept) != len(grp):
                    setattr(self, attr, kept)
                    removed = True
        return removed

    def clone(self) -> "Scene":
        return copy.deepcopy(self)

    def to_runtime(self, runtime: Optional[Any] = None) -> Tuple[Any, Dict[str, Any]]:
        """Populate a native C++ SceneRuntime and return (scene_runtime, name->ObstacleHandle map)."""
        rt = runtime if runtime is not None else native.SceneRuntime()
        if runtime is not None:
            rt.clear()
        handles: Dict[str, Any] = {}
        for cub in self.cuboid or []:
            pos, quat = _pose_to_pos_quat(cub.pose)
            handles[cub.name] = rt.add_cuboid(pos, quat, [float(d) for d in cub.dims])
        for sph in self.sphere or []:
            pos, _ = _pose_to_pos_quat(sph.pose)
            handles[sph.name] = rt.add_sphere(pos, float(sph.radius))
        for cap in self.capsule or []:
            pos, quat = _pose_to_pos_quat(cap.pose)
            handles[cap.name] = rt.add_capsule(pos, quat, [float(x) for x in cap.base],
                                               [float(x) for x in cap.tip], float(cap.radius))
        for cyl in self.cylinder or []:
            pos, quat = _pose_to_pos_quat(cyl.pose)
            handles[cyl.name] = rt.add_cylinder(pos, quat, float(cyl.radius), float(cyl.height))
        for msh in self.mesh or []:
            pos, quat = _pose_to_pos_quat(msh.pose)
            verts, faces = msh.get_mesh_data()
            handles[msh.name] = rt.add_mesh(pos, quat, verts, faces)
        for vox in self.voxel or []:
            if vox.feature_tensor is not None:
                pos, quat = _pose_to_pos_quat(vox.pose)
                arr = as_f32(vox.feature_tensor)
                nx, ny, nz = vox.get_grid_shape()
                handles[vox.name] = rt.add_voxel_grid(pos, quat, nx, ny, nz, float(vox.voxel_size), arr.reshape(-1))
        return rt, handles


class SceneData:
    """Wrapper around native SceneRuntime compatible with curobo.scene.SceneData."""

    def __init__(self, scene: Optional[Scene] = None) -> None:
        self.scene = scene.clone() if scene is not None else Scene()
        self.runtime, self.handles = self.scene.to_runtime()

    @classmethod
    def create_cache(cls, cache: Optional[Dict[str, int]] = None,
                     device_cfg: Optional[DeviceCfg] = None) -> "SceneData":
        return cls(Scene())

    def add_obstacle(self, obstacle: Obstacle) -> None:
        self.scene.add_obstacle(obstacle)
        self.runtime, self.handles = self.scene.to_runtime(self.runtime)

    def update_obstacle_pose(self, name: str, pose: Pose | Sequence[float]) -> bool:
        handle = self.handles.get(name)
        if handle is None:
            return False
        pos, quat = _pose_to_pos_quat(pose)
        return bool(self.runtime.update_pose(handle, pos, quat))

    def clear_cache(self) -> None:
        self.scene = Scene()
        self.runtime.clear()
        self.handles.clear()


__all__ = [
    "Scene",
    "SceneData",
    "Obstacle",
    "Cuboid",
    "Sphere",
    "Capsule",
    "Cylinder",
    "Mesh",
    "VoxelGrid",
]
