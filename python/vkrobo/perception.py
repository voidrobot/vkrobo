# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""3D perception, TSDF/ESDF mapping, depth filtering, calibration, and segmentation (curobo.perception)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from vkrobo._native import as_f32, as_u8, create_backend, load_robot_artifact_auto, native
from vkrobo.kinematics import Kinematics
from vkrobo.scene import Mesh, Scene, SceneData, VoxelGrid
from vkrobo.types import CameraObservation, DeviceCfg, LidarObservation, Pose


@dataclass
class SemanticFilter:
    target: Optional[np.ndarray] = None
    target_class: int = -1
    min_similarity: float = 0.5
    exclude: bool = False


@dataclass
class OccupiedVoxels:
    centers: np.ndarray
    colors: Optional[np.ndarray] = None

    def colors_uint8(self) -> np.ndarray:
        if self.colors is not None:
            return self.colors.astype(np.uint8)
        return np.full((self.centers.shape[0], 3), 180, dtype=np.uint8)


@dataclass
class OccupiedPoints:
    points: np.ndarray
    normals: Optional[np.ndarray] = None


@dataclass
class MatchedVoxels:
    voxels: OccupiedVoxels
    block_scores: np.ndarray
    block_pool_idx: np.ndarray


@dataclass
class RenderedFeatures:
    depth: np.ndarray
    normals: np.ndarray
    valid: np.ndarray
    points: Optional[np.ndarray] = None


class FilterDepth:
    """Bilateral + flying-pixel depth filter backed by C++17 + Vulkan ComputeBackend."""

    def __init__(
        self,
        image_shape: Tuple[int, int] = (480, 640),
        depth_minimum_distance: float = 0.1,
        depth_maximum_distance: float = 10.0,
        flying_pixel_threshold: float = 0.5,
        bilateral_kernel_size: int = 5,
        enable_flying_pixel: bool = True,
        enable_bilateral: bool = True,
        device_cfg: Optional[DeviceCfg] = None,
    ) -> None:
        self.image_shape = image_shape
        self.params = native.FilterDepthParams()
        self.params.depth_minimum_distance = float(depth_minimum_distance)
        self.params.depth_maximum_distance = float(depth_maximum_distance)
        self.params.flying_pixel_threshold = float(flying_pixel_threshold)
        self.params.bilateral_kernel_size = int(bilateral_kernel_size)
        self.params.enable_flying_pixel = bool(enable_flying_pixel)
        self.params.enable_bilateral = bool(enable_bilateral)
        self._backend = create_backend(native.RobotArtifact(), (device_cfg or DeviceCfg()).backend)

    def __call__(self, depth_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._backend.compute_filter_depth(as_f32(depth_image), self.params)


@dataclass
class MapperCfg:
    voxel_size: float = 0.02
    extent_meters_xyz: Tuple[float, float, float] = (2.0, 2.0, 2.0)
    truncation_distance: float = 0.06
    block_size: int = 8
    esdf_voxel_size: Optional[float] = None
    grid_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_minimum_distance: float = 0.1
    depth_maximum_distance: float = 5.0
    minimum_tsdf_weight: float = 0.1
    enable_static: bool = True
    feature_dim: int = 0
    enable_instances: bool = False
    enable_rgb: bool = True
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)


class Mapper:
    """Block-sparse 3D TSDF/ESDF mapper backed by C++17 + Vulkan Mapper3D."""

    def __init__(self, config: MapperCfg) -> None:
        self.config = config
        esdf_vs = float(config.esdf_voxel_size if config.esdf_voxel_size is not None else config.voxel_size)
        ncfg = native.Mapper3DConfig()
        ncfg.voxel_size = float(config.voxel_size)
        ncfg.truncation_distance = float(config.truncation_distance)
        ncfg.block_size = int(config.block_size)
        ncfg.esdf_voxel_size = esdf_vs
        nx = max(4, min(256, int(round(config.extent_meters_xyz[0] / esdf_vs))))
        ny = max(4, min(256, int(round(config.extent_meters_xyz[1] / esdf_vs))))
        nz = max(4, min(256, int(round(config.extent_meters_xyz[2] / esdf_vs))))
        ncfg.esdf_grid_shape = [nx, ny, nz]
        ncfg.origin = [float(config.grid_center[0]), float(config.grid_center[1]), float(config.grid_center[2])]
        ncfg.depth_minimum_distance = float(config.depth_minimum_distance)
        ncfg.depth_maximum_distance = float(config.depth_maximum_distance)
        ncfg.minimum_tsdf_weight = float(config.minimum_tsdf_weight)
        ncfg.feature_dim = int(config.feature_dim)
        ncfg.enable_instances = bool(config.enable_instances)
        ncfg.enable_rgb = bool(config.enable_rgb)
        self._esdf_shape = (nx, ny, nz)
        self._esdf_vs = esdf_vs
        self._origin = list(ncfg.origin)
        self._backend = create_backend(native.RobotArtifact(), config.device_cfg.backend)
        self._native = native.Mapper3D(ncfg, self._backend)
        self._feature_store: List[Tuple[np.ndarray, np.ndarray]] = []  # (points [N,3], features [N,D])

    def reset(self) -> None:
        self._native.reset()
        self._feature_store.clear()

    def active_block_count(self) -> int:
        return int(self._native.active_block_count())

    def memory_usage_mb(self) -> float:
        return self.active_block_count() * (8**3 * 8) / (1024.0 * 1024.0)

    def integrate(
        self,
        camera_observation: Optional[CameraObservation] = None,
        lidar_observation: Optional[LidarObservation] = None,
    ) -> None:
        if camera_observation is not None:
            depth = as_f32(camera_observation.depth_image)
            if depth.ndim == 3:
                depth = depth[0]
            intr = as_f32(camera_observation.intrinsics)
            if intr.ndim == 3:
                intr = intr[0]
            if intr.shape == (3, 3):
                fxfycxcy = [float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])]
            else:
                flat = intr.reshape(-1)
                fxfycxcy = [float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])]
            p_list = camera_observation.pose.to_list()
            rgb = None
            if camera_observation.rgb_image is not None:
                r = as_u8(camera_observation.rgb_image)
                if r.ndim == 4:
                    r = r[0]
                rgb = r
            feats = None
            if camera_observation.feature_grid is not None:
                fg = as_f32(camera_observation.feature_grid)
                if fg.ndim == 4:
                    fg = fg[0]
                if fg.shape[:2] == depth.shape:
                    feats = fg
                self._record_feature_points(depth, fxfycxcy, camera_observation.pose, fg)
            self._native.integrate_depth(depth, fxfycxcy, p_list[:3], p_list[3:7], rgb, feats, None)

        if lidar_observation is not None:
            rng = as_f32(lidar_observation.range_image)
            if rng.ndim == 3:
                rng = rng[0]
            p_list = lidar_observation.pose.to_list()
            self._native.integrate_lidar(
                rng,
                float(lidar_observation.azimuth_range_rad[0]),
                float(lidar_observation.azimuth_range_rad[1]),
                float(lidar_observation.elevation_range_rad[0]),
                float(lidar_observation.elevation_range_rad[1]),
                p_list[:3],
                p_list[3:7],
            )

    def _record_feature_points(self, depth: np.ndarray, intr: List[float], pose: Pose, fg: np.ndarray) -> None:
        H, W = depth.shape
        fh, fw, fd = fg.shape
        ys = np.linspace(0, H - 1, fh).astype(np.int32)
        xs = np.linspace(0, W - 1, fw).astype(np.int32)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        z = depth[yy, xx]
        valid = (z > self.config.depth_minimum_distance) & (z < self.config.depth_maximum_distance)
        if not np.any(valid):
            return
        fx, fy, cx, cy = intr
        x_cam = (xx[valid] - cx) * z[valid] / max(fx, 1e-6)
        y_cam = (yy[valid] - cy) * z[valid] / max(fy, 1e-6)
        pts_cam = np.stack([x_cam, y_cam, z[valid]], axis=-1).astype(np.float32)
        pts_w = pose.transform_points(pts_cam)
        feat_v = fg[valid].astype(np.float32)
        self._feature_store.append((pts_w, feat_v))

    def update_static_obstacles(self, scene: Scene | SceneData) -> None:
        self._native.clear_static_channel()
        sc = scene.scene if isinstance(scene, SceneData) else scene
        for c in sc.cuboid or []:
            assert c.pose is not None
            self._native.stamp_cuboid(c.pose[:3], c.pose[3:7], [float(x) for x in c.dims])
        for s in sc.sphere or []:
            assert s.pose is not None
            self._native.stamp_sphere(s.pose[:3], float(s.radius))

    def compute_esdf(self, esdf_origin: Optional[List[float]] = None) -> VoxelGrid:
        esdf = self._native.compute_esdf()
        nx, ny, nz = self._esdf_shape
        dims = [nx * self._esdf_vs, ny * self._esdf_vs, nz * self._esdf_vs]
        return VoxelGrid(
            name="mapper_esdf",
            pose=[self._origin[0], self._origin[1], self._origin[2], 1.0, 0.0, 0.0, 0.0],
            dims=dims,
            voxel_size=self._esdf_vs,
            feature_tensor=esdf,
        )

    def extract_mesh(self, surface_only: bool = False) -> Mesh:
        raw = self._native.extract_mesh()
        return Mesh(
            name="mapper_mesh",
            vertices=raw["vertices"],
            faces=raw["triangles"],
            normals=raw["normals"],
            vertex_colors=raw["colors"],
        )

    def extract_occupied_voxels(self, surface_only: bool = True, max_points: int = 100000, **kwargs) -> OccupiedVoxels:
        esdf = self._native.compute_esdf()
        occ = np.argwhere(esdf <= self._esdf_vs)
        if occ.shape[0] > max_points:
            occ = occ[:max_points]
        nx, ny, nz = self._esdf_shape
        lo = np.array([
            self._origin[0] - 0.5 * nx * self._esdf_vs,
            self._origin[1] - 0.5 * ny * self._esdf_vs,
            self._origin[2] - 0.5 * nz * self._esdf_vs,
        ], dtype=np.float32)
        centers = lo + (occ.astype(np.float32) + 0.5) * self._esdf_vs
        return OccupiedVoxels(centers=centers)

    def extract_matching_feature_voxels(
        self,
        feature_vector: np.ndarray,
        top_k: int = 100,
        minimum_score: float = 0.0,
        **kwargs,
    ) -> MatchedVoxels:
        q = as_f32(feature_vector).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        if not self._feature_store:
            empty = np.zeros((0, 3), dtype=np.float32)
            return MatchedVoxels(OccupiedVoxels(empty), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32))
        pts = np.concatenate([p for p, _ in self._feature_store], axis=0)
        feats = np.concatenate([f for _, f in self._feature_store], axis=0)
        norms = np.maximum(np.linalg.norm(feats, axis=-1, keepdims=True), 1e-8)
        scores = (feats / norms) @ q
        keep = scores >= float(minimum_score)
        pts, scores = pts[keep], scores[keep]
        if scores.size > top_k:
            idx = np.argsort(-scores)[:top_k]
            pts, scores = pts[idx], scores[idx]
        return MatchedVoxels(
            voxels=OccupiedVoxels(centers=pts),
            block_scores=scores.astype(np.float32),
            block_pool_idx=np.arange(scores.size, dtype=np.int32),
        )

    def clear_region(self, aabb_min: Sequence[float], aabb_max: Sequence[float]) -> None:
        lo = np.asarray(aabb_min, dtype=np.float32)
        hi = np.asarray(aabb_max, dtype=np.float32)
        new_store = []
        for pts, feats in self._feature_store:
            outside = np.any((pts < lo) | (pts > hi), axis=-1)
            if np.any(outside):
                new_store.append((pts[outside], feats[outside]))
        self._feature_store = new_store

    def render(self, height: int, width: int, intrinsics: np.ndarray, pose: Pose) -> RenderedFeatures:
        intr = as_f32(intrinsics)
        if intr.shape == (3, 3):
            fxfycxcy = [float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])]
        else:
            flat = intr.reshape(-1)
            fxfycxcy = [float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])]
        p = pose.to_list()
        raw = self._native.render_depth(int(height), int(width), fxfycxcy, p[:3], p[3:7])
        return RenderedFeatures(
            depth=raw["hit_depths"],
            normals=raw["hit_normals"],
            valid=raw["valid"].astype(bool),
            points=raw["hit_points"],
        )

    def save_blocks(self, path: str | Path) -> None:
        self._native.save_checkpoint(str(path))

    @classmethod
    def load_blocks(cls, path: str | Path, config: MapperCfg) -> "Mapper":
        m = cls(config)
        m._native.load_checkpoint(str(path), -1.0)
        return m


def _make_sphere_icosahedron(center: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    # Minimal watertight octahedron mesh per collision sphere for mesh-free RobotMesh fallback
    v = np.array([
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]
    ], dtype=np.float32) * float(radius) + center[None, :]
    f = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ], dtype=np.int32)
    return v, f


class RobotMesh:
    """Kinematic robot surface mesh helper for pose calibration (zero Warp/PyTorch)."""

    def __init__(self, kinematics: Kinematics) -> None:
        self.kinematics = kinematics
        self.vertices = np.zeros((0, 3), dtype=np.float32)
        self.faces = np.zeros((0, 3), dtype=np.int32)
        self.update(kinematics.default_joint_position)

    @classmethod
    def from_kinematics(cls, kinematics: Kinematics, device: Any = None) -> "RobotMesh":
        return cls(kinematics)

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def update(self, joint_angles: np.ndarray) -> None:
        st = self.kinematics.compute_kinematics(as_f32(joint_angles))
        assert st.robot_spheres is not None
        sph = st.robot_spheres.reshape(-1, 4)
        vs, fs = [], []
        v_off = 0
        for s in sph:
            if s[3] <= 0.0:
                continue
            v, f = _make_sphere_icosahedron(s[:3], float(s[3]))
            vs.append(v)
            fs.append(f + v_off)
            v_off += v.shape[0]
        if vs:
            self.vertices = np.concatenate(vs, axis=0)
            self.faces = np.concatenate(fs, axis=0)

    def sample_surface_points(self, n_points: int = 500, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.faces.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        tri_idx = rng.integers(0, self.faces.shape[0], size=n_points)
        r1 = np.sqrt(rng.random(n_points, dtype=np.float32))[:, None]
        r2 = rng.random(n_points, dtype=np.float32)[:, None]
        v0 = self.vertices[self.faces[tri_idx, 0]]
        v1 = self.vertices[self.faces[tri_idx, 1]]
        v2 = self.vertices[self.faces[tri_idx, 2]]
        return ((1.0 - r1) * v0 + (r1 * (1.0 - r2)) * v1 + (r1 * r2) * v2).astype(np.float32)


@dataclass
class DetectorCfg:
    rotation_samples: int = 32
    coarse_iterations: int = 50
    fine_iterations: int = 50
    refine_surface: bool = False
    random_seed: int = 0


@dataclass
class SDFDetectorCfg(DetectorCfg):
    refine_surface: bool = True
    surface_iterations: int = 10


@dataclass
class DetectionResult:
    pose: Pose
    alignment_error: float
    n_iterations: int
    confidence: float = 1.0
    compute_time: float = 0.0
    success: bool = True


class PoseDetector:
    """Point-to-plane ICP + Mesh-SDF 6D robot pose detector backed by C++17 PoseCalibration."""

    def __init__(self, robot_mesh: RobotMesh, config: Optional[DetectorCfg] = None) -> None:
        self.robot_mesh = robot_mesh
        self.config = config or DetectorCfg()
        ncfg = native.PoseCalibrationConfig()
        ncfg.rotation_samples = int(self.config.rotation_samples)
        ncfg.coarse_iterations = int(self.config.coarse_iterations)
        ncfg.fine_iterations = int(self.config.fine_iterations)
        ncfg.refine_surface = bool(self.config.refine_surface)
        ncfg.random_seed = int(self.config.random_seed)
        if isinstance(self.config, SDFDetectorCfg):
            ncfg.surface_iterations = int(self.config.surface_iterations)
        self._native = native.PoseCalibration(ncfg, robot_mesh.kinematics.backend)

    def detect_from_points(
        self,
        observed_points: np.ndarray,
        config: Optional[np.ndarray] = None,
        initial_pose: Optional[Pose] = None,
    ) -> DetectionResult:
        t0 = time.perf_counter()
        if config is not None:
            self.robot_mesh.update(config)
        seed_mat = None if initial_pose is None else initial_pose.get_matrix()[0]
        raw = self._native.detect(self.robot_mesh.vertices, self.robot_mesh.faces, as_f32(observed_points), seed_mat)
        pose = Pose.from_matrix(raw["camera_from_base"])
        err = float(raw["surface_rms"] if self.config.refine_surface and raw["surface_rms"] > 0 else raw["icp_mean_distance"])
        return DetectionResult(
            pose=pose,
            alignment_error=err,
            n_iterations=int(raw["fine_iterations"]) + int(raw["surface_iterations"]),
            confidence=float(raw["valid_ratio"]),
            compute_time=time.perf_counter() - t0,
            success=bool(raw["success"]),
        )


class SDFPoseDetector(PoseDetector):
    def __init__(self, robot_mesh: RobotMesh, config: Optional[SDFDetectorCfg] = None) -> None:
        super().__init__(robot_mesh, config or SDFDetectorCfg())


class RobotSegmenter:
    """Segments robot points and depth pixels out of observations using ComputeBackend FK."""

    def __init__(self, robot: str | Path | Any, distance_threshold: float = 0.05,
                 device_cfg: Optional[DeviceCfg] = None) -> None:
        self.artifact = load_robot_artifact_auto(robot)
        self.backend = create_backend(self.artifact, (device_cfg or DeviceCfg()).backend)
        self.distance_threshold = float(distance_threshold)
        self._native = native.RobotSegmenter(self.backend, self.distance_threshold)

    @classmethod
    def from_robot_file(
        cls,
        robot_file: str | Path,
        distance_threshold: float = 0.05,
        device_cfg: Optional[DeviceCfg] = None,
        **kwargs,
    ) -> "RobotSegmenter":
        return cls(robot=robot_file, distance_threshold=distance_threshold, device_cfg=device_cfg)

    def segment_point_cloud(self, points_xyz: np.ndarray, q: np.ndarray) -> np.ndarray:
        return self._native.segment_point_cloud(as_f32(points_xyz), as_f32(q))

    def get_robot_mask(
        self,
        camera_obs: CameraObservation,
        joint_state: Any,
        depth_to_meter: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        depth = as_f32(camera_obs.depth_image)
        if depth.ndim == 3:
            depth = depth[0]
        intr = as_f32(camera_obs.intrinsics)
        if intr.ndim == 3:
            intr = intr[0]
        if intr.shape == (3, 3):
            fxfycxcy = [float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])]
        else:
            flat = intr.reshape(-1)
            fxfycxcy = [float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])]
        p = camera_obs.pose.to_list()
        q = as_f32(joint_state.position if hasattr(joint_state, "position") else joint_state).reshape(-1)
        return self._native.segment_depth_image(depth, fxfycxcy, float(depth_to_meter), p[:3], p[3:7], q)

    def get_robot_mask_from_active_js(
        self,
        camera_obs: CameraObservation,
        active_joint_state: Any,
        depth_to_meter: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.get_robot_mask(camera_obs, active_joint_state, depth_to_meter=depth_to_meter)

    def get_pointcloud_from_depth(self, camera_obs: CameraObservation) -> np.ndarray:
        depth = as_f32(camera_obs.depth_image)
        if depth.ndim == 3:
            depth = depth[0]
        intr = as_f32(camera_obs.intrinsics)
        if intr.ndim == 3:
            intr = intr[0]
        fx, fy, cx, cy = (float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])) if intr.shape == (3, 3) else tuple(float(x) for x in intr.reshape(-1)[:4])
        H, W = depth.shape
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        x = (xx - cx) * depth / max(fx, 1e-6)
        y = (yy - cy) * depth / max(fy, 1e-6)
        pts_cam = np.stack([x, y, depth], axis=-1).reshape(-1, 3)
        return camera_obs.pose.transform_points(pts_cam)


__all__ = [
    "DetectorCfg",
    "DetectionResult",
    "FilterDepth",
    "Mapper",
    "MapperCfg",
    "MatchedVoxels",
    "OccupiedVoxels",
    "OccupiedPoints",
    "PoseDetector",
    "RobotMesh",
    "RobotSegmenter",
    "RenderedFeatures",
    "SemanticFilter",
    "SDFDetectorCfg",
    "SDFPoseDetector",
]
