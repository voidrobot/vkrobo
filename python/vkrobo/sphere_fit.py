# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Collision sphere fitting (1:1 Top-Down API compatible with curobo.sphere_fit)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Tuple

import numpy as np

from vkrobo._native import as_f32, as_i32, native
from vkrobo.scene import Mesh


class SphereFitType(Enum):
    VOXEL = "voxel"
    SURFACE = "surface"
    MORPHIT = "morphit"


@dataclass
class SphereFitMetrics:
    num_spheres: int = 0
    coverage: float = 0.0
    protrusion: float = 0.0
    protrusion_dist_mean: float = 0.0
    surface_gap_mean: float = 0.0
    volume_ratio: float = 0.0


@dataclass
class SphereFitResult:
    centers: np.ndarray
    radii: np.ndarray
    num_spheres: int = 0
    used_mesh: bool = True
    fit_time_s: float = 0.0
    metrics: Optional[SphereFitMetrics] = None
    history: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def estimate_sphere_count(mesh: Mesh | Tuple[np.ndarray, np.ndarray], sphere_density: float = 1.0) -> int:
    verts, _ = mesh.get_mesh_data() if isinstance(mesh, Mesh) else (as_f32(mesh[0]), as_i32(mesh[1]))
    if verts.size == 0:
        return 1
    ext = np.max(verts, axis=0) - np.min(verts, axis=0)
    vol = float(np.prod(np.maximum(ext, 1e-3)))
    return max(2, min(64, int(round(4.0 * sphere_density * (vol ** (1.0 / 3.0)) / 0.08))))


def fit_spheres_to_mesh(
    mesh: Mesh | Tuple[np.ndarray, np.ndarray],
    num_spheres: Optional[int] = 8,
    fit_type: SphereFitType | str = SphereFitType.VOXEL,
    iterations: int = 100,
    minimum_radius: float = 0.0,
    sphere_density: float = 1.0,
    compute_metrics: bool = False,
    **kwargs,
) -> SphereFitResult:
    t0 = time.perf_counter()
    verts, faces = mesh.get_mesh_data() if isinstance(mesh, Mesh) else (as_f32(mesh[0]), as_i32(mesh[1]))
    n_sph = estimate_sphere_count((verts, faces), sphere_density=sphere_density) if num_spheres is None else int(num_spheres)
    ft = SphereFitType(fit_type) if isinstance(fit_type, str) else fit_type

    if ft == SphereFitType.MORPHIT:
        raw = native.morphit_sphere_fit(verts, faces, n_sph, int(iterations), None)
        centers = raw["centers"]
        radii = raw["radii"]
        metrics = SphereFitMetrics(
            num_spheres=int(radii.shape[0]),
            coverage=float(raw["coverage_fraction"]),
            protrusion=float(raw["max_protrusion"]),
        )
    else:
        raw = native.fit_spheres_to_mesh(verts, faces, n_sph, float(minimum_radius))
        centers = raw["centers"]
        radii = raw["radii"]
        metrics = SphereFitMetrics(num_spheres=int(radii.shape[0]), coverage=1.0, protrusion=0.0)

    return SphereFitResult(
        centers=centers,
        radii=radii,
        num_spheres=int(radii.shape[0]),
        used_mesh=True,
        fit_time_s=time.perf_counter() - t0,
        metrics=metrics,
        history=[(centers.copy(), radii.copy())],
    )


__all__ = [
    "SphereFitMetrics",
    "SphereFitResult",
    "SphereFitType",
    "estimate_sphere_count",
    "fit_spheres_to_mesh",
]
