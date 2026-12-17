#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 5-A (Triangle Mesh BVH & Scene Mesh Collision) golden fixtures from cuRobo v0.9.0."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

CUROBO_REF_ROOT = Path(os.environ.get("CUROBO_REF_DIR", "/workspace/curobo_ref"))
if CUROBO_REF_ROOT.exists() and str(CUROBO_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_REF_ROOT))


def save_bin(out_dir: Path, name: str, arr: np.ndarray) -> dict[str, Any]:
    arr_c = np.ascontiguousarray(arr)
    file_name = f"{name}.bin"
    raw = arr_c.tobytes()
    (out_dir / file_name).write_bytes(raw)
    return {
        "file": file_name,
        "dtype": str(arr_c.dtype),
        "shape": list(arr_c.shape),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from curobo._src.geom.sphere_fit.wp_mesh_query import WarpMeshQuery
    from curobo._src.geom.types import Cuboid, Mesh, SceneCfg
    from curobo._src.types.device_cfg import DeviceCfg

    out_dir = Path("/workspace/vkrobo/tests/golden/phase5a_mesh_v090")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)

    manifest: dict[str, Any] = {"version": "v0.9.0", "tensors": {}}

    # 1. Closed box mesh (0.10 x 0.08 x 0.06) + non-convex torus mesh for WarpMeshQuery SDF
    box_tm = trimesh.creation.box(extents=[0.10, 0.08, 0.06])
    torus_tm = trimesh.creation.torus(major_radius=0.08, minor_radius=0.025, major_sections=24, minor_sections=12)

    rng = np.random.default_rng(20260501)
    # Deterministic query points: interior, near-surface, exterior, corner, edge
    box_pts = np.vstack([
        np.array([
            [0.0, 0.0, 0.0],
            [0.02, 0.01, -0.01],
            [0.08, 0.0, 0.0],
            [-0.07, 0.06, 0.05],
            [0.05, 0.04, 0.03],
            [0.0, -0.04, 0.01],
            [0.03, 0.02, 0.09],
            [-0.02, -0.03, -0.025],
        ], dtype=np.float32),
        rng.uniform(-0.12, 0.12, size=(56, 3)).astype(np.float32),
    ])
    torus_pts = np.vstack([
        np.array([
            [0.0, 0.0, 0.0],       # hole center (outside!)
            [0.08, 0.0, 0.0],      # tube center (inside!)
            [-0.08, 0.0, 0.01],    # tube interior
            [0.12, 0.0, 0.0],      # outside outer rim
            [0.08, 0.0, 0.04],     # above tube
        ], dtype=np.float32),
        rng.uniform(-0.14, 0.14, size=(59, 3)).astype(np.float32),
    ])

    for prefix, tm, pts_np in [("box", box_tm, box_pts), ("torus", torus_tm, torus_pts)]:
        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int32)
        q = WarpMeshQuery(tm, device=dev.device)
        pts_t = torch.from_numpy(pts_np).to(dev.device)
        sdf_t, grad_t = q.query_sdf(pts_t)
        cl_t, _ = q.query_closest_point(pts_t)

        manifest["tensors"][f"{prefix}_verts"] = save_bin(out_dir, f"{prefix}_verts", verts)
        manifest["tensors"][f"{prefix}_faces"] = save_bin(out_dir, f"{prefix}_faces", faces)
        manifest["tensors"][f"{prefix}_query_pts"] = save_bin(out_dir, f"{prefix}_query_pts", pts_np)
        manifest["tensors"][f"{prefix}_sdf"] = save_bin(out_dir, f"{prefix}_sdf", sdf_t.cpu().numpy().astype(np.float32))
        manifest["tensors"][f"{prefix}_grad_outward"] = save_bin(out_dir, f"{prefix}_grad_outward", grad_t.cpu().numpy().astype(np.float32))
        manifest["tensors"][f"{prefix}_closest"] = save_bin(out_dir, f"{prefix}_closest", cl_t.cpu().numpy().astype(np.float32))

    # 2. Scene static & swept mesh collision vs analytic cuboid (rotated + translated pose)
    pose = [0.15, -0.08, 0.25, 0.9238795, 0.0, 0.0, 0.3826834]  # 45 deg Z rotation
    dims = [0.10, 0.08, 0.06]
    cuboid = Cuboid(name="box", dims=dims, pose=pose)
    tm_box = cuboid.get_trimesh_mesh()
    mesh_obs = Mesh(
        name="mesh_box",
        vertices=tm_box.vertices.tolist(),
        faces=tm_box.faces.reshape(-1).tolist(),
        pose=pose,
    )

    # Static spheres: B=2, H=1, S=8
    static_spheres = np.array([
        [
            [0.15, -0.08, 0.25, 0.03],    # deep inside
            [0.22, -0.08, 0.25, 0.04],    # near rotated face
            [0.24, -0.02, 0.25, 0.05],    # near edge
            [0.15, -0.08, 0.32, 0.05],    # above top face
            [0.15, -0.08, 0.50, 0.05],    # far outside (zero cost)
            [0.10, -0.13, 0.23, 0.04],    # near corner
            [0.18, -0.04, 0.28, 0.035],   # touching surface
            [0.00, 0.00, 0.00, 0.02],     # far away
        ],
        [
            [0.16, -0.07, 0.26, 0.025],
            [0.20, -0.10, 0.25, 0.04],
            [0.12, -0.05, 0.22, 0.045],
            [0.15, -0.08, 0.18, 0.05],
            [0.15, -0.08, 0.29, 0.02],
            [0.25, -0.08, 0.25, 0.02],
            [0.14, -0.09, 0.24, 0.03],
            [0.50, 0.50, 0.50, 0.05],
        ],
    ], dtype=np.float32)[:, None, :, :]

    eta = 0.015
    weight = 2.0
    pts_static = torch.from_numpy(static_spheres).to(dev.device)
    for label, cfg in [("static_cuboid", SceneCfg(cuboid=[cuboid])), ("static_mesh", SceneCfg(mesh=[mesh_obs]))]:
        ch = SceneCollision.from_config(SceneCollisionCfg(device_cfg=dev, scene_model=cfg, cache={"cuboid": 4, "mesh": 4}))
        buf = CollisionBuffer.from_shape(pts_static.shape, dev)
        d = ch.get_sphere_distance_raw(
            pts_static, buf,
            weight=torch.tensor([weight], device=dev.device),
            activation_distance=torch.tensor([eta], device=dev.device),
            sum_distance=False,
        )
        manifest["tensors"][f"{label}_dist"] = save_bin(out_dir, f"{label}_dist", d[:, 0, :].cpu().numpy().astype(np.float32))
        manifest["tensors"][f"{label}_grad"] = save_bin(out_dir, f"{label}_grad", buf.gradient[:, 0, :, :].cpu().numpy().astype(np.float32))

    # Swept spheres: B=1, H=5, S=2 moving across the rotated mesh
    swept_spheres = np.array([[
        [[0.02, -0.08, 0.25, 0.025], [0.15, -0.22, 0.25, 0.03]],
        [[0.09, -0.08, 0.25, 0.025], [0.15, -0.14, 0.25, 0.03]],
        [[0.15, -0.08, 0.25, 0.025], [0.15, -0.08, 0.25, 0.03]],
        [[0.21, -0.08, 0.25, 0.025], [0.15, -0.02, 0.25, 0.03]],
        [[0.28, -0.08, 0.25, 0.025], [0.15,  0.08, 0.25, 0.03]],
    ]], dtype=np.float32)
    pts_swept = torch.from_numpy(swept_spheres).to(dev.device)
    traj_dt = torch.tensor([0.1], device=dev.device, dtype=torch.float32)

    for label, cfg in [("swept_cuboid", SceneCfg(cuboid=[cuboid])), ("swept_mesh", SceneCfg(mesh=[mesh_obs]))]:
        ch = SceneCollision.from_config(SceneCollisionCfg(device_cfg=dev, scene_model=cfg, cache={"cuboid": 4, "mesh": 4}))
        buf = CollisionBuffer.from_shape(pts_swept.shape, dev)
        d = ch.get_swept_sphere_distance_raw(
            pts_swept, buf,
            weight=torch.tensor([weight], device=dev.device),
            activation_distance=torch.tensor([eta], device=dev.device),
            trajectory_dt=traj_dt,
            sum_distance=False,
            enable_speed_metric=True,
        )
        manifest["tensors"][f"{label}_dist"] = save_bin(out_dir, f"{label}_dist", d.cpu().numpy().astype(np.float32))
        manifest["tensors"][f"{label}_grad"] = save_bin(out_dir, f"{label}_grad", buf.gradient.cpu().numpy().astype(np.float32))

    manifest["tensors"]["static_spheres"] = save_bin(out_dir, "static_spheres", static_spheres[:, 0, :, :])
    manifest["tensors"]["swept_spheres"] = save_bin(out_dir, "swept_spheres", swept_spheres)
    manifest["scene_meta"] = {
        "pose": pose,
        "dims": dims,
        "eta": eta,
        "weight": weight,
        "traj_dt": 0.1,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Dumped {len(manifest['tensors'])} tensors to {out_dir}")


if __name__ == "__main__":
    main()
