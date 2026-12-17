# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Volumetric TSDF/ESDF mapping example (1:1 port of curobo/examples/getting_started/volumetric_mapping.py)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from vkrobo.perception import FilterDepth, Mapper, MapperCfg
from vkrobo.scene import Cuboid, Scene, SceneData
from vkrobo.types import CameraObservation, Pose


def volumetric_mapping_example() -> bool:
    cfg = MapperCfg(
        voxel_size=0.05,
        extent_meters_xyz=(1.6, 1.6, 1.6),
        truncation_distance=0.15,
        esdf_voxel_size=0.05,
        grid_center=(0.0, 0.0, 0.8),
    )
    mapper = Mapper(cfg)
    depth_filter = FilterDepth(image_shape=(32, 32), depth_minimum_distance=0.1, depth_maximum_distance=4.0)

    # Synthetic planar wall at z=1.0m
    H, W = 32, 32
    depth = np.full((H, W), 1.0, dtype=np.float32)
    rgb = np.full((H, W, 3), 128, dtype=np.uint8)
    intr = np.array([[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    filtered, _ = depth_filter(depth)
    obs = CameraObservation(depth_image=filtered, intrinsics=intr, pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]), rgb_image=rgb)
    mapper.integrate(camera_observation=obs)
    assert mapper.active_block_count() > 0

    scene_data = SceneData.create_cache()
    scene_data.add_obstacle(Cuboid(name="static_box", dims=[0.2, 0.2, 0.2], pose=[0.0, 0.0, 0.5, 1, 0, 0, 0]))
    mapper.update_static_obstacles(scene_data)

    esdf_grid = mapper.compute_esdf()
    assert esdf_grid.feature_tensor is not None and np.all(np.isfinite(esdf_grid.feature_tensor))
    mesh = mapper.extract_mesh()
    assert mesh.vertices.shape[0] > 0
    rendered = mapper.render(H, W, intr, Pose.from_list([0, 0, 0, 1, 0, 0, 0]))
    assert rendered.depth.shape == (H, W)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "blocks.vkmc"
        mapper.save_blocks(ckpt)
        mapper2 = Mapper.load_blocks(ckpt, cfg)
        assert mapper2.active_block_count() == mapper.active_block_count()

    print(f"[volumetric_mapping] PASS: blocks={mapper.active_block_count()}, verts={mesh.vertices.shape[0]}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert volumetric_mapping_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
