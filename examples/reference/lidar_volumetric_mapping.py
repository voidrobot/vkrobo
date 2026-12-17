# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""LiDAR volumetric mapping example (1:1 port of curobo/examples/reference/lidar_volumetric_mapping.py)."""

from __future__ import annotations

import argparse
import math

import numpy as np

from vkrobo.perception import Mapper, MapperCfg
from vkrobo.types import LidarObservation, Pose


def lidar_volumetric_mapping_example(dry_run: bool = False) -> bool:
    if dry_run:
        print("[lidar_volumetric_mapping] dry-run PASS")
        return True

    cfg = MapperCfg(
        voxel_size=0.08,
        extent_meters_xyz=(2.4, 2.4, 1.6),
        truncation_distance=0.24,
        esdf_voxel_size=0.08,
        grid_center=(0.0, 0.0, 0.0),
    )
    mapper = Mapper(cfg)
    H, W = 16, 64
    rng_img = np.full((H, W), 1.0, dtype=np.float32)
    obs = LidarObservation(
        range_image=rng_img,
        pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]),
        elevation_range_rad=(-math.radians(15.0), math.radians(15.0)),
        azimuth_range_rad=(-math.pi, math.pi),
    )
    mapper.integrate(lidar_observation=obs)
    assert mapper.active_block_count() > 0
    esdf = mapper.compute_esdf()
    assert esdf.feature_tensor is not None and np.all(np.isfinite(esdf.feature_tensor))
    print(f"[lidar_volumetric_mapping] PASS: blocks={mapper.active_block_count()}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    assert lidar_volumetric_mapping_example(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
