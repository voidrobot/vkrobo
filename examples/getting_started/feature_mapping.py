# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Semantic feature mapping example (1:1 port of curobo/examples/getting_started/feature_mapping.py)."""

from __future__ import annotations

import argparse

import numpy as np

from vkrobo.perception import Mapper, MapperCfg
from vkrobo.types import CameraObservation, Pose


def feature_mapping_example() -> bool:
    feat_dim = 8
    cfg = MapperCfg(
        voxel_size=0.05,
        extent_meters_xyz=(1.6, 1.6, 1.6),
        truncation_distance=0.15,
        esdf_voxel_size=0.05,
        grid_center=(0.0, 0.0, 0.8),
        feature_dim=feat_dim,
    )
    mapper = Mapper(cfg)

    H, W = 16, 16
    depth = np.full((H, W), 1.0, dtype=np.float32)
    intr = np.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    feats = np.zeros((H, W, feat_dim), dtype=np.float32)
    feats[:, : W // 2, 0] = 1.0
    feats[:, W // 2 :, 1] = 1.0

    obs = CameraObservation(
        depth_image=depth,
        intrinsics=intr,
        pose=Pose.from_list([0, 0, 0, 1, 0, 0, 0]),
        feature_grid=feats,
    )
    mapper.integrate(camera_observation=obs)

    query = np.zeros(feat_dim, dtype=np.float32)
    query[0] = 1.0
    matched = mapper.extract_matching_feature_voxels(feature_vector=query, top_k=64, minimum_score=0.5)
    assert matched.voxels.centers.shape[0] > 0
    assert float(np.min(matched.block_scores)) >= 0.5

    mapper.clear_region([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])
    matched_after = mapper.extract_matching_feature_voxels(feature_vector=query, top_k=64, minimum_score=0.5)
    assert matched_after.voxels.centers.shape[0] == 0
    print(f"[feature_mapping] PASS: matched={matched.voxels.centers.shape[0]} voxels")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert feature_mapping_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
