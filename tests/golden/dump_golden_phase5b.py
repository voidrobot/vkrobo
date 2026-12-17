#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 5-B (PBA3D exact EDT & FilterDepth) golden fixtures from cuRobo v0.9.0."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    from curobo._src.perception.filter_depth import FilterDepth
    from curobo._src.perception.mapper.esdf.edt_parallel_banding import ParallelBandingEDT

    out_dir = Path("/workspace/vkrobo/tests/golden/phase5b_mapper_v090")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    manifest: dict[str, Any] = {"version": "v0.9.0", "tensors": {}}

    # 1. PBA3D exact 3D EDT on non-cubic grid (nx=24, ny=28, nz=20)
    nx, ny, nz = 24, 28, 20
    occ = np.zeros((nx, ny, nz), dtype=np.uint8)
    # Place deterministic occupied sites: box, pillar, isolated points, corner
    occ[5:9, 10:15, 6:10] = 1
    occ[18, 4:24, 14] = 1
    occ[0, 0, 0] = 1
    occ[23, 27, 19] = 1
    occ[12, 20, 3] = 1

    # Encode sites matching site_encoding.cuh:
    # (sx, sy, sz) = (nz, ny, nx); packed = (z << 20) | (y << 10) | x  (wait: x in kernel is z_curobo!)
    # Let's use ParallelBandingEDT directly so site encoding is 100% upstream!
    edt = ParallelBandingEDT(grid_shape=(nx, ny, nz), voxel_size=0.05, device=device)
    # Packed site encoding matching site_encoding.cuh: (z << 20) | (y << 10) | x, empty = -2147483648
    site_index = torch.full((nx, ny, nz), -2147483648, dtype=torch.int32, device=device)
    occ_t = torch.from_numpy(occ).to(device)
    xs, ys, zs = torch.where(occ_t > 0)
    packed_in = ((zs.to(torch.int32) << 20) | (ys.to(torch.int32) << 10) | xs.to(torch.int32))
    site_index[xs, ys, zs] = packed_in
    edt.propagate(site_index)
    out_packed_np = site_index.cpu().numpy().astype(np.int32)

    # Decode packed sites: (z << 20) | (y << 10) | x
    gx, gy, gz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    sz_n = (out_packed_np >> 20) & 0x3FF
    sy_n = (out_packed_np >> 10) & 0x3FF
    sx_n = out_packed_np & 0x3FF
    out_sites_np = (sx_n * (ny * nz) + sy_n * nz + sz_n).astype(np.int32)
    dist_vox = np.sqrt((gx - sx_n) ** 2 + (gy - sy_n) ** 2 + (gz - sz_n) ** 2).astype(np.float32)

    manifest["tensors"]["pba3d_occ"] = save_bin(out_dir, "pba3d_occ", occ.astype(np.uint32))
    manifest["tensors"]["pba3d_nearest_flat"] = save_bin(out_dir, "pba3d_nearest_flat", out_sites_np)
    manifest["tensors"]["pba3d_dist_vox"] = save_bin(out_dir, "pba3d_dist_vox", dist_vox)
    manifest["pba3d_meta"] = {"nx": nx, "ny": ny, "nz": nz}

    # 2. FilterDepth fused (B=2, H=48, W=64) with range outliers, flying pixels, NaNs, noise
    B, H, W = 2, 48, 64
    rng = np.random.default_rng(20260502)
    depth = np.full((B, H, W), 1.5, dtype=np.float32)
    depth[0, 10:35, 15:45] = 0.85
    depth[1, 8:40, 20:55] = 2.40
    depth += rng.normal(0.0, 0.008, size=(B, H, W)).astype(np.float32)
    # Inject outliers, flying pixels, NaNs
    depth[0, 5, 5] = 0.02       # < min
    depth[0, 6, 6] = 12.0       # > max
    depth[0, 7, 7] = np.nan
    depth[0, 20, 30] = 2.8      # flying pixel spike inside 0.85 plane
    depth[1, 25, 35] = 0.5      # flying pixel drop inside 2.40 plane

    fd = FilterDepth(
        image_shape=(H, W),
        depth_minimum_distance=0.1,
        depth_maximum_distance=5.0,
        flying_pixel_threshold=0.5,
        bilateral_kernel_size=5,
        bilateral_sigma_spatial=2.0,
        bilateral_sigma_depth=0.05,
        device="cuda",
        num_batch=B,
    )
    depth_t = torch.from_numpy(depth).to(device)
    filt_t, valid_t = fd(depth_t)

    manifest["tensors"]["fd_depth_in"] = save_bin(out_dir, "fd_depth_in", depth)
    manifest["tensors"]["fd_depth_out"] = save_bin(out_dir, "fd_depth_out", filt_t.cpu().numpy().astype(np.float32))
    manifest["tensors"]["fd_valid_out"] = save_bin(out_dir, "fd_valid_out", valid_t.cpu().numpy().astype(np.uint32))
    manifest["fd_meta"] = {
        "B": B, "H": H, "W": W,
        "depth_min": 0.1, "depth_max": 5.0,
        "flying_pixel_threshold": 0.5,
        "bilateral_kernel_size": 5,
        "bilateral_sigma_spatial": 2.0,
        "bilateral_sigma_depth": 0.05,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Dumped {len(manifest['tensors'])} Phase 5-B golden tensors to {out_dir}")


if __name__ == "__main__":
    main()
