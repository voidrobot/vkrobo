#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 1 golden fixtures & vkrobo_artifact_v1 robot data from upstream cuRobo v0.9.0.

Dumps:
  1. robot_artifact/ (vkrobo_artifact_v1: float32/int32/uint32 tensors + robot_data_manifest.json)
  2. FK + Geometric Jacobian (6 x dof) + Robot Spheres for 5 deterministic Franka joint states
  3. Self-Collision (MAX & SUM modes) distances and sphere gradients
  4. Scene Collision (Cuboid, Capsule, Cylinder, Voxel ESDF) distances and sphere gradients
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CUROBO_REF_ROOT = Path(os.environ.get("CUROBO_REF_DIR", "/workspace/curobo_ref"))
if CUROBO_REF_ROOT.exists() and str(CUROBO_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_REF_ROOT))
elif str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def export_vkrobo_artifact_v1(kin, out_dir: Path, robot_cfg_name: str) -> None:
    """Export CUDA-free vkrobo_artifact_v1 tensors (int32/uint32/float32 normalized)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    kp = kin.kinematics_config
    sc = kin.get_self_collision_config()

    tensors = {
        "fixed_transforms": save_bin(
            out_dir,
            "fixed_transforms",
            kp.fixed_transforms.detach().cpu().numpy().astype(np.float32).reshape(kp.num_links, 12),
        ),
        "joint_map_type": save_bin(
            out_dir, "joint_map_type", kp.joint_map_type.detach().cpu().numpy().astype(np.int32)
        ),
        "joint_map": save_bin(
            out_dir, "joint_map", kp.joint_map.detach().cpu().numpy().astype(np.int32)
        ),
        "link_map": save_bin(
            out_dir, "link_map", kp.link_map.detach().cpu().numpy().astype(np.int32)
        ),
        "tool_frame_map": save_bin(
            out_dir, "tool_frame_map", kp.tool_frame_map.detach().cpu().numpy().astype(np.int32)
        ),
        "joint_offset_map": save_bin(
            out_dir,
            "joint_offset_map",
            kp.joint_offset_map.detach().cpu().numpy().astype(np.float32).reshape(kp.num_links, 2),
        ),
        "tool_joint_links_offsets": save_bin(
            out_dir,
            "tool_joint_links_offsets",
            kp.tool_joint_links_offsets.detach().cpu().numpy().astype(np.int32),
        ),
        "tool_joint_links_data": save_bin(
            out_dir,
            "tool_joint_links_data",
            kp.tool_joint_links_data.detach().cpu().numpy().astype(np.int32),
        ),
        "link_sphere_map": save_bin(
            out_dir, "link_sphere_map", kp.link_sphere_idx_map.detach().cpu().numpy().astype(np.int32)
        ),
        "link_spheres": save_bin(
            out_dir,
            "link_spheres",
            kp.link_spheres[0].detach().cpu().numpy().astype(np.float32),
        ),
        "self_collision_pairs": save_bin(
            out_dir,
            "self_collision_pairs",
            sc.collision_pairs.detach().cpu().numpy().astype(np.int32),
        ),
        "self_collision_offsets": save_bin(
            out_dir,
            "self_collision_offsets",
            sc.sphere_padding.detach().cpu().numpy().astype(np.float32),
        ),
        "joint_links_offsets": save_bin(
            out_dir,
            "joint_links_offsets",
            kp.joint_links_offsets.detach().cpu().numpy().astype(np.int32),
        ),
        "joint_links_data": save_bin(
            out_dir,
            "joint_links_data",
            kp.joint_links_data.detach().cpu().numpy().astype(np.int32),
        ),
        "joint_link_influence_words": save_bin(
            out_dir,
            "joint_link_influence_words",
            kp.joint_link_influence_words.detach().cpu().numpy().astype(np.uint32),
        ),
        "joint_position_bounds": save_bin(
            out_dir,
            "joint_position_bounds",
            kin.get_joint_limits().position.detach().cpu().numpy().astype(np.float32).reshape(2, kin.dof),
        ),
        "joint_velocity_bounds": save_bin(
            out_dir,
            "joint_velocity_bounds",
            kin.get_joint_limits().velocity.detach().cpu().numpy().astype(np.float32).reshape(2, kin.dof),
        ),
        "default_joint_position": save_bin(
            out_dir,
            "default_joint_position",
            kin.default_joint_position.detach().cpu().numpy().astype(np.float32).reshape(kin.dof),
        ),
    }

    link_names = list(getattr(kp, "link_names", []))
    if not link_names and hasattr(kp, "link_name_to_idx_map"):
        link_names = [k for k, _ in sorted(kp.link_name_to_idx_map.items(), key=lambda kv: kv[1])]

    manifest = {
        "schema_version": "vkrobo_artifact_v1",
        "robot_name": robot_cfg_name,
        "base_link": str(getattr(kp, "base_link", link_names[0] if link_names else "panda_link0")),
        "num_links": int(kp.num_links),
        "num_dof": int(kin.dof),
        "num_tool_frames": int(len(kin.tool_frames)),
        "num_spheres": int(kp.link_spheres.shape[1]),
        "num_self_collision_pairs": int(sc.collision_pairs.shape[0]),
        "link_names": link_names,
        "joint_names": list(kin.joint_names),
        "tool_frames": list(kin.tool_frames),
        "default_joint_position": [
            float(x) for x in kin.default_joint_position.detach().cpu().numpy().reshape(-1)[: kin.dof]
        ],
        "tensors": tensors,
    }
    (out_dir / "robot_data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump Phase 1 golden fixtures from upstream cuRobo v0.9.0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "golden" / "phase1_franka_v090",
    )
    parser.add_argument("--robot-cfg", type=str, default="franka.yml")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[phase1-golden] ERROR: CUDA GPU required.", file=sys.stderr)
        return 1

    from curobo._src.curobolib.backends.cuda_core_backend.geometry import self_collision_distance
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from curobo._src.geom.types import Capsule, Cuboid, Cylinder, SceneCfg, VoxelGrid
    from curobo._src.robot.kinematics.kinematics import Kinematics
    from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg

    device_cfg = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)
    kin_cfg = KinematicsCfg.from_robot_yaml_file(args.robot_cfg)
    kin = Kinematics(kin_cfg, compute_jacobian=True)
    kp = kin.kinematics_config
    sc = kin.get_self_collision_config()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_vkrobo_artifact_v1(kin, args.output_dir / "robot_artifact", args.robot_cfg)

    # 5 deterministic Franka joint states (including a folded self-colliding configuration)
    dof = kin.dof
    default_q = kin.default_joint_position.detach().cpu().numpy().astype(np.float32).reshape(-1)[:dof]
    q_batch_np = np.stack(
        [
            default_q,
            default_q + np.array([0.25, -0.15, 0.20, 0.15, -0.25, 0.20, -0.30], dtype=np.float32),
            default_q + np.array([-0.35, 0.20, -0.25, 0.25, 0.30, -0.20, 0.25], dtype=np.float32),
            # Folded pose to trigger active self-collision pairs
            np.array([0.0, 1.45, 0.0, -2.95, 0.0, 0.15, 0.8], dtype=np.float32),
            # Extended pose near obstacles
            np.array([0.10, 0.55, 0.05, -1.25, -0.10, 1.80, 0.40], dtype=np.float32),
        ],
        axis=0,
    )
    q_batch = torch.tensor(q_batch_np, device=device_cfg.device, dtype=torch.float32)

    # 1. FK + Geometric Jacobian + Robot Spheres via upstream CUDA op
    B = q_batch.shape[0]
    js_batch = JointState.from_position(q_batch, joint_names=kin.joint_names)
    kin_state = kin.compute_kinematics(js_batch)
    tool_pos = kin_state.tool_poses.position[:, 0, :, :].detach().cpu().numpy().astype(np.float32)
    tool_quat = kin_state.tool_poses.quaternion[:, 0, :, :].detach().cpu().numpy().astype(np.float32)
    spheres = kin_state.robot_spheres[:, 0, :, :].detach().cpu().numpy().astype(np.float32)

    # Geometric Jacobian from Kinematics(compute_jacobian=True): [B, H=1, T, 6, dof]
    jac_np = kin_state.tool_jacobians[:, 0, :, :, :].detach().cpu().numpy().astype(np.float32)

    # 1b. Kinematics Backward (VJP: grad_spheres + grad_tool_pos + grad_tool_quat -> grad_q)
    rng = np.random.default_rng(42)
    bwd_grad_spheres_np = rng.normal(0.0, 0.5, size=(B, 1, spheres.shape[1], 4)).astype(np.float32)
    bwd_grad_spheres_np[..., 3] = 0.0
    bwd_grad_pos_np = rng.normal(0.0, 1.0, size=(B, 1, len(kin.tool_frames), 3)).astype(np.float32)
    bwd_grad_quat_np = rng.normal(0.0, 1.0, size=(B, 1, len(kin.tool_frames), 4)).astype(np.float32)

    q_bwd = torch.tensor(q_batch_np, device=device_cfg.device, dtype=torch.float32, requires_grad=True)
    kin_bwd_state = kin.compute_kinematics(JointState.from_position(q_bwd, joint_names=kin.joint_names))
    loss_bwd = (
        (kin_bwd_state.robot_spheres * torch.tensor(bwd_grad_spheres_np, device=device_cfg.device)).sum()
        + (kin_bwd_state.tool_poses.position * torch.tensor(bwd_grad_pos_np, device=device_cfg.device)).sum()
        + (kin_bwd_state.tool_poses.quaternion * torch.tensor(bwd_grad_quat_np, device=device_cfg.device)).sum()
    )
    loss_bwd.backward()
    bwd_grad_q_np = q_bwd.grad.detach().cpu().numpy().astype(np.float32)

    # 2. Self-Collision (MAX=0, SUM=1, PER_SPHERE_MAX=2)
    spheres_bh = kin_state.robot_spheres.contiguous()  # [B, 1, S, 4]
    S = spheres_bh.shape[2]
    num_pairs = int(sc.collision_pairs.shape[0])
    sc_weight = torch.tensor([10.0], device=device_cfg.device, dtype=torch.float32)

    def run_self_collision(sum_collisions: bool, per_sphere_max: bool = False):
        out_dist = torch.zeros((B, 1), device=device_cfg.device, dtype=torch.float32)
        out_grad = torch.zeros_like(spheres_bh)
        pair_dist = torch.zeros((B, 1, num_pairs), device=device_cfg.device, dtype=torch.float32)
        sparse_idx = torch.zeros((B, 1, S), device=device_cfg.device, dtype=torch.uint8)
        self_collision_distance(
            out_distance=out_dist,
            out_vec=out_grad,
            pair_distance=pair_dist,
            sparse_index=sparse_idx,
            robot_spheres=spheres_bh,
            sphere_padding=sc.sphere_padding,
            weight=sc_weight,
            pair_locations=sc.collision_pairs,
            max_threads_per_block=int(getattr(sc, "max_threads_per_block", 256)),
            batch_size=B,
            horizon=1,
            nspheres=S,
            num_collision_pairs=num_pairs,
            store_pair_distance=False,
            compute_grad=True,
            sum_collisions=sum_collisions,
            per_sphere_max_collisions=per_sphere_max,
        )
        return (
            out_dist[:, 0].detach().cpu().numpy().astype(np.float32),
            out_grad[:, 0, :, :].detach().cpu().numpy().astype(np.float32),
        )

    sc_dist_max, sc_grad_max = run_self_collision(sum_collisions=False, per_sphere_max=False)
    sc_dist_sum, sc_grad_sum = run_self_collision(sum_collisions=True, per_sphere_max=False)
    sc_dist_psm, sc_grad_psm = run_self_collision(sum_collisions=False, per_sphere_max=True)

    # 3. Scene Collision (Cuboid, Capsule, Cylinder, Voxel ESDF)
    # Build deterministic obstacles placed right inside the Franka workspace to exercise both
    # outside-activation (quadratic), deep-penetration (linear), and inside-obstacle branches.
    eta = 0.05
    scene_weight = 5.0

    cuboid_defs = [
        {
            "name": "cuboid_table",
            "pose": [0.35, 0.05, 0.45, 0.9238795, 0.0, 0.0, 0.3826834],  # 45 deg Z rot (wxyz)
            "dims": [0.36, 0.40, 0.24],
        },
        {
            "name": "cuboid_pillar",
            "pose": [0.15, -0.05, 0.65, 1.0, 0.0, 0.0, 0.0],
            "dims": [0.18, 0.18, 0.30],
        },
    ]
    capsule_defs = [
        {
            "name": "capsule_bar",
            "base": [0.0, -0.15, 0.0],
            "tip": [0.0, 0.15, 0.0],
            "radius": 0.09,
            "pose": [0.22, 0.0, 0.58, 0.9659258, 0.0, 0.2588190, 0.0],  # 30 deg Y rot
        },
    ]
    cylinder_defs = [
        {
            "name": "cylinder_post",
            "radius": 0.10,
            "height": 0.40,
            "pose": [0.28, 0.08, 0.50, 0.9659258, 0.2588190, 0.0, 0.0],  # 30 deg X rot
        },
    ]

    # Deterministic 8x8x8 Voxel ESDF grid (voxel_size=0.12m, total 0.96m cube centered at (0.20, 0.0, 0.55))
    vx_dims = [8, 8, 8]
    voxel_size = 0.12
    vx_pose = [0.20, 0.0, 0.55, 1.0, 0.0, 0.0, 0.0]
    # Analytic ESDF of a sphere of radius 0.22m at grid local center (0, 0, 0)
    grid_vals = np.zeros(vx_dims, dtype=np.float32)
    for ix in range(vx_dims[0]):
        lx = (ix - 0.5 * vx_dims[0] + 0.5) * voxel_size
        for iy in range(vx_dims[1]):
            ly = (iy - 0.5 * vx_dims[1] + 0.5) * voxel_size
            for iz in range(vx_dims[2]):
                lz = (iz - 0.5 * vx_dims[2] + 0.5) * voxel_size
                grid_vals[ix, iy, iz] = float(np.sqrt(lx * lx + ly * ly + lz * lz) - 0.22)
    # Round-trip through float16 to match cuRobo's internal float16 VoxelDataWarp storage
    grid_f16_as_f32 = grid_vals.astype(np.float16).astype(np.float32)

    def eval_scene(scene_cfg: SceneCfg):
        checker_cfg = SceneCollisionCfg(
            device_cfg=device_cfg,
            scene_model=scene_cfg,
            max_distance=100.0,
        )
        checker = SceneCollision.from_config(checker_cfg)
        coll_buf = CollisionBuffer(
            distance=torch.zeros((B, 1, S), device=device_cfg.device, dtype=torch.float32),
            gradient=torch.zeros((B, 1, S, 4), device=device_cfg.device, dtype=torch.float32),
            device_cfg=device_cfg,
        )
        q_spheres = spheres_bh.clone().detach().requires_grad_(True)
        dist = checker.get_sphere_distance_raw(
            q_spheres,
            coll_buf,
            weight=torch.tensor([scene_weight], device=device_cfg.device, dtype=torch.float32),
            activation_distance=torch.tensor([eta], device=device_cfg.device, dtype=torch.float32),
            return_loss=False,
            sum_distance=False,
        )
        dist.sum().backward()
        return (
            dist[:, 0, :].detach().cpu().numpy().astype(np.float32),
            q_spheres.grad[:, 0, :, :].detach().cpu().numpy().astype(np.float32),
        )

    cuboid_dist, cuboid_grad = eval_scene(
        SceneCfg(cuboid=[Cuboid(**c) for c in cuboid_defs])
    )
    capsule_dist, capsule_grad = eval_scene(
        SceneCfg(capsule=[Capsule(**c) for c in capsule_defs])
    )
    cylinder_dist, cylinder_grad = eval_scene(
        SceneCfg(cylinder=[Cylinder(**c) for c in cylinder_defs])
    )
    voxel_dist, voxel_grad = eval_scene(
        SceneCfg(
            voxel=[
                VoxelGrid(
                    name="esdf_grid",
                    pose=vx_pose,
                    dims=[vx_dims[0] * voxel_size, vx_dims[1] * voxel_size, vx_dims[2] * voxel_size],
                    voxel_size=voxel_size,
                    feature_tensor=torch.tensor(
                        grid_f16_as_f32.reshape(-1), device=device_cfg.device, dtype=torch.float16
                    ),
                )
            ]
        )
    )

    tensors = {
        "q_input": save_bin(args.output_dir, "q_input", q_batch_np),
        "fk_tool_position": save_bin(args.output_dir, "fk_tool_position", tool_pos),
        "fk_tool_quaternion_wxyz": save_bin(args.output_dir, "fk_tool_quaternion_wxyz", tool_quat),
        "fk_jacobian": save_bin(args.output_dir, "fk_jacobian", jac_np),
        "fk_robot_spheres": save_bin(args.output_dir, "fk_robot_spheres", spheres),
        "bwd_grad_spheres_in": save_bin(args.output_dir, "bwd_grad_spheres_in", bwd_grad_spheres_np[:, 0, :, :]),
        "bwd_grad_tool_pos_in": save_bin(args.output_dir, "bwd_grad_tool_pos_in", bwd_grad_pos_np[:, 0, :, :]),
        "bwd_grad_tool_quat_in": save_bin(args.output_dir, "bwd_grad_tool_quat_in", bwd_grad_quat_np[:, 0, :, :]),
        "bwd_grad_q_out": save_bin(args.output_dir, "bwd_grad_q_out", bwd_grad_q_np),
        "self_coll_dist_max": save_bin(args.output_dir, "self_coll_dist_max", sc_dist_max),
        "self_coll_grad_max": save_bin(args.output_dir, "self_coll_grad_max", sc_grad_max),
        "self_coll_dist_sum": save_bin(args.output_dir, "self_coll_dist_sum", sc_dist_sum),
        "self_coll_grad_sum": save_bin(args.output_dir, "self_coll_grad_sum", sc_grad_sum),
        "self_coll_dist_psm": save_bin(args.output_dir, "self_coll_dist_psm", sc_dist_psm),
        "self_coll_grad_psm": save_bin(args.output_dir, "self_coll_grad_psm", sc_grad_psm),
        "scene_cuboid_dist": save_bin(args.output_dir, "scene_cuboid_dist", cuboid_dist),
        "scene_cuboid_grad": save_bin(args.output_dir, "scene_cuboid_grad", cuboid_grad),
        "scene_capsule_dist": save_bin(args.output_dir, "scene_capsule_dist", capsule_dist),
        "scene_capsule_grad": save_bin(args.output_dir, "scene_capsule_grad", capsule_grad),
        "scene_cylinder_dist": save_bin(args.output_dir, "scene_cylinder_dist", cylinder_dist),
        "scene_cylinder_grad": save_bin(args.output_dir, "scene_cylinder_grad", cylinder_grad),
        "scene_voxel_dist": save_bin(args.output_dir, "scene_voxel_dist", voxel_dist),
        "scene_voxel_grad": save_bin(args.output_dir, "scene_voxel_grad", voxel_grad),
        "scene_voxel_esdf_input": save_bin(args.output_dir, "scene_voxel_esdf_input", grid_f16_as_f32),
    }

    manifest = {
        "schema_version": "phase1_golden_v1",
        "upstream_tag": "v0.9.0",
        "robot_cfg": args.robot_cfg,
        "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": int(B),
        "self_collision_weight": 10.0,
        "scene_weight": scene_weight,
        "scene_activation_distance": eta,
        "scene_max_esdf_distance": 100.0,
        "scene_obstacles": {
            "cuboids": cuboid_defs,
            "capsules": capsule_defs,
            "cylinders": cylinder_defs,
            "voxel": {
                "name": "esdf_grid",
                "pose": vx_pose,
                "grid_dims": vx_dims,
                "voxel_size": voxel_size,
            },
        },
        "tensors": tensors,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[phase1-golden] Dumped {len(tensors)} tensors to {args.output_dir}\n"
        f"  jac_shape={jac_np.shape}, sc_max={sc_dist_max.tolist()}, sc_sum={sc_dist_sum.tolist()}\n"
        f"  cuboid_sum={float(cuboid_dist.sum()):.4f}, capsule_sum={float(capsule_dist.sum()):.4f}, "
        f"cylinder_sum={float(cylinder_dist.sum()):.4f}, voxel_sum={float(voxel_dist.sum()):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
