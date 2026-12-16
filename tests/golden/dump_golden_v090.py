#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump immutable binary golden fixtures from upstream cuRobo v0.9.0 (CUDA oracle).

Run inside vkrobo-isaac-ros:jazzy (or host Python env with cuRobo v0.9.0 + CUDA):
  python3 tests/golden/dump_golden_v090.py --output-dir tests/golden/franka_v090
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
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


def save_tensor_bin(out_dir: Path, name: str, arr: np.ndarray) -> dict[str, Any]:
    arr_c = np.ascontiguousarray(arr)
    file_name = f"{name}.bin"
    file_path = out_dir / file_name
    raw = arr_c.tobytes()
    file_path.write_bytes(raw)
    return {
        "file": file_name,
        "dtype": str(arr_c.dtype),
        "shape": list(arr_c.shape),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def git_head_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump upstream cuRobo v0.9.0 golden fixtures")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "golden" / "franka_v090",
        help="Directory to write immutable .bin fixtures and manifest.json",
    )
    parser.add_argument("--robot-cfg", type=str, default="franka.yml", help="Robot YAML config")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[golden] ERROR: CUDA GPU is required to dump upstream cuRobo v0.9.0 oracle.", file=sys.stderr)
        return 1

    from curobo._src.robot.kinematics.kinematics import Kinematics
    from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose
    from curobo._src.util_file import get_robot_configs_path, join_path, load_yaml
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

    device_cfg = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)
    robot_dict = load_yaml(join_path(get_robot_configs_path(), args.robot_cfg))["robot_cfg"]
    kin_cfg = KinematicsCfg.from_robot_yaml_file(args.robot_cfg)
    kin = Kinematics(kin_cfg)

    # Fixed deterministic joint batch [4, dof] within Franka joint limits
    dof = kin.dof
    default_q = kin.default_joint_position.detach().cpu().numpy().astype(np.float32).reshape(-1)[:dof]
    q_batch_np = np.stack(
        [
            default_q,
            default_q + np.array([0.25, -0.15, 0.20, 0.15, -0.25, 0.20, -0.30][:dof], dtype=np.float32),
            default_q + np.array([-0.35, 0.20, -0.25, 0.25, 0.30, -0.20, 0.25][:dof], dtype=np.float32),
            np.array([0.50, -0.60, 0.40, -1.80, -0.40, 1.90, 0.20][:dof], dtype=np.float32),
        ],
        axis=0,
    )
    q_batch = torch.tensor(q_batch_np, device=device_cfg.device, dtype=torch.float32)
    js_batch = JointState.from_position(q_batch, joint_names=kin.joint_names)

    kin_state = kin.compute_kinematics(js_batch)
    tool_pos = kin_state.tool_poses.position.detach().cpu().numpy().astype(np.float32)
    tool_quat = kin_state.tool_poses.quaternion.detach().cpu().numpy().astype(np.float32)
    spheres = kin_state.robot_spheres.detach().cpu().numpy().astype(np.float32)

    # IK baseline using the exact reachable FK poses as goal targets
    ik_cfg = InverseKinematicsCfg.create(
        robot=args.robot_cfg,
        num_seeds=16,
        max_batch_size=len(q_batch_np),
        position_tolerance=0.005,
        orientation_tolerance=0.05,
        random_seed=123,
        device_cfg=device_cfg,
    )
    ik = InverseKinematics(ik_cfg)
    # Tool poses from compute_kinematics have shape [batch, horizon=1, num_tool_frames, 3/4]
    goal_pos = kin_state.tool_poses.position[:, 0, 0, :].contiguous()
    goal_quat = kin_state.tool_poses.quaternion[:, 0, 0, :].contiguous()
    goal_tool_poses = GoalToolPose.from_poses(
        {kin.tool_frames[0]: Pose(position=goal_pos, quaternion=goal_quat)},
        ordered_tool_frames=kin.tool_frames,
    )
    ik_result = ik.solve_pose(goal_tool_poses=goal_tool_poses)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "fk_q_input": save_tensor_bin(args.output_dir, "fk_q_input", q_batch_np),
        "fk_tool_position": save_tensor_bin(args.output_dir, "fk_tool_position", tool_pos),
        "fk_tool_quaternion_wxyz": save_tensor_bin(args.output_dir, "fk_tool_quaternion_wxyz", tool_quat),
        "fk_robot_spheres": save_tensor_bin(args.output_dir, "fk_robot_spheres", spheres),
        "ik_goal_position": save_tensor_bin(
            args.output_dir, "ik_goal_position", goal_pos.detach().cpu().numpy().astype(np.float32)
        ),
        "ik_goal_quaternion_wxyz": save_tensor_bin(
            args.output_dir, "ik_goal_quaternion_wxyz", goal_quat.detach().cpu().numpy().astype(np.float32)
        ),
        "ik_solution_q": save_tensor_bin(
            args.output_dir,
            "ik_solution_q",
            ik_result.js_solution.position.detach().cpu().numpy().astype(np.float32),
        ),
        "ik_success": save_tensor_bin(
            args.output_dir,
            "ik_success",
            ik_result.success.detach().cpu().numpy().astype(np.uint32),
        ),
        "ik_position_error": save_tensor_bin(
            args.output_dir,
            "ik_position_error",
            ik_result.position_error.detach().cpu().numpy().astype(np.float32),
        ),
        "ik_rotation_error": save_tensor_bin(
            args.output_dir,
            "ik_rotation_error",
            ik_result.rotation_error.detach().cpu().numpy().astype(np.float32),
        ),
    }

    manifest = {
        "schema_version": "1.0",
        "upstream_tag": "v0.9.0",
        "git_commit": git_head_commit(),
        "robot_cfg": args.robot_cfg,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "dof": int(dof),
        "joint_names": list(kin.joint_names),
        "tool_frames": list(kin.tool_frames),
        "base_link": str(robot_dict["kinematics"]["base_link"]),
        "tensors": tensors,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    success_count = int(ik_result.success.sum().item())
    print(
        f"[golden] Dumped {len(tensors)} tensors to {args.output_dir} "
        f"(dof={dof}, spheres={spheres.shape}, ik_success={success_count}/{len(q_batch_np)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
