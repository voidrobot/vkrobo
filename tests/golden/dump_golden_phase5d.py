#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 5-D (CRBA forward/backward & RNEA backward) golden fixtures from cuRobo v0.9.0."""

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
    from curobo._src.robot.dynamics.dynamics import Dynamics
    from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
    from curobo._src.robot.kinematics.kinematics import Kinematics
    from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg

    out_dir = Path("/workspace/vkrobo/tests/golden/phase5d_dynamics_v090")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)

    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
    kin = Kinematics(kin_cfg)
    dyn_cfg = DynamicsCfg(kin_cfg.kinematics_config, device_cfg=dev)
    dyn = Dynamics(dyn_cfg)

    B, D = 4, 7
    dyn.setup_batch_size(B)
    rng = np.random.default_rng(20260504)
    q_np = rng.uniform(-0.8, 0.8, size=(B, D)).astype(np.float32)
    qd_np = rng.uniform(-1.0, 1.0, size=(B, D)).astype(np.float32)
    qdd_np = rng.uniform(-1.5, 1.5, size=(B, D)).astype(np.float32)
    grad_tau_np = rng.uniform(-1.0, 1.0, size=(B, D)).astype(np.float32)
    grad_M_np = rng.uniform(-0.5, 0.5, size=(B, D, D)).astype(np.float32)
    grad_M_np = 0.5 * (grad_M_np + np.swapaxes(grad_M_np, -1, -2))

    # 1. RNEA forward + backward
    q_t = torch.from_numpy(q_np).to(dev.device).requires_grad_(True)
    qd_t = torch.from_numpy(qd_np).to(dev.device).requires_grad_(True)
    qdd_t = torch.from_numpy(qdd_np).to(dev.device).requires_grad_(True)
    js = JointState.from_position(q_t, joint_names=kin.joint_names)
    js.velocity = qd_t
    js.acceleration = qdd_t
    tau = dyn.compute_inverse_dynamics(js)
    grad_tau_t = torch.from_numpy(grad_tau_np).to(dev.device)
    (tau * grad_tau_t).sum().backward()

    # 2. CRBA forward + backward
    q_c = torch.from_numpy(q_np).to(dev.device).requires_grad_(True)
    M = dyn.compute_mass_matrix(q_c)
    grad_M_t = torch.from_numpy(grad_M_np).to(dev.device)
    (M * grad_M_t).sum().backward()

    manifest: dict[str, Any] = {"version": "v0.9.0", "B": B, "D": D, "tensors": {}}
    manifest["tensors"]["q"] = save_bin(out_dir, "q", q_np)
    manifest["tensors"]["qd"] = save_bin(out_dir, "qd", qd_np)
    manifest["tensors"]["qdd"] = save_bin(out_dir, "qdd", qdd_np)
    manifest["tensors"]["grad_tau"] = save_bin(out_dir, "grad_tau", grad_tau_np)
    manifest["tensors"]["tau_out"] = save_bin(out_dir, "tau_out", tau.detach().cpu().numpy().astype(np.float32))
    manifest["tensors"]["rnea_grad_q"] = save_bin(out_dir, "rnea_grad_q", q_t.grad.cpu().numpy().astype(np.float32))
    manifest["tensors"]["rnea_grad_qd"] = save_bin(out_dir, "rnea_grad_qd", qd_t.grad.cpu().numpy().astype(np.float32))
    manifest["tensors"]["rnea_grad_qdd"] = save_bin(out_dir, "rnea_grad_qdd", qdd_t.grad.cpu().numpy().astype(np.float32))
    manifest["tensors"]["mass_matrix"] = save_bin(out_dir, "mass_matrix", M.detach().cpu().numpy().astype(np.float32))
    manifest["tensors"]["grad_mass_matrix"] = save_bin(out_dir, "grad_mass_matrix", grad_M_np)
    manifest["tensors"]["crba_grad_q"] = save_bin(out_dir, "crba_grad_q", q_c.grad.cpu().numpy().astype(np.float32))

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Dumped {len(manifest['tensors'])} Phase 5-D golden tensors to {out_dir}")


if __name__ == "__main__":
    main()
