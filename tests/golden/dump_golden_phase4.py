#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 4 golden fixtures (Swept World Collision with/without speed metric,
MPC 4-candidate C-Space 1-step rollout cost/gradient with nonzero start_jerk and
retime_weights=False, and lbfgs_mpc.yml 19-float weight binary) from upstream
cuRobo v0.9.0 (CUDA RTX 5070 Ti).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CUROBO_REF_ROOT = Path(os.environ.get("CUROBO_REF_DIR", str(REPO_ROOT.parents[1] / "reference" / "curobo")))
if CUROBO_REF_ROOT.exists() and str(CUROBO_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_REF_ROOT))
elif str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from curobo._src.cost.wp_cspace_state import forward_cspace_state_warp  # noqa: E402
from curobo._src.curobolib.backends.cuda_core_backend.trajectory import (  # noqa: E402
    launch_bspline_interpolation_backward_kernel,
    launch_bspline_interpolation_forward_kernel,
)
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg  # noqa: E402
from curobo._src.geom.types import Cuboid, SceneCfg  # noqa: E402
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg  # noqa: E402
from curobo._src.types.device_cfg import DeviceCfg  # noqa: E402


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


def load_mpc_weights_from_yaml() -> tuple[list[float], dict[str, Any]]:
    yml_path = CUROBO_REF_ROOT / "curobo/content/configs/task/mpc/lbfgs_mpc.yml"
    raw = yml_path.read_bytes()
    cfg = yaml.safe_load(raw)["rollout"]
    cost = cfg["cost_cfg"]["cspace_cfg"]
    collision = cfg["constraint_cfg"]
    world = collision["scene_collision_cfg"]
    values = (
        cost["weight"]
        + cost["activation_distance"]
        + cost["squared_l2_regularization_weight"]
        + [
            cost["cspace_target_weight"],
            cost["cspace_non_terminal_weight_factor"],
            world["weight"],
            collision["self_collision_cfg"]["weight"],
        ]
    )
    assert len(values) == 19
    return [float(x) for x in values], cfg


def dump_phase4(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    device_cfg = DeviceCfg(device=device)
    wp.init()

    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=device_cfg)
    kin = Kinematics(kin_cfg)
    dof = kin.dof
    jl = kin.get_joint_limits()

    weights_19, rollout_cfg = load_mpc_weights_from_yaml()
    (out_dir / "mpc_cost_weights.f32").write_bytes(struct.pack("<19f", *weights_19))

    tensors: dict[str, Any] = {}
    tensors["mpc_cost_weights"] = save_bin(out_dir, "mpc_cost_weights", np.asarray(weights_19, dtype=np.float32))

    # 1. Build 4-candidate MPC B-spline trajectory with nonzero start_vel/acc/jerk
    B = 4
    num_knots = 16
    degree = 3
    interp_steps = 4
    H = (num_knots + degree + 1) * interp_steps + 1  # 81

    q_start = np.array([0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8], dtype=np.float32)
    q_goal = np.array([0.4, -0.5, 0.3, -1.7, 0.2, 1.4, 0.6], dtype=np.float32)
    v_start = np.array([0.05, 0.08, -0.04, 0.06, 0.03, -0.02, 0.04], dtype=np.float32)
    a_start = np.array([0.1, -0.15, 0.08, 0.12, -0.05, 0.04, -0.06], dtype=np.float32)
    j_start = np.array([0.4, -0.3, 0.2, -0.5, 0.1, 0.25, -0.15], dtype=np.float32)

    # Geometric 4-candidate timing grid starting from initial_dt=0.025 -> max=0.05
    first_dt = 0.025
    max_dt = 0.05
    cand_dts = np.array(
        [first_dt * ((max_dt / first_dt) ** (i / 3.0)) if i < 3 else max_dt for i in range(4)],
        dtype=np.float32,
    )

    # Linearly interpolated seed knots with slight sinusoidal perturbation
    knots_single = np.zeros((num_knots, dof), dtype=np.float32)
    for k in range(num_knots):
        alpha = float(k + 1) / float(num_knots + 1)
        knots_single[k] = (1.0 - alpha) * q_start + alpha * q_goal + 0.03 * np.sin(alpha * np.pi)
    u_knots = np.broadcast_to(knots_single[None, :, :], (B, num_knots, dof)).copy()

    u_t = torch.tensor(u_knots, device=device, dtype=torch.float32)
    sp_t = torch.tensor(q_start[None, :], device=device, dtype=torch.float32)
    sv_t = torch.tensor(v_start[None, :], device=device, dtype=torch.float32)
    sa_t = torch.tensor(a_start[None, :], device=device, dtype=torch.float32)
    sj_t = torch.tensor(j_start[None, :], device=device, dtype=torch.float32)
    gp_t = torch.tensor(q_goal[None, :], device=device, dtype=torch.float32)
    gv_t = torch.zeros((1, dof), device=device, dtype=torch.float32)
    ga_t = torch.zeros((1, dof), device=device, dtype=torch.float32)
    gj_t = torch.zeros((1, dof), device=device, dtype=torch.float32)
    start_idx_t = torch.zeros((B,), device=device, dtype=torch.int32)
    goal_idx_t = torch.zeros((B,), device=device, dtype=torch.int32)
    dt_t = torch.tensor(cand_dts, device=device, dtype=torch.float32)
    implicit_t = torch.ones((B,), device=device, dtype=torch.uint8)

    out_p = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    out_v = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    out_a = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    out_j = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    out_dt = torch.zeros((B,), device=device, dtype=torch.float32)

    launch_bspline_interpolation_forward_kernel(
        out_p, out_v, out_a, out_j, out_dt,
        u_t, sp_t, sv_t, sa_t, sj_t,
        gp_t, gv_t, ga_t, gj_t,
        start_idx_t, goal_idx_t, dt_t, implicit_t,
        B, H, dof, num_knots, degree,
    )
    torch.cuda.synchronize()

    # 2. MPC C-Space State Cost (retime_weights=False, retime_regularization_weights=True)
    bound_w = torch.tensor(weights_19[0:5], device=device, dtype=torch.float32)
    act_d = torch.tensor(weights_19[5:10], device=device, dtype=torch.float32)
    reg_w = torch.tensor(weights_19[10:15], device=device, dtype=torch.float32)
    cspace_target_w = torch.tensor([weights_19[15]], device=device, dtype=torch.float32)
    non_term_w = torch.tensor([weights_19[16]], device=device, dtype=torch.float32)
    target_dof_w = torch.ones((dof,), device=device, dtype=torch.float32)
    effort_t = torch.zeros((B, H, dof), device=device, dtype=torch.float32)

    c_cost = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    g_p = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    g_v = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    g_a = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    g_j = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    g_e = torch.zeros((B, H, dof), device=device, dtype=torch.float32)

    wp.launch(
        kernel=forward_cspace_state_warp,
        dim=B * H * dof,
        inputs=[
            wp.from_torch(out_p.contiguous().view(-1)),
            wp.from_torch(out_v.contiguous().view(-1)),
            wp.from_torch(out_a.contiguous().view(-1)),
            wp.from_torch(out_j.contiguous().view(-1)),
            wp.from_torch(effort_t.contiguous().view(-1)),
            wp.from_torch(dt_t),
            wp.from_torch(gp_t.contiguous().view(-1)),
            wp.from_torch(goal_idx_t.contiguous().view(-1)),
            wp.from_torch(jl.position.contiguous().view(-1)),
            wp.from_torch(jl.velocity.contiguous().view(-1)),
            wp.from_torch(jl.acceleration.contiguous().view(-1)),
            wp.from_torch(jl.jerk.contiguous().view(-1)),
            wp.from_torch(jl.effort.contiguous().view(-1)),
            wp.from_torch(bound_w),
            wp.from_torch(act_d),
            wp.from_torch(reg_w),
            wp.from_torch(cspace_target_w),
            wp.from_torch(non_term_w),
            wp.from_torch(target_dof_w),
            wp.from_torch(c_cost.view(-1)),
            wp.from_torch(g_p.view(-1)),
            wp.from_torch(g_v.view(-1)),
            wp.from_torch(g_a.view(-1)),
            wp.from_torch(g_j.view(-1)),
            wp.from_torch(g_e.view(-1)),
            False,         # compute_effort
            wp.uint8(1),   # write_state_grad
            wp.uint8(0),   # write_effort_grad
            B, H, dof,
            False,         # retime_weights (MPC policy)
            True,          # retime_regularization_weights (MPC policy)
        ],
    )
    wp.synchronize()

    # B-spline backward for MPC c-space cost
    grad_knots = torch.zeros((B, num_knots, dof), device=device, dtype=torch.float32)
    dt_idx_t = torch.arange(B, device=device, dtype=torch.int32)
    launch_bspline_interpolation_backward_kernel(
        grad_knots,
        g_p, g_v, g_a, g_j,
        dt_t, dt_idx_t, implicit_t,
        B, H, dof, num_knots, degree, False,
    )
    torch.cuda.synchronize()

    tensors["mpc_u_knots"] = save_bin(out_dir, "mpc_u_knots", u_knots)
    tensors["mpc_q_start"] = save_bin(out_dir, "mpc_q_start", q_start)
    tensors["mpc_v_start"] = save_bin(out_dir, "mpc_v_start", v_start)
    tensors["mpc_a_start"] = save_bin(out_dir, "mpc_a_start", a_start)
    tensors["mpc_j_start"] = save_bin(out_dir, "mpc_j_start", j_start)
    tensors["mpc_q_goal"] = save_bin(out_dir, "mpc_q_goal", q_goal)
    tensors["mpc_cand_dts"] = save_bin(out_dir, "mpc_cand_dts", cand_dts)
    tensors["mpc_bspline_pos"] = save_bin(out_dir, "mpc_bspline_pos", out_p.cpu().numpy())
    tensors["mpc_bspline_vel"] = save_bin(out_dir, "mpc_bspline_vel", out_v.cpu().numpy())
    tensors["mpc_bspline_acc"] = save_bin(out_dir, "mpc_bspline_acc", out_a.cpu().numpy())
    tensors["mpc_bspline_jerk"] = save_bin(out_dir, "mpc_bspline_jerk", out_j.cpu().numpy())
    tensors["mpc_cspace_cost"] = save_bin(out_dir, "mpc_cspace_cost", c_cost.cpu().numpy())
    tensors["mpc_cspace_grad_knots"] = save_bin(out_dir, "mpc_cspace_grad_knots", grad_knots.cpu().numpy())

    # 3. Swept World Collision (speed_metric=False and speed_metric=True)
    # Run FK on the first 2 candidates [B_sw=2, H=81] -> spheres [2, 81, S, 4]
    B_sw = 2
    from curobo._src.state.state_joint import JointState  # noqa: E402
    q_flat = out_p[:B_sw].reshape(B_sw * H, dof)
    kin_out = kin.compute_kinematics(JointState.from_position(q_flat))
    spheres = kin_out.robot_spheres.reshape(B_sw, H, -1, 4).contiguous()
    num_spheres = spheres.shape[2]

    # Place two cuboids near mid-trajectory spheres so swept collision activates strongly
    mid_s = spheres[0, H // 2, -1, :3].detach().cpu().numpy().astype(np.float32)
    obs_cuboids = [
        Cuboid(
            name="mpc_box_0",
            pose=[float(mid_s[0]), float(mid_s[1]), float(mid_s[2]), 1.0, 0.0, 0.0, 0.0],
            dims=[0.12, 0.12, 0.12],
        ),
        Cuboid(
            name="mpc_box_1",
            pose=[float(mid_s[0] + 0.08), float(mid_s[1] - 0.06), float(mid_s[2] + 0.05), 1.0, 0.0, 0.0, 0.0],
            dims=[0.10, 0.14, 0.08],
        ),
    ]
    scene_cfg = SceneCfg(cuboid=obs_cuboids)
    sc_cfg = SceneCollisionCfg(
        device_cfg=device_cfg,
        scene_model=scene_cfg,
        max_distance=100.0,
    )
    sc = SceneCollision.from_config(sc_cfg)

    weight_sw = torch.tensor([weights_19[17]], device=device, dtype=torch.float32)  # 10000.0
    eta_sw = torch.tensor([0.005], device=device, dtype=torch.float32)
    speed_dt_sw = torch.tensor(cand_dts[:B_sw], device=device, dtype=torch.float32)

    from curobo._src.geom.collision.buffer_collision import CollisionBuffer  # noqa: E402

    for enable_speed, tag in [(False, "nospeed"), (True, "speed")]:
        cbuf = CollisionBuffer(
            distance=torch.zeros((B_sw, H, num_spheres), device=device, dtype=torch.float32),
            gradient=torch.zeros((B_sw, H, num_spheres, 4), device=device, dtype=torch.float32),
        )
        dist_sw = sc.checker.get_swept_sphere_distance(
            scene=sc.data,
            query_sphere=spheres,
            collision_buffer=cbuf,
            weight=weight_sw,
            activation_distance=eta_sw,
            trajectory_dt=speed_dt_sw,
            enable_speed_metric=enable_speed,
            sum_distance=True,
        )
        torch.cuda.synchronize()
        grad_sw = cbuf.gradient
        tensors[f"swept_{tag}_dist"] = save_bin(out_dir, f"swept_{tag}_dist", dist_sw.detach().cpu().numpy().astype(np.float32))
        tensors[f"swept_{tag}_grad"] = save_bin(out_dir, f"swept_{tag}_grad", grad_sw.detach().cpu().numpy().astype(np.float32))

    tensors["swept_spheres"] = save_bin(out_dir, "swept_spheres", spheres.detach().cpu().numpy().astype(np.float32))
    tensors["swept_speed_dt"] = save_bin(out_dir, "swept_speed_dt", cand_dts[:B_sw])

    manifest = {
        "schema": "vkrobo_phase4_golden_v1",
        "robot": "franka.yml",
        "dof": dof,
        "num_knots": num_knots,
        "degree": degree,
        "interp_steps": interp_steps,
        "horizon": H,
        "batch_size": B,
        "swept_batch_size": B_sw,
        "num_spheres": num_spheres,
        "swept_weight": float(weights_19[17]),
        "swept_eta": 0.005,
        "cuboids": [
            {"name": c.name, "pose": c.pose, "dims": c.dims}
            for c in obs_cuboids
        ],
        "tensors": tensors,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[dump_golden_phase4] Saved {len(tensors)} tensors to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "tests/golden/phase4_mpc_franka_v090",
    )
    dump_phase4(parser.parse_args().out)
