#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 2 golden fixtures (Pose Cost, Bound Cost, Line Search, L-BFGS, Multi-seed IK)
from upstream cuRobo v0.9.0 (CUDA RTX 5070 Ti).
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
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
CUROBO_REF_ROOT = Path(os.environ.get("CUROBO_REF_DIR", "/workspace/curobo_ref"))
if CUROBO_REF_ROOT.exists() and str(CUROBO_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_REF_ROOT))
elif str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cpp_runtime.robot.kernels.ik import create_seed_ik_kernels  # noqa: E402
from curobo._src.curobolib.backends.cuda_core_backend.optimization import (  # noqa: E402
    launch_lbfgs_step,
    launch_line_search,
)
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg  # noqa: E402
from curobo._src.state.state_joint import JointState  # noqa: E402
from curobo._src.types.device_cfg import DeviceCfg  # noqa: E402
from curobo._src.util.sampling.sequencer_halton import HaltonSequencer  # noqa: E402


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


def dump_pose_cost_golden(
    kin: Kinematics, out_dir: Path, tensors: dict[str, Any]
) -> dict[str, Any]:
    """Dump single-goal and goalset=3 Pose Cost + Jacobian VJP using cuRobo's seed_ik_error kernel."""
    device = torch.device("cuda:0")
    dof = kin.dof
    num_links = len(kin.tool_frames)
    assert dof == 7 and num_links == 1

    # 5 deterministic joint configs (re-use clean range within Franka limits)
    q_np = np.array(
        [
            [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            [0.35, -0.50, 0.25, -2.10, -0.20, 1.80, 0.40],
            [-0.45, -0.95, -0.30, -1.85, 0.35, 1.35, -0.50],
            [0.80, 0.20, -0.60, -2.40, 0.50, 2.20, 1.10],
            [-1.10, 0.45, 0.70, -1.50, -0.80, 2.50, -0.90],
        ],
        dtype=np.float32,
    )
    q_t = torch.tensor(q_np, device=device, dtype=torch.float32)

    # Goal poses derived from perturbed configs so errors are realistic & non-trivial
    q_goal_np = np.array(
        [
            [0.15, -0.65, 0.10, -2.20, 0.10, 1.65, 0.60],
            [0.05, -0.70, -0.15, -2.30, 0.05, 1.50, 0.80],
            [-0.20, -0.80, 0.15, -2.00, -0.15, 1.70, 0.20],
            [0.50, -0.30, -0.20, -2.10, 0.20, 1.90, 0.70],
            [-0.60, -0.10, 0.30, -1.90, -0.30, 2.00, -0.20],
        ],
        dtype=np.float32,
    )
    q_goal_t = torch.tensor(q_goal_np, device=device, dtype=torch.float32)

    # Compute FK for current and goal configs (clone because Kinematics reuses internal buffers!)
    kin_cur = kin.compute_kinematics(JointState.from_position(q_t, joint_names=kin.joint_names))
    cur_pos = kin_cur.tool_poses.position[:, 0, :, :].clone().contiguous()  # [5, 1, 3]
    cur_quat = kin_cur.tool_poses.quaternion[:, 0, :, :].clone().contiguous()  # [5, 1, 4] wxyz
    raw_jac = kin_cur.tool_jacobians[:, 0, :, :, :].clone().contiguous().reshape(5, 6 * num_links, dof)

    kin_goal0 = kin.compute_kinematics(
        JointState.from_position(q_goal_t, joint_names=kin.joint_names)
    )
    goal0_pos = kin_goal0.tool_poses.position[:, 0, :, :].clone().contiguous()  # [5, 1, 3]
    goal0_quat = kin_goal0.tool_poses.quaternion[:, 0, :, :].clone().contiguous()  # [5, 1, 4] wxyz

    # Build goalset of size 3: [goal0, goal1(far), goal2(closer for odd indices)]
    q_goal1_t = q_goal_t + torch.tensor([0.6, 0.3, -0.4, 0.2, -0.3, 0.2, 0.5], device=device)
    q_goal2_t = 0.5 * (q_t + q_goal_t)
    kin_goal1 = kin.compute_kinematics(
        JointState.from_position(q_goal1_t, joint_names=kin.joint_names)
    )
    goal1_pos = kin_goal1.tool_poses.position[:, 0, :, :].clone().contiguous()
    goal1_quat = kin_goal1.tool_poses.quaternion[:, 0, :, :].clone().contiguous()

    kin_goal2 = kin.compute_kinematics(
        JointState.from_position(q_goal2_t, joint_names=kin.joint_names)
    )
    goal2_pos = kin_goal2.tool_poses.position[:, 0, :, :].clone().contiguous()
    goal2_quat = kin_goal2.tool_poses.quaternion[:, 0, :, :].clone().contiguous()

    gs_pos = torch.stack([goal0_pos, goal1_pos, goal2_pos], dim=2).contiguous()  # [5, 1, 3, 3]
    gs_quat = torch.stack([goal0_quat, goal1_quat, goal2_quat], dim=2).contiguous()  # [5, 1, 3, 4]
    # For batch 0 and 2, make goalset[0] closer than goalset[2]
    gs_pos[0, 0, 2] = gs_pos[0, 0, 1] + 0.25
    gs_pos[2, 0, 2] = gs_pos[2, 0, 1] - 0.25

    kernels = create_seed_ik_kernels(dof=dof, num_links=num_links, num_line_search=3)
    error_kernel = kernels["error"]

    bounds = kin.get_joint_limits().position.reshape(2, dof)  # [2, dof]
    action_min = bounds[0].contiguous()
    action_max = bounds[1].contiguous()
    pos_weight = 10000.0
    ori_weight = 500.0
    orientation_tracking = torch.tensor([1], device=device, dtype=torch.int32)

    def run_pose_error(g_pos: torch.Tensor, g_quat: torch.Tensor, n_gs: int):
        B = q_t.shape[0]
        sel_gs = torch.zeros((B * num_links,), device=device, dtype=torch.int32)
        scaled_jac = torch.zeros((B, 6 * num_links + dof, dof), device=device, dtype=torch.float32)
        jt_err = torch.zeros((B, dof), device=device, dtype=torch.float32)
        err_norm = torch.zeros((B,), device=device, dtype=torch.float32)
        pos_err = torch.zeros((B,), device=device, dtype=torch.float32)
        ori_err = torch.zeros((B,), device=device, dtype=torch.float32)

        wp.launch(
            error_kernel,
            dim=(B, 128),
            inputs=[
                wp.from_torch(cur_pos.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(cur_quat.reshape(-1, 4), dtype=wp.vec4),
                wp.from_torch(g_pos.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(g_quat.reshape(-1, 4), dtype=wp.vec4),
                wp.from_torch(sel_gs, dtype=wp.int32),
                wp.from_torch(raw_jac, dtype=wp.float32),
                wp.from_torch(q_t, dtype=wp.float32),
                wp.from_torch(action_min, dtype=wp.float32),
                wp.from_torch(action_max, dtype=wp.float32),
                wp.from_torch(scaled_jac, dtype=wp.float32),
                wp.from_torch(jt_err, dtype=wp.float32),
                wp.from_torch(err_norm, dtype=wp.float32),
                wp.from_torch(pos_err, dtype=wp.float32),
                wp.from_torch(ori_err, dtype=wp.float32),
                1,  # num_seeds = 1 (goal_idx == problem_idx)
                n_gs,
                pos_weight,
                ori_weight,
                0.0,  # joint_limit_weight
                wp.uint8(0),  # include_joint_limits = false
                wp.from_torch(orientation_tracking, dtype=wp.int32),
            ],
            block_dim=128,
        )
        wp.synchronize()
        return err_norm, pos_err, ori_err, jt_err, sel_gs

    c1, pe1, oe1, g1, _ = run_pose_error(goal0_pos.unsqueeze(2), goal0_quat.unsqueeze(2), 1)
    c3, pe3, oe3, g3, idx3 = run_pose_error(gs_pos, gs_quat, 3)

    tensors["pose_q"] = save_bin(out_dir, "pose_q", q_np)
    tensors["pose_goal_pos"] = save_bin(out_dir, "pose_goal_pos", goal0_pos.cpu().numpy())
    tensors["pose_goal_quat_wxyz"] = save_bin(
        out_dir, "pose_goal_quat_wxyz", goal0_quat.cpu().numpy()
    )
    tensors["pose_cost"] = save_bin(out_dir, "pose_cost", c1.cpu().numpy())
    tensors["pose_pos_err"] = save_bin(out_dir, "pose_pos_err", pe1.cpu().numpy())
    tensors["pose_ori_err"] = save_bin(out_dir, "pose_ori_err", oe1.cpu().numpy())
    tensors["pose_grad_q"] = save_bin(out_dir, "pose_grad_q", g1.cpu().numpy())

    tensors["pose_gs_pos"] = save_bin(out_dir, "pose_gs_pos", gs_pos.cpu().numpy())
    tensors["pose_gs_quat_wxyz"] = save_bin(out_dir, "pose_gs_quat_wxyz", gs_quat.cpu().numpy())
    tensors["pose_gs_cost"] = save_bin(out_dir, "pose_gs_cost", c3.cpu().numpy())
    tensors["pose_gs_pos_err"] = save_bin(out_dir, "pose_gs_pos_err", pe3.cpu().numpy())
    tensors["pose_gs_ori_err"] = save_bin(out_dir, "pose_gs_ori_err", oe3.cpu().numpy())
    tensors["pose_gs_idx"] = save_bin(out_dir, "pose_gs_idx", idx3.cpu().numpy())
    tensors["pose_gs_grad_q"] = save_bin(out_dir, "pose_gs_grad_q", g3.cpu().numpy())

    return {"pos_weight": pos_weight, "ori_weight": ori_weight, "num_goalset": 3}


def dump_bound_cost_golden(
    kin: Kinematics, out_dir: Path, tensors: dict[str, Any]
) -> dict[str, Any]:
    """Dump Bound + Retract CSpace Cost using cuRobo's exact PositionCSpaceCost Warp kernel."""
    from curobo._src.cost.wp_cspace_position import _make_forward_cspace_position_kernel

    kernel = _make_forward_cspace_position_kernel(False)
    device = torch.device("cuda:0")
    jl = kin.get_joint_limits()
    bounds = jl.position.detach().cpu().numpy().astype(np.float32).reshape(2, 7)  # [2, 7]
    lower = bounds[0]
    upper = bounds[1]
    retract = kin.default_joint_position.detach().cpu().numpy().astype(np.float32).reshape(-1)[:7]

    # 5 configs: in-bounds, near lower shrink zone, below lower, near upper shrink zone, above upper
    q_np = np.stack(
        [
            retract,
            lower + 0.005 * (upper - lower),
            lower - 0.15,
            upper - 0.005 * (upper - lower),
            upper + 0.20,
        ],
        axis=0,
    ).astype(np.float32)

    B, H, D = 5, 1, 7
    bound_w = 5000.0
    eta = 0.01
    retract_w = 10.0

    def eval_bound(cspace_target_w: float):
        pos_t = torch.tensor(q_np.reshape(B, H, D), device=device, dtype=torch.float32)
        effort_t = torch.zeros_like(pos_t)
        out_cost = torch.zeros((B, H, D), device=device, dtype=torch.float32)
        out_gp = torch.zeros((B, H, D), device=device, dtype=torch.float32)
        out_gtau = torch.zeros((B, H, D), device=device, dtype=torch.float32)

        pos_bounds_flat = torch.tensor(bounds.reshape(-1), device=device, dtype=torch.float32)
        vel_bounds_flat = jl.velocity.reshape(-1).to(device=device, dtype=torch.float32)
        tau_bounds_flat = jl.effort.reshape(-1).to(device=device, dtype=torch.float32)

        act_dist = torch.tensor([eta, 0.0], device=device, dtype=torch.float32)
        weight = torch.tensor([bound_w, 0.0], device=device, dtype=torch.float32)
        retract_t = torch.tensor(retract.reshape(1, D), device=device, dtype=torch.float32)
        target_w_t = torch.tensor([cspace_target_w], device=device, dtype=torch.float32)
        target_dof_w_t = torch.ones((D,), device=device, dtype=torch.float32)
        idx_t = torch.zeros((B,), device=device, dtype=torch.int32)
        dt_t = torch.zeros((B,), device=device, dtype=torch.float32)
        reg_w = torch.zeros((2,), device=device, dtype=torch.float32)
        cur_pos = torch.zeros((1, D), device=device, dtype=torch.float32)
        cur_vel = torch.zeros((1, D), device=device, dtype=torch.float32)

        wp.launch(
            kernel,
            dim=B * H * D,
            inputs=[
                wp.from_torch(pos_t.reshape(-1), dtype=wp.float32),
                wp.from_torch(effort_t.reshape(-1), dtype=wp.float32),
                wp.from_torch(retract_t.reshape(-1), dtype=wp.float32),
                wp.from_torch(idx_t, dtype=wp.int32),
                wp.from_torch(pos_bounds_flat, dtype=wp.float32),
                wp.from_torch(tau_bounds_flat, dtype=wp.float32),
                wp.from_torch(weight, dtype=wp.float32),
                wp.from_torch(act_dist, dtype=wp.float32),
                wp.from_torch(target_w_t, dtype=wp.float32),
                wp.from_torch(target_dof_w_t, dtype=wp.float32),
                wp.from_torch(reg_w, dtype=wp.float32),
                wp.from_torch(cur_pos.reshape(-1), dtype=wp.float32),
                wp.from_torch(cur_vel.reshape(-1), dtype=wp.float32),
                wp.from_torch(idx_t, dtype=wp.int32),
                wp.from_torch(vel_bounds_flat, dtype=wp.float32),
                wp.from_torch(dt_t, dtype=wp.float32),
                wp.from_torch(out_cost.reshape(-1), dtype=wp.float32),
                wp.from_torch(out_gp.reshape(-1), dtype=wp.float32),
                wp.from_torch(out_gtau.reshape(-1), dtype=wp.float32),
                wp.uint8(1),  # write_state_grad
                wp.uint8(0),  # write_effort_grad
                B,
                H,
                D,
            ],
        )
        wp.synchronize()
        return out_cost.sum(dim=(1, 2)).cpu().numpy(), out_gp.reshape(B, D).cpu().numpy()

    c_pure, g_pure = eval_bound(0.0)
    c_ret, g_ret = eval_bound(retract_w)

    tensors["bound_q"] = save_bin(out_dir, "bound_q", q_np)
    tensors["bound_cost"] = save_bin(out_dir, "bound_cost", c_pure)
    tensors["bound_grad_q"] = save_bin(out_dir, "bound_grad_q", g_pure)
    tensors["bound_retract_cost"] = save_bin(out_dir, "bound_retract_cost", c_ret)
    tensors["bound_retract_grad_q"] = save_bin(out_dir, "bound_retract_grad_q", g_ret)

    return {"bound_weight": bound_w, "activation_distance": eta, "retract_weight": retract_w}


def dump_line_search_golden(out_dir: Path, tensors: dict[str, Any]) -> dict[str, Any]:
    """Dump 1-step Line Search outputs from upstream CUDA launch_line_search."""
    device = torch.device("cuda:0")
    B, K, D = 4, 3, 7
    scales_np = np.array([0.1, 0.5, 1.0], dtype=np.float32)
    c1, c2 = 1e-5, 0.9

    rng = np.random.default_rng(2026)
    exp_action_np = rng.uniform(-1.0, 1.0, size=(B, D)).astype(np.float32)
    exp_grad_np = rng.uniform(-2.0, 2.0, size=(B, D)).astype(np.float32)
    # Descent direction d = -0.5 * exp_grad so g0^T d < 0
    step_dir_np = (-0.5 * exp_grad_np).astype(np.float32)
    exp_cost_np = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    best_cost_np = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    best_action_np = exp_action_np.copy()

    search_action_np = np.zeros((B, K, D), dtype=np.float32)
    for b in range(B):
        for k in range(K):
            search_action_np[b, k] = exp_action_np[b] + scales_np[k] * step_dir_np[b]

    # Craft costs & gradients to exercise all branches:
    # b=0: k=2 satisfies Strong Wolfe (cost drops, |g^T d| small)
    # b=1: k=1 satisfies Weak Wolfe, k=2 satisfies Armijo only (g^T d too negative)
    # b=2: k=0 satisfies Armijo only, none satisfy Wolfe
    # b=3: NONE satisfy Armijo (cost increases for all k) -> fallback / backtrack
    search_cost_np = np.array(
        [
            [9.5, 8.0, 6.0],
            [9.5, 8.5, 7.5],
            [9.2, 12.0, 15.0],
            [11.0, 12.5, 14.0],
        ],
        dtype=np.float32,
    )
    search_grad_np = np.zeros((B, K, D), dtype=np.float32)
    # b=0: small gradient at k=2 -> strong wolfe
    search_grad_np[0, 0] = 0.8 * exp_grad_np[0]
    search_grad_np[0, 1] = 0.5 * exp_grad_np[0]
    search_grad_np[0, 2] = 0.2 * exp_grad_np[0]
    # b=1: k=1 has g^T d = 0.5 * g0^T d (>= 0.9 * g0^T d since g0^T d < 0 -> Wolfe!),
    #      k=2 has g^T d = 1.5 * g0^T d (< 0.9 * g0^T d -> Armijo only!)
    search_grad_np[1, 0] = 0.8 * exp_grad_np[1]
    search_grad_np[1, 1] = 0.5 * exp_grad_np[1]
    search_grad_np[1, 2] = 1.5 * exp_grad_np[1]
    # b=2: k=0 has g^T d = 1.5 * g0^T d -> Armijo only, no Wolfe
    search_grad_np[2, 0] = 1.5 * exp_grad_np[2]
    search_grad_np[2, 1] = 1.5 * exp_grad_np[2]
    search_grad_np[2, 2] = 1.5 * exp_grad_np[2]
    # b=3: all fail Armijo
    search_grad_np[3, 0] = 1.2 * exp_grad_np[3]
    search_grad_np[3, 1] = 1.3 * exp_grad_np[3]
    search_grad_np[3, 2] = 1.4 * exp_grad_np[3]

    tensors["ls_scales"] = save_bin(out_dir, "ls_scales", scales_np)
    tensors["ls_exp_cost_in"] = save_bin(out_dir, "ls_exp_cost_in", exp_cost_np)
    tensors["ls_exp_action_in"] = save_bin(out_dir, "ls_exp_action_in", exp_action_np)
    tensors["ls_exp_grad_in"] = save_bin(out_dir, "ls_exp_grad_in", exp_grad_np)
    tensors["ls_step_dir_in"] = save_bin(out_dir, "ls_step_dir_in", step_dir_np)
    tensors["ls_search_cost_in"] = save_bin(out_dir, "ls_search_cost_in", search_cost_np)
    tensors["ls_search_action_in"] = save_bin(out_dir, "ls_search_action_in", search_action_np)
    tensors["ls_search_grad_in"] = save_bin(out_dir, "ls_search_grad_in", search_grad_np)

    for tag, strong_wolfe, approx_wolfe, backtracking in [
        ("approx", False, True, False),
        ("strong", True, False, False),
        ("backtrack", False, True, True),
    ]:
        best_cost = torch.tensor(best_cost_np, device=device)
        best_action = torch.tensor(best_action_np, device=device)
        best_iter = torch.ones((B,), device=device, dtype=torch.int32)
        cur_iter = torch.ones((B,), device=device, dtype=torch.int32)
        converged = torch.zeros((B,), device=device, dtype=torch.uint8)
        exp_cost = torch.tensor(exp_cost_np, device=device)
        exp_action = torch.tensor(exp_action_np, device=device)
        exp_grad = torch.tensor(exp_grad_np, device=device)
        exp_idx = torch.zeros((B, K), device=device, dtype=torch.int32)
        sel_cost = torch.zeros((B,), device=device, dtype=torch.float32)
        sel_action = torch.zeros((B, D), device=device, dtype=torch.float32)
        sel_grad = torch.zeros((B, D), device=device, dtype=torch.float32)
        sel_idx = torch.zeros((B, K), device=device, dtype=torch.int32)
        s_cost = torch.tensor(search_cost_np, device=device)
        s_action = torch.tensor(search_action_np, device=device)
        s_grad = torch.tensor(search_grad_np, device=device)
        s_dir = torch.tensor(step_dir_np, device=device)
        s_mag = torch.tensor(scales_np, device=device)
        ls_idx = torch.zeros((B,), device=device, dtype=torch.int32)
        ls_status = torch.zeros((B,), device=device, dtype=torch.int32)
        curv_valid = torch.zeros((B,), device=device, dtype=torch.bool)
        beta = torch.ones((B,), device=device, dtype=torch.float32)

        launch_line_search(
            best_cost,
            best_action,
            best_iter,
            cur_iter,
            converged,
            10,
            0.0,
            0.0,
            exp_cost,
            exp_action,
            exp_grad,
            exp_idx,
            sel_cost,
            sel_action,
            sel_grad,
            sel_idx,
            s_cost,
            s_action,
            s_grad,
            s_dir,
            s_mag,
            ls_idx,
            ls_status,
            curv_valid,
            c1,
            c2,
            strong_wolfe,
            approx_wolfe,
            K,
            D,
            B,
            backtracking,
            beta,
        )
        torch.cuda.synchronize()

        tensors[f"ls_{tag}_exp_cost"] = save_bin(out_dir, f"ls_{tag}_exp_cost", exp_cost.cpu().numpy())
        tensors[f"ls_{tag}_exp_action"] = save_bin(out_dir, f"ls_{tag}_exp_action", exp_action.cpu().numpy())
        tensors[f"ls_{tag}_sel_cost"] = save_bin(out_dir, f"ls_{tag}_sel_cost", sel_cost.cpu().numpy())
        tensors[f"ls_{tag}_best_cost"] = save_bin(out_dir, f"ls_{tag}_best_cost", best_cost.cpu().numpy())
        tensors[f"ls_{tag}_best_action"] = save_bin(out_dir, f"ls_{tag}_best_action", best_action.cpu().numpy())
        tensors[f"ls_{tag}_index"] = save_bin(out_dir, f"ls_{tag}_index", ls_idx.cpu().numpy())
        tensors[f"ls_{tag}_status"] = save_bin(out_dir, f"ls_{tag}_status", ls_status.cpu().numpy())
        tensors[f"ls_{tag}_curv_valid"] = save_bin(
            out_dir, f"ls_{tag}_curv_valid", curv_valid.to(torch.uint32).cpu().numpy()
        )
        tensors[f"ls_{tag}_beta"] = save_bin(out_dir, f"ls_{tag}_beta", beta.cpu().numpy())

    return {"batch": B, "n_linesearch": K, "opt_dim": D, "c1": c1, "c2": c2}


def dump_lbfgs_golden(out_dir: Path, tensors: dict[str, Any]) -> dict[str, Any]:
    """Dump 2 consecutive L-BFGS steps from upstream CUDA launch_lbfgs_step."""
    device = torch.device("cuda:0")
    B, M, D, K = 4, 8, 7, 3
    eps = 0.01
    scales_np = np.array([0.1, 0.5, 1.0], dtype=np.float32)
    step_max_np = np.array([2.0, 1.5, 2.0, 1.5, 2.0, 1.5, 2.0], dtype=np.float32)

    rng = np.random.default_rng(777)
    x0_np = rng.uniform(-1.0, 1.0, size=(B, D)).astype(np.float32)
    g0_np = rng.uniform(-3.0, 3.0, size=(B, D)).astype(np.float32)
    # Step 1: q1 = x0 - 0.1 * g0, g1 = 0.6 * g0 + small noise (so y^T s > 0!)
    q1_np = (x0_np - 0.1 * g0_np).astype(np.float32)
    g1_np = (0.6 * g0_np + rng.uniform(-0.1, 0.1, size=(B, D))).astype(np.float32)
    # Step 2: q2 = q1 - 0.08 * g1, g2 = 0.5 * g1 + small noise
    q2_np = (q1_np - 0.08 * g1_np).astype(np.float32)
    g2_np = (0.5 * g1_np + rng.uniform(-0.05, 0.05, size=(B, D))).astype(np.float32)

    curv1_np = np.array([1, 1, 0, 1], dtype=np.uint32)  # b=2 disallows curvature update
    status1_np = np.array([1, 1, 0, 1], dtype=np.int32)
    curv2_np = np.array([1, 1, 1, 1], dtype=np.uint32)
    status2_np = np.array([1, 1, 1, 5], dtype=np.int32)  # b=3 is STATUS_BACKTRACK(5)
    beta1_np = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    beta2_np = np.array([1.0, 1.0, 1.0, 0.1], dtype=np.float32)

    step_vec = torch.zeros((B, D), device=device, dtype=torch.float32)
    candidates = torch.zeros((B, K, D), device=device, dtype=torch.float32)
    candidate_scales = torch.tensor(scales_np, device=device)
    rho_buf = torch.zeros((M, B), device=device, dtype=torch.float32)
    y_buf = torch.zeros((M, B, D), device=device, dtype=torch.float32)
    s_buf = torch.zeros((M, B, D), device=device, dtype=torch.float32)
    x0 = torch.tensor(x0_np, device=device)
    g0 = torch.tensor(g0_np, device=device)
    head = torch.zeros((B,), device=device, dtype=torch.int32)
    count = torch.zeros((B,), device=device, dtype=torch.int32)
    step_max = torch.tensor(step_max_np, device=device)

    # Step 1
    launch_lbfgs_step(
        step_vec,
        candidates,
        candidate_scales,
        torch.tensor(beta1_np, device=device),
        rho_buf,
        y_buf,
        s_buf,
        torch.tensor(q1_np, device=device),
        torch.tensor(g1_np, device=device),
        x0,
        g0,
        head,
        count,
        eps,
        B,
        M,
        D,
        True,  # stable_mode
        False,  # use_shared_buffers
        True,  # use_geometric_scaling
        step_max,
        True,  # scale_step
        torch.tensor(curv1_np.astype(bool), device=device),
        torch.tensor(status1_np, device=device),
    )
    torch.cuda.synchronize()
    s1_dir = step_vec.cpu().numpy().copy()
    s1_cand = candidates.cpu().numpy().copy()
    s1_head = head.cpu().numpy().copy()
    s1_count = count.cpu().numpy().copy()

    # Step 2
    launch_lbfgs_step(
        step_vec,
        candidates,
        candidate_scales,
        torch.tensor(beta2_np, device=device),
        rho_buf,
        y_buf,
        s_buf,
        torch.tensor(q2_np, device=device),
        torch.tensor(g2_np, device=device),
        x0,
        g0,
        head,
        count,
        eps,
        B,
        M,
        D,
        True,
        False,
        True,
        step_max,
        True,
        torch.tensor(curv2_np.astype(bool), device=device),
        torch.tensor(status2_np, device=device),
    )
    torch.cuda.synchronize()

    tensors["lbfgs_step_max"] = save_bin(out_dir, "lbfgs_step_max", step_max_np)
    tensors["lbfgs_x0"] = save_bin(out_dir, "lbfgs_x0", x0_np)
    tensors["lbfgs_g0"] = save_bin(out_dir, "lbfgs_g0", g0_np)
    tensors["lbfgs_q1"] = save_bin(out_dir, "lbfgs_q1", q1_np)
    tensors["lbfgs_g1"] = save_bin(out_dir, "lbfgs_g1", g1_np)
    tensors["lbfgs_q2"] = save_bin(out_dir, "lbfgs_q2", q2_np)
    tensors["lbfgs_g2"] = save_bin(out_dir, "lbfgs_g2", g2_np)
    tensors["lbfgs_s1_dir"] = save_bin(out_dir, "lbfgs_s1_dir", s1_dir)
    tensors["lbfgs_s1_cand"] = save_bin(out_dir, "lbfgs_s1_cand", s1_cand)
    tensors["lbfgs_s1_head"] = save_bin(out_dir, "lbfgs_s1_head", s1_head)
    tensors["lbfgs_s1_count"] = save_bin(out_dir, "lbfgs_s1_count", s1_count)
    tensors["lbfgs_s2_dir"] = save_bin(out_dir, "lbfgs_s2_dir", step_vec.cpu().numpy())
    tensors["lbfgs_s2_cand"] = save_bin(out_dir, "lbfgs_s2_cand", candidates.cpu().numpy())
    tensors["lbfgs_s2_head"] = save_bin(out_dir, "lbfgs_s2_head", head.cpu().numpy())
    tensors["lbfgs_s2_count"] = save_bin(out_dir, "lbfgs_s2_count", count.cpu().numpy())

    return {"batch": B, "history_m": M, "v_dim": D, "n_linesearch": K, "epsilon": eps}


def dump_ik_e2e_golden(kin: Kinematics, out_dir: Path, tensors: dict[str, Any]) -> dict[str, Any]:
    """Dump deterministic Multi-seed IK goals, Halton seeds, and obstacle setup for Franka."""
    device = torch.device("cuda:0")
    kp = kin.kinematics_config
    dof = kin.dof
    bounds = kin.get_joint_limits().position.detach().cpu().numpy().astype(np.float32).reshape(2, dof)  # [2, 7]
    lower = bounds[0]
    upper = bounds[1]
    retract = kin.default_joint_position.detach().cpu().numpy().astype(np.float32).reshape(-1)[:dof]

    # 4 reachable target configurations -> FK gives guaranteed-reachable target poses
    q_targets_np = np.array(
        [
            [0.25, -0.55, 0.15, -2.10, -0.10, 1.65, 0.65],
            [-0.40, -0.35, 0.30, -1.90, 0.25, 1.75, 0.20],
            [0.65, -0.25, -0.35, -2.25, 0.40, 2.05, 1.05],
            [-0.75, 0.15, 0.45, -1.70, -0.50, 2.15, -0.45],
        ],
        dtype=np.float32,
    )
    kin_out = kin.compute_kinematics(
        JointState.from_position(torch.tensor(q_targets_np, device=device), joint_names=kin.joint_names)
    )
    goal_pos = kin_out.tool_poses.position[:, 0, :, :].detach().cpu().numpy().astype(np.float32)  # [4, 1, 3]
    goal_quat = kin_out.tool_poses.quaternion[:, 0, :, :].detach().cpu().numpy().astype(np.float32)  # [4, 1, 4] wxyz

    # Deterministic Halton template seeds [32, 7] mapped to [lower, upper]
    num_seeds = 32
    halton = HaltonSequencer(dof, seed=451).random(num_seeds).astype(np.float32)
    template_seeds = lower[None, :] + halton * (upper - lower)[None, :]
    template_seeds[num_seeds - 1] = retract  # matches cuRobo default_position at seed_idx == num_seeds-1
    ik_seeds = np.broadcast_to(template_seeds[None, :, :], (4, num_seeds, dof)).copy()

    tensors["ik_seeds"] = save_bin(out_dir, "ik_seeds", ik_seeds)
    tensors["ik_goal_pos"] = save_bin(out_dir, "ik_goal_pos", goal_pos)
    tensors["ik_goal_quat_wxyz"] = save_bin(out_dir, "ik_goal_quat_wxyz", goal_quat)

    return {
        "batch_size": 4,
        "num_seeds": num_seeds,
        "dof": dof,
        "cuboid_obstacle": {
            "center": [0.35, 0.35, 0.40],
            "dims": [0.16, 0.16, 0.30],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "golden" / "phase2_ik_franka_v090",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    wp.init()
    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml")
    kin = Kinematics(kin_cfg, compute_jacobian=True)

    tensors: dict[str, Any] = {}
    meta: dict[str, Any] = {
        "schema": "vkrobo_phase2_golden_v1",
        "curobo_version": "0.9.0",
        "robot_cfg": "franka.yml",
        "cuda_device": torch.cuda.get_device_name(0),
        "pose": dump_pose_cost_golden(kin, out_dir, tensors),
        "bound": dump_bound_cost_golden(kin, out_dir, tensors),
        "line_search": dump_line_search_golden(out_dir, tensors),
        "lbfgs": dump_lbfgs_golden(out_dir, tensors),
        "ik_e2e": dump_ik_e2e_golden(kin, out_dir, tensors),
        "tensors": tensors,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Dumped {len(tensors)} Phase 2 golden tensors to {out_dir}")


if __name__ == "__main__":
    main()
