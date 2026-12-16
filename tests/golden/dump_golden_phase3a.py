#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Dump Phase 3-A golden fixtures (B-Spline fwd/bwd/time_scaled_dt, C-Space State Cost,
RNEA Forward Dynamics, TrajectorySeedFitter, TrajectoryTimeOpt, 1-step TrajOpt gradient)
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
CUROBO_REF_ROOT = Path(os.environ.get("CUROBO_REF_DIR", str(REPO_ROOT.parents[1] / "reference" / "curobo")))
if CUROBO_REF_ROOT.exists() and str(CUROBO_REF_ROOT) not in sys.path:
    sys.path.insert(0, str(CUROBO_REF_ROOT))
elif str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from curobo._src.cost.wp_cspace_state import forward_cspace_state_warp  # noqa: E402
from curobo._src.curobolib.backends.cuda_core_backend.trajectory import (  # noqa: E402
    launch_bspline_interpolation_backward_kernel,
    launch_bspline_interpolation_forward_kernel,
    launch_bspline_time_scaled_dt_kernel,
)
from curobo._src.robot.dynamics.dynamics import Dynamics  # noqa: E402
from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg  # noqa: E402
from curobo._src.robot.kinematics.kinematics import Kinematics  # noqa: E402
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg  # noqa: E402
from curobo._src.solver.solver_timeopt import TrajectoryTimeOpt, TrajectoryTimeOptCfg  # noqa: E402
from curobo._src.state.state_joint import JointState  # noqa: E402
from curobo._src.trajectory.trajectory_seed_fitter import (  # noqa: E402
    BSplineTimeOptimalSeedFitter,
    BSplineTimeOptimalSeedFitterCfg,
)
from curobo._src.types.control_space import ControlSpace  # noqa: E402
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


def dump_dynamics_and_rnea(
    kin_cfg: KinematicsCfg,
    kin: Kinematics,
    out_dir: Path,
    tensors: dict[str, Any],
) -> tuple[Dynamics, dict[str, Any]]:
    device = torch.device("cuda:0")
    dyn_cfg = DynamicsCfg(kin_cfg.kinematics_config, device_cfg=DeviceCfg(device=device))
    dyn = Dynamics(dyn_cfg)
    dof = kin.dof

    # Extract joint limits (pos, vel, acc, jerk, effort)
    jl = kin.get_joint_limits()
    pos_b = jl.position.detach().cpu().numpy().astype(np.float32)
    vel_b = jl.velocity.detach().cpu().numpy().astype(np.float32)
    acc_b = jl.acceleration.detach().cpu().numpy().astype(np.float32)
    jerk_b = jl.jerk.detach().cpu().numpy().astype(np.float32)
    eff_b = jl.effort.detach().cpu().numpy().astype(np.float32)

    tensors["joint_position_bounds"] = save_bin(out_dir, "joint_position_bounds", pos_b)
    tensors["joint_velocity_bounds"] = save_bin(out_dir, "joint_velocity_bounds", vel_b)
    tensors["joint_acceleration_bounds"] = save_bin(out_dir, "joint_acceleration_bounds", acc_b)
    tensors["joint_jerk_bounds"] = save_bin(out_dir, "joint_jerk_bounds", jerk_b)
    tensors["joint_effort_bounds"] = save_bin(out_dir, "joint_effort_bounds", eff_b)

    # Extract full-tree link inertial parameters from kinematics_config (for CPU/Vulkan RNEA)
    kmodel = kin_cfg.kinematics_config
    link_masses_com = kmodel.link_masses_com.detach().cpu().numpy().astype(np.float32)
    link_inertias = kmodel.link_inertias.detach().cpu().numpy().astype(np.float32)
    gravity = np.asarray(dyn_cfg.gravity, dtype=np.float32)
    tensors["link_masses_com"] = save_bin(out_dir, "link_masses_com", link_masses_com)
    tensors["link_inertias"] = save_bin(out_dir, "link_inertias", link_inertias)
    tensors["gravity"] = save_bin(out_dir, "gravity", gravity)

    # RNEA forward golden batch (B=8)
    rng = np.random.default_rng(20260301)
    B = 8
    q_np = np.zeros((B, dof), dtype=np.float32)
    qd_np = np.zeros((B, dof), dtype=np.float32)
    qdd_np = np.zeros((B, dof), dtype=np.float32)
    q_np[0] = kin.default_joint_position.detach().cpu().numpy().astype(np.float32)
    for b in range(1, B):
        u = rng.uniform(0.15, 0.85, size=dof).astype(np.float32)
        q_np[b] = pos_b[0] + u * (pos_b[1] - pos_b[0])
        if b >= 2:
            qd_np[b] = rng.uniform(-0.8, 0.8, size=dof).astype(np.float32)
        if b >= 4:
            qdd_np[b] = rng.uniform(-2.0, 2.0, size=dof).astype(np.float32)

    js = JointState(
        position=torch.as_tensor(q_np, device=device),
        velocity=torch.as_tensor(qd_np, device=device),
        acceleration=torch.as_tensor(qdd_np, device=device),
        joint_names=kin.joint_names,
    )
    dyn.setup_batch_size(B)
    tau = dyn.compute_inverse_dynamics(js).clone()
    torch.cuda.synchronize()
    tau_np = tau.detach().cpu().numpy().astype(np.float32)

    tensors["rnea_q_in"] = save_bin(out_dir, "rnea_q_in", q_np)
    tensors["rnea_qd_in"] = save_bin(out_dir, "rnea_qd_in", qd_np)
    tensors["rnea_qdd_in"] = save_bin(out_dir, "rnea_qdd_in", qdd_np)
    tensors["rnea_tau_out"] = save_bin(out_dir, "rnea_tau_out", tau_np)
    return dyn, {
        "rnea_batch": B,
        "num_links": int(link_masses_com.shape[0]),
        "gravity_shape": list(gravity.shape),
    }


def dump_bspline_golden(
    kin: Kinematics, out_dir: Path, tensors: dict[str, Any]
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    dof = kin.dof
    B = 4
    K = 16
    degree = 3
    interp_steps = 4
    total_knots = K + degree + 1
    horizon = total_knots * interp_steps
    padded_horizon = horizon + 1

    jl = kin.get_joint_limits()
    pos_b = jl.position.detach().cpu().numpy().astype(np.float32)
    vel_max = np.minimum(-jl.velocity[0].cpu().numpy(), jl.velocity[1].cpu().numpy()).astype(np.float32)
    acc_max = np.minimum(-jl.acceleration[0].cpu().numpy(), jl.acceleration[1].cpu().numpy()).astype(np.float32)
    jerk_max = np.minimum(-jl.jerk[0].cpu().numpy(), jl.jerk[1].cpu().numpy()).astype(np.float32)

    rng = np.random.default_rng(20260302)
    start_pos = np.zeros((B, dof), dtype=np.float32)
    goal_pos = np.zeros((B, dof), dtype=np.float32)
    start_vel = np.zeros((B, dof), dtype=np.float32)
    start_acc = np.zeros((B, dof), dtype=np.float32)
    start_jerk = np.zeros((B, dof), dtype=np.float32)
    goal_vel = np.zeros((B, dof), dtype=np.float32)
    goal_acc = np.zeros((B, dof), dtype=np.float32)
    goal_jerk = np.zeros((B, dof), dtype=np.float32)
    u_pos = np.zeros((B, K, dof), dtype=np.float32)

    for b in range(B):
        s0 = pos_b[0] + rng.uniform(0.2, 0.8, size=dof).astype(np.float32) * (pos_b[1] - pos_b[0])
        g0 = pos_b[0] + rng.uniform(0.2, 0.8, size=dof).astype(np.float32) * (pos_b[1] - pos_b[0])
        start_pos[b] = s0
        goal_pos[b] = g0
        for k in range(K):
            t = k / float(K - 1)
            u_pos[b, k] = s0 + t * (g0 - s0) + 0.15 * np.sin(np.pi * t) * rng.uniform(-1.0, 1.0, size=dof)
    # Seed 0 & 2 have non-zero moving start derivatives
    start_vel[0] = rng.uniform(-0.4, 0.4, size=dof).astype(np.float32)
    start_acc[0] = rng.uniform(-0.8, 0.8, size=dof).astype(np.float32)
    start_jerk[0] = rng.uniform(-1.0, 1.0, size=dof).astype(np.float32)
    start_vel[2] = rng.uniform(-0.3, 0.3, size=dof).astype(np.float32)

    traj_dt = np.array([0.08, 0.12, 0.10, 0.15], dtype=np.float32)
    use_implicit = np.array([1, 1, 0, 0], dtype=np.uint8)
    start_idx = np.arange(B, dtype=np.int32)
    goal_idx = np.arange(B, dtype=np.int32)

    out_pos = torch.zeros((B, padded_horizon, dof), device=device, dtype=torch.float32)
    out_vel = torch.zeros_like(out_pos)
    out_acc = torch.zeros_like(out_pos)
    out_jerk = torch.zeros_like(out_pos)
    out_dt = torch.zeros((B,), device=device, dtype=torch.float32)

    launch_bspline_interpolation_forward_kernel(
        out_pos, out_vel, out_acc, out_jerk, out_dt,
        torch.as_tensor(u_pos, device=device),
        torch.as_tensor(start_pos, device=device),
        torch.as_tensor(start_vel, device=device),
        torch.as_tensor(start_acc, device=device),
        torch.as_tensor(start_jerk, device=device),
        torch.as_tensor(goal_pos, device=device),
        torch.as_tensor(goal_vel, device=device),
        torch.as_tensor(goal_acc, device=device),
        torch.as_tensor(goal_jerk, device=device),
        torch.as_tensor(start_idx, device=device),
        torch.as_tensor(goal_idx, device=device),
        torch.as_tensor(traj_dt, device=device),
        torch.as_tensor(use_implicit, device=device),
        B, padded_horizon, dof, K, degree,
    )

    # Backward golden
    grad_p = rng.standard_normal((B, padded_horizon, dof)).astype(np.float32) * 0.5
    grad_v = rng.standard_normal((B, padded_horizon, dof)).astype(np.float32) * 0.2
    grad_a = rng.standard_normal((B, padded_horizon, dof)).astype(np.float32) * 0.1
    grad_j = rng.standard_normal((B, padded_horizon, dof)).astype(np.float32) * 0.05
    out_grad_u = torch.zeros((B, K, dof), device=device, dtype=torch.float32)

    launch_bspline_interpolation_backward_kernel(
        out_grad_u,
        torch.as_tensor(grad_p, device=device),
        torch.as_tensor(grad_v, device=device),
        torch.as_tensor(grad_a, device=device),
        torch.as_tensor(grad_j, device=device),
        torch.as_tensor(traj_dt, device=device),
        torch.as_tensor(goal_idx, device=device),
        torch.as_tensor(use_implicit, device=device),
        B, padded_horizon, dof, K, degree, False,
    )

    # Time-scaled dt golden
    out_dt_steps = torch.zeros((B, padded_horizon), device=device, dtype=torch.float32)
    epsilon = 1e-3
    min_dt = 0.005
    max_dt = 1.0
    launch_bspline_time_scaled_dt_kernel(
        out_dt_steps,
        torch.as_tensor(u_pos, device=device),
        torch.as_tensor(start_pos, device=device),
        torch.as_tensor(start_vel, device=device),
        torch.as_tensor(start_acc, device=device),
        torch.as_tensor(start_jerk, device=device),
        torch.as_tensor(goal_pos, device=device),
        torch.as_tensor(goal_vel, device=device),
        torch.as_tensor(goal_acc, device=device),
        torch.as_tensor(goal_jerk, device=device),
        torch.as_tensor(start_idx, device=device),
        torch.as_tensor(goal_idx, device=device),
        torch.as_tensor(traj_dt, device=device),
        torch.as_tensor(use_implicit, device=device),
        torch.as_tensor(vel_max, device=device),
        torch.as_tensor(acc_max, device=device),
        torch.as_tensor(jerk_max, device=device),
        epsilon, min_dt, max_dt,
        B, padded_horizon, dof, K, degree,
    )
    torch.cuda.synchronize()

    tensors["bspline_u_in"] = save_bin(out_dir, "bspline_u_in", u_pos)
    tensors["bspline_start_pos"] = save_bin(out_dir, "bspline_start_pos", start_pos)
    tensors["bspline_start_vel"] = save_bin(out_dir, "bspline_start_vel", start_vel)
    tensors["bspline_start_acc"] = save_bin(out_dir, "bspline_start_acc", start_acc)
    tensors["bspline_start_jerk"] = save_bin(out_dir, "bspline_start_jerk", start_jerk)
    tensors["bspline_goal_pos"] = save_bin(out_dir, "bspline_goal_pos", goal_pos)
    tensors["bspline_traj_dt"] = save_bin(out_dir, "bspline_traj_dt", traj_dt)
    tensors["bspline_use_implicit"] = save_bin(out_dir, "bspline_use_implicit", use_implicit.astype(np.uint32))
    tensors["bspline_fwd_pos"] = save_bin(out_dir, "bspline_fwd_pos", out_pos.cpu().numpy())
    tensors["bspline_fwd_vel"] = save_bin(out_dir, "bspline_fwd_vel", out_vel.cpu().numpy())
    tensors["bspline_fwd_acc"] = save_bin(out_dir, "bspline_fwd_acc", out_acc.cpu().numpy())
    tensors["bspline_fwd_jerk"] = save_bin(out_dir, "bspline_fwd_jerk", out_jerk.cpu().numpy())
    tensors["bspline_bwd_grad_p_in"] = save_bin(out_dir, "bspline_bwd_grad_p_in", grad_p)
    tensors["bspline_bwd_grad_v_in"] = save_bin(out_dir, "bspline_bwd_grad_v_in", grad_v)
    tensors["bspline_bwd_grad_a_in"] = save_bin(out_dir, "bspline_bwd_grad_a_in", grad_a)
    tensors["bspline_bwd_grad_j_in"] = save_bin(out_dir, "bspline_bwd_grad_j_in", grad_j)
    tensors["bspline_bwd_grad_u_out"] = save_bin(out_dir, "bspline_bwd_grad_u_out", out_grad_u.cpu().numpy())
    tensors["bspline_time_scaled_dt_out"] = save_bin(out_dir, "bspline_time_scaled_dt_out", out_dt_steps.cpu().numpy())

    return {
        "batch": B,
        "num_knots": K,
        "degree": degree,
        "interpolation_steps": interp_steps,
        "padded_horizon": padded_horizon,
        "dt_epsilon": epsilon,
        "min_dt": min_dt,
        "max_dt": max_dt,
    }


def dump_cspace_state_cost_golden(
    kin: Kinematics, out_dir: Path, tensors: dict[str, Any]
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    dof = kin.dof
    B = 4
    H = 81
    jl = kin.get_joint_limits()

    rng = np.random.default_rng(20260303)
    pos = rng.uniform(-3.2, 3.2, size=(B, H, dof)).astype(np.float32)
    vel = rng.uniform(-3.0, 3.0, size=(B, H, dof)).astype(np.float32)
    acc = rng.uniform(-18.0, 18.0, size=(B, H, dof)).astype(np.float32)
    jerk = rng.uniform(-900.0, 900.0, size=(B, H, dof)).astype(np.float32)
    effort = rng.uniform(-100.0, 100.0, size=(B, H, dof)).astype(np.float32)
    target_q = rng.uniform(-1.5, 1.5, size=(B, dof)).astype(np.float32)
    target_idx = np.arange(B, dtype=np.int32)
    state_dt = np.array([0.08, 0.12, 0.10, 0.15], dtype=np.float32)

    weights = np.array([100.0, 20.0, 10.0, 5.0, 15.0], dtype=np.float32)
    reg_weights = np.array([0.1, 0.05, 0.01, 0.002, 0.005], dtype=np.float32)
    act_dist = np.array([0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    cspace_target_w = np.array([2.5], dtype=np.float32)
    cspace_non_term = np.array([0.1], dtype=np.float32)
    cspace_dof_w = np.linspace(0.5, 1.5, dof, dtype=np.float32)

    out_cost = torch.zeros((B, H, dof), device=device, dtype=torch.float32)
    out_gp = torch.zeros_like(out_cost)
    out_gv = torch.zeros_like(out_cost)
    out_ga = torch.zeros_like(out_cost)
    out_gj = torch.zeros_like(out_cost)
    out_gtau = torch.zeros_like(out_cost)

    wp.launch(
        kernel=forward_cspace_state_warp,
        dim=B * H * dof,
        inputs=[
            wp.from_torch(torch.as_tensor(pos, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(vel, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(acc, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(jerk, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(effort, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(state_dt, device=device)),
            wp.from_torch(torch.as_tensor(target_q, device=device).view(-1)),
            wp.from_torch(torch.as_tensor(target_idx, device=device).view(-1)),
            wp.from_torch(jl.position.contiguous().view(-1)),
            wp.from_torch(jl.velocity.contiguous().view(-1)),
            wp.from_torch(jl.acceleration.contiguous().view(-1)),
            wp.from_torch(jl.jerk.contiguous().view(-1)),
            wp.from_torch(jl.effort.contiguous().view(-1)),
            wp.from_torch(torch.as_tensor(weights, device=device)),
            wp.from_torch(torch.as_tensor(act_dist, device=device)),
            wp.from_torch(torch.as_tensor(reg_weights, device=device)),
            wp.from_torch(torch.as_tensor(cspace_target_w, device=device)),
            wp.from_torch(torch.as_tensor(cspace_non_term, device=device)),
            wp.from_torch(torch.as_tensor(cspace_dof_w, device=device)),
            wp.from_torch(out_cost.view(-1)),
            wp.from_torch(out_gp.view(-1)),
            wp.from_torch(out_gv.view(-1)),
            wp.from_torch(out_ga.view(-1)),
            wp.from_torch(out_gj.view(-1)),
            wp.from_torch(out_gtau.view(-1)),
            True,  # compute_effort
            wp.uint8(1),  # write_state_grad
            wp.uint8(1),  # write_effort_grad
            B, H, dof,
            True,  # retime_weights
            True,  # retime_regularization_weights
        ],
    )
    wp.synchronize()

    tensors["cspace_pos_in"] = save_bin(out_dir, "cspace_pos_in", pos)
    tensors["cspace_vel_in"] = save_bin(out_dir, "cspace_vel_in", vel)
    tensors["cspace_acc_in"] = save_bin(out_dir, "cspace_acc_in", acc)
    tensors["cspace_jerk_in"] = save_bin(out_dir, "cspace_jerk_in", jerk)
    tensors["cspace_effort_in"] = save_bin(out_dir, "cspace_effort_in", effort)
    tensors["cspace_target_q_in"] = save_bin(out_dir, "cspace_target_q_in", target_q)
    tensors["cspace_state_dt_in"] = save_bin(out_dir, "cspace_state_dt_in", state_dt)
    tensors["cspace_dof_weight_in"] = save_bin(out_dir, "cspace_dof_weight_in", cspace_dof_w)
    tensors["cspace_cost_out"] = save_bin(out_dir, "cspace_cost_out", out_cost.cpu().numpy())
    tensors["cspace_grad_p_out"] = save_bin(out_dir, "cspace_grad_p_out", out_gp.cpu().numpy())
    tensors["cspace_grad_v_out"] = save_bin(out_dir, "cspace_grad_v_out", out_gv.cpu().numpy())
    tensors["cspace_grad_a_out"] = save_bin(out_dir, "cspace_grad_a_out", out_ga.cpu().numpy())
    tensors["cspace_grad_j_out"] = save_bin(out_dir, "cspace_grad_j_out", out_gj.cpu().numpy())
    tensors["cspace_grad_tau_out"] = save_bin(out_dir, "cspace_grad_tau_out", out_gtau.cpu().numpy())

    return {
        "batch": B,
        "horizon": H,
        "weights": weights.tolist(),
        "reg_weights": reg_weights.tolist(),
        "activation_distance": act_dist.tolist(),
        "cspace_target_weight": float(cspace_target_w[0]),
        "cspace_non_terminal_factor": float(cspace_non_term[0]),
    }


def dump_seed_fitter_golden(
    kin: Kinematics, out_dir: Path, tensors: dict[str, Any]
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    dof = kin.dof
    B = 4
    K = 16
    degree = 3
    interp_steps = 4
    T = (K + degree + 1) * interp_steps + 1

    jl = kin.get_joint_limits()
    pos_b = jl.position.detach().cpu().numpy().astype(np.float32)
    vel_max = torch.minimum(-jl.velocity[0], jl.velocity[1]).contiguous()
    acc_max = torch.minimum(-jl.acceleration[0], jl.acceleration[1]).contiguous()
    jerk_max = torch.minimum(-jl.jerk[0], jl.jerk[1]).contiguous()

    cfg = BSplineTimeOptimalSeedFitterCfg(
        n_knots=K,
        interpolation_steps=interp_steps,
        control_space=ControlSpace.BSPLINE_3,
        rollout_horizon=T,
        num_lanes=B,
        dof=dof,
        device_cfg=DeviceCfg(device=device),
        use_cuda_graph=False,
    )
    fitter = BSplineTimeOptimalSeedFitter(cfg, vel_max, acc_max, jerk_max)

    rng = np.random.default_rng(20260304)
    start_pos = np.zeros((B, dof), dtype=np.float32)
    goal_pos = np.zeros((B, dof), dtype=np.float32)
    start_vel = np.zeros((B, dof), dtype=np.float32)
    start_acc = np.zeros((B, dof), dtype=np.float32)
    start_jerk = np.zeros((B, dof), dtype=np.float32)
    target_path = np.zeros((B, T, dof), dtype=np.float32)

    for b in range(B):
        s0 = pos_b[0] + rng.uniform(0.2, 0.8, size=dof).astype(np.float32) * (pos_b[1] - pos_b[0])
        g0 = pos_b[0] + rng.uniform(0.2, 0.8, size=dof).astype(np.float32) * (pos_b[1] - pos_b[0])
        start_pos[b] = s0
        goal_pos[b] = g0
        amp = rng.uniform(-0.25, 0.25, size=dof).astype(np.float32)
        for t_idx in range(T):
            alpha = t_idx / float(T - 1)
            target_path[b, t_idx] = s0 + alpha * (g0 - s0) + amp * np.sin(np.pi * alpha)
    start_vel[1] = rng.uniform(-0.3, 0.3, size=dof).astype(np.float32)
    start_acc[1] = rng.uniform(-0.5, 0.5, size=dof).astype(np.float32)
    start_jerk[1] = rng.uniform(-0.5, 0.5, size=dof).astype(np.float32)

    start_state = JointState(
        position=torch.as_tensor(start_pos, device=device),
        velocity=torch.as_tensor(start_vel, device=device),
        acceleration=torch.as_tensor(start_acc, device=device),
        jerk=torch.as_tensor(start_jerk, device=device),
        joint_names=kin.joint_names,
    )
    fitted_knots_t = fitter.fit(
        torch.as_tensor(target_path, device=device),
        start_state=start_state,
        goal_position=torch.as_tensor(goal_pos, device=device),
    )
    torch.cuda.synchronize()

    fitted_knots = fitted_knots_t.detach().cpu().numpy().astype(np.float32)
    req_dt = fitter.last_required_dt.detach().cpu().numpy().astype(np.float32)

    tensors["sf_target_path_in"] = save_bin(out_dir, "sf_target_path_in", target_path)
    tensors["sf_start_pos_in"] = save_bin(out_dir, "sf_start_pos_in", start_pos)
    tensors["sf_start_vel_in"] = save_bin(out_dir, "sf_start_vel_in", start_vel)
    tensors["sf_start_acc_in"] = save_bin(out_dir, "sf_start_acc_in", start_acc)
    tensors["sf_start_jerk_in"] = save_bin(out_dir, "sf_start_jerk_in", start_jerk)
    tensors["sf_goal_pos_in"] = save_bin(out_dir, "sf_goal_pos_in", goal_pos)
    tensors["sf_fitted_knots_out"] = save_bin(out_dir, "sf_fitted_knots_out", fitted_knots)
    tensors["sf_required_dt_out"] = save_bin(out_dir, "sf_required_dt_out", req_dt)

    return {
        "batch": B,
        "num_knots": K,
        "trajectory_steps": T,
        "irls_iterations": int(cfg.irls_iterations),
    }


def dump_timeopt_golden(
    kin_cfg: KinematicsCfg,
    kin: Kinematics,
    out_dir: Path,
    tensors: dict[str, Any],
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    dof = kin.dof
    B = 4
    K = 16
    intervals = 511
    n_samples = 16

    jl = kin.get_joint_limits()
    pos_b = jl.position.detach().cpu().numpy().astype(np.float32)
    vel_max = torch.minimum(-jl.velocity[0], jl.velocity[1]).contiguous()
    acc_max = torch.minimum(-jl.acceleration[0], jl.acceleration[1]).contiguous()
    jerk_max = torch.minimum(-jl.jerk[0], jl.jerk[1]).contiguous()
    effort_b = jl.effort.contiguous()

    to_cfg = TrajectoryTimeOptCfg(
        robot=kin_cfg,
        batch_size=B,
        n_knots=K,
        num_intervals=intervals,
        max_iterations=10,
        limit_scale=0.95,
        jerk_limit_scale=0.95,
        velocity_limits=vel_max,
        acceleration_limits=acc_max,
        jerk_limits=jerk_max,
        torque_lower=effort_b[0],
        torque_upper=effort_b[1],
        use_cuda_graph=False,
    )
    solver = TrajectoryTimeOpt(to_cfg)

    q_def = kin.default_joint_position.detach().cpu().numpy().astype(np.float32)
    start_pos = np.tile(q_def, (B, 1))
    goal_pos = np.tile(q_def, (B, 1))
    goal_pos[0] = np.clip(q_def + np.array([0.5, 0.3, -0.4, 0.3, -0.5, 0.2, -0.3], dtype=np.float32), pos_b[0] + 0.1, pos_b[1] - 0.1)
    goal_pos[1] = np.clip(q_def + np.array([-0.6, 0.4, 0.3, -0.2, 0.4, -0.3, 0.5], dtype=np.float32), pos_b[0] + 0.1, pos_b[1] - 0.1)
    # Seed 2: stationary (start == goal == knots)
    goal_pos[2] = start_pos[2].copy()
    # Seed 3: NaN control (status == 3)
    goal_pos[3] = goal_pos[1].copy()

    knots = np.zeros((B, K, dof), dtype=np.float32)
    for b in range(B):
        for k in range(K):
            t = (k + 1) / float(K)
            knots[b, k] = start_pos[b] + t * (goal_pos[b] - start_pos[b])
    knots[2, :, :] = start_pos[2]
    knots[3, 0, 0] = np.nan

    start_vel = np.zeros((B, dof), dtype=np.float32)
    start_acc = np.zeros((B, dof), dtype=np.float32)
    start_jerk = np.zeros((B, dof), dtype=np.float32)
    # Seed 0: gentle feasible moving start
    start_vel[0] = (goal_pos[0] - start_pos[0]) * 0.15
    knot_dt = np.array([0.4, 0.4, 0.4, 0.4], dtype=np.float32)

    start_state = JointState(
        position=torch.as_tensor(start_pos, device=device),
        velocity=torch.as_tensor(start_vel, device=device),
        acceleration=torch.as_tensor(start_acc, device=device),
        jerk=torch.as_tensor(start_jerk, device=device),
        joint_names=kin.joint_names,
    )
    out = solver.timeopt(
        torch.as_tensor(knots, device=device),
        start_state,
        torch.as_tensor(goal_pos, device=device),
        knot_dt=torch.as_tensor(knot_dt, device=device),
    )

    dur_np = out.duration.detach().cpu().numpy().astype(np.float32)
    sample_times = np.zeros((B, n_samples), dtype=np.float32)
    for b in range(B):
        d_b = float(dur_np[b]) if np.isfinite(dur_np[b]) and dur_np[b] > 0 else 1.0
        ts = np.linspace(0.0, d_b, n_samples, dtype=np.float32)
        ts[0] = -0.1  # out-of-range low clamp test
        ts[-2] = d_b + 0.25  # out-of-range high clamp test
        ts[-1] = np.nan  # NaN time test
        sample_times[b] = ts

    sampled = solver.sample(torch.as_tensor(sample_times, device=device))
    torch.cuda.synchronize()

    tensors["to_knots_in"] = save_bin(out_dir, "to_knots_in", knots)
    tensors["to_start_pos_in"] = save_bin(out_dir, "to_start_pos_in", start_pos)
    tensors["to_start_vel_in"] = save_bin(out_dir, "to_start_vel_in", start_vel)
    tensors["to_start_acc_in"] = save_bin(out_dir, "to_start_acc_in", start_acc)
    tensors["to_start_jerk_in"] = save_bin(out_dir, "to_start_jerk_in", start_jerk)
    tensors["to_goal_pos_in"] = save_bin(out_dir, "to_goal_pos_in", goal_pos)
    tensors["to_knot_dt_in"] = save_bin(out_dir, "to_knot_dt_in", knot_dt)
    tensors["to_sample_times_in"] = save_bin(out_dir, "to_sample_times_in", sample_times)

    tensors["to_timing_controls_out"] = save_bin(out_dir, "to_timing_controls_out", out.timing_controls.detach().cpu().numpy().astype(np.float32))
    tensors["to_time_out"] = save_bin(out_dir, "to_time_out", out.time.detach().cpu().numpy().astype(np.float32))
    tensors["to_duration_out"] = save_bin(out_dir, "to_duration_out", dur_np)
    tensors["to_uniform_duration_out"] = save_bin(out_dir, "to_uniform_duration_out", out.uniform_duration.detach().cpu().numpy().astype(np.float32))
    tensors["to_pos_out"] = save_bin(out_dir, "to_pos_out", out.joint_state.position.detach().cpu().numpy().astype(np.float32))
    tensors["to_vel_out"] = save_bin(out_dir, "to_vel_out", out.joint_state.velocity.detach().cpu().numpy().astype(np.float32))
    tensors["to_acc_out"] = save_bin(out_dir, "to_acc_out", out.joint_state.acceleration.detach().cpu().numpy().astype(np.float32))
    tensors["to_jerk_out"] = save_bin(out_dir, "to_jerk_out", out.joint_state.jerk.detach().cpu().numpy().astype(np.float32))
    tensors["to_torque_out"] = save_bin(out_dir, "to_torque_out", out.torque.detach().cpu().numpy().astype(np.float32))
    tensors["to_success_out"] = save_bin(out_dir, "to_success_out", out.success.detach().cpu().numpy().astype(np.uint32))
    tensors["to_status_out"] = save_bin(out_dir, "to_status_out", out.status.detach().cpu().numpy().astype(np.int32))

    tensors["to_sample_pos_out"] = save_bin(out_dir, "to_sample_pos_out", sampled.position.detach().cpu().numpy().astype(np.float32))
    tensors["to_sample_vel_out"] = save_bin(out_dir, "to_sample_vel_out", sampled.velocity.detach().cpu().numpy().astype(np.float32))
    tensors["to_sample_acc_out"] = save_bin(out_dir, "to_sample_acc_out", sampled.acceleration.detach().cpu().numpy().astype(np.float32))
    tensors["to_sample_jerk_out"] = save_bin(out_dir, "to_sample_jerk_out", sampled.jerk.detach().cpu().numpy().astype(np.float32))

    return {
        "batch": B,
        "num_knots": K,
        "num_intervals": intervals,
        "sample_count": n_samples,
        "success": out.success.detach().cpu().numpy().astype(int).tolist(),
        "status": out.status.detach().cpu().numpy().astype(int).tolist(),
        "duration": [float(x) if np.isfinite(x) else None for x in dur_np],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "golden" / "phase3a_trajopt_franka_v090",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    wp.init()
    device = torch.device("cuda:0")
    kin_cfg = KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=DeviceCfg(device=device))
    kin = Kinematics(kin_cfg)

    tensors: dict[str, Any] = {}
    meta: dict[str, Any] = {
        "schema_version": "vkrobo_phase3a_golden_v1",
        "robot_name": "franka.yml",
        "num_dof": int(kin.dof),
    }

    _, meta["dynamics"] = dump_dynamics_and_rnea(kin_cfg, kin, out_dir, tensors)
    meta["bspline"] = dump_bspline_golden(kin, out_dir, tensors)
    meta["cspace_state_cost"] = dump_cspace_state_cost_golden(kin, out_dir, tensors)
    meta["seed_fitter"] = dump_seed_fitter_golden(kin, out_dir, tensors)
    meta["timeopt"] = dump_timeopt_golden(kin_cfg, kin, out_dir, tensors)

    manifest = {"meta": meta, "tensors": tensors}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Dumped {len(tensors)} golden tensors to {out_dir}")
    print("TimeOpt status:", meta["timeopt"]["status"], "success:", meta["timeopt"]["success"], "duration:", meta["timeopt"]["duration"])


if __name__ == "__main__":
    main()
