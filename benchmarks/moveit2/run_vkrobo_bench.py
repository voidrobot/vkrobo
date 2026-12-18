#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Run S1-S4 identical-problem benchmark using vkrobo on VENTUNO Q."""

from __future__ import annotations

import argparse
import json
import math
import socket
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vkrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
from vkrobo.motion_planner import MotionPlanner, MotionPlannerCfg
from vkrobo.perception import FilterDepth, Mapper, MapperCfg
from vkrobo.scene import Cuboid, Scene
from vkrobo.servo import JointTargetServo
from vkrobo.types import CameraObservation, GoalToolPose, JointState, Pose

from scenarios import (
    BoxObstacle,
    JointTask,
    PoseTask,
    S1_OBSTACLES,
    S1_TASKS,
    S2_OBSTACLES,
    S2_TASKS,
    S3_DT,
    S3_MAX_JOINT_VEL,
    S3_NUM_STEPS,
    S3_Q_GOAL,
    S3_Q_START,
    S3_STATIC_OBSTACLES,
    S4_CAM_POS,
    S4_CAM_QUAT_WXYZ,
    S4_Q_GOAL,
    S4_Q_START,
    S5_OBSTACLES,
    S5_POSE_TASKS,
    S6_Q_GOAL,
    S6_Q_START,
    s3_dynamic_obstacle_at,
    synthesize_s4_depth_and_points,
    synthesize_s6_depth_and_points,
    trajectory_metrics,
)


class HostGatewayClient:
    def __init__(self, host_ip: Optional[str], port: int = 19555):
        self.enabled = bool(host_ip)
        self.addr = (host_ip, port) if host_ip else None
        self.sock: Optional[socket.socket] = None
        if self.enabled:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.settimeout(5.0)

    def rpc(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        assert self.sock is not None and self.addr is not None
        t0 = time.perf_counter()
        self.sock.sendto(json.dumps(payload).encode("utf-8"), self.addr)
        data, _ = self.sock.recvfrom(65535)
        return json.loads(data.decode("utf-8")), (time.perf_counter() - t0) * 1000.0

    def execute_trajectory(self, traj: np.ndarray, q_goal: Sequence[float], step_sleep: float = 0.02) -> float:
        if not self.enabled or len(traj) == 0:
            return -1.0
        for _ in range(20):
            self.rpc({"op": "cmd", "q": [float(x) for x in traj[0]]})
            time.sleep(step_sleep)
        for q in traj:
            self.rpc({"op": "cmd", "q": [float(x) for x in q]})
            time.sleep(step_sleep)
        for _ in range(25):
            self.rpc({"op": "cmd", "q": [float(x) for x in traj[-1]]})
            time.sleep(step_sleep)
        resp, _ = self.rpc({"op": "eval_reach", "q_goal": [float(x) for x in q_goal]})
        return float(resp.get("l2_err_rad", -1.0))

    def send_cmd(self, q: Sequence[float]) -> Optional[List[float]]:
        if not self.enabled:
            return None
        resp, _ = self.rpc({"op": "cmd", "q": [float(x) for x in q]})
        return resp.get("q")


def _to_scene(obstacles: Sequence[BoxObstacle]) -> Scene:
    return Scene(
        cuboid=[
            Cuboid(name=o.name, pose=list(o.pose), dims=list(o.dims))
            for o in obstacles
        ]
    )


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, int(math.ceil(p * len(s)) - 1))
    return float(s[max(0, k)])


def _plan_task(planner: MotionPlanner, task: JointTask) -> Tuple[bool, float, np.ndarray, float]:
    start_js = JointState.from_position(np.array([task.q_start], dtype=np.float32))
    goal_js = JointState.from_position(np.array([task.q_goal], dtype=np.float32))
    t0 = time.perf_counter()
    res = planner.plan_cspace(goal_state=goal_js, current_state=start_js)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        return False, dt_ms, np.zeros((0, 7)), 0.02
    interp = res.get_interpolated_plan()
    traj = np.asarray(interp.position, dtype=np.float64)
    if traj.ndim == 3:
        traj = traj[0]
    dt = float(getattr(res, "interpolation_dt", 0.02) or 0.02)
    return True, dt_ms, traj, dt


def _plan_pose_task(planner: MotionPlanner, task: PoseTask) -> Tuple[bool, float, np.ndarray, float]:
    start_js = JointState.from_position(np.array([task.q_start], dtype=np.float32))
    ee = planner.tool_frames[0]
    p = Pose(
        position=np.array([task.goal_pose[:3]], dtype=np.float32),
        quaternion=np.array([task.goal_pose[3:]], dtype=np.float32),
    )
    goal = GoalToolPose.from_poses({ee: p})
    t0 = time.perf_counter()
    res = planner.plan_pose(goal_tool_poses=goal, current_state=start_js)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        return False, dt_ms, np.zeros((0, 7)), 0.02
    interp = res.get_interpolated_plan()
    traj = np.asarray(interp.position, dtype=np.float64)
    if traj.ndim == 3:
        traj = traj[0]
    dt = float(getattr(res, "interpolation_dt", 0.02) or 0.02)
    return True, dt_ms, traj, dt


def run_benchmark(host_ip: Optional[str], port: int, out_path: str) -> Dict[str, Any]:
    gw = HostGatewayClient(host_ip, port)
    results: Dict[str, Any] = {"engine": "vkrobo_vulkan_hybrid"}

    # ---- S1: Static Wall Avoidance ----
    cfg1 = MotionPlannerCfg.create(robot="franka.yml", scene_model=_to_scene(S1_OBSTACLES), use_vulkan=True)
    planner1 = MotionPlanner(cfg1)
    # Warmup 1 call (excluded from S1-S4)
    _plan_task(planner1, S1_TASKS[0])

    s1_times, s1_lens, s1_durs, s1_accs, s1_jerks, s1_errs = [], [], [], [], [], []
    s1_ok = 0
    for i, task in enumerate(S1_TASKS):
        ok, ms, traj, dt = _plan_task(planner1, task)
        if ok:
            s1_ok += 1
            s1_times.append(ms)
            m = trajectory_metrics(traj, dt)
            s1_lens.append(m["path_length_rad"])
            s1_durs.append(m["duration_s"])
            s1_accs.append(m["max_acc_rad_s2"])
            s1_jerks.append(m["max_jerk_rad_s3"])
            if gw.enabled and i < 2:
                err = gw.execute_trajectory(traj, task.q_goal)
                if err >= 0:
                    s1_errs.append(err)
    results["S1_static_wall"] = {
        "success": f"{s1_ok}/{len(S1_TASKS)}",
        "plan_ms_p50": round(statistics.median(s1_times), 2) if s1_times else -1.0,
        "plan_ms_p95": round(_percentile(s1_times, 0.95), 2) if s1_times else -1.0,
        "path_length_rad_mean": round(statistics.mean(s1_lens), 4) if s1_lens else -1.0,
        "max_acc_rad_s2_mean": round(statistics.mean(s1_accs), 2) if s1_accs else -1.0,
        "max_jerk_rad_s3_mean": round(statistics.mean(s1_jerks), 1) if s1_jerks else -1.0,
        "isaac_l2_err_rad_mean": round(statistics.mean(s1_errs), 6) if s1_errs else -1.0,
    }
    print("[vkrobo] S1:", results["S1_static_wall"], flush=True)

    # ---- S2: Cluttered Multi-Obstacle ----
    cfg2 = MotionPlannerCfg.create(robot="franka.yml", scene_model=_to_scene(S2_OBSTACLES), use_vulkan=True)
    planner2 = MotionPlanner(cfg2)
    _plan_task(planner2, S2_TASKS[0])

    s2_times, s2_lens, s2_durs, s2_accs, s2_jerks, s2_errs = [], [], [], [], [], []
    s2_ok = 0
    for i, task in enumerate(S2_TASKS):
        ok, ms, traj, dt = _plan_task(planner2, task)
        if ok:
            s2_ok += 1
            s2_times.append(ms)
            m = trajectory_metrics(traj, dt)
            s2_lens.append(m["path_length_rad"])
            s2_durs.append(m["duration_s"])
            s2_accs.append(m["max_acc_rad_s2"])
            s2_jerks.append(m["max_jerk_rad_s3"])
            if gw.enabled and i == 0:
                err = gw.execute_trajectory(traj, task.q_goal)
                if err >= 0:
                    s2_errs.append(err)
    results["S2_cluttered_multi"] = {
        "success": f"{s2_ok}/{len(S2_TASKS)}",
        "plan_ms_p50": round(statistics.median(s2_times), 2) if s2_times else -1.0,
        "plan_ms_p95": round(_percentile(s2_times, 0.95), 2) if s2_times else -1.0,
        "path_length_rad_mean": round(statistics.mean(s2_lens), 4) if s2_lens else -1.0,
        "max_acc_rad_s2_mean": round(statistics.mean(s2_accs), 2) if s2_accs else -1.0,
        "max_jerk_rad_s3_mean": round(statistics.mean(s2_jerks), 1) if s2_jerks else -1.0,
        "isaac_l2_err_rad_mean": round(statistics.mean(s2_errs), 6) if s2_errs else -1.0,
    }
    print("[vkrobo] S2:", results["S2_cluttered_multi"], flush=True)

    # ---- S3: Dynamic Obstacle Reactive MPC (in-place pose update, 2.0 s) ----
    init_dyn = s3_dynamic_obstacle_at(0)
    mpc_cfg = ModelPredictiveControlCfg.create(
        robot="franka.yml",
        scene_model=_to_scene(list(S3_STATIC_OBSTACLES) + [init_dyn]),
        optimization_dt=S3_DT,
        interpolation_steps=4,
    )
    mpc = ModelPredictiveControl(mpc_cfg)
    cur_js = JointState.from_position(np.array([S3_Q_START], dtype=np.float32))
    goal_js = JointState.from_position(np.array([S3_Q_GOAL], dtype=np.float32))
    servo = JointTargetServo(mpc.kinematics.get_joint_limits(), servo_dt_s=S3_DT)
    servo.reset(cur_js)
    mpc.setup(cur_js)
    mpc.update_goal_state(goal_js)
    mpc.optimize_action_sequence(cur_js)

    scene_rt = mpc._planner._scene_data.runtime
    dyn_handle = mpc._planner._scene_data.handles["moving_box"]
    max_step_rad = S3_MAX_JOINT_VEL * S3_DT

    if gw.enabled:
        for _ in range(15):
            gw.send_cmd(S3_Q_START)
            time.sleep(0.015)

    s3_step_ms = []
    s3_ok = 0
    for step in range(S3_NUM_STEPS):
        dyn_obs = s3_dynamic_obstacle_at(step)
        t0 = time.perf_counter()
        scene_rt.update_pose(dyn_handle, list(dyn_obs.pose[:3]), list(dyn_obs.pose[3:]))
        res = mpc.optimize_action_sequence(cur_js)
        servo.set_target(res.next_action)
        nxt = servo.step(cur_js)
        # Apply identical per-step velocity cap as MoveIt 2 for fair comparison
        q_prev = cur_js.position.reshape(-1)[:7].astype(np.float64)
        q_nxt = nxt.position.reshape(-1)[:7].astype(np.float64)
        dq = q_nxt - q_prev
        max_abs = float(np.max(np.abs(dq)))
        if max_abs > max_step_rad:
            q_nxt = q_prev + dq * (max_step_rad / max_abs)
            cur_js = JointState.from_position(q_nxt.astype(np.float32).reshape(1, 7))
        else:
            cur_js = nxt
        step_ms = (time.perf_counter() - t0) * 1000.0
        s3_step_ms.append(step_ms)
        if np.all(np.isfinite(cur_js.position)):
            s3_ok += 1
        if gw.enabled:
            gw.send_cmd(cur_js.position.reshape(-1)[:7].tolist())

    q_final = cur_js.position.reshape(-1)[:7].astype(np.float64)
    final_err = float(np.linalg.norm(q_final - np.array(S3_Q_GOAL, dtype=np.float64)))
    med_ms = statistics.median(s3_step_ms) if s3_step_ms else -1.0
    results["S3_dynamic_avoidance"] = {
        "replan_success": f"{s3_ok}/{S3_NUM_STEPS}",
        "step_ms_p50": round(med_ms, 2),
        "step_ms_p95": round(_percentile(s3_step_ms, 0.95), 2),
        "control_hz_p50": round(1000.0 / med_ms, 2) if med_ms > 0 else 0.0,
        "final_goal_l2_rad": round(final_err, 4),
    }
    print("[vkrobo] S3:", results["S3_dynamic_avoidance"], flush=True)

    # ---- S4: Synthetic Depth -> 3D TSDF/ESDF Mapper + Planning ----
    depth_m, K, _ = synthesize_s4_depth_and_points()
    mcfg = MapperCfg(
        voxel_size=0.04,
        extent_meters_xyz=(1.6, 1.6, 1.6),
        truncation_distance=0.12,
        esdf_voxel_size=0.04,
        grid_center=(0.35, 0.0, 0.35),
    )
    mapper = Mapper(mcfg)
    filt = FilterDepth(image_shape=depth_m.shape, depth_minimum_distance=0.1, depth_maximum_distance=3.0)
    cam_pose = Pose(
        position=S4_CAM_POS.reshape(1, 3),
        quaternion=S4_CAM_QUAT_WXYZ.reshape(1, 4),
    )

    t0 = time.perf_counter()
    f_depth, _ = filt(depth_m)
    mapper.integrate(camera_observation=CameraObservation(depth_image=f_depth, intrinsics=K, pose=cam_pose))
    voxel_grid = mapper.compute_esdf()
    map_ms = (time.perf_counter() - t0) * 1000.0

    cfg4 = MotionPlannerCfg.create(robot="franka.yml", scene_model=Scene(voxel=[voxel_grid]), use_vulkan=True)
    planner4 = MotionPlanner(cfg4)
    # Warmup planner4 build/JIT once? No, measure honest warm plan by calling once after scene update
    _plan_task(planner4, JointTask("s4_warm", S4_Q_START, S4_Q_GOAL))
    ok, plan_ms, traj, dt = _plan_task(planner4, JointTask("s4_plan", S4_Q_START, S4_Q_GOAL))
    s4_err = gw.execute_trajectory(traj, S4_Q_GOAL) if (ok and gw.enabled) else -1.0
    m4 = trajectory_metrics(traj, dt) if ok else {"path_length_rad": -1.0, "duration_s": -1.0}
    results["S4_depth_mapping"] = {
        "success": bool(ok),
        "active_blocks": int(mapper.active_block_count()),
        "map_update_ms": round(map_ms, 2),
        "map_hz": round(1000.0 / map_ms, 2) if map_ms > 0 else 0.0,
        "plan_ms": round(plan_ms, 2),
        "total_ms": round(map_ms + plan_ms, 2),
        "path_length_rad": m4["path_length_rad"],
        "duration_s": m4["duration_s"],
        "isaac_l2_err_rad": round(s4_err, 6) if s4_err >= 0 else -1.0,
    }
    print("[vkrobo] S4:", results["S4_depth_mapping"], flush=True)

    # ---- S5: 6-DoF Pose-Space Planning in Cluttered Multi-Obstacle Workspace ----
    cfg5 = MotionPlannerCfg.create(robot="franka.yml", scene_model=_to_scene(S5_OBSTACLES), use_vulkan=True)
    planner5 = MotionPlanner(cfg5)
    _plan_pose_task(planner5, S5_POSE_TASKS[0])

    s5_times, s5_lens, s5_accs, s5_jerks = [], [], [], []
    s5_ok = 0
    for ptask in S5_POSE_TASKS:
        ok, ms, traj, dt = _plan_pose_task(planner5, ptask)
        if ok:
            s5_ok += 1
            s5_times.append(ms)
            m = trajectory_metrics(traj, dt)
            s5_lens.append(m["path_length_rad"])
            s5_accs.append(m["max_acc_rad_s2"])
            s5_jerks.append(m["max_jerk_rad_s3"])
    results["S5_pose_cluttered_ik"] = {
        "success": f"{s5_ok}/{len(S5_POSE_TASKS)}",
        "plan_ms_p50": round(statistics.median(s5_times), 2) if s5_times else -1.0,
        "plan_ms_p95": round(_percentile(s5_times, 0.95), 2) if s5_times else -1.0,
        "path_length_rad_mean": round(statistics.mean(s5_lens), 4) if s5_lens else -1.0,
        "max_acc_rad_s2_mean": round(statistics.mean(s5_accs), 2) if s5_accs else -1.0,
        "max_jerk_rad_s3_mean": round(statistics.mean(s5_jerks), 1) if s5_jerks else -1.0,
    }
    print("[vkrobo] S5:", results["S5_pose_cluttered_ik"], flush=True)

    # ---- S6: High-Resolution Depth (320x240, 2 cm voxels) 3D Mapping + Planning ----
    depth_m6, K6, _ = synthesize_s6_depth_and_points()
    mcfg6 = MapperCfg(
        voxel_size=0.02,
        extent_meters_xyz=(1.28, 1.28, 1.28),
        truncation_distance=0.08,
        esdf_voxel_size=0.02,
        grid_center=(0.35, 0.0, 0.35),
    )
    mapper6 = Mapper(mcfg6)
    filt6 = FilterDepth(image_shape=depth_m6.shape, depth_minimum_distance=0.1, depth_maximum_distance=3.0)
    t0 = time.perf_counter()
    f_depth6, _ = filt6(depth_m6)
    mapper6.integrate(camera_observation=CameraObservation(depth_image=f_depth6, intrinsics=K6, pose=cam_pose))
    voxel_grid6 = mapper6.compute_esdf()
    map_ms6 = (time.perf_counter() - t0) * 1000.0

    cfg6 = MotionPlannerCfg.create(robot="franka.yml", scene_model=Scene(voxel=[voxel_grid6]), use_vulkan=True)
    planner6 = MotionPlanner(cfg6)
    _plan_task(planner6, JointTask("s6_warm", S6_Q_START, S6_Q_GOAL))
    ok6, plan_ms6, traj6, dt6 = _plan_task(planner6, JointTask("s6_plan", S6_Q_START, S6_Q_GOAL))
    m6 = trajectory_metrics(traj6, dt6) if ok6 else {"path_length_rad": -1.0}
    results["S6_highres_depth_esdf"] = {
        "success": bool(ok6),
        "active_blocks": int(mapper6.active_block_count()),
        "map_update_ms": round(map_ms6, 2),
        "map_hz": round(1000.0 / map_ms6, 2) if map_ms6 > 0 else 0.0,
        "plan_ms": round(plan_ms6, 2),
        "total_ms": round(map_ms6 + plan_ms6, 2),
        "path_length_rad": m6["path_length_rad"],
    }
    print("[vkrobo] S6:", results["S6_highres_depth_esdf"], flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[vkrobo] Saved results to {out_path}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-ip", type=str, default=None)
    parser.add_argument("--port", type=int, default=19555)
    parser.add_argument("--out", type=str, default="/tmp/vkrobo_bench_results.json")
    args = parser.parse_args()
    run_benchmark(args.host_ip, args.port, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
