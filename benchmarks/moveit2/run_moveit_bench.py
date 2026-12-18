#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Run S1-S4 identical-problem benchmark using apt-installed MoveIt 2 (ROS 2 Jazzy)."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from geometry_msgs.msg import Pose as RosPose, PoseStamped
from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive

from scenarios import (
    FRANKA_JOINTS,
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
        # Move robot smoothly to trajectory start first
        for _ in range(20):
            self.rpc({"op": "cmd", "q": [float(x) for x in traj[0]]})
            time.sleep(step_sleep)
        # Resample to ~50 waypoints if sparse (e.g. OMPL 8 points) for fair physical tracking
        if len(traj) < 40:
            idx_src = np.linspace(0.0, 1.0, len(traj))
            idx_dst = np.linspace(0.0, 1.0, 45)
            exec_traj = np.stack([np.interp(idx_dst, idx_src, traj[:, j]) for j in range(traj.shape[1])], axis=1)
        else:
            exec_traj = traj
        for q in exec_traj:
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


def _make_collision_box(obs: BoxObstacle, frame_id: str = "panda_link0") -> CollisionObject:
    co = CollisionObject()
    co.id = obs.name
    co.header.frame_id = frame_id
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.BOX
    prim.dimensions = [float(obs.dims[0]), float(obs.dims[1]), float(obs.dims[2])]
    pose = RosPose()
    pose.position.x = float(obs.pose[0])
    pose.position.y = float(obs.pose[1])
    pose.position.z = float(obs.pose[2])
    pose.orientation.w = float(obs.pose[3])
    pose.orientation.x = float(obs.pose[4])
    pose.orientation.y = float(obs.pose[5])
    pose.orientation.z = float(obs.pose[6])
    co.primitives.append(prim)
    co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


def _set_scene_obstacles(psm, obstacles: Sequence[BoxObstacle]) -> None:
    with psm.read_write() as scene:
        scene.remove_all_collision_objects()
        for obs in obstacles:
            scene.apply_collision_object(_make_collision_box(obs))
        scene.current_state.update()


def _extract_traj(plan_result) -> Tuple[np.ndarray, float]:
    jt = plan_result.trajectory.get_robot_trajectory_msg().joint_trajectory
    idx = [jt.joint_names.index(j) for j in FRANKA_JOINTS]
    pts = [[pt.positions[i] for i in idx] for pt in jt.points]
    if len(jt.points) >= 2:
        t_end = jt.points[-1].time_from_start.sec + jt.points[-1].time_from_start.nanosec * 1e-9
        dt = t_end / max(len(jt.points) - 1, 1)
    else:
        dt = 0.02
    return np.asarray(pts, dtype=np.float64), float(dt)


def _plan_joint_task(panda: MoveItPy, arm, task: JointTask) -> Tuple[bool, float, np.ndarray, float]:
    model = panda.get_robot_model()
    rs = RobotState(model)
    rs.set_joint_group_positions("panda_arm", list(task.q_start))
    rs.update()
    gs = RobotState(model)
    gs.set_joint_group_positions("panda_arm", list(task.q_goal))
    gs.update()

    arm.set_start_state(robot_state=rs)
    arm.set_goal_state(robot_state=gs)
    t0 = time.perf_counter()
    res = arm.plan()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not res:
        return False, dt_ms, np.zeros((0, 7)), 0.02
    traj, dt = _extract_traj(res)
    return True, dt_ms, traj, dt


def _plan_pose_task(panda: MoveItPy, arm, task: PoseTask) -> Tuple[bool, float, np.ndarray, float]:
    model = panda.get_robot_model()
    rs = RobotState(model)
    rs.set_joint_group_positions("panda_arm", list(task.q_start))
    rs.update()
    arm.set_start_state(robot_state=rs)

    ps = PoseStamped()
    ps.header.frame_id = "panda_link0"
    ps.pose.position.x = float(task.goal_pose[0])
    ps.pose.position.y = float(task.goal_pose[1])
    ps.pose.position.z = float(task.goal_pose[2])
    ps.pose.orientation.w = float(task.goal_pose[3])
    ps.pose.orientation.x = float(task.goal_pose[4])
    ps.pose.orientation.y = float(task.goal_pose[5])
    ps.pose.orientation.z = float(task.goal_pose[6])
    arm.set_goal_state(pose_stamped_msg=ps, pose_link="panda_hand")

    t0 = time.perf_counter()
    res = arm.plan()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not res:
        return False, dt_ms, np.zeros((0, 7)), 0.02
    traj, dt = _extract_traj(res)
    return True, dt_ms, traj, dt


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, int(math.ceil(p * len(s)) - 1))
    return float(s[max(0, k)])


def run_benchmark(host_ip: Optional[str], port: int, out_path: str) -> Dict[str, Any]:
    gw = HostGatewayClient(host_ip, port)

    cfg = (
        MoveItConfigsBuilder("moveit_resources_panda")
        .robot_description(file_path="config/panda.urdf.xacro")
        .planning_pipelines(pipelines=["ompl"])
        .to_dict()
    )
    cfg["planning_pipelines"] = {"pipeline_names": ["ompl"]}
    cfg["planning_scene_monitor_options"] = {
        "name": "planning_scene_monitor",
        "robot_description": "robot_description",
        "joint_state_topic": "/joint_states",
        "attached_collision_object_topic": "/moveit_cpp/planning_scene_monitor",
        "publish_planning_scene_topic": "/moveit_cpp/publish_planning_scene",
        "monitored_planning_scene_topic": "/moveit_cpp/monitored_planning_scene",
        "wait_for_initial_state_timeout": 0.0,
    }
    cfg["plan_request_params"] = {
        "planning_attempts": 1,
        "planning_pipeline": "ompl",
        "planner_id": "RRTConnectkConfigDefault",
        "max_velocity_scaling_factor": 1.0,
        "max_acceleration_scaling_factor": 1.0,
        "planning_time": 2.0,
    }

    panda = MoveItPy(node_name="moveit_ab_bench", config_dict=cfg)
    arm = panda.get_planning_component("panda_arm")
    psm = panda.get_planning_scene_monitor()

    # Warmup 1 call (excluded from S1-S4)
    _set_scene_obstacles(psm, S1_OBSTACLES)
    _plan_joint_task(panda, arm, S1_TASKS[0])

    results: Dict[str, Any] = {"engine": "moveit2_ompl_rrtconnect_totg"}

    # ---- S1: Static Wall Avoidance ----
    _set_scene_obstacles(psm, S1_OBSTACLES)
    s1_times, s1_lens, s1_durs, s1_accs, s1_jerks, s1_errs = [], [], [], [], [], []
    s1_ok = 0
    for i, task in enumerate(S1_TASKS):
        ok, ms, traj, dt = _plan_joint_task(panda, arm, task)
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
    print("[MoveIt2] S1:", results["S1_static_wall"], flush=True)

    # ---- S2: Cluttered Multi-Obstacle ----
    _set_scene_obstacles(psm, S2_OBSTACLES)
    s2_times, s2_lens, s2_durs, s2_accs, s2_jerks, s2_errs = [], [], [], [], [], []
    s2_ok = 0
    for i, task in enumerate(S2_TASKS):
        ok, ms, traj, dt = _plan_joint_task(panda, arm, task)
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
    print("[MoveIt2] S2:", results["S2_cluttered_multi"], flush=True)

    # ---- S3: Dynamic Obstacle Reactive Replanning (2.0 s, fair velocity cap) ----
    q_cur = np.array(S3_Q_START, dtype=np.float64)
    q_goal = np.array(S3_Q_GOAL, dtype=np.float64)
    s3_step_ms = []
    s3_ok = 0
    max_step_rad = S3_MAX_JOINT_VEL * S3_DT
    if gw.enabled:
        for _ in range(15):
            gw.send_cmd(q_cur)
            time.sleep(0.015)

    for step in range(S3_NUM_STEPS):
        dyn_obs = s3_dynamic_obstacle_at(step)
        t0 = time.perf_counter()
        _set_scene_obstacles(psm, list(S3_STATIC_OBSTACLES) + [dyn_obs])
        ok, _, traj, _ = _plan_joint_task(
            panda, arm, JointTask(f"s3_{step}", tuple(q_cur.tolist()), tuple(q_goal.tolist()))
        )
        step_ms = (time.perf_counter() - t0) * 1000.0
        s3_step_ms.append(step_ms)
        if ok and len(traj) >= 2:
            s3_ok += 1
            dq = traj[1] - q_cur
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > max_step_rad:
                dq = dq * (max_step_rad / max_abs)
            q_cur = q_cur + dq
        if gw.enabled:
            gw.send_cmd(q_cur)
    final_err = float(np.linalg.norm(q_cur - q_goal))
    med_ms = statistics.median(s3_step_ms) if s3_step_ms else -1.0
    results["S3_dynamic_avoidance"] = {
        "replan_success": f"{s3_ok}/{S3_NUM_STEPS}",
        "step_ms_p50": round(med_ms, 2),
        "step_ms_p95": round(_percentile(s3_step_ms, 0.95), 2),
        "control_hz_p50": round(1000.0 / med_ms, 2) if med_ms > 0 else 0.0,
        "final_goal_l2_rad": round(final_err, 4),
    }
    print("[MoveIt2] S3:", results["S3_dynamic_avoidance"], flush=True)

    # ---- S4: Synthetic Depth -> 3D Voxel Occupancy Map + Planning ----
    _, _, pts_w = synthesize_s4_depth_and_points()
    voxel_res = 0.04
    t0 = time.perf_counter()
    # Quantize depth points into 4 cm occupancy voxels and apply to MoveIt PlanningScene
    vox_idx = np.unique(np.floor(pts_w / voxel_res).astype(np.int32), axis=0)
    vox_centers = (vox_idx.astype(np.float64) + 0.5) * voxel_res
    co = CollisionObject()
    co.id = "s4_depth_voxels"
    co.header.frame_id = "panda_link0"
    co.operation = CollisionObject.ADD
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.BOX
    prim.dimensions = [voxel_res, voxel_res, voxel_res]
    for c in vox_centers:
        p = RosPose()
        p.position.x = float(c[0])
        p.position.y = float(c[1])
        p.position.z = float(c[2])
        p.orientation.w = 1.0
        co.primitives.append(prim)
        co.primitive_poses.append(p)
    with psm.read_write() as scene:
        scene.remove_all_collision_objects()
        scene.apply_collision_object(co)
        scene.current_state.update()
    map_ms = (time.perf_counter() - t0) * 1000.0

    ok, plan_ms, traj, dt = _plan_joint_task(panda, arm, JointTask("s4_plan", S4_Q_START, S4_Q_GOAL))
    s4_err = gw.execute_trajectory(traj, S4_Q_GOAL) if (ok and gw.enabled) else -1.0
    m4 = trajectory_metrics(traj, dt) if ok else {"path_length_rad": -1.0, "duration_s": -1.0}
    results["S4_depth_mapping"] = {
        "success": bool(ok),
        "occupied_voxels": int(len(vox_centers)),
        "map_update_ms": round(map_ms, 2),
        "map_hz": round(1000.0 / map_ms, 2) if map_ms > 0 else 0.0,
        "plan_ms": round(plan_ms, 2),
        "total_ms": round(map_ms + plan_ms, 2),
        "path_length_rad": m4["path_length_rad"],
        "duration_s": m4["duration_s"],
        "isaac_l2_err_rad": round(s4_err, 6) if s4_err >= 0 else -1.0,
    }
    print("[MoveIt2] S4:", results["S4_depth_mapping"], flush=True)

    # ---- S5: 6-DoF Pose-Space Planning in Cluttered Multi-Obstacle Workspace ----
    _set_scene_obstacles(psm, S5_OBSTACLES)
    s5_times, s5_lens, s5_accs, s5_jerks = [], [], [], []
    s5_ok = 0
    for ptask in S5_POSE_TASKS:
        ok, ms, traj, dt = _plan_pose_task(panda, arm, ptask)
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
    print("[MoveIt2] S5:", results["S5_pose_cluttered_ik"], flush=True)

    # ---- S6: High-Resolution Depth (320x240, 2 cm voxels) 3D Mapping + Planning ----
    _, _, pts_w6 = synthesize_s6_depth_and_points()
    voxel_res6 = 0.02
    t0 = time.perf_counter()
    vox_idx6 = np.unique(np.floor(pts_w6 / voxel_res6).astype(np.int32), axis=0)
    vox_centers6 = (vox_idx6.astype(np.float64) + 0.5) * voxel_res6
    co6 = CollisionObject()
    co6.id = "s6_highres_voxels"
    co6.header.frame_id = "panda_link0"
    co6.operation = CollisionObject.ADD
    prim6 = SolidPrimitive()
    prim6.type = SolidPrimitive.BOX
    prim6.dimensions = [voxel_res6, voxel_res6, voxel_res6]
    for c in vox_centers6:
        p = RosPose()
        p.position.x = float(c[0])
        p.position.y = float(c[1])
        p.position.z = float(c[2])
        p.orientation.w = 1.0
        co6.primitives.append(prim6)
        co6.primitive_poses.append(p)
    with psm.read_write() as scene:
        scene.remove_all_collision_objects()
        scene.apply_collision_object(co6)
        scene.current_state.update()
    map_ms6 = (time.perf_counter() - t0) * 1000.0

    ok6, plan_ms6, traj6, dt6 = _plan_joint_task(panda, arm, JointTask("s6_plan", S6_Q_START, S6_Q_GOAL))
    m6 = trajectory_metrics(traj6, dt6) if ok6 else {"path_length_rad": -1.0}
    results["S6_highres_depth_esdf"] = {
        "success": bool(ok6),
        "occupied_voxels": int(len(vox_centers6)),
        "map_update_ms": round(map_ms6, 2),
        "map_hz": round(1000.0 / map_ms6, 2) if map_ms6 > 0 else 0.0,
        "plan_ms": round(plan_ms6, 2),
        "total_ms": round(map_ms6 + plan_ms6, 2),
        "path_length_rad": m6["path_length_rad"],
    }
    print("[MoveIt2] S6:", results["S6_highres_depth_esdf"], flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[MoveIt2] Saved results to {out_path}", flush=True)

    # Clean exit before MoveItPy destructor segfault workaround
    del arm, psm, panda
    os._exit(0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-ip", type=str, default=None)
    parser.add_argument("--port", type=int, default=19555)
    parser.add_argument("--out", type=str, default="/tmp/moveit_bench_results.json")
    args = parser.parse_args()
    run_benchmark(args.host_ip, args.port, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
