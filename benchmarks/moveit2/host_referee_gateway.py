#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Host Isaac Sim 6.2.0 <-> Target VENTUNO Q LAN UDP gateway & trajectory referee."""

from __future__ import annotations

import argparse
import json
import math
import queue
import socket
import threading
import time
from typing import List, Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

FRANKA_JOINTS = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]


class RefereeGateway(Node):
    def __init__(self, bind_port: int = 19555):
        super().__init__("vkrobo_moveit_referee_gateway")
        self.pub = self.create_publisher(JointState, "/joint_command", 10)
        self.sub = self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.lock = threading.Lock()
        self.latest_q: Optional[List[float]] = None
        self.cmd_queue: "queue.Queue[List[float]]" = queue.Queue()
        self.relayed_cmds = 0
        self.done = False

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", bind_port))
        self.sock.settimeout(0.2)

        self.t = threading.Thread(target=self._udp_loop, daemon=True)
        self.t.start()
        print(f"[REFEREE-GW] Listening UDP 0.0.0.0:{bind_port}", flush=True)

    def _on_js(self, msg: JointState) -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        if all(j in name_to_pos for j in FRANKA_JOINTS):
            q = [float(name_to_pos[j]) for j in FRANKA_JOINTS]
            with self.lock:
                first = self.latest_q is None
                self.latest_q = q
            if first:
                print(f"[REFEREE-GW] Connected to Isaac Sim /joint_states: q0={[round(x, 4) for x in q]}", flush=True)

    def flush_cmds(self) -> None:
        while True:
            try:
                q_cmd = self.cmd_queue.get_nowait()
            except queue.Empty:
                break
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(FRANKA_JOINTS)
            msg.position = [float(x) for x in q_cmd]
            self.pub.publish(msg)
            self.relayed_cmds += 1

    def _udp_loop(self) -> None:
        while not self.done:
            try:
                data, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            req = json.loads(data.decode("utf-8"))
            op = req.get("op")
            if op == "get_state":
                with self.lock:
                    q = self.latest_q
                self.sock.sendto(json.dumps({"ok": q is not None, "q": q}).encode("utf-8"), addr)
            elif op == "cmd":
                self.cmd_queue.put(req["q"])
                with self.lock:
                    q = self.latest_q
                self.sock.sendto(
                    json.dumps({"ok": True, "q": q, "relayed": self.relayed_cmds}).encode("utf-8"),
                    addr,
                )
            elif op == "eval_reach":
                q_goal = req["q_goal"]
                with self.lock:
                    q = self.latest_q
                err = math.sqrt(sum((a - b) ** 2 for a, b in zip(q, q_goal))) if q else float("inf")
                self.sock.sendto(json.dumps({"ok": q is not None, "q": q, "l2_err_rad": err}).encode("utf-8"), addr)
            elif op == "shutdown":
                with self.lock:
                    q = self.latest_q
                self.sock.sendto(
                    json.dumps({"ok": True, "q": q, "relayed": self.relayed_cmds}).encode("utf-8"),
                    addr,
                )
                print(f"[REFEREE-GW] Shutdown requested. Total relayed_cmds={self.relayed_cmds}", flush=True)
                self.done = True
                break


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19555)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    rclpy.init()
    node = RefereeGateway(args.port)
    t0 = time.time()
    try:
        while rclpy.ok() and not node.done and (time.time() - t0 < args.timeout):
            node.flush_cmds()
            rclpy.spin_once(node, timeout_sec=0.004)
    finally:
        node.done = True
        node.sock.close()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
