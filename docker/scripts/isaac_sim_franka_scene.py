#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim 6.2.0 Franka Panda manipulator testbench with ROS 2 Bridge and 2-stage reset.

Runs inside the nvcr.io/nvidia/isaac-sim:6.2.0 container:
  /isaac-sim/python.sh /workspace/vkrobo/docker/scripts/isaac_sim_franka_scene.py --headless --smoke-steps 30
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

DEFAULT_URDF = Path("/workspace/vkrobo/curobo/content/assets/robot/franka_description/franka_panda.urdf")
# Matches curobo/content/configs/robot/franka.yml default_joint_position (9 joints)
FRANKA_DEFAULT_JOINTS = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8, 0.04, 0.04]
STATIC_OBSTACLES = [
    ("table", (0.55, 0.0, 0.20), (0.50, 0.90, 0.40)),
    ("pillar_left", (0.45, 0.30, 0.60), (0.12, 0.12, 0.40)),
]
DYNAMIC_OBSTACLE_BASE = (0.45, -0.25, 0.55)
DYNAMIC_OBSTACLE_SIZE = (0.14, 0.14, 0.14)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Sim 6.2.0 Franka testbench for vkrobo")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without GUI")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Path to Franka URDF")
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="If > 0, run N physics steps, perform a 2-stage reset check, and exit",
    )
    parser.add_argument(
        "--disable-ros2",
        action="store_true",
        help="Skip ROS 2 bridge graph creation (useful for offline physics-only smoke tests)",
    )
    return parser.parse_args()


def build_ros2_bridge_graph(robot_prim_path: str) -> None:
    import omni.graph.core as og

    keys = og.Controller.Keys
    graph_path = "/ActionGraph"
    og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
                ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
                ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
                ("OnPlaybackTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "ArticulationController.inputs:execIn"),
                ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
                ("SubscribeJointState.outputs:positionCommand", "ArticulationController.inputs:positionCommand"),
                ("SubscribeJointState.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
                ("SubscribeJointState.outputs:effortCommand", "ArticulationController.inputs:effortCommand"),
            ],
            keys.SET_VALUES: [
                ("PublishClock.inputs:topicName", "/clock"),
                ("PublishJointState.inputs:topicName", "/joint_states"),
                ("PublishJointState.inputs:targetPrim", robot_prim_path),
                ("SubscribeJointState.inputs:topicName", "/joint_command"),
                ("ArticulationController.inputs:robotPath", robot_prim_path),
            ],
        },
    )


def main() -> int:
    args = parse_args()
    if not args.urdf.exists():
        print(f"[vkrobo-sim] ERROR: URDF not found: {args.urdf}", file=sys.stderr)
        return 2

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})
    exit_code = 0
    try:
        import numpy as np
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import UsdPhysics

        print("[vkrobo-sim] Enabling extensions...", flush=True)
        if not args.disable_ros2:
            enable_extension("isaacsim.ros2.bridge")
        enable_extension("isaacsim.asset.importer.urdf")
        simulation_app.update()

        print("[vkrobo-sim] Creating World and offline ground plane...", flush=True)
        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
        world.scene.add(
            FixedCuboid(
                prim_path="/World/GroundPlane",
                name="ground_plane",
                position=np.array([0.0, 0.0, -0.05], dtype=np.float64),
                scale=np.array([10.0, 10.0, 0.1], dtype=np.float64),
            )
        )

        # Import local Franka Panda URDF via Isaac Sim 6.2.0 URDFImporter API (zero Nucleus dependency)
        converted_usd = "/tmp/vkrobo_franka_panda.usd"
        print(f"[vkrobo-sim] Importing local URDF: {args.urdf} -> {converted_usd}", flush=True)

        import_config = URDFImporterConfig(
            urdf_path=str(args.urdf),
            usd_path="/tmp/vkrobo_franka_usd",
            merge_fixed_joints=False,
            fix_base=True,
            allow_self_collision=True,
            joint_drive_type="force",
            joint_target_type="position",
            override_joint_stiffness=400.0,
            override_joint_damping=40.0,
            run_asset_transformer=False,
        )

        importer = URDFImporter()
        importer.config = import_config
        imported_usd = importer.import_urdf()
        print(f"[vkrobo-sim] URDFImporter returned: {imported_usd}", flush=True)

        usd_to_load = imported_usd if isinstance(imported_usd, str) and Path(imported_usd).exists() else converted_usd
        add_reference_to_stage(usd_path=usd_to_load, prim_path="/World/Franka")
        stage = omni.usd.get_context().get_stage()
        stage.Load()
        simulation_app.update()

        articulation_roots = [
            prim.GetPath().pathString
            for prim in stage.Traverse()
            if prim.GetPath().pathString.startswith("/World/Franka")
            and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        if not articulation_roots:
            # In Isaac Sim 6.2.0 asset-structured USD, Geometry/ and Physics/ live as siblings under /World/Franka.
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Franka"))
            articulation_roots = ["/World/Franka"]
        robot_prim_path = articulation_roots[0]
        print(f"[vkrobo-sim] Articulation root resolved: {robot_prim_path}", flush=True)

        franka = SingleArticulation(prim_path=robot_prim_path, name="franka")
        world.scene.add(franka)

        # Static obstacles
        for name, pos, scale in STATIC_OBSTACLES:
            world.scene.add(
                FixedCuboid(
                    prim_path=f"/World/Obstacles/{name}",
                    name=name,
                    position=np.array(pos, dtype=np.float64),
                    scale=np.array(scale, dtype=np.float64),
                )
            )

        # Dynamic obstacle (deterministic oscillation for A/B reproducibility)
        dyn_obstacle = world.scene.add(
            VisualCuboid(
                prim_path="/World/Obstacles/dynamic_cube",
                name="dynamic_cube",
                position=np.array(DYNAMIC_OBSTACLE_BASE, dtype=np.float64),
                scale=np.array(DYNAMIC_OBSTACLE_SIZE, dtype=np.float64),
            )
        )

        if not args.disable_ros2:
            build_ros2_bridge_graph(robot_prim_path)

        def two_stage_reset(settle_steps: int = 5) -> np.ndarray:
            """Stage 1: reset world + teleport robot/obstacles; Stage 2: physics settle."""
            world.reset()
            num_dof = franka.num_dof
            target_q = np.array(FRANKA_DEFAULT_JOINTS[:num_dof], dtype=np.float32)
            franka.set_joint_positions(target_q)
            franka.set_joint_velocities(np.zeros(num_dof, dtype=np.float32))
            dyn_obstacle.set_world_pose(position=np.array(DYNAMIC_OBSTACLE_BASE, dtype=np.float64))
            for _ in range(settle_steps):
                world.step(render=not args.headless)
            return franka.get_joint_positions()

        settled_q = two_stage_reset()
        print(
            f"[vkrobo-sim] Scene initialized: prim={robot_prim_path}, "
            f"dof={franka.num_dof}, q0={np.round(settled_q, 4).tolist()}",
            flush=True,
        )

        step = 0
        while simulation_app.is_running():
            sim_t = step * (1.0 / 60.0)
            dyn_y = DYNAMIC_OBSTACLE_BASE[1] + 0.15 * math.sin(1.5 * sim_t)
            dyn_obstacle.set_world_pose(
                position=np.array([DYNAMIC_OBSTACLE_BASE[0], dyn_y, DYNAMIC_OBSTACLE_BASE[2]])
            )
            world.step(render=not args.headless)
            step += 1

            if args.smoke_steps > 0 and step >= args.smoke_steps:
                q_after_reset = two_stage_reset()
                print(
                    f"[vkrobo-sim] Smoke test passed ({step} steps + 2-stage reset): "
                    f"q={np.round(q_after_reset, 4).tolist()}",
                    flush=True,
                )
                break

    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
