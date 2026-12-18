#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim 6.2.0 Franka Panda manipulator testbench with ROS 2 Bridge and 2-stage reset.

Runs inside the nvcr.io/nvidia/isaac-sim:6.2.0 container:
  /isaac-sim/python.sh /workspace/vkrobo/docker/scripts/isaac_sim_franka_scene.py --headless --smoke-steps 30
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path

DEFAULT_URDF = Path("/workspace/vkrobo/assets/robots/franka_description/franka_panda.urdf")
# Matches curobo/content/configs/robot/franka.yml default_joint_position (9 joints)
FRANKA_DEFAULT_JOINTS = [0.0, -1.3, 0.0, -2.5, 0.0, 1.5, 0.8, 0.04, 0.04]
STATIC_OBSTACLES = [
    ("table", (0.55, 0.0, 0.20), (0.50, 0.90, 0.40)),
    ("pillar_left", (0.45, 0.30, 0.60), (0.12, 0.12, 0.40)),
]
DYNAMIC_OBSTACLE_BASE = (0.45, -0.25, 0.55)
DYNAMIC_OBSTACLE_SIZE = (0.14, 0.14, 0.14)


def write_checkerboard_png(path: Path, size: int = 256) -> None:
    """Write a subtle low-contrast gray 2x2 checkerboard PNG with zero external deps."""
    half = size // 2
    c0 = bytes((78, 82, 88))   # muted slate gray
    c1 = bytes((94, 99, 106))  # slightly lighter slate gray
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # PNG filter type 0 (None)
        y_half = y < half
        for x in range(size):
            rows.extend(c0 if (x < half) == y_half else c1)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
    path.write_bytes(png)


def create_checker_ground_plane(stage, texture_path: Path) -> None:
    """Create a 10m x 10m offline ground plane mesh with subtle checkerboard PBR material."""
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    write_checkerboard_png(texture_path)

    mesh = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
    half = 5.0
    mesh.CreatePointsAttr([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0.0, 0.0, 1.0)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateExtentAttr([(-half, -half, 0.0), (half, half, 0.0)])

    primvars = UsdGeom.PrimvarsAPI(mesh)
    st = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    tiles = 10.0  # 10x10 repeats of 2x2 tiles -> 0.5m per square
    st.Set(Vt.Vec2fArray([(0.0, 0.0), (tiles, 0.0), (tiles, tiles), (0.0, tiles)]))

    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    mat = UsdShade.Material.Define(stage, "/World/Looks/CheckerGroundMat")
    pbr = UsdShade.Shader.Define(stage, "/World/Looks/CheckerGroundMat/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    st_reader = UsdShade.Shader.Define(stage, "/World/Looks/CheckerGroundMat/STReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex = UsdShade.Shader.Define(stage, "/World/Looks/CheckerGroundMat/CheckerTex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path))
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")

    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(mesh).Bind(mat)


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
    parser.add_argument(
        "--replay-golden",
        type=Path,
        default=None,
        help="Path to golden fixture dir (e.g., /workspace/vkrobo/tests/golden/franka_v090) to cycle IK poses",
    )
    parser.add_argument(
        "--demo-sync",
        action="store_true",
        help="Subscribe /demo/mode, /demo/target_pose, /demo/obstacle_pose to synchronize visual markers & obstacles",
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
        from isaacsim.core.api.objects import FixedCuboid, VisualCuboid, VisualSphere
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.viewports import set_camera_view
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

        print("[vkrobo-sim] Enabling extensions...", flush=True)
        if not args.disable_ros2:
            enable_extension("isaacsim.ros2.bridge")
        enable_extension("isaacsim.asset.importer.urdf")
        simulation_app.update()

        print("[vkrobo-sim] Creating World, lighting, and offline ground plane...", flush=True)
        world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
        stage = omni.usd.get_context().get_stage()

        # Soft studio lighting (avoid blown-out exposure)
        dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(220.0)
        dome_light.CreateColorAttr(Gf.Vec3f(0.92, 0.94, 0.98))
        sun_light = UsdLux.DistantLight.Define(stage, "/World/SunLight")
        sun_light.CreateIntensityAttr(420.0)
        sun_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
        UsdGeom.Xformable(sun_light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 30.0, 0.0))

        create_checker_ground_plane(stage, Path("/tmp/vkrobo_checker.png"))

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
            override_joint_stiffness=4000.0,
            override_joint_damping=200.0,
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
        static_colors = [
            np.array([0.55, 0.45, 0.35], dtype=np.float32),
            np.array([0.25, 0.45, 0.75], dtype=np.float32),
        ]
        pillar_obs = None
        for idx, (name, pos, scale) in enumerate(STATIC_OBSTACLES):
            if args.demo_sync and name == "pillar_left":
                continue
            obj = world.scene.add(
                FixedCuboid(
                    prim_path=f"/World/Obstacles/{name}",
                    name=name,
                    position=np.array(pos, dtype=np.float64),
                    scale=np.array(scale, dtype=np.float64),
                    color=static_colors[idx % len(static_colors)],
                )
            )
            if name == "pillar_left":
                pillar_obs = obj

        # Center barrier wall for Scenario B (Wall-Bypass Pick-and-Place)
        center_wall = None
        demo_target_marker = None
        if args.demo_sync:
            center_wall = world.scene.add(
                VisualCuboid(
                    prim_path="/World/Obstacles/center_wall",
                    name="center_wall",
                    position=np.array([0.50, 0.0, 0.56], dtype=np.float64),
                    scale=np.array([0.36, 0.06, 0.32], dtype=np.float64),
                    color=np.array([0.18, 0.48, 0.88], dtype=np.float32),
                )
            )
            demo_target_marker = world.scene.add(
                VisualSphere(
                    prim_path="/World/DemoTargetMarker",
                    name="demo_target_marker",
                    position=np.array([0.48, 0.26, 0.54], dtype=np.float64),
                    radius=0.042,
                    color=np.array([0.10, 0.95, 0.25], dtype=np.float32),
                )
            )

        # Dynamic obstacle (deterministic oscillation or ROS 2 synced)
        dyn_scale = (0.16, 0.16, 0.16) if args.demo_sync else DYNAMIC_OBSTACLE_SIZE
        dyn_obstacle = world.scene.add(
            VisualCuboid(
                prim_path="/World/Obstacles/dynamic_cube",
                name="dynamic_cube",
                position=np.array([1.5, 1.5, 0.2] if args.demo_sync else DYNAMIC_OBSTACLE_BASE, dtype=np.float64),
                scale=np.array(dyn_scale, dtype=np.float64),
                color=np.array([0.95, 0.35, 0.10], dtype=np.float32),
            )
        )

        if not args.headless:
            set_camera_view(
                eye=np.array([1.55, 1.25, 1.15]),
                target=np.array([0.25, 0.0, 0.45]),
            )

        # Optional golden IK pose replay & target marker
        golden_q_list = None
        golden_goal_pos = None
        target_marker = None
        if args.replay_golden is not None:
            manifest_path = args.replay_golden / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            q_info = manifest["tensors"]["ik_solution_q"]
            p_info = manifest["tensors"]["ik_goal_position"]
            golden_q_list = np.fromfile(
                args.replay_golden / q_info["file"], dtype=np.float32
            ).reshape(q_info["shape"])[:, 0, :]
            golden_goal_pos = np.fromfile(
                args.replay_golden / p_info["file"], dtype=np.float32
            ).reshape(p_info["shape"])
            target_marker = world.scene.add(
                VisualSphere(
                    prim_path="/World/GoldenTargetMarker",
                    name="golden_target_marker",
                    position=golden_goal_pos[0].astype(np.float64),
                    radius=0.035,
                    color=np.array([0.1, 0.9, 0.2], dtype=np.float32),
                )
            )
            print(
                f"[vkrobo-sim] Loaded {len(golden_q_list)} golden IK poses from {args.replay_golden}",
                flush=True,
            )

        if not args.disable_ros2:
            build_ros2_bridge_graph(robot_prim_path)

        # Optional lightweight rclpy visual sync for interactive demo scenarios
        sync_node = None
        sync_state = {
            "mode": 1,  # 1=wall-bypass, 2=reactive-dynamic
            "target_pos": [0.48, 0.26, 0.54],
            "obs_pos": [1.5, 1.5, 0.2],
        }
        if args.demo_sync and not args.disable_ros2:
            import rclpy
            from geometry_msgs.msg import PoseStamped
            from std_msgs.msg import Int32

            if not rclpy.ok():
                rclpy.init()
            sync_node = rclpy.create_node("vkrobo_sim_visual_sync")
            sync_node.create_subscription(
                Int32,
                "/demo/mode",
                lambda msg: sync_state.__setitem__("mode", int(msg.data)),
                10,
            )
            sync_node.create_subscription(
                PoseStamped,
                "/demo/target_pose",
                lambda msg: sync_state.__setitem__(
                    "target_pos",
                    [float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z)],
                ),
                10,
            )
            sync_node.create_subscription(
                PoseStamped,
                "/demo/obstacle_pose",
                lambda msg: sync_state.__setitem__(
                    "obs_pos",
                    [float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z)],
                ),
                10,
            )
            print("[vkrobo-sim] ROS 2 visual sync active (/demo/mode, /demo/target_pose, /demo/obstacle_pose)", flush=True)

        def two_stage_reset(settle_steps: int = 5) -> np.ndarray:
            """Stage 1: reset world + teleport robot/obstacles; Stage 2: physics settle."""
            world.reset()
            num_dof = franka.num_dof
            target_q = np.array(FRANKA_DEFAULT_JOINTS[:num_dof], dtype=np.float32)
            franka.set_joint_positions(target_q)
            franka.set_joint_velocities(np.zeros(num_dof, dtype=np.float32))
            dyn_obstacle.set_world_pose(position=np.array(DYNAMIC_OBSTACLE_BASE, dtype=np.float64))
            for _ in range(settle_steps):
                world.step(render=(not args.headless) or (not args.disable_ros2))
            return franka.get_joint_positions()

        settled_q = two_stage_reset()
        print(
            f"[vkrobo-sim] Scene initialized: prim={robot_prim_path}, "
            f"dof={franka.num_dof}, q0={np.round(settled_q, 4).tolist()}",
            flush=True,
        )

        step = 0
        steps_per_pose = 180  # 3.0s per golden pose at 60 Hz
        interp_steps = 60     # 1.0s smooth transition
        prev_pose_idx = -1
        while simulation_app.is_running():
            sim_t = step * (1.0 / 60.0)
            if args.demo_sync and sync_node is not None:
                import rclpy

                rclpy.spin_once(sync_node, timeout_sec=0.0)
                if center_wall is not None:
                    wall_z = 0.56 if sync_state["mode"] == 1 else -1.0
                    center_wall.set_world_pose(position=np.array([0.50, 0.0, wall_z], dtype=np.float64))
                if demo_target_marker is not None:
                    demo_target_marker.set_world_pose(position=np.array(sync_state["target_pos"], dtype=np.float64))
                dyn_obstacle.set_world_pose(position=np.array(sync_state["obs_pos"], dtype=np.float64))
            else:
                dyn_y = DYNAMIC_OBSTACLE_BASE[1] + 0.15 * math.sin(1.5 * sim_t)
                dyn_obstacle.set_world_pose(
                    position=np.array([DYNAMIC_OBSTACLE_BASE[0], dyn_y, DYNAMIC_OBSTACLE_BASE[2]])
                )

            if golden_q_list is not None and len(golden_q_list) > 0:
                num_poses = len(golden_q_list)
                pose_idx = (step // steps_per_pose) % num_poses
                local_step = step % steps_per_pose
                prev_idx = (pose_idx - 1) % num_poses
                q_from = golden_q_list[prev_idx][: franka.num_dof]
                q_to = golden_q_list[pose_idx][: franka.num_dof]
                if local_step < interp_steps:
                    alpha = 0.5 * (1.0 - math.cos(math.pi * (local_step / float(interp_steps))))
                    q_cmd = (1.0 - alpha) * q_from + alpha * q_to
                else:
                    q_cmd = q_to
                franka.apply_action(ArticulationAction(joint_positions=q_cmd))
                if pose_idx != prev_pose_idx:
                    prev_pose_idx = pose_idx
                    if golden_goal_pos is not None:
                        if target_marker is not None:
                            target_marker.set_world_pose(position=golden_goal_pos[pose_idx].astype(np.float64))
                        print(
                            f"[vkrobo-sim] Golden IK Pose #{pose_idx + 1}/{num_poses} "
                            f"goal_xyz={np.round(golden_goal_pos[pose_idx], 4).tolist()}",
                            flush=True,
                        )

            world.step(render=(not args.headless) or (not args.disable_ros2))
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
