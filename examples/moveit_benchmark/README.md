# MoveIt 2 vs `vkrobo` Same-Problem A/B Benchmark (`S1–S4`)

Compares `apt`-installed ROS 2 Jazzy MoveIt 2 (`OMPL RRTConnect + TOTG`) against `vkrobo` on Arduino VENTUNO Q (`Qualcomm Dragonwing QCS8275`) using identical scenarios (`scenarios.py`) and a shared host Isaac Sim 6.2.0 referee gateway (`host_referee_gateway.py`).

## Scenarios

- **S1 (`S1_static_wall`)**: Table + center divider wall, 6 consecutive cross-wall motions.
- **S2 (`S2_cluttered_multi`)**: Table + 5 obstacles (pillars, top bar, front box), 8 cluttered tasks.
- **S3 (`S3_dynamic_avoidance`)**: Moving obstacle oscillating across the workspace (80 steps, `2.0 s`, `1.5 rad/s` cap): MoveIt 2 per-step OMPL replanning vs `vkrobo` real-time MPC (in-place pose update) + `JointTargetServo`.
- **S4 (`S4_depth_mapping`)**: Identical synthetic RGB-D frame (`160x120`, `0.04 m` voxel resolution): MoveIt 2 3D voxel occupancy scene update + OMPL vs `vkrobo` `Mapper` (TSDF/ESDF) + `MotionPlanner`.
- **S5 (`S5_pose_cluttered_ik`)**: 8 cluttered 6-DoF `panda_hand` pose goals: MoveIt 2 KDL IK + OMPL vs `vkrobo` 32-seed collision-aware IK + TrajOpt + TimeOpt.
- **S6 (`S6_highres_depth_esdf`)**: High-resolution synthetic RGB-D (`320x240`, `0.02 m` voxels, 3 large blocks): MoveIt 2 dense voxel occupancy update + OMPL vs `vkrobo` `Mapper` (2 cm ESDF) + `MotionPlanner`.

## Execution

1. On host PC, start Isaac Sim 6.2.0 (`ws/vkrobo/docker/compose.yaml`) and `host_referee_gateway.py` inside `vkrobo-dev:jazzy`.
2. On VENTUNO Q, run:
   ```bash
   source /opt/ros/jazzy/setup.bash
   python3 examples/moveit_benchmark/run_moveit_bench.py --host-ip <HOST_IP> --out /tmp/moveit_bench.json
   PYTHONPATH=build-arm64-native:python python3 examples/moveit_benchmark/run_vkrobo_bench.py --host-ip <HOST_IP> --out /tmp/vkrobo_bench.json
   python3 examples/moveit_benchmark/compare_results.py --moveit /tmp/moveit_bench.json --vkrobo /tmp/vkrobo_bench.json
   ```
