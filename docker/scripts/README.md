# Host Simulation & Testbench Scripts (`docker/scripts/`)

This directory holds host-only Isaac Sim 6.2.0 testbench scripts (excluded from VENTUNO Q target sync via `tools/target_sync.sh`).

## Franka Panda Testbench (`isaac_sim_franka_scene.py`)

Loads the local `curobo/content/assets/robot/franka_description/franka_panda.urdf` (zero Nucleus/network dependency), spawns static (`table`, `pillar_left`) and dynamic (`dynamic_cube`) obstacles, attaches ROS 2 Jazzy Bridge (`/clock`, `/joint_states`, `/joint_command`), and provides a deterministic 2-stage reset.

> **Important**: `nvcr.io/nvidia/isaac-sim:6.2.0` defaults its image entrypoint to `/isaac-sim/runheadless.sh`. Always override `--entrypoint /isaac-sim/python.sh` when invoking Python testbench scripts.

### Headless Smoke Test (30 steps + 2-stage reset)
```bash
VKROBO_DDS_PROFILE=fastdds_local.xml docker compose -f ws/vkrobo/docker/compose.yaml --profile sim run --rm \
  --entrypoint /isaac-sim/python.sh \
  isaac-sim \
  /workspace/vkrobo/docker/scripts/isaac_sim_franka_scene.py --headless --smoke-steps 30
```

### Persistent Resident Mode (GUI or Headless)
```bash
VKROBO_DDS_PROFILE=fastdds_local.xml docker compose -f ws/vkrobo/docker/compose.yaml --profile sim run --rm \
  --entrypoint /isaac-sim/python.sh \
  isaac-sim \
  /workspace/vkrobo/docker/scripts/isaac_sim_franka_scene.py --headless
```
