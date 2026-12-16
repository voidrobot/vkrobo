# Isaac Sim 6.2.0 Testbench Scripts

Host-only simulation and ROS 2 Bridge scripts for `vkrobo` A/B verification (excluded from VENTUNO Q target sync via `tools/target_sync.sh`).

- Place Franka Panda (`franka.yml`) Isaac Sim 6.2.0 scene scripts, obstacle/target publishers, and 2-stage reset helpers here.
- Reuse robot URDF/mesh assets from `curobo/content/` and built-in Isaac Sim 6.2.0 assets rather than duplicating large binaries.
