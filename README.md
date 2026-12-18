<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vkrobo

Pure **C++17 + Vulkan 1.3 Compute** port of NVIDIA [cuRobo](https://github.com/NVlabs/curobo) (`v0.9.0`) with **zero CUDA, zero PyTorch, and zero Warp** dependencies.

Designed for deploying cuRobo's service-robot motion generation stack on embedded SoCs (e.g., Qualcomm Dragonwing QCS8275 / Adreno A623 on Arduino VENTUNO Q) and cross-vendor Vulkan/CPU hosts.

## Highlights

- **Zero CUDA / PyTorch / Warp**: Single C++17 core (`libvkrobo`) with 27 offline-compiled GLSL 450 → SPIR-V shaders and a CPU/NEON + Vulkan hybrid backend.
- **Embedded Vulkan 1.3 Ready**: Verified on Qualcomm Dragonwing QCS8275 / Adreno A623 (Arduino VENTUNO Q) and desktop Vulkan 1.3 GPUs.
- **Multi-Language API**: Native C++17 headers, minimal C ABI (`vkrobo/c_api.h`), and a `pybind11` + NumPy/DLPack Python package (`vkrobo.*`) compatible with cuRobo `v0.9.0`.
- **Parity Verified**: 21 CTest suites, 93 `pytest` tests, and 15-domain live A/B suites validated against cuRobo `v0.9.0` (`42498cf`).

## Capabilities

| Domain | Modules |
| :--- | :--- |
| **Kinematics & Dynamics** | FK, Jacobian, RNEA/CRBA forward & backward, dual-arm / multi-tool |
| **Collision & Mapping** | Self, primitive, voxel, mesh BVH, swept collision; 3D TSDF/ESDF (`PBA3D`, `FilterDepth`) |
| **Optimization & Planning** | Multi-seed IK, B-spline TrajOpt, IPM TimeOpt, MPC, BiRRT/PRM, MPPI/STOMP/ES, `MotionPlanner` |
| **Perception & Calibration** | ICP + LM pose calibration, robot segmentation, depth filtering |

## Build, Install & Test

### Python Wheel (Zero PyTorch)

Build and install an Architecture-native Python wheel bundling `_vkrobo_native`, `libvkrobo.so`, compiled SPIR-V shaders, and robot assets:

```bash
# Build wheel (.whl) into ./dist/
pip wheel . --no-deps -w dist/

# Or build and install directly into the active Python environment
pip install .
```

- On offline / system-package environments (Docker, VENTUNO Q with system `pybind11` and `scikit-build-core`), pass `--no-build-isolation`.
- Override CMake options via `-Ccmake.define.VKROBO_ENABLE_VULKAN=OFF` for CPU-only wheels.

### C++17 Shared Library (`libvkrobo.so`) & Tests

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DVKROBO_ENABLE_VULKAN=ON \
  -DVKROBO_COMPILE_SHADERS=ON \
  -DVKROBO_BUILD_TESTS=ON \
  -DVKROBO_BUILD_PYTHON=ON

cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Install libvkrobo.so (with SOVERSION), headers, SPIR-V shaders, and find_package(vkrobo) config
cmake --install build --prefix /usr/local

# Run Python tests against the in-tree build (or directly via `pytest -v tests/python` after `pip install .`)
PYTHONPATH=python:build pytest -v tests/python
```

- CPU-only / no-Python builds: pass `-DVKROBO_ENABLE_VULKAN=OFF -DVKROBO_BUILD_PYTHON=OFF`.
- Clean release builds without golden fixtures: pass `-DVKROBO_BUILD_GOLDEN_TESTS=OFF` (`tests/golden/` and `tests/ab/` are not required at runtime).

### Docker Environment (Optional)

```bash
docker compose -f docker/compose.yaml build dev
docker compose -f docker/compose.yaml run --rm dev
```

## Quick Start

### Python (Zero PyTorch)

```python
import numpy as np
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.scene import Cuboid, Scene
from vkrobo.types import DeviceCfg, GoalToolPose, Pose

cfg = InverseKinematicsCfg.create(
    robot="franka.yml",
    scene_model=Scene(cuboid=[Cuboid(name="table", dims=[1.0, 1.0, 0.1], pose=[0, 0, -0.05, 1, 0, 0, 0])]),
    num_seeds=32,
    device_cfg=DeviceCfg(device="vulkan"),  # or "cpu"
)
ik = InverseKinematics(cfg)
goal = Pose(position=np.array([[0.4, 0.0, 0.4]], np.float32), quaternion=np.array([[1, 0, 0, 0]], np.float32))
res = ik.solve_pose(GoalToolPose.from_poses({ik.tool_frames[0]: goal}))
print("Success:", bool(res.success.item()), "Pos err (mm):", res.position_error.item() * 1000.0)
```

### C++17 (Zero Python)

```cpp
#include "vkrobo/compute_backend.h"
#include "vkrobo/robot_loader.h"

vkrobo::RobotArtifact robot;
vkrobo::UrdfLoadOptions opts;
opts.xrdf_or_yaml_path = "assets/configs/franka.yml";

std::string err;
vkrobo::load_robot_from_urdf("assets/robots/franka_description/franka_panda.urdf", opts, robot, err);
auto backend = vkrobo::create_vulkan_backend(robot, "/usr/local/share/vkrobo/shaders", false, err);

vkrobo::KinematicsOutput kin;
std::vector<float> q(robot.num_dof, 0.0f);
backend->compute_kinematics(q, /*batch_size=*/1, kin, err);
```

## Repository Layout

```text
vkrobo/       # C++17 headers/src (libvkrobo.so), 27 GLSL shaders, pybind11 bindings, C++ tests, vkrobo_ab_bench
python/       # cuRobo-compatible Python package (vkrobo.*, packaged via scikit-build-core)
examples/     # 14 ported examples (getting_started, guides, reference) + optional demos (demos/ros2_isaac_sim)
benchmarks/   # Comparative benchmark suites (moveit2/)
tests/        # pytest suites (tests/python), live A/B suite (tests/ab), optional golden fixtures (tests/golden)
assets/       # Robot URDFs, YAML/XRDF configs, bundled vkrobo_artifact_v1 artifacts
docker/       # ROS 2 Jazzy, Isaac ROS A/B, and Isaac Sim 6.2.0 Docker Compose environments
tools/        # CUDA-free offline robot artifact exporter (export_vkrobo_artifact.py)
```

## Citation & License

`vkrobo` is derived from NVIDIA cuRobo (`v0.9.0`; [Docs](https://nvlabs.github.io/curobo), [cuRoboV2-Fast Paper](https://arxiv.org/abs/2603.05493)).

- Code: [Apache-2.0 License](LICENSE) (retaining original NVIDIA cuRobo notices).
- Assets & Third-Party Notices: [LICENSE_ASSETS](LICENSE_ASSETS), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
