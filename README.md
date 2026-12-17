<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vkrobo

*Pure C++17 + Vulkan Compute Port of NVIDIA cuRobo (Zero CUDA / Zero PyTorch)*

`vkrobo` (`libvkrobo`) is a standalone C++17 and Vulkan Compute port of NVIDIA [cuRobo](https://github.com/NVlabs/curobo) (`v0.9.0`), with all CUDA, PyTorch, and Warp dependencies removed. For original cuRobo algorithms, benchmarks, and background, see the [cuRobo Documentation](https://nvlabs.github.io/curobo), [Repository](https://github.com/NVlabs/curobo), and [cuRoboV2-Fast Paper](https://arxiv.org/abs/2603.05493).

---

## Overview & Purpose

NVIDIA cuRobo (`v0.9.0`) targets NVIDIA GPUs through a Python/PyTorch/CUDA/Warp stack, and its C++ runtime still depends on NVIDIA CUDA and an offline Python-to-CUBIN export pipeline.

**`vkrobo` enables cuRobo's full service-robot runtime on non-NVIDIA and embedded SoC hardware**—such as Qualcomm Dragonwing QCS8275 (Adreno A623 / Mesa Turnip) on the Arduino VENTUNO Q, as well as Intel, AMD, ARM, and NVIDIA Vulkan 1.3 devices—with **zero CUDA, zero PyTorch, and zero Warp**, while exposing both a **native C++17 API** and a **cuRobo-compatible first-class Python API** (`pybind11` + NumPy/DLPack).

### Key Design Goals

- **Zero CUDA / PyTorch / Warp**: Single C++17 core library (`libvkrobo`) with interchangeable **Vulkan Compute** (27 offline-compiled GLSL 450 → SPIR-V shaders) and **CPU reference** backends.
- **First-Class cuRobo-Compatible Python API**: Top-down `vkrobo.*` modules (`vkrobo.kinematics`, `vkrobo.inverse_kinematics`, `vkrobo.motion_planner`, `vkrobo.model_predictive_control`, `vkrobo.scene`, `vkrobo.perception`, `vkrobo.servo`, `vkrobo.types`, etc.) backed directly by `libvkrobo` via `pybind11`, using NumPy arrays by default and accepting any `__dlpack__` / `__array__` tensor.
- **Embedded Vulkan 1.3 Compatibility**: All 27 compute shaders adhere to mobile/embedded GPU limits verified on Adreno A623 (`float32` only, `<= 32 KiB` shared memory, `<= 128 MiB` SSBO, no `VK_EXT_shader_atomic_float`, no `VK_KHR_8bit_storage`).
- **Full Service-Robot Runtime Parity**: Covers kinematics (FK/Backward/Jacobian), dynamics (RNEA/CRBA forward & backward), self/primitive/voxel/mesh BVH & swept collision, 3D TSDF/ESDF mapping (`PBA3D`, `FilterDepth`, raycast pose refinement), multi-seed IK, B-spline TrajOpt, IPM TimeOpt, MPC, BiRRT, PRM, MPPI/STOMP/ES/CG/GD, `MotionPlanner`, ICP+LM pose calibration, dual-arm/multi-tool support, and runtime control utilities. Model-training workflows are out of scope.
- **Verified Numerical Parity**: Validated against immutable golden fixtures dumped from cuRobo `v0.9.0` (`42498cf`) across 21 CTest suites and 93 `pytest` tests (including all 14 ported official examples).

---

## What Changed Compared to cuRobo (`v0.9.0`)

| Aspect | Original cuRobo (`v0.9.0`) | `vkrobo` |
| :--- | :--- | :--- |
| **Compute Stack** | CUDA, PyTorch, NVIDIA Warp | Pure C++17 + Vulkan 1.3 Compute (GLSL → SPIR-V) + CPU fallback |
| **Primary Interfaces** | Python (`torch.Tensor`, CUDA) + CUDA C++ runtime | **C++17 Core (`libvkrobo`)** + **cuRobo-compatible Python (`vkrobo.*`, NumPy/DLPack)** + C ABI (`vkrobo/c_api.h`) |
| **Shader / Kernel Build** | JIT/AOT CUDA CUBIN compiled via Python (`export_robot_aot.py`) | Offline SPIR-V compilation via CMake (`glslc` or `glslangValidator`) |
| **Robot Loading** | Python YAML/URDF/XRDF loader + CUDA AOT CUBIN export | Direct C++17 URDF/YAML/XRDF loader (`load_robot_from_urdf`) **or** CUDA-free offline artifact exporter (`tools/export_vkrobo_artifact.py`) |
| **Solver Tuning** | Baked into AOT manifests or Python dataclasses | Runtime C++17 `*Config` structs & cuRobo-compatible Python `*Cfg.create(...)` factories with `v0.9.0` defaults |
| **Backend Selection** | NVIDIA CUDA GPU required (`device="cuda"`) | Runtime switch between Vulkan (`"vulkan"`) and CPU (`"cpu"`) |
| **Target Hardware** | NVIDIA discrete/Jetson GPUs | Cross-vendor Vulkan 1.3 GPUs (Adreno, Intel, AMD, NVIDIA, `llvmpipe`) and ARM64/x86_64 CPUs |
| **Training / GUI Viewers** | Included (`torch.autograd`, Viser/Rerun/OpenUSD) | Excluded from core runtime (headless runtime deployment focus) |

---

## Usage Changes & Quick Start

### 1. Build & Test (CMake instead of `pip` / `nvcc`)

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DVKROBO_ENABLE_VULKAN=ON \
  -DVKROBO_COMPILE_SHADERS=ON \
  -DVKROBO_BUILD_TESTS=ON \
  -DVKROBO_BUILD_PYTHON=ON

cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
PYTHONPATH=python:build pytest -v tests/python
```

For CPU-only builds or ARM64 cross-compilation without Python/Vulkan target sysroots, pass `-DVKROBO_ENABLE_VULKAN=OFF -DVKROBO_BUILD_PYTHON=OFF`.

Install for downstream CMake projects (`find_package(vkrobo)`):

```bash
cmake --install build --prefix /usr/local
```

### 2. Python Quick Start (cuRobo-Compatible API, Zero PyTorch)

Replace `from curobo...` with `from vkrobo...` and `torch.tensor(..., device="cuda")` with NumPy arrays:

```python
import numpy as np
from vkrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from vkrobo.scene import Cuboid, Scene
from vkrobo.types import DeviceCfg, GoalToolPose, Pose

config = InverseKinematicsCfg.create(
    robot="franka.yml",
    scene_model=Scene(cuboid=[Cuboid(name="table", dims=[1.0, 1.0, 0.1], pose=[0, 0, -0.05, 1, 0, 0, 0])]),
    num_seeds=32,
    device_cfg=DeviceCfg(device="vulkan"),  # or "cpu"
)
ik = InverseKinematics(config)
target_link = ik.tool_frames[0]
goal_pose = Pose(
    position=np.array([[0.4, 0.0, 0.4]], dtype=np.float32),
    quaternion=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),  # wxyz
)
result = ik.solve_pose(GoalToolPose.from_poses({target_link: goal_pose}))
print("Success:", bool(result.success.item()), "Error (mm):", result.position_error.item() * 1000.0)
```

All 14 ported examples live under [`examples/`](examples/) (`getting_started/`, `guides/`, `reference/`) and run headless with `--test`.

### 3. Native C++17 Quick Start (Zero Python)

Load a robot directly from URDF (+ optional YAML/XRDF) or a pre-exported `vkrobo_artifact_v1` directory (`tools/export_vkrobo_artifact.py`), then create a Vulkan or CPU backend:

```cpp
#include "vkrobo/compute_backend.h"
#include "vkrobo/motion_planner.h"
#include "vkrobo/robot_loader.h"

vkrobo::RobotArtifact robot;
vkrobo::UrdfLoadOptions opts;
opts.xrdf_or_yaml_path = "assets/configs/franka.yml";

std::string err;
vkrobo::load_robot_from_urdf("assets/robots/franka_description/franka_panda.urdf", opts, robot, err);

auto backend = vkrobo::create_vulkan_backend(
    robot, "/usr/local/share/vkrobo/shaders", /*enable_validation=*/false, err);

vkrobo::KinematicsOutput kin;
std::vector<float> q(robot.num_dof, 0.0f);
backend->compute_kinematics(q, /*batch_size=*/1, kin, err);
```

### 4. ROS 2 Bridge & Docker Environments

- **ROS 2 Bridge (`ros2_bridge/`)**: Standalone ROS 2 Jazzy C++ nodes (`vkrobo_ros2_e2e_node.cpp`, `vkrobo_ros2_showcase_demo.cpp`) without Isaac ROS CUDA dependencies.
- **Docker (`docker/compose.yaml`)**: Isolated development (`vkrobo-dev:jazzy`), reference A/B comparison (`vkrobo-isaac-ros:jazzy`), and Isaac Sim 6.2.0 simulation containers with separate local/LAN FastDDS profiles (`docker/config/`).

---

## Repository Layout

```text
vkrobo/
├── include/vkrobo/   # Public C++17 headers and C ABI (c_api.h)
├── src/              # C++17 solvers, CPU/Vulkan backends, loaders, perception, control utilities
├── shaders/          # 27 GLSL 450 Vulkan Compute shaders (compiled offline to SPIR-V)
├── python_bindings/  # pybind11 native extension (_vkrobo_native)
├── tests/            # 22 C++ unit, golden-fixture, legacy-parity, and config-override test suites
└── tools/            # A/B benchmark CLI (vkrobo_ab_bench.cpp)
python/
├── vkrobo/           # cuRobo-compatible Top-Down Python package (22 public modules, zero PyTorch)
└── vkrobo_py.py      # Minimal ctypes C ABI wrapper
examples/             # 14 ported official cuRobo examples (getting_started, guides, reference)
tests/
├── ab/               # 15-domain Python live A/B E2E suite (curobo CUDA vs vkrobo Vulkan / CPU vs Vulkan)
├── golden/           # Optional offline cuRobo v0.9.0 golden fixtures (gated by -DVKROBO_BUILD_GOLDEN_TESTS=ON)
└── python/           # 9 pytest suites (93 tests covering all 14 examples & CPU/Vulkan parity)
assets/               # Robot descriptions, bundled artifacts (assets/artifacts/), YAML/XRDF & scene configs
docker/               # ROS 2 Jazzy / Isaac Sim Dockerfiles, compose.yaml, FastDDS configs
ros2_bridge/          # ROS 2 Jazzy E2E and showcase nodes
tools/                # CUDA-free offline robot artifact exporter (export_vkrobo_artifact.py)
```

> **Note on verification directories (`tests/golden/`, `tests/ab/`)**: Product builds (`libvkrobo`, `_vkrobo_native`, `python/vkrobo/`, and 12 C++ unit tests) resolve robot artifacts solely from `assets/artifacts/` and have zero dependency on `tests/golden/` or `tests/ab/`. For clean release builds without parity fixtures, remove `tests/golden/` and `tests/ab/` and configure with `-DVKROBO_BUILD_GOLDEN_TESTS=OFF`.

---

## Citation

`vkrobo` is derived from NVIDIA cuRobo (`v0.9.0`). If you use this library in research, please cite the cuRoboV2-Fast paper:

```bibtex
@misc{curobo_v2_fast,
      title={cuRoboV2-Fast: Fast Torque-Limited Collision-Free Motion Planning},
      author={Balakumar Sundaralingam and Adithyavairavan Murali and Stan Birchfield},
      year={2026},
      url={https://research.nvidia.com/labs/lpr/curobov2-fast/}
}
```

---

## License & Third-Party Notices

- `vkrobo` is released under the [Apache-2.0 License](LICENSE), retaining original NVIDIA cuRobo copyright notices.
- Bundled robot assets are governed by their respective licenses; see [LICENSE_ASSETS](LICENSE_ASSETS).
- Third-party dependency licenses and attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
