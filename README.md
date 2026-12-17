<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# vkrobo

*Pure C++17 + Vulkan Compute Robot Motion Generation Library*

`vkrobo` (`libvkrobo`) is a standalone C++17 and Vulkan Compute port of NVIDIA [cuRobo](https://github.com/NVlabs/curobo) (`v0.9.0`), with all CUDA, PyTorch, and Warp dependencies removed. For upstream cuRobo algorithms, benchmarks, and background, see the [cuRobo Documentation](https://nvlabs.github.io/curobo), [Repository](https://github.com/NVlabs/curobo), and [cuRoboV2-Fast Paper](https://arxiv.org/abs/2603.05493).

---

## Overview & Purpose

Upstream cuRobo targets NVIDIA GPUs through a Python/PyTorch/CUDA/Warp stack. While its C++ runtime (`cpp_runtime`) reduces Python overhead, it still requires NVIDIA CUDA and an offline Python-to-CUBIN AOT export pipeline.

**`vkrobo` exists to deploy cuRobo's full robot runtime on non-NVIDIA and embedded SoC hardware**—such as Qualcomm Dragonwing QCS8275 (Adreno A623 / Mesa Turnip) on the Arduino VENTUNO Q, as well as Intel, AMD, ARM, and NVIDIA Vulkan 1.3 devices—with zero CUDA, zero PyTorch, and zero Python runtime dependency.

### Key Design Goals

- **Zero CUDA / PyTorch / Warp**: Single C++17 shared library (`libvkrobo`) with interchangeable **Vulkan Compute** (27 offline-compiled GLSL 450 → SPIR-V shaders) and **CPU reference** backends.
- **Embedded Vulkan 1.3 Compatibility**: All compute shaders adhere to mobile/embedded GPU limits verified on Adreno A623 (`float32` only, `<= 32 KiB` shared memory, `<= 128 MiB` SSBO, no `VK_EXT_shader_atomic_float`, no `VK_KHR_8bit_storage`).
- **Full Service-Robot Runtime Parity**: Covers kinematics (FK/Backward/Jacobian), dynamics (RNEA/CRBA forward & backward), self/primitive/voxel/mesh BVH & swept collision, 3D TSDF/ESDF mapping (`PBA3D`, `FilterDepth`, raycast pose refinement), multi-seed IK, B-spline TrajOpt, IPM TimeOpt, MPC, BiRRT, PRM, MPPI/STOMP/ES/CG/GD, `MotionPlanner`, ICP+LM pose calibration, dual-arm/multi-tool support, and runtime control utilities (`JointTargetServo`, `MotionRetargeter`, `RobotSegmenter`, `JointStateFilter`, `TrajectoryExecutionManager`, `MorphIt`). Model-training workflows are intentionally out of scope.
- **Numerical Parity Verification**: Verified against immutable golden fixtures dumped from upstream cuRobo `v0.9.0` (`42498cf`) across 21 CTest suites.

---

## What Changed Compared to cuRobo

| Aspect | Upstream cuRobo (`v0.9.0`) | `vkrobo` |
| :--- | :--- | :--- |
| **Compute Stack** | CUDA, PyTorch, NVIDIA Warp | Pure C++17 + Vulkan 1.3 Compute (GLSL → SPIR-V) + CPU fallback |
| **Primary Interface** | Python-first (`torch.Tensor`) + CUDA-backed C++ runtime | C++17 native API (`libvkrobo`) + C ABI (`vkrobo/c_api.h`) + optional torch-free NumPy/DLPack wrapper |
| **Shader / Kernel Build** | JIT/AOT CUDA CUBIN compiled via Python (`export_robot_aot.py`) | Offline SPIR-V compilation via CMake (`glslc` or `glslangValidator`) |
| **Robot Loading** | Python YAML/URDF/XRDF loader + CUDA AOT artifact export | Direct C++17 URDF/YAML/XRDF loader (`load_robot_from_urdf`) **or** CUDA-free offline artifact exporter (`tools/export_vkrobo_artifact.py`) |
| **Solver Tuning** | Baked into AOT manifests or Python config dataclasses | Exposed directly on runtime C++17 `*Config` structs (`InverseKinematicsConfig`, `TrajectoryOptimizationConfig`, `MpcConfig`, `RrtConfig`, `MotionPlanningConfig`, etc.) with `v0.9.0` defaults |
| **Backend Selection** | NVIDIA CUDA GPU required | Runtime switch between `BackendKind::kVulkan` and `BackendKind::kCpu` |
| **Target Hardware** | NVIDIA discrete/Jetson GPUs | Cross-vendor Vulkan 1.3 GPUs (Adreno, Intel, AMD, NVIDIA, `llvmpipe`) and ARM64/x86_64 CPUs |
| **Training Workflows** | Included | Excluded (inference/runtime deployment only) |

---

## Usage Changes & Quick Start

### 1. Build & Install (CMake instead of `pip` / `nvcc`)

Upstream cuRobo builds CUDA extensions via `pip` and `nvcc`. `vkrobo` builds with standard CMake 3.22+, a C++17 compiler, Vulkan headers/loader, and `glslc` (or `glslangValidator`):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DVKROBO_ENABLE_VULKAN=ON \
  -DVKROBO_COMPILE_SHADERS=ON \
  -DVKROBO_BUILD_TESTS=ON

cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Install and consume from downstream CMake projects via `find_package(vkrobo)`:

```bash
cmake --install build --prefix /usr/local
```

```cmake
find_package(vkrobo REQUIRED)
target_link_libraries(my_app PRIVATE vkrobo::vkrobo)
```

For CPU-only builds (or ARM64 cross-compilation without a target Vulkan sysroot), pass `-DVKROBO_ENABLE_VULKAN=OFF`.

### 2. Loading a Robot (No CUDA AOT Pipeline Required)

In cuRobo, C++ deployment required running a CUDA-dependent Python exporter to emit CUBINs and manifests. In `vkrobo`, you have two CUDA-free paths:

**Option A — Load URDF (+ optional YAML/XRDF) directly in C++17 (zero Python):**

```cpp
#include "vkrobo/compute_backend.h"
#include "vkrobo/robot_loader.h"

vkrobo::RobotArtifact robot;
vkrobo::UrdfLoadOptions opts;
opts.xrdf_or_yaml_path = "assets/configs/franka.yml";

std::string err;
if (!vkrobo::load_robot_from_urdf("assets/robots/franka_description/franka_panda.urdf", opts, robot, err)) {
  // handle error
}
```

**Option B — Export a portable `vkrobo_artifact_v1` directory offline (CUDA-free Python CLI) and load it in C++:**

```bash
python3 tools/export_vkrobo_artifact.py \
  --robot-yaml assets/configs/franka.yml \
  --out ./franka_artifact
```

```cpp
#include "vkrobo/artifact.h"

vkrobo::RobotArtifact robot;
std::string err;
vkrobo::load_robot_artifact("./franka_artifact", robot, err);
```

### 3. Selecting CPU vs. Vulkan Backend & Running Solvers

Instead of managing PyTorch CUDA tensors and streams, create a `ComputeBackend` once and pass it to solvers (`InverseKinematics`, `TrajectoryOptimizer`, `MpcController`, `RrtPlanner`, `MotionPlanner`, etc.):

```cpp
#include "vkrobo/compute_backend.h"
#include "vkrobo/motion_planner.h"

std::string err;
// Use Vulkan Compute (with compiled SPIR-V directory), or create_cpu_backend(robot)
auto backend = vkrobo::create_vulkan_backend(
    robot, "/usr/local/share/vkrobo/shaders", /*enable_validation=*/false, err);

vkrobo::KinematicsOutput kin;
std::vector<float> q(robot.num_dof, 0.0f);
backend->compute_kinematics(q, /*batch_size=*/1, kin, err);

// Runtime-configurable solver parameters (no AOT re-export needed)
vkrobo::MotionPlanningConfig cfg;
cfg.rrt.max_nodes_per_tree = 4096;
cfg.trajectory_optimization.timeopt_max_iterations = 60;
```

### 4. C ABI & Torch-Free Python Wrapper

If you need Python scripting without installing PyTorch or CUDA, use [`python/vkrobo_py.py`](python/vkrobo_py.py), which wraps [`vkrobo/include/vkrobo/c_api.h`](vkrobo/include/vkrobo/c_api.h) via `ctypes` and accepts NumPy arrays or any `__dlpack__` buffer:

```python
import numpy as np
from python.vkrobo_py import VkroboRobot

robot = VkroboRobot(
    lib_path="build/libvkrobo.so",
    artifact_dir="./franka_artifact",
    spirv_dir="build/shaders",
    backend=VkroboRobot.BACKEND_VULKAN,  # or VkroboRobot.BACKEND_CPU
)
q = np.zeros((1, 1, robot.info.num_dof), dtype=np.float32)
pos, quat_wxyz, jac = robot.compute_kinematics(q)
robot.close()
```

### 5. ROS 2 Bridge & Docker Environments

- **ROS 2 Bridge (`ros2_bridge/`)**: Standalone ROS 2 Jazzy C++ nodes (`vkrobo_ros2_e2e_node.cpp`, `vkrobo_ros2_showcase_demo.cpp`) for closed-loop planning/MPC integration without Isaac ROS CUDA dependencies.
- **Docker (`docker/compose.yaml`)**: Isolated development (`vkrobo-dev:jazzy`), upstream A/B comparison (`vkrobo-isaac-ros:jazzy`), and Isaac Sim 6.2.0 simulation containers with separate local/LAN FastDDS profiles (`docker/config/`).

---

## Repository Layout

```text
vkrobo/
├── include/vkrobo/   # Public C++17 headers and C ABI (c_api.h)
├── src/              # C++17 solvers, CPU/Vulkan backends, loaders, perception, control utilities
├── shaders/          # 27 GLSL 450 Vulkan Compute shaders (compiled offline to SPIR-V)
├── tests/            # 22 unit, golden-fixture, legacy-parity, and config-override test suites
└── tools/            # A/B benchmark CLI (vkrobo_ab_bench.cpp)
assets/               # Robot descriptions and YAML/XRDF configurations
docker/               # ROS 2 Jazzy / Isaac Sim Dockerfiles, compose.yaml, FastDDS configs
python/               # Lightweight torch-free ctypes + NumPy/DLPack wrapper (vkrobo_py.py)
ros2_bridge/          # ROS 2 Jazzy E2E and showcase nodes
tests/golden/         # Immutable upstream cuRobo v0.9.0 reference golden fixtures
tools/                # CUDA-free offline robot artifact exporter (export_vkrobo_artifact.py)
```

---

## Citation

`vkrobo` is derived from NVIDIA cuRobo (`v0.9.0`). If you use this library in research, please cite the upstream cuRoboV2-Fast paper:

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

- `vkrobo` is released under the [Apache-2.0 License](LICENSE), retaining upstream NVIDIA cuRobo copyright notices.
- Bundled robot assets are governed by their respective licenses; see [LICENSE_ASSETS](LICENSE_ASSETS).
- Third-party dependency licenses and attributions are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
