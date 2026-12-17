// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "bindings_common.h"

PYBIND11_MODULE(_vkrobo_native, m) {
  m.doc() = "Native C++17 + Vulkan Compute bindings for libvkrobo (zero CUDA / zero PyTorch)";
  vkrobo_py::bind_core(m);
  vkrobo_py::bind_solvers(m);
  vkrobo_py::bind_perception(m);
}
