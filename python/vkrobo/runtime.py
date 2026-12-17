# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Global runtime settings for vkrobo (API-compatible with curobo.runtime)."""

from __future__ import annotations

import os
from pathlib import Path

cache_dir: str = os.environ.get("VKROBO_CACHE_DIR", str(Path.home() / ".cache" / "vkrobo"))
backend: str = os.environ.get("VKROBO_BACKEND", "cpu")  # "vulkan" or "cpu"
spirv_dir: str = os.environ.get("VKROBO_SPIRV_DIR", "")
enable_validation: bool = os.environ.get("VKROBO_VULKAN_VALIDATION", "0") == "1"

# cuRobo compatibility flags (no-ops on Vulkan/CPU backend)
cuda_event_timers: bool = False
cuda_graph_reset: bool = False
cuda_graphs: bool = False
cuda_streams: bool = False
debug: bool = False
debug_cuda_compile: bool = False
debug_cuda_graphs: bool = False
debug_nan: bool = False
debug_timers: bool = False
debug_trajopt: bool = False
profiler: bool = False
skip_checks: bool = False
torch_compile: bool = False
torch_compile_slow: bool = False
torch_jit: bool = False

__all__ = [
    "cache_dir",
    "backend",
    "spirv_dir",
    "enable_validation",
    "cuda_event_timers",
    "cuda_graph_reset",
    "cuda_graphs",
    "cuda_streams",
    "debug",
    "debug_cuda_compile",
    "debug_cuda_graphs",
    "debug_nan",
    "debug_timers",
    "debug_trajopt",
    "profiler",
    "skip_checks",
    "torch_compile",
    "torch_compile_slow",
    "torch_jit",
]
