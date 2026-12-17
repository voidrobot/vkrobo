# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""vkrobo: Pure C++17 + Vulkan Compute port of NVIDIA cuRobo (zero CUDA / zero PyTorch)."""

from __future__ import annotations

from vkrobo._native import get_version

__version__: str = get_version()

__all__ = ["__version__"]
