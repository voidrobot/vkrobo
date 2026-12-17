# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Version & torch-free import tests (1:1 port of test_curobo_version.py)."""

from __future__ import annotations

import sys

import vkrobo


def test_version_semver() -> None:
    parts = vkrobo.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_zero_torch_dependency() -> None:
    assert "torch" not in sys.modules, "vkrobo must not import PyTorch"
