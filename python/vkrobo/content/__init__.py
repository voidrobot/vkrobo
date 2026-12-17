# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Bundled asset and configuration path helpers (compatible with curobo.content)."""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]


def get_assets_path() -> str:
    return str(_REPO_ROOT / "assets")


def get_robot_configs_path() -> str:
    return str(_REPO_ROOT / "assets" / "configs")


def get_world_configs_path() -> str:
    return str(_REPO_ROOT / "assets" / "configs" / "scene")


def get_scene_configs_path() -> str:
    return get_world_configs_path()


__all__ = [
    "get_assets_path",
    "get_robot_configs_path",
    "get_scene_configs_path",
    "get_world_configs_path",
]
