# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Bundled asset and configuration path helpers (compatible with curobo.content)."""

from __future__ import annotations

from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_assets_dir() -> Path:
    pkg_assets = _PKG_ROOT / "assets"
    if pkg_assets.is_dir():
        return pkg_assets
    return _REPO_ROOT / "assets"


def get_assets_path() -> str:
    return str(_resolve_assets_dir())


def get_robot_configs_path() -> str:
    return str(_resolve_assets_dir() / "configs")


def get_world_configs_path() -> str:
    return str(_resolve_assets_dir() / "configs" / "scene")


def get_scene_configs_path() -> str:
    return get_world_configs_path()


__all__ = [
    "get_assets_path",
    "get_robot_configs_path",
    "get_scene_configs_path",
    "get_world_configs_path",
]
