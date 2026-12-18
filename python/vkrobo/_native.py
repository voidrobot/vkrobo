# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Internal bridge to _vkrobo_native C++17 + Vulkan Compute extension."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from vkrobo import runtime
from vkrobo.config_io import load_yaml
from vkrobo.content import get_assets_path, get_robot_configs_path, get_scene_configs_path

try:
    from vkrobo import _vkrobo_native as native  # type: ignore[attr-defined]
except ImportError:
    try:
        import _vkrobo_native as native
    except ImportError as exc:
        raise ImportError(
            "Failed to import _vkrobo_native. Install the vkrobo wheel (pip install .) "
            "or build with -DVKROBO_BUILD_PYTHON=ON and add the build directory to PYTHONPATH."
        ) from exc

_PKG_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ARTIFACT_CACHE: dict[Tuple[str, Tuple[str, ...]], Any] = {}


def get_version() -> str:
    return str(native.version())


def get_spirv_dir() -> str:
    if runtime.spirv_dir and Path(runtime.spirv_dir).is_dir():
        return runtime.spirv_dir
    candidates = [
        _PKG_ROOT / "shaders",
        Path(native.__file__).resolve().parent / "shaders",
    ]
    d = native.default_spirv_dir()
    if d:
        candidates.append(Path(d))
    candidates.extend([
        _REPO_ROOT / "build-x86" / "shaders",
        _REPO_ROOT / "build" / "shaders",
        Path("/usr/local/share/vkrobo/shaders"),
        Path("/usr/share/vkrobo/shaders"),
    ])
    for cand in candidates:
        if cand.is_dir():
            return str(cand)
    return d


def as_f32(x: Any) -> np.ndarray:
    """Convert NumPy array, Python sequence, or DLPack tensor to contiguous float32 ndarray."""
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.float32)
    if hasattr(x, "__dlpack__"):
        return np.ascontiguousarray(np.from_dlpack(x), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def as_i32(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.int32)
    if hasattr(x, "__dlpack__"):
        return np.ascontiguousarray(np.from_dlpack(x), dtype=np.int32)
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32))


def as_u8(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return np.ascontiguousarray(x, dtype=np.uint8)
    if hasattr(x, "__dlpack__"):
        return np.ascontiguousarray(np.from_dlpack(x), dtype=np.uint8)
    return np.ascontiguousarray(np.asarray(x, dtype=np.uint8))


def resolve_robot_config_path(robot: str | Path) -> Path:
    p = Path(robot)
    if p.exists():
        return p
    cand = Path(get_robot_configs_path()) / robot
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Robot config/artifact not found: {robot}")


def resolve_scene_config_path(scene: str | Path) -> Path:
    p = Path(scene)
    if p.exists():
        return p
    cand = Path(get_scene_configs_path()) / scene
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Scene config not found: {scene}")


def _load_artifact_dir(art_dir: Path) -> Any:
    art = native.load_robot_artifact(str(art_dir))
    if (art_dir / "link_masses_com.bin").is_file() and (art_dir / "link_inertias.bin").is_file():
        native.load_robot_dynamics_extension(str(art_dir), art)
    return art


def load_robot_artifact_auto(
    robot: str | Path | Any,
    tool_frames: Optional[list[str]] = None,
    urdf_path: Optional[str | Path] = None,
) -> Any:
    """Load a RobotArtifact from pre-exported artifact dir, URDF, or cuRobo robot YAML."""
    if isinstance(robot, native.RobotArtifact):
        return robot
    if not robot:
        raise ValueError("robot must be a non-empty config name, file path, artifact dir, or RobotArtifact")

    key = (str(robot), tuple(tool_frames or ()))
    if urdf_path is None and key in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[key]

    # For built-in config names (not explicit local file paths), check convention-based
    # pre-exported artifact directory: assets/artifacts/<config_stem>/robot_data_manifest.json
    raw_path = Path(str(robot))
    if urdf_path is None and not tool_frames and not raw_path.is_file() and raw_path.parent == Path("."):
        bundled = Path(get_assets_path()) / "artifacts" / raw_path.stem
        if (bundled / "robot_data_manifest.json").is_file():
            art = _load_artifact_dir(bundled)
            _ARTIFACT_CACHE[key] = art
            return art

    p = resolve_robot_config_path(robot)
    if p.is_dir() and (p / "robot_data_manifest.json").is_file():
        art = _load_artifact_dir(p)
        _ARTIFACT_CACHE[key] = art
        return art

    if p.suffix.lower() == ".urdf":
        opts = native.UrdfLoadOptions()
        if tool_frames:
            opts.tool_frames = list(tool_frames)
        art = native.load_robot_from_urdf(str(p), opts)
        _ARTIFACT_CACHE[key] = art
        return art

    # Parse cuRobo YAML / XRDF to locate URDF and load via C++17 load_robot_from_urdf
    cfg = load_yaml(p)
    rcfg = cfg.get("robot_cfg", cfg)
    kin_cfg = rcfg.get("kinematics", rcfg)
    resolved_urdf = urdf_path
    if resolved_urdf is None:
        raw_urdf = kin_cfg.get("urdf_path")
        if not raw_urdf:
            raise ValueError(f"Robot YAML {p} does not specify kinematics.urdf_path")
        candidates = [
            Path(raw_urdf),
            p.parent / raw_urdf,
            Path(get_assets_path()) / "robots" / raw_urdf.replace("robot/", "", 1),
            Path(get_assets_path()) / raw_urdf,
        ]
        for c in candidates:
            if c.is_file():
                resolved_urdf = c
                break
        if resolved_urdf is None:
            raise FileNotFoundError(f"URDF '{raw_urdf}' referenced by {p} not found")

    opts = native.UrdfLoadOptions()
    opts.xrdf_or_yaml_path = str(p)
    if kin_cfg.get("base_link"):
        opts.base_link = str(kin_cfg["base_link"])
    if tool_frames:
        opts.tool_frames = list(tool_frames)
    elif kin_cfg.get("ee_link"):
        opts.tool_frames = [str(kin_cfg["ee_link"])]
    art = native.load_robot_from_urdf(str(resolved_urdf), opts)
    _ARTIFACT_CACHE[key] = art
    return art


def create_backend(
    artifact: Any,
    backend_kind: Optional[str] = None,
    enable_validation: Optional[bool] = None,
) -> Any:
    kind = (backend_kind or runtime.backend or "cpu").lower()
    if kind in ("vulkan", "gpu", "cuda", "cuda:0"):
        val = runtime.enable_validation if enable_validation is None else enable_validation
        return native.ComputeBackend.create_vulkan(artifact, get_spirv_dir(), bool(val))
    if kind == "cpu":
        return native.ComputeBackend.create_cpu(artifact)
    raise ValueError(f"Unsupported vkrobo backend: {kind!r} (expected 'vulkan' or 'cpu')")
