# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""YAML / path configuration I/O helpers (API-compatible with curobo.config_io)."""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

import yaml


def join_path(path1: str | Path, path2: str | Path) -> str:
    if os.path.isabs(str(path2)):
        return str(path2)
    return os.path.join(str(path1), str(path2))


def file_exists(path: str | Path) -> bool:
    return Path(path).is_file()


def get_filename(path: str | Path, remove_extension: bool = False) -> str:
    p = Path(path)
    return p.stem if remove_extension else p.name


def get_path_of_dir(path: str | Path) -> str:
    return str(Path(path).parent)


def get_files_from_dir(directory: str | Path, extension: List[str] | str | None = None,
                       contains: str | None = None) -> List[str]:
    d = Path(directory)
    if not d.is_dir():
        return []
    exts = [extension] if isinstance(extension, str) else (extension or [])
    out: List[str] = []
    for f in sorted(d.iterdir()):
        if not f.is_file():
            continue
        if exts and not any(f.name.endswith(e) for e in exts):
            continue
        if contains and contains not in f.name:
            continue
        out.append(f.name)
    return out


def is_file_xrdf(file_path: str | Path) -> bool:
    p = str(file_path).lower()
    if p.endswith(".xrdf"):
        return True
    if Path(file_path).is_file():
        data = load_yaml(file_path)
        if isinstance(data, dict) and data.get("format") == "xrdf":
            return True
    return False


def load_yaml(file_path: str | Path) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {} if data is None else data


def write_yaml(data: Dict[str, Any], file_path: str | Path) -> None:
    p = Path(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def copy_file_to_path(src: str | Path, dst: str | Path) -> str:
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst_p))
    return str(dst_p)


def merge_dict_a_into_b(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(b)
    for k, v in a.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_dict_a_into_b(v, out[k])
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_config(cfg: str | Path | Dict[str, Any], search_dir: str | Path | None = None) -> Dict[str, Any]:
    if isinstance(cfg, dict):
        return copy.deepcopy(cfg)
    p = Path(cfg)
    if not p.is_file() and search_dir is not None:
        cand = Path(search_dir) / cfg
        if cand.is_file():
            p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg}")
    return load_yaml(p)


__all__ = [
    "copy_file_to_path",
    "file_exists",
    "get_filename",
    "get_files_from_dir",
    "get_path_of_dir",
    "is_file_xrdf",
    "join_path",
    "load_yaml",
    "merge_dict_a_into_b",
    "resolve_config",
    "write_yaml",
]
