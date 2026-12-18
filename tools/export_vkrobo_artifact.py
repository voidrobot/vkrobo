#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-free, PyTorch-free offline robot artifact exporter for libvkrobo.

Parses a cuRobo robot YAML + URDF (and optional lbfgs_mpc.yml) using only
Python stdlib, PyYAML, and NumPy, and emits:
  - vkrobo_artifact_v1 (robot_data_manifest.json + 18 binary tensors)
  - Dynamics & limits extension (6 binary tensors for TrajectoryOptimizer/RNEA)
  - mpc_cost_weights.f32 (19 float32 MPC cost weights)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml

JOINT_FIXED = -1
JOINT_X_PRISMATIC = 0
JOINT_Y_PRISMATIC = 1
JOINT_Z_PRISMATIC = 2
JOINT_X_REVOLUTE = 3
JOINT_Y_REVOLUTE = 4
JOINT_Z_REVOLUTE = 5


def save_bin(out_dir: Path, name: str, arr: np.ndarray) -> dict[str, Any]:
    arr_c = np.ascontiguousarray(arr)
    file_name = f"{name}.bin"
    raw = arr_c.tobytes()
    (out_dir / file_name).write_bytes(raw)
    return {
        "file": file_name,
        "dtype": str(arr_c.dtype),
        "shape": list(arr_c.shape),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def quat_wxyz_to_matrix(q: list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 0.0:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(rot: np.ndarray, trans: list[float] | np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(trans, dtype=np.float64)
    return t


def joint_motion_transform(jtype: int, val: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if jtype == JOINT_X_PRISMATIC:
        t[0, 3] = val
    elif jtype == JOINT_Y_PRISMATIC:
        t[1, 3] = val
    elif jtype == JOINT_Z_PRISMATIC:
        t[2, 3] = val
    elif jtype == JOINT_X_REVOLUTE:
        t[:3, :3] = rpy_to_matrix(val, 0.0, 0.0)
    elif jtype == JOINT_Y_REVOLUTE:
        t[:3, :3] = rpy_to_matrix(0.0, val, 0.0)
    elif jtype == JOINT_Z_REVOLUTE:
        t[:3, :3] = rpy_to_matrix(0.0, 0.0, val)
    return t


def parse_vec(text: str | None, default: list[float]) -> list[float]:
    if not text:
        return list(default)
    return [float(x) for x in text.strip().split()]


def parse_urdf(urdf_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links: dict[str, dict[str, Any]] = {}
    for el in root.findall("link"):
        name = el.attrib["name"]
        # cuRobo URDF parser default for massless/no-inertial links: mass=0.01, diag(I)=1e-4
        mass = 0.01
        com = [0.0, 0.0, 0.0]
        inertia = [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0]  # ixx, iyy, izz, ixy, ixz, iyz
        inert_el = el.find("inertial")
        if inert_el is not None:
            m_el = inert_el.find("mass")
            if m_el is not None and "value" in m_el.attrib:
                mass = float(m_el.attrib["value"])
            orig_el = inert_el.find("origin")
            rpy = [0.0, 0.0, 0.0]
            if orig_el is not None:
                com = parse_vec(orig_el.attrib.get("xyz"), [0.0, 0.0, 0.0])
                rpy = parse_vec(orig_el.attrib.get("rpy"), [0.0, 0.0, 0.0])
            i_el = inert_el.find("inertia")
            if i_el is not None:
                ixx = float(i_el.attrib.get("ixx", 0.0))
                iyy = float(i_el.attrib.get("iyy", 0.0))
                izz = float(i_el.attrib.get("izz", 0.0))
                ixy = float(i_el.attrib.get("ixy", 0.0))
                ixz = float(i_el.attrib.get("ixz", 0.0))
                iyz = float(i_el.attrib.get("iyz", 0.0))
                mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
                if any(abs(v) > 1e-12 for v in rpy):
                    r = rpy_to_matrix(rpy[0], rpy[1], rpy[2])
                    mat = r @ mat @ r.T
                inertia = [mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]]
        links[name] = {"name": name, "mass": mass, "com": com, "inertia": inertia}

    joints: dict[str, dict[str, Any]] = {}
    for el in root.findall("joint"):
        name = el.attrib["name"]
        jtype_str = el.attrib.get("type", "fixed").lower()
        parent_el = el.find("parent")
        child_el = el.find("child")
        if parent_el is None or child_el is None or "link" not in parent_el.attrib or "link" not in child_el.attrib:
            raise ValueError(f"URDF joint '{name}' is missing valid <parent>/<child> link attribute")
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        orig_el = el.find("origin")
        xyz = parse_vec(orig_el.attrib.get("xyz") if orig_el is not None else None, [0.0, 0.0, 0.0])
        rpy = parse_vec(orig_el.attrib.get("rpy") if orig_el is not None else None, [0.0, 0.0, 0.0])
        axis_el = el.find("axis")
        axis = parse_vec(axis_el.attrib.get("xyz") if axis_el is not None else None, [1.0, 0.0, 0.0])
        lim_el = el.find("limit")
        lower = float(lim_el.attrib.get("lower", -math.pi)) if lim_el is not None else -math.pi
        upper = float(lim_el.attrib.get("upper", math.pi)) if lim_el is not None else math.pi
        velocity = float(lim_el.attrib.get("velocity", 2.0)) if lim_el is not None else 2.0
        effort = float(lim_el.attrib.get("effort", 100.0)) if lim_el is not None else 100.0
        if jtype_str == "continuous":
            lower, upper = -2.0 * math.pi, 2.0 * math.pi
        mimic_el = el.find("mimic")
        mimic = None
        if mimic_el is not None:
            mimic = {
                "joint": mimic_el.attrib["joint"],
                "multiplier": float(mimic_el.attrib.get("multiplier", 1.0)),
                "offset": float(mimic_el.attrib.get("offset", 0.0)),
            }
        joints[name] = {
            "name": name,
            "type": jtype_str,
            "parent": parent,
            "child": child,
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
            "lower": lower,
            "upper": upper,
            "velocity": velocity,
            "effort": effort,
            "mimic": mimic,
        }
    return links, joints


def classify_joint_axis(jtype_str: str, axis: list[float]) -> tuple[int, float]:
    if jtype_str == "fixed":
        return JOINT_FIXED, 1.0
    ax = np.asarray(axis, dtype=np.float64)
    idx = int(np.argmax(np.abs(ax)))
    sign = 1.0 if ax[idx] >= 0.0 else -1.0
    if jtype_str == "prismatic":
        return JOINT_X_PRISMATIC + idx, sign
    if jtype_str in ("revolute", "continuous"):
        return JOINT_X_REVOLUTE + idx, sign
    raise ValueError(f"Unsupported URDF joint type: {jtype_str}")


def resolve_urdf_path(robot_yaml: Path, urdf_rel: str, asset_root: Path | None) -> Path:
    candidates = [Path(urdf_rel)]
    if asset_root is not None:
        candidates.append(asset_root / urdf_rel)
        if urdf_rel.startswith("robot/"):
            candidates.append(asset_root / urdf_rel[len("robot/"):])
    # Relative to YAML directory and cuRobo content root
    candidates.append(robot_yaml.parent / urdf_rel)
    for up in robot_yaml.parents:
        candidates.append(up / "assets" / urdf_rel)
        if urdf_rel.startswith("robot/"):
            candidates.append(up / "assets" / "robots" / urdf_rel[len("robot/"):])
            candidates.append(up / "assets" / urdf_rel)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Could not locate URDF '{urdf_rel}' from {robot_yaml}")


def load_collision_spheres(kin_cfg: dict[str, Any], robot_yaml: Path) -> dict[str, list[dict[str, Any]]]:
    cs = kin_cfg.get("collision_spheres")
    if isinstance(cs, dict):
        return cs
    if isinstance(cs, str):
        for base in [robot_yaml.parent, *robot_yaml.parents]:
            p = base / cs
            if p.is_file():
                data = yaml.safe_load(p.read_text())
                return data.get("collision_spheres", data)
            p2 = base / "configs/robot" / cs
            if p2.is_file():
                data = yaml.safe_load(p2.read_text())
                return data.get("collision_spheres", data)
        raise FileNotFoundError(f"Could not locate collision_spheres file '{cs}'")
    return {}


def export_mpc_weights_binary(out_dir: Path, mpc_yaml: Path | None) -> None:
    if mpc_yaml is not None and mpc_yaml.is_file():
        cfg = yaml.safe_load(mpc_yaml.read_bytes())["rollout"]
        cost = cfg["cost_cfg"]["cspace_cfg"]
        coll = cfg["constraint_cfg"]
        world = coll["scene_collision_cfg"]
        if not world.get("use_sweep") or not world.get("use_sweep_kernel"):
            raise ValueError("Native MPC requires swept collision checking")
        if cost.get("retime_weights") or not cost.get("retime_regularization_weights"):
            raise ValueError("Native MPC requires unscaled bounds and dt-normalized regularization")
        values = (
            cost["weight"]
            + cost["activation_distance"]
            + cost["squared_l2_regularization_weight"]
            + [
                cost["cspace_target_weight"],
                cost["cspace_non_terminal_weight_factor"],
                world["weight"],
                coll["self_collision_cfg"]["weight"],
            ]
        )
    else:
        values = [
            1000.0, 1000.0, 1000.0, 100.0, 0.0,
            0.01, 0.01, 0.01, 0.01, 0.01,
            0.01, 10000.0, 10.0, 0.0, 0.0,
            1000.0, 0.0, 10000.0, 100000.0,
        ]
    if len(values) != 19 or any(not math.isfinite(float(x)) or float(x) < 0.0 for x in values):
        raise ValueError("Invalid MPC cost weights")
    (out_dir / "mpc_cost_weights.f32").write_bytes(struct.pack("<19f", *[float(x) for x in values]))


def export_robot_artifact(
    robot_yaml: Path,
    out_dir: Path,
    urdf_override: Path | None = None,
    asset_root: Path | None = None,
    mpc_yaml: Path | None = None,
) -> dict[str, Any]:
    raw_cfg = yaml.safe_load(robot_yaml.read_text())
    kin_cfg = raw_cfg["robot_cfg"]["kinematics"]
    urdf_path = urdf_override.resolve() if urdf_override is not None else resolve_urdf_path(
        robot_yaml, kin_cfg["urdf_path"], asset_root
    )

    urdf_links, urdf_joints = parse_urdf(urdf_path)

    # Inject extra_links (e.g., attached_object)
    extra_links = kin_cfg.get("extra_links") or {}
    for lname, spec in extra_links.items():
        if lname not in urdf_links:
            urdf_links[lname] = {
                "name": lname,
                "mass": 0.01,
                "com": [0.0, 0.0, 0.0],
                "inertia": [1.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0, 0.0],
            }
        ft = spec.get("fixed_transform", [0, 0, 0, 1, 0, 0, 0])
        jname = spec.get("joint_name", f"{lname}_joint")
        urdf_joints[jname] = {
            "name": jname,
            "type": "fixed",
            "parent": spec["parent_link_name"],
            "child": lname,
            "xyz": [float(ft[0]), float(ft[1]), float(ft[2])],
            "rpy": None,
            "quat_wxyz": [float(ft[3]), float(ft[4]), float(ft[5]), float(ft[6])],
            "axis": [1.0, 0.0, 0.0],
            "lower": 0.0,
            "upper": 0.0,
            "velocity": 0.0,
            "effort": 0.0,
            "mimic": None,
        }

    base_link = kin_cfg["base_link"]
    tool_frames = list(kin_cfg.get("tool_frames") or [kin_cfg["ee_link"]])
    lock_joints: dict[str, float] = {k: float(v) for k, v in (kin_cfg.get("lock_joints") or {}).items()}
    cspace = kin_cfg.get("cspace") or {}
    cspace_joint_names = list(cspace.get("joint_names") or [])
    cspace_default_pos = list(cspace.get("default_joint_position") or cspace.get("retract_config") or [])
    max_acc_scalar = float(cspace.get("max_acceleration", 15.0))
    max_jerk_scalar = float(cspace.get("max_jerk", 500.0))

    # Build child and parent maps from URDF + extra_links
    children_of: dict[str, list[dict[str, Any]]] = {}
    parent_of_raw: dict[str, str] = {}
    for j in urdf_joints.values():
        children_of.setdefault(j["parent"], []).append(j)
        parent_of_raw[j["child"]] = j["parent"]

    # Prune unused leaf fixed links to match cuRobo's active kinematic subtree
    coll_link_set = set(kin_cfg.get("collision_link_names") or [])
    active_set_hint = set(cspace_joint_names) - set(lock_joints.keys())
    seed_links: set[str] = {base_link} | set(tool_frames) | coll_link_set | set(extra_links.keys())
    for j in urdf_joints.values():
        if j["type"] != "fixed" and j["name"] not in lock_joints and (
            not cspace_joint_names or j["name"] in active_set_hint
        ):
            seed_links.add(j["child"])
    needed_links: set[str] = set()
    for ln in seed_links:
        cur = ln
        while cur and cur not in needed_links:
            needed_links.add(cur)
            if cur == base_link:
                break
            cur = parent_of_raw.get(cur, "")

    # Topological BFS order starting at base_link (pruned to needed_links)
    link_names: list[str] = [base_link]
    link_index: dict[str, int] = {base_link: 0}
    parent_joint_of: dict[str, dict[str, Any] | None] = {base_link: None}
    queue = [base_link]
    while queue:
        cur = queue.pop(0)
        for j in children_of.get(cur, []):
            ch = j["child"]
            if ch in needed_links and ch not in link_index:
                link_index[ch] = len(link_names)
                link_names.append(ch)
                parent_joint_of[ch] = j
                queue.append(ch)

    # Active joint list (respecting cspace.joint_names order, excluding lock_joints & mimic joints)
    active_joint_names: list[str] = []
    if cspace_joint_names:
        for jn in cspace_joint_names:
            if jn in lock_joints:
                continue
            jnt = urdf_joints.get(jn)
            if jnt is None or jnt["type"] == "fixed" or jnt["mimic"] is not None:
                continue
            active_joint_names.append(jn)
    else:
        for ln in link_names[1:]:
            jnt = parent_joint_of[ln]
            if jnt is not None and jnt["type"] != "fixed" and jnt["name"] not in lock_joints and jnt["mimic"] is None:
                active_joint_names.append(jnt["name"])

    active_joint_idx = {jn: i for i, jn in enumerate(active_joint_names)}
    L = len(link_names)
    D = len(active_joint_names)
    T = len(tool_frames)
    W = (L + 31) // 32

    fixed_transforms = np.zeros((L, 12), dtype=np.float32)
    joint_map_type = np.full((L,), JOINT_FIXED, dtype=np.int32)
    joint_map = np.full((L,), -1, dtype=np.int32)
    link_map = np.zeros((L,), dtype=np.int32)
    joint_offset_map = np.zeros((L, 2), dtype=np.float32)
    joint_offset_map[:, 0] = 1.0

    # Base link identity
    fixed_transforms[0] = np.eye(4, dtype=np.float32)[:3, :].reshape(12)
    link_map[0] = 0

    for l_idx in range(1, L):
        lname = link_names[l_idx]
        j_opt = parent_joint_of[lname]
        assert j_opt is not None
        j = j_opt
        link_map[l_idx] = link_index[j["parent"]]
        if j.get("quat_wxyz") is not None:
            rot = quat_wxyz_to_matrix(j["quat_wxyz"])
        else:
            rot = rpy_to_matrix(j["rpy"][0], j["rpy"][1], j["rpy"][2])
        t_mat = make_transform(rot, j["xyz"])

        jtype, axis_sign = classify_joint_axis(j["type"], j["axis"])
        if j["name"] in lock_joints:
            # Bake locked joint angle directly into fixed_transform
            val = axis_sign * lock_joints[j["name"]]
            t_mat = t_mat @ joint_motion_transform(jtype, val)
            joint_map_type[l_idx] = JOINT_FIXED
            joint_map[l_idx] = -1
            joint_offset_map[l_idx, 0] = axis_sign
        elif j["mimic"] is not None:
            target_jn = j["mimic"]["joint"]
            if target_jn == j["name"]:
                raise ValueError(f"URDF mimic joint '{j['name']}' cannot mimic itself")
            if target_jn in urdf_joints and urdf_joints[target_jn].get("mimic") is not None:
                if urdf_joints[target_jn]["mimic"]["joint"] == j["name"]:
                    raise ValueError(f"URDF mimic joint cycle detected between '{j['name']}' and '{target_jn}'")
            if target_jn in lock_joints:
                val = axis_sign * (j["mimic"]["multiplier"] * lock_joints[target_jn] + j["mimic"]["offset"])
                t_mat = t_mat @ joint_motion_transform(jtype, val)
                joint_map_type[l_idx] = JOINT_FIXED
                joint_map[l_idx] = -1
            elif target_jn in active_joint_idx:
                joint_map_type[l_idx] = jtype
                joint_map[l_idx] = active_joint_idx[target_jn]
                joint_offset_map[l_idx, 0] = axis_sign * j["mimic"]["multiplier"]
                joint_offset_map[l_idx, 1] = axis_sign * j["mimic"]["offset"]
        elif j["name"] in active_joint_idx:
            joint_map_type[l_idx] = jtype
            joint_map[l_idx] = active_joint_idx[j["name"]]
            joint_offset_map[l_idx, 0] = axis_sign
            joint_offset_map[l_idx, 1] = 0.0
        fixed_transforms[l_idx] = t_mat[:3, :].astype(np.float32).reshape(12)

    tool_frame_map = np.array([link_index[tf] for tf in tool_frames], dtype=np.int32)

    # Ancestor chains & CSR maps
    def ancestors(l_idx: int) -> list[int]:
        chain = []
        cur = l_idx
        while True:
            chain.append(cur)
            if cur == 0:
                break
            cur = int(link_map[cur])
        return chain

    # tool_joint_links CSR: for each (t, d), links on chain from base to tool t driven by dof d
    tj_offsets = [0]
    tj_data: list[int] = []
    for t_idx in range(T):
        chain = set(ancestors(int(tool_frame_map[t_idx])))
        for d in range(D):
            for l_idx in range(1, L):
                if l_idx in chain and int(joint_map[l_idx]) == d and int(joint_map_type[l_idx]) != JOINT_FIXED:
                    tj_data.append(l_idx)
            tj_offsets.append(len(tj_data))

    # joint_links CSR: for each dof d, links directly driven by dof d
    jl_offsets = [0]
    jl_data: list[int] = []
    for d in range(D):
        for l_idx in range(1, L):
            if int(joint_map[l_idx]) == d and int(joint_map_type[l_idx]) != JOINT_FIXED:
                jl_data.append(l_idx)
        jl_offsets.append(len(jl_data))

    # joint_link_influence_words: bitmask of descendant links influenced by each link l (including l itself)
    influence = np.zeros((L, W), dtype=np.uint32)
    for l_idx in range(L):
        for anc in ancestors(l_idx):
            influence[anc, l_idx // 32] |= np.uint32(1 << (l_idx % 32))

    # Collision spheres & self-collision pairs
    sphere_dict = load_collision_spheres(kin_cfg, robot_yaml)
    extra_spheres = kin_cfg.get("extra_collision_spheres") or {}
    coll_links = list(kin_cfg.get("collision_link_names") or sphere_dict.keys())
    global_buf = float(kin_cfg.get("collision_sphere_buffer", 0.0))
    sc_buf_map = kin_cfg.get("self_collision_buffer") or {}

    link_sphere_map_list: list[int] = []
    link_spheres_list: list[list[float]] = []
    sc_offsets_list: list[float] = []
    sphere_link_names: list[str] = []

    for lname in coll_links:
        if lname not in link_index:
            continue
        l_idx = link_index[lname]
        sc_pad = float(sc_buf_map.get(lname, 0.0))
        for sp in sphere_dict.get(lname, []):
            c = sp["center"]
            r = float(sp["radius"]) + global_buf
            link_sphere_map_list.append(l_idx)
            link_spheres_list.append([float(c[0]), float(c[1]), float(c[2]), r])
            sc_offsets_list.append(sc_pad)
            sphere_link_names.append(lname)
        extra_n = int(extra_spheres.get(lname, 0))
        for _ in range(extra_n):
            link_sphere_map_list.append(l_idx)
            link_spheres_list.append([0.0, 0.0, 0.0, -100.0])
            sc_offsets_list.append(sc_pad)
            sphere_link_names.append(lname)

    S = len(link_spheres_list)
    sc_ignore_raw = kin_cfg.get("self_collision_ignore") or {}
    sc_ignore: set[tuple[str, str]] = set()
    for a, blist in sc_ignore_raw.items():
        for b in blist:
            sc_ignore.add((a, b))
            sc_ignore.add((b, a))

    sc_pairs: list[list[int]] = []
    for i in range(S):
        la = sphere_link_names[i]
        for k in range(i + 1, S):
            lb = sphere_link_names[k]
            if la == lb or (la, lb) in sc_ignore:
                continue
            sc_pairs.append([i, k])

    # Joint bounds & default joint position
    pos_bounds = np.zeros((2, D), dtype=np.float32)
    vel_bounds = np.zeros((2, D), dtype=np.float32)
    acc_bounds = np.zeros((2, D), dtype=np.float32)
    jerk_bounds = np.zeros((2, D), dtype=np.float32)
    eff_bounds = np.zeros((2, D), dtype=np.float32)
    default_q = np.zeros((D,), dtype=np.float32)

    cspace_def_map = {
        jn: float(cspace_default_pos[i])
        for i, jn in enumerate(cspace_joint_names)
        if i < len(cspace_default_pos)
    }
    for d, jn in enumerate(active_joint_names):
        j = urdf_joints[jn]
        pos_bounds[0, d] = j["lower"]
        pos_bounds[1, d] = j["upper"]
        vel_bounds[0, d] = -abs(j["velocity"])
        vel_bounds[1, d] = abs(j["velocity"])
        acc_bounds[0, d] = -abs(max_acc_scalar)
        acc_bounds[1, d] = abs(max_acc_scalar)
        jerk_bounds[0, d] = -abs(max_jerk_scalar)
        jerk_bounds[1, d] = abs(max_jerk_scalar)
        eff_bounds[0, d] = -abs(j["effort"])
        eff_bounds[1, d] = abs(j["effort"])
        default_q[d] = cspace_def_map.get(jn, 0.5 * (j["lower"] + j["upper"]))

    # Inertial parameters [L, 4] and [L, 8]
    link_masses_com = np.zeros((L, 4), dtype=np.float32)
    link_inertias = np.zeros((L, 8), dtype=np.float32)
    for l_idx, lname in enumerate(link_names):
        ld = urdf_links[lname]
        link_masses_com[l_idx, 0:3] = ld["com"]
        link_masses_com[l_idx, 3] = ld["mass"]
        link_inertias[l_idx, 0:6] = ld["inertia"]
    gravity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, Any] = {}
    tensors["fixed_transforms"] = save_bin(out_dir, "fixed_transforms", fixed_transforms)
    tensors["joint_map_type"] = save_bin(out_dir, "joint_map_type", joint_map_type)
    tensors["joint_map"] = save_bin(out_dir, "joint_map", joint_map)
    tensors["link_map"] = save_bin(out_dir, "link_map", link_map)
    tensors["tool_frame_map"] = save_bin(out_dir, "tool_frame_map", tool_frame_map)
    tensors["joint_offset_map"] = save_bin(out_dir, "joint_offset_map", joint_offset_map)
    tensors["tool_joint_links_offsets"] = save_bin(out_dir, "tool_joint_links_offsets", np.array(tj_offsets, dtype=np.int32))
    tensors["tool_joint_links_data"] = save_bin(out_dir, "tool_joint_links_data", np.array(tj_data, dtype=np.int32))
    tensors["link_sphere_map"] = save_bin(out_dir, "link_sphere_map", np.array(link_sphere_map_list, dtype=np.int32))
    tensors["link_spheres"] = save_bin(
        out_dir, "link_spheres",
        np.array(link_spheres_list, dtype=np.float32).reshape(S, 4) if S > 0 else np.zeros((0, 4), dtype=np.float32),
    )
    tensors["self_collision_pairs"] = save_bin(
        out_dir, "self_collision_pairs",
        np.array(sc_pairs, dtype=np.int32).reshape(len(sc_pairs), 2) if sc_pairs else np.zeros((0, 2), dtype=np.int32),
    )
    tensors["self_collision_offsets"] = save_bin(out_dir, "self_collision_offsets", np.array(sc_offsets_list, dtype=np.float32))
    tensors["joint_links_offsets"] = save_bin(out_dir, "joint_links_offsets", np.array(jl_offsets, dtype=np.int32))
    tensors["joint_links_data"] = save_bin(out_dir, "joint_links_data", np.array(jl_data, dtype=np.int32))
    tensors["joint_link_influence_words"] = save_bin(out_dir, "joint_link_influence_words", influence)
    tensors["joint_position_bounds"] = save_bin(out_dir, "joint_position_bounds", pos_bounds)
    tensors["joint_velocity_bounds"] = save_bin(out_dir, "joint_velocity_bounds", vel_bounds)
    tensors["default_joint_position"] = save_bin(out_dir, "default_joint_position", default_q)

    # Dynamics & limits extension
    tensors["joint_acceleration_bounds"] = save_bin(out_dir, "joint_acceleration_bounds", acc_bounds)
    tensors["joint_jerk_bounds"] = save_bin(out_dir, "joint_jerk_bounds", jerk_bounds)
    tensors["joint_effort_bounds"] = save_bin(out_dir, "joint_effort_bounds", eff_bounds)
    tensors["link_masses_com"] = save_bin(out_dir, "link_masses_com", link_masses_com)
    tensors["link_inertias"] = save_bin(out_dir, "link_inertias", link_inertias)
    tensors["gravity"] = save_bin(out_dir, "gravity", gravity)

    export_mpc_weights_binary(out_dir, mpc_yaml)

    manifest = {
        "schema_version": "vkrobo_artifact_v1",
        "exporter": "vkrobo_cuda_free_exporter_v1",
        "robot_name": robot_yaml.name,
        "base_link": base_link,
        "num_links": L,
        "num_dof": D,
        "num_tool_frames": T,
        "num_spheres": S,
        "num_self_collision_pairs": len(sc_pairs),
        "link_names": link_names,
        "joint_names": active_joint_names,
        "tool_frames": tool_frames,
        "default_joint_position": default_q.tolist(),
        "tensors": tensors,
    }
    (out_dir / "robot_data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-yaml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--mpc-yaml", type=Path, default=None)
    args = parser.parse_args()
    m = export_robot_artifact(args.robot_yaml, args.out, args.urdf, args.asset_root, args.mpc_yaml)
    print(
        f"[export_vkrobo_artifact] Exported {m['robot_name']} -> {args.out} "
        f"(links={m['num_links']}, dof={m['num_dof']}, tools={m['num_tool_frames']}, "
        f"spheres={m['num_spheres']}, sc_pairs={m['num_self_collision_pairs']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
