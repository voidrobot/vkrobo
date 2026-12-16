# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight torch-free Python/NumPy wrapper over libvkrobo C ABI (ctypes)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Tuple

import numpy as np


class VkroboRobotInfo(ctypes.Structure):
    _fields_ = [
        ("num_links", ctypes.c_int),
        ("num_dof", ctypes.c_int),
        ("num_tool_frames", ctypes.c_int),
    ]


class VkroboKinematicsRequest(ctypes.Structure):
    _fields_ = [
        ("joint_positions", ctypes.POINTER(ctypes.c_float)),
        ("link_positions", ctypes.POINTER(ctypes.c_float)),
        ("link_quaternions", ctypes.POINTER(ctypes.c_float)),
        ("link_jacobians", ctypes.POINTER(ctypes.c_float)),
        ("batch_size", ctypes.c_int),
        ("horizon", ctypes.c_int),
    ]


class VkroboRobot:
    """Zero-torch NumPy wrapper around libvkrobo.so C ABI."""

    BACKEND_CPU = 0
    BACKEND_VULKAN = 1

    def __init__(
        self,
        lib_path: str | Path,
        artifact_dir: str | Path,
        spirv_dir: str | Path = "",
        backend: int = BACKEND_CPU,
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.vkrobo_last_error.restype = ctypes.c_char_p
        self._lib.vkrobo_robot_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.vkrobo_robot_create.restype = ctypes.c_int
        self._lib.vkrobo_robot_destroy.argtypes = [ctypes.c_void_p]
        self._lib.vkrobo_robot_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(VkroboRobotInfo)]
        self._lib.vkrobo_robot_get_info.restype = ctypes.c_int
        self._lib.vkrobo_robot_compute_kinematics.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(VkroboKinematicsRequest),
        ]
        self._lib.vkrobo_robot_compute_kinematics.restype = ctypes.c_int

        self._handle = ctypes.c_void_p()
        rc = self._lib.vkrobo_robot_create(
            str(artifact_dir).encode("utf-8"),
            int(backend),
            str(spirv_dir).encode("utf-8") if spirv_dir else None,
            ctypes.byref(self._handle),
        )
        if rc != 0:
            raise RuntimeError(f"vkrobo_robot_create failed ({rc}): {self._lib.vkrobo_last_error().decode()}")
        self.info = VkroboRobotInfo()
        rc = self._lib.vkrobo_robot_get_info(self._handle, ctypes.byref(self.info))
        if rc != 0:
            self.close()
            raise RuntimeError(f"vkrobo_robot_get_info failed ({rc}): {self._lib.vkrobo_last_error().decode()}")

    def compute_kinematics(self, q) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if hasattr(q, "__dlpack__") and not isinstance(q, np.ndarray):
            q = np.from_dlpack(q)
        q_c = np.ascontiguousarray(q, dtype=np.float32)
        if q_c.ndim == 1:
            q_c = q_c[None, None, :]
        elif q_c.ndim == 2:
            q_c = q_c[:, None, :]
        elif q_c.ndim != 3:
            raise ValueError(f"Expected 1D, 2D, or 3D joint array, got ndim={q_c.ndim}")
        B, H, D = q_c.shape
        if D != self.info.num_dof:
            raise ValueError(f"Expected dof={self.info.num_dof}, got {D}")
        T = self.info.num_tool_frames
        pos = np.empty((B, H, T, 3), dtype=np.float32)
        quat = np.empty((B, H, T, 4), dtype=np.float32)
        jac = np.empty((B, H, T, 6, D), dtype=np.float32)
        req = VkroboKinematicsRequest(
            joint_positions=q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            link_positions=pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            link_quaternions=quat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            link_jacobians=jac.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch_size=B,
            horizon=H,
        )
        rc = self._lib.vkrobo_robot_compute_kinematics(self._handle, ctypes.byref(req))
        if rc != 0:
            raise RuntimeError(f"vkrobo_robot_compute_kinematics failed ({rc}): {self._lib.vkrobo_last_error().decode()}")
        return pos, quat, jac

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vkrobo_robot_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()
