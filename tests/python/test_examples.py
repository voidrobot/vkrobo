# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test suite for ALL 14 official ported examples (1:1 port of test_examples.py)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_14_EXAMPLES = [
    "examples/getting_started/forward_kinematics.py",
    "examples/getting_started/inverse_kinematics.py",
    "examples/getting_started/motion_planning.py",
    "examples/getting_started/cartesian_waypoints.py",
    "examples/getting_started/reactive_control.py",
    "examples/getting_started/build_robot_model.py",
    "examples/getting_started/humanoid_retargeting.py",
    "examples/getting_started/volumetric_mapping.py",
    "examples/getting_started/feature_mapping.py",
    "examples/guides/custom_optimization.py",
    "examples/reference/lidar_volumetric_mapping.py",
    "examples/reference/live_volumetric_mapping_mpc.py",
    "examples/reference/robot_pose_calibration.py",
    "examples/reference/sphere_fit_comparison.py",
]


@pytest.mark.parametrize("rel_path", ALL_14_EXAMPLES)
def test_example_runs_headless(rel_path: str) -> None:
    script = REPO_ROOT / rel_path
    assert script.is_file(), f"Missing example: {script}"
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, str(script), "--test"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"{rel_path} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize(
    "pattern",
    ["Straight line", "Arc", "Circle", "Crane pick/place", "Front to back", "Zigzag"],
)
@pytest.mark.parametrize("count", [1, 3, 4, 8, 17, 32, 64, 256])
def test_waypoint_presets_have_valid_geometry(pattern: str, count: int) -> None:
    sys.path.insert(0, str(REPO_ROOT / "examples" / "getting_started"))
    from cartesian_waypoints import _pattern_offsets

    offsets = _pattern_offsets(pattern, count)
    assert offsets.shape == (count, 3)
    assert offsets.dtype == np.float32 and np.all(np.isfinite(offsets))


def test_retargeting_criteria_normalize_tracking_weights() -> None:
    sys.path.insert(0, str(REPO_ROOT / "examples" / "getting_started"))
    from humanoid_retargeting import _build_tool_pose_criteria

    crit = _build_tool_pose_criteria({"left_hand": {"pos_weight": 2.0, "rot_weight": 1.0}})
    assert crit["left_hand"].xyz == (1.0, 1.0, 1.0)
    assert crit["left_hand"].rpy == (0.5, 0.5, 0.5)


def test_motion_planning_trajectory_helpers() -> None:
    sys.path.insert(0, str(REPO_ROOT / "examples" / "getting_started"))
    from motion_planning import _combine_grasp_phases, _prepare_interpolated_trajectory
    from vkrobo.types import JointState

    js = JointState.from_position(np.zeros((1, 10, 7), dtype=np.float32))
    trimmed = _prepare_interpolated_trajectory(js, last_tstep=6)
    assert trimmed.position.shape == (6, 7)

    pos, times = _combine_grasp_phases([(trimmed, 0.02), (trimmed, 0.05)])
    assert pos.shape == (12, 7)
    assert times.shape == (12,)
    assert np.all(np.diff(times) > 0.0)
