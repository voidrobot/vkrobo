# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Multi-tool motion retargeting example (1:1 port of curobo/examples/getting_started/humanoid_retargeting.py)."""

from __future__ import annotations

import argparse
from typing import Dict

import numpy as np

from vkrobo.motion_retargeter import MotionRetargeter, MotionRetargeterCfg, SequenceGoalToolPose
from vkrobo.types import JointState, ToolPoseCriteria


def _build_tool_pose_criteria(ik_map: Dict[str, dict]) -> Dict[str, ToolPoseCriteria]:
    criteria: Dict[str, ToolPoseCriteria] = {}
    for link_name, spec in ik_map.items():
        pw = float(spec.get("pos_weight", 1.0))
        rw = float(spec.get("rot_weight", 0.5))
        scale = max(pw, rw, 1e-6)
        pw_n, rw_n = pw / scale, rw / scale
        criteria[link_name] = ToolPoseCriteria.track_pose(
            xyz=(pw_n, pw_n, pw_n),
            rpy=(rw_n, rw_n, rw_n),
            non_terminal_scale=0.5,
        )
    return criteria


def humanoid_retargeting_example() -> bool:
    cfg = MotionRetargeterCfg.create(robot="dual_ur10e.yml", use_mpc=False, num_seeds_global=16)
    retargeter = MotionRetargeter(cfg)
    fk = retargeter.kinematics.compute_kinematics(retargeter.default_joint_state).tool_poses
    p0 = fk.position[0, 0]   # [L, 3]
    q0 = fk.quaternion[0, 0] # [L, 4]
    F = 4
    pos_seq = np.stack([p0 + np.array([0.02 * i, 0.0, 0.0], dtype=np.float32) for i in range(F)], axis=0)
    quat_seq = np.repeat(q0[None, :, :], F, axis=0)
    seq = SequenceGoalToolPose(tool_frames=retargeter.tool_frames, position=pos_seq, quaternion=quat_seq)
    res = retargeter.solve_sequence(seq)
    assert res.joint_state.position.shape == (F, retargeter.num_dof)
    assert np.all(np.isfinite(res.joint_state.position))
    print(f"[humanoid_retargeting] PASS: frames={F}, dof={retargeter.num_dof}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert humanoid_retargeting_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
