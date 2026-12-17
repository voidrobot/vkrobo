# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Robot model builder example (1:1 port of curobo/examples/getting_started/build_robot_model.py)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from vkrobo.content import get_assets_path
from vkrobo.kinematics import Kinematics, KinematicsCfg
from vkrobo.robot_builder import RobotBuilder
from vkrobo.types import JointState


def build_robot_model_example() -> bool:
    assets = Path(get_assets_path())
    urdf = assets / "robots" / "franka_description" / "franka_panda.urdf"
    asset_root = assets / "robots" / "franka_description"

    with tempfile.TemporaryDirectory() as tmp:
        out_yml = Path(tmp) / "franka_built.yml"
        out_xrdf = Path(tmp) / "franka_built.xrdf"

        builder = RobotBuilder(urdf_path=urdf, asset_path=asset_root, tool_frames=["panda_hand"])
        builder.fit_collision_spheres(sphere_density=0.5, compute_metrics=True)
        assert builder.num_spheres > 0
        builder.compute_collision_matrix(prune_collisions=True, num_samples=20)
        cfg = builder.build()
        builder.save(cfg, out_yml)
        builder.save_xrdf(cfg, out_xrdf)
        assert out_yml.is_file() and out_xrdf.is_file()

        # Roundtrip Kinematics verification
        robot = Kinematics(KinematicsCfg.from_robot_yaml_file(out_yml))
        q = np.zeros((1, robot.get_dof()), dtype=np.float32)
        st = robot.compute_kinematics(JointState.from_position(q, joint_names=robot.joint_names))
        assert np.all(np.isfinite(st.tool_poses.position))

        # Edit mode roundtrip
        builder2 = RobotBuilder.from_config(out_yml)
        builder2.refit_link_spheres(builder2.collision_link_names[0], sphere_density=0.5)
        builder2.add_collision_ignore("panda_link0", "panda_link1")
        builder2.save(builder2.build(), out_yml)
        print(f"[build_robot_model] PASS: spheres={builder.num_spheres}, dof={robot.get_dof()}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.parse_args()
    assert build_robot_model_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
