# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Sphere fitting comparison example (1:1 port of curobo/examples/reference/sphere_fit_comparison.py)."""

from __future__ import annotations

import argparse
from pathlib import Path

from vkrobo.content import get_assets_path
from vkrobo.robot_parser import UrdfRobotParser
from vkrobo.sphere_fit import SphereFitType, fit_spheres_to_mesh


def sphere_fit_comparison_example(num_spheres: int = 4) -> bool:
    urdf = Path(get_assets_path()) / "robots" / "franka_description" / "franka_panda.urdf"
    parser = UrdfRobotParser(urdf, load_meshes=True)
    links = parser.get_link_names_from_urdf()
    assert len(links) > 0
    mesh = parser.get_link_geometry(links[0])
    assert mesh is not None

    for method in (SphereFitType.VOXEL, SphereFitType.SURFACE, SphereFitType.MORPHIT):
        res = fit_spheres_to_mesh(mesh, num_spheres=num_spheres, fit_type=method, iterations=25)
        assert res.num_spheres > 0
        assert res.centers.shape == (res.num_spheres, 3)
        assert res.radii.shape == (res.num_spheres,)
        print(f"[sphere_fit_comparison] {method.value}: {res.num_spheres} spheres in {res.fit_time_s*1000:.2f} ms")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-spheres", type=int, default=4)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    assert sphere_fit_comparison_example(args.num_spheres)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
