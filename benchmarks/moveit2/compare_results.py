#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""Print side-by-side Markdown comparison of MoveIt 2 vs vkrobo S1-S4 results."""

from __future__ import annotations

import argparse
import json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--moveit", required=True)
    parser.add_argument("--vkrobo", required=True)
    args = parser.parse_args()

    with open(args.moveit, encoding="utf-8") as f:
        m = json.load(f)
    with open(args.vkrobo, encoding="utf-8") as f:
        v = json.load(f)

    print("| Scenario | Metric | MoveIt 2 (`apt` OMPL+TOTG) | `vkrobo` (VENTUNO Q) |")
    print("| :--- | :--- | :---: | :---: |")
    for sc in (
        "S1_static_wall",
        "S2_cluttered_multi",
        "S3_dynamic_avoidance",
        "S4_depth_mapping",
        "S5_pose_cluttered_ik",
        "S6_highres_depth_esdf",
    ):
        ms = m.get(sc, {})
        vs = v.get(sc, {})
        keys = list(dict.fromkeys(list(ms.keys()) + list(vs.keys())))
        for k in keys:
            print(f"| {sc} | `{k}` | `{ms.get(k, '-')}` | `{vs.get(k, '-')}` |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
