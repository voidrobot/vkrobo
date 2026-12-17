# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
"""URDF robot parser (1:1 Top-Down API compatible with curobo.robot_parser)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from vkrobo.scene import Mesh


class UrdfRobotParser:
    """Lightweight URDF parser extracting link hierarchy and mesh geometry (zero PyTorch)."""

    def __init__(
        self,
        urdf_path: str | Path,
        load_meshes: bool = True,
        mesh_root: Optional[str | Path] = None,
        build_scene_graph: bool = True,
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.mesh_root = Path(mesh_root) if mesh_root is not None else self.urdf_path.parent
        self._tree = ET.parse(self.urdf_path)
        self._root = self._tree.getroot()
        self._link_names = [el.attrib["name"] for el in self._root.findall("link") if "name" in el.attrib]
        self._parent_map: Dict[str, str] = {}
        self._link_meshes: Dict[str, Optional[Path]] = {}
        self._parse_structure()

    def _parse_structure(self) -> None:
        for j in self._root.findall("joint"):
            p = j.find("parent")
            c = j.find("child")
            if p is not None and c is not None and "link" in p.attrib and "link" in c.attrib:
                self._parent_map[c.attrib["link"]] = p.attrib["link"]
        for link in self._root.findall("link"):
            name = link.attrib.get("name")
            if not name:
                continue
            mesh_path = None
            for tag in ("collision", "visual"):
                el = link.find(f"{tag}/geometry/mesh")
                if el is not None and "filename" in el.attrib:
                    raw = el.attrib["filename"].replace("package://", "")
                    for cand in (Path(raw), self.mesh_root / raw, self.urdf_path.parent / raw):
                        if cand.is_file():
                            mesh_path = cand
                            break
                if mesh_path is not None:
                    break
            self._link_meshes[name] = mesh_path

    def build_link_parent(self) -> Dict[str, str]:
        return dict(self._parent_map)

    def get_link_names_from_urdf(self) -> List[str]:
        return list(self._link_names)

    def get_link_geometry(self, link_name: str) -> Optional[Mesh]:
        if link_name not in self._link_meshes:
            return None
        p = self._link_meshes[link_name]
        if p is not None and p.suffix.lower() == ".obj":
            return Mesh(name=link_name, file_path=str(p))
        # Return unit cube proxy mesh when link has no OBJ collision geometry
        v = np.array([
            [-0.04, -0.04, -0.04], [0.04, -0.04, -0.04], [0.04, 0.04, -0.04], [-0.04, 0.04, -0.04],
            [-0.04, -0.04, 0.04], [0.04, -0.04, 0.04], [0.04, 0.04, 0.04], [-0.04, 0.04, 0.04],
        ], dtype=np.float32)
        f = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ], dtype=np.int32)
        return Mesh(name=link_name, vertices=v, faces=f)


__all__ = ["UrdfRobotParser"]
