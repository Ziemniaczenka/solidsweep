"""Save the engine's intermediate shapes as BREP files, to look at them in ocp_vscode.

Set the environment variable SOLIDSWEEP_DEBUG to a folder, or pass debug=folder to swept_volume().
To look at one: show(import_brep("folder/03_front.brep"))
"""

import os
from collections.abc import Iterable
from pathlib import Path

from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape

from .geom.topo import compound


class Dump:
    def __init__(self, folder: str | Path | None = None):
        folder = folder or os.environ.get("SOLIDSWEEP_DEBUG")
        self.folder = Path(folder) if folder else None
        self._number = 0

    def __call__(self, name: str, shapes: TopoDS_Shape | Iterable[TopoDS_Shape]) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._number += 1
        shape = shapes if isinstance(shapes, TopoDS_Shape) else compound(shapes)
        BRepTools.Write_s(shape, str(self.folder / f"{self._number:02}_{name}.brep"))
