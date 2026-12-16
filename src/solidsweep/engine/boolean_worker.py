"""The helper process that runs Booleans and checks for boolean.py. It imports only OCP, so that it starts fast.

One task per line on stdin: operation, input file, output file, fuzzy value, time limit, separated by tabs. The answer
is one line on stdout. Whatever takes longer than its limit ends the whole process: OCCT can't be interrupted.
"""

import faulthandler
import os
import sys

import OCP.collections as oc
from OCP.BinTools import BinTools
from OCP.BOPAlgo import BOPAlgo_Builder, BOPAlgo_MakerVolume
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check, BRepAlgoAPI_Fuse
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Iterator, TopoDS_Shape


def _parts(shape: TopoDS_Shape) -> list[TopoDS_Shape]:
    result, iterator = [], TopoDS_Iterator(shape)
    while iterator.More():
        result.append(iterator.Value())
        iterator.Next()
    return result


def _list(shapes: list[TopoDS_Shape]):
    result = oc.List_TopoDS_Shape()
    for s in shapes:
        result.Append(s)
    return result


def fuse(solids: list[TopoDS_Shape], fuzzy: float) -> TopoDS_Shape | None:
    """Everything that is in one of the solids."""
    operation = BRepAlgoAPI_Fuse()
    operation.SetArguments(_list(solids[:1]))
    operation.SetTools(_list(solids[1:]))
    operation.SetFuzzyValue(fuzzy)
    operation.SetRunParallel(True)
    operation.Build()
    return operation.Shape() if operation.IsDone() else None


def cells(faces: list[TopoDS_Shape], fuzzy: float) -> TopoDS_Shape | None:
    """The cells that faces divide space into. They share the faces between them."""
    operation = BOPAlgo_MakerVolume()
    operation.SetArguments(_list(faces))
    operation.SetIntersect(True)
    operation.SetFuzzyValue(fuzzy)
    operation.SetRunParallel(True)
    operation.SetAvoidInternalShapes(True)
    operation.Perform()
    return None if operation.HasErrors() else operation.Shape()


def split(faces: list[TopoDS_Shape], fuzzy: float) -> TopoDS_Shape | None:
    """The faces, cut wherever they meet. They share their edges then, and faces that lie on each other become one."""
    operation = BOPAlgo_Builder()
    operation.SetArguments(_list(faces))
    operation.SetFuzzyValue(fuzzy)
    operation.SetRunParallel(True)
    operation.Perform()
    return None if operation.HasErrors() else operation.Shape()


def check(shapes: list[TopoDS_Shape]) -> str:
    """Faults in the first shape, separated by spaces."""
    operation = BRepAlgoAPI_Check(shapes[0], True, True)
    if operation.IsValid():
        return ""
    return " ".join(str(r.GetCheckStatus()).rsplit(".", 1)[-1].split(":")[0].replace("BOPAlgo_", "") for r in operation.Result()) or "unknown"


def volume(shapes: list[TopoDS_Shape]) -> str:
    """See geom/measure.py."""
    props = GProp_GProps()
    BRepGProp.VolumePropertiesGK_s(shapes[0], props, 1e-7, True, True)
    return repr(props.Mass())


def main() -> None:
    nowhere = open(os.devnull, "w")  # noqa: SIM115 (open for the life of the process: faulthandler writes to it)
    for line in sys.stdin:
        name, source, target, fuzzy, limit = line.rstrip("\n").split("\t")
        faulthandler.dump_traceback_later(float(limit), exit=True, file=nowhere)  # works even while OCCT blocks Python
        try:
            shapes = TopoDS_Shape()
            BinTools.Read_s(shapes, source)
            if name in ("check", "volume"):
                answer = "ok " + {"check": check, "volume": volume}[name](_parts(shapes))
            else:
                result = {"fuse": fuse, "cells": cells, "split": split}[name](_parts(shapes), float(fuzzy))
                answer = "the Boolean failed" if result is None else "ok"
                if result is not None:
                    BinTools.Write_s(result, target)
        except Exception as problem:  # OCCT raises many types
            answer = f"{type(problem).__name__}: {problem}".replace("\n", " ")
        faulthandler.cancel_dump_traceback_later()
        print("answer:" + answer, flush=True)


if __name__ == "__main__":
    main()
