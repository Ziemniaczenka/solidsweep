"""The helper process that runs Booleans for boolean.py. It imports only OCP, so that it starts fast.

One task per line on stdin: operation, input file, output file, fuzzy value, time limit, separated by tabs. The answer
is one line on stdout. A Boolean that takes longer than its limit ends the whole process: OCCT can't be interrupted.
"""

import faulthandler
import os
import sys

import OCP.collections as oc
from OCP.BinTools import BinTools
from OCP.BOPAlgo import BOPAlgo_MakerVolume
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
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


def main() -> None:
    nowhere = open(os.devnull, "w")
    for line in sys.stdin:
        name, source, target, fuzzy, limit = line.rstrip("\n").split("\t")
        faulthandler.dump_traceback_later(float(limit), exit=True, file=nowhere)  # works even while OCCT blocks Python
        try:
            shapes = TopoDS_Shape()
            BinTools.Read_s(shapes, source)
            result = {"fuse": fuse, "cells": cells}[name](_parts(shapes), float(fuzzy))
            answer = "the Boolean failed" if result is None else "ok"
            if result is not None:
                BinTools.Write_s(result, target)
        except Exception as problem:  # OCCT raises many types
            answer = f"{type(problem).__name__}: {problem}".replace("\n", " ")
        faulthandler.cancel_dump_traceback_later()
        print("answer:" + answer, flush=True)


if __name__ == "__main__":
    main()
