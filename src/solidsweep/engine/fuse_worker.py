"""The helper process that runs Booleans for boolean.py. It imports only OCP, so that it starts fast.

One task per line on stdin: input file, output file, fuzzy value, time limit, separated by tabs. The answer is one
line on stdout. A Boolean that takes longer than its limit ends the whole process: OCCT can't be interrupted.
"""

import faulthandler
import os
import sys

import OCP.collections as oc
from OCP.BinTools import BinTools
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.TopoDS import TopoDS_Iterator, TopoDS_Shape


def fuse(source: str, target: str, fuzzy: float) -> str:
    shapes = TopoDS_Shape()
    BinTools.Read_s(shapes, source)
    arguments, tools = oc.List_TopoDS_Shape(), oc.List_TopoDS_Shape()
    solids = TopoDS_Iterator(shapes)
    while solids.More():
        (tools if arguments.Size() else arguments).Append(solids.Value())
        solids.Next()
    operation = BRepAlgoAPI_Fuse()
    operation.SetArguments(arguments)
    operation.SetTools(tools)
    operation.SetFuzzyValue(fuzzy)
    operation.SetRunParallel(True)
    operation.Build()
    if not operation.IsDone():
        return "the fuse failed"
    BinTools.Write_s(operation.Shape(), target)
    return "ok"


def main() -> None:
    nowhere = open(os.devnull, "w")
    for line in sys.stdin:
        source, target, fuzzy, limit = line.rstrip("\n").split("\t")
        faulthandler.dump_traceback_later(float(limit), exit=True, file=nowhere)  # works even while OCCT blocks Python
        try:
            answer = fuse(source, target, float(fuzzy))
        except Exception as problem:  # OCCT raises many types
            answer = f"{type(problem).__name__}: {problem}".replace("\n", " ")
        faulthandler.cancel_dump_traceback_later()
        print("fuse:" + answer, flush=True)


if __name__ == "__main__":
    main()
