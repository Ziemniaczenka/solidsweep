"""Booleans and checks with a time limit. OCCT sometimes never returns from them, or crashes, so they run in a process of
their own."""

import atexit
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from OCP.BinTools import BinTools
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from .. import deadline
from ..geom.measure import rough_area, rough_volume
from ..geom.topo import compound, explore, unique
from .result import SweepError

TIME_LIMIT = 60.0  # seconds for one Boolean or check
TIME_FOR_VOLUME = 10.0


class BooleanFailed(SweepError):
    """There is no result at all."""


class _Worker:
    """Keeps one helper process for all Booleans. Only the first one has to wait for it to start (about 1 s)."""

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._folder: Path | None = None

    def shape(self, operation: str, shapes: Iterable[TopoDS_Shape], fuzzy: float, limit: float) -> TopoDS_Shape:
        self.ask(operation, shapes, fuzzy, limit)
        result = TopoDS_Shape()
        BinTools.Read_s(result, str(self._folder / "out.bin"))
        return result

    def ask(self, operation: str, shapes: Iterable[TopoDS_Shape], fuzzy: float, limit: float) -> str:
        """The answer in words. A shape is in the file out.bin then."""
        limit = deadline.left(limit)  # no more than the sweep has left
        self._start()
        source, target = self._folder / "in.bin", self._folder / "out.bin"
        BinTools.Write_s(compound(shapes), str(source))  # one file, so shared faces stay shared
        try:
            self._process.stdin.write(f"{operation}\t{source}\t{target}\t{fuzzy!r}\t{limit!r}\n")
            self._process.stdin.flush()
            while (line := self._process.stdout.readline()) and not line.startswith("answer:"):
                pass  # something OCCT printed
        except OSError:  # the process is gone
            line = ""
        except BaseException:  # Ctrl+C: the answer would come later and be taken for the next one
            self.stop()
            raise
        if not line:
            self.stop()
            raise BooleanFailed(f"a Boolean{' check' * (operation == 'check')} took longer than {limit:g} s or crashed, and was stopped")
        answer = line.removeprefix("answer:").strip()
        if answer.split(" ")[0] != "ok":
            raise BooleanFailed(answer)
        return answer.removeprefix("ok").strip()

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self.stop()
        self._folder = Path(tempfile.mkdtemp(prefix="solidsweep_"))
        self._process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("boolean_worker.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def stop(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            for pipe in (self._process.stdin, self._process.stdout):
                try:
                    pipe.close()
                except OSError:  # unsent text to a process that is gone
                    pass
            self._process = None
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None


_worker = _Worker()
atexit.register(_worker.stop)


def fuse(solids: list[TopoDS_Shape], fuzzy: float, limit: float | None = None) -> TopoDS_Shape:
    """One Boolean for all solids. SweepError if it fails or takes longer than `limit` seconds.

    Never with the glue option: these solids overlap, and then it gives a wrong result that OCCT still calls valid.
    """
    return _worker.shape("fuse", solids, fuzzy, TIME_LIMIT if limit is None else limit)


def cells(faces: list[TopoDS_Face], fuzzy: float, limit: float | None = None) -> list[TopoDS_Solid]:
    """The cells that faces divide space into. Neighbours share the faces between them."""
    return list(explore(_worker.shape("cells", faces, fuzzy, TIME_LIMIT if limit is None else limit), TopAbs_SOLID))


def split(faces: list[TopoDS_Face], fuzzy: float, limit: float | None = None) -> list[TopoDS_Face]:
    """The faces, cut wherever they meet. They share their edges then, and faces that lie on each other become one."""
    return unique(_worker.shape("split", faces, fuzzy, TIME_LIMIT if limit is None else limit), TopAbs_FACE)


def faults(shape: TopoDS_Shape, limit: float | None = None) -> list[str]:
    """What BRepAlgoAPI_Check finds: faces that cross or lie on each other, and edges that are too small."""
    return _worker.ask("check", [shape], 0.0, TIME_LIMIT if limit is None else limit).split()


def signed_volume(shape: TopoDS_Shape) -> float:
    """Good enough to see which side is inside, and whether there is an inside at all.

    Gauss-Kronrod would be exact, but on a face next to a fold it can run forever. So only flat shapes get it, where it counts,
    and with a time limit.
    """
    rough, size = rough_volume(shape)
    if abs(rough) > 5e-3 * size * rough_area(shape):
        return rough
    try:
        return float(_worker.ask("volume", [shape], 0.0, TIME_FOR_VOLUME))
    except SweepError:
        return rough
