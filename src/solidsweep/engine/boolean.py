"""Booleans with a time limit. OCCT's Booleans sometimes never return, so they run in a process of their own."""

import atexit
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from OCP.BinTools import BinTools
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from ..geom.topo import compound, explore
from .result import SweepError

TIME_LIMIT = 60.0  # seconds for one Boolean


class _Worker:
    """Keeps one helper process for all Booleans. Only the first one has to wait for it to start (about 1 s)."""

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._folder: Path | None = None

    def run(self, operation: str, shapes: Iterable[TopoDS_Shape], fuzzy: float, limit: float) -> TopoDS_Shape:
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
            raise SweepError(f"a Boolean took longer than {limit:g} s or crashed, and was stopped")
        answer = line.removeprefix("answer:").strip()
        if answer != "ok":
            raise SweepError(answer)
        result = TopoDS_Shape()
        BinTools.Read_s(result, str(target))
        return result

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
    return _worker.run("fuse", solids, fuzzy, TIME_LIMIT if limit is None else limit)


def cells(faces: list[TopoDS_Face], fuzzy: float, limit: float | None = None) -> list[TopoDS_Solid]:
    """The cells that faces divide space into. Neighbours share the faces between them."""
    return list(explore(_worker.run("cells", faces, fuzzy, TIME_LIMIT if limit is None else limit), TopAbs_SOLID))
