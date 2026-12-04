"""swept_volume(): the engine's entrance."""

from pathlib import Path

from build123d import Solid

from ..debug import Dump
from ..geom.split import SplitError
from ..geom.tracer import TraceError
from ..motion import Motion, MotionKind
from .curved import sweep_along
from .result import OCCT_ERRORS, SweepError, SweepReport, SweepResult
from .straight import sweep_straight


def swept_volume(
    body: Solid, motion: Motion, tolerance: float = 1e-4, *, clean: bool = True, method: str | None = None, debug: str | Path | None = None
) -> SweepResult:
    """The volume `body` covers during `motion`.

    Every result is checked: valid, closed, doesn't cross itself, and right at random points. If no correct solid
    is found, this raises SweepError.

    Args:
        body: the moving solid, where the motion starts
        motion: LinearMotion or PathMotion. For now the path has to lie in a plane, and the body may not turn
        tolerance: mm
        clean: join faces that were only cut on the way
        method: "fuse" or "cells" uses only this way to build the result, for tests. By default one follows the other
        debug: folder for the intermediate shapes (or set the environment variable SOLIDSWEEP_DEBUG)
    """
    if not tolerance > 0:
        raise ValueError("the tolerance must be larger than 0")
    if method not in (None, "fuse", "cells"):
        raise ValueError(f'method must be "fuse", "cells" or None, not {method!r}')
    if motion.kind not in (MotionKind.STRAIGHT, MotionKind.TRANSLATION):
        raise NotImplementedError("only moves without rotation work for now")
    try:
        if motion.kind == MotionKind.TRANSLATION:
            return sweep_along(body, motion, tolerance, clean, Dump(debug), method)
        return sweep_straight(body, motion.poses([1.0])[1][0], tolerance, clean, Dump(debug), method)
    except (TraceError, SplitError, *OCCT_ERRORS) as problem:
        raise SweepError(f"no correct solid found. {type(problem).__name__}: {problem}") from problem


__all__ = ["SweepError", "SweepReport", "SweepResult", "swept_volume"]
