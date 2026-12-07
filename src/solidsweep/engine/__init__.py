"""swept_volume(): the engine's entrance."""

from pathlib import Path

import numpy as np
from build123d import Solid

from .. import deadline
from ..debug import Dump
from ..geom.arrange import AreaError
from ..geom.split import SplitError
from ..geom.tracer import TraceError
from ..motion import Motion, MotionKind
from .curved import sweep_along
from .result import OCCT_ERRORS, STAGES, SweepError, SweepReport, SweepResult
from .straight import sweep_straight


def swept_volume(
    body: Solid,
    motion: Motion,
    tolerance: float = 1e-4,
    *,
    clean: bool = True,
    max_gap: float | None = None,
    method: str | None = None,
    debug: str | Path | None = None,
    time_limit: float | None = 300.0,
) -> SweepResult:
    """The volume `body` covers during `motion`.

    Every result is checked: valid, closed, doesn't cross itself, and right at random points. If no correct solid
    is found, this raises SweepError.

    Args:
        body: the moving solid, where the motion starts
        motion: LinearMotion or PathMotion. For now the path has to lie in a plane, and the body may not turn
        tolerance: mm
        clean: join faces that were only cut on the way
        max_gap: mm. Where two faces touch at a very flat angle, OCCT sometimes ends their curve too early and leaves a gap.
            Corners and edges shorter than 0.2 mm may have gaps up to this, and the report warns then. Long edges never
            may: such a gap once hid a wrong solid. 0: no gaps at all, the result is rejected instead. None: 0.02 mm
        method: "fuse" or "cells" uses only this way to build the result, for tests. By default one follows the other
        debug: folder for the intermediate shapes (or set the environment variable SOLIDSWEEP_DEBUG)
        time_limit: seconds for the whole sweep. Then it stops with a SweepError. None: no limit
    """
    if not tolerance > 0:
        raise ValueError("the tolerance must be larger than 0")
    if max_gap is not None and not max_gap >= 0:
        raise ValueError("max_gap can't be negative")
    if method not in (None, "fuse", "cells"):
        raise ValueError(f'method must be "fuse", "cells" or None, not {method!r}')
    if motion.kind not in (MotionKind.STRAIGHT, MotionKind.TRANSLATION):
        raise NotImplementedError("only moves without rotation work for now")
    report = SweepReport()
    try:
        with deadline.limited(time_limit):
            if motion.kind == MotionKind.TRANSLATION:
                return sweep_along(body, motion, tolerance, clean, report, Dump(debug), method, max_gap)
            return sweep_straight(body, motion.poses([1.0])[1][0], tolerance, clean, report, Dump(debug), method, max_gap=max_gap)
    except deadline.TimeUp as up:
        raise SweepError(up.advice(STAGES.get(report.stage, report.stage))) from None
    except SweepError as problem:
        raise (SweepError("\n  ".join([str(problem), *report.warnings])) if report.warnings else problem) from problem.__cause__
    except (TraceError, SplitError, AreaError, np.linalg.LinAlgError, *OCCT_ERRORS) as problem:
        raise SweepError("\n  ".join([f"no correct solid found. {type(problem).__name__}: {problem}", *report.warnings])) from problem


__all__ = ["SweepError", "SweepReport", "SweepResult", "swept_volume"]
