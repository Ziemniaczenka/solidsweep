"""swept_volume(): the engine's entrance."""

import math
from pathlib import Path

import numpy as np
from build123d import Solid

from .. import deadline
from ..debug import Dump
from ..geom.arrange import AreaError
from ..geom.prepare import PrepareError
from ..geom.split import SplitError
from ..geom.tracer import TraceError
from ..motion import Motion, MotionKind
from .assemble import point_text
from .axis import pierce_points
from .curved import sweep_along
from .full_turn import sweep_full_turn
from .moves import Rotation
from .result import OCCT_ERRORS, STAGES, SweepError, SweepReport, SweepResult
from .straight import box_corners, sweep_straight


def swept_volume(
    body: Solid,
    motion: Motion,
    *,
    tolerance: float = 1e-4,
    clean: bool = True,
    max_gap: float | None = None,
    method: str | None = None,
    debug: str | Path | None = None,
    time_limit: float | None = 300.0,
) -> SweepResult:
    """The volume `body` covers during `motion`, and a report of how it was made.

        result = swept_volume(solid, LinearMotion((0, 20, 0)), debug="debug")
        result.solid, result.report

    Every result is checked: valid, closed, doesn't cross itself, and right at random points. If no correct solid
    is found, this raises SweepError. solid_sweep() and solid_revolve() call this for each solid of a part.

    Args:
        body: the moving solid, where the motion starts
        motion: LinearMotion, PathMotion or RevolveMotion. A path has to lie in a plane, and the body may not turn on
            it: a motion with FOLLOW, twist or a rotation law raises NotImplementedError
        tolerance: mm. The arguments after `motion` have to be given by name
        clean: join faces that were only cut on the way
        max_gap: mm. Where two faces touch at a very flat angle, OCCT sometimes ends their curve too early and leaves a gap.
            Corners and edges shorter than 0.2 mm may have gaps up to this, and the report warns then. Long edges never
            may: such a gap once hid a wrong solid. 0: no gaps at all, the result is rejected instead. None: 0.02 mm
        method: for tests only. "fuse" or "cells" uses only this way to build the result. By default (None) one
            follows the other. A full turn has only one way
        debug: folder for the intermediate shapes (or set the environment variable SOLIDSWEEP_DEBUG)
        time_limit: seconds for the whole sweep. Then it stops with a SweepError, which lists the solids rejected until then. None: no limit
    """
    if not tolerance > 0:
        raise ValueError("the tolerance must be larger than 0")
    if max_gap is not None and not max_gap >= 0:
        raise ValueError("max_gap can't be negative")
    if method not in (None, "fuse", "cells"):
        raise ValueError(f'method must be "fuse", "cells" or None, not {method!r}')
    if motion.kind not in (MotionKind.STRAIGHT, MotionKind.TRANSLATION, MotionKind.ROTATION):
        raise NotImplementedError(
            "a body that turns on its way (FOLLOW, twist, a rotation law) isn't supported yet. What works: straight moves, "
            "paths in a plane without rotation, and turns about a fixed axis (solid_revolve() or RevolveMotion). "
            "Following a circular arc is such a turn"
        )
    report, partial = SweepReport(), None
    try:
        with deadline.limited(time_limit):
            if motion.kind == MotionKind.TRANSLATION:
                return sweep_along(body, motion, tolerance, clean, report, Dump(debug), method, max_gap)
            if motion.kind == MotionKind.ROTATION:
                rotation = Rotation(motion.origin, motion.direction, motion.angle)
                rotation.scale = max(float(rotation.radius(box_corners(body.wrapped)).max()), 1e-9)
                if (2 * math.pi - rotation.angle) * rotation.scale <= tolerance / 4:  # what is left of a full turn moves nothing by more than that
                    return sweep_full_turn(body, rotation, tolerance, clean, report, Dump(debug), max_gap)
                partial = rotation
                return sweep_straight(body, rotation, tolerance, clean, report, Dump(debug), method, max_gap=max_gap)
            return sweep_straight(body, motion.poses([1.0])[1][0], tolerance, clean, report, Dump(debug), method, max_gap=max_gap)
    except deadline.TimeUp as up:
        raise SweepError(up.advice(STAGES.get(report.stage, report.stage))) from None
    except SweepError as problem:
        if not report.warnings and partial is None:
            raise
        raise SweepError("\n  ".join([_pierced(body, partial) + str(problem), *report.warnings])) from problem.__cause__
    except (PrepareError, TraceError, SplitError, AreaError, np.linalg.LinAlgError, *OCCT_ERRORS) as problem:
        message = f"no correct solid found. {type(problem).__name__}: {problem}"
        raise SweepError("\n  ".join([_pierced(body, partial) + message, *report.warnings])) from problem


def _pierced(body: Solid, partial: Rotation | None) -> str:
    """Why a partial turn may have failed: the axis passes through the body's surface. Walls then meet the body only at
    the axis, and OCCT's Booleans fail there. Empty if it doesn't, or if the move isn't a partial turn."""
    where = [] if partial is None else pierce_points(body.wrapped, partial)
    if not where:
        return ""
    more = f" (and {len(where) - 1} more)" if len(where) > 1 else ""
    return (
        f"the axis passes through the body's surface at {point_text(where[0])}{more}. Partial turns of such bodies aren't "
        "supported yet. A full turn (revolution_arc=360) works.\n  "
    )


__all__ = ["SweepError", "SweepReport", "SweepResult", "swept_volume"]
