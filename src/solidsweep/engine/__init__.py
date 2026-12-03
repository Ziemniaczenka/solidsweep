"""swept_volume(): the engine's entrance."""

from pathlib import Path

from build123d import Solid

from ..debug import Dump
from ..motion import Motion, MotionKind
from .result import SweepError, SweepReport, SweepResult
from .straight import sweep_straight


def swept_volume(body: Solid, motion: Motion, tolerance: float = 1e-4, *, clean: bool = True, debug: str | Path | None = None) -> SweepResult:
    """The volume `body` covers during `motion`.

    Every result is checked: valid, closed, doesn't cross itself, and right at random points. If no correct solid
    is found, this raises SweepError.

    Args:
        body: the moving solid, where the motion starts
        motion: LinearMotion or PathMotion. For now it has to be straight, without rotation
        tolerance: mm
        clean: join faces that were only cut on the way
        debug: folder for the intermediate shapes (or set the environment variable SOLIDSWEEP_DEBUG)
    """
    if not tolerance > 0:
        raise ValueError("the tolerance must be larger than 0")
    if motion.kind != MotionKind.STRAIGHT:
        raise NotImplementedError("only straight moves work for now: curved paths come with M5 and M7, rotation with M8")
    return sweep_straight(body, motion.poses([1.0])[1][0], tolerance, clean, Dump(debug))


__all__ = ["SweepError", "SweepReport", "SweepResult", "swept_volume"]
