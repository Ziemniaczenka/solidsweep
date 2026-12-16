"""Solid sweep for build123d: the volume a solid covers while it moves.

The public functions are solid_sweep() and solid_revolve(). swept_volume() with a motion does the same and also returns
a report. Rotation on a path (orientation, rotation laws, twist) is planned: the motions in solidsweep.motion already
take it, but swept_volume() raises NotImplementedError for it.
"""

from .api import solid_revolve, solid_sweep
from .engine import SweepError, SweepReport, SweepResult, swept_volume
from .motion import LinearMotion, PathMotion, RevolveMotion

__all__ = [
    "LinearMotion", "PathMotion", "RevolveMotion", "SweepError", "SweepReport", "SweepResult",
    "solid_revolve", "solid_sweep", "swept_volume",
]  # fmt: skip
