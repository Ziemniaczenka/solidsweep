"""What the engine returns."""

import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from build123d import Solid

# what OCCT raises. In C++ they all are a Standard_Failure, but not in Python
OCCT_ERRORS = tuple(
    {
        c
        for name, module in list(sys.modules.items())
        if name.startswith("OCP")
        for c in vars(module).values()
        if isinstance(c, type) and issubclass(c, Exception)
    }
)


class SweepError(RuntimeError):
    """No correct solid was found. The engine never returns one that failed a check."""


@dataclass
class SweepReport:
    """How a result was made."""

    intervals: list[tuple[float, float]] = field(default_factory=list)
    body_faces: int = 0
    pieces: int = 0  # faces after cutting along the silhouettes
    front: int = 0  # of these: pieces that move outwards
    fused: int = 0  # of these: pieces whose sweep runs into the body, so that a Boolean was needed
    fit_error: float = 0.0  # mm: largest distance between a fitted curve and the true one
    fuzzy: float = 0.0  # mm: tolerance of the Boolean, if there was one
    fallback_used: bool = False  # the result comes from the cell method (trimmer.py)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage
    stage: str = ""  # the stage that runs now, or ran last

    def warn_if_almost_parallel(self, angle: float) -> None:
        """angle: radians, 0 if there is no reason to warn"""
        if angle:
            self.warnings.append(
                f"the move is {np.degrees(angle):.2g} degrees off being exactly along or across a face or an axis of the body. "
                "That's hard to compute. Make it exact if you can, or allow a larger tolerance: then the engine does"
            )

    def __str__(self) -> str:
        method = "the cell method" if self.fallback_used else "faces and Booleans"
        times = ", ".join(f"{stage} {seconds:.1f} s" for stage, seconds in self.timings.items())
        lines = [
            f"{self.body_faces} body faces, cut into {self.pieces} pieces, {self.front} of them in front ({self.fused} needed a Boolean)",
            f"built with {method}. Largest fit error {self.fit_error:.2g} mm" + (f", Boolean tolerance {self.fuzzy:.2g} mm" if self.fuzzy else ""),
            f"time: {times} (total {sum(self.timings.values()):.1f} s)",
        ]  # fmt: skip
        return "\n".join(lines + [f"warning: {w}" for w in self.warnings])

    @contextmanager
    def timed(self, stage: str):
        start, self.stage = perf_counter(), stage
        try:
            yield
        finally:
            self.timings[stage] = self.timings.get(stage, 0.0) + perf_counter() - start


STAGES = {  # what the stages do, for messages
    "prepare": "preparing the body",
    "split": "cutting faces along the silhouettes",
    "merge": "joining cuts that aren't needed",
    "boundary": "building the faces of the boundary",
    "prisms": "extruding the faces",
    "assemble": "putting the faces together",
    "fuse": "fusing",
    "cells": "in the cell method",
    "contacts": "cutting faces where they touch",
    "validate": "checking a result",
    "unify": "joining faces",
}


@dataclass
class SweepResult:
    """What swept_volume() returns: the checked solid, and how it was made (print(result.report))."""

    solid: Solid
    report: SweepReport
