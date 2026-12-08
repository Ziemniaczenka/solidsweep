"""What the engine needs to know about a motion: where the body is at time t and how fast its points move."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol, runtime_checkable

import numpy as np
from build123d import Location

Interval = tuple[float, float]


class MotionKind(Enum):
    STRAIGHT = auto()  # no rotation, constant velocity
    TRANSLATION = auto()  # no rotation
    ROTATION = auto()  # turning about a fixed axis, and nothing else
    GENERAL = auto()  # rotation present


@dataclass(frozen=True)
class MotionInterval:
    """A piece of the motion the engine handles in one go."""

    ta: float
    tb: float


@runtime_checkable
class Motion(Protocol):
    """A rigid motion g(t) x = R(t) x + d(t) for t in [0, 1], with g(0) = identity.

    `within` names the smooth piece t belongs to. It matters only at a break point, where the velocity
    jumps: there it selects the side.
    """

    kind: MotionKind

    def poses(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # R (N, 3, 3), d (N, 3)
    def body_velocity(self, t: np.ndarray, within: Interval | None = None) -> tuple[np.ndarray, np.ndarray]: ...  # Omega (N, 3), V (N, 3)
    def breakpoints(self) -> list[float]: ...  # times where the velocity may jump, without 0 and 1
    def turning(self, ta: float, tb: float) -> float: ...  # radians the tangent or the body turns
    def location(self, t: float) -> Location: ...  # g(t) as a build123d Location
