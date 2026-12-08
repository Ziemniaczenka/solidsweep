"""RevolveMotion: the body turns about a fixed axis, the way build123d's revolve() turns a face."""

import math

import numpy as np
from build123d import Axis, Location
from OCP.gp import gp_Trsf

from .base import Interval, MotionKind


class RevolveMotion:
    """The body turns by `revolution_arc` degrees about `axis`, from where it is.

    The sense is the one of build123d's revolve(): right-handed about the axis' direction. A negative angle turns the
    other way. At most one full turn.

    g(t) x = a + R(t θ) (x - a), with a on the axis and R the rotation about its direction.
    """

    kind = MotionKind.ROTATION

    def __init__(self, axis: Axis = Axis.Z, revolution_arc: float = 360.0):
        if not isinstance(axis, Axis):
            raise TypeError(f"the axis must be a build123d Axis, not {type(axis).__name__}")
        if not 0 < abs(revolution_arc) <= 360:
            raise ValueError(f"revolution_arc must be between -360 and 360 degrees, and not 0. It is {revolution_arc}")
        self.axis, self.revolution_arc = axis, float(revolution_arc)
        direction = np.array(tuple(axis.direction), float)
        self.origin = np.array(tuple(axis.position), float)  # a
        self.direction = direction / np.linalg.norm(direction) * math.copysign(1.0, revolution_arc)  # turning positively about it
        self.angle = math.radians(abs(revolution_arc))  # θ, radians, > 0

    @property
    def full(self) -> bool:
        return abs(self.revolution_arc) == 360

    def rotations(self, t: np.ndarray) -> np.ndarray:
        """R(t θ): (N, 3, 3)."""
        angle = self.angle * np.atleast_1d(np.asarray(t, float))
        x, y, z = self.direction
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        return np.eye(3)[None] + np.sin(angle)[:, None, None] * k + (1 - np.cos(angle))[:, None, None] * (k @ k)

    def poses(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rotation = self.rotations(t)
        return rotation, self.origin - rotation @ self.origin

    def body_velocity(self, t: np.ndarray, within: Interval | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Seen from the body, every point x moves with θ ω × (x - a), at all times."""
        count = len(np.atleast_1d(t))
        omega = self.angle * self.direction
        return np.tile(omega, (count, 1)), np.tile(-np.cross(omega, self.origin), (count, 1))

    def breakpoints(self) -> list[float]:
        return []

    def turning(self, ta: float, tb: float) -> float:
        return self.angle * (tb - ta)

    def location(self, t: float) -> Location:
        rotation, shift = self.poses(np.array([t]))
        transform = gp_Trsf()
        transform.SetValues(*(float(x) for row in np.hstack([rotation[0], shift[0][:, None]]) for x in row))
        return Location(transform)
