"""Rotation laws: functions of s (fraction of the path length) that give a rotation about the gizmo's axes."""

from collections.abc import Callable, Sequence

import numpy as np
from build123d import Location, Rotation, Vector, VectorLike
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as SciRotation

from .rotations import about, orthonormal, rotation_angle

RotationLaw = Callable[[float], "Rotation | np.ndarray"]
Angle = float | Callable[[float], float]
Direction = VectorLike | Callable[[float], VectorLike]

_AXES = {"X": np.eye(3)[0], "Y": np.eye(3)[1], "Z": np.eye(3)[2]}


def angles(x: Angle = 0, y: Angle = 0, z: Angle = 0, order: str = "XYZ") -> RotationLaw:
    """Turn about the gizmo's X, Y and Z axes. Degrees: numbers or functions of s.

    The order counts as soon as two angles are used. The axes turn with the gizmo: "XYZ" turns about X, then
    about the new Y, then about the new Z, like build123d's Rotation(x, y, z).
    """
    if sorted(order) != ["X", "Y", "Z"]:
        raise ValueError(f"order must contain X, Y and Z once each, not {order!r}")
    given = {"X": x, "Y": y, "Z": z}

    def law(s: float) -> np.ndarray:
        result = np.eye(3)
        for name in order:
            angle = given[name]
            result = result @ about(_AXES[name], np.radians(angle(s) if callable(angle) else angle))
        return result

    return law


def gizmo_axes(x_dir: Direction, z_dir: Direction) -> RotationLaw:
    """Where the gizmo's X and Z axes point at s, in start-gizmo coordinates. Vectors or functions of s.

    Z is taken as given. X is made perpendicular to it.
    """

    def at(direction: Direction, s: float) -> np.ndarray:
        return np.array(tuple(Vector(direction(s) if callable(direction) else direction)))

    def law(s: float) -> np.ndarray:
        x, z = at(x_dir, s), at(z_dir, s)
        lengths = np.linalg.norm(x) * np.linalg.norm(z)
        if not np.linalg.norm(np.cross(x, z)) > 1e-9 * lengths:
            raise ValueError(f"gizmo_axes: x_dir and z_dir are parallel (or zero) at s = {s:g}")
        z = z / np.linalg.norm(z)
        x = x - (x @ z) * z
        x = x / np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])

    return law


def keyframes(points: Sequence[tuple[float, float]], interpolation: str = "linear", axis: str | VectorLike = "X") -> RotationLaw:
    """Turn about one gizmo axis through (s, degrees) points. "linear" or "smooth" (cubic).

    The kinks of "linear" are handled for you: no need to pass them as `breaks`.
    """
    s, degrees = np.array(sorted(points), float).T
    if len(s) < 2 or (np.diff(s) <= 0).any():
        raise ValueError("keyframes needs at least 2 points with different s values")
    direction = _AXES[axis] if isinstance(axis, str) else np.array(tuple(Vector(axis).normalized()))
    if interpolation == "linear":
        value = lambda at: np.interp(at, s, degrees)
    elif interpolation == "smooth":
        spline = CubicSpline(s, degrees, bc_type="natural")
        value = lambda at: spline(np.clip(at, s[0], s[-1]))
    else:
        raise ValueError(f'interpolation must be "linear" or "smooth", not {interpolation!r}')

    def law(at: float) -> np.ndarray:
        return about(direction, np.radians(value(at)))

    law.breaks = [float(b) for b in s if 0 < b < 1]
    return law


def to_matrix(value, s: float) -> np.ndarray:
    """What a law may return -> a rotation matrix. Quaternions are (x, y, z, w), like scipy and OCCT."""
    if isinstance(value, Location):
        trsf = value.wrapped.Transformation()
        return np.array([[trsf.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    matrix = np.asarray(value, float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"the rotation law returned a value that isn't finite at s = {s:g}")
    if matrix.shape == (4,):
        return SciRotation.from_quat(matrix).as_matrix()
    if matrix.shape != (3, 3) or abs(matrix @ matrix.T - np.eye(3)).max() > 1e-6 or np.linalg.det(matrix) < 0:
        raise ValueError(f"the rotation law must return a Rotation, a 3 x 3 rotation matrix or a quaternion (s = {s:g})")
    return orthonormal(matrix)


class Law:
    """A user's law (and twist) as one vectorised function of s, starting at the identity."""

    def __init__(self, rotation: RotationLaw | None, twist: Angle | None, twist_axis: np.ndarray, breaks: Sequence[float]):
        self.rotation, self.twist, self.axis = rotation, twist, twist_axis
        inner = {float(b) for b in (*breaks, *getattr(rotation, "breaks", ()))}
        if any(not 0 <= b <= 1 for b in inner):
            raise ValueError("breaks must lie between 0 and 1")
        self.breaks = sorted(b for b in inner if 1e-9 < b < 1 - 1e-9)
        self.is_identity = rotation is None and (twist is None or (not callable(twist) and twist == 0))
        self._start = np.eye(3) if rotation is None else to_matrix(rotation(0.0), 0.0)
        self._twist_start = self._twist(0.0)
        if not self.is_identity:
            self._check_continuous()

    def _twist(self, s: float) -> float:
        if self.twist is None:
            return 0.0
        degrees = self.twist(s) if callable(self.twist) else self.twist * s
        if not np.isfinite(degrees):
            raise ValueError(f"twist isn't finite at s = {s:g}")
        return float(np.radians(degrees))

    def __call__(self, s: np.ndarray) -> np.ndarray:
        """(N, 3, 3). The twist comes first, about the travel direction; the law turns the twisted gizmo."""
        s = np.asarray(s, float)
        if self.is_identity:
            return np.broadcast_to(np.eye(3), s.shape + (3, 3)).copy()
        unique, back = np.unique(s, return_inverse=True)
        result = about(self.axis, np.array([self._twist(float(x)) for x in unique]) - self._twist_start)
        if self.rotation is not None:
            result = result @ self._start.T @ np.stack([to_matrix(self.rotation(float(x)), float(x)) for x in unique])
        return result[back.reshape(s.shape)]

    def _check_continuous(self) -> None:
        s = np.linspace(0, 1, 257)
        values = self(s)
        k = int(np.argmax(rotation_angle(values[:-1], values[1:])))
        lo, hi = s[k], s[k + 1]
        for _ in range(30):  # a jump keeps its size when the step shrinks
            mid = (lo + hi) / 2
            a, b, c = self(np.array([lo, mid, hi]))
            lo, hi = (lo, mid) if rotation_angle(a, b) > rotation_angle(b, c) else (mid, hi)
        a, b = self(np.array([lo, hi]))
        if rotation_angle(a, b) > 1e-4:
            raise ValueError(f"the rotation law jumps at s = {lo:.4g}: it must be continuous")
