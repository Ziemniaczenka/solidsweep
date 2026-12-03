"""The motion of a body that rides on a path with its gizmo: a point plus three axes attached to the body.

    g(s) x = Gamma(s) + M(s) A^T (x - a)        M(s) = B(s) * law(s)

a = gizmo origin at the start (on the path start), A = its axes at the start, Gamma = path,
B = A under FIXED, P(s) P(0)^-1 A under FOLLOW (P = the path frame), law = twist and rotation law, starting at 1.
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from build123d import Location, Vector, VectorLike
from OCP.gp import gp_Trsf

from .base import Interval, MotionKind
from .frames import CORNER, Frames, Track, smallest_turn
from .laws import Law, to_matrix
from .rotations import about, angle_between, axis_angle, orthonormal, rotation_angle


class SweepOrientation(Enum):
    FIXED = auto()  # the gizmo axes keep their start directions
    FOLLOW = auto()  # the gizmo axes turn with the path; gizmo Z stays on the tangent


def to_location(rotation: np.ndarray, shift: np.ndarray) -> Location:
    trsf = gp_Trsf()
    trsf.SetValues(*(float(x) for row, d in zip(orthonormal(rotation), shift) for x in (*row, d)))
    return Location(trsf)


def attach(anchor: VectorLike | Location | None, start: np.ndarray, tangent: np.ndarray, follow: bool) -> tuple[Location, np.ndarray | None]:
    """Put the gizmo on the path start -> (how the body has to move first, gizmo axes or None for the default)."""
    if anchor is None:
        return Location(), None
    if not isinstance(anchor, Location):
        return to_location(np.eye(3), start - np.array(tuple(Vector(anchor)))), None
    origin, axes = np.array(tuple(anchor.position)), to_matrix(anchor, 0)
    turn = smallest_turn(axes[:, 2], tangent) if follow else np.eye(3)
    return to_location(turn, start - turn @ origin), turn @ axes


@dataclass
class _Run:
    """A stretch of time on a smooth part of the motion, from s0 to s1."""

    t0: float
    t1: float
    s0: float
    s1: float


@dataclass
class _Corner:
    """A stretch of time that only turns the body about a path corner (FOLLOW), starting from `frame`."""

    t0: float
    t1: float
    s: float
    frame: np.ndarray
    axis: np.ndarray
    angle: float


class GizmoMotion:
    """Motion of a body on a Track. Time t equals s, except when FOLLOW meets corners: turning there takes time too."""

    def __init__(self, track: Track, frames: Frames | None, law: Law, axes: np.ndarray):
        self.track, self.frames, self.law, self.axes = track, frames, law, axes
        self.origin = track.evaluate(np.zeros(1), np.zeros(1, int))[0][0]
        self._rotates = frames is not None or not law.is_identity
        self._back = None if frames is None else frames(np.zeros(1), np.zeros(1, int))[0].T @ axes  # P(0)^-1 A
        self._build_timeline()
        if self._rotates:
            self.kind = MotionKind.GENERAL
        else:
            self.kind = MotionKind.STRAIGHT if track.is_straight else MotionKind.TRANSLATION

    def _build_timeline(self):
        marks, corners = set(self.law.breaks), []
        for k, (s, bend, curvature_jump) in enumerate(self.track.joints()):
            if bend > CORNER:
                marks.add(s)
                if self.frames is not None:
                    before, after = self.frames(np.array([s, s]), np.array([k, k + 1]))
                    corners.append((s, before, *axis_angle(after @ before.T)))
            elif self.frames is not None and curvature_jump > 1e-9:
                marks.add(s)  # the turning speed jumps here
        for s, *_ in corners:  # one split point, also when a law break is (nearly) on the corner
            marks = {m for m in marks if abs(m - s) > 1e-9} | {s}
        marks = [0.0, *sorted(marks), 1.0]
        extra = {s: angle / (2 * np.pi) for s, _, _, angle in corners}  # a 90 degree corner takes 1/4 of the path's time
        total, t, self._cells = 1 + sum(extra.values()), 0.0, []
        for a, b in zip(marks, marks[1:]):
            self._cells.append(_Run(t / total, (t + b - a) / total, a, b))
            t += b - a
            for s, frame, axis, angle in corners:
                if s == b:
                    self._cells.append(_Corner(t / total, (t + angle / (2 * np.pi)) / total, s, frame, axis, angle))
                    t += angle / (2 * np.pi)
        self._cells[-1].t1 = 1.0
        self._bounds = np.array([c.t0 for c in self._cells] + [1.0])

    # --- the Motion interface
    def breakpoints(self) -> list[float]:
        return [float(b) for b in self._bounds[1:-1]]

    def s_at(self, t: np.ndarray) -> np.ndarray:
        """Fraction of the path length covered at time t."""
        t = np.atleast_1d(np.asarray(t, float))
        return self._per_cell(t, self._cell_of(t, None), self._s, ())

    def poses(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.atleast_1d(np.asarray(t, float))
        cell = self._cell_of(t, None)
        point = self._per_cell(t, cell, lambda c, x: self._path(c, x)[0], (3,))
        if not self._rotates:
            return np.broadcast_to(np.eye(3), (len(t), 3, 3)).copy(), point - self.origin
        turned = self._per_cell(t, cell, self._gizmo, (3, 3)) @ self.axes.T
        return turned, point - turned @ self.origin

    def body_velocity(self, t: np.ndarray, within: Interval | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Omega and V with v(x, t) = Omega x x + V: the velocity of the body point x, in body coordinates."""
        t = np.atleast_1d(np.asarray(t, float))
        cell = self._cell_of(t, within)
        travel = self._per_cell(t, cell, self._travel, (3,))
        if not self._rotates:
            return np.zeros((len(t), 3)), travel
        turned = self._per_cell(t, cell, self._gizmo, (3, 3)) @ self.axes.T
        omega = np.einsum("nji,nj->ni", turned, self._per_cell(t, cell, self._spin, (3,)))
        return omega, np.einsum("nji,nj->ni", turned, travel) - np.cross(omega, self.origin)

    def turning(self, ta: float, tb: float) -> float:
        """Radians the tangent or the body turns between ta and tb, whichever is more. Jumps at corners don't count."""
        total = 0.0
        for c in self._cells:
            a, b = max(ta, c.t0), min(tb, c.t1)
            if b <= a:
                continue
            t = np.linspace(a, b, 129)
            bend = turn = 0.0
            if isinstance(c, _Run):
                tangent = self._path(c, t)[1]
                bend = angle_between(tangent[:-1], tangent[1:]).sum()
            if self._rotates:
                gizmo = self._gizmo(c, t)
                turn = rotation_angle(gizmo[:-1], gizmo[1:]).sum()
            total += max(float(bend), float(turn))
        return total

    def location(self, t: float) -> Location:
        rotation, shift = self.poses(np.array([t]))
        return to_location(rotation[0], shift[0])

    # --- one cell at a time
    def _cell_of(self, t: np.ndarray, within: Interval | None) -> np.ndarray:
        if within is not None:
            t = np.clip(t, within[0] + 1e-9, max(within[1] - 1e-9, within[0] + 1e-9))
        return np.clip(np.searchsorted(self._bounds, t, side="right") - 1, 0, len(self._cells) - 1)

    def _per_cell(self, t, cell, function, shape) -> np.ndarray:
        result = np.empty((len(t), *shape))
        for k in np.unique(cell):
            mine = cell == k
            result[mine] = function(self._cells[k], t[mine])
        return result

    def _s(self, c, t: np.ndarray) -> np.ndarray:
        if isinstance(c, _Corner):
            return np.full(len(t), c.s)
        return np.clip(c.s0 + (t - c.t0) * (c.s1 - c.s0) / (c.t1 - c.t0), c.s0, c.s1)

    def _piece(self, c, s: np.ndarray) -> np.ndarray:
        return self.track.piece_of(s, None if isinstance(c, _Corner) else (c.s0, c.s1))

    def _path(self, c, t: np.ndarray):
        s = self._s(c, t)
        return self.track.evaluate(s, self._piece(c, s))

    def _gizmo(self, c, t: np.ndarray) -> np.ndarray:
        """M(t): the gizmo's axes in the world."""
        s = self._s(c, t)
        return self._base(c, t, s) @ self.law(s)

    def _base(self, c, t: np.ndarray, s: np.ndarray) -> np.ndarray:
        """B(t): the gizmo's axes without twist and law."""
        if self.frames is None:
            return np.broadcast_to(self.axes, (len(t), 3, 3))
        if isinstance(c, _Corner):
            return about(c.axis, c.angle * np.clip((t - c.t0) / (c.t1 - c.t0), 0, 1)) @ c.frame @ self._back
        return self.frames(s, self._piece(c, s)) @ self._back

    def _travel(self, c, t: np.ndarray) -> np.ndarray:
        """Velocity of the gizmo's origin."""
        if isinstance(c, _Corner):
            return np.zeros((len(t), 3))
        return self._path(c, t)[1] * self.track.length * (c.s1 - c.s0) / (c.t1 - c.t0)

    def _spin(self, c, t: np.ndarray) -> np.ndarray:
        """Angular velocity in the world."""
        if isinstance(c, _Corner):
            return np.broadcast_to(c.axis * c.angle / (c.t1 - c.t0), (len(t), 3)).copy()
        if self.frames is not None and not self.frames.minimising:
            rate = (c.t1 - c.t0) / (c.s1 - c.s0)
            knots = self.track.knots[(self.track.knots > c.s0 + 1e-9) & (self.track.knots < c.s1 - 1e-9)]
            return _angular_velocity(lambda x: self._gizmo(c, x), t, np.concatenate([[c.t0], c.t0 + (knots - c.s0) * rate, [c.t1]]))
        # known for the frame, numerical for the law
        rate, spin = (c.s1 - c.s0) / (c.t1 - c.t0), np.zeros((len(t), 3))
        if self.frames is not None:
            _, tangent, curvature = self._path(c, t)
            spin += np.cross(tangent, curvature) * self.track.length * rate
        if not self.law.is_identity:
            s = self._s(c, t)
            spin += np.einsum("nij,nj->ni", self._base(c, t, s), _angular_velocity(self.law, s, np.array([c.s0, c.s1]))) * rate
        return spin


def _angular_velocity(matrices, x: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """w with dM/dx = [w]x M, by a 5 point difference that never steps over a mark (M has kinks there)."""
    k = np.clip(np.searchsorted(marks, x, side="right") - 1, 0, len(marks) - 2)
    lo, hi = marks[k], marks[k + 1]
    h = np.minimum(5e-4, (hi - lo) / 8)
    center = np.clip(x, lo + 2 * h, hi - 2 * h)
    offsets = np.arange(-2, 3)
    samples = matrices((center[:, None] + h[:, None] * offsets).ravel()).reshape(len(x), 5, 3, 3)
    at = (x - center) / h
    weights = np.zeros((len(x), 5))  # derivative of the polynomial through the 5 samples
    for i, xi in enumerate(offsets):
        others = [o for o in offsets if o != xi]
        scale = np.prod([xi - o for o in others])
        weights[:, i] = sum(np.prod([at - o for o in others if o != skipped], axis=0) for skipped in others) / scale
    rate = np.einsum("nk,nkij->nij", weights, samples) / h[:, None, None]
    w = rate @ np.swapaxes(matrices(x), -1, -2)
    return np.stack([w[:, 2, 1] - w[:, 1, 2], w[:, 0, 2] - w[:, 2, 0], w[:, 1, 0] - w[:, 0, 1]], axis=-1) / 2
