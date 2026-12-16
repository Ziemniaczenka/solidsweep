"""The smooth pieces of a planar path: straight lines, arcs and splines, moved exactly into the plane of the path.

CAD paths are parallel to a face of the body up to rounding, or up to a thousandth of a degree. Then a whole face changes
sides a moment too late, and leaves a sliver. So where a piece starts or ends almost parallel to a face, and using the
exact direction moves no point by more than the tolerance, it does (exact_pieces()). The pieces are put together again
end to end, so what comes later moves along.
"""

from dataclasses import dataclass, field

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.Geom import Geom_Circle, Geom_Curve, Geom_Line
from OCP.GeomAbs import GeomAbs_Circle
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from ..geom.nurbs import ArcLength, Curve
from ..motion.frames import CORNER

STRAIGHT = 1e-10  # radians: a piece that turns less is straight
_pnt, _dir = (lambda p: gp_Pnt(*p.tolist())), (lambda d: gp_Dir(*d.tolist()))


@dataclass
class PathPlane:
    origin: np.ndarray
    normal: np.ndarray
    x: np.ndarray  # angles in the plane count from here

    def __post_init__(self):
        self.x = self.flat(self.x)
        self.x /= np.linalg.norm(self.x)
        self.y = np.cross(self.normal, self.x)

    def flat(self, v: np.ndarray) -> np.ndarray:
        """Directions without their part across the plane."""
        return v - (v @ self.normal)[..., None] * self.normal

    def points(self, p: np.ndarray) -> np.ndarray:
        return self.origin + self.flat(p - self.origin)

    def angle_of(self, v: np.ndarray) -> np.ndarray:
        """Direction of vectors, seen in the plane."""
        return np.arctan2(v @ self.y, v @ self.x)

    def vector(self, angle: float) -> np.ndarray:
        return np.cos(angle) * self.x + np.sin(angle) * self.y


# --- pieces. piece(w, derivatives) gives the point at w and its derivatives, each (N, 3)
class Straight:
    kind = "line"

    def __init__(self, start: np.ndarray, end: np.ndarray):
        self.first, self.last = 0.0, float(np.linalg.norm(end - start))
        self.length, self._at, self._along = self.last, start, (end - start) / self.last
        self.geom: Geom_Curve = Geom_Line(_pnt(start), _dir(self._along))

    def __call__(self, w: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        w = np.asarray(w, float)
        zero = np.zeros((*w.shape, 3))
        return [self._at + w[..., None] * self._along, zero + self._along, zero][: derivatives + 1]

    def knots(self) -> np.ndarray:
        """Where the curve is less than infinitely smooth."""
        return np.empty(0)


class Arc:
    """w is the angle from the start."""

    kind = "circle"

    def __init__(self, plane: PathPlane, start: np.ndarray, angles: tuple[float, float], radius: float):
        self.radius, self.spin = radius, float(np.sign(angles[1] - angles[0]))  # +1: turns left around the normal
        self._y = plane.vector(angles[0])
        self._x = self.spin * np.cross(self._y, plane.normal)
        self.center = start - radius * self._x
        self.first, self.last = 0.0, abs(angles[1] - angles[0])
        self.length = radius * self.last
        self.geom: Geom_Curve = Geom_Circle(gp_Ax2(_pnt(self.center), _dir(self.spin * plane.normal), _dir(self._x)), radius)

    def __call__(self, w: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        w = np.asarray(w, float)
        c, s = np.cos(w)[..., None], np.sin(w)[..., None]
        out = self.radius * (c * self._x + s * self._y)
        return [self.center + out, self.radius * (c * self._y - s * self._x), -out][: derivatives + 1]

    def knots(self) -> np.ndarray:
        return np.empty(0)


class Bent:
    """Any other curve, as a spline."""

    kind = "other"

    def __init__(self, curve: Curve, first: float, last: float):
        self._curve, self.first, self.last, self.geom = curve, first, last, curve.geom
        self.length = float(np.linalg.norm(np.diff(self(np.linspace(first, last, 257))[0], axis=0), axis=1).sum())

    def __call__(self, w: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        return self._curve(w, derivatives)

    def knots(self) -> np.ndarray:
        return self._curve.knots[(self._curve.knots > self.first) & (self._curve.knots < self.last)]


Piece = Straight | Arc | Bent


# --- from the path to pieces
class _Draft:
    """A piece as it is drawn, and what it takes to turn its ends."""

    def __init__(self, found: ArcLength, plane: PathPlane):
        self.plane, curve = plane, found.curve
        self.first, self.last = found.u0, found.u1
        poles = plane.points(curve.poles)
        self.curve = curve.with_poles(poles)
        points, tangents = self.curve(np.linspace(self.first, self.last, 65), 1)
        self.points = points[[0, -1]]
        angle = np.unwrap(plane.angle_of(tangents))
        self.angles = [float(angle[0]), float(angle[-1])]  # of travel, at both ends
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        adaptor = BRepAdaptor_Curve(curve.edge)
        if np.linalg.norm(np.cross(tangents, tangents[0]), axis=1).max() < STRAIGHT:
            self.kind, way = "line", self.points[1] - self.points[0]
            self.angles = 2 * [float(plane.angle_of(way))]
            self.arms = 2 * [float(np.linalg.norm(way))]  # how far a point moves when the end turns by one radian
        elif adaptor.GetType() == GeomAbs_Circle:
            self.kind, self.radius = "circle", adaptor.Circle().Radius()
            spin = np.sign(self.angles[1] - self.angles[0])
            self.angles[1] = float(self.angles[0] + spin * (adaptor.LastParameter() - adaptor.FirstParameter()))
            self.arms = 2 * [self.radius]
        else:
            self.kind = "other"
            before = np.concatenate([[0], np.cumsum(curve.multiplicity)])
            start, end = (int(abs(curve.knots - u).argmin()) for u in (self.first, self.last))
            # the poles that decide the direction at the ends
            self._handles = [(i := before[start + 1] - curve.degree - 1, i + 1), (i := before[end] - 1, i - 1)]
            self.arms = []
            for (a, b), p in zip(self._handles, self.points):
                known = min(a, b) >= 0 and max(a, b) < len(poles) and np.linalg.norm(poles[a] - p) < 1e-9
                self.arms.append(max(float(np.linalg.norm(poles[b] - poles[a])), 1e-9) if known else np.inf)
            self._poles = poles

    def way(self, angles: list[float], longer: float = 0.0) -> np.ndarray:
        """From start to end, if the ends have these directions."""
        if self.kind == "line":
            along = self.plane.vector(angles[0])
            return ((self.points[1] - self.points[0]) @ along + longer) * along
        if self.kind == "circle":
            spin, (a, b) = np.sign(self.angles[1] - self.angles[0]), angles
            return spin * self.radius * np.cross(self.plane.vector(b) - self.plane.vector(a), self.plane.normal)
        return self.points[1] - self.points[0]

    def piece(self, start: np.ndarray, angles: list[float], longer: float = 0.0) -> Piece:
        if self.kind == "line":
            return Straight(start, start + self.way(angles, longer))
        if self.kind == "circle":
            return Arc(self.plane, start, (angles[0], angles[1]), self.radius)
        poles = self._poles.copy()
        for (a, b), want, have, sign in zip(self._handles, angles, self.angles, (1, -1)):
            if want != have:
                poles[b] = poles[a] + sign * np.linalg.norm(poles[b] - poles[a]) * self.plane.vector(want)
        return Bent(self.curve.with_poles(poles + start - self.points[0]), self.first, self.last)


@dataclass
class _Joint:
    """Ends of pieces that have the same direction: at a smooth joint, and at both ends of a line."""

    ends: list[tuple[int, int]] = field(default_factory=list)  # (piece, 0 start or 1 end)


def exact_pieces(found: list[ArcLength], plane: PathPlane, special: np.ndarray, room: float) -> tuple[list[Piece], float]:
    """The pieces of a path -> (pieces, how far a point of the path moves at most).

    special: angles at which the path is along or across a face or an axis of the body, and at every half turn from there
    room: how far points may move (mm)
    """
    drafts = [_Draft(f, plane) for f in found]
    closed = np.linalg.norm(drafts[0].points[0] - drafts[-1].points[1]) < 1e-7
    wanted = [list(d.angles) for d in drafts]
    turned = []
    for joint in _joints(drafts, closed):
        target = _target(drafts, joint, special, room)
        if target is not None:
            turned.append([(k, end, target(drafts[k].angles[end])) for k, end in joint.ends])
    for changes in [[c for t in turned for c in t]] if closed else turned:  # a closed path only closes if all of it changes
        before = [list(w) for w in wanted]
        for k, end, angle in changes:
            wanted[k][end] = angle
        if (longer := _close(drafts, wanted) if closed else np.zeros(len(drafts))) is None or _moves(drafts, wanted, longer) > room:
            wanted = before
    longer = _close(drafts, wanted) if closed else np.zeros(len(drafts))
    pieces, at = [], drafts[0].points[0]
    for d, angles, more in zip(drafts, wanted, longer if longer is not None else np.zeros(len(drafts))):
        pieces.append(d.piece(at, angles, more))
        at = pieces[-1](np.array([pieces[-1].last]))[0][0]
    return pieces, _moves(drafts, wanted, longer if longer is not None else np.zeros(len(drafts)))


def _joints(drafts: list[_Draft], closed: bool) -> list[_Joint]:
    result, n = [_Joint([(0, 0)])], len(drafts)
    for k, d in enumerate(drafts):
        if d.kind == "line":
            result[-1].ends.append((k, 1))
        else:
            result.append(_Joint([(k, 1)]))
        if k + 1 < n:
            if abs(_turn(d.angles[1], drafts[k + 1].angles[0])) < CORNER:
                result[-1].ends.append((k + 1, 0))
            else:
                result.append(_Joint([(k + 1, 0)]))
    if closed and len(result) > 1 and abs(_turn(drafts[-1].angles[1], drafts[0].angles[0])) < CORNER:
        result[0].ends += result.pop().ends
    return result


def _turn(a: float, b: float) -> float:
    return (b - a + np.pi) % (2 * np.pi) - np.pi


def _target(drafts: list[_Draft], joint: _Joint, special: np.ndarray, room: float):
    """The direction all ends of a joint can have, as a function of their angle now. None: they stay as they are."""
    angles, arms = (np.array([getattr(drafts[k], name)[end] for k, end in joint.ends]) for name in ("angles", "arms"))
    lines = [k for k, _ in joint.ends if drafts[k].kind == "line"]
    options = [(s, np.pi) for s in special]
    if lines and len({k for k, _ in joint.ends}) > 1:  # what comes before and after a line goes on exactly like it
        options.append((drafts[max(lines, key=lambda k: drafts[k].arms[0])].angles[0], 2 * np.pi))
    for angle, every in sorted(options, key=lambda o: (o[1], abs((angles[0] - o[0] + o[1] / 2) % o[1] - o[1] / 2))):
        nearest = lambda a, angle=angle, every=every: float(angle + every * np.round((a - angle) / every))
        if (abs(np.array([nearest(a) for a in angles]) - angles) * arms).max() <= room:
            return nearest
    return None


def _close(drafts: list[_Draft], wanted: list[list[float]]) -> np.ndarray | None:
    """How much longer each line has to be, so that a closed path stays closed. None if that isn't possible."""
    gap = sum(d.way(a) for d, a in zip(drafts, wanted))
    lines = [k for k, d in enumerate(drafts) if d.kind == "line"]
    longer = np.zeros(len(drafts))
    if lines and np.linalg.norm(gap) > 1e-13:
        along = np.array([drafts[k].plane.vector(wanted[k][0]) for k in lines])
        longer[lines] = np.linalg.lstsq(along.T, -gap, rcond=1e-9)[0]
        gap = gap + longer[lines] @ along
    return longer if np.linalg.norm(gap) < 1e-9 else None


def _moves(drafts: list[_Draft], wanted: list[list[float]], longer: np.ndarray) -> float:
    """How far the path moves at most, if it starts where it did."""
    most, at = 0.0, drafts[0].points[0]
    for d, angles, more in zip(drafts, wanted, longer):
        off = [at - d.points[0]]
        at = at + d.way(angles, more)
        off.append(at - d.points[1])
        inside = 0.0
        if d.kind == "circle":  # its center
            off.append(off[0] - d.way([d.angles[0], angles[0]]))
        elif d.kind == "other" and angles != d.angles:  # the poles next to its ends
            inside = max(abs(a - b) * arm for a, b, arm in zip(angles, d.angles, d.arms) if a != b)
        most = max(most, inside + max(float(np.linalg.norm(x)) for x in off))
    return most
