"""The path of a planar motion without rotation, as the engine needs it: exact curves, cut into slabs of time.

Everything that happens on the way depends on one angle: phi, the direction of travel in the plane of the path. A surface
point whose normal points in the direction psi, seen in that plane, moves outwards as long as |psi - phi| < 90 degrees.
Within a slab phi only grows or only shrinks, and by less than 180 degrees, so a point changes sides once at most.

The clock of the engine is w, the curve's own parameter. How fast the body moves doesn't matter for the volume it covers,
and with w the curves and surfaces stay exact.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.Geom import Geom_BSplineCurve, Geom_Circle, Geom_Curve, Geom_Line
from OCP.GeomAbs import GeomAbs_Circle
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from ..geom.fit import sign_changes
from ..geom.nurbs import Curve
from ..geom.weld import CLOSE
from ..motion.frames import CORNER, Track
from ..motion.gizmo import GizmoMotion

STRAIGHT = 1e-10  # radians: a slab that turns less is straight
LARGEST_TURN = np.radians(100)  # per slab
TINY = 1e-6  # mm: turning that moves silhouettes less than this on the body doesn't count. Splines have such ripples


class Straight:
    """A straight piece of the path. Can do the same as a PathPiece."""

    kind = "line"

    def __init__(self, start: np.ndarray, end: np.ndarray):
        self.first, self.last = 0.0, float(np.linalg.norm(end - start))
        self.length, self._at, self._along = self.last, start, (end - start) / self.last
        self.geom: Geom_Curve = Geom_Line(gp_Pnt(*start.tolist()), gp_Dir(*self._along.tolist()))

    def __call__(self, w: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        w = np.asarray(w, float)
        zero = np.zeros((*w.shape, 3))
        return [self._at + w[..., None] * self._along, zero + self._along, zero][: derivatives + 1]

    def knots(self) -> np.ndarray:
        return np.empty(0)


class PathPiece:
    """A smooth piece of the path in the direction of travel that isn't straight, moved into the path's plane."""

    def __init__(self, curve: Curve, first: float, last: float, flatten: "_Flatten"):
        adaptor = BRepAdaptor_Curve(curve.edge)
        self.kind = "other"
        self.geom: Geom_Curve
        if adaptor.GetType() == GeomAbs_Circle:
            circle = adaptor.Circle()
            self.kind, self.radius = "circle", circle.Radius()
            position = circle.Position()
            z = np.array([position.Direction().X(), position.Direction().Y(), position.Direction().Z()])
            self.spin = float(np.sign(z @ flatten.normal)) * (-1 if curve.backwards else 1)  # +1: turns left around the normal
            center = circle.Location()
            self.center = flatten(np.array([[center.X(), center.Y(), center.Z()]]))[0]
            x = flatten(curve(np.array([first]))[0])[0] - self.center  # the angle starts where the path does
            self._x = x / np.linalg.norm(x)
            self._y = self.spin * np.cross(flatten.normal, self._x)
            self.first, self.last = 0.0, adaptor.LastParameter() - adaptor.FirstParameter()
            axes = gp_Ax2(gp_Pnt(*self.center.tolist()), gp_Dir(*(self.spin * flatten.normal).tolist()), gp_Dir(*self._x.tolist()))
            self.geom = Geom_Circle(axes, self.radius)
        else:
            self._curve, self.first, self.last = curve, first, last
            self._flatten = flatten
            spline = Geom_BSplineCurve.DownCast(curve.geom.Copy()) if hasattr(Geom_BSplineCurve, "DownCast") else curve.geom.Copy()
            for i in range(1, spline.NbPoles() + 1):
                p = spline.Pole(i)
                spline.SetPole(i, gp_Pnt(*flatten(np.array([[p.X(), p.Y(), p.Z()]]))[0].tolist()))
            self.geom = spline
        self.length = float(np.linalg.norm(np.diff(self(np.linspace(self.first, self.last, 257))[0], axis=0), axis=1).sum())

    def __call__(self, w: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        """Point and derivatives at w, each (N, 3)."""
        w = np.asarray(w, float)
        if self.kind == "circle":
            c, s = np.cos(w)[..., None], np.sin(w)[..., None]
            out = self.radius * (c * self._x + s * self._y)
            return [self.center + out, self.radius * (c * self._y - s * self._x), -out][: derivatives + 1]
        values = self._curve(w, derivatives)
        return [self._flatten(values[0]), *(self._flatten.direction(v) for v in values[1:])]

    def knots(self) -> np.ndarray:
        """Where the curve is less than infinitely smooth."""
        if self.kind != "other":
            return np.empty(0)
        return self._curve.knots[(self._curve.knots > self.first) & (self._curve.knots < self.last)]


class _Flatten:
    """Moves a path that is planar up to rounding exactly into its plane."""

    def __init__(self, origin: np.ndarray, normal: np.ndarray):
        self.origin, self.normal = origin, normal

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return points - ((points - self.origin) @ self.normal)[..., None] * self.normal

    def direction(self, v: np.ndarray) -> np.ndarray:
        return v - (v @ self.normal)[..., None] * self.normal

    def piece(self, curve: Curve, first: float, last: float) -> Straight | PathPiece:
        tangents = self.direction(curve(np.linspace(first, last, 65), 1)[1])
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        if np.linalg.norm(np.cross(tangents, tangents[0]), axis=1).max() < STRAIGHT:
            return Straight(*self(curve(np.array([first, last]))[0]))
        return PathPiece(curve, first, last, self)


@dataclass
class Slab:
    """A stretch of one path piece, from w = first to last, on which the direction turns one way."""

    route: "Route"
    piece: Straight | PathPiece
    first: float
    last: float
    phi0: float  # direction at the start, radians. Continuous from slab to slab, except at corners
    phi1: float

    def __post_init__(self):
        self.straight = abs(self.phi1 - self.phi0) < STRAIGHT
        near = np.geomspace(1e-8, 1e-3, 11)  # the direction may stand still at the ends
        shares = np.concatenate([near, np.linspace(0, 1, 513), 1 - near])
        self._w = np.unique(np.concatenate([self.first + shares * (self.last - self.first), self.knots()]))
        self._phi = self._angles(self._w)

    def knots(self) -> np.ndarray:
        k = self.piece.knots()
        return k[(k > self.first + 1e-9) & (k < self.last - 1e-9)]

    def shift(self, w: np.ndarray) -> np.ndarray:
        """How far the body has moved at w: (N, 3)."""
        return self.piece(w)[0] - self.route.origin

    def direction(self, w: np.ndarray) -> np.ndarray:
        """Unit vector of travel."""
        d = self.piece(w, 1)[1]
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def _angles(self, w: np.ndarray) -> np.ndarray:
        if self.straight:
            return np.full(np.shape(w), self.phi0)
        if self.piece.kind == "circle":
            return self.phi0 + self.piece.spin * (w - self.first)
        near = np.interp(w, [self.first, self.last], [self.phi0, self.phi1])
        phi = self.route.angle_of(self.direction(w))
        return phi + 2 * np.pi * np.round((near - phi) / (2 * np.pi))

    def angle(self, w: np.ndarray) -> np.ndarray:
        return self._angles(np.asarray(w, float))

    def when(self, phi: np.ndarray) -> np.ndarray:
        """The time at which the direction is phi. phi must lie between phi0 and phi1."""
        phi = np.asarray(phi, float)
        if self.piece.kind == "circle":
            return np.clip(self.first + (phi - self.phi0) / self.piece.spin, self.first, self.last)
        rising = self.phi1 > self.phi0
        table = self._phi if rising else -self._phi
        k = np.clip(np.searchsorted(table, phi if rising else -phi) - 1, 0, len(table) - 2)
        a, b = self._w[k], self._w[k + 1]
        w = a + (b - a) * np.clip((phi - self._phi[k]) / np.where(self._phi[k + 1] != self._phi[k], self._phi[k + 1] - self._phi[k], 1), 0, 1)
        for _ in range(60):  # Newton, and halving where it leaves the bracket
            _, d1, d2 = self.piece(w, 2)
            angle = self.route.angle_of(d1)
            off = angle - phi
            off -= 2 * np.pi * np.round(off / (2 * np.pi))
            before = off < 0 if rising else off > 0
            a, b = np.where(before, w, a), np.where(before, b, w)
            rate = (d1 @ self.route.x * (d2 @ self.route.y) - d1 @ self.route.y * (d2 @ self.route.x)) / (d1**2).sum(axis=-1)
            new = w - np.where(rate != 0, off / np.where(rate != 0, rate, 1), np.inf)
            new = np.where((new >= a) & (new <= b), new, (a + b) / 2)
            done = (abs(new - w) <= 1e-14 * (self.last - self.first)) | (abs(off) < 1e-15)
            w = new
            if done.all():
                break
        return np.clip(w, self.first, self.last)


class Route:
    """The slabs of a planar path, one after the other."""

    def __init__(self, motion: GizmoMotion, axes: Iterable[np.ndarray] = (), tolerance: float = 1e-4, normals: Iterable[np.ndarray] = (), size: float = 100.0, finely: bool = False):
        """axes: unit vectors of the body. The plane of the path is aligned with one of them if it nearly is already.
        normals: see special_normals(). Slabs better don't end almost where the path is parallel to such a face or edge
        size: of the body (mm)
        finely: end a slab wherever a spline is less smooth, and where it bends most or least"""
        track: Track = motion.track
        self.origin = track.evaluate(np.zeros(1), np.zeros(1, int))[0][0]
        pieces = [(p, p.curve(np.linspace(p.u0, p.u1, 257), 1)) for p in track.pieces]
        tangents = np.vstack([d / np.linalg.norm(d, axis=1, keepdims=True) for _, (_, d) in pieces])
        points = np.vstack([x for _, (x, _) in pieces])
        self.normal = np.linalg.svd(tangents)[2][2] if len(tangents) > 2 else None
        reach = max(np.linalg.norm(points - self.origin, axis=1).max(), track.length / 10)
        for axis in axes:
            if np.linalg.norm(np.cross(axis, self.normal)) * reach < tolerance / 4:
                self.normal = axis * np.sign(axis @ self.normal)
                break
        self.normal = self.normal * (np.sign(self.normal[abs(self.normal).argmax()]) or 1)
        self.planar = bool(abs((points - self.origin) @ self.normal).max() < tolerance / 4)
        if not self.planar:
            return
        flatten = _Flatten(self.origin, self.normal)
        self.x = flatten.direction(tangents[:1])[0]
        self.x /= np.linalg.norm(self.x)
        self.y = np.cross(self.normal, self.x)
        avoid = [float(self.angle_of(n)) + np.pi / 2 for n in normals if np.linalg.norm(np.cross(n, self.normal)) > 1e-6]
        self.slabs: list[Slab] = []
        self._tiny, self._flat, self.finely = TINY / size, tolerance / 10, finely
        for p, _ in pieces:
            self._add(flatten.piece(p.curve, p.u0, p.u1), avoid)
        for a, b in zip(self.slabs, self.slabs[1:]):  # small steps of the angle at a joint without a corner
            if abs(b.phi0 - a.phi1) < CORNER and a.straight != b.straight:
                straight, other = (a, b) if a.straight else (b, a)
                exact = straight.phi0
                if other is b:
                    other.phi0 = exact
                else:
                    other.phi1 = exact
        for k in reversed(range(len(self.slabs))):
            for end in (1, 0):
                if self._is_end(k + end):
                    self._straighten(k, end, avoid)

    def angle_of(self, v: np.ndarray) -> np.ndarray:
        """Direction of vectors, seen in the plane of the path."""
        return np.arctan2(v @ self.y, v @ self.x)

    def vector(self, angle: float) -> np.ndarray:
        return np.cos(angle) * self.x + np.sin(angle) * self.y

    def _is_end(self, k: int) -> bool:
        """Does the path end between slab k - 1 and k, or have a corner there?"""
        return self.corner(k) if 0 < k < len(self.slabs) else not self.closed

    def _straighten(self, k: int, end: int, avoid: Iterable[float]) -> None:
        """A path that ends 0.001 degrees after it was parallel to a flat face moves this face out by 0.000000005 mm, and
        nothing can separate its two positions. So if the face would move out by less than a tenth of the tolerance, the
        path goes on straight from there, exactly along the face. If that is shorter than the distance at which points
        are the same, the path just ends there. It's the same with an edge where a round face ends, or is cut in two: the
        silhouette would leave it by 0.0001 mm."""
        slab = self.slabs[k]
        if slab.straight:
            return
        ends = slab.shift(np.array([slab.first, slab.last]))
        low, high = sorted((slab.phi0, slab.phi1))
        found = []
        for angle in avoid:  # the path is parallel to the face or edge at this angle, and at every half turn from there
            phi = angle + np.pi * np.round((slab.phi1 if end else slab.phi0) / np.pi - angle / np.pi)
            if low < phi < high:
                w = float(slab.when(np.array([phi]))[0])
                way = ends[end] - slab.shift(np.array([w]))[0]
                if abs(way @ self.vector(phi + np.pi / 2)) < self._flat and slab.first < w < slab.last:
                    found.append((abs(float(way @ self.vector(phi))), phi, w))
        if not found:
            return
        length, phi, w = max(found)
        rest = (slab.first, w, slab.phi0, phi) if end else (w, slab.last, phi, slab.phi1)
        parts = [Slab(self, slab.piece, *rest)]
        if length > CLOSE:
            at, along = slab.shift(np.array([w]))[0] + self.origin, length * self.vector(phi)
            tail = Straight(at, at + along) if end else Straight(at - along, at)
            parts.append(Slab(self, tail, tail.first, tail.last, phi, phi))
        self.slabs[k : k + 1] = parts if end else parts[::-1]

    def _add(self, piece: Straight | PathPiece, avoid: Iterable[float]) -> None:
        near = np.geomspace(1e-9, 1e-3, 25)
        shares = np.concatenate([[0], near, np.linspace(0, 1, 513)[1:-1], 1 - near[::-1], [1]])
        w = np.unique(np.concatenate([piece.first + shares * (piece.last - piece.first), piece.knots()]))
        phi = np.unwrap(self.angle_of(piece(w, 1)[1]))
        if self.slabs:
            phi += 2 * np.pi * np.round((self.slabs[-1].phi1 - phi[0]) / (2 * np.pi))
        if piece.kind == "line":
            parts = [(piece.first, piece.last, phi[0], phi[0])]
        elif piece.kind == "circle":
            parts = [(piece.first, piece.last, phi[0], phi[0] + piece.spin * (piece.last - piece.first))]
        else:
            parts = self._runs(piece, w, phi)
        for a, b, start, end in parts:
            whole = Slab(self, piece, a, b, start, end)
            cuts = self._cuts(start, end, avoid)
            at = [a, *(float(whole.when(np.array([x]))[0]) for x in cuts), b]
            angles = [start, *cuts, end]
            self.slabs += [Slab(self, piece, *times, *directions) for times, directions in zip(zip(at, at[1:]), zip(angles, angles[1:]))]

    def _runs(self, piece: PathPiece, w: np.ndarray, phi: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Parts of a spline that turn one way, or practically not at all -> (first, last, direction there, and there)."""
        angle = lambda x: float((v := self.angle_of(piece(np.array([x]), 1)[1])[0]) + 2 * np.pi * np.round((np.interp(x, w, phi) - v) / (2 * np.pi)))
        marks = [piece.first, *self._inflections(piece, w), piece.last]
        angles = [angle(m) for m in marks]
        straight: list[list[float]] = []
        for a, b, start, end in zip(marks, marks[1:], angles, angles[1:]):
            if abs(end - start) > self._tiny:
                continue
            for k, way in ((0, -1), (1, 1)):  # on both sides, go on until the direction really changes
                x, level = (a, start) if k == 0 else (b, end)
                off = abs(phi - level) > self._tiny
                beyond = np.flatnonzero(off & ((w - x) * way > 0))
                if not len(beyond):
                    x = piece.last if k else piece.first
                else:
                    out = w[beyond[0] if k else beyond[-1]]
                    for _ in range(60):
                        m = (x + out) / 2
                        x, out = (x, m) if abs(angle(m) - level) > self._tiny else (m, out)
                a, b = (x, b) if k == 0 else (a, x)
            if straight and a <= straight[-1][1]:
                straight[-1][1] = b
            else:
                straight.append([a, b])
        result, at = [], piece.first
        for a, b in [*straight, [piece.last, piece.last]]:
            more = self._special(piece) if self.finely else []
            inner = [at, *sorted(m for m in marks[1:-1] + more if at < m < a), a]
            result += [(x, y, angle(x), angle(y)) for x, y in zip(inner, inner[1:]) if y > x]
            if b > a:
                direction = angle((a + b) / 2)
                result.append((a, b, direction, direction))
            at = b
        return result

    @staticmethod
    def _cuts(start: float, end: float, avoid: Iterable[float]) -> list[float]:
        """Directions where a long turn is cut: about evenly, but far from `avoid`, where much happens at once."""
        count = int(np.ceil(abs(end - start) / LARGEST_TURN))
        if count < 2:
            return []
        avoid, step, cuts = np.array(sorted(avoid)), (end - start) / count, []
        for k in range(1, count):
            options = start + step * (k + np.linspace(-0.12, 0.12, 49))
            if len(avoid):
                apart = abs((options[:, None] - avoid + np.pi / 2) % np.pi - np.pi / 2).min(axis=1)
                options = options[[int(np.argmax(np.minimum(apart, 0.05) - 1e-3 * abs(options - start - step * k)))]]
            else:
                options = options[[24]]
            cuts.append(float(options[0]))
        return cuts

    def _special(self, piece: PathPiece) -> list[float]:
        """Knots, and where the curvature has a maximum or minimum."""
        knots = piece.knots().tolist()

        def change(x):
            _, d1, d2, d3 = piece(x, 3)
            turn = np.cross(d1, d2) @ self.normal
            return (np.cross(d1, d3) @ self.normal) * (d1**2).sum(axis=1) - 3 * turn * (d1 * d2).sum(axis=1)

        marks = [piece.first, *knots, piece.last]
        return knots + [x for a, b in zip(marks, marks[1:]) for x in sign_changes(change, a, b, 33)]

    def _inflections(self, piece: PathPiece, w: np.ndarray) -> list[float]:
        """Where a spline stops turning left and starts turning right, or the other way."""

        def bend(x):
            _, d1, d2 = piece(x, 2)
            return (np.cross(d1, d2) @ self.normal) / np.linalg.norm(d1, axis=-1) ** 3

        step = 1e-10 * (piece.last - piece.first)  # the curvature can jump at a knot
        inner = np.sort(np.concatenate([w[1:-1] - step, w[1:-1] + step]))
        value = bend(inner)
        value = np.where(abs(value) * piece.length < 1e-9, 0, value)
        keep = np.flatnonzero(value)
        found = []
        for i, j in zip(keep, keep[1:]):
            if np.sign(value[i]) == np.sign(value[j]):
                if j - i > 8:  # a straight part in the middle of a spline
                    found += [inner[i], inner[j]]
                continue
            a, b = inner[i], inner[j]
            for _ in range(80):
                m = (a + b) / 2
                if np.sign(bend(np.array([m]))[0]) == np.sign(value[i]):
                    a = m
                else:
                    b = m
            found.append((a + b) / 2)
        return found

    @property
    def closed(self) -> bool:
        """Does the path end where it starts?"""
        a, b = self.slabs[0], self.slabs[-1]
        return bool(np.linalg.norm(a.shift(np.array([a.first])) - b.shift(np.array([b.last]))) < 1e-7)

    def corner(self, k: int) -> bool:
        """Does the direction jump between slab k - 1 and slab k? On a closed path slab 0 comes after the last."""
        a, b = self.slabs[k - 1], self.slabs[k]
        return abs((b.phi0 - a.phi1 + np.pi) % (2 * np.pi) - np.pi) > CORNER
