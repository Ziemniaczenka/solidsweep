"""Is a point covered by a body on a planar path? By definition, not by looking at the swept faces.

A point is covered if the body is there at the start, or if the point meets the surface of the body at some time. Seen from
the body, the point moves backwards along the path. So this intersects a curve with all faces of the resting body.
"""

import numpy as np
from build123d import Solid
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.Geom import Geom_Curve
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.gp import gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_Intersector
from OCP.TopAbs import TopAbs_FACE, TopAbs_OUT

from .. import deadline
from ..geom.sampling import FaceGeometry
from ..geom.topo import unique
from ..oracle.field import BodyField, minimum
from .route import Route

SAMPLES = 97  # per slab
BLOCK = 2000  # points at once


class PathPointTest:
    def __init__(self, body: Solid, route: Route):
        self._route = route
        self._field = BodyField(body, rough=True)
        faces = [FaceGeometry(f) for f in unique(body.wrapped, TopAbs_FACE)]
        self._elementary = [_Surface(g) for g in faces if g._analytic]
        self._others = [IntCurvesFace_Intersector(g.face, 1e-9) for g in faces if not g._analytic]
        self._times = [np.linspace(s.first, s.last, SAMPLES) for s in route.slabs]
        self._shifts = [s.shift(t) for s, t in zip(route.slabs, self._times)]

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Fast, but a few points in 10,000 can be wrong: those that graze a surface."""
        result = self._field.inside(points)
        for start in range(0, len(points), BLOCK):
            deadline.check()
            mine = start + np.flatnonzero(~result[start : start + BLOCK])
            for k in range(len(self._route.slabs)):
                for surface in self._elementary:
                    mine = mine[~result[mine]]
                    near = mine[surface.in_reach(points[mine], self._shifts[k])]
                    if len(near):
                        result[near] = self._meets(points[near], k, surface)
        if self._others:
            for i in np.flatnonzero(~result):
                deadline.check()
                result[i] = self._meets_others(points[i])
        return result

    def _meets(self, points: np.ndarray, k: int, surface: "_Surface") -> np.ndarray:
        """Which points meet a face during slab k?"""
        slab, times = self._route.slabs[k], self._times[k]
        height = surface.height(points[:, None] - self._shifts[k][None])  # (N, SAMPLES)
        at = lambda i, w: surface.height(points[i] - slab.shift(w))
        i, j = np.nonzero(np.signbit(height[:, :-1]) != np.signbit(height[:, 1:]))
        low, high, below = times[j], times[j + 1], height[i, j]
        # a surface that is only grazed between two samples
        padded = np.pad(height, ((0, 0), (1, 1)), mode="edge")
        before, here, after = padded[:, :-2], padded[:, 1:-1], padded[:, 2:]
        nearest = (abs(here) <= abs(before)) & (abs(here) <= abs(after)) & (np.sign(before) == np.sign(after)) & (np.sign(here) == np.sign(after))
        step = np.linalg.norm(np.diff(self._shifts[k], axis=0), axis=1).max()
        p, q = np.nonzero(nearest & (abs(height) < step))
        if len(p):
            side = np.sign(height[p, q])
            start, end = times[np.maximum(q - 1, 0)], times[np.minimum(q + 1, len(times) - 1)]
            deepest, when = _deepest(lambda n, w: side[n] * at(p[n], w), start.copy(), end.copy(), 1e-9 * (slab.last - slab.first))
            hit = deepest < 0
            p, start, end, when, side, deepest = p[hit], start[hit], end[hit], when[hit], side[hit], deepest[hit]
            i = np.concatenate([i, p, p])
            low, high = np.concatenate([low, start, when]), np.concatenate([high, when, end])
            below = np.concatenate([below, side, side * deepest])
        result = np.zeros(len(points), bool)
        if not len(i):
            return result
        for _ in range(50):
            middle = (low + high) / 2
            first = np.signbit(at(i, middle)) == np.signbit(below)
            low, high = np.where(first, middle, low), np.where(first, high, middle)
            if (high - low).max() < 1e-12 * (slab.last - slab.first):
                break
        result[i[surface.holds(points[i] - slab.shift((low + high) / 2))]] = True
        return result

    def _meets_others(self, point: np.ndarray) -> bool:
        for slab in self._route.slabs:
            back = Geom_Curve.Mirrored(slab.piece.geom, gp_Pnt(0, 0, 0))
            curve = GeomAdaptor_Curve(Geom_Curve.Translated(back, gp_Vec(*(point + self._route.origin).tolist())), slab.first, slab.last)
            for face in self._others:
                face.Perform(curve, slab.first, slab.last)
                if face.IsDone() and face.NbPnt():
                    return True
        return False

    def surely(self, points: np.ndarray) -> np.ndarray:
        """By the distance to the body all along the way, instead of an intersection."""
        result = self._field.inside(points)
        for i in np.flatnonzero(~result):
            result[i] = any(self._closest(points[i], slab) <= 0 for slab in self._route.slabs)
        return result

    def _closest(self, point: np.ndarray, slab) -> float:
        times = np.linspace(slab.first, slab.last, 1501)
        low, high = self._field.mesh_bounds(point - slab.shift(times))
        guess = (low + high) / 2
        dips = np.r_[True, guess[1:] <= guess[:-1]] & np.r_[guess[:-1] <= guess[1:], True] & (low <= high.min())
        k = np.flatnonzero(dips)
        k = k[np.argsort(guess[k])[:40]]
        distance = lambda _, w: self._field.exact(point - slab.shift(w))
        a, b = times[np.maximum(k - 1, 0)], times[np.minimum(k + 1, len(times) - 1)]
        return float(min(distance(None, times[k]).min(), minimum(distance, a, b, np.full(len(k), 1e-9 * (slab.last - slab.first))).min()))


class _Surface:
    """A plane, cylinder, cone, sphere or torus without its borders, and the face on it."""

    def __init__(self, geometry: FaceGeometry):
        self.g = geometry
        (self.origin, *axes), self.radii = geometry._analytic
        self.axes = np.array(axes)

        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(geometry.face, box, False, False)
        self._low, self._high = (np.array([p.X(), p.Y(), p.Z()]) for p in (box.CornerMin(), box.CornerMax()))

    def in_reach(self, points: np.ndarray, shifts: np.ndarray) -> np.ndarray:
        """Which points can meet the face at all? Their box on the way has to touch the face's."""
        room = 0.01 * np.linalg.norm(np.ptp(shifts, axis=0)) + 1e-6  # the path between two samples
        return ((points - shifts.min(axis=0) >= self._low - room) & (points - shifts.max(axis=0) <= self._high + room)).all(axis=1)

    def _local(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.axes.T

    def height(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to the surface."""
        if self.g.type == GeomAbs_Plane:
            return (points - self.origin) @ self.axes[2]
        x, y, z = np.moveaxis(self._local(points), -1, 0)
        away = np.hypot(x, y)
        if self.g.type == GeomAbs_Cylinder:
            return away - self.radii[0]
        if self.g.type == GeomAbs_Cone:
            return (away - self.radii[0]) * np.cos(self.radii[1]) - z * np.sin(self.radii[1])
        if self.g.type == GeomAbs_Sphere:
            return np.hypot(away, z) - self.radii[0]
        return np.hypot(away - self.radii[0], z) - self.radii[1]

    def holds(self, points: np.ndarray) -> np.ndarray:
        """Are points on the surface inside the face?"""
        x, y, z = self._local(points).T
        if self.g.type == GeomAbs_Plane:
            uv = np.stack([x, y], axis=1)
        else:
            away = np.hypot(x, y)
            if self.g.type == GeomAbs_Cylinder:
                v = z
            elif self.g.type == GeomAbs_Cone:
                v = z / np.cos(self.radii[1])
            elif self.g.type == GeomAbs_Sphere:
                v = np.arctan2(z, away)
            else:
                v = self._into(np.arctan2(z, away - self.radii[0]), 1)
            uv = np.stack([self._into(np.arctan2(y, x), 0), v], axis=1)
        return np.array([s != TopAbs_OUT for s in self.g.state(uv)], bool)

    def _into(self, angle: np.ndarray, k: int) -> np.ndarray:
        low = self.g.low[k] - 1e-9
        return low + (angle - low) % (2 * np.pi)


def _deepest(f, a: np.ndarray, b: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """(smallest value, where) of many functions at once, by golden section. Stops early where it is below 0."""
    ratio, n = (np.sqrt(5) - 1) / 2, np.arange(len(a))
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(n, c), f(n, d)
    for _ in range(60):
        todo = np.flatnonzero((np.minimum(fc, fd) >= 0) & (b - a > tolerance))
        if not len(todo):
            break
        left = fc[todo] < fd[todo]
        lo, hi = todo[left], todo[~left]
        b[lo], d[lo], fd[lo] = d[lo], c[lo], fc[lo]
        c[lo] = b[lo] - ratio * (b[lo] - a[lo])
        fc[lo] = f(lo, c[lo])
        a[hi], c[hi], fc[hi] = c[hi], d[hi], fd[hi]
        d[hi] = a[hi] + ratio * (b[hi] - a[hi])
        fd[hi] = f(hi, d[hi])
    return np.minimum(fc, fd), np.where(fc < fd, c, d)
