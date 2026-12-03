"""Which points does a moving body cover? (T2 in the plan)

A point y is covered if its inverse trajectory q(t) = g(t)^-1 y enters the resting body at some t. The signed
distance to the swept volume is the smallest signed distance of q(t) to the body: exact outside and on the
boundary. Inside it only says how deep the point gets in the body at best, which can be less than the true depth.

Time is searched by branch and bound: in an interval around t the distance can't change by more than
speed * half width. Intervals that can't matter are dropped, the others are halved.
"""

import numpy as np
from build123d import Solid
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Pnt

from ..motion import Motion, MotionKind
from .field import BodyField


class SweptOracle:
    def __init__(self, body: Solid, motion: Motion, deflection: float | None = None):
        self.motion, self.field = motion, BodyField(body, deflection)
        self._marks = np.array([0.0, *motion.breakpoints(), 1.0])
        self._dense = np.linspace(0, 1, 129)

    # --- trajectories
    def trajectory(self, y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """g(t)^-1 y for pairs of points and times: (N, 3)."""
        times, back = np.unique(t, return_inverse=True)  # the search uses the same few times for many points
        rotation, shift = self.motion.poses(times)
        return np.einsum("nji,nj->ni", rotation[back], y - shift[back])

    def _speed(self, y: np.ndarray) -> np.ndarray:
        """Highest speed of every point's inverse trajectory."""
        omega, v = self.motion.body_velocity(self._dense)
        if self.motion.kind != MotionKind.GENERAL:
            return np.full(len(y), np.linalg.norm(v, axis=1).max() * (1 + 1e-9))
        rotation, shift = self.motion.poses(self._dense)
        highest = np.zeros(len(y))
        for w, u, r, d in zip(omega, v, rotation, shift):
            highest = np.maximum(highest, np.linalg.norm(np.cross(w, (y - d) @ r) + u, axis=1))
        return 1.15 * highest  # sampled, so leave some room

    # --- inside or not
    def contains(self, y: np.ndarray) -> np.ndarray:
        """True for covered points.

        A point that only a corner or an edge of the body passes, and only for a moment, can be missed if it lies
        within about 0.02 mm of the boundary. signed_distance() finds those too.
        """
        y = np.asarray(y, float)
        inside, speed = np.zeros(len(y), bool), self._speed(y)
        steps = 32
        point = np.repeat(np.arange(len(y)), steps)
        middle, half = np.tile((np.arange(steps) + 0.5) / steps, len(y)), 0.5 / steps
        unclear = np.zeros(len(y), bool)
        use_mesh = False
        while len(point):
            q = self.trajectory(y[point], middle)
            low, high = self.field.mesh_bounds(q) if use_mesh else self.field.bounds(q)
            inside[point[high < 0]] = True
            open_ = (low <= speed[point] * half) & ~inside[point]
            point, middle = point[open_], middle[open_]
            if not len(point):
                break
            reach = speed[point] * half
            if use_mesh:  # shorter steps than the mesh is accurate don't help: the exact test decides
                stop = reach < 2 * self.field.near
                unclear[point[stop]] = True
                keep = ~unclear[point]
                point, middle = point[keep], middle[keep]
            use_mesh = use_mesh or reach.max() < self.field._step / 2
            half /= 2
            point, middle = np.repeat(point, 2), (middle[:, None] + [-half, half]).ravel()
        unclear = np.flatnonzero(unclear & ~inside)
        inside[unclear] = self.signed_distance(y[unclear], closer=False) < 0
        return inside

    # --- distance
    def signed_distance(self, y: np.ndarray, closer: bool = True) -> np.ndarray:
        """Smallest signed distance between the point's inverse trajectory and the body.

        Outside this is the distance to the swept volume, to about 1e-5 (points closer than 1e-4 may come out up to
        1e-4 too large). Inside the sign is certain and the depth is a good estimate, not more.
        """
        y = np.asarray(y, float)
        if not len(y):
            return np.zeros(0)
        near, speed = self.field.near, self._speed(y)
        resolution = np.maximum(self.field.diagonal / 150, speed / 400)
        best = np.full(len(y), np.inf)  # upper bound of the answer
        steps = 16
        point, middle, half = np.repeat(np.arange(len(y)), steps), np.tile((np.arange(steps) + 0.5) / steps, len(y)), 0.5 / steps
        while True:
            q = self.trajectory(y[point], middle)
            low, high = self.field.bounds(q)
            np.minimum.at(best, point, high)
            look = np.flatnonzero(low - speed[point] * half <= best[point])
            low[look], high[look] = self.field.mesh_bounds(q[look])
            np.minimum.at(best, point, high)
            keep = low - speed[point] * half <= best[point]
            point, middle, value = point[keep], middle[keep], high[keep]
            if (speed[point] * half <= resolution[point]).all():
                break
            half /= 2
            point, middle = np.repeat(point, 2), (middle[:, None] + [-half, half]).ravel()
        order = np.lexsort((middle, point))
        best = self._minimise(y, point[order], middle[order], value[order], half)
        # a dip can be narrower than the steps so far: a point that passes an edge while it runs close to a face
        straight = self.motion.kind == MotionKind.STRAIGHT
        for i in np.flatnonzero((best > (1e-6 if straight else 1e-4)) & (best < 4 * resolution)) if closer else ():
            best[i] = min(best[i], self._segment_distance(y[i])) if straight else self._look_closer(y[i], best[i], speed[i])
        return best

    def _segment_distance(self, y: np.ndarray) -> float:
        """Distance between the body and the whole inverse trajectory of a straight move, in one go."""
        a, b = (gp_Pnt(*p) for p in self.trajectory(np.stack([y, y]), np.array([0.0, 1.0])).tolist())
        return BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeEdge(a, b).Edge(), self.field.shape).Value()

    def _look_closer(self, y: np.ndarray, best: float, speed: float) -> float:
        """Search one point again, with steps that are short compared to the distance found so far."""
        half = 0.5 / 64
        middle = (np.arange(64) + 0.5) / 64
        while True:
            q = self.trajectory(np.broadcast_to(y, (len(middle), 3)), middle)
            middle = middle[self.field.mesh_bounds(q)[0] - speed * half < best]
            if not len(middle) or speed * half < best / 3:
                break
            half /= 2
            middle = (middle[:, None] + [-half, half]).ravel()
        if not len(middle):
            return best
        distance = lambda i, x: self.field.exact(self.trajectory(np.broadcast_to(y, (len(x), 3)), x))
        exact = distance(None, middle)
        lowest = middle[np.argsort(exact)[:6]]
        a, b = np.clip(lowest - 2 * half, 0, 1), np.clip(lowest + 2 * half, 0, 1)
        return min(best, exact.min(), _minimum(distance, a, b, np.full(len(a), 2e-6 / speed)).min())

    def _minimise(self, y: np.ndarray, point: np.ndarray, t: np.ndarray, value: np.ndarray, half: float) -> np.ndarray:
        """Exact minimum per point over the time intervals that are left (middles t, all equally wide, sorted).

        Over time the distance can have many dips, some as narrow as a V: where the point passes an edge of the body.
        So every dip that the mesh shows is searched on its own, the deepest first.
        """
        apart = (np.diff(point) > 0) | (np.diff(t) > 2.5 * half)
        step = np.diff(value)
        dips = np.flatnonzero(np.append(True, apart | (step <= 1e-9)) & np.append(apart | (step >= -1e-9), True))
        # Closer to the mesh than it is accurate, the sign isn't known. There, a point a little inside the body
        # gives a peak instead of a dip
        unsure = value <= 2 * self.field.near
        peaks = np.flatnonzero(unsure & np.append(True, apart | (step >= -1e-9)) & np.append(apart | (step <= 1e-9), True))
        speed, best = self._speed(y), np.full(len(y), np.inf)

        def search(samples: np.ndarray) -> None:
            who = point[samples]
            f = lambda i, x: self.field.exact(self.trajectory(y[who[i]], x))
            a, b = np.clip(t[samples] - 2 * half, 0, 1), np.clip(t[samples] + 2 * half, 0, 1)
            everyone = np.arange(len(samples))
            for found in (f(everyone, a), f(everyone, b), _minimum(f, a, b, 2e-5 / speed[who])):
                np.minimum.at(best, who, found)

        rank = _rank(point[dips], value[dips])
        search(dips[rank < 2])
        peaks = peaks[_rank(point[peaks], -value[peaks]) < 5]
        if len(peaks):
            depth = self.field.exact(self.trajectory(y[point[peaks]], t[peaks]))
            np.minimum.at(best, point[peaks], depth)
            inside = peaks[depth < -1e-6]
            if len(inside):
                search(inside)
        for first, last in ((2, 6), (6, 24)) if self.motion.kind != MotionKind.STRAIGHT else ():  # else: _segment_distance()
            chosen = dips[(rank >= first) & (rank < last)]
            chosen = chosen[best[point[chosen]] > 1e-5]  # on the boundary or inside already: no need to look on
            if len(chosen):
                search(chosen)
        return best

    # --- the box everything happens in
    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """Corners of a box that contains the swept volume."""
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        t = np.unique(np.concatenate([np.linspace(0, 1, 257), self._marks]))
        for r, d in zip(*self.motion.poses(t)):
            points = self.field.vertices @ r.T + d
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
        slack = self.field.near + 1e-3 * (high - low).max()
        return low - slack, high + slack


def _rank(group: np.ndarray, value: np.ndarray) -> np.ndarray:
    """0 for the lowest value of each group, 1 for the next... Equal values: those far apart come first."""
    spread = (np.arange(len(group)) * 0.6180339887) % 1
    order = np.lexsort((spread, np.round(value, 7), group))
    rank = np.empty(len(group), int)
    rank[order] = np.arange(len(group)) - np.searchsorted(group[order], group[order])
    return rank


def _minimum(f, a: np.ndarray, b: np.ndarray, tolerance: np.ndarray, rounds: int = 40) -> np.ndarray:
    """Brent's bounded minimisation for many functions at once. f(i, x): values of the functions number i at x."""
    golden = (3 - np.sqrt(5)) / 2
    everyone = np.arange(len(a))
    x = a + golden * (b - a)
    w, v = x.copy(), x.copy()
    fx = f(everyone, x)
    fw, fv = fx.copy(), fx.copy()
    d, e = np.zeros_like(a), np.zeros_like(a)
    for _ in range(rounds):
        middle = (a + b) / 2
        i = np.flatnonzero(abs(x - middle) > 2 * tolerance - (b - a) / 2)
        if not len(i):
            break
        r, q = (x - w)[i] * (fx - fv)[i], (x - v)[i] * (fx - fw)[i]
        p = (x - v)[i] * q - (x - w)[i] * r
        q = 2 * (q - r)
        p = np.where(q > 0, -p, p)
        q = abs(q)
        parabola = (abs(p) < abs(q * e[i] / 2)) & (p > q * (a - x)[i]) & (p < q * (b - x)[i])
        rest = np.where(x[i] >= middle[i], (a - x)[i], (b - x)[i])
        e[i] = np.where(parabola, d[i], rest)
        d[i] = np.where(parabola, p / np.where(q > 0, q, 1), golden * rest)
        u = x[i] + np.where(abs(d[i]) >= tolerance[i], d[i], np.where(d[i] >= 0, tolerance[i], -tolerance[i]))
        u = np.clip(u, a[i], b[i])
        fu = f(i, u)
        better = fu <= fx[i]
        a[i] = np.where(better, np.where(u >= x[i], x[i], a[i]), np.where(u < x[i], u, a[i]))
        b[i] = np.where(better, np.where(u >= x[i], b[i], x[i]), np.where(u < x[i], b[i], u))
        second = ~better & ((fu <= fw[i]) | (w[i] == x[i]))
        third = ~better & ~second & ((fu <= fv[i]) | (v[i] == x[i]) | (v[i] == w[i]))
        v[i], fv[i] = np.where(better | second, w[i], np.where(third, u, v[i])), np.where(better | second, fw[i], np.where(third, fu, fv[i]))
        w[i], fw[i] = np.where(better, x[i], np.where(second, u, w[i])), np.where(better, fx[i], np.where(second, fu, fw[i]))
        x[i], fx[i] = np.where(better, u, x[i]), np.where(better, fu, fx[i])
    return fx
