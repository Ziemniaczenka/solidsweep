"""Curves f = 0 on a trimmed face, where f is a function of point and normal (for silhouettes: normal . velocity).

Works in the unit square of normalised parameters (a, b). Steps:
1. Find where the lines of a grid cross f = 0, and link these points cell by cell: marching squares. Where two curves
   cross each other (a saddle of f on f = 0), they get a common node.
2. Find where f = 0 leaves the face: walk along its border, a hair inside. Looking inside instead of on the border
   also works where f = 0 all along a border, e.g. where a fillet runs out into a flat face.
3. Cut the curves there, drop what lies outside the trimmed face, and fit splines.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve2d
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.Geom import Geom_BSplineCurve, Geom_Circle, Geom_Curve, Geom_Line
from OCP.Geom2d import Geom2d_BSplineCurve, Geom2d_Curve, Geom2d_Line
from OCP.gp import gp_Ax2, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopoDS import TopoDS, TopoDS_Edge

from .. import deadline
from .fit import interpolate, to_curve
from .sampling import FaceGeometry, interior_points
from .topo import explore

Field = Callable[[np.ndarray, np.ndarray], np.ndarray]  # f(points, normals) -> (N,)

INSET = 1e-6  # "a hair inside", as a fraction of the face's size in u and v
ZERO = 1e-9  # |f| below this counts as 0 (f is about 1 at most)
_PLACES = np.array([0.2, 0.5, 0.8])


class TraceError(RuntimeError):
    """The curve can't be traced reliably."""


@dataclass
class CurveEnd:
    """Where a traced curve ends: on a border edge (at its parameter), or at a node inside the face."""

    point: np.ndarray
    uv: np.ndarray
    edge: TopoDS_Edge | None = None
    parameter: float = 0.0


@dataclass
class TracedCurve:
    """A piece of f = 0 on a face. `curve` and `pcurve` run from `first` to `last` with the same parameter."""

    curve: Geom_Curve
    pcurve: Geom2d_Curve
    first: float
    last: float
    start: CurveEnd | None  # None for a closed loop
    end: CurveEnd | None
    points: np.ndarray  # (N, 3) samples along the curve
    uv: np.ndarray
    error: float  # largest distance found between the splines and the true curve

    @property
    def closed(self) -> bool:
        return self.start is None


def trace(geometry: FaceGeometry, field: Field, tolerance: float = 1e-7, negligible: float = 0.0, beside: float = 1e-4) -> list[TracedCurve]:
    """All curves with field = 0 on a face. Borders of the face on which the field is 0 don't count.

    beside: a curve that is closer to a border than this, as a fraction of the face's size in u and v, is the border
    negligible: leave out curves that run beside the border all the way, if the strip between them hardly matters. For a
    silhouette, taking the strip for a part of the other side moves the swept boundary by the distance between the strip
    and the wall that the silhouette draws. Such strips make edges and faces too small for OCCT, and the
    curves can be next to impossible to fit.
    """
    return _Tracer(geometry, field, tolerance, negligible, beside).run()


def cut_at_folds(geometry: FaceGeometry, curves: list[TracedCurve], along: np.ndarray | Callable[[np.ndarray], np.ndarray]) -> list[TracedCurve]:
    """Cut silhouette curves where they run along the move.

    along: the direction of the move, or a function that gives it at (N, 3) points

    The wall that such a curve sweeps folds back on itself there. One face with a fold in it is something OCCT can't
    intersect. Two faces that meet at the fold are better.

    Each piece gets curves of its own that end at the fold. The wall's surface is made from them. If it went on past the
    fold, points near it would have two places on the surface.
    """
    result = []
    for curve in curves:
        t = np.linspace(curve.first, curve.last, 401)
        side = _side_of_move(geometry, curve, along, t)
        change = np.flatnonzero((side[:-1] > 0) != (side[1:] > 0))
        lo, hi = t[change], t[change + 1]
        for _ in range(50 if len(change) else 0):
            middle = (lo + hi) / 2
            same = (_side_of_move(geometry, curve, along, middle) > 0) == (side[change] > 0)
            lo, hi = np.where(same, middle, lo), np.where(same, hi, middle)
        folds = [f for f in (lo + hi) / 2 if min(_chord(curve, curve.first, f), _chord(curve, f, curve.last)) > 1e-4]
        result += cut_curve(curve, folds) if folds else [curve]
    return result


def _side_of_move(geometry: FaceGeometry, curve: TracedCurve, along, t: np.ndarray) -> np.ndarray:
    """Sine of the angle from the curve to the move (times its speed, for a turn). Both lie in the surface, so it has a sign."""
    tangents, uv, points = np.empty((len(t), 3)), np.empty((len(t), 2)), np.empty((len(t), 3))
    p, d = gp_Pnt(), gp_Vec()
    for i, x in enumerate(t.tolist()):
        curve.curve.D1(x, p, d)
        tangents[i] = d.X(), d.Y(), d.Z()
        points[i] = p.X(), p.Y(), p.Z()
        at = curve.pcurve.Value(x)
        uv[i] = at.X(), at.Y()
    normals = geometry.evaluate(uv)[1]
    direction = along(points) if callable(along) else along
    return (np.cross(tangents, direction) * normals).sum(axis=1) / np.maximum(np.linalg.norm(tangents, axis=1), 1e-300)


def _chord(curve: TracedCurve, a: float, b: float) -> float:
    return curve.curve.Value(float(a)).Distance(curve.curve.Value(float(b)))


def cut_curve(curve: TracedCurve, at: list[float]) -> list[TracedCurve]:
    """The pieces of a curve between these parameters. The cuts become nodes inside the face."""
    ends = []
    for t in at:
        p, q = curve.curve.Value(float(t)), curve.pcurve.Value(float(t))
        ends.append(CurveEnd(np.array([p.X(), p.Y(), p.Z()]), np.array([q.X(), q.Y()])))
    marks = [(curve.first, curve.start), *zip(at, ends), (curve.last, curve.end)]
    if curve.closed:  # the loop's own first point becomes a node, too
        p, q = curve.curve.Value(curve.first), curve.pcurve.Value(curve.first)
        node = CurveEnd(np.array([p.X(), p.Y(), p.Z()]), np.array([q.X(), q.Y()]))
        marks[0], marks[-1] = (curve.first, node), (curve.last, node)
    result = []
    for (a, start), (b, end) in zip(marks, marks[1:]):
        piece = replace(curve, first=float(a), last=float(b), start=start, end=end)
        if isinstance(curve.curve, Geom_BSplineCurve) and isinstance(curve.pcurve, Geom2d_BSplineCurve):
            piece.curve, piece.pcurve = curve.curve.Copy(), curve.pcurve.Copy()
            piece.curve.Segment(piece.first, piece.last)
            piece.pcurve.Segment(piece.first, piece.last)
        result.append(piece)
    return result


class _Tracer:
    def __init__(self, geometry: FaceGeometry, field: Field, tolerance: float, negligible: float, beside: float):
        self.g, self.field, self.tolerance, self.negligible, self.beside = geometry, field, tolerance, negligible, beside

    def f(self, ab: np.ndarray) -> np.ndarray:
        return self.field(*self.g.evaluate(self.g.to_uv(ab)))

    def points(self, ab: np.ndarray) -> np.ndarray:
        return self.g.evaluate(self.g.to_uv(ab))[0]

    def run(self) -> list[TracedCurve]:
        cells = self.g.grid_size()
        for _ in range(3):
            chains = self._march(*cells)
            if chains is not None:
                break
            cells = cells[0] * 2, cells[1] * 2
        if not chains:
            return []
        self._borders, self._border = [], None
        crossings = self._border_crossings()
        pieces = [piece for chain in self._attach(chains, crossings) for piece in self._cut(*chain)]
        deadline.check()
        return [self._fit(*piece) for piece in pieces if not self._beside_the_border(piece[0])]

    def _beside_the_border(self, chain: np.ndarray) -> bool:
        if not self.negligible:
            return False
        if self._border is None:
            lines = [b._at(np.linspace(b.first, b.last, 200))[0] for b in self._borders]
            self._border = [(line, self.points(line)) for line in lines]
            inner = self.g.to_ab(interior_points(self.g, 30))
            self._majority = np.sign(np.sign(self.f(inner)).sum()) if len(inner) else 0
        if not self._majority:
            return False
        at = np.linspace(0, len(chain) - 1, max(25, len(chain)))  # a short curve can be known at its ends only
        chain = self._onto(np.stack([np.interp(at, np.arange(len(chain)), chain[:, i]) for i in (0, 1)], axis=1))
        points = self.points(chain)
        # without the curve, the smaller part counts as a part of the larger one. So look to the side of the smaller part
        to_smaller = -self._majority * self._gradient(chain)
        width, nearest = np.full(len(points), np.inf), np.empty_like(chain)
        for line, on_line in self._border:
            a, d = on_line[:-1], np.diff(on_line, axis=0)
            t = np.clip(np.einsum("nki,ki->nk", points[:, None] - a, d) / np.maximum((d * d).sum(axis=1), 1e-300), 0, 1)
            distance = np.linalg.norm(points[:, None] - a - t[..., None] * d, axis=-1)
            there = line[:-1] + t[..., None] * np.diff(line, axis=0) - chain[:, None]
            distance = np.where(np.einsum("nki,ni->nk", there, to_smaller) > 0, distance, np.inf)
            k, rows = distance.argmin(axis=1), np.arange(len(points))
            closer = distance[rows, k] < width
            width[closer] = distance[rows, k][closer]
            nearest[closer] = (line[k] + t[rows, k][:, None] * (line[k + 1] - line[k]))[closer]
        if not width.max() < 0.03 * np.linalg.norm(np.diff(points, axis=0), axis=1).sum():
            return False  # not a strip: the border that was found may be the one the curve ends on
        # how far the strip is from the wall through the curve, whose normal is the normal there
        shares = np.arange(1, 5) / 4
        across = chain[:, None] + shares[:, None] * (nearest - chain)[:, None]
        normals = self.g.evaluate(self.g.to_uv(chain))[1]
        strip = self.points(across.reshape(-1, 2)).reshape(len(chain), -1, 3)
        return bool(abs(np.einsum("nki,ni->nk", strip - points[:, None], normals)).max() < self.negligible)

    # --- 1. marching squares
    def _march(self, m: int, n: int) -> list | None:
        """Chains of (a, b) points on f = 0, each with True if it is closed. None: the grid is too coarse."""
        a, b = _grid_lines(m), _grid_lines(n)
        aa, bb = np.meshgrid(a, b, indexing="ij")
        values = self.f(np.stack([aa, bb], axis=-1).reshape(-1, 2)).reshape(aa.shape)
        if abs(values).max() < ZERO:
            return []
        positive = values > 0
        centers = np.stack(np.meshgrid((a[1:] + a[:-1]) / 2, (b[1:] + b[:-1]) / 2, indexing="ij"), axis=-1)
        center = self.f(centers.reshape(-1, 2)).reshape(m, n) > 0
        same = (positive[:-1, :-1] == positive[1:, :-1]) & (positive[:-1, :-1] == positive[:-1, 1:]) & (positive[:-1, :-1] == positive[1:, 1:])
        if (same & (center != positive[:-1, :-1])).any():  # an island smaller than a cell
            return None

        # crossings of f = 0 with the grid lines. Key: (direction, i, j) = the grid edge that starts at node (i, j)
        i0, j0 = np.nonzero(positive[:-1] != positive[1:])
        i1, j1 = np.nonzero(positive[:, :-1] != positive[:, 1:])
        starts = np.concatenate([np.stack([a[i0], b[j0]], 1), np.stack([a[i1], b[j1]], 1)])
        ends = np.concatenate([np.stack([a[i0 + 1], b[j0]], 1), np.stack([a[i1], b[j1 + 1]], 1)])
        if not len(starts):
            return []
        found = self._roots(starts, ends)
        keys = [(0, i, j) for i, j in zip(i0.tolist(), j0.tolist())] + [(1, i, j) for i, j in zip(i1.tolist(), j1.tolist())]
        point = dict(zip(keys, found))

        links = defaultdict(list)
        nodes = {}

        def link(p, q):
            links[p].append(q)
            links[q].append(p)

        for i, j in {c for d, a, b in keys for c in ([(a, b), (a, b - 1)] if d == 0 else [(a, b), (a - 1, b)])}:
            if not (0 <= i < m and 0 <= j < n):
                continue
            around = [k for k in ((0, i, j), (1, i + 1, j), (0, i, j + 1), (1, i, j)) if k in point]  # bottom, right, top, left
            if len(around) == 2:
                link(*around)
            elif len(around) == 4:
                saddle = self._saddle(a[i : i + 2], b[j : j + 2])
                middle = center[i, j] if saddle is None else saddle[1] > 0  # at the saddle, if there is one in the cell
                if saddle is not None and saddle[2]:
                    nodes["node", i, j] = saddle[0]
                    for k in around:
                        link(k, ("node", i, j))
                elif middle == positive[i, j]:  # the corner (i, j) is connected with the opposite one
                    link(around[0], around[1])
                    link(around[2], around[3])
                else:
                    link(around[0], around[3])
                    link(around[1], around[2])
        point |= nodes

        chains, used = [], set()
        ends_first = sorted(links, key=lambda k: (len(links[k]) == 2, str(k)))
        for start in ends_first:
            for step in links[start]:
                if (start, step) in used:
                    continue
                path = [start, step]
                used |= {(start, step), (step, start)}
                while len(links[path[-1]]) == 2 and path[-1] != start:
                    following = next((k for k in links[path[-1]] if (path[-1], k) not in used), None)
                    if following is None:
                        break
                    used |= {(path[-1], following), (following, path[-1])}
                    path.append(following)
                closed = path[-1] == start and start not in nodes
                chains.append((np.array([point[k] for k in path]), closed, path[0] in nodes, path[-1] in nodes))
        return chains

    def _roots(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Points on the segments p-q where f changes sign (the ITP method would do; this is Ridder's)."""
        fp, fq = self.f(p), self.f(q)
        for _ in range(60):
            middle = (p + q) / 2
            fm = self.f(middle)
            s = np.sqrt(np.maximum(fm**2 - fp * fq, 0))
            shift = np.where(s > 0, np.sign(fp - fq) * fm / np.where(s > 0, s, 1), 0)
            new = middle + (middle - p) * np.clip(shift, -1, 1)[:, None]
            fn = self.f(new)
            # keep the smallest bracket that is known
            order = [(p, fp), (q, fq), (middle, fm), (new, fn)]
            direction = q - p
            length2 = np.maximum((direction**2).sum(1), 1e-300)
            at = np.stack([((x - p) * direction).sum(1) / length2 for x, _ in order])
            value = np.stack([y for _, y in order])
            positive_p = fp > 0
            same = (value > 0) == positive_p
            lo = np.where(same, at, -np.inf).max(axis=0)
            hi = np.where(~same, at, np.inf).min(axis=0)
            lo_i, hi_i = np.where(same, at, -np.inf).argmax(axis=0), np.where(~same, at, np.inf).argmin(axis=0)
            rows = np.arange(len(p))
            p, q, fp, fq = p + lo[:, None] * direction, p + hi[:, None] * direction, value[lo_i, rows], value[hi_i, rows]
            if np.abs(q - p).max() < 1e-13 or np.minimum(abs(fp), abs(fq)).max() < 1e-15:
                break
        return np.where((abs(fp) < abs(fq))[:, None], p, q)

    def _gradient(self, ab: np.ndarray, h: float = 1e-5) -> np.ndarray:
        shifts = np.array([[h, 0], [-h, 0], [0, h], [0, -h]])
        values = self.f((ab[:, None] + shifts).reshape(-1, 2)).reshape(len(ab), 4)
        return np.stack([values[:, 0] - values[:, 1], values[:, 2] - values[:, 3]], axis=1) / (2 * h)

    def _saddle(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, bool] | None:
        """The saddle of f in a cell, its value there, and whether two branches of f = 0 cross in it.

        They do if the value is 0. Otherwise they pass each other, and the sign says on which sides.
        """
        x, h = np.array([a.mean(), b.mean()]), 1e-4
        low, high = np.array([a[0], b[0]]), np.array([a[1], b[1]])
        room = high - low
        for _ in range(30):
            around = np.array([x, x + [h, 0], x - [h, 0], x + [0, h], x - [0, h], x + [h, h], x - [h, h], x + [h, -h], x + [-h, h]])
            f = self.f(around)
            gradient = np.array([f[1] - f[2], f[3] - f[4]]) / (2 * h)
            mixed = (f[5] + f[6] - f[7] - f[8]) / (4 * h * h)
            hessian = np.array([[(f[1] + f[2] - 2 * f[0]) / h**2, mixed], [mixed, (f[3] + f[4] - 2 * f[0]) / h**2]])
            if abs(np.linalg.det(hessian)) < 1e-12:
                return None
            step = np.linalg.solve(hessian, -gradient)
            x = x + step
            if (x < low - room).any() or (x > high + room).any():
                return None
            if abs(step).max() < 1e-12:
                break
        curvature = abs(np.linalg.eigvalsh(hessian)).min()
        neck = 2 * np.sqrt(2 * abs(self.f(x[None])[0]) / curvature)  # gap between the two branches
        size = np.linalg.norm(np.diff(self.points(np.array([x, np.clip(x + 1e-3, 0, 1)])), axis=0)) / (1e-3 * np.sqrt(2))
        if (x < low - 0.1 * room).any() or (x > high + 0.1 * room).any():
            return None
        return x, float(self.f(x[None])[0]), bool(neck * size < 1e-5)

    # --- 2. where f = 0 leaves the face
    def _border_crossings(self) -> list[CurveEnd]:
        crossings = []
        for wire in explore(self.g.face.Oriented(TopAbs_FORWARD), TopAbs_WIRE):
            borders = [_Border(self.g, TopoDS.Edge(e), c) for e, c in _wire_edges(wire, TopoDS.Face(self.g.face.Oriented(TopAbs_FORWARD)))]
            if not borders:
                continue
            self._borders += borders
            samples = [b.samples() for b in borders]
            values = [self.f(b.inside(w, INSET)) for b, w in zip(borders, samples)]
            for k, (border, w, value) in enumerate(zip(borders, samples, values)):
                change = np.flatnonzero((value[:-1] > 0) != (value[1:] > 0))
                if len(change):
                    crossings += self._on_border(border, w[change], w[change + 1])
                following = (k + 1) % len(borders)
                if (value[-1] > 0) != (values[following][0] > 0):  # the curve leaves right through the corner
                    crossings.append(border.end_at(border.last))
        return crossings

    def _on_border(self, border: "_Border", lo: np.ndarray, hi: np.ndarray) -> list[CurveEnd]:
        """Crossings between the parameters lo and hi. f is looked at from two distances inside, and extrapolated."""
        at = []
        for inset in (INSET, 2 * INSET):
            a, b = lo.copy(), hi.copy()
            fa = self.f(border.inside(a, inset)) > 0
            fb = self.f(border.inside(b, inset)) > 0
            for _ in range(50):
                middle = (a + b) / 2
                fm = self.f(border.inside(middle, inset)) > 0
                a, b = np.where(fm == fa, middle, a), np.where(fm == fa, b, middle)
            at.append(np.where(fa != fb, (a + b) / 2, np.nan))
        at = np.where(np.isnan(at[1]), at[0], 2 * at[0] - at[1])
        low, high = sorted((border.first, border.last))
        at = np.clip(at, low, high)
        return [border.end_at(self._root_on_border(border, w, abs(b - a), low, high)) for w, a, b in zip(at.tolist(), lo.tolist(), hi.tolist())]

    def _root_on_border(self, border: "_Border", near: float, step: float, low: float, high: float) -> float:
        """Where f isn't 0 along the border, its root on the border itself is more accurate than one seen from inside.
        At a flat angle it can be a few steps away."""
        w = np.unique(np.clip(np.concatenate([near + step * np.linspace(-4, 4, 33), near + 1e-3 * step * np.linspace(-4, 4, 9)]), low, high))
        f = self.f(border.inside(w, 0))
        change = np.flatnonzero((np.sign(f[:-1]) != np.sign(f[1:])) & (np.minimum(abs(f[:-1]), abs(f[1:])) > 1e-13))
        if not len(change) or abs(f).max() < 1e-8:
            return near
        k = change[abs((w[change] + w[change + 1]) / 2 - near).argmin()]
        a, b, side = w[k], w[k + 1], np.sign(f[k])
        for _ in range(60):
            middle = (a + b) / 2
            if np.sign(self.f(border.inside(np.array([middle]), 0))[0]) == side:
                a = middle
            else:
                b = middle
        return float((a + b) / 2)

    # --- 3. cut, drop, fit
    def _attach(self, chains: list, crossings: list[CurveEnd]):
        """Find the curve each crossing belongs to -> (chain, closed, [(position along it, crossing)], nodes at the ends)."""
        cuts = [[] for _ in chains]
        for crossing in crossings:
            ab = self.g.to_ab(crossing.uv)
            best = min((( *_nearest_on(chain, ab), k) for k, (chain, *_) in enumerate(chains)), key=lambda x: x[0], default=None)
            if best is None or best[0] > 0.05:
                continue  # a corner that f = 0 only touches
            cuts[best[2]].append((best[1], crossing))
        for (chain, closed, *nodes), mine in zip(chains, cuts):
            yield chain, closed, sorted(mine, key=lambda c: c[0]), nodes

    def _cut(self, chain: np.ndarray, closed: bool, cuts: list, nodes: list):
        """Pieces of one curve inside the face: (points between the ends, start, end). Ends are None for a loop."""
        if closed and not cuts:
            if self._keep(chain):
                yield chain, None, None
            return
        marks = list(cuts)
        if closed:
            chain = np.concatenate([chain[:-1], chain])  # once more around, from the first cut
            lap = (len(chain) - 1) // 2
            first = marks[0][0]
            marks = [*marks, (first + lap, marks[0][1])]
        else:
            last = len(chain) - 1
            start = CurveEnd(self.points(chain[:1])[0], self.g.to_uv(chain[0])) if nodes[0] else None
            end = CurveEnd(self.points(chain[-1:])[0], self.g.to_uv(chain[-1])) if nodes[1] else None
            if start is not None:
                marks = [(0.0, start), *(m for m in marks if m[0] > 1e-6)]
            if end is not None:
                marks = [*(m for m in marks if m[0] < last - 1e-6), (float(last), end)]
            # a loose end is where the grid stopped, a hair before the border
            if not marks:
                if self._keep(chain):
                    raise TraceError("a silhouette curve starts and ends inside a face")
                return
            if marks[0][0] > 0.75 and self._keep(chain[: int(marks[0][0]) + 1]):
                raise TraceError("a silhouette curve starts inside a face")
            if marks[-1][0] < last - 0.75 and self._keep(chain[int(np.ceil(marks[-1][0])) :]):
                raise TraceError("a silhouette curve ends inside a face")
        for (a, start), (b, end) in zip(marks, marks[1:]):
            between = chain[int(np.floor(a)) + 1 : int(np.ceil(b))]
            ends = self.g.to_ab(np.array([start.uv, end.uv]))
            whole = np.vstack([ends[:1], between, ends[1:]])
            if np.linalg.norm(np.diff(self.points(whole), axis=0), axis=1).sum() > 1e-5 and self._keep(whole):
                yield whole, start, end

    def _keep(self, chain: np.ndarray) -> bool:
        """Is this stretch inside the face? Not if it runs along the border: that is an edge already."""
        at = np.linspace(0, len(chain) - 1, 13)[1:-1]
        along = lambda x: np.stack([np.interp(x, np.arange(len(chain)), chain[:, i]) for i in (0, 1)], axis=1)
        step = min(0.05, (len(chain) - 1) / 100)
        tangent = along(at + step) - along(at - step)
        side = self.beside * np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-300)
        ab = self._onto(along(at))
        left, right = (self.g.inside(self.g.to_uv(ab + x)) for x in (side, -side))
        inside, outside = int((left & right).sum()), int((~left & ~right).sum())
        if inside and outside:
            raise TraceError("a silhouette curve leaves a face where no crossing was found")
        return inside > len(at) / 2

    def _onto(self, ab: np.ndarray) -> np.ndarray:
        """Move points near f = 0 onto it (Newton)."""
        ab = np.array(ab)
        todo = np.arange(len(ab))
        for _ in range(12):
            f = self.f(ab[todo])
            gradient = self._gradient(ab[todo])
            size = (gradient**2).sum(1)
            step = np.where(size > 1e-20, f / np.where(size > 1e-20, size, 1), 0)[:, None] * gradient
            length = np.linalg.norm(step, axis=1, keepdims=True)
            step *= np.minimum(1, 0.02 / np.maximum(length, 1e-300))
            ab[todo] -= step
            todo = todo[length[:, 0] > 1e-14]
            if not len(todo):
                break
        return ab

    def _across(self, p: np.ndarray, q: np.ndarray, share: np.ndarray) -> np.ndarray:
        """The curve between its neighbouring points p and q: the sign change closest to the line p-q, straight across it.

        Following the slope of f instead can end on another curve, where two of them almost cross.
        """
        chord = q - p
        middle, normal = p + share[:, None] * chord, np.stack([-chord[:, 1], chord[:, 0]], axis=1)
        steps = np.concatenate([[0], np.geomspace(1e-7, 1, 36)])
        steps = np.concatenate([-steps[:0:-1], steps])
        at = np.clip(middle[:, None] + steps[:, None] * normal[:, None], 0, 1)
        positive = self.f(at.reshape(-1, 2)).reshape(len(p), -1) > 0
        change = positive[:, :-1] != positive[:, 1:]
        away = np.where(change, np.maximum(abs(steps[:-1]), abs(steps[1:])), np.inf)
        k, rows = away.argmin(axis=1), np.arange(len(p))
        found = np.isfinite(away[rows, k])
        result = np.full((len(p), 2), np.nan)
        if found.any():
            result[found] = self._roots(at[rows, k][found], at[rows, k + 1][found])
        return result

    def _fit(self, chain: np.ndarray, start: CurveEnd | None, end: CurveEnd | None) -> TracedCurve:
        closed = start is None
        if closed:
            chain = _without_doubles(chain)
            chain = np.vstack([chain, chain[:1]]) if np.linalg.norm(chain[0] - chain[-1]) > 1e-12 else chain
        known, ab, limit = _Known(self, chain), self._spread(chain, 17, closed), 1500
        # A curve that meets the border at a very flat angle is ended a bit early, where it is a hair beside it. So the
        # end is a bit off the curve, and the fit can't and needn't be better there
        ends = self.points(chain[[0, -1]])
        off = np.zeros(2) if closed else np.linalg.norm(self.points(self._onto(chain[[0, -1]])) - ends, axis=1)
        off = np.where((off > 1e-8) & (off < 1e-4), off, 0)
        while True:
            deadline.check()
            points = self.points(ab)
            exact = self._exact_shape(ab, points, closed)
            if exact is not None:
                exact.start, exact.end = start, end
                return exact
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
            uv_spline, xyz_spline, errors = self._splines(t, ab, points, closed)
            excused = (t[1:] < 1e3 * off[0]) | (t[:-1] > t[-1] - 1e3 * off[1])
            excused[[0, -1]] |= off > 0
            errors = np.where(excused & (errors < 2 * off.max()), 0, errors)
            if errors.max() <= self.tolerance or len(ab) > limit:
                break
            # new samples where the fit is off, and next to there: at the kinks that the surface's knots cause,
            # this gives a few short steps instead of short steps everywhere
            bad = errors > self.tolerance
            bad[1:] |= errors[:-1] > self.tolerance
            bad[:-1] |= errors[1:] > self.tolerance
            new = known.between(points[:-1][bad], points[1:][bad])
            good = ~np.isnan(new[:, 0])
            if not good.any():
                break
            ab = np.insert(ab, np.flatnonzero(bad)[good] + 1, new[good], axis=0)
        steps = np.diff(points, axis=0)
        if ((steps[1:] * steps[:-1]).sum(axis=1) <= 0).any():  # every sample can be right, but in the wrong order
            raise TraceError("a silhouette curve runs back over itself")
        error = float(errors.max())
        if error > 1e-5:
            raise TraceError(f"a silhouette curve can't be fitted (error {error:.2g})")
        return TracedCurve(to_curve(xyz_spline), to_curve(uv_spline), 0.0, float(t[-1]), start, end, points, self.g.to_uv(ab), error)

    def _spread(self, chain: np.ndarray, n: int, closed: bool) -> np.ndarray:
        """n points on f = 0, evenly spaced by length in 3D. The ends stay."""
        for _ in range(2):
            length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.points(chain), axis=0), axis=1))])
            keep = np.concatenate([[True], np.diff(length) > 1e-9 * max(length[-1], 1e-9)])
            length, chain = length[keep], chain[keep]
            at = np.linspace(0, length[-1], n)
            spread = interpolate(length, chain)(at) if len(chain) > 6 and length[-1] < 20 * np.diff(length).min() * len(chain) else None
            linear = np.stack([np.interp(at, length, chain[:, i]) for i in (0, 1)], axis=1)
            if spread is None or np.abs(spread - linear).max() > 0.05:
                spread = linear
            ends = chain[[0, -1]]
            chain = np.vstack([ends[:1], self._onto(spread[1:-1]), ends[1:]])
        return chain

    def _splines(self, t, ab, points, closed):
        uv = self.g.to_uv(ab)
        if closed:  # fit a bit more than one turn, so that the ends meet smoothly, and cut that off again
            more = min(8, len(t) - 2)
            lap = t[-1]
            wide = np.concatenate([t[-1 - more : -1] - lap, t, t[1 : 1 + more] + lap])
            wrap = lambda x: np.concatenate([x[-1 - more : -1], x, x[1 : 1 + more]])
            splines = [_cut_out(interpolate(wide, wrap(x)), 0.0, lap) for x in (uv, points)]
        else:
            splines = [interpolate(t, x) for x in (uv, points)]
        # the error in three places between the samples: next to a kink or a pole, one isn't enough
        step = np.diff(t)
        between = (t[:-1, None] + step[:, None] * _PLACES).ravel()
        fitted_uv = splines[0](between)
        true = self._onto(self.g.to_ab(fitted_uv))
        on_surface = self.g.evaluate(fitted_uv)[0]
        off = np.linalg.norm(self.points(true) - on_surface, axis=1)
        for i in np.flatnonzero((off > self.tolerance) & (off < 2)) if 3 * len(_PLACES) < len(off) else ():
            # following the slope of f, this can have ended on another curve. Look straight across instead
            k = i // len(_PLACES)
            middle, half = self.g.to_ab(fitted_uv[i : i + 1]), (ab[k + 1] - ab[k]) / 2
            found = self._across(middle - half, middle + half, np.array([0.5]))
            if not np.isnan(found[0, 0]):
                off[i] = min(off[i], float(np.linalg.norm(self.points(found)[0] - on_surface[i])))
        # also in (u, v): close to a pole, an error that is nothing in space can cross the neighbouring edge there
        in_uv = 3 * np.linalg.norm(true - self.g.to_ab(fitted_uv), axis=1)
        off = np.where(off <= self.tolerance, np.maximum(off, np.minimum(in_uv, 1e-5)), off)
        errors = np.maximum(off, np.linalg.norm(splines[1](between) - on_surface, axis=1))
        return splines[0], splines[1], errors.reshape(len(step), -1).max(axis=1)

    def _exact_shape(self, ab, points, closed) -> TracedCurve | None:
        """Straight lines (on cylinders and cones) and circles (on spheres) instead of splines."""
        uv, size = self.g.to_uv(ab), np.linalg.norm(points - points[0], axis=1).max()
        chord = points[-1] - points[0]
        length = np.linalg.norm(chord)
        if not closed and length > 0.5 * size:
            direction = chord / length
            along = (points - points[0]) @ direction
            off = np.linalg.norm(points - points[0] - along[:, None] * direction, axis=1).max()
            if off < 1e-9 * max(size, 1):
                step = (uv[-1] - uv[0]) / length
                if abs(uv[0] + along[:, None] * step - uv).max() < 1e-9 and abs(np.linalg.norm(step) - 1) < 1e-9:
                    line2 = Geom2d_Line(gp_Pnt2d(*map(float, uv[0])), gp_Dir2d(*map(float, step)))
                else:
                    line2 = to_curve(interpolate(along, uv))
                line = Geom_Line(gp_Pnt(*map(float, points[0])), gp_Dir(*map(float, direction)))
                return TracedCurve(line, line2, 0.0, float(length), None, None, points, uv, float(off))
        circle = circle_through(points)
        if circle is None or circle[4] > 1e-9 * max(circle[3], 1):
            return None
        center, x, z, radius, off = circle
        y = np.cross(z, x)
        angle = np.unwrap(np.arctan2((points - center) @ y, (points - center) @ x))
        angle -= angle[0]
        if closed:
            angle[-1] = 2 * np.pi
        if not (np.diff(angle) > 0).all():
            return None
        uv_spline, _, errors = self._splines(angle, ab, points, closed)
        # the pcurve and the circle must be at the same place at every angle
        between = (angle[:-1, None] + np.diff(angle)[:, None] * _PLACES).ravel()
        on_circle = center + radius * (np.cos(between)[:, None] * x + np.sin(between)[:, None] * y)
        error = max(float(errors.max()), float(np.linalg.norm(self.g.evaluate(uv_spline(between))[0] - on_circle, axis=1).max()))
        if error > self.tolerance:
            return None
        shape = Geom_Circle(gp_Ax2(gp_Pnt(*map(float, center)), gp_Dir(*map(float, z)), gp_Dir(*map(float, x))), float(radius))
        return TracedCurve(shape, to_curve(uv_spline), 0.0, float(angle[-1]), None, None, points, uv, error)


class _Known:
    """Accurate points of one curve in order, to find more points between two of them."""

    def __init__(self, tracer: _Tracer, chain: np.ndarray):
        self.tracer, self.ab, self.points = tracer, chain, tracer.points(chain)

    def between(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """For pairs of points on the curve: (a, b) of a point about halfway between them, or nan.

        The point must really lie between them. Where the curve bends sharply in (u, v), as it does close to the pole
        of a sphere, halfway along the line between two known points can be far from halfway along the curve. So the
        known points get closer until one of them is in the middle part.
        """
        result = np.full((len(a), 2), np.nan)
        todo = np.arange(len(a))
        for _ in range(12):
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])
            start, end = self._length_at(a[todo], along), self._length_at(b[todo], along)
            closed = np.linalg.norm(self.points[0] - self.points[-1]) < 1e-9
            end = np.where(closed & (end < start), along[-1], end)
            want, room = (start + end) / 2, end - start
            k = np.clip(np.searchsorted(along, want) - 1, 0, len(along) - 2)
            k = np.where(abs(along[k] - want) < abs(along[k + 1] - want), k, k + 1)
            good = abs(along[k] - want) < 0.25 * room
            result[todo[good]] = self.ab[k[good]]
            todo, want = todo[~good & (room > 2e-8)], want[~good & (room > 2e-8)]
            if not len(todo) or not self._add(np.unique(np.clip(np.searchsorted(along, want) - 1, 0, len(along) - 2))):
                break
        return result

    def _add(self, k: np.ndarray) -> bool:
        """New known points between the points k and k + 1."""
        new = self.tracer._across(self.ab[k], self.ab[k + 1], np.full(len(k), 0.5))
        points = self.tracer.points(new)
        good = ~np.isnan(new[:, 0]) & (
            np.minimum(np.linalg.norm(points - self.points[k], axis=1), np.linalg.norm(points - self.points[k + 1], axis=1)) > 1e-9
        )
        self.ab, self.points = np.insert(self.ab, k[good] + 1, new[good], axis=0), np.insert(self.points, k[good] + 1, points[good], axis=0)
        return bool(good.any())

    def _length_at(self, p: np.ndarray, along: np.ndarray) -> np.ndarray:
        a, d = self.points[:-1], np.diff(self.points, axis=0)
        size = np.maximum((d * d).sum(axis=1), 1e-300)
        t = np.clip(np.einsum("nki,ki->nk", p[:, None] - a, d) / size, 0, 1)
        k = np.linalg.norm(p[:, None] - a - t[..., None] * d, axis=-1).argmin(axis=1)
        return along[k] + t[np.arange(len(p)), k] * np.sqrt(size[k])


class _Border:
    """A border edge of a face, in normalised parameters, in the direction that has the face on its left."""

    def __init__(self, geometry: FaceGeometry, edge: TopoDS_Edge, curve: BRepAdaptor_Curve2d):
        self.g, self.edge, self.curve = geometry, edge, curve
        self.first, self.last = curve.FirstParameter(), curve.LastParameter()
        self.side = 1.0
        if edge.Orientation() == TopAbs_REVERSED:
            self.first, self.last, self.side = self.last, self.first, -1.0

    def _at(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, d = np.empty((len(w), 2)), np.empty((len(w), 2))
        p, t = gp_Pnt2d(), gp_Vec2d()
        for i, x in enumerate(w.tolist()):
            self.curve.D1(x, p, t)
            uv[i], d[i] = (p.X(), p.Y()), (t.X(), t.Y())
        return self.g.to_ab(uv), d / self.g.size

    def samples(self) -> np.ndarray:
        """Parameters close enough to each other to see every sign change, without the very ends."""
        ab, _ = self._at(np.linspace(self.first, self.last, 33))
        count = int(np.clip(60 * np.linalg.norm(np.diff(ab, axis=0), axis=1).sum(), 24, 400))
        return self.first + (self.last - self.first) * np.concatenate([[1e-6], (np.arange(1, count) + 0.013) / count, [1 - 1e-6]])

    def inside(self, w: np.ndarray, inset: float) -> np.ndarray:
        """Points a hair inside the face, next to the border."""
        ab, d = self._at(w)
        normal = self.side * np.stack([-d[:, 1], d[:, 0]], axis=1)
        return np.clip(ab + inset * normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300), 0, 1)

    def end_at(self, w: float) -> CurveEnd:
        uv = self.g.to_uv(self._at(np.array([w]))[0])
        return CurveEnd(self.g.evaluate(uv)[0][0], uv[0], self.edge, w)


def _wire_edges(wire, face):
    """Edges of a wire in order, with their curves in (u, v)."""
    explorer = BRepTools_WireExplorer(TopoDS.Wire(wire), face)
    found = []
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        found.append((edge, BRepAdaptor_Curve2d(edge, face)))
        explorer.Next()
    if len(found) != sum(1 for _ in explore(wire, TopAbs_EDGE)):
        raise TraceError("a face has a border that can't be walked around")
    return found


def _grid_lines(n: int) -> np.ndarray:
    """n + 1 values from a hair over 0 to a hair under 1. Slightly uneven: symmetric faces have their special
    points at round numbers, and a grid node exactly on f = 0 has no sign."""
    x = np.arange(n + 1) / n
    return INSET + (1 - 2 * INSET) * (x + 0.0173 * np.sin(np.pi * x) + 0.0031 * np.sin(3 * np.pi * x))


def _nearest_on(chain: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(distance, position along the chain) of the point of a polyline closest to p."""
    a, d = chain[:-1], np.diff(chain, axis=0)
    size = (d**2).sum(1)
    t = np.clip(((p - a) * d).sum(1) / np.where(size > 0, size, 1), 0, 1)
    distance = np.linalg.norm(a + t[:, None] * d - p, axis=1)
    k = int(distance.argmin())
    return float(distance[k]), float(k + t[k])


def _without_doubles(chain: np.ndarray) -> np.ndarray:
    keep = np.concatenate([[True], np.linalg.norm(np.diff(chain, axis=0), axis=1) > 1e-12])
    return chain[keep]


def _cut_out(spline, a: float, b: float):
    """The part of a spline between a and b, with knots that begin and end there."""
    for x in (a, b):
        have = int((spline.t == x).sum())
        if have < spline.k:
            spline = spline.insert_knot(x, spline.k - have)
    first, last = int(np.searchsorted(spline.t, a, side="left")), int(np.searchsorted(spline.t, b, side="right"))
    t = np.concatenate([[a], spline.t[first:last], [b]])
    return type(spline)(t, spline.c[first - 1 : first - 1 + len(t) - spline.k - 1], spline.k)


def circle_through(points: np.ndarray):
    """(center, x axis, normal, radius, largest deviation) of the circle through points, or None."""
    a, b, c = points[0], points[len(points) // 3], points[2 * len(points) // 3]
    u, v = b - a, c - a
    normal = np.cross(u, v)
    size = normal @ normal
    if size < 1e-12 * (u @ u) * (v @ v) or size == 0:
        return None
    center = a + ((v @ v) * np.cross(normal, u) + (u @ u) * np.cross(v, normal)) / (2 * size)
    radius = np.linalg.norm(a - center)
    z = normal / np.sqrt(size)
    off = max(abs((points - center) @ z).max(), abs(np.linalg.norm(points - center, axis=1) - radius).max())
    return center, (a - center) / radius, z, radius, float(off)
