"""The swept volume of a move along a planar path, without rotation.

Take every point x of the body's surface and every time w at which x moves outwards. The swept volume is the body at its
start plus all these points, so its boundary is a part of the border of that set:
    caps       what doesn't move outwards at the start, what moves outwards at the end, and what changes at a corner
    envelopes  points of a face at the moment at which they change from front to back or from back to front
    strips     points of an edge while it has the front on one side only
These faces share their edges and vertices by construction, so together they close. If they also don't cross, they are the
result. If they do, the cell method (trimmer.py) finds out which parts are outside.

Some of them can't be outside anywhere: strips behind concave edges, and envelopes where the path bends more than the
face. Then gluing isn't enough. The cell method first tries to do without them.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
from build123d import Solid
from OCP.Geom import Geom_Curve, Geom_Line
from OCP.gp import gp_Dir, gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from .. import deadline
from ..debug import Dump
from ..geom.fit import fit_by_length, sign_changes
from ..geom.prepare import largest_tolerance, prepare
from ..geom.sampling import FaceGeometry, interior_points, points_in_sliver
from ..geom.snap import almost_parallel
from ..geom.split import SplitBody, SplitError, split_faces
from ..geom.topo import unique
from ..geom.tracer import CurveEnd, TracedCurve, TraceError, cut_curve, trace
from ..geom.weld import CLOSE, Use, Weld
from ..motion.gizmo import GizmoMotion
from .assemble import PointCheck, first_correct, solid_from_faces
from .covers import PathPointTest
from .envelope import FIT, NOISE, bends_less, curve_of, envelopes, flips, strip, turning_point
from .facing import MovingBody, MovingEdge, MovingFace, Special, _Side
from .result import SweepError, SweepReport, SweepResult
from .route import Route, Slab
from .straight import sweep_straight
from .trimmer import cell_method

_SHARES = np.concatenate([[0, 1e-4, 1e-3, 5e-3, 0.02], np.linspace(0.05, 0.95, 37), [0.98, 0.995, 0.999, 0.9999, 1]])
BESIDE = 2e-6  # a silhouette that runs beside an edge of its face at less than this fraction of the face's size is the edge
_vec = lambda d: gp_Vec(*np.asarray(d, float).tolist())


@dataclass
class _Turn:
    """Part of an edge that changes sides as seen from one of its faces, during a slab."""

    edge: int  # welded
    forward: bool
    t: np.ndarray  # parameter of the body's edge
    w: np.ndarray
    points: np.ndarray


@dataclass
class _Level:
    """The body at the time between two slabs, cut along the silhouettes of the directions before and after."""

    shift: np.ndarray
    angles: list[float]
    split: SplitBody | None = None
    silhouettes: dict[tuple[int, int], list[list[TracedCurve]]] = field(default_factory=dict)  # (face, angle) -> per curve its parts
    corner: bool = False

    def marks(self, edge: MovingEdge) -> list[float]:
        """Parameters of the edge's vertices after cutting."""
        return self.split.marks[self.split.edges.find(edge.shape)]


def sweep_along(
    body: Solid,
    motion: GizmoMotion,
    tolerance: float,
    clean: bool,
    report: SweepReport,
    dump: Dump,
    method: str | None = None,
    max_gap: float | None = None,
) -> SweepResult:
    """Everything `body` covers on a planar path, without turning.

    method: "fuse" only glues the faces of the boundary together, "cells" only uses the cell method. None: one, then the other
    max_gap: see swept_volume()
    """
    if (straight := _straight(motion, tolerance / 2)) is not None:
        return sweep_straight(body, straight[0], tolerance, clean, report, dump, method, moved=straight[1], max_gap=max_gap)
    report.body_faces = len(unique(body.wrapped, TopAbs_FACE))
    with report.timed("prepare"):
        solid = prepare(body)
        special, size = Special([FaceGeometry(f) for f in unique(solid, TopAbs_FACE)]), body.bounding_box().diagonal
        route = Route(motion, special, tolerance, size)
        fuzzy = max(tolerance, largest_tolerance(solid))
        if fuzzy > tolerance:
            report.warnings.append(f"the body's own tolerance is {fuzzy:.2g} mm, larger than the one asked for")
    if not route.planar:
        raise NotImplementedError("a path has to lie in a plane for now")
    ends = [route.vector(angle) for s in route.slabs for angle in (s.phi0, s.phi1)]
    report.warn_if_almost_parallel(max(almost_parallel(d, special.all) for d in (route.normal, *ends)))
    dump("body", solid)
    with report.timed("boundary"):
        try:
            boundary = Boundary(solid, route)
        except _FoldsOnSpline:
            route = Route(motion, special, tolerance, size, finely=True)
            boundary = Boundary(solid, route)
    report.intervals = [(s.first, s.last) for s in route.slabs]
    report.pieces, report.fit_error = len(boundary.faces), boundary.weld.largest_gap
    outside = [f for f, real in zip(boundary.faces, boundary.real) if real]
    dump("outside", outside)
    dump("hidden", [f for f, real in zip(boundary.faces, boundary.real) if not real])
    with report.timed("validate"):
        points = PointCheck(PathPointTest(Solid(solid), route), 10 * fuzzy, outside, max_gap)
    ways = []
    if method != "cells":
        ways.append(_glue(boundary, report))
    if method != "fuse":
        # first without the faces that can't be outside
        ways.append(cell_method([outside, boundary.faces] if len(outside) < len(boundary.faces) else [outside], points, fuzzy, report))
    return first_correct(ways, points, clean, report, dump)


def _straight(motion: GizmoMotion, limit: float) -> tuple[np.ndarray, float] | None:
    """The whole move, if the path is never further than `limit` from a straight line, and how far it is."""
    points = motion.poses(np.linspace(0, 1, 513))[1]
    length = np.linalg.norm(points[-1])
    if length < limit:
        return None
    along = points @ points[-1] / length
    beside = np.linalg.norm(points - along[:, None] * points[-1] / length, axis=1)
    return (points[-1], float(beside.max())) if beside.max() < limit and (np.diff(along) > 0).all() else None


def _glue(boundary: "Boundary", report: SweepReport) -> Iterator[TopoDS_Shape]:
    if boundary.folds:
        raise SweepError("glued faces: an envelope folds, because the path bends more than a face of the body")
    if not all(boundary.real):
        raise SweepError("glued faces: some of them are inside, behind concave parts of the body")
    with report.timed("assemble"):
        result = solid_from_faces(boundary.faces)
    yield result


class _FoldsOnSpline(Exception):
    """An envelope folds along a curve that has corners where the path is less smooth, and cusps where the path bends most."""


class _WithFunction(FaceGeometry):
    """A face with the values of a function of (u, v) instead of normals, so that trace() can find where it is 0."""

    def __init__(self, face: TopoDS_Face, function: Callable[[np.ndarray], np.ndarray]):
        super().__init__(face)
        self._function = function

    def evaluate(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = self._function(np.asarray(uv, float))
        return super().evaluate(uv)[0], np.stack([value, 0 * value, 0 * value], axis=1)


class Boundary:
    """All faces that the boundary of the swept volume is a part of."""

    def __init__(self, solid: TopoDS_Solid, route: Route):
        self.route, self.weld = route, Weld()
        self.body = MovingBody(solid, route)
        self.faces: list[TopoDS_Face] = []
        self.real: list[bool] = []  # False: no part of it can be outside
        self.folds = False  # the path bends more than a convex face somewhere, so the envelope runs back over itself
        try:
            self.levels = [self._level(k) for k in range(len(route.slabs) + (not route.closed))]
            if route.closed:
                self.levels.append(self.levels[0])
        except (TraceError, SplitError) as problem:
            raise SweepError(f"the body can't be cut along its silhouette: {problem}") from problem
        self._caps()
        self._folded: list[tuple[int, Callable]] = []  # faces on which the envelope folds, and bends_less() as a function of (u, v)
        for k, slab in enumerate(route.slabs):
            _SlabFaces(self, k, slab).build()
        if self._folded:
            self._cut_at_folds()

    def add(self, face: TopoDS_Face, real: bool) -> None:
        self.faces.append(face)
        self.real.append(real)

    def _cut_at_folds(self) -> None:
        if not self.route.finely and any(slab.piece.kind == "other" for slab in self.route.slabs):
            raise _FoldsOnSpline
        curves: list[list[TracedCurve]] = [[] for _ in self.faces]
        try:
            for k, less in self._folded:
                curves[k] = trace(_WithFunction(self.faces[k], less), lambda points, values: values[:, 0])
            split = split_faces(self.faces, curves, accuracy=1e-3, snap=1e-4)  # OCCT's areas are inaccurate across a fold
        except (TraceError, SplitError) as problem:
            raise SweepError(
                f"an envelope folds, because the path bends as much as a face of the body, and it can't be cut there: {problem}"
            ) from problem
        functions, real = dict(self._folded), []
        for k, pieces in enumerate(split.pieces):
            for piece in pieces:
                real.append(self.real[k] if k not in functions else bool(np.median(functions[k](interior_points(FaceGeometry(piece)))) > 0))
        self.faces, self.real = split.faces, real

    def folded(self, number: int, less: Callable) -> None:
        self._folded.append((number, less))

    # --- levels
    def _level(self, k: int) -> _Level:
        before, after = self._around(k)
        shift = after.shift(np.array([after.first]))[0] if after else before.shift(np.array([before.last]))[0]
        angles = [s for s in (before and before.phi1, after and after.phi0) if s is not None]
        corner = bool(before and after and self.route.corner(k))
        level = _Level(shift, angles if corner else angles[-1:], corner=corner)
        curves, nodes = [], []
        for i, face in enumerate(self.body.faces):
            mine = []
            for a, angle in enumerate(level.angles):
                if a and abs((angle - level.angles[0] + np.pi / 2) % np.pi - np.pi / 2) < 1e-9:  # there and back again
                    level.silhouettes[i, a] = level.silhouettes[i, 0]
                    continue
                level.silhouettes[i, a] = [self._cut(face, c, before, after, corner) for c in self._silhouettes(face, angle)]
                mine += [part for parts in level.silhouettes[i, a] for part in parts]
            curves.append(mine)
            nodes += [node for angle in level.angles for node in self._nodes_on_borders(i, angle, before, after, corner)]
        level.split = split_faces([f.face for f in self.body.faces], curves, nodes)
        return level

    def _around(self, k: int) -> tuple[Slab | None, Slab | None]:
        """The slabs before and after level k."""
        slabs, closed = self.route.slabs, self.route.closed
        return slabs[k - 1] if k or closed else None, slabs[k % len(slabs)] if k < len(slabs) or closed else None

    def _silhouettes(self, face: MovingFace, angle: float) -> list[TracedCurve]:
        if face.kind in ("sliding", "flat"):
            return []
        direction = self.route.vector(angle)
        # on a path that hardly turns, all that happens in a slab happens right beside the edges
        return trace(face.geometry, lambda points, normals: normals @ direction, beside=BESIDE)

    def _cut(self, face: MovingFace, curve: TracedCurve, before: Slab | None, after: Slab | None, corner: bool) -> list[TracedCurve]:
        """Cut a silhouette where envelopes fold, and at a corner where silhouettes of all directions meet."""

        def uv(x):
            return np.array([(p.X(), p.Y()) for p in (curve.pcurve.Value(float(v)) for v in x)])

        at = self._special(face, uv, curve.first, curve.last, before, after, corner)
        return cut_curve(curve, at) if at else [curve]

    def _nodes_on_borders(self, i: int, angle: float, before: Slab | None, after: Slab | None, corner: bool) -> list[CurveEnd]:
        """The same for a silhouette that runs along an edge of the face."""
        face, ahead, found = self.body.faces[i], self.route.vector(angle), []
        if face.kind in ("sliding", "flat"):
            return []
        for k in self.body.edges_of_face[i]:
            edge = self.body.edges[k]
            for side in edge.sides:
                uv = lambda t: self.body.uv(side, t)
                if side.face == i and abs(face.geometry.evaluate(uv(np.linspace(edge.first, edge.last, 35)[1:-1]))[1] @ ahead).max() < 1e-7:
                    for t in self._special(face, uv, edge.first, edge.last, before, after, corner):
                        found.append(CurveEnd(edge.points(np.array([t]))[0], uv(np.array([t]))[0], edge.shape, t))
        return found

    def _special(self, face: MovingFace, uv, first: float, last: float, before: Slab | None, after: Slab | None, corner: bool) -> list[float]:
        """Parameters of a silhouette at which it needs a vertex."""
        at = self._poles(face, uv, first, last) if corner else []
        for slab, w in ((before, before and before.last), (after, after and after.first)):
            if slab is not None and not slab.straight:
                at += sign_changes(lambda x: bends_less(face, uv(x), np.full(len(x), w), slab), first, last, noise=NOISE)
        at = [x for x in sorted(at) if min(x - first, last - x) > 1e-6 * (last - first)]
        return [x for k, x in enumerate(at) if not k or x - at[k - 1] > 1e-6 * (last - first)]

    def _poles(self, face: MovingFace, uv, first: float, last: float) -> list[float]:
        """Where the normal is across the path's plane."""
        t = np.linspace(first, last, 401)
        tilt = lambda x: np.linalg.norm(np.cross(face.geometry.evaluate(uv(x))[1], self.route.normal), axis=1)
        f, found = tilt(t), []
        if f.max() < 1e-7:  # the top of a ring
            return []
        for i in np.flatnonzero((f[1:-1] <= f[:-2]) & (f[1:-1] <= f[2:]) & (f[1:-1] < 0.1)) + 1:
            a, b = t[i - 1], t[i + 1]
            for _ in range(60):
                x = np.linspace(a, b, 5)
                j = int(tilt(x).argmin())
                a, b = x[max(0, j - 1)], x[min(4, j + 1)]
            if tilt(np.array([(a + b) / 2]))[0] < 1e-7:
                found.append(float((a + b) / 2))
        return found

    # --- caps
    def _caps(self) -> None:
        for k, level in enumerate(self.levels[:-1] if self.route.closed else self.levels):
            before, after = self._around(k)
            for face, pieces in zip(self.body.faces, level.split.pieces):
                if before and after and not level.corner and face.kind != "flat":
                    continue  # nothing jumps here
                for piece in pieces:
                    was = not before or self._is_front(face, piece, before, 1)
                    will = after is not None and self._is_front(face, piece, after, 0)
                    if was != will and (cap := self.weld.copy(piece, level.shift)) is not None:
                        self.add(cap, was)

    def _is_front(self, face: MovingFace, piece: TopoDS_Face, slab: Slab, end: int) -> bool:
        """Does a piece of the body move outwards right after the start (end = 0) or right before the end (1) of a slab?"""
        if face.kind == "sliding":
            return False
        if face.kind == "flat":
            return self.front(face.psi, slab, self.moment(face.psi, slab, end))
        geometry = FaceGeometry(piece)
        inner = interior_points(geometry)
        normals = geometry.evaluate(inner if len(inner) else points_in_sliver(geometry))[1]
        if not len(normals):
            return False
        h = normals @ self.route.vector(slab.phi1 if end else slab.phi0)
        return bool((h > 0).mean() > 0.5)

    def moment(self, psi: float, slab: Slab, end: int) -> float:
        """A direction near one end of the slab at which it's clear on which side psi is."""
        here, there = (slab.phi1, slab.phi0) if end else (slab.phi0, slab.phi1)
        if slab.straight:
            return here
        turn = self.turn(psi, slab)
        return (here + (there if turn is None else slab.angle(np.array([turn]))[0])) / 2

    def front(self, psi, slab: Slab, phi, flat: bool = True) -> np.ndarray | bool:
        """Does a normal at psi point forwards while the body moves in direction phi?"""
        slides = CLOSE / 10 / slab.piece.length if slab.straight else 0  # a face that moves outwards less than this
        return np.cos(psi - phi) > (slides if flat else min(slides, 1e-7))  # silhouettes must stay where they are

    def turn(self, psi: float, slab: Slab) -> float | None:
        """When a normal at psi changes sides, if that is clearly inside the slab."""
        phi = float(turning_point(np.array(psi), slab))
        low, high = sorted((slab.phi0, slab.phi1))
        if slab.straight or not low < phi < high:
            return None
        w = float(slab.when(np.array([phi]))[0])
        here, ends = slab.shift(np.array([w]))[0], slab.shift(np.array([slab.first, slab.last]))
        return None if np.linalg.norm(ends - here, axis=1).min() < CLOSE / 3 else w


class _SlabFaces:
    """Strips and envelopes of one slab."""

    def __init__(self, boundary: Boundary, k: int, slab: Slab):
        self.all, self.body, self.weld, self.slab = boundary, boundary.body, boundary.weld, slab
        self.levels = boundary.levels[k], boundary.levels[k + 1]
        self.times = slab.first, slab.last
        self.angles = len(self.levels[0].angles) - 1, 0  # which of the level's directions is this slab's
        self.turns: dict[tuple[int, int], list[_Turn]] = {}
        self.crossings: dict[int, list[float]] = {}
        self.moments: dict[int, list[float]] = {v: [] for v in range(len(self.body.positions))}  # when something happens at a vertex
        self.trails: dict[int, list[tuple[int, bool, float, float]]] = {}

    def build(self) -> None:
        deadline.check()
        for k, edge in enumerate(self.body.edges):
            self._find_turns(k, edge)
        for k in range(len(self.body.positions)):
            self.trails[k] = self._trail(k)
        for k, edge in enumerate(self.body.edges):
            self._strips(k, edge)
        for i, face in enumerate(self.body.faces):
            if self.slab.straight:
                self._walls(i, face)
            elif face.kind == "flat":
                self._flat(i, face)
            elif face.kind != "sliding":
                self._envelopes(i, face)

    # --- when edges change sides
    def _front(self, side: _Side, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        face = self.body.faces[side.face]
        if face.kind == "sliding":
            return np.zeros(len(t), bool)
        psi, phi = self.body.psi(side, face, t), self.slab.angle(w)
        if self.slab.straight and face.kind != "flat":  # where the face is sideways just at the edge, what is it next to it?
            sideways = np.flatnonzero(abs(np.cos(psi - phi)) < 1e-6)
            if len(sideways):
                psi = psi.copy()
                psi[sideways] = self.body.psi(side, face, t[sideways], inset=1e-3)
        return self.all.front(psi, self.slab, phi, face.kind == "flat")

    def _find_turns(self, k: int, edge: MovingEdge) -> None:
        for side in edge.sides:
            self.turns[k, side.face] = []
        if self.slab.straight:
            self._vertical_turns(k, edge)
            return
        sides = [s for s in edge.sides if self.body.faces[s.face].kind != "sliding"]
        psi = [lambda t, s=s: self.body.psi(s, self.body.faces[s.face], t) for s in sides]
        if len(sides) == 2 and self._same(edge, *psi):
            # they can fold at different places
            others = (
                [x for f in flips(psi[1], edge.first, edge.last, self.slab) for x in self._folds(sides[1], f.a, f.b, f.when)]
                if sides[1].constant is None
                else []
            )
            self._turns_of(k, edge, sides[0], psi[0], others)
            self.turns[k, sides[1].face] = self.turns[k, sides[0].face]
            return
        cuts = self._where_equal(edge, *psi) if len(sides) == 2 else []
        self.crossings[k] = cuts
        for side, p in zip(sides, psi):
            self._turns_of(k, edge, side, p, cuts)

    def _same(self, edge: MovingEdge, one, other) -> bool:
        """Is there no visible corner between the two faces? Then they change sides together."""
        t = np.linspace(edge.first, edge.last, 35)[1:-1]
        a, b = turning_point(one(t), self.slab), turning_point(other(t), self.slab)
        if abs((one(t) - other(t) + np.pi) % (2 * np.pi) - np.pi).max() > 1e-3:
            return False
        low, high = sorted((self.slab.phi0, self.slab.phi1))
        a, b = (self.slab.shift(self.slab.when(np.clip(x, low, high))) for x in (a, b))
        return bool(np.linalg.norm(a - b, axis=1).max() < 2e-3)

    def _where_equal(self, edge: MovingEdge, one, other) -> list[float]:
        """Parameters at which both faces change sides at the same time: there the edge runs along the path."""
        low, high = sorted((self.slab.phi0, self.slab.phi1))

        def apart(t):
            a, b = turning_point(one(t), self.slab), turning_point(other(t), self.slab)
            return np.where((a > low) & (a < high) & (b > low) & (b < high), a - b, np.nan)

        t = np.linspace(edge.first, edge.last, 201)
        f, found = apart(t), []
        if np.nanmax(abs(f), initial=0) < NOISE:  # always at the same time, like both sides of the top of a ring
            return []
        for i in np.flatnonzero(f[:-1] * f[1:] < 0):
            a, b, sign = t[i], t[i + 1], np.sign(f[i])
            for _ in range(60):
                m = (a + b) / 2
                a, b = (m, b) if np.sign(apart(np.array([m]))[0]) == sign else (a, m)
            found.append(float((a + b) / 2))
        return found

    def _turns_of(self, k: int, edge: MovingEdge, side: _Side, psi, cuts: list[float]) -> None:
        result = self.turns[k, side.face]
        if side.constant is not None:
            w = self.all.turn(side.constant, self.slab)
            if w is None:
                return
            geom = Geom_Curve.Translated(edge.curve, _vec(self.slab.shift(np.array([w]))[0]))
            marks = sorted([edge.first, *cuts, *self._folds(side, edge.first, edge.last, lambda t, w=w: np.full(len(t), w)), edge.last])
            for a, b in zip(marks, marks[1:]):
                self._add_turn(result, edge, geom, a, b, lambda t, w=w: (t, np.full(len(t), w)))
            return
        for flip in flips(psi, edge.first, edge.last, self.slab):
            t = np.linspace(flip.a, flip.b, 33)
            moved = self.slab.shift(flip.when(t))
            if any(np.linalg.norm(moved - self.slab.shift(np.array([end])), axis=1).max() < CLOSE / 3 for end in self.times):
                continue
            a, b = (self._to_mark(k, edge, x) for x in (flip.a, flip.b))
            if a >= b:
                continue
            marks = sorted([a, *(c for c in cuts if a < c < b), *self._folds(side, a, b, flip.when), b])
            for a, b in zip(marks, marks[1:]):
                kinks = flip.kinks[(flip.kinks > a) & (flip.kinks < b)]
                line = lambda x: np.hstack([edge.points(x) + self.slab.shift(flip.when(x)), np.stack([x, flip.when(x)], axis=1)])
                fit = fit_by_length(line, np.unique(np.concatenate([np.linspace(a, b, 17), kinks])), kinks, FIT)
                if fit is None:
                    continue
                geom, parameter = curve_of(fit.spline(fit.s)[:, :3], fit.spline)
                ends = parameter(np.array([0.0, fit.length]))
                back = lambda p, f=fit, ends=ends: tuple(f.spline((p - ends[0]) / (ends[1] - ends[0]) * f.length)[:, -2:].T)
                self._add_turn(result, edge, geom, *ends.tolist(), back)

    def _folds(self, side: _Side, a: float, b: float, when) -> list[float]:
        """Where the envelope of a face folds at one of its edges."""
        face = self.body.faces[side.face]
        if face.kind in ("flat", "sliding"):
            return []
        return sign_changes(lambda t: bends_less(face, self.body.uv(side, t), when(t), self.slab), a, b, noise=NOISE)

    def _to_mark(self, k: int, edge: MovingEdge, t: float) -> float:
        """Silhouettes end where turns do: use the same vertex."""
        marks = np.array([m for level in self.levels for m in level.marks(edge)])
        away = np.linalg.norm(edge.points(marks) - edge.points(np.array([t])), axis=1)
        near = max(1e-4, *(1.5 * BESIDE * self.body.faces[s.face].size for s in edge.sides))
        return float(marks[away.argmin()]) if away.min() < near else t

    def _add_turn(self, result: list[_Turn], edge: MovingEdge, geom: Geom_Curve, a: float, b: float, back) -> None:
        found = self.weld.edge(geom, a, b)
        p = a + _SHARES * (b - a)
        t, w = back(p)
        for i in (0, -1):
            for end, vertex in zip((edge.first, edge.last), edge.vertices):
                if abs(t[i] - end) < 1e-9 * (edge.last - edge.first) + 1e-12:
                    self.moments[vertex].append(float(w[i]))
        if found is not None:
            points = np.array([(q.X(), q.Y(), q.Z()) for q in map(geom.Value, p.tolist())])
            result.append(_Turn(*found, t, w, points))

    def _vertical_turns(self, k: int, edge: MovingEdge) -> None:
        """On a straight part, a point of an edge is front all the time or never. That changes where silhouettes end."""
        marks = self.levels[0].marks(edge)
        for a, t, b in zip(marks, marks[1:], marks[2:]):
            for side in edge.sides:
                around = self._front(side, np.array([(a + t) / 2, (t + b) / 2]), np.full(2, self.times[0]))
                if around[0] != around[1]:
                    self.turns[k, side.face].append(self._trail_of(edge.points(np.array([t]))[0], t))

    def _trail_of(self, point: np.ndarray, t: float) -> _Turn | None:
        geom = Geom_Curve.Translated(self.slab.piece.geom, _vec(point - self.slab.route.origin))
        number, forward = self.weld.edge(geom, *self.times)
        w = self.times[0] + _SHARES * (self.times[1] - self.times[0])
        return _Turn(number, forward, np.full(len(w), t), w, point + self.slab.shift(w))

    def _trail(self, vertex: int) -> list[tuple[int, bool, float, float]]:
        """The line a vertex draws, cut whenever something happens at it."""
        geom = Geom_Curve.Translated(self.slab.piece.geom, _vec(self.body.positions[vertex] - self.slab.route.origin))
        w = np.unique([*self.times, *self.moments[vertex]])
        result = []
        for a, b in zip(w, w[1:]):
            found = self.weld.edge(geom, a, b)
            if found is not None:
                result.append((*found, float(a), float(b)))
        return result

    # --- strips
    def _on_level(self, k: int, edge: MovingEdge, end: int) -> list[Use]:
        """The edge at the start or the end of the slab. coords: (t, w)"""
        level, result = self.levels[end], []
        geom = Geom_Curve.Translated(edge.curve, _vec(level.shift))
        marks = level.marks(edge)
        for a, b in zip(marks, marks[1:]):
            found = self.weld.edge(geom, a, b)
            if found is not None:
                t = a + _SHARES * (b - a)
                result.append(Use(*found, edge.points(t) + level.shift, np.stack([t, np.full(len(t), self.times[end])], axis=1)))
        return result

    def _trail_uses(self, vertex: int, place) -> list[Use]:
        result = []
        for number, forward, a, b in self.trails[vertex]:
            w = a + _SHARES * (b - a)
            result.append(Use(number, forward, self.body.positions[vertex] + self.slab.shift(w), place(w)))
        return result

    def _strips(self, k: int, edge: MovingEdge) -> None:
        if len(edge.sides) != 2:
            raise SweepError("an edge of the body doesn't have two faces")
        one, other = edge.sides
        turns = {t.edge: t for s in edge.sides for t in self.turns[k, s.face]}
        marks = np.array(self.levels[0].marks(edge))
        t = np.concatenate([(marks[1:] + marks[:-1]) / 2, np.linspace(edge.first, edge.last, 35)[1:-1]])
        middle = np.full(len(t), sum(self.times) / 2)
        if not turns and (self._front(one, t, middle) == self._front(other, t, middle)).all():
            return
        uses = [Use(x.edge, x.forward, x.points, np.stack([x.t, x.w], axis=1)) for x in turns.values()]
        uses += self._on_level(k, edge, 0) + self._on_level(k, edge, 1)
        for vertex, end in zip(edge.vertices, (edge.first, edge.last)):
            uses += self._trail_uses(vertex, lambda w, end=end: np.stack([np.full(len(w), end), w], axis=1))
        surface, to_uv = strip(edge.curve, edge.first, edge.last, self.slab)
        real = []

        def who(c):
            a, b = (bool(self._front(s, c[:1], c[1:])[0]) for s in (one, other))
            return (one, other) if a and not b else (other, one) if b and not a else None

        def keep(area):
            c = area.inner
            sides = who(c)
            if sides is not None:
                real.append(self.body.is_convex(edge, *sides, float(c[0])))
            return sides is not None

        def outwards(c):
            h = 1e-5 * (edge.last - edge.first)
            t = np.clip(np.array([c[0] - h, c[0] + h]), edge.first, edge.last)
            along = np.diff(edge.points(t), axis=0)[0]
            normal = np.cross(along, self.slab.direction(c[1:])[0])
            return -np.sign(normal @ self.body.into(edge, who(c)[0], float(c[0]))) * normal

        for face, is_real in zip(self.weld.faces(surface, uses, keep, outwards, to_uv), real):
            self.all.add(face, is_real)

    # --- envelopes
    def _flat(self, i: int, face: MovingFace) -> None:
        w = self.all.turn(face.psi, self.slab)
        if w is None:
            return
        numbers = self.body.numbers
        new = self.weld.copy(face.face, self.slab.shift(np.array([w]))[0], lambda e: self.crossings.get(numbers.find(e), ()))
        if new is not None:
            self.all.add(new, bool(self.all.front(face.psi, self.slab, self.slab.phi0)))

    def _silhouette_uses(self, i: int, end: int, place) -> list[Use]:
        level, result = self.levels[end], []
        for parts in level.silhouettes[i, self.angles[end] if end == 0 else 0]:
            for c in parts:
                found = self.weld.edge(Geom_Curve.Translated(c.curve, _vec(level.shift)), c.first, c.last)
                if found is None:
                    continue
                t = c.first + _SHARES * (c.last - c.first)
                points = np.array([(p.X(), p.Y(), p.Z()) for p in map(c.curve.Value, t.tolist())])
                uv = np.array([(p.X(), p.Y()) for p in map(c.pcurve.Value, t.tolist())])
                result.append(Use(*found, points + level.shift, place(uv, np.full(len(t), self.times[end]), t)))
        return result

    def _envelopes(self, i: int, face: MovingFace) -> None:
        route = self.slab.route
        for sheet in envelopes(face, self.slab, route.angle_of):
            place = lambda uv, w, t=None: sheet.coords(uv, w)
            uses, exact = self._silhouette_uses(i, 0, place) + self._silhouette_uses(i, 1, place), []
            for k in self.body.edges_of_face[i]:
                edge = self.body.edges[k]
                side = next(s for s in edge.sides if s.face == i)
                for x in self.turns[k, i]:
                    uses.append(Use(x.edge, x.forward, x.points, place(self.body.uv(side, x.t), x.w)))
                for vertex, end in zip(edge.vertices, (edge.first, edge.last)):
                    uv = self.body.uv(side, np.array([end]))
                    if np.linalg.norm(np.cross(face.geometry.evaluate(uv)[1][0], route.normal)) < 1e-7:
                        exact += self._trail_uses(vertex, lambda w, uv=uv: place(np.repeat(uv, len(w), axis=0), w))
            for end in (0, 1):
                exact += self._borders_on_level(i, end, place)
            # the time along a turn is interpolated, so its points can be a bit off along the envelope
            uses = [u for u in uses if self._is_on(sheet, face, u, 1e-3)] + [
                u for u in exact if self._is_on(sheet, face, u, max(3 * CLOSE, 2 * BESIDE * face.size))
            ]
            uses += self._fold_lines(sheet, uses)
            uses = [Use(u.edge, u.forward, u.points, c) for u in uses for c in sheet.places(u.coords)]
            if not uses:
                continue
            surface, to_uv = sheet.surface(np.vstack([u.coords for u in uses]))
            real = []

            def keep(area):
                if not sheet.is_first(area.inner) or not face.holds(sheet.on_body(area.inner[None])[0][0]):
                    return False
                uv, w = sheet.on_body(area.samples())
                less = bends_less(face, uv, w, self.slab)
                self.all.folds |= bool(((less < -1e-6) & (face.curvature(uv, self.slab.direction(w)) > 1e-9)).any())
                real.append(None if less.max() > 1e-6 and less.min() < -1e-6 else bool(less[0] > 0))
                return True

            def outwards(c):
                return face.geometry.evaluate(sheet.on_body(c[None])[0])[1][0]

            for new, is_real in zip(self.weld.faces(surface, uses, keep, outwards, to_uv), real):
                if is_real is None:  # the (u, v) of such a surface are the coords, see envelope.py
                    self.all.folded(len(self.all.faces), lambda uv, sheet=sheet: bends_less(face, *sheet.on_body(uv), self.slab))
                self.all.add(new, bool(is_real))

    def _borders_on_level(self, i: int, end: int, place) -> list[Use]:
        """Edges of the face that are a silhouette just when the slab starts or ends. Parts of them can be, too: where a
        silhouette comes closer to an edge than CLOSE, it ends, and the edge takes its place. And a silhouette that runs
        beside an edge all the way isn't traced at all."""
        result, face = [], self.body.faces[i]
        beside = 1.5 * BESIDE * face.size
        traced = [c.points for parts in self.levels[end].silhouettes[i, self.angles[end] if end == 0 else 0] for c in parts]
        shift = self.levels[end].shift
        ahead = self.slab.route.vector(self.slab.phi1 if end else self.slab.phi0)
        for k in self.body.edges_of_face[i]:
            edge = self.body.edges[k]
            side = next(s for s in edge.sides if s.face == i)
            for use in self._on_level(k, edge, end):
                uv = self.body.uv(side, use.coords[:, 0])
                off = abs(face.geometry.evaluate(uv)[1] @ ahead)
                bend = abs(face.curvature(uv, np.broadcast_to(ahead, (len(uv), 3))))
                alone = lambda: all(np.linalg.norm(points + shift - use.points[22], axis=1).min() > 10 * beside for points in traced)
                if (off < np.maximum(1e-7, CLOSE * bend))[1:-1].all() or ((off < beside * bend)[1:-1].all() and alone()):
                    result.append(Use(use.edge, use.forward, use.points, place(uv, use.coords[:, 1])))
        return result

    def _is_on(self, sheet, face: MovingFace, use: Use, limit: float) -> bool:
        uv, w = sheet.on_body(use.coords)
        return bool(np.linalg.norm(face.geometry.evaluate(uv)[0] + self.slab.shift(w) - use.points, axis=1).max() < limit)

    def _fold_lines(self, sheet, uses: list[Use]) -> list[Use]:
        """Edges where the envelope folds. The turns and silhouettes already end there."""
        result = []
        ends = [(u.coords[i], u.points[i]) for u in uses for i in (0, -1)]
        for k, value in sheet.fold_lines():
            mine = []
            for at, point in ends:
                off = at[k] - value
                if k == 1 and sheet.turns_round:
                    off = (off + np.pi) % (2 * np.pi) - np.pi
                if abs(off) < 1e-4:
                    mine.append((float(at[1 - k]), point))
            mine.sort(key=lambda x: x[0])
            for (a, p), (b, q) in zip(mine, mine[1:]):
                if b - a < 1e-6:
                    continue
                share = _SHARES[:, None]
                coords = np.empty((len(share), 2))
                coords[:, k], coords[:, 1 - k] = value, a + _SHARES * (b - a)
                start, end = self.weld.vertex(p), self.weld.vertex(q)
                if start == end:
                    result.append(Use(self.weld.point(start), True, np.repeat(p[None], len(share), axis=0), coords))
                    continue
                length = np.linalg.norm(q - p)
                found = self.weld.edge(Geom_Line(gp_Pnt(*p.tolist()), gp_Dir(*((q - p) / length).tolist())), 0.0, length)
                if found is not None:
                    result.append(Use(*found, p + share * (q - p), coords))
        return result

    def _walls(self, i: int, face: MovingFace) -> None:
        """On a straight part, silhouettes stay the same curve and draw walls."""
        for n, parts in enumerate(self.levels[0].silhouettes[i, self.angles[0]]):
            first, last = parts[0].first, parts[-1].last
            curve = parts[0].curve
            uses = []
            for end in (0, 1):
                level = self.levels[end]
                same = level.silhouettes[i, self.angles[0] if end == 0 else 0]
                for c in same[n] if n < len(same) else ():
                    found = self.weld.edge(Geom_Curve.Translated(c.curve, _vec(level.shift)), c.first, c.last)
                    if found is not None:
                        t = c.first + _SHARES * (c.last - c.first)
                        points = np.array([(p.X(), p.Y(), p.Z()) for p in map(c.curve.Value, t.tolist())])
                        uses.append(Use(*found, points + level.shift, np.stack([t, np.full(len(t), self.times[end])], axis=1)))
            for t in {first, last} if np.linalg.norm(parts[0].points[0] - parts[-1].points[-1]) > CLOSE else {first}:
                p = curve.Value(float(t))
                x = self._trail_of(np.array([p.X(), p.Y(), p.Z()]), t)
                uses.append(Use(x.edge, x.forward, x.points, np.stack([x.t, x.w], axis=1)))
            surface, to_uv = strip(curve, first, last, self.slab)
            uv_at = lambda c: np.array([[(p := parts[0].pcurve.Value(float(c[0]))).X(), p.Y()]])
            real = []

            def keep(area):
                real.append(bends_less(face, uv_at(area.inner), area.inner[1:], self.slab)[0] > 0)
                return True

            for new, is_real in zip(self.weld.faces(surface, uses, keep, lambda c: face.geometry.evaluate(uv_at(c))[1][0], to_uv), real):
                self.all.add(new, bool(is_real))
