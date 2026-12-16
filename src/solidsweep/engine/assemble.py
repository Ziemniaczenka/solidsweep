"""Faces -> one checked solid: cancel shared walls, build shells, unify, validate."""

from collections.abc import Iterable, Iterator
from typing import Protocol

import numpy as np
from build123d import Solid
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from .. import deadline
from ..debug import Dump
from ..geom.measure import rough_area
from ..geom.prepare import largest_tolerance
from ..geom.repair import largest_gap, repair_curves, tighten
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.split import SplitError
from ..geom.topo import ShapeMap, explore, shell, unique
from ..oracle.field import BodyField
from .boolean import faults, signed_volume
from .result import OCCT_ERRORS, SweepError, SweepReport, SweepResult

GAP, SHORT = 0.02, 0.2  # mm: where faces touch at a very flat angle, OCCT leaves gaps of up to 0.018 mm at corners and tiny edges
MAX_GAP = GAP  # what max_gap=None means. The tests set it to 0


def cancel_pairs(faces: Iterable[TopoDS_Face]) -> list[TopoDS_Face]:
    """Drop every face that comes twice: a wall between two neighbours isn't part of the outside."""
    numbers, uses = ShapeMap(), {}
    for f in faces:
        uses.setdefault(numbers.add(f), []).append(f)
    return [u[0] for u in uses.values() if len(u) == 1]


def solid_from_faces(faces: list[TopoDS_Face]) -> TopoDS_Solid:
    """Faces that share their edges and close completely -> a solid, with cavities if there is more than one shell."""
    shells = [shell(group) for group in connected(faces)]
    for s in shells:
        if not BRep_Tool.IsClosed_s(s):
            raise SweepError("the faces of the swept body don't close")
    builder, volumes = BRep_Builder(), []
    for s in shells:
        s.Closed(True)
        alone = TopoDS_Solid()
        builder.MakeSolid(alone)
        builder.Add(alone, s)
        volumes.append(signed_volume(alone))
    if sum(v > 0 for v in volumes) != 1:
        raise SweepError(f"the faces of the swept body form {sum(v > 0 for v in volumes)} outer shells instead of 1")
    result = TopoDS_Solid()
    builder.MakeSolid(result)
    for _, s in sorted(zip(volumes, shells), key=lambda x: -x[0]):  # the outer shell first
        builder.Add(result, s)
    return result


def connected(faces: list[TopoDS_Face]) -> list[list[TopoDS_Face]]:
    """Groups of faces that hang together by edges."""
    edges, users = ShapeMap(), {}
    of_face = []
    for i, f in enumerate(faces):
        mine = {edges.add(e) for e in explore(f, TopAbs_EDGE)}
        of_face.append(mine)
        for e in mine:
            users.setdefault(e, []).append(i)
    group, groups = [None] * len(faces), []
    for start in range(len(faces)):
        if group[start] is not None:
            continue
        group[start], todo, members = len(groups), [start], []
        while todo:
            i = todo.pop()
            members.append(faces[i])
            for j in {j for e in of_face[i] for j in users[e]}:
                if group[j] is None:
                    group[j] = len(groups)
                    todo.append(j)
        groups.append(members)
    return groups


def unify(shape: TopoDS_Shape, keep: Iterable[TopoDS_Shape] = ()) -> TopoDS_Shape:
    """Join faces and edges that lie on the same surface or curve. Faces aren't joined across the edges in `keep`.

    Returns the shape itself if joining fails or makes it less accurate. OCCT fits new curves on the surface to joined edges, and
    on spheres they can be 0.02 mm off. Most of them can be repaired.
    """
    copy = BRepBuilderAPI_Copy(shape, True, False)  # it changes its input, even when it fails
    operation = ShapeUpgrade_UnifySameDomain(copy.Shape(), True, True, False)
    for edge in keep:
        operation.KeepShape(copy.ModifiedShape(edge))
    try:
        operation.Build()
        joined = operation.Shape()
        repair_curves(joined)
    except OCCT_ERRORS:
        return shape
    good = BRepCheck_Analyzer(joined).IsValid() and largest_gap(joined) <= max(1e-6, 2 * largest_gap(shape))
    return joined if good else shape


class Covered(Protocol):
    """The point test: which points does the motion cover?"""

    def __call__(self, points: np.ndarray) -> np.ndarray: ...  # fast, but a few points in 10,000 can be wrong
    def surely(self, points: np.ndarray) -> np.ndarray: ...  # slow, by other means


def unchanged(body: Solid, report: SweepReport) -> SweepResult:
    """The body itself, for a move that takes it onto itself: a turn about its own axis of revolution. It is checked
    like every result, but there is nothing to compare."""
    with report.timed("validate"):
        if not BRepCheck_Analyzer(body.wrapped).IsValid():
            raise SweepError("the body isn't valid (BRepCheck)")
        if crossing := self_intersections(body.wrapped):
            raise SweepError(f"the body crosses itself (BRepAlgoAPI_Check: {crossing})")
    return SweepResult(Solid(body.wrapped), report)


def first_correct(ways: Iterable[Iterator[TopoDS_Shape]], points: "PointCheck", clean: bool, report: SweepReport, dump: Dump) -> SweepResult:
    """Try the shapes that the ways propose, one after the other, until one passes all checks. See problem_with()"""
    reasons = []
    try:
        for way in ways:
            while True:
                deadline.check()
                try:
                    shape = next(way, None)
                except (SweepError, SplitError, *OCCT_ERRORS) as problem:
                    reasons.append(str(problem) if isinstance(problem, (SweepError, SplitError)) else f"OCCT: {type(problem).__name__} {problem}")
                    break
                if shape is None:
                    break
                if not BRepCheck_Analyzer(shape).IsValid():  # OCCT can crash on broken shapes: don't do anything with them
                    reasons.append("BRepCheck: not valid")
                    dump("rejected", shape)
                    continue
                for tidy in (unify, lambda x: x) if clean else (lambda x: x,):
                    with report.timed("unify"):
                        result = tidy(shape)
                    if tidy is unify and result is shape:
                        continue  # nothing joined
                    tighten(result)
                    with report.timed("validate"):
                        problem = problem_with(result, points)
                    if problem is None:
                        if (gap := largest_tolerance(result)) > points.margin:
                            report.warnings.append(f"two faces only meet within {gap:.2g} mm somewhere")
                        dump("result", result)
                        return SweepResult(Solid(next(explore(result, TopAbs_SOLID))), report)
                    reasons.append(problem)
                    dump("rejected", result)
    except deadline.TimeUp as up:  # the error says what was wrong so far
        up.rejected = list(dict.fromkeys(reasons))
        raise
    tried = "\n  ".join(dict.fromkeys(reasons))
    raise SweepError(f"no correct solid found. A slightly different move may work. Tried:\n  {tried}")


def problem_with(shape: TopoDS_Shape, points: "PointCheck") -> str | None:
    """None if the shape is one valid solid, doesn't cross itself and covers the right points. Else what's wrong."""
    solids = list(explore(shape, TopAbs_SOLID))
    if len(solids) != 1:
        return f"{len(solids)} solids instead of 1"
    solid = solids[0]
    if not BRepCheck_Analyzer(solid).IsValid():
        return "BRepCheck: not valid"
    if not all(BRep_Tool.IsClosed_s(s) for s in explore(solid, TopAbs_SHELL)):
        return "not closed"
    if gap := _too_wide(solid, points.margin, points.max_gap):
        return f"edges that don't meet: OCCT allows a gap of {gap:.2g} mm somewhere"  # and BRepCheck doesn't look inside of it
    if signed_volume(solid) <= 0:
        return "negative volume"
    try:
        field = BodyField(Solid(solid), rough=True)
    except ValueError as problem:
        return str(problem)
    if wrong := points.few(field):  # takes a second, the rest can take half a minute
        return wrong
    crossing = self_intersections(solid)
    if crossing:
        return f"BRepAlgoAPI_Check: {crossing}"
    return points.all(solid, field)


def _too_wide(solid: TopoDS_Solid, margin: float, max_gap: float) -> float | None:
    """The largest tolerance, if it's too large. A wall once missed a plane by 0.004 mm along 5 mm, and the solid was 0.025 mm off.

    Corners and edges shorter than SHORT may have up to max_gap, all other edges only the margin.
    """
    if (gap := largest_tolerance(solid)) > max(margin, max_gap):
        return gap
    wide = [e for e in unique(solid, TopAbs_EDGE) if BRep_Tool.Tolerance_s(e) > margin]
    return max((BRep_Tool.Tolerance_s(e) for e in wide if GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(e)) > SHORT), default=None)


def self_intersections(shape: TopoDS_Shape) -> str | None:
    """Faults BRepCheck can't see: faces that cross or lie on each other, and edges that are too small."""
    try:
        kinds = faults(shape)
    except SweepError as problem:
        return str(problem)
    return ", ".join(f"{kinds.count(k)} x {k}" for k in dict.fromkeys(kinds)) or None


class PointCheck:
    """Compares solids with the definition of the swept volume, close to faces on both sides and at random points.

    The candidates are faces that the true boundary is a part of. Wherever it runs, one side of them is covered and the other
    isn't, so they show what is missing in a solid. Its own faces show what shouldn't be there.
    """

    FEW = 1500

    def __init__(self, covered: Covered, margin: float, candidates: Iterable[TopoDS_Face] = (), max_gap: float | None = None):
        """margin: how far from the faces the points are (mm). max_gap: see swept_volume(), None: MAX_GAP"""
        self.covered, self.margin, self._candidates = covered, margin, list(candidates)
        self.max_gap = MAX_GAP if max_gap is None else max_gap
        self.wrong: list[np.ndarray] = []  # places where a solid was wrong. Whoever wants to know empties it first
        self._points: np.ndarray | None = None  # beside the candidates, in any order
        self._states = np.empty(0, bool)  # of the first of them: covered or not. They are the same for all solids
        self._traps: list[tuple[np.ndarray, bool]] = []  # points at which a solid was wrong, and whether they are covered

    def few(self, field: BodyField) -> str | None:
        """What's wrong where others were wrong, or at some points beside the candidates?"""
        if self._traps:
            points, want = map(np.array, zip(*self._traps))
            wrong = np.flatnonzero((field.inside(points) != want) & (abs(field.exact(points)) >= self.margin / 20))
            if len(wrong):
                self.wrong.append(points[wrong[0]])
                return f"a test point is {'missing' if want[wrong[0]] else 'too much'}: {point_text(points[wrong[0]])}"
        return self._verdict(field, *self._beside_candidates(field, self.FEW))

    def all(self, solid: TopoDS_Solid, field: BodyField) -> str | None:
        rng = np.random.default_rng(1)
        low, high = field.vertices.min(axis=0), field.vertices.max(axis=0)
        mine = np.vstack([rng.uniform(low, high, (200, 3)), self._beside(unique(solid, TopAbs_FACE), np.linalg.norm(high - low), rng)])
        points, want = self._beside_candidates(field, None)
        return self._verdict(field, np.vstack([points, mine]), np.concatenate([want, self.covered(mine)]))

    def _beside_candidates(self, field: BodyField, count: int | None) -> tuple[np.ndarray, np.ndarray]:
        """The first `count` points, and which of them are covered."""
        if self._points is None:
            rng = np.random.default_rng(2)
            self._points = rng.permutation(self._beside(self._candidates, np.linalg.norm(np.ptp(field.vertices, axis=0)), rng))
        have, points = len(self._states), self._points[:count]
        if have < len(points):
            self._states = np.concatenate([self._states, self.covered(points[have:])])
        return points, self._states[: len(points)].copy()

    def _beside(self, faces: Iterable[TopoDS_Face], size: float, rng: np.random.Generator) -> np.ndarray:
        found = [np.empty((0, 3))]
        for face in faces:
            on_face, normals = _spread(face, size / 60, rng)
            found += [on_face + self.margin * normals, on_face - self.margin * normals]
        return np.vstack(found)

    def _verdict(self, field: BodyField, points: np.ndarray, want: np.ndarray) -> str | None:
        inside = field.inside(points) if len(points) else want
        disputed = np.flatnonzero(want != inside)
        if not len(disputed):
            return None
        # a point beside one face can lie exactly on the next one: there the question has no answer
        on_surface = disputed[abs(field.exact(points[disputed])) < self.margin / 20]
        want[on_surface] = inside[on_surface]
        disputed = np.flatnonzero(want != inside)
        if len(disputed) <= 20:  # if there are more, the solid is wrong anyway
            want[disputed] = self.covered.surely(points[disputed])
        wrong = np.flatnonzero(want != inside)
        if not len(wrong):
            return None
        self.wrong.append(points[wrong[0]])
        some = wrong[:: -(-len(wrong) // 5)]
        self._traps += [(p, w) for p, w, sure in zip(points[some], want[some], self.covered.surely(points[some])) if w == sure]
        missed = int(want[wrong].sum())
        too_much = len(wrong) - missed
        return f"{missed} of {len(points)} test points are missing and {too_much} are too much, one of them at {point_text(points[wrong[0]])}"


def point_text(point: np.ndarray) -> str:
    return f"({', '.join(f'{x:.3f}' for x in point)})"


def _spread(face: TopoDS_Face, spacing: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random points on a face and their normals: about one per spacing * spacing, but 4 to 250."""
    geometry = FaceGeometry(face)
    want, found = int(np.clip(rough_area(face) / spacing**2, 4, 250)), np.empty((0, 2))
    for _ in range(6):
        uv = geometry.to_uv(rng.uniform(0, 1, (4 * want, 2)))
        found = np.vstack([found, uv[geometry.inside(uv)]])
        if len(found) >= want:
            break
    if len(found) < 4:  # fills very little of its (u, v) box
        found = np.vstack([found, interior_points(geometry, 3)])
    return geometry.evaluate(found[:want])
