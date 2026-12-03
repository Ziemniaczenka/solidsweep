"""The swept volume of a straight move.

Looking along the move, every face is front (it moves outwards), back, or sliding in its own surface. Curved faces
are cut first, where they turn from front to back. Then
    swept volume = body + prisms of the front pieces.
All prisms are made in one go, so neighbours share their walls. A shared wall cancels, and so does the piece
itself between the body and its prism. What is left closes exactly: no Boolean, no sewing.

That works as long as the prisms only touch the body at their own piece. Pieces that run into the body (inside a
hole or a gap) or whose walls slide along it are kept out, and fused afterwards.

If no result passes the checks, the cell method takes over (trimmer.py).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter

import numpy as np
from build123d import Solid
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.Standard import Standard_Failure
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_OUT, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from ..debug import Dump
from ..geom.measure import volume
from ..geom.prepare import largest_tolerance, prepare
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.split import SplitBody, SplitError, split_body, split_faces
from ..geom.topo import ShapeMap, compound, explore, unique
from ..geom.tracer import TraceError, cut_at_folds
from ..oracle.field import BodyField
from .assemble import Covered, cancel_pairs, problem_with, self_intersections, solid_from_faces, unify
from .boolean import fuse
from .result import SweepError, SweepReport, SweepResult
from .trimmer import covered_volume, without_hairs
from .walls import improve_wall, turn_plane

FLAT = 1e-9  # |normal . direction| below this: sliding
CELLS_LIMIT = 120.0  # seconds for all attempts of the cell method together


def sweep_straight(body: Solid, vector: np.ndarray, tolerance: float, clean: bool, dump: Dump, method: str | None = None) -> SweepResult:
    """Everything `body` covers when it moves by `vector`.

    method: "fuse" or "cells" uses only this way. None: first one, then the other
    """
    report = SweepReport(intervals=[(0.0, 1.0)], body_faces=len(unique(body.wrapped, TopAbs_FACE)))
    with report.timed("prepare"):
        solid = prepare(body)
        vector = _snap(vector, solid, tolerance / 4)
        length = float(np.linalg.norm(vector))
        direction = vector / length
        fuzzy = max(tolerance, largest_tolerance(solid))
        if fuzzy > tolerance:
            report.warnings.append(f"the body's own tolerance is {fuzzy:.2g} mm, larger than the one asked for")
    dump("body", solid)
    with report.timed("split"):
        try:
            split = split_body(solid, lambda points, normals: normals @ direction, negligible=tolerance / 2)
        except (TraceError, SplitError) as problem:
            raise SweepError(f"the body can't be cut along its silhouette: {problem}") from problem
        report.fit_error = max((c.error for curves in split.curves for c in curves), default=0.0)
        plain = _Pieces.of(split.faces, vector, tolerance)
    if 1 not in plain.sides:
        raise SweepError("no face of the body looks along the move")
    with report.timed("merge"):
        merged = plain.without_helper_cuts(tolerance) if clean else None
    candidates = (merged or plain).outside()

    with report.timed("validate"):
        covered, reasons = StraightPointTest(body, vector), []
    ways = []
    if method != "cells":
        ways += [_glue_and_fuse(p, fuzzy, report, dump) for p in (merged, plain) if p]
        ways.append(_glue_everything(merged or plain, report))
    if method != "fuse":
        ways.append(_cells(split, merged or plain, covered, fuzzy, tolerance, report, dump))
    for way in ways:
        while True:
            try:
                shape = next(way, None)
            except (SweepError, SplitError, Standard_Failure) as problem:
                reasons.append(str(problem))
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
                with report.timed("validate"):
                    problem = problem_with(result, covered, 10 * fuzzy, candidates)
                if problem is None:
                    dump("result", result)
                    return SweepResult(Solid(next(explore(result, TopAbs_SOLID))), report)
                reasons.append(problem)
                dump("rejected", result)
    tried = "\n  ".join(dict.fromkeys(reasons))
    raise SweepError(f"no correct solid found. A slightly different direction may work. Tried:\n  {tried}")


def _snap(vector: np.ndarray, solid: TopoDS_Solid, limit: float) -> np.ndarray:
    """Move exactly along or across the axes of the body if that changes the end by less than `limit`.

    (0, 20, 1e-12) is what rounding makes of (0, 20, 0). But where silhouettes run almost along an edge, or almost
    through a pole, they are hard to find.
    """
    axes = []
    for face in unique(solid, TopAbs_FACE):
        for axis in FaceGeometry(face).axes():
            if not any(np.linalg.norm(np.cross(axis, a)) < 1e-9 for a in axes):
                axes.append(axis)
    for axis in axes:
        along = (vector @ axis) * axis
        if np.linalg.norm(vector - along) < limit:
            return along
    across = vector
    for axis in axes:
        if 0 < abs(across @ axis) < limit:
            across = across - (across @ axis) * axis
    return across if np.linalg.norm(across - vector) < limit else vector


@dataclass
class _Pieces:
    """The faces of the body, cut along the silhouettes, and their prisms."""

    faces: list[TopoDS_Face]
    sides: list[int]  # 1 front, -1 back, 0 sliding
    vector: np.ndarray

    @staticmethod
    def of(faces: list[TopoDS_Face], vector: np.ndarray, tolerance: float) -> "_Pieces":
        length = np.linalg.norm(vector)
        return _Pieces(faces, [_facing(f, vector / length, length, tolerance) for f in faces], vector)

    @property
    def front(self) -> list[TopoDS_Face]:
        return [f for f, s in zip(self.faces, self.sides) if s > 0]

    @cached_property
    def _extrusion(self) -> BRepPrimAPI_MakePrism:
        operation = BRepPrimAPI_MakePrism(compound(self.front), gp_Vec(*map(float, self.vector)), False, True)
        for wall in unique(operation.Shape(), TopAbs_FACE):
            turn_plane(wall)
        return operation

    @cached_property
    def prisms(self) -> list[TopoDS_Solid]:
        """One per front piece. Neighbours share their wall, and each shares its base with the piece."""
        return _prism_per_piece(self._extrusion.Shape(), self.front)

    def improve_walls(self) -> bool:
        """Give walls better surfaces where silhouettes run along the move or nearly so. True if there are any."""
        improved = False
        for edge in ShapeMap(e for f in self.front for e in explore(f, TopAbs_EDGE)).shapes:
            if not BRep_Tool.Degenerated_s(edge):
                for wall in self._extrusion.Generated(edge):
                    improved |= improve_wall(TopoDS.Face(wall), TopoDS.Edge(edge), self.vector)
        return improved

    def everything(self) -> list[TopoDS_Face]:
        """All faces of the body and of the prisms."""
        return [*self.faces, *(f for p in self.prisms for f in explore(p, TopAbs_FACE))]

    def outside(self) -> list[TopoDS_Face]:
        """The faces the boundary of the swept volume is a part of."""
        return cancel_pairs(self.everything())

    def without_helper_cuts(self, tolerance: float) -> "_Pieces | None":
        """Join pieces that look the same way and lie on the same surface: closed faces were cut in two only to make
        them easier to handle. Joining them before the extrusion gives whole walls. None if it doesn't work."""
        edges, around = ShapeMap(), {}
        for piece, side in zip(self.faces, self.sides):
            for e in explore(piece, TopAbs_EDGE):
                around.setdefault(edges.add(e), set()).add(side)
        try:
            before = solid_from_faces(self.faces)
            after = unify(before, [edges.shapes[k] for k, s in around.items() if len(s) > 1])
            faces = unique(after, TopAbs_FACE)
            if len(faces) == len(self.faces) or not BRepCheck_Analyzer(after).IsValid() or abs(volume(after) / volume(before) - 1) > 1e-9:
                return None
            merged = _Pieces.of(faces, self.vector, tolerance)
            return merged if set(merged.sides) == set(self.sides) else None
        except (SweepError, Standard_Failure):
            return None


def _glue_and_fuse(pieces: _Pieces, fuzzy: float, report: SweepReport, dump: Dump) -> Iterator[TopoDS_Shape]:
    """The normal way: cancel shared walls, and fuse only the prisms that meet the body again."""
    dump("front", pieces.front)
    dump("back_and_sliding", [f for f, s in zip(pieces.faces, pieces.sides) if s <= 0])
    with report.timed("prisms"):
        prisms = pieces.prisms
    with report.timed("contacts"):
        length = np.linalg.norm(pieces.vector)
        contacts = Contacts(pieces.faces, pieces.sides, pieces.vector / length, length).blocked
        blocked = [b for b, s in zip(contacts, pieces.sides) if s > 0]
    free = [p for p, b in zip(prisms, blocked) if not b]
    meeting = [p for p, b in zip(prisms, blocked) if b]
    report.pieces, report.front, report.fused = len(pieces.faces), len(prisms), len(meeting)
    with report.timed("assemble"):
        glued = solid_from_faces(cancel_pairs([*pieces.faces, *(f for p in free for f in explore(p, TopAbs_FACE))]))
    dump("glued", glued)
    if not meeting:
        yield glued
        return
    dump("to_fuse", meeting)
    if free:
        with report.timed("validate"):
            crossing = self_intersections(glued)
        if crossing:
            raise SweepError(f"the glued body crosses itself ({crossing})")
    for report.fuzzy in (fuzzy, fuzzy / 10, 0.0):
        with report.timed("fuse"):
            result = fuse([glued, *meeting], report.fuzzy)
        yield result


def _glue_everything(pieces: _Pieces, report: SweepReport) -> Iterator[TopoDS_Shape]:
    """Without looking for contacts: rays that graze a surface can report some that aren't there."""
    if report.fused:
        with report.timed("assemble"):
            glued = solid_from_faces(pieces.outside())
        yield glued


def _cells(split: SplitBody, pieces: _Pieces, covered: Covered, fuzzy: float, tolerance: float, report: SweepReport, dump: Dump) -> Iterator[TopoDS_Shape]:
    """The cell method. Which version of the faces OCCT can do isn't predictable, so there are a few to try."""
    report.fallback_used, report.fused = True, 0
    start = perf_counter()
    direction = pieces.vector / np.linalg.norm(pieces.vector)
    with report.timed("split"):
        curves = [cut_at_folds(FaceGeometry(f), c, direction) for f, c in zip(split.parents, split.curves)]
        better = _Pieces.of(split_faces(split.parents, curves).faces if curves != split.curves else split.faces, pieces.vector, tolerance)
        better = better.without_helper_cuts(tolerance) or better
        changed = better.improve_walls() or len(better.faces) != len(pieces.faces)
    for name, version in (("better", better), ("plain", pieces)) if changed else (("plain", pieces),):
        report.pieces, report.front = len(version.faces), len(version.front)
        for part, faces in (("outside", version.outside()), ("everything", ShapeMap(version.everything()).shapes)):
            dump(f"cells_{name}_{part}", faces)
            for report.fuzzy in (fuzzy, fuzzy / 10, 0.0):
                if perf_counter() - start > CELLS_LIMIT:
                    raise SweepError(f"the search for cells was stopped after {CELLS_LIMIT:g} s")
                try:
                    with report.timed("cells"):
                        result = covered_volume(faces, covered, report.fuzzy)
                        crossing = BRepCheck_Analyzer(result).IsValid() and self_intersections(result)
                    yield result
                    if crossing:
                        with report.timed("cells"):
                            others = list(without_hairs(result, covered))
                        yield from others
                except SweepError:
                    continue


def _facing(face: TopoDS_Face, direction: np.ndarray, length: float, tolerance: float) -> int:
    """1 front, -1 back, 0 sliding (or so nearly that the move doesn't leave the surface by more than the tolerance)."""
    geometry = FaceGeometry(face)
    uv = interior_points(geometry)
    if not len(uv):
        return 0
    values = geometry.evaluate(uv)[1] @ direction
    low, high = values.min(), values.max()
    if max(-low, high) < max(FLAT, 0.01 * tolerance / length):
        return 0
    front = float((values > 0).mean())
    if min(-low, high) > 1e-5 and 0.3 < front < 0.7:  # less on one side: a strip that was left out because it hardly matters
        raise SweepError("a face wasn't cut cleanly along its silhouette")
    return 1 if front > 0.5 else -1


def _prism_per_piece(shape, front: list[TopoDS_Face]) -> list[TopoDS_Solid]:
    numbers, result = ShapeMap(front), [None] * len(front)
    for solid in explore(shape, TopAbs_SOLID):
        for f in explore(solid, TopAbs_FACE):
            k = numbers.find(f)
            if k is not None:
                # its base looks the other way than the piece. If not, OCCT has built the prism inside out
                result[k] = solid if f.Orientation() != front[k].Orientation() else TopoDS.Solid(solid.Reversed())
    if None in result:
        raise SweepError("a front piece couldn't be extruded")
    return result


class Contacts:
    """Which front pieces meet the body again on their way?

    Found with rays along the move, from points on faces and edges. Such samples can miss something small. That is
    noticed later, when the result is checked.
    """

    def __init__(self, pieces: list[TopoDS_Face], sides: list[int], direction: np.ndarray, length: float):
        self.pieces, self.sides, self.direction, self.length = ShapeMap(pieces), sides, direction, length
        self.start = min(0.01, length / 10)  # everything touches itself at the start: look from a bit farther on
        self._ray = IntCurvesFace_ShapeIntersector()
        self._ray.Load(compound(pieces), 1e-7)
        self._classifier = BRepClass3d_SolidClassifier(solid_from_faces(pieces))
        self.edges, users = ShapeMap(), {}
        for i, piece in enumerate(pieces):
            for e in explore(piece, TopAbs_EDGE):
                if not BRep_Tool.Degenerated_s(e):
                    users.setdefault(self.edges.add(e), set()).add(i)
        self.blocked = [False] * len(pieces)
        self._from_faces()
        self._from_edges(users)

    def _from_faces(self) -> None:
        for i, side in enumerate(self.sides):
            if not side or side > 0 and self.blocked[i]:
                continue
            geometry = FaceGeometry(self.pieces.shapes[i])
            points, normals = geometry.evaluate(interior_points(geometry)[:24])
            for p in points[abs(normals @ self.direction) > 0.02]:  # at flatter angles a ray still touches its own face
                self._look(p, i, side)

    def _from_edges(self, users: dict[int, set[int]]) -> None:
        walls = {}
        for k, using in users.items():
            fronts = [i for i in using if self.sides[i] > 0]
            points = _points_on(self.edges.shapes[k])
            if any(self.sides[i] < 0 for i in using):
                for p in points:
                    self._look(p, None, -1)
            for i in fronts:
                for p in points:
                    if not self.blocked[i]:
                        self._look(p, i, 1)
            if len(fronts) == 1:
                walls[k] = fronts[0]
        for k, i in walls.items():  # the wall of a front piece may not slide along the body
            self.blocked[i] = self.blocked[i] or self._slides(k)
        # two front pieces have no wall between them, unless one is blocked
        changed = True
        while changed:
            changed = False
            for k, using in users.items():
                free = [i for i in using if self.sides[i] > 0 and not self.blocked[i]]
                if k not in walls and len(free) == 1 and self._slides(k):
                    self.blocked[free[0]] = changed = True

    def _look(self, p: np.ndarray, piece: int | None, way: int) -> None:
        """Forwards from a front piece: hitting anything blocks it. Backwards from an obstacle: that blocks the front
        piece it would be hit by."""
        self._ray.Perform(gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, way * self.direction))), self.start, self.length + 1e-5)
        hits = range(1, self._ray.NbPnt() + 1)
        if not hits:
            return
        if way > 0:
            self.blocked[piece] = True
            return
        first = self.pieces.find(self._ray.Face(min(hits, key=self._ray.WParameter)))
        if first is not None and self.sides[first] > 0:
            self.blocked[first] = True

    def _slides(self, edge: int) -> bool:
        for p in _points_on(self.edges.shapes[edge])[1::2]:
            for away in (self.start, *(self.length * np.array([0.13, 0.37, 0.61, 0.83, 1.0]))):
                self._classifier.Perform(gp_Pnt(*map(float, p + away * self.direction)), 1e-7)
                if self._classifier.State() != TopAbs_OUT:
                    return True
        return False


def _points_on(edge, count: int = 7) -> np.ndarray:
    curve = BRepAdaptor_Curve(edge)
    a, b = curve.FirstParameter(), curve.LastParameter()
    points = [curve.Value(a + (b - a) * (k + 0.51) / count) for k in range(count)]
    return np.array([[p.X(), p.Y(), p.Z()] for p in points])


class StraightPointTest:
    """Is a point covered by the straight move? Exactly if a line back along the move meets the resting body."""

    def __init__(self, body: Solid, vector: np.ndarray):
        self._vector, self._length = vector, float(np.linalg.norm(vector))
        self._back = gp_Dir(*map(float, -vector))
        self._ray = IntCurvesFace_ShapeIntersector()
        self._ray.Load(body.wrapped, 1e-9)
        self._field = BodyField(body, rough=True)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        result = self._field.inside(points)
        for i in np.flatnonzero(~result):
            self._ray.Perform(gp_Lin(gp_Pnt(*points[i].tolist()), self._back), 0.0, self._length)
            result[i] = self._ray.NbPnt() > 0
        return result

    def surely(self, points: np.ndarray) -> np.ndarray:
        """The distance from the whole line to the body, instead of an intersection."""
        result = self._field.inside(points)
        for i in np.flatnonzero(~result):
            result[i] = self._field.line_distance(points[i], points[i] - self._vector) <= 0
        return result
