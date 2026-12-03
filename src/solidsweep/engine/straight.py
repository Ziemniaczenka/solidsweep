"""Approach A: the swept volume of a straight move.

Looking along the move, every face is front (it moves outwards), back, or sliding in its own surface. Curved faces
are cut first, where they turn from front to back. Then
    swept volume = body + prisms of the front pieces.
All prisms are made in one go, so neighbours share their walls. A shared wall cancels, and so does the piece
itself between the body and its prism. What is left closes exactly: no Boolean, no sewing.

That works as long as the prisms only touch the body at their own piece. Pieces that run into the body (inside a
hole or a gap) or whose walls slide along it are kept out, and fused afterwards.
"""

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
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_OUT, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Solid

from ..debug import Dump
from ..geom.measure import volume
from ..geom.prepare import largest_tolerance, prepare
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.split import SplitError, split_body
from ..geom.topo import ShapeMap, compound, explore, unique
from ..geom.tracer import TraceError
from .assemble import cancel_pairs, problem_with, self_intersections, solid_from_faces, unify
from .boolean import fuse
from .result import SweepError, SweepReport, SweepResult

FLAT = 1e-9  # |normal . direction| below this: sliding


def sweep_straight(body: Solid, vector: np.ndarray, tolerance: float, clean: bool, dump: Dump) -> SweepResult:
    """Everything `body` covers when it moves by `vector`."""
    report = SweepReport(intervals=[(0.0, 1.0)], body_faces=len(unique(body.wrapped, TopAbs_FACE)))
    length = float(np.linalg.norm(vector))
    direction = vector / length
    with report.timed("prepare"):
        solid = prepare(body)
        fuzzy = max(tolerance, largest_tolerance(solid))
        if fuzzy > tolerance:
            report.warnings.append(f"the body's own tolerance is {fuzzy:.2g} mm, larger than the one asked for")
    dump("body", solid)
    facing = lambda faces: [_facing(f, direction, length, tolerance) for f in faces]
    with report.timed("split"):
        try:
            split = split_body(solid, lambda points, normals: normals @ direction)
        except (TraceError, SplitError) as problem:
            raise SweepError(f"the body can't be cut along its silhouette: {problem}") from problem
        report.fit_error = max((c.error for curves in split.curves for c in curves), default=0.0)
        pieces, sides = split.faces, facing(split.faces)
    if 1 not in sides:
        raise SweepError("no face of the body looks along the move")
    versions = [(pieces, sides, True), (pieces, sides, False)]
    if clean:
        with report.timed("merge"):
            merged = _without_helper_cuts(pieces, sides)
            if merged is not None and sorted(set(after := facing(merged))) == sorted(set(sides)):
                versions.insert(0, (merged, after, True))

    covered, reasons = StraightPointTest(body, vector), []
    for pieces, sides, glue in versions:
        try:
            for fuzzy_now, shape in _build(pieces, sides, vector, glue, fuzzy, report, dump):
                for tidy in (unify, lambda x: x) if clean else (lambda x: x,):
                    with report.timed("unify"):
                        result = tidy(shape)
                    with report.timed("validate"):
                        problem = problem_with(result, covered, 10 * fuzzy)
                    if problem is None:
                        report.fuzzy = fuzzy_now
                        dump("result", result)
                        return SweepResult(Solid(next(explore(result, TopAbs_SOLID))), report)
                    reasons.append(problem)
                    dump("rejected", result)
        except (SweepError, Standard_Failure) as problem:
            reasons.append(str(problem))
    tried = "\n  ".join(dict.fromkeys(reasons))
    raise SweepError(f"no correct solid found (the fallback for such cases comes with milestone M6). Tried:\n  {tried}")


def _build(pieces: list[TopoDS_Face], sides: list[int], vector: np.ndarray, glue: bool, fuzzy: float, report: SweepReport, dump: Dump):
    """Yields (fuzzy value, shape): the swept volume, with different tolerances if it needs a Boolean.

    glue=False fuses all prisms instead. Until fallback D exists, that is the way out when the glued body crosses
    itself because a contact was missed.
    """
    front = [f for f, s in zip(pieces, sides) if s > 0]
    dump("front", front)
    dump("back_and_sliding", [f for f, s in zip(pieces, sides) if s <= 0])
    with report.timed("prisms"):
        prism = BRepPrimAPI_MakePrism(compound(front), gp_Vec(*map(float, vector)), False, True)
        prisms = _prism_per_piece(prism.Shape(), front)
    with report.timed("contacts"):
        length = np.linalg.norm(vector)
        contacts = Contacts(pieces, sides, vector / length, length).blocked if glue else [True] * len(pieces)
        blocked = [b for b, s in zip(contacts, sides) if s > 0]
    free = [p for p, b in zip(prisms, blocked) if not b]
    meeting = [p for p, b in zip(prisms, blocked) if b]
    report.pieces, report.front, report.fused = len(pieces), len(front), len(meeting)
    with report.timed("assemble"):
        glued = solid_from_faces(cancel_pairs([*pieces, *(f for p in free for f in explore(p, TopAbs_FACE))]))
    dump("glued", glued)
    if not meeting:
        yield 0.0, glued
        return
    dump("to_fuse", meeting)
    if free:
        with report.timed("validate"):
            crossing = self_intersections(glued)
        if crossing:
            raise SweepError(f"the glued body crosses itself ({crossing})")
    for value in (fuzzy, fuzzy / 10, 0.0):
        with report.timed("fuse"):
            result = fuse([glued, *meeting], value)
        yield value, result


def _without_helper_cuts(pieces: list[TopoDS_Face], sides: list[int]) -> list[TopoDS_Face] | None:
    """Join pieces that look the same way and lie on the same surface: closed faces were cut in two only to make
    them easier to handle. Joining them before the extrusion gives whole walls. None if it doesn't work."""
    edges, around = ShapeMap(), {}
    for piece, side in zip(pieces, sides):
        for e in explore(piece, TopAbs_EDGE):
            around.setdefault(edges.add(e), set()).add(side)
    try:
        before = solid_from_faces(pieces)
        after = unify(before, [edges.shapes[k] for k, s in around.items() if len(s) > 1])
        faces = unique(after, TopAbs_FACE)
        good = len(faces) < len(pieces) and BRepCheck_Analyzer(after).IsValid() and abs(volume(after) / volume(before) - 1) < 1e-9
        return faces if good else None
    except (SweepError, Standard_Failure):
        return None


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
    if low < -1e-5 and high > 1e-5:
        raise SweepError("a face wasn't cut cleanly along its silhouette")
    return 1 if high > -low else -1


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
        self._length = float(np.linalg.norm(vector))
        self._back = gp_Dir(*map(float, -vector))
        self._ray = IntCurvesFace_ShapeIntersector()
        self._ray.Load(body.wrapped, 1e-9)
        self._classifier = BRepClass3d_SolidClassifier(body.wrapped)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        result = np.empty(len(points), bool)
        for i, p in enumerate(points):
            p = gp_Pnt(*map(float, p))
            self._classifier.Perform(p, 1e-9)
            if self._classifier.State() == TopAbs_IN:
                result[i] = True
                continue
            self._ray.Perform(gp_Lin(p, self._back), 0.0, self._length)
            result[i] = self._ray.NbPnt() > 0
        return result
