"""The swept volume of a straight move, or of a turn about a fixed axis by less than 360 degrees.

In both, every point of the body runs along a path that doesn't change (moves.py), so the silhouette stays where it
is. Seen along the move, every face is front (it moves outwards), back, or sliding in its own surface. Curved faces
are cut first, where they turn from front to back. Then
    swept volume = body + sweeps of the front pieces: prisms for a straight move, revolved pieces for a turn.
All are made in one go, so neighbours share their walls. A shared wall cancels, and so does the piece
itself between the body and its sweep. What is left closes exactly: no Boolean, no sewing.

That works as long as the sweeps only touch the body at their own piece. Pieces that run into the body (inside a
hole or a gap, or all around the axis) or whose walls slide along it are kept out, and fused afterwards.

If no result passes the checks, the cell method takes over (trimmer.py).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from build123d import Solid
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_OUT, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from .. import deadline
from ..debug import Dump
from ..geom.measure import volume
from ..geom.prepare import largest_tolerance, prepare
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.snap import almost_parallel, snap
from ..geom.split import SplitBody, SplitError, split_faces
from ..geom.topo import ShapeMap, compound, explore, unique
from ..geom.tracer import TracedCurve, TraceError, cut_at_folds, trace
from ..oracle.field import BodyField
from .assemble import PointCheck, cancel_pairs, first_correct, self_intersections, solid_from_faces, unchanged, unify
from .axis import cut_at_axis
from .boolean import fuse
from .facing import Special
from .moves import Move, Rotation, Translation
from .result import OCCT_ERRORS, SweepError, SweepReport, SweepResult
from .trimmer import cell_method
from .walls import flatten_turned, improve_wall, turn_plane

FLAT = 1e-9  # |normal . direction| below this: sliding


def sweep_straight(
    body: Solid,
    move: np.ndarray | Move,
    tolerance: float,
    clean: bool,
    report: SweepReport,
    dump: Dump,
    method: str | None = None,
    moved: float = 0.0,
    max_gap: float | None = None,
) -> SweepResult:
    """Everything `body` covers when it moves by `move`: a vector, a Translation, or a Rotation by less than a full turn.

    method: "fuse" or "cells" uses only this way. None: first one, then the other
    moved: how far `move` already is from the real move, at most (mm)
    max_gap: see swept_volume()
    """
    report.intervals, report.body_faces = [(0.0, 1.0)], len(unique(body.wrapped, TopAbs_FACE))
    with report.timed("prepare"):
        solid = prepare(body)
        move = snapped_move(move, solid, tolerance - moved, report)
        fuzzy = max(tolerance, largest_tolerance(solid))
        if fuzzy > tolerance:
            report.warnings.append(f"the body's own tolerance is {fuzzy:.2g} mm, larger than the one asked for")
    dump("body", solid)
    with report.timed("split"):
        split = split_along(unique(solid, TopAbs_FACE), move, tolerance)
        report.fit_error = max((c.error for curves in split.curves for c in curves), default=0.0)
        plain = _Pieces.of(split.faces, move, tolerance)
    if 1 not in plain.sides:
        if isinstance(move, Rotation):  # a body of revolution about the axis: it covers only itself
            return unchanged(body, report)
        raise SweepError("no face of the body looks along the move")
    with report.timed("merge"):
        merged = plain.without_helper_cuts(tolerance) if clean else None
    candidates = (merged or plain).outside()

    with report.timed("validate"):
        points = PointCheck(StraightPointTest(body, move), 10 * fuzzy, candidates, max_gap)

    ways = []
    if method != "cells":
        ways += [_glue_and_fuse(p, fuzzy, report, dump) for p in (merged, plain) if p]
        ways.append(_glue_everything(merged or plain, report))
    if method != "fuse":
        ways.append(_cells(split, merged or plain, points, fuzzy, tolerance, report, dump))
    return first_correct(ways, points, clean, report, dump)


def snapped_move(move: np.ndarray | Move, solid, limit: float, report: SweepReport) -> Move:
    """The move made exact where it nearly is, moving no point by more than `limit`. See snap.py and Rotation.snapped()."""
    move = move if isinstance(move, (Translation, Rotation)) else Translation(move)
    geometry = [FaceGeometry(f) for f in unique(solid, TopAbs_FACE)]
    special = Special(geometry).all
    if isinstance(move, Translation):
        move = Translation(snap(move.vector, special, limit))
    else:
        vertices = np.array([BRep_Tool.Pnt_s(TopoDS.Vertex(v)).Coord() for v in unique(solid, TopAbs_VERTEX)]).reshape(-1, 3)
        move = move.snapped(geometry, special, vertices, box_corners(solid), limit)
    report.warn_if_almost_parallel(almost_parallel(move.direction, special))
    return move


def box_corners(shape) -> np.ndarray:
    """(8, 3) corners of a box around the shape."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    low, high = np.array(box.CornerMin().Coord()), np.array(box.CornerMax().Coord())
    return np.array([[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def split_along(faces: list[TopoDS_Face], move: Move, tolerance: float, curves: list[list[TracedCurve]] | None = None) -> SplitBody:
    """The faces cut along their silhouettes (traced, if no curves are given), and at the axis of a turn."""
    try:
        if curves is None:
            curves = [trace(FaceGeometry(f), move.field, tolerance / 10, tolerance / 2) for f in faces]
        nodes = []
        if isinstance(move, Rotation):
            curves, nodes = cut_at_axis(faces, curves, move)
        return split_faces(faces, curves, nodes)
    except (TraceError, SplitError) as problem:
        raise SweepError(f"the body can't be cut along its silhouette: {problem}") from problem


@dataclass
class _Pieces:
    """The faces of the body, cut along the silhouettes, and their prisms."""

    faces: list[TopoDS_Face]
    sides: list[int]  # 1 front, -1 back, 0 sliding
    move: Move

    @staticmethod
    def of(faces: list[TopoDS_Face], move: np.ndarray | Move, tolerance: float) -> "_Pieces":
        move = move if isinstance(move, (Translation, Rotation)) else Translation(move)
        return _Pieces(faces, [face_side(f, move, tolerance) for f in faces], move)

    @property
    def front(self) -> list[TopoDS_Face]:
        return [f for f, s in zip(self.faces, self.sides) if s > 0]

    @cached_property
    def _extrusion(self):
        operation = self.move.sweep(compound(self.front))
        for wall in unique(operation.Shape(), TopAbs_FACE):
            if isinstance(self.move, Rotation):
                flatten_turned(wall, self.move.axis)
            turn_plane(wall)
        return operation

    @cached_property
    def prisms(self) -> list[TopoDS_Solid]:
        """One sweep per front piece. Neighbours share their wall, and each shares its base with the piece."""
        return _prism_per_piece(self._extrusion.Shape(), self.front)

    def improve_walls(self) -> bool:
        """Give walls better surfaces where silhouettes run along a straight move or nearly so. True if there are any."""
        if not isinstance(self.move, Translation):
            return False
        improved = False
        for edge in ShapeMap(e for f in self.front for e in explore(f, TopAbs_EDGE)).shapes:
            if not BRep_Tool.Degenerated_s(edge):
                for wall in self._extrusion.Generated(edge):
                    improved |= improve_wall(TopoDS.Face(wall), TopoDS.Edge(edge), self.move.vector)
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
            merged = _Pieces.of(faces, self.move, tolerance)
            return merged if set(merged.sides) == set(self.sides) else None
        except (SweepError, *OCCT_ERRORS):
            return None


def _glue_and_fuse(pieces: _Pieces, fuzzy: float, report: SweepReport, dump: Dump) -> Iterator[TopoDS_Shape]:
    """The normal way: cancel shared walls, and fuse only the prisms that meet the body again."""
    dump("front", pieces.front)
    dump("back_and_sliding", [f for f, s in zip(pieces.faces, pieces.sides) if s <= 0])
    with report.timed("prisms"):
        prisms = pieces.prisms
    with report.timed("contacts"):
        contacts = Contacts(pieces.faces, pieces.sides, pieces.move).blocked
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


def _cells(
    split: SplitBody, pieces: _Pieces, points: PointCheck, fuzzy: float, tolerance: float, report: SweepReport, dump: Dump
) -> Iterator[TopoDS_Shape]:
    """The cell method, first with walls that OCCT can intersect better."""
    move = pieces.move
    along = move.direction if isinstance(move, Translation) else move.velocity
    with report.timed("split"):
        curves = [cut_at_folds(FaceGeometry(f), c, along) for f, c in zip(split.parents, split.curves)]
        better = _Pieces.of(split_along(split.parents, move, tolerance, curves).faces if curves != split.curves else split.faces, move, tolerance)
        better = better.without_helper_cuts(tolerance) or better
        changed = better.improve_walls() or len(better.faces) != len(pieces.faces)
    report.pieces, report.front = len(better.faces), len(better.front)
    versions = [faces for p in ((better, pieces) if changed else (pieces,)) for faces in (p.outside(), ShapeMap(p.everything()).shapes)]
    for k, faces in enumerate(versions):
        dump(f"cells_{k}", faces)
    yield from cell_method(versions, points, fuzzy, report)


def face_side(face: TopoDS_Face, move: Move, tolerance: float) -> int:
    """1 front, -1 back, 0 sliding (or so nearly that the move doesn't leave the surface by more than the tolerance)."""
    geometry = FaceGeometry(face)
    uv = interior_points(geometry)
    if not len(uv):
        return 0
    values = move.field(*geometry.evaluate(uv))
    low, high = values.min(), values.max()
    if max(-low, high) < max(FLAT, 0.01 * tolerance / move.reach):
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

    Found with rays along the move (arcs for a turn), from points on faces and edges. Such samples can miss something
    small. That is noticed later, when the result is checked.
    """

    START = 0.01  # mm. Everything touches itself at the start: look from a bit farther on

    def __init__(self, pieces: list[TopoDS_Face], sides: list[int], move: np.ndarray | Move):
        self.pieces, self.sides = ShapeMap(pieces), sides
        self.move = move if isinstance(move, (Translation, Rotation)) else Translation(move)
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
            if not side or (side > 0 and self.blocked[i]):
                continue
            geometry = FaceGeometry(self.pieces.shapes[i])
            points, normals = geometry.evaluate(interior_points(geometry)[:24])
            along = self.move.velocity(points)
            speed = np.linalg.norm(along, axis=1)
            steep = (abs((normals * along).sum(axis=1)) > 0.02 * speed) & (speed > 0)  # at flatter angles a ray still touches its own face
            for p in points[steep]:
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
        if not self.move.cast(self._ray, p, way, skip=self.START, beyond=1e-5):
            return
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
            for q in self.move.carry(p, [self.move.skip(p, self.START), 0.13, 0.37, 0.61, 0.83, 1.0]):
                self._classifier.Perform(gp_Pnt(*map(float, q)), 1e-7)
                if self._classifier.State() != TopAbs_OUT:
                    return True
        return False


def _points_on(edge, count: int = 7) -> np.ndarray:
    curve = BRepAdaptor_Curve(edge)
    a, b = curve.FirstParameter(), curve.LastParameter()
    points = [curve.Value(a + (b - a) * (k + 0.51) / count) for k in range(count)]
    return np.array([[p.X(), p.Y(), p.Z()] for p in points])


class StraightPointTest:
    """Is a point covered by the move? Exactly if its path back to where the move started (a line, or an arc about
    the axis) meets the resting body."""

    def __init__(self, body: Solid, move: np.ndarray | Move):
        self._move = move if isinstance(move, (Translation, Rotation)) else Translation(move)
        self._ray = IntCurvesFace_ShapeIntersector()
        self._ray.Load(body.wrapped, 1e-9)
        self._field = BodyField(body, rough=True)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        result = self._field.inside(points)
        for i in np.flatnonzero(~result):
            deadline.check()
            result[i] = self._move.cast(self._ray, points[i], -1) and self._ray.NbPnt() > 0
        return result

    def surely(self, points: np.ndarray) -> np.ndarray:
        """The distance from the whole path to the body, instead of an intersection."""
        result = self._field.inside(points)
        move = self._move
        for i in np.flatnonzero(~result):
            deadline.check()
            p = points[i]
            if isinstance(move, Translation):
                result[i] = self._field.line_distance(p, p - move.vector) <= 0
            elif (path := move.path(p, -1)) is not None:
                result[i] = self._field.path_distance(path, lambda x, p=p: move.carry(p, -x), move.path_length(p)) <= 0
        return result
