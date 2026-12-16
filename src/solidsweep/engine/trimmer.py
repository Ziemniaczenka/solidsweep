"""The cell method: divide space into cells, and keep those that the motion covers.

The boundary of a swept volume is a part of some faces that are known: pieces of the body at the start and at the end,
and the surfaces that silhouettes draw. These faces can cross each other in any way. Together they divide space into
cells, and each cell is covered completely or not at all. The point test says which. So unlike a fuse, this doesn't
depend on OCCT to find out what is inside of what.

OCCT sometimes loses a cell although it has cut all faces correctly. Then the faces are enough: those that are covered on
one side only are the boundary.

Sometimes it also misses a cut, mostly where two faces touch tangentially and cross from there. Then a piece is covered in one
place and not in another. Trying on is of no use then. Where they touch at a corner, contacts.py cuts them beforehand.
"""

from collections.abc import Iterator
from time import perf_counter

import numpy as np
import OCP.collections as oc
from OCP.BOPAlgo import BOPAlgo_BuilderFace
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from .. import deadline
from ..geom.measure import rough_area
from ..geom.sampling import FaceGeometry, interior_points, points_in_sliver
from ..geom.topo import ShapeMap, explore
from .assemble import Covered, PointCheck, cancel_pairs, self_intersections, solid_from_faces
from .boolean import BooleanFailed, cells, signed_volume, split
from .contacts import cut_where_faces_touch
from .result import OCCT_ERRORS, SweepError, SweepReport

THIN = 1e-6  # mm: cells thinner than this have no volume that counts
DEPTH = 2e-5  # mm: how far from a face to look what is on its two sides
SAME_PLACE = 0.5  # mm: closer than this, two attempts are wrong for the same reason
FAR = 1e-3  # mm: points closer to the border of a piece say nothing about cuts that were missed
ENOUGH = 4  # wrong results. Moves that work have at most two before
TIME_LIMIT = 120.0  # seconds for all attempts together


class CellError(SweepError):
    """A cell that makes no sense, and where it is."""

    def __init__(self, what: str, place: np.ndarray):
        super().__init__(f"{what}, near ({', '.join(f'{x:.2f}' for x in place)})")
        self.place = place


def cell_method(versions: list[list[TopoDS_Face]], points: PointCheck, fuzzy: float, report: SweepReport) -> Iterator[TopoDS_Shape]:
    """Solids to check. Which version of the faces OCCT can do, and with which fuzzy value, isn't predictable.

    Mostly it's the first one. If a version fails, it's tried again with its faces cut where two of them touch at a corner
    (contacts.py). _Search finds out whether going on makes sense.
    """
    report.fallback_used, report.fused = True, 0
    search, cut = _Search(points, report), {}

    def tries(k: int) -> Iterator[list[TopoDS_Face]]:
        yield versions[k]
        if k not in cut:  # only made once, and only when needed: it takes a few seconds
            search.check_time()  # it runs here, not in the helper process: don't start it when the time is up
            with report.timed("contacts"):
                faces = cut_where_faces_touch(versions[k], fuzzy / 10)
            cut[k] = faces if faces is not versions[k] else None
        if cut[k] is not None:
            yield cut[k]

    for method in (covered_volume, covered_boundary):
        for k in range(len(versions)):
            for faces in tries(k):
                for value in (fuzzy, fuzzy / 10, 0.0):
                    if search.is_hopeless(faces) or not (yield from search.attempt(method, faces, value)):
                        break
    search.give_up()


class _Search:
    def __init__(self, points: PointCheck, report: SweepReport):
        self._points, self._report, self._start = points, report, perf_counter()
        self._problems: list[str] = []
        self._uncut: list[ShapeMap] = []  # faces between which OCCT misses a cut
        self._wrong: list[tuple[int, np.ndarray]] = []  # (way, place) of each wrong solid. A way is a method with a version, 0 is gluing
        for place in points.wrong:
            if not self._wrong_at([place]):
                self._wrong.append((0, place))
        self._failed: list[int] = []  # way of each attempt that gave a result, but a wrong one

    def _wrong_at(self, places: list[np.ndarray]) -> list[int]:
        """Ways of all solids that were wrong at one of these places."""
        return [way for way, p in self._wrong if any(np.linalg.norm(p - q) < SAME_PLACE for q in places)]

    def _remember(self, way: int) -> None:
        """Where the last solid was wrong."""
        if places := self._points.wrong:
            self._points.wrong, same = [], self._wrong_at(places)
            self._wrong.append((way, places[0]))
            if len(same) > 1:  # in every move that works, a place is wrong once at most
                self.give_up("cell method: stopped, because the same place was wrong three times")

    def is_hopeless(self, faces: list[TopoDS_Face]) -> bool:
        """Does OCCT miss a cut between some of these faces?"""
        mine = ShapeMap(faces)
        return any(all(f in mine for f in uncut.shapes) for uncut in self._uncut)

    def give_up(self, why: str | None = None) -> None:
        if problems := list(dict.fromkeys(self._problems + [why] * bool(why))):
            raise SweepError("\n  ".join(problems))

    def attempt(self, method, faces: list[TopoDS_Face], fuzzy: float) -> Iterator[TopoDS_Shape]:
        """Yields solids. Returns whether another fuzzy value can help if none of them is right."""
        way, report = hash((method, id(faces))), self._report
        report.fuzzy, self._points.wrong = fuzzy, []
        results = _attempt(method, faces, self._points.covered, fuzzy)
        while True:
            self.check_time()
            try:
                with report.timed("cells"):
                    result = next(results, None)
            except BooleanFailed as problem:  # that's fast, and another value often helps
                self._problems.append(f"cell method: {problem}")
                return True
            except (SweepError, *OCCT_ERRORS) as problem:
                self._problems.append(f"cell method: {problem}")
                if isinstance(problem, CellError):
                    self._points.wrong.append(problem.place)
                    self._remember(way)
                break
            if result is None:
                break
            yield result
            self._remember(way)
        self.check_time()
        self._failed.append(way)
        if len(self._failed) == ENOUGH:
            self.give_up(f"cell method: stopped after {ENOUGH} wrong results")
        if any(self._wrong_at([place]).count(way) > 1 for _, place in self._wrong):  # twice the same in this way
            return False
        if self._failed.count(way) > 1:
            with report.timed("cells"):
                place = missed_cut(faces, self._points.covered, fuzzy)
            if place is not None:
                where = ", ".join(f"{x:.2f}" for x in place)
                self._problems.append(
                    f"cell method: near ({where}) two faces cross, but OCCT doesn't find the curve. Mostly that's because they touch there"
                )
                self._uncut.append(ShapeMap(faces))
        return True

    def check_time(self) -> None:
        deadline.check()
        if perf_counter() - self._start > TIME_LIMIT:
            self.give_up(f"the cell method was stopped after {TIME_LIMIT:g} s")


def _attempt(method, faces: list[TopoDS_Face], covered: Covered, fuzzy: float) -> Iterator[TopoDS_Shape]:
    result = method(faces, covered, fuzzy)
    yield result
    if BRepCheck_Analyzer(result).IsValid() and self_intersections(result):
        yield from without_hairs(result, covered)


def covered_volume(faces: list[TopoDS_Face], covered: Covered, fuzzy: float) -> TopoDS_Solid:
    """The union of the covered cells. The faces between two of them cancel, so no second Boolean is needed."""
    found = cells(faces, fuzzy)
    inside = [_is_covered(c, covered) for c in found]
    sides = [list(explore(c, TopAbs_FACE)) for c in found]
    _settle_flat_cells(sides, inside)
    if True not in inside:
        raise SweepError("no cell is covered")
    return solid_from_faces(cancel_pairs([f for mine, keep in zip(sides, inside) if keep for f in mine]))


def covered_boundary(faces: list[TopoDS_Face], covered: Covered, fuzzy: float) -> TopoDS_Solid:
    """The same without cells: cut the faces where they meet, and keep the pieces that are covered on one side only."""
    pieces = split(faces, fuzzy)
    below, above, owner = [], [], []
    for k, piece in enumerate(pieces):
        points, normals = _well_inside(piece)
        below.append(points - DEPTH * normals)
        above.append(points + DEPTH * normals)
        owner += [k] * len(points)
    states = covered(np.vstack(below + above)).reshape(2, -1) if pieces else np.empty((2, 0))
    owner, keep = np.array(owner), []
    for k, piece in enumerate(pieces):
        votes = states[:, owner == k]
        if not votes.size:
            raise SweepError("no point inside a face was found")
        if (votes.any(axis=1) != votes.all(axis=1)).any():
            votes = np.array([covered.surely(below[k]), covered.surely(above[k])])
        low, high = votes.mean(axis=1) > 0.5
        if low != high:
            keep.append(piece if low else TopoDS.Face(piece.Reversed()))
    if not keep:
        raise SweepError("no face is covered on one side only")
    return solid_from_faces(keep)


def missed_cut(faces: list[TopoDS_Face], covered: Covered, fuzzy: float) -> np.ndarray | None:
    """A point of a piece that is covered differently in different places, although nothing cuts it in between."""
    try:
        pieces = split(faces, fuzzy)
    except SweepError:
        return None
    samples = [_far_apart(piece) for piece in pieces]
    owner = np.repeat(np.arange(len(pieces)), [len(points) for points, _ in samples])
    points, normals = (np.vstack([np.empty((0, 3)), *(s[k] for s in samples)]) for k in (0, 1))
    beside = points + DEPTH * np.array([-1, 1])[:, None, None] * normals  # (2, N, 3): on both sides
    states = covered(beside.reshape(-1, 3)).reshape(2, -1)
    for k, piece in enumerate(pieces):
        mine = np.flatnonzero(owner == k)
        for p, state in zip(beside[:, mine], states[:, mine]):
            if state.any() == state.all():
                continue
            inner = _distance_to_border(points[mine], piece) > FAR
            yes, no = np.flatnonzero(state & inner), np.flatnonzero(~state & inner)
            if len(yes) and len(no) and (covered.surely(p[[yes[0], no[0]]]) == [True, False]).all():
                return (p[yes[0]] + p[no[0]]) / 2
    return None


def _far_apart(face: TopoDS_Face, count: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Points of a face that are far from each other, and the normals there."""
    geometry = FaceGeometry(face)
    uv = interior_points(geometry, count)
    if not len(uv):
        return np.empty((0, 3)), np.empty((0, 3))
    points, normals = geometry.evaluate(uv)
    chosen, away = [0], np.full(len(uv), np.inf)
    while len(chosen) < min(count, len(uv)):
        away = np.minimum(away, np.linalg.norm(points - points[chosen[-1]], axis=1))
        chosen.append(int(away.argmax()))
    return points[chosen], normals[chosen]


def _distance_to_border(points: np.ndarray, face: TopoDS_Face) -> np.ndarray:
    border = np.vstack([_along(e) for e in explore(face, TopAbs_EDGE) if not BRep_Tool.Degenerated_s(TopoDS.Edge(e))])
    return np.linalg.norm(points[:, None] - border, axis=2).min(axis=1)


def _well_inside(face: TopoDS_Face) -> tuple[np.ndarray, np.ndarray]:
    """Up to 3 points of a face, far from its borders if possible, and the normals there."""
    geometry = FaceGeometry(face)
    uv = interior_points(geometry, 12)
    if len(uv):
        points, normals = geometry.evaluate(uv)
        best = np.argsort(-_distance_to_border(points, face))[:3]
        return points[best], normals[best]
    return geometry.evaluate(points_in_sliver(geometry)[:3])


def _along(edge: TopoDS_Edge, count: int = 25) -> np.ndarray:
    curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
    points = [curve.Value(t) for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), count).tolist()]
    return np.array([(p.X(), p.Y(), p.Z()) for p in points])


def without_hairs(solid: TopoDS_Solid, covered: Covered) -> Iterator[TopoDS_Solid]:
    """Other versions of a solid that only fails the check for self-intersections.

    Where a wall starts at a fold, it touches the body along a hair: an edge a few micrometres long that is there
    twice, with nothing in between. Either a face runs along both sides of it, or it encloses a face without width.
    """
    shaved = [_without_slits(f) for f in explore(solid, TopAbs_FACE)]
    if any(changed for _, changed in shaved):
        solid = solid_from_faces([f for f, _ in shaved])
        yield solid
    for fuzzy in (1e-6, 1e-5):  # intersecting the faces once more merges edges that lie on each other
        try:
            yield covered_volume(list(explore(solid, TopAbs_FACE)), covered, fuzzy)
        except (SweepError, *OCCT_ERRORS):
            continue


def _without_slits(face: TopoDS_Face) -> tuple[TopoDS_Face, bool]:
    """The face without edges that it borders on both sides, if there are any."""
    forward = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
    numbers, uses = ShapeMap(), {}
    for e in explore(forward, TopAbs_EDGE):
        uses.setdefault(numbers.add(e), []).append(e)
    loose, slits = oc.List_TopoDS_Shape(), 0
    for mine in uses.values():
        if len(mine) == 2 and not BRep_Tool.IsClosed_s(mine[0], forward) and not BRep_Tool.Degenerated_s(mine[0]):
            slits += 1
            continue
        for e in mine:
            loose.Append(e)
    if not slits:
        return face, False
    builder = BOPAlgo_BuilderFace()
    builder.SetFace(forward)
    builder.SetShapes(loose)
    builder.Perform()
    areas = list(builder.Areas())
    if len(areas) != 1:
        return face, False
    return TopoDS.Face(areas[0].Oriented(face.Orientation())), True


def _is_covered(cell: TopoDS_Solid, covered: Covered) -> bool | None:
    """None for a cell without volume."""
    faces = sorted(explore(cell, TopAbs_FACE), key=lambda f: -rough_area(f))
    size = signed_volume(cell)
    if size < 0:  # the endless space around the others
        return False
    thickness = 2 * size / max(sum(map(rough_area, faces)), 1e-300)
    if thickness < THIN:
        return None
    classifier, points, on_faces = BRepClass3d_SolidClassifier(cell), [], []
    for face in faces[:8]:
        geometry = FaceGeometry(face)
        uv = interior_points(geometry, 3)
        if not len(uv):
            continue
        (p,), (n,) = geometry.evaluate(uv[len(uv) // 2][None])
        on_faces.append(p)
        for depth in (thickness, thickness / 4, thickness / 20):
            q = p - depth * n
            try:
                classifier.Perform(gp_Pnt(*q.tolist()), 1e-9)
            except OCCT_ERRORS:  # the line it looks along has no length
                continue
            if classifier.State() == TopAbs_IN:
                points.append(q)
                break
    if not points:
        if thickness < 1e-4 or not on_faces:
            return None
        raise CellError("no point inside a cell was found", np.mean(on_faces, axis=0))
    votes = covered(np.array(points))
    if votes.any() != votes.all():
        votes = covered.surely(np.array(points))
    if votes.any() != votes.all():
        raise CellError("a cell is covered only partly: a face between two cells wasn't found", np.mean(points, axis=0))
    return bool(votes[0])


def _settle_flat_cells(sides: list[list[TopoDS_Face]], inside: list[bool | None]) -> None:
    """A cell without volume joins the side it shares most of its surface with. That leaves no face of zero width."""
    numbers, users = ShapeMap(), {}
    for i, mine in enumerate(sides):
        for f in mine:
            users.setdefault(numbers.add(f), []).append(i)
    for i in [i for i, state in enumerate(inside) if state is None]:
        shared = sum(rough_area(f) for f in sides[i] if any(inside[j] for j in users[numbers.find(f)] if j != i))
        inside[i] = shared > 0.5 * sum(map(rough_area, sides[i]))
