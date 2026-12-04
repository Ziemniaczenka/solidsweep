"""The cell method: divide space into cells, and keep those that the motion covers.

The boundary of a swept volume is a part of some faces that are known: pieces of the body at the start and at the end,
and the surfaces that silhouettes draw. These faces can cross each other in any way. Together they divide space into
cells, and each cell is covered completely or not at all. The point test says which. So unlike a fuse, this doesn't
depend on OCCT to find out what is inside of what.

OCCT sometimes loses a cell although it has cut all faces correctly. Then the faces are enough: those that are covered on
one side only are the boundary.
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

from ..geom.measure import area, volume
from ..geom.sampling import FaceGeometry, interior_points, points_in_sliver
from ..geom.topo import ShapeMap, explore
from .assemble import Covered, cancel_pairs, self_intersections, solid_from_faces
from .boolean import cells, split
from .result import OCCT_ERRORS, SweepError, SweepReport

THIN = 1e-6  # mm: cells thinner than this have no volume that counts
DEPTH = 2e-5  # mm: how far from a face to look what is on its two sides
TIME_LIMIT = 120.0  # seconds for all attempts together


def cell_method(versions: list[list[TopoDS_Face]], covered: Covered, fuzzy: float, report: SweepReport) -> Iterator[TopoDS_Shape]:
    """Solids to check. Which version of the faces OCCT can do, and with which fuzzy value, isn't predictable."""
    report.fallback_used, report.fused = True, 0
    start, problems = perf_counter(), []
    for method in (covered_volume, covered_boundary):
        for faces in versions:
            for report.fuzzy in (fuzzy, fuzzy / 10, 0.0):
                results = _attempt(method, faces, covered, report.fuzzy)
                while True:
                    if perf_counter() - start > TIME_LIMIT:
                        raise SweepError("\n  ".join([*dict.fromkeys(problems), f"the cell method was stopped after {TIME_LIMIT:g} s"]))
                    try:
                        with report.timed("cells"):
                            result = next(results, None)
                    except (SweepError, *OCCT_ERRORS) as problem:
                        problems.append(f"cell method: {problem}")
                        break
                    if result is None:
                        break
                    yield result
    if problems:
        raise SweepError("\n  ".join(dict.fromkeys(problems)))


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


def _well_inside(face: TopoDS_Face) -> tuple[np.ndarray, np.ndarray]:
    """Up to 3 points of a face, far from its borders if possible, and the normals there."""
    geometry = FaceGeometry(face)
    uv = interior_points(geometry, 12)
    if len(uv):
        points, normals = geometry.evaluate(uv)
        border = np.vstack([_along(e) for e in explore(face, TopAbs_EDGE) if not BRep_Tool.Degenerated_s(TopoDS.Edge(e))])
        best = np.argsort(-np.linalg.norm(points[:, None] - border, axis=2).min(axis=1))[:3]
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
    faces = sorted(explore(cell, TopAbs_FACE), key=lambda f: -area(f))
    size = volume(cell)
    if size < 0:  # the endless space around the others
        return False
    thickness = 2 * size / max(sum(map(area, faces)), 1e-300)
    if thickness < THIN:
        return None
    classifier, points = BRepClass3d_SolidClassifier(cell), []
    for face in faces[:8]:
        geometry = FaceGeometry(face)
        uv = interior_points(geometry, 3)
        if not len(uv):
            continue
        (p,), (n,) = geometry.evaluate(uv[len(uv) // 2][None])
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
        if thickness < 1e-4:
            return None
        raise SweepError("no point inside a cell was found")
    votes = covered(np.array(points))
    if votes.any() != votes.all():
        votes = covered.surely(np.array(points))
    if votes.any() != votes.all():
        raise SweepError("a cell is covered only partly: a face between two cells wasn't found")
    return bool(votes[0])


def _settle_flat_cells(sides: list[list[TopoDS_Face]], inside: list[bool | None]) -> None:
    """A cell without volume joins the side it shares most of its surface with. That leaves no face of zero width."""
    numbers, users = ShapeMap(), {}
    for i, mine in enumerate(sides):
        for f in mine:
            users.setdefault(numbers.add(f), []).append(i)
    for i in [i for i, state in enumerate(inside) if state is None]:
        shared = sum(area(f) for f in sides[i] if any(inside[j] for j in users[numbers.find(f)] if j != i))
        inside[i] = shared > 0.5 * sum(map(area, sides[i]))
