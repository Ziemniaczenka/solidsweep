"""The cell method: divide space into cells, and keep those that the motion covers.

The boundary of a swept volume is a part of some faces that are known: pieces of the body at the start and at the end,
and the surfaces that silhouettes draw. These faces can cross each other in any way. Together they divide space into
cells, and each cell is covered completely or not at all. The point test says which. So unlike a fuse, this doesn't
depend on OCCT to find out what is inside of what.
"""

from collections.abc import Iterator

import numpy as np
import OCP.collections as oc
from OCP.BOPAlgo import BOPAlgo_BuilderFace
from OCP.BRep import BRep_Tool
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Solid

from ..geom.measure import area, volume
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.topo import ShapeMap, explore
from .assemble import Covered, cancel_pairs, solid_from_faces
from .boolean import cells
from .result import SweepError

THIN = 1e-6  # mm: cells thinner than this have no volume that counts


def covered_volume(faces: list[TopoDS_Face], covered: Covered, fuzzy: float) -> TopoDS_Solid:
    """The union of the covered cells. The faces between two of them cancel, so no second Boolean is needed."""
    found = cells(faces, fuzzy)
    inside = [_is_covered(c, covered) for c in found]
    sides = [list(explore(c, TopAbs_FACE)) for c in found]
    _settle_flat_cells(sides, inside)
    if True not in inside:
        raise SweepError("no cell is covered")
    return solid_from_faces(cancel_pairs([f for mine, keep in zip(sides, inside) if keep for f in mine]))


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
        except SweepError:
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
            classifier.Perform(gp_Pnt(*q.tolist()), 1e-9)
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
