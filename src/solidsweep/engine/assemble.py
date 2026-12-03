"""Faces -> one checked solid: cancel shared walls, build shells, unify, validate."""

from collections.abc import Callable, Iterable

import numpy as np
from build123d import Solid
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape, TopoDS_Solid

from ..geom.measure import volume
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.topo import ShapeMap, explore, shell, unique
from ..oracle.field import BodyField
from .result import SweepError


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
        volumes.append(volume(alone))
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
    """Join faces and edges that lie on the same surface or curve. Faces aren't joined across the edges in `keep`."""
    copy = BRepBuilderAPI_Copy(shape, True, False)  # it changes its input, even when it fails
    operation = ShapeUpgrade_UnifySameDomain(copy.Shape(), True, True, False)
    for edge in keep:
        operation.KeepShape(copy.ModifiedShape(edge))
    operation.Build()
    return operation.Shape()


Covered = Callable[[np.ndarray], np.ndarray]  # points (N, 3) -> True where the motion covers them


def problem_with(shape: TopoDS_Shape, covered: Covered, margin: float) -> str | None:
    """None if the shape is one valid solid, doesn't cross itself and covers the right points. Else what's wrong.

    margin: how far from its surface the shape is tested (mm).
    """
    solids = list(explore(shape, TopAbs_SOLID))
    if len(solids) != 1:
        return f"{len(solids)} solids instead of 1"
    solid = solids[0]
    if not BRepCheck_Analyzer(solid).IsValid():
        return "BRepCheck: not valid"
    if not all(BRep_Tool.IsClosed_s(s) for s in explore(solid, TopAbs_SHELL)):
        return "not closed"
    if volume(solid) <= 0:
        return "negative volume"
    crossing = self_intersections(solid)
    if crossing:
        return f"BRepAlgoAPI_Check: {crossing}"
    return _wrong_points(solid, covered, margin)


def self_intersections(shape: TopoDS_Shape) -> str | None:
    """Faults BRepCheck can't see: faces that cross or lie on each other, and edges that are too small."""
    check = BRepAlgoAPI_Check(shape, True, True)
    if check.IsValid():
        return None
    kinds = [str(r.GetCheckStatus()).rsplit(".", 1)[-1].split(":")[0].replace("BOPAlgo_", "") for r in check.Result()]
    return ", ".join(f"{kinds.count(k)} x {k}" for k in dict.fromkeys(kinds)) or "not valid"


def _wrong_points(solid: TopoDS_Solid, covered: Covered, margin: float, seed: int = 1) -> str | None:
    """Compare with the definition of the swept volume: at random points, and close to every face on both sides."""
    near, bounds = [], []
    for face in unique(solid, TopAbs_FACE):
        geometry = FaceGeometry(face)
        uv = interior_points(geometry, 3)
        if not len(uv):
            continue
        uv = uv[np.random.default_rng(seed).permutation(len(uv))[:4]]
        points, normals = geometry.evaluate(uv)
        near += [points + margin * normals, points - margin * normals]
        bounds.append(points)
    if not near:
        return "no face to test"
    low, high = np.vstack(bounds).min(axis=0), np.vstack(bounds).max(axis=0)
    points = np.vstack([*near, np.random.default_rng(seed).uniform(low, high, (200, 3))])
    classifier, inside = BRepClass3d_SolidClassifier(solid), np.empty(len(points), bool)
    for i, p in enumerate(points):
        classifier.Perform(gp_Pnt(*map(float, p)), 1e-7)
        inside[i] = classifier.State() == TopAbs_IN
    want = covered(points)
    different = np.flatnonzero(want != inside)
    if len(different):  # OCCT's classifier is wrong now and then. The closest point of the surface knows its side
        inside[different] = BodyField(Solid(solid)).exact(points[different]) < 0
    missed, extra = int((want & ~inside).sum()), int((~want & inside).sum())
    return f"{missed} of {len(points)} test points are missing and {extra} are too much" if missed or extra else None


