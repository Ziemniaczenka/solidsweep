"""Faces that touch at a corner and cross from there.

Where two faces of the boundary meet at a vertex with the same tangent plane, but share no edge, their intersection curve
can start at that vertex. Near it the faces are only a hair apart: on the FFC guide, the strip behind the end of a groove
leaves the groove's rounded bottom like the fourth power of the distance. OCCT loses the beginning of such a curve, so it
doesn't cut the faces, and a piece of one of them is covered in one place and not in another. Then the cell method can't
work.

So one of the two faces is cut here, along the surface of the other. That is only done where the other face is a plane,
cylinder, cone, sphere or torus: their height is exact and fast. OCCT finds the cut in the other face itself, from the new
edge that lies on it.
"""

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Vertex

from .. import deadline
from ..geom.fit import interpolate, to_curve
from ..geom.sampling import FaceGeometry, interior_points
from ..geom.split import SplitError, split_faces
from ..geom.topo import ShapeMap, explore, unique
from ..geom.tracer import CurveEnd, TracedCurve, TraceError, trace
from .covers import _Surface

ANGLE = 1e-3  # rad: normals closer than this at a shared vertex are tangential
NEAR = 0.05  # mm: a traced curve that ends this close to the vertex starts there. The tracer stops early where the faces are so close
SAME = 1e-7  # mm: a face this close to the other surface everywhere lies on it


def cut_where_faces_touch(faces: list[TopoDS_Face], fit: float = 1e-7) -> list[TopoDS_Face]:
    """The faces, with those that cross another one from a corner where they touch cut along it.

    fit: how far the cut may be from both surfaces (mm)."""
    geometries = [FaceGeometry(f) for f in faces]
    curves: list[list[TracedCurve]] = [[] for _ in faces]
    for vertex, a, b in _touching(faces, geometries):
        deadline.check()
        if geometries[b]._analytic:
            curves[a] += _crossing(faces[a], geometries[a], _Surface(geometries[b]), vertex, fit)
        elif geometries[a]._analytic:
            curves[b] += _crossing(faces[b], geometries[b], _Surface(geometries[a]), vertex, fit)
    if not any(curves):
        return faces
    try:
        return split_faces(faces, curves).faces
    except SplitError:
        return faces


def _touching(faces: list[TopoDS_Face], geometries: list[FaceGeometry]):
    """(vertex, a, b) for each two faces with the same tangent plane at a vertex they share, but no edge."""
    vertices, edges, at = ShapeMap(), ShapeMap(), {}
    for k, face in enumerate(faces):
        for v in unique(face, TopAbs_VERTEX):
            at.setdefault(vertices.add(v), []).append(k)
    mine = [{edges.add(e) for e in unique(face, TopAbs_EDGE)} for face in faces]
    for v, here in at.items():
        pairs = [(a, b) for i, a in enumerate(here) for b in here[i + 1 :] if not mine[a] & mine[b]]
        if not pairs:
            continue
        vertex = TopoDS.Vertex(vertices.shapes[v])
        normals = {k: _normal_at(faces[k], geometries[k], vertex) for k in {k for pair in pairs for k in pair}}
        for a, b in pairs:
            if np.linalg.norm(np.cross(normals[a], normals[b])) < ANGLE:
                yield vertex, a, b


def _normal_at(face: TopoDS_Face, geometry: FaceGeometry, vertex: TopoDS_Vertex) -> np.ndarray:
    p = BRep_Tool.Parameters_s(vertex, face)
    ab = np.clip(geometry.to_ab(np.array([[p.X(), p.Y()]])), 1e-7, 1 - 1e-7)  # a pole has no normal of its own
    return geometry.evaluate(geometry.to_uv(ab))[1][0]


def _crossing(face: TopoDS_Face, geometry: FaceGeometry, other: _Surface, vertex: TopoDS_Vertex, fit: float) -> list[TracedCurve]:
    """Curves on `face` along the other face, from the vertex on."""
    height = lambda points, normals=None: other.height(points)
    if not len(inner := interior_points(geometry)) or abs(height(geometry.evaluate(inner)[0])).max() < SAME:
        return []  # the same surface
    try:
        found = trace(geometry, height, fit)
    except TraceError:
        return []
    corner = np.array(BRep_Tool.Pnt_s(vertex).Coord())
    result = []
    for curve in found:
        if curve.closed:
            continue
        distance = np.linalg.norm(curve.points[[0, -1]] - corner, axis=1)
        at_start = bool(distance[0] <= distance[1])
        if distance.min() > NEAR or not _runs_on(curve, other, corner, at_start):
            continue
        if distance.min() > 1e-9 and (curve := _to_corner(curve, geometry, other, vertex, at_start, fit)) is None:
            continue
        result.append(curve)
    return result


def _runs_on(curve: TracedCurve, other: _Surface, corner: np.ndarray, at_start: bool) -> bool:
    """Does the curve run on the other face next to the corner, and not only on its surface?"""
    points = curve.points if at_start else curve.points[::-1]
    beside = points[np.linalg.norm(points - corner, axis=1) > 1e-3][:3]
    return bool(len(beside)) and bool(other.holds(beside).all())


def _to_corner(curve: TracedCurve, geometry: FaceGeometry, other: _Surface, vertex: TopoDS_Vertex, at_start: bool, fit: float) -> TracedCurve | None:
    """The curve, ending exactly at the vertex instead of a hair beside it. None if that isn't close enough to both surfaces."""
    end = curve.start if at_start else curve.end
    edge = end.edge if end is not None and end.edge is not None and _has(end.edge, vertex) else None
    if end is not None and end.edge is not None and edge is None:
        return None  # it ends on an edge that doesn't run to the vertex: there's something in between
    face = geometry.face
    edge = edge or next(TopoDS.Edge(e) for e in explore(face, TopAbs_EDGE) if _has(e, vertex))
    corner_uv = np.array(BRep_Tool.Parameters_s(vertex, face).Coord())
    uv = np.vstack([corner_uv, curve.uv[1:]]) if at_start else np.vstack([curve.uv[:-1], corner_uv])
    points = geometry.evaluate(uv)[0]
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    on_face, in_space = interpolate(t, uv), interpolate(t, points)
    between = t[:-1, None] + np.diff(t)[:, None] * np.array([0.25, 0.5, 0.75])
    fitted = geometry.evaluate(on_face(between.ravel()))[0]
    error = float(max(np.linalg.norm(fitted - in_space(between.ravel()), axis=1).max(), abs(other.height(fitted)).max()))
    if error > fit:
        return None
    corner = CurveEnd(points[0 if at_start else -1], corner_uv, TopoDS.Edge(edge), BRep_Tool.Parameter_s(vertex, TopoDS.Edge(edge)))
    start, last = (corner, curve.end) if at_start else (curve.start, corner)
    return TracedCurve(to_curve(in_space), to_curve(on_face), 0.0, float(t[-1]), start, last, points, uv, error)


def _has(edge: TopoDS_Edge, vertex: TopoDS_Vertex) -> bool:
    return any(vertex.IsSame(v) for v in unique(edge, TopAbs_VERTEX))
