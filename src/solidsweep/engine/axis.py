"""Where a turn's axis meets the body.

Points on the axis don't move. A silhouette or an edge that passes through the axis needs a vertex there: revolving
a face whose edge runs through the axis fails, while one that ends there gives a pole.
"""

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from scipy.optimize import minimize_scalar

from ..geom.sampling import FaceGeometry
from ..geom.topo import ShapeMap, explore
from ..geom.tracer import CurveEnd, TracedCurve, cut_curve
from .moves import Rotation

THROUGH = 1e-7  # mm: a curve that comes this close to the axis passes through it
SAMPLES = 201


def cut_at_axis(faces: list[TopoDS_Face], curves: list[list[TracedCurve]], rotation: Rotation) -> tuple[list[list[TracedCurve]], list[CurveEnd]]:
    """Traced curves cut where they pass through the axis, and the places where edges of the faces do."""
    cut = []
    for on_face in curves:
        mine = []
        for c in on_face:
            at = _crossings(lambda t: np.array([c.curve.Value(float(x)).Coord() for x in np.atleast_1d(t)]), c.first, c.last, rotation)
            mine += cut_curve(c, at) if at else [c]
        cut.append(mine)
    nodes = []
    for edge in ShapeMap(e for f in faces for e in explore(f, TopAbs_EDGE)).shapes:
        edge = TopoDS.Edge(edge)
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        value = lambda t: np.array([curve.Value(float(x)).Coord() for x in np.atleast_1d(t)])
        for t in _crossings(value, curve.FirstParameter(), curve.LastParameter(), rotation):
            nodes.append(CurveEnd(value(t)[0], np.zeros(2), edge, t))
    return cut, nodes


def _crossings(value, first: float, last: float, rotation: Rotation) -> list[float]:
    """Parameters inside (first, last) at which a curve passes through the axis. None for a curve along the axis."""
    t = np.linspace(first, last, SAMPLES)
    r = rotation.radius(value(t))
    if r.max() < THROUGH:  # it lies on the axis
        return []
    found = []
    for i in np.flatnonzero((r[1:-1] <= r[:-2]) & (r[1:-1] <= r[2:])) + 1:
        best = minimize_scalar(
            lambda x: rotation.radius(value(x))[0],
            bounds=(t[i - 1], t[i + 1]),
            method="bounded",
            options={"xatol": 1e-14 * max(1.0, abs(last - first))},
        )
        if best.fun < THROUGH and min(best.x - first, last - best.x) > 1e-9 * (last - first):
            found.append(float(best.x))
    return sorted(set(found))


def pierce_points(shape: TopoDS_Shape, rotation: Rotation) -> list[np.ndarray]:
    """Where the axis passes through the surface, at single points (not where it runs in a face)."""
    ray = IntCurvesFace_ShapeIntersector()
    ray.Load(shape, 1e-9)
    big = 1e6
    ray.Perform(gp_Lin(gp_Pnt(*(rotation.origin - big * rotation.direction).tolist()), gp_Dir(*rotation.direction.tolist())), 0.0, 2 * big)
    found = []
    for k in range(1, ray.NbPnt() + 1):
        g = FaceGeometry(ray.Face(k))
        normal = g.evaluate(np.array([[ray.UParameter(k), ray.VParameter(k)]]))[1][0]
        if abs(normal @ rotation.direction) > 1e-9:  # it crosses the face, rather than running in it
            p = ray.Pnt(k)
            point = np.array([p.X(), p.Y(), p.Z()])
            if all(np.linalg.norm(point - q) > 1e-6 for q in found):
                found.append(point)
    return sorted(found, key=lambda q: float(q @ rotation.direction))
