"""Curves of edges on the surfaces of their faces: how well they fit, and better ones."""

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.ElSLib import ElSLib
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Sphere, GeomAbs_Torus
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape

from .fit import interpolate, to_curve
from .topo import ShapeMap, explore, unique

_ELEMENTARY = {
    GeomAbs_Cylinder: (BRepAdaptor_Surface.Cylinder, (True, False)),
    GeomAbs_Cone: (BRepAdaptor_Surface.Cone, (True, False)),
    GeomAbs_Sphere: (BRepAdaptor_Surface.Sphere, (True, False)),
    GeomAbs_Torus: (BRepAdaptor_Surface.Torus, (True, True)),
}  # how to get the shape, and which of u and v are angles that go round


def tighten(shape: TopoDS_Shape, above: float = 1e-5) -> None:
    """Give vertices the tolerance they need, if it is above `above` and much larger. Changes the shape.

    OCCT's Booleans sometimes leave 0.001 mm where edges meet within 1e-10. The checks can't see anything inside of that.
    """
    vertices, needs = ShapeMap(), {}
    for face in unique(shape, TopAbs_FACE):
        surface = BRepAdaptor_Surface(face)
        for edge in explore(face, TopAbs_EDGE):
            for vertex in explore(edge, TopAbs_VERTEX):
                if BRep_Tool.Tolerance_s(TopoDS.Vertex(vertex)) <= above:
                    continue
                point, t = BRep_Tool.Pnt_s(TopoDS.Vertex(vertex)), BRep_Tool.Parameter_s(TopoDS.Vertex(vertex), edge)
                need = BRep_Tool.Tolerance_s(edge)
                if not BRep_Tool.Degenerated_s(edge):
                    need = max(need, 1.1 * point.Distance(BRepAdaptor_Curve(edge).Value(t)))
                if (on_surface := BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 1.0)) is not None:
                    uv = on_surface.Value(t)
                    need = max(need, 1.1 * point.Distance(surface.Value(uv.X(), uv.Y())))
                k = vertices.add(vertex)
                needs[k] = max(needs.get(k, 0.0), need)
    old = {k: BRep_Tool.Tolerance_s(TopoDS.Vertex(vertices.shapes[k])) for k in needs}
    smaller = {k: need for k, need in needs.items() if need < old[k] / 2}
    if not smaller:
        return
    was_valid = BRepCheck_Analyzer(shape).IsValid()
    for values in (smaller, old):
        for k in smaller:
            ShapeFix_ShapeTolerance().SetTolerance(vertices.shapes[k], values[k], TopAbs_VERTEX)
        if not was_valid or BRepCheck_Analyzer(shape).IsValid():
            return


def largest_gap(shape: TopoDS_Shape) -> float:
    """Largest distance between an edge and its curve on the surface of one of its faces."""
    return max((_gap(edge, face) for face in unique(shape, TopAbs_FACE) for edge in explore(face, TopAbs_EDGE)), default=0.0)


def _gap(edge: TopoDS_Edge, face: TopoDS_Face) -> float:
    if BRep_Tool.Degenerated_s(edge):
        return 0.0
    if BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 1.0) is None:
        return np.inf  # broken. The next line would crash Python
    curve, on_surface, surface = BRepAdaptor_Curve(edge), BRepAdaptor_Curve2d(edge, face), BRepAdaptor_Surface(face)
    count = 4 if on_surface.GetType() == GeomAbs_Line else 150
    result = 0.0
    for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), count + 1).tolist():
        at = on_surface.Value(t)
        result = max(result, curve.Value(t).Distance(surface.Value(at.X(), at.Y())))
    return result


def repair_curves(shape: TopoDS_Shape, tolerance: float = 1e-7) -> None:
    """Replace curves on spheres, cylinders, cones and tori that don't fit their edge. Changes the shape."""
    for face in unique(shape, TopAbs_FACE):
        for edge in explore(face, TopAbs_EDGE):
            if _gap(edge, face) > 10 * tolerance and not BRep_Tool.IsClosed_s(edge, face):
                _repair(edge, face, tolerance)


def _repair(edge: TopoDS_Edge, face: TopoDS_Face, tolerance: float) -> None:
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() not in _ELEMENTARY or BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 1.0) is None:
        return
    get, periodic = _ELEMENTARY[surface.GetType()]
    elementary, curve, old = get(surface), BRepAdaptor_Curve(edge), BRepAdaptor_Curve2d(edge, face)
    a, b = curve.FirstParameter(), curve.LastParameter()

    def parameters(t: np.ndarray) -> np.ndarray:
        uv = np.array([ElSLib.Parameters_s(elementary, curve.Value(x)) for x in t.tolist()])
        for i in (0, 1):
            if periodic[i]:
                uv[:, i] = np.unwrap(uv[:, i])
                before = old.Value(float(t[0]))
                uv[:, i] += 2 * np.pi * np.round(((before.X(), before.Y())[i] - uv[0, i]) / (2 * np.pi))
        return uv

    t = np.linspace(a, b, 65)
    while len(t) < 2000:
        uv = parameters(t)
        spline = interpolate(t, uv)
        step = np.diff(t)
        between = (t[:-1, None] + step[:, None] * [0.2, 0.5, 0.8]).ravel()
        at = spline(between)
        errors = [curve.Value(x).Distance(surface.Value(u, v)) for x, (u, v) in zip(between.tolist(), at.tolist())]
        errors = np.array(errors).reshape(len(step), 3).max(axis=1)
        if errors.max() <= tolerance:
            BRep_Builder().UpdateEdge(edge, to_curve(spline), face, 2 * tolerance)
            BRep_Builder().Range(edge, a, b)
            BRep_Builder().SameParameter(edge, True)
            ShapeFix_ShapeTolerance().SetTolerance(edge, 2 * tolerance, TopAbs_EDGE)
            return
        bad = errors > tolerance
        bad[1:] |= errors[:-1] > tolerance
        bad[:-1] |= errors[1:] > tolerance
        t = np.insert(t, np.flatnonzero(bad) + 1, (t[:-1] + step / 2)[bad])
