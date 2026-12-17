"""Step 1 of the engine: a clean private copy of the body whose faces all have a simple (u, v) domain."""

from build123d import Solid
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import Geom_BSplineCurve, Geom_TrimmedCurve
from OCP.Geom2d import Geom2d_Line
from OCP.ShapeFix import ShapeFix_Edge, ShapeFix_Shape, ShapeFix_ShapeTolerance
from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopoDS import TopoDS_Solid

from .measure import volume
from .topo import ShapeMap, explore, unique


def prepare(body: Solid) -> TopoDS_Solid:
    """Copy, heal if needed, check, and cut faces that close on themselves (cylinders, spheres...) in two."""
    shape = BRepBuilderAPI_Copy(body.wrapped, True, False).Shape()  # OCCT changes shapes in place
    if not BRepCheck_Analyzer(shape).IsValid():
        fix = ShapeFix_Shape(shape)
        fix.Perform()
        shape = fix.Shape()
    solids = list(explore(shape, TopAbs_SOLID))
    if len(solids) != 1 or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("the body isn't a valid solid, and healing it didn't help")
    if not all(BRep_Tool.IsClosed_s(s) for s in explore(shape, TopAbs_SHELL)):
        raise ValueError("the body isn't closed")
    if volume(solids[0]) <= 0:
        raise ValueError("the body has no volume, or its faces point inwards")
    divide = ShapeUpgrade_ShapeDivideClosed(solids[0])
    divide.SetNbSplitPoints(1)
    divide.Perform()
    divided = list(explore(divide.Result(), TopAbs_SOLID))
    if len(divided) == 1:
        _fix_same_parameter(divided[0])
        _make_cuts_exact(divided[0], ShapeMap(explore(solids[0], TopAbs_EDGE)))
    if len(divided) != 1 or not BRepCheck_Analyzer(divided[0]).IsValid():
        raise PrepareError(
            "OCCT couldn't cut the body's closed faces (cylinders, spheres, tori...) in two without breaking them. The body "
            "itself is valid. Try it turned: sweep the body turned (by 90° or 180°) along a move turned the same way, and turn "
            "the result back. The seams of its closed faces then lie elsewhere"
        )
    return divided[0]


class PrepareError(RuntimeError):
    """A valid body couldn't be made ready for the engine."""


def _fix_same_parameter(solid: TopoDS_Solid) -> None:
    """ShapeDivideClosed may leave an edge flagged as not same-parameter: a former seam whose 3D curve runs past 2 pi, as
    the meridian of a Boolean's upper half sphere does (Dec 17, 2026). As a seam it passed the check, as an edge between two
    faces it doesn't. Only flagged edges are touched."""
    fix = ShapeFix_Edge()
    for edge in unique(solid, TopAbs_EDGE):
        if not (BRep_Tool.SameParameter_s(edge) and BRep_Tool.SameRange_s(edge)):
            fix.FixSameParameter(edge)


def _make_cuts_exact(solid: TopoDS_Solid, before: ShapeMap) -> None:
    """ShapeDivideClosed approximates its cuts by splines, up to 1e-5 off. They run along u or v = constant, where
    the surface gives the exact curve with the same parameter."""
    tolerances = ShapeFix_ShapeTolerance()
    for face in unique(solid, TopAbs_FACE):
        surface = BRep_Tool.Surface_s(face)
        for edge in explore(face, TopAbs_EDGE):
            if edge in before or BRep_Tool.Degenerated_s(edge):
                continue
            old, line = BRep_Tool.Curve_s(edge, 0.0, 1.0), BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 1.0)
            if not isinstance(old, Geom_BSplineCurve) or not isinstance(line, Geom2d_Line):
                continue
            at, along = line.Location(), line.Direction()
            if along.Y() == 1 and at.Y() == 0:
                exact = surface.UIso(at.X())
            elif along.X() == 1 and at.X() == 0:
                exact = surface.VIso(at.Y())
            else:
                continue
            if isinstance(exact, Geom_TrimmedCurve):
                exact = exact.BasisCurve()
            first, last = BRep_Tool.Range_s(edge)
            steps = [first + (last - first) * k / 8 for k in range(9)]
            if max(old.Value(t).Distance(exact.Value(t)) for t in steps) < 5e-5:
                BRep_Builder().UpdateEdge(edge, exact, 1e-7)
                tolerances.SetTolerance(edge, 1e-7)


def largest_tolerance(shape) -> float:
    """Of all edges and vertices: how badly the faces of a body may fit together."""
    return max(BRep_Tool.Tolerance_s(x) for kind in (TopAbs_EDGE, TopAbs_VERTEX) for x in unique(shape, kind))
