"""Better surfaces for the walls that curves draw along a straight move, and planes for flat walls of a turn.

OCCT describes such a wall by the curve itself: point(s, height) = curve(s) + height * direction. Where the curve runs
along the move, a step in s hardly moves the point sideways, and OCCT's intersections lose track there. The same
surface can be described by its cross-section, the curve projected across the move, by length. Then every step counts.

Only the description changes: faces, edges and vertices stay the same and stay shared.
"""

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepCheck import BRepCheck_Face, BRepCheck_NoError
from OCP.BRepTools import BRepTools
from OCP.Geom import Geom_Plane, Geom_SurfaceOfLinearExtrusion, Geom_SurfaceOfRevolution
from OCP.Geom2d import Geom2d_Line
from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face

from ..geom.fit import interpolate, to_curve
from ..geom.topo import ShapeMap, explore

STEEP = 0.3  # sine of the angle between curve and move below which a wall gets a new surface
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(8)


def improve_wall(wall: TopoDS_Face, base: TopoDS_Edge, vector: np.ndarray, tolerance: float = 1e-7) -> bool:
    """Give the wall that `base` draws along `vector` a surface without standstill. False: it doesn't need one."""
    length = float(np.linalg.norm(vector))
    direction = vector / length
    old = BRep_Tool.Surface_s(wall, TopLoc_Location())
    if not isinstance(old, Geom_SurfaceOfLinearExtrusion):
        return False  # a plane or a cylinder
    way = old.Direction()  # up or down the move. The new surface has to do the same: the border turns that way
    up = 1.0 if way.X() * direction[0] + way.Y() * direction[1] + way.Z() * direction[2] > 0 else -1.0
    curve = BRepAdaptor_Curve(base)
    a, b = curve.FirstParameter(), curve.LastParameter()
    across = np.linalg.svd(direction[None])[2][1:]  # two directions across the move, as rows
    if np.dot(np.cross(across[0], across[1]), direction) < 0:
        across = across[::-1]
    speed, total = _speed(curve, across, np.linspace(a, b, 201))
    if (speed / np.maximum(total, 1e-300)).min() > STEEP:
        return False

    section = _cross_section(curve, across, a, b, tolerance)
    if section is None:
        return False
    s, along, profile, error = section
    surface = Geom_SurfaceOfLinearExtrusion(to_curve(profile), gp_Dir(*(up * direction).tolist()))

    # the curve on the new surface: (length of the cross-section, height)
    heights = up * (_points(curve, s) @ direction)
    on_surface = interpolate(s, np.stack([along, heights], axis=1))
    middle = (s[1:] + s[:-1]) / 2
    at = on_surface(middle)
    gap = profile(np.clip(at[:, 0], 0, along[-1])) + up * at[:, 1:] * direction - _points(curve, middle)
    error = max(error, float(np.linalg.norm(gap, axis=1).max()))
    if error > 20 * tolerance:
        return False
    _replace_surface(wall, base, old, surface, on_surface, (along[0], heights[0]), (along[-1], heights[-1]), up * length, 2 * error)
    return True


def turn_plane(wall: TopoDS_Face) -> bool:
    """Turn the plane of a flat wall around if it looks the wrong way. True if it did.

    OCCT takes the plane's normal from the direction in which the curve starts. If that is the direction of the move,
    there is no such normal, and the result can be the wrong one.
    """
    plane = BRep_Tool.Surface_s(wall)
    if not isinstance(plane, Geom_Plane) or BRepCheck_Face(wall).OrientationOfWires() == BRepCheck_NoError:
        return False
    builder, location = BRep_Builder(), TopLoc_Location()
    old = BRep_Tool.Surface_s(wall, location)
    for edge in ShapeMap(explore(wall, TopAbs_EDGE)).shapes:
        builder.UpdateEdge(TopoDS.Edge(edge), None, old, location, 0.0)  # on planes OCCT finds these curves itself
    axes = plane.Position()
    turned = Geom_Plane(gp_Ax3(axes.Location(), axes.Direction().Reversed(), axes.XDirection()))
    builder.UpdateFace(wall, turned, TopLoc_Location(), 1e-7)
    return True


def flatten_turned(wall: TopoDS_Face, axis: gp_Ax1, tolerance: float = 1e-7) -> bool:
    """Give a wall that a turn draws from a curve square to the axis a plane. True if it did.

    OCCT turns lines into planes, but other curves, like the arc at the top of a fillet, into surfaces of revolution.
    Where such a wall lies on a flat face of another solid, a Boolean then sees two surfaces of different kinds on each
    other, can't join them, and gives an invalid solid.
    """
    old = BRep_Tool.Surface_s(wall)
    if not isinstance(old, Geom_SurfaceOfRevolution):
        return False
    up = np.array(axis.Direction().Coord())
    heights = [np.array(p) @ up for e in explore(wall, TopAbs_EDGE) for p in _edge_points(TopoDS.Edge(e))]
    if max(heights) - min(heights) > tolerance:
        return False
    u0, u1, v0, v1 = BRepTools.UVBounds_s(wall)
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    old.D1((u0 + u1) / 2, (v0 + v1) / 2, point, du, dv)
    normal = du.Crossed(dv)
    if normal.Magnitude() < 1e-12:
        return False
    side = 1.0 if normal.Dot(gp_Vec(axis.Direction())) > 0 else -1.0
    builder, location = BRep_Builder(), TopLoc_Location()
    old = BRep_Tool.Surface_s(wall, location)
    for edge in ShapeMap(explore(wall, TopAbs_EDGE)).shapes:
        builder.UpdateEdge(TopoDS.Edge(edge), None, old, location, 0.0)  # on planes OCCT finds these curves itself
    builder.UpdateFace(wall, Geom_Plane(point, gp_Dir(*(side * up).tolist())), TopLoc_Location(), tolerance)
    return True


def _edge_points(edge: TopoDS_Edge, count: int = 9) -> list[tuple[float, float, float]]:
    curve = BRepAdaptor_Curve(edge)
    return [curve.Value(s).Coord() for s in np.linspace(curve.FirstParameter(), curve.LastParameter(), count)]


def _points(curve: BRepAdaptor_Curve, s: np.ndarray) -> np.ndarray:
    return np.array([(p.X(), p.Y(), p.Z()) for p in map(curve.Value, s.tolist())])


def _speed(curve: BRepAdaptor_Curve, across: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speed of the curve across the move, and in total."""
    d = np.array([(v.X(), v.Y(), v.Z()) for v in (curve.DN(x, 1) for x in s.tolist())])
    return np.linalg.norm(d @ across.T, axis=1), np.linalg.norm(d, axis=1)


def _cross_section(curve, across, a: float, b: float, tolerance: float):
    """Samples s of the curve, the length of its cross-section up to each, and the cross-section as a spline by length.

    At a fold the length grows with the square of s, so even steps in s give steps in length that get shorter towards
    the fold. That is where the cross-section needs them: it starts like x^1.5 there.
    """
    s = np.linspace(a, b, 33)
    while True:
        half, mid = np.diff(s) / 2, (s[1:] + s[:-1]) / 2
        speed = _speed(curve, across, (mid[:, None] + half[:, None] * _GAUSS_X).ravel())[0].reshape(len(mid), -1)
        along = np.concatenate([[0], np.cumsum(half * (speed @ _GAUSS_W))])
        if not (np.diff(along) > 1e-13).all():
            return None
        flat = _points(curve, s) @ across.T @ across
        profile = interpolate(along, flat)
        # compare at the middles between the samples
        half_way = (
            half
            / 2
            * (_speed(curve, across, ((s[:-1] + half / 2)[:, None] + half[:, None] / 2 * _GAUSS_X).ravel())[0].reshape(len(mid), -1) @ _GAUSS_W)
        )
        errors = np.linalg.norm(profile(along[:-1] + half_way) - _points(curve, mid) @ across.T @ across, axis=1)
        if errors.max() <= tolerance or len(s) > 600:
            return s, along, profile, float(errors.max())
        bad = errors > tolerance
        bad[1:] |= errors[:-1] > tolerance
        bad[:-1] |= errors[1:] > tolerance
        s = np.insert(s, np.flatnonzero(bad) + 1, mid[bad])


def _replace_surface(wall, base, old, surface, on_surface, start, end, rise: float, tolerance: float) -> None:
    builder, nowhere = BRep_Builder(), TopLoc_Location()
    tolerance = max(tolerance, 1e-7)
    forward = TopoDS.Edge(base.Oriented(TopAbs_FORWARD))
    first, last = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(forward)), BRep_Tool.Pnt_s(TopExp.LastVertex_s(forward))
    for edge in ShapeMap(explore(wall, TopAbs_EDGE)).shapes:
        edge = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD))
        if edge.IsPartner(base):  # the base itself, or its copy at the end of the move
            shift = 0.0 if edge.IsSame(base) else rise
            line = to_curve(type(on_surface)(on_surface.t, on_surface.c + [0.0, shift], on_surface.k))
        else:  # along the move, at one end of the base
            here = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge))
            x, z = start if here.Distance(first) < here.Distance(last) else end
            line = Geom2d_Line(gp_Pnt2d(float(x), float(z)), gp_Dir2d(0, np.sign(rise)))
        builder.UpdateEdge(edge, None, old, nowhere, 0.0)
        builder.UpdateEdge(edge, line, surface, nowhere, tolerance)
    builder.UpdateFace(wall, surface, nowhere, tolerance)
