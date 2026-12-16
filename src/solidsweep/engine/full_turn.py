"""A full turn about an axis.

The swept volume is a body of revolution. In a half-plane through the axis it covers every point (r, z) whose
circle about the axis meets the body: the body's outline, seen around the axis. The border of that outline is made of
the images of silhouettes, of edges between faces that look different ways, and of flat faces across the axis. These
are drawn in the half-plane, the half-plane is cut along them, and the areas whose circle meets the body are kept and
revolved once. There is no Boolean in 3D.
"""

import math

import numpy as np
import OCP.collections as oc
from build123d import Solid
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools_ReShape
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_INTERNAL, TopAbs_ON, TopAbs_SOLID
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Shell
from scipy.optimize import minimize_scalar

from ..debug import Dump
from ..geom.fit import fit_curve, to_curve
from ..geom.prepare import largest_tolerance, prepare
from ..geom.sampling import FaceGeometry, interior_points, points_in_sliver
from ..geom.topo import ShapeMap, explore, unique
from .assemble import PointCheck, first_correct, unchanged, unify
from .boolean import fuse
from .moves import ON_AXIS, Rotation, cast_arc
from .result import SweepError, SweepReport, SweepResult
from .straight import StraightPointTest, face_side, snapped_move, split_along

SAMPLES = 257  # along each edge, to find where its image turns back
STRAIGHT = 1e-9  # mm: an image this close to a straight line is one


def sweep_full_turn(
    body: Solid, rotation: Rotation, tolerance: float, clean: bool, report: SweepReport, dump: Dump, max_gap: float | None = None
) -> SweepResult:
    """Everything `body` covers in a full turn about the rotation's axis."""
    report.intervals, report.body_faces = [(0.0, 1.0)], len(unique(body.wrapped, TopAbs_FACE))
    with report.timed("prepare"):
        solid = prepare(body)
        rotation = snapped_move(rotation, solid, tolerance, report)
        rotation.angle, rotation.reach = 2 * math.pi, 2 * math.pi * rotation.scale
        fuzzy = max(tolerance, largest_tolerance(solid))
        if fuzzy > tolerance:
            report.warnings.append(f"the body's own tolerance is {fuzzy:.2g} mm, larger than the one asked for")
    dump("body", solid)
    with report.timed("split"):
        split = split_along(unique(solid, TopAbs_FACE), rotation, tolerance)
        sides = [face_side(f, rotation, tolerance) for f in split.faces]
    report.pieces, report.front = len(split.faces), sides.count(1)
    if 1 not in sides:  # a body of revolution about the axis
        return unchanged(body, report)
    outline = _Outline(rotation, tolerance)
    with report.timed("boundary"):
        curves = outline.curves(split.faces, sides)
        report.fit_error = max([report.fit_error, *outline.errors, *(c.error for curves in split.curves for c in curves)])
        dump("outline", curves)
        shape = outline.revolve(curves, solid, fuzzy)
        candidates = outline.walls(curves)
    with report.timed("validate"):
        points = PointCheck(StraightPointTest(body, rotation), 10 * fuzzy, candidates, max_gap)
    return first_correct([iter([shape])], points, clean, report, dump)


class _Outline:
    """The body seen around the axis, in the half-plane of the points a + r u + z w (r >= 0)."""

    def __init__(self, rotation: Rotation, tolerance: float):
        self.rotation, self.tolerance = rotation, tolerance / 10
        w = rotation.direction
        u = np.cross(w, [1.0, 0.0, 0.0])
        u = u if np.linalg.norm(u) > 0.5 else np.cross(w, [0.0, 1.0, 0.0])
        self.u, self.w = u / np.linalg.norm(u), w
        self.v = np.cross(w, self.u)
        self.errors: list[float] = []

    def rz(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = np.atleast_2d(points) - self.rotation.origin
        z = rel @ self.w
        return np.linalg.norm(rel - np.outer(z, self.w), axis=1), z

    def point(self, r, z) -> np.ndarray:
        return self.rotation.origin + np.outer(r, self.u) + np.outer(z, self.w)

    # --- the curves
    def curves(self, faces: list[TopoDS_Face], sides: list[int]) -> list[TopoDS_Edge]:
        """Images of everything that can be a part of the outline's border.

        An edge between two front pieces, or two back pieces, never is: circles near it meet the body on both sides.
        Images that lie on each other, as those of mirrored edges do, are drawn once."""
        edges, around = ShapeMap(), {}
        for face, side in zip(faces, sides):
            for e in explore(face, TopAbs_EDGE):
                around.setdefault(edges.add(e), set()).add(side)
        result = []
        for k, seen in around.items():
            edge = TopoDS.Edge(edges.shapes[k])
            if seen not in ({1}, {-1}) and not BRep_Tool.Degenerated_s(edge):
                result += self._image(edge)
        for face, side in zip(faces, sides):
            if side == 0 and FaceGeometry(face).is_plane:
                result += self._across(face)
        return self._once(result)

    def _once(self, edges: list[TopoDS_Edge]) -> list[TopoDS_Edge]:
        """Without images that lie on an earlier one: the same ends, and no point farther from it than two fits."""
        kept, ends, lines = [], [], []
        for e in edges:
            c = BRepAdaptor_Curve(e)
            points = np.array([c.Value(x).Coord() for x in np.linspace(c.FirstParameter(), c.LastParameter(), 1025)])
            near = lambda k: (
                min(np.linalg.norm(ends[k] - points[[0, -1]], axis=1).max(), np.linalg.norm(ends[k] - points[[-1, 0]], axis=1).max()) < 1e-7
            )
            if any(near(k) and _from_polyline(points[::32], lines[k]).max() <= 2 * self.tolerance + 1e-9 for k in range(len(kept))):
                continue
            kept.append(e)
            ends.append(points[[0, -1]])
            lines.append(points)
        return kept

    def _image(self, edge: TopoDS_Edge) -> list[TopoDS_Edge]:
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        value = lambda t: np.array([curve.Value(float(x)).Coord() for x in np.atleast_1d(t)])
        t = np.linspace(first, last, SAMPLES)
        points = value(t)
        r, z = self.rz(points)
        if r.max() < ON_AXIS or (np.ptp(r) < 1e-9 and np.ptp(z) < 1e-9):  # on the axis, or a circle about it
            return []
        exact = self._turned(edge, points, r)
        if exact is not None:
            return [exact]
        # where the image turns back: the edge runs along its circle there, and the image stops
        d = np.diff(np.c_[r, z], axis=0)
        speed = lambda x: float(np.linalg.norm(self._image_speed(curve, x)))
        usual = np.linalg.norm(d, axis=1).sum() / (last - first)
        cuts, stops = [first], [speed(first) < 1e-3 * usual]
        for i in np.flatnonzero((d[:-1] * d[1:]).sum(axis=1) < 0) + 1:
            cuts.append(
                minimize_scalar(speed, bounds=(t[i - 1], t[i + 1]), method="bounded", options={"xatol": 1e-14 * max(1.0, abs(last - first))}).x
            )
            stops.append(True)
        cuts.append(last)
        stops.append(speed(last) < 1e-3 * usual)
        result = []
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if b - a > 1e-12 * max(1.0, abs(last - first)):
                result.append(self._fitted(lambda x: self.point(*self.rz(value(x))), a, b, (stops[k], stops[k + 1])))
        return result

    def _image_speed(self, curve: BRepAdaptor_Curve, x: float) -> np.ndarray:
        p, d = gp_Pnt(), gp_Vec()
        curve.D1(float(x), p, d)
        rel = np.array(p.Coord()) - self.rotation.origin
        out = rel - (rel @ self.w) * self.w
        r = np.linalg.norm(out)
        tangent = np.array(d.Coord())
        along = tangent @ self.w
        # on the axis, r grows whichever way the edge leaves it
        return np.array([tangent @ out / r if r > 1e-12 else np.linalg.norm(tangent - along * self.w), along])

    def _turned(self, edge: TopoDS_Edge, points: np.ndarray, r: np.ndarray) -> TopoDS_Edge | None:
        """The edge itself, turned into the half-plane, if it lies in one half-plane through the axis already."""
        rel = points[r > 1e-6] - self.rotation.origin
        if not len(rel):
            return None
        angles = np.unwrap(np.arctan2(rel @ self.v, rel @ self.u))
        if np.ptp(angles) > 1e-12:
            return None
        turn = gp_Trsf()
        turn.SetRotation(self.rotation.axis, -float(angles[0]))
        geometry = BRep_Tool.Curve_s(edge, 0.0, 1.0)  # with the edge's location applied
        first, last = BRep_Tool.Range_s(edge)
        return BRepBuilderAPI_MakeEdge(geometry.Transformed(turn), first, last).Edge()

    def _fitted(self, image, a: float, b: float, stops: tuple[bool, bool] = (False, False)) -> TopoDS_Edge:
        """image(t), t from a to b, as an edge. Where the image stops, at a fold, it moves like the square of the distance
        from there: a curve fitted in t would stand still at that end, and so would the surface it turns into. OCCT's
        distance searches then miss points beside it. So the fit runs in s, with t like the square root of s there."""
        if stops == (True, True):
            along = lambda s: a + (b - a) * np.arccos(np.clip(1 - 2 * s, -1.0, 1.0)) / np.pi
        elif stops[1]:
            along = lambda s: b - (b - a) * np.sqrt(np.clip(1 - s, 0.0, 1.0))
        elif stops[0]:
            along = lambda s: a + (b - a) * np.sqrt(np.clip(s, 0.0, 1.0))
        else:
            along = lambda s: a + (b - a) * s
        function = lambda s: image(along(np.asarray(s, float)))
        ends = function(np.array([0.0, 1.0]))
        middle = function(np.linspace(0.0, 1.0, 33))
        chord = ends[1] - ends[0]
        length = float(np.linalg.norm(chord))
        if length > 0:
            off = middle - ends[0] - np.outer((middle - ends[0]) @ chord / length**2, chord)
            if np.linalg.norm(off, axis=1).max() < STRAIGHT:
                return BRepBuilderAPI_MakeEdge(gp_Pnt(*ends[0].tolist()), gp_Pnt(*ends[1].tolist())).Edge()
        spline, error = fit_curve(function, 0.0, 1.0, self.tolerance)
        self.errors.append(error)
        return BRepBuilderAPI_MakeEdge(to_curve(spline), 0.0, 1.0).Edge()

    def _across(self, face: TopoDS_Face) -> list[TopoDS_Edge]:
        """A flat face across the axis covers a straight piece of the half-plane: from its nearest to its farthest
        point, or from the axis on if the axis passes through it. Its edges can miss parts of that: circles about the
        axis are only points."""
        heights, lows, highs = [], [], []
        for e in explore(face, TopAbs_EDGE):
            if not BRep_Tool.Degenerated_s(TopoDS.Edge(e)):
                c = BRepAdaptor_Curve(TopoDS.Edge(e))
                radius = lambda x, c=c: float(self.rz(np.array(c.Value(float(x)).Coord()))[0][0])
                t = np.linspace(c.FirstParameter(), c.LastParameter(), SAMPLES)
                r, z = self.rz(np.array([c.Value(float(x)).Coord() for x in t]))
                heights.append(z)
                lows.append(_extreme(radius, t, r, 1.0))  # exactly: the images of the edges turn back there
                highs.append(_extreme(radius, t, r, -1.0))
        height = float(np.median(np.concatenate(heights)))
        foot = self.point([0.0], [height])[0]
        inside = BRepClass_FaceClassifier(face, gp_Pnt(*foot.tolist()), 1e-7).State() in (TopAbs_IN, TopAbs_ON)
        low, high = 0.0 if inside else min(lows), max(highs)
        if high - low < 1e-9:
            return []
        ends = self.point([low, high], [height, height])
        return [BRepBuilderAPI_MakeEdge(gp_Pnt(*ends[0].tolist()), gp_Pnt(*ends[1].tolist())).Edge()]

    # --- areas
    def revolve(self, curves: list[TopoDS_Edge], solid: TopoDS_Shape, fuzzy: float) -> TopoDS_Shape:
        """The areas whose circles meet the body, revolved once."""
        points = np.vstack([self._ends(e) for e in curves])
        r, z = self.rz(points)
        margin = 0.1 * max(float(np.ptp(z)), float(r.max())) + 1.0
        corners = self.point([0.0, r.max() + margin, r.max() + margin, 0.0], [z.min() - margin, z.min() - margin, z.max() + margin, z.max() + margin])
        sheet = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(*(gp_Pnt(*c.tolist()) for c in corners), True).Wire(), True).Face()
        arguments, tools = oc.List_TopoDS_Shape(), oc.List_TopoDS_Shape()
        arguments.Append(sheet)
        for e in curves:
            tools.Append(e)
        splitter = BRepAlgoAPI_Splitter()
        splitter.SetArguments(arguments)
        splitter.SetTools(tools)
        splitter.SetFuzzyValue(1e-7)
        splitter.Build()
        if not splitter.IsDone():
            raise SweepError("the outline around the axis couldn't be built")
        areas = unique(splitter.Shape(), TopAbs_FACE)
        meets = _Meets(solid, self.rotation)
        kept = [a for a in areas if (inside := self._inside(a)) is None or meets(inside)]
        if not kept:
            raise SweepError("no area of the outline around the axis meets the body")
        shell, builder = TopoDS_Shell(), BRep_Builder()
        builder.MakeShell(shell)
        for a in kept:
            builder.Add(shell, a)
        faces = [_without_loose_edges(f) for f in unique(unify(shell), TopAbs_FACE)]
        solids = [s for f in faces for s in explore(BRepPrimAPI_MakeRevol(f, self.rotation.axis, 2 * math.pi, False).Shape(), TopAbs_SOLID)]
        return solids[0] if len(solids) == 1 else fuse(solids, fuzzy)

    def _ends(self, edge: TopoDS_Edge) -> np.ndarray:
        c = BRepAdaptor_Curve(edge)
        return np.array([c.Value(x).Coord() for x in np.linspace(c.FirstParameter(), c.LastParameter(), 9)])

    def _inside(self, area: TopoDS_Face) -> np.ndarray | None:
        """A point inside the area. None if it's too thin for one: then it lies along images, all of which are in the
        outline, and is kept."""
        g = FaceGeometry(area)
        uv = interior_points(g)
        uv = uv if len(uv) else points_in_sliver(g)
        return g.evaluate(uv[:1])[0][0] if len(uv) else None

    def walls(self, curves: list[TopoDS_Edge]) -> list[TopoDS_Face]:
        """What the curves draw in a full turn: the faces the result is made of."""
        return [f for e in curves for f in unique(BRepPrimAPI_MakeRevol(e, self.rotation.axis, 2 * math.pi, False).Shape(), TopAbs_FACE)]


class _Meets:
    """Does the circle about the axis through a point meet the body?"""

    def __init__(self, solid: TopoDS_Shape, rotation: Rotation):
        self.rotation = rotation
        self._ray = IntCurvesFace_ShapeIntersector()
        self._ray.Load(solid, 1e-9)
        self._inside = BRepClass3d_SolidClassifier(solid)

    def __call__(self, point: np.ndarray) -> bool:
        circle = self.rotation.circle(point)
        if circle is not None:
            cast_arc(self._ray, circle, 0.0, 2 * math.pi)
            if self._ray.NbPnt() > 0:
                return True
        self._inside.Perform(gp_Pnt(*point.tolist()), 1e-7)
        return self._inside.State() == TopAbs_IN


def _from_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance from each point to the polyline through `line`."""
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(np.einsum("pkj,kj->pk", points[:, None] - a, ab) / np.maximum((ab * ab).sum(axis=1), 1e-300), 0.0, 1.0)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * ab), axis=2).min(axis=1)


def _extreme(function, t: np.ndarray, values: np.ndarray, sign: float) -> float:
    """The smallest (sign 1) or largest (sign -1) value of function(t), refined from the best of the samples."""
    i = int(np.argmin(sign * values))
    best = float(values[i])
    if 0 < i < len(t) - 1:
        found = minimize_scalar(
            lambda x: sign * function(x), bounds=(t[i - 1], t[i + 1]), method="bounded", options={"xatol": 1e-14 * max(1.0, abs(t[-1] - t[0]))}
        )
        best = min(best, sign * float(found.fun), key=lambda v: sign * v)
    return best


def _without_loose_edges(face: TopoDS_Face) -> TopoDS_Face:
    """The face without the edges inside it. Images that end within the outline are kept in the area as INTERNAL edges
    by the splitter, and revolved, they would become faces inside the solid."""
    loose = [e for e in explore(face, TopAbs_EDGE) if e.Orientation() == TopAbs_INTERNAL]
    if not loose:
        return face
    reshape = BRepTools_ReShape()
    for e in loose:
        reshape.Remove(e)
    return TopoDS.Face(reshape.Apply(face))
