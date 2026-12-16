"""Build faces that share their vertices and edges.

What lies at the same place is the same thing: a new vertex or edge that is closer than CLOSE to an existing one is
replaced by it. So slivers that are thinner than that disappear by themselves, and the rest stays connected.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.Geom import Geom_Curve, Geom_Surface
from OCP.Geom2d import Geom2d_Line
from OCP.gp import gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Vertex, TopoDS_Wire

from .arrange import Area, Loose, areas
from .sheet import Sheet
from .topo import explore

CLOSE = 1e-5  # mm
_SHARES = np.concatenate([[0, 1e-4, 1e-3, 5e-3, 0.02], np.linspace(0.05, 0.95, 37), [0.98, 0.995, 0.999, 0.9999, 1]])


@dataclass
class WeldedEdge:
    geom: Geom_Curve | None  # None: the edge is only a point in space, and a line in the (u, v) of one face
    first: float
    last: float
    start: int  # vertex at `first`
    end: int
    shape: TopoDS_Edge | None
    t: np.ndarray
    points: np.ndarray  # at t


@dataclass
class Use:
    """A welded edge in the parameter plane of a new face. `coords` (N, 2) belong to `points` (N, 3) and run from the
    edge's start to its end in this plane, which is against the welded edge itself if `forward` is False."""

    edge: int
    forward: bool
    points: np.ndarray
    coords: np.ndarray


class Weld:
    def __init__(self):
        self.builder = BRep_Builder()
        self.positions = np.empty((0, 3))
        self.vertices: list[TopoDS_Vertex] = []
        self._slack: list[float] = []
        self.edges: list[WeldedEdge] = []
        self._between: dict[frozenset, list[int]] = defaultdict(list)
        self.largest_gap = 0.0

    # --- vertices and edges
    def vertex(self, point: np.ndarray) -> int:
        point = np.asarray(point, float)
        if len(self.positions):
            away = np.linalg.norm(self.positions - point, axis=1)
            k = int(away.argmin())
            if away[k] < CLOSE:
                self._reach(k, away[k])
                return k
        vertex = TopoDS_Vertex()
        self.builder.MakeVertex(vertex, gp_Pnt(*point.tolist()), 2e-7)
        self.positions = np.vstack([self.positions, point])
        self.vertices.append(vertex)
        self._slack.append(0.0)
        return len(self.vertices) - 1

    def _reach(self, k: int, distance: float) -> None:
        if distance > self._slack[k]:
            self._slack[k] = float(distance)
            self.builder.UpdateVertex(self.vertices[k], float(distance) + 2e-7)

    def edge(self, geom: Geom_Curve, first: float, last: float, tolerance: float = 1e-7) -> tuple[int, bool] | None:
        """(number, True if it runs the same way). None if there is nothing left of it."""
        t = first + _SHARES * (last - first)
        points = _values(geom, t)
        start, end = self.vertex(points[0]), self.vertex(points[-1])
        if start == end and np.linalg.norm(points - points[0], axis=1).max() < 2 * CLOSE:
            return None
        for k in self._between[frozenset((start, end))]:
            if self._same(self.edges[k], points):
                other = self.edges[k]
                if start != end:
                    return k, other.start == start
                quarter = points[int(np.searchsorted(_SHARES, 0.25))]
                where = np.linalg.norm(other.points - quarter, axis=1).argmin()
                return k, bool(where < len(other.points) / 2)
        shape = TopoDS_Edge()
        self.builder.MakeEdge(shape, geom, tolerance)
        self.builder.Add(shape, TopoDS.Vertex(self.vertices[start].Oriented(TopAbs_FORWARD)))
        self.builder.Add(shape, TopoDS.Vertex(self.vertices[end].Oriented(TopAbs_REVERSED)))
        self.builder.Range(shape, float(first), float(last))
        self.builder.SameParameter(shape, True)
        self.builder.SameRange(shape, True)
        self.edges.append(WeldedEdge(geom, float(first), float(last), start, end, shape, t, points))
        self._between[frozenset((start, end))].append(len(self.edges) - 1)
        return len(self.edges) - 1, True

    def point(self, vertex: int) -> int:
        """An edge that is only a point in space, like the pole of a sphere."""
        self.edges.append(WeldedEdge(None, 0.0, 1.0, vertex, vertex, None, np.zeros(1), self.positions[vertex][None]))
        return len(self.edges) - 1

    @staticmethod
    def _same(other: WeldedEdge, points: np.ndarray) -> bool:
        for p in points[[6, 14, 23, 32, 40]]:
            away = np.linalg.norm(other.points - p, axis=1)
            k = int(away.argmin())
            near = other.t[k]
            low, high = other.t[max(0, k - 1)], other.t[min(len(other.t) - 1, k + 1)]
            at, d = gp_Pnt(), gp_Vec()
            best = away[k]
            for _ in range(8):
                other.geom.D1(float(near), at, d)
                off, along = np.array([at.X(), at.Y(), at.Z()]) - p, np.array([d.X(), d.Y(), d.Z()])
                best = min(best, np.linalg.norm(off))
                near = float(np.clip(near - off @ along / max(along @ along, 1e-300), low, high))
            if best > CLOSE:
                return False
        return True

    # --- faces
    def faces(
        self,
        surface: Geom_Surface,
        uses: list[Use],
        keep: Callable[[Area], bool],
        outwards: Callable[[np.ndarray], np.ndarray],
        to_uv: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> list[TopoDS_Face]:
        """Faces on `surface`, one per area that the edges enclose.

        keep: is an area wanted?
        outwards: the normal the face should have at a point of the parameter plane
        to_uv: from the parameter plane to the (u, v) of the surface, roughly. Not needed for planes
        """
        sheet = Sheet(surface)
        if not uses:
            return []
        extent = np.maximum(np.ptp(np.vstack([u.coords for u in uses]), axis=0), 1e-300)
        unique: dict[int, list[Use]] = defaultdict(list)
        for use in uses:
            if all(abs((use.coords[22] - other.coords[22]) / extent).max() > 0.02 for other in unique[use.edge]):
                unique[use.edge].append(use)
        uses = [use for same in unique.values() for use in same]
        seen: dict[int, list[np.ndarray]] = defaultdict(list)

        def node(vertex: int, at: np.ndarray):
            """The same vertex can be at two places in the plane: the two ends of a line that is only a point in space."""
            for i, other in enumerate(seen[vertex]):
                if abs((at - other) / extent).max() < 2e-3:
                    return vertex, i
            seen[vertex].append(at)
            return vertex, len(seen[vertex]) - 1

        loose = []
        for i, use in enumerate(uses):
            e = self.edges[use.edge]
            a, b = (e.start, e.end) if use.forward else (e.end, e.start)
            loose.append(Loose(i, node(a, use.coords[0]), node(b, use.coords[-1]), use.coords))
        result = []
        for area in areas(loose):
            if not keep(area):
                continue
            inner = area.inner
            if sheet.is_plane:
                where = lambda c, points: sheet.nearest(points, np.zeros((len(points), 2)))
            else:
                where = lambda c, points: sheet.nearest(points, to_uv(c))
            outline = np.vstack([_run(uses[i], along)[1][:-1] for i, along in area.loops[0]])
            in_space = np.vstack([_run(uses[i], along)[0][:-1] for i, along in area.loops[0]])
            flat = where(outline, in_space)
            turned = _shoelace(flat) < 0
            face = TopoDS_Face()
            self.builder.MakeFace(face, surface, TopLoc_Location(), 1e-7)
            for loop in area.loops:
                wire = TopoDS_Wire()
                self.builder.MakeWire(wire)
                for i, along in reversed(loop) if turned else loop:
                    use = uses[i]
                    forward = (along == use.forward) != turned
                    shape = self.edges[use.edge].shape
                    if shape is None:
                        shape = self._point_edge(use, to_uv, face)
                    else:
                        self._put_on(use, sheet, to_uv, face)
                    self.builder.Add(wire, shape.Oriented(TopAbs_FORWARD if forward else TopAbs_REVERSED))
                wire.Closed(True)
                self.builder.Add(face, wire)
            normal = sheet.normals(np.zeros((1, 2)) if sheet.is_plane else to_uv(inner[None]))[0]
            if normal @ outwards(inner) < 0:
                face.Reverse()
            result.append(face)
        return result

    def _point_edge(self, use: Use, to_uv, face: TopoDS_Face) -> TopoDS_Edge:
        a, b = to_uv(use.coords[[0, -1]])
        length = float(np.linalg.norm(b - a))
        line = Geom2d_Line(gp_Pnt2d(*a.tolist()), gp_Dir2d(*((b - a) / length).tolist()))
        shape, vertex = TopoDS_Edge(), self.vertices[self.edges[use.edge].start]
        self.builder.MakeEdge(shape)
        self.builder.UpdateEdge(shape, line, face, 1e-7)
        self.builder.Add(shape, TopoDS.Vertex(vertex.Oriented(TopAbs_FORWARD)))
        self.builder.Add(shape, TopoDS.Vertex(vertex.Oriented(TopAbs_REVERSED)))
        self.builder.Range(shape, 0.0, length)
        self.builder.Degenerated(shape, True)
        return shape

    def _put_on(self, use: Use, sheet: Sheet, to_uv, face: TopoDS_Face) -> None:
        """Give the edge its curve on the surface."""
        e = self.edges[use.edge]
        points, coords = (use.points, use.coords) if use.forward else (use.points[::-1], use.coords[::-1])

        def near(t: np.ndarray) -> np.ndarray:
            return to_uv(interpolate_along(points, coords, _values(e.geom, t)))

        curve, gap = sheet.curve(e.geom, e.first, e.last, near if to_uv else lambda t: np.zeros((len(t), 2)))
        self.largest_gap = max(self.largest_gap, gap)
        tolerance = max(2 * gap, 1e-7)
        if curve is not None:
            self.builder.UpdateEdge(e.shape, curve, sheet.geom, TopLoc_Location(), tolerance)
        else:
            self.builder.UpdateEdge(e.shape, tolerance)
        for k in (e.start, e.end):
            self._reach(k, max(self._slack[k], gap))

    def copy(self, face: TopoDS_Face, shift: np.ndarray, cuts: Callable[[TopoDS_Edge], Iterable[float]] = lambda e: ()) -> TopoDS_Face | None:
        """The face, moved by `shift`, with welded edges. cuts(edge): parameters where an edge gets more vertices.

        None for a sliver that is so thin that its two sides become the same edge."""
        move = gp_Vec(*np.asarray(shift, float).tolist())
        forward = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
        surface = Geom_Surface.Translated(BRep_Tool.Surface_s(forward), move)
        result, nowhere = TopoDS_Face(), TopLoc_Location()
        self.builder.MakeFace(result, surface, nowhere, BRep_Tool.Tolerance_s(face))
        sheet, used = None, Counter()
        for wire in explore(forward, TopAbs_WIRE):
            new = TopoDS_Wire()
            self.builder.MakeWire(new)
            for edge in explore(wire, TopAbs_EDGE):
                edge = TopoDS.Edge(edge)
                first, last = BRep_Tool.Range_s(edge)
                on_surface = BRep_Tool.CurveOnSurface_s(edge, forward, 0.0, 1.0)
                if BRep_Tool.Degenerated_s(edge):
                    self._copy_degenerated(edge, first, last, on_surface, move, surface, new)
                    continue
                geom = Geom_Curve.Translated(BRep_Tool.Curve_s(edge, 0.0, 1.0), move)
                marks = [first, *sorted(c for c in cuts(edge) if first + 1e-9 * (last - first) < c < last - 1e-9 * (last - first)), last]
                for a, b in zip(marks, marks[1:]):
                    found = self.edge(geom, a, b, max(BRep_Tool.Tolerance_s(edge), 1e-7))
                    if found is None:
                        continue
                    number, same = found
                    used[number] += 1
                    e = self.edges[number]
                    if on_surface is not None:
                        exact = (
                            same
                            and abs(e.first - a) + abs(e.last - b) < 1e-9
                            and np.linalg.norm(_values(geom, e.t[::11]) - e.points[::11], axis=1).max() < 1e-7
                        )
                        if exact:
                            curve, gap = on_surface, 0.0
                        else:  # another edge is at the same place
                            sheet = sheet or Sheet(surface)
                            t = a + _SHARES * (b - a)
                            uv = np.array([(p.X(), p.Y()) for p in map(on_surface.Value, t.tolist())])
                            points = _values(geom, t)
                            curve, gap = sheet.curve(e.geom, e.first, e.last, lambda x: interpolate_along(points, uv, _values(e.geom, x)))
                        if curve is not None:
                            self.builder.UpdateEdge(e.shape, curve, surface, nowhere, max(2 * gap, 1e-7))
                    way = TopAbs_FORWARD if (edge.Orientation() == TopAbs_FORWARD) == same else TopAbs_REVERSED
                    self.builder.Add(new, e.shape.Oriented(way))
            new.Closed(True)
            self.builder.Add(result, new)
        return None if set(used.values()) <= {2} else TopoDS.Face(result.Oriented(face.Orientation()))

    def _copy_degenerated(self, edge, first, last, on_surface, move, surface, wire) -> None:
        p = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge)).Translated(move)
        vertex = self.vertices[self.vertex(np.array([p.X(), p.Y(), p.Z()]))]
        new = TopoDS_Edge()
        self.builder.MakeEdge(new)
        self.builder.UpdateEdge(new, on_surface, surface, TopLoc_Location(), 1e-7)
        self.builder.Add(new, TopoDS.Vertex(vertex.Oriented(TopAbs_FORWARD)))
        self.builder.Add(new, TopoDS.Vertex(vertex.Oriented(TopAbs_REVERSED)))
        self.builder.Range(new, first, last)
        self.builder.Degenerated(new, True)
        self.builder.Add(wire, new.Oriented(edge.Orientation()))


def _values(geom: Geom_Curve, t: np.ndarray) -> np.ndarray:
    return np.array([(p.X(), p.Y(), p.Z()) for p in map(geom.Value, np.asarray(t, float).tolist())]).reshape(-1, 3)


def interpolate_along(points: np.ndarray, coords: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The coordinates that belong to points on a polyline, which are close to `at`."""
    a, d = points[:-1], np.diff(points, axis=0)
    t = np.clip(((at[:, None] - a) * d).sum(axis=-1) / np.maximum((d * d).sum(axis=1), 1e-300), 0, 1)
    k = np.linalg.norm(at[:, None] - a - t[..., None] * d, axis=-1).argmin(axis=1)
    return coords[k] + t[np.arange(len(at)), k][:, None] * (coords[k + 1] - coords[k])


def _run(use: Use, along: bool) -> tuple[np.ndarray, np.ndarray]:
    return (use.points, use.coords) if along else (use.points[::-1], use.coords[::-1])


def _shoelace(o: np.ndarray) -> float:
    p, q = o - o[0], np.roll(o, -1, axis=0) - o[0]
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)
