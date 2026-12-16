"""Cut the faces of a body along traced curves. Nothing is intersected, and the pieces keep sharing their edges."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import OCP.collections as oc
from OCP.BOPAlgo import BOPAlgo_BuilderFace
from OCP.BOPTools import BOPTools_AlgoTools
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Vertex

from .measure import area, rough_area
from .sampling import FaceGeometry
from .topo import ShapeMap, explore, unique
from .tracer import CurveEnd, Field, TracedCurve, trace

SNAP = 1e-5  # mm: curve ends closer than this to each other, or to a vertex, meet there


class SplitError(RuntimeError):
    """A face couldn't be cut into clean pieces."""


@dataclass
class _Cut:
    """A point where an edge gets a new vertex (or an existing one, at its ends)."""

    parameter: float
    vertex: TopoDS_Vertex


@dataclass
class SplitBody:
    """The faces of a body after cutting."""

    parents: list[TopoDS_Face]
    pieces: list[list[TopoDS_Face]]  # per parent
    curves: list[list[TracedCurve]] = field(default_factory=list)  # per parent
    edges: ShapeMap = field(default_factory=ShapeMap)  # of the parents
    marks: list[list[float]] = field(default_factory=list)  # per edge: the parameters of its vertices now

    @property
    def faces(self) -> list[TopoDS_Face]:
        return [f for pieces in self.pieces for f in pieces]


def split_body(shape: TopoDS_Shape, function: Field, tolerance: float = 1e-7, negligible: float = 0.0) -> SplitBody:
    """Cut every face of `shape` where function(points, normals) = 0.

    negligible: leave out curves that only cut off a sliver, when that matters less than this (mm). See trace()
    """
    faces = unique(shape, TopAbs_FACE)
    return split_faces(faces, [trace(FaceGeometry(f), function, tolerance, negligible) for f in faces])


def split_faces(
    faces: list[TopoDS_Face], curves: list[list[TracedCurve]], nodes_on_edges: Iterable[CurveEnd] = (), accuracy: float = 1e-6, snap: float = SNAP
) -> SplitBody:
    """Cut faces along the curves traced on them.

    nodes_on_edges: more places where edges get a vertex
    accuracy: how much the area of a face may change (relative). From 1e-3 on it's only measured roughly, which is much faster
    snap: curve ends closer than this (mm) to each other, or to a vertex, meet there
    """
    edges = ShapeMap(e for f in faces for e in explore(f, TopAbs_EDGE))
    ends = [[] for _ in edges.shapes]
    for on_face in curves:
        for curve in on_face:
            for end in (curve.start, curve.end):
                if end is not None and end.edge is not None:
                    ends[edges.find(end.edge)].append(end)
    for end in nodes_on_edges:
        ends[edges.find(end.edge)].append(end)
    cuts = [_cut_edge(TopoDS.Edge(e), mine, snap) for e, mine in zip(edges.shapes, ends)]
    parts = [_parts(TopoDS.Edge(e), c) if len(c) > 2 else None for e, c in zip(edges.shapes, cuts)]

    def vertex_of(end: CurveEnd, nodes: list) -> TopoDS_Vertex:
        if end.edge is None:  # a node inside the face
            found = next((v for p, v in nodes if np.linalg.norm(p - end.point) < SNAP), None)
            if found is None:
                found = _vertex(end.point)
                nodes.append((end.point, found))
            return found
        return min(cuts[edges.find(end.edge)], key=lambda c: abs(c.parameter - end.parameter)).vertex

    pieces = []
    for face, on_face in zip(faces, curves):
        nodes = []
        inner = [_inner_edge(c, face, vertex_of(c.start, nodes) if c.start else None, vertex_of(c.end, nodes) if c.end else None) for c in on_face]
        border = list(explore(face.Oriented(TopAbs_FORWARD), TopAbs_EDGE))
        changed = [parts[edges.find(e)] for e in border]
        if not inner and not any(changed):
            pieces.append([face])
            continue
        loose = [p.Oriented(e.Orientation()) for e, new in zip(border, changed) for p in (new or [e])]
        pieces.append(_rebuild(face, loose, inner, accuracy))
    return SplitBody(faces, pieces, curves, edges, [[c.parameter for c in mine] for mine in cuts])


def _cut_edge(edge: TopoDS_Edge, ends: list[CurveEnd], snap: float) -> list[_Cut]:
    """Where the edge is cut, from its first to its last parameter, ends included."""
    edge = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD))
    first, last = BRep_Tool.Range_s(edge)
    result = [_Cut(first, TopExp.FirstVertex_s(edge)), _Cut(last, TopExp.LastVertex_s(edge))]
    if not ends:
        return result
    if BRep_Tool.Degenerated_s(edge):  # a pole or a tip: all points are the same vertex, only the parameter differs
        new = []
        for end in sorted(ends, key=lambda e: e.parameter):
            if min(abs(end.parameter - c.parameter) for c in result + new) > 1e-6 * (last - first):
                new.append(_Cut(end.parameter, result[0].vertex))
        return [result[0], *new, result[1]]
    at_ends = [_position(c.vertex) for c in result]
    groups: list[list[CurveEnd]] = []
    for end in sorted(ends, key=lambda e: e.parameter):
        close = [np.linalg.norm(end.point - p) < snap for p in at_ends]
        if any(close):
            k = close.index(True) if sum(close) == 1 else int(end.parameter - first > last - end.parameter)
            _grow(result[k].vertex, np.linalg.norm(end.point - at_ends[k]))
        elif groups and np.linalg.norm(groups[-1][-1].point - end.point) < snap:
            groups[-1].append(end)
        else:
            groups.append([end])
    new = []
    for group in groups:
        point = np.mean([e.point for e in group], axis=0)
        vertex = _vertex(point, max(np.linalg.norm(e.point - point) for e in group))
        new.append(_Cut(float(np.mean([e.parameter for e in group])), vertex))
    return [result[0], *new, result[1]]


def _parts(edge: TopoDS_Edge, cuts: list[_Cut]) -> list[TopoDS_Edge]:
    """The pieces of an edge between its cuts. They keep its curves on both faces."""
    edge, result = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD)), []
    for a, b in zip(cuts, cuts[1:]):
        part = TopoDS_Edge()
        BOPTools_AlgoTools.MakeSplitEdge_s(edge, _as(a.vertex, TopAbs_FORWARD), a.parameter, _as(b.vertex, TopAbs_REVERSED), b.parameter, part)
        result.append(part)
    return result


def _inner_edge(curve: TracedCurve, face: TopoDS_Face, start: TopoDS_Vertex | None, end: TopoDS_Vertex | None) -> TopoDS_Edge:
    builder, edge = BRep_Builder(), TopoDS_Edge()
    tolerance = max(2 * curve.error, 1e-7)
    if start is None:
        start = end = _vertex(curve.points[0], curve.error)
    for vertex, at in ((start, curve.first), (end, curve.last)):
        p = curve.curve.Value(at)
        _grow(vertex, np.linalg.norm(_position(vertex) - [p.X(), p.Y(), p.Z()]))
    builder.MakeEdge(edge, curve.curve, tolerance)
    builder.UpdateEdge(edge, curve.pcurve, face, tolerance)
    builder.Add(edge, _as(start, TopAbs_FORWARD))
    builder.Add(edge, _as(end, TopAbs_REVERSED))
    builder.Range(edge, curve.first, curve.last)
    builder.SameParameter(edge, True)
    builder.SameRange(edge, True)
    return edge


def _rebuild(face: TopoDS_Face, border: list[TopoDS_Edge], inner: list[TopoDS_Edge], accuracy: float) -> list[TopoDS_Face]:
    """Faces from loose edges that lie on the surface of `face`."""
    loose = oc.List_TopoDS_Shape()
    for e in border:
        loose.Append(e)
    for e in inner:  # a cut borders a piece on both sides
        loose.Append(e.Oriented(TopAbs_FORWARD))
        loose.Append(e.Oriented(TopAbs_REVERSED))
    builder = BOPAlgo_BuilderFace()
    builder.SetFace(TopoDS.Face(face.Oriented(TopAbs_FORWARD)))
    builder.SetShapes(loose)
    builder.Perform()
    pieces = [TopoDS.Face(a.Oriented(face.Orientation())) for a in builder.Areas()]
    measure, trusted = (area, 1e-4) if accuracy < 1e-3 else (rough_area, 2e-2)
    before, after = measure(face), sum(map(measure, pieces))
    off = abs(after - before)
    # areas can be a bit off, so look at the edges before giving up
    if not pieces or (off > accuracy * before + 1e-7 and (off > trusted * before or not _complete(pieces, border, inner))):
        raise SplitError(f"a face fell apart while cutting it (area {before:.6g} -> {after:.6g})")
    return pieces


def _vertex(point: np.ndarray, tolerance: float = 0.0) -> TopoDS_Vertex:
    vertex = TopoDS_Vertex()
    BRep_Builder().MakeVertex(vertex, gp_Pnt(*map(float, point)), float(tolerance) + 2e-7)
    return vertex


def _grow(vertex: TopoDS_Vertex, distance: float) -> None:
    """Make the vertex's tolerance cover a curve that ends this far from it."""
    BRep_Builder().UpdateVertex(vertex, float(distance) + 2e-7)


def _position(vertex: TopoDS_Vertex) -> np.ndarray:
    p = BRep_Tool.Pnt_s(vertex)
    return np.array([p.X(), p.Y(), p.Z()])


def _as(vertex: TopoDS_Vertex, orientation) -> TopoDS_Vertex:
    return TopoDS.Vertex(vertex.Oriented(orientation))


def _complete(pieces: list[TopoDS_Face], border: list[TopoDS_Edge], inner: list[TopoDS_Edge]) -> bool:
    """Does every edge of the border belong to one piece, and every cut to two?"""
    edges = ShapeMap()
    uses = Counter(edges.add(e) for piece in pieces for e in unique(piece, TopAbs_EDGE))
    return all(uses[edges.add(e)] == count for group, count in ((border, 1), (inner, 2)) for e in group)
