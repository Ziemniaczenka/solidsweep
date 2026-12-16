"""The moving body, seen from the plane of the path: which way do its faces look, and how do their normals change?

Only the direction psi of a normal in that plane matters, see route.py. The kinds of faces:
    sliding  planes parallel to the path's plane. They never move outwards
    flat     psi is the same everywhere: other planes, and cylinders that lie in the plane. The whole face changes sides at
             the same moment
    ruled    psi is constant along straight lines: cylinders and cones in other positions
    round    turned around an axis that is perpendicular to the plane: psi is the angle around it. All spheres are, too
    free     anything else
"""

from dataclasses import dataclass, field

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Solid

from ..geom.sampling import FaceGeometry, interior_points
from ..geom.snap import unique_directions
from ..geom.split import split_faces
from ..geom.topo import ShapeMap, explore, unique
from ..geom.tracer import _Border, trace
from .route import Route

PARALLEL = 1e-9  # sine of an angle that counts as 0
_xyz = lambda p: np.array([p.X(), p.Y(), p.Z()])


class Special:
    """Directions of a body that matter to a move which is exactly, or almost, along or across them. (N, 3) unit vectors each."""

    def __init__(self, faces: list[FaceGeometry]):
        normals = _normals(faces)
        self.normals = np.array(normals).reshape(-1, 3)  # see there
        self.rulings = unique_directions(  # a path in a plane with one of these, parallel to it: the whole round face changes sides at once
            _xyz(g.surface.Direction()) if g.type == GeomAbs_SurfaceOfExtrusion else g.axes()[2]
            for g in faces
            if g.type in (GeomAbs_Cylinder, GeomAbs_SurfaceOfExtrusion)
        )
        self.all = unique_directions([*normals, *_axes(faces)])


def _axes(faces: list[FaceGeometry]) -> list[np.ndarray]:
    found: list[np.ndarray] = []
    for g in faces:
        if g.type == GeomAbs_SurfaceOfExtrusion:
            found.append(_xyz(g.surface.Direction()))
        elif g.type == GeomAbs_SurfaceOfRevolution:
            found.append(_xyz(g.surface.AxeOfRevolution().Direction()))
        elif not g.is_plane:
            found += list(g.axes())
    return found


def _normals(faces: list[FaceGeometry]) -> list[np.ndarray]:
    """Normals of flat faces, and of round faces along edges that run along their axis. When the path is parallel to such
    a face or edge, a whole face changes sides at once, or the silhouette runs along the whole edge."""
    found: list[np.ndarray] = []
    for g in faces:
        if g.is_plane:
            candidates = [g.axes()[2]]
        elif len(g.axes()):
            origin, axis, candidates = g._analytic[0][0], g._analytic[0][3], []
            for edge in explore(g.face, TopAbs_EDGE):
                if BRep_Tool.Degenerated_s(edge):
                    continue
                curve = BRepAdaptor_Curve(edge)
                at = np.linspace(curve.FirstParameter(), curve.LastParameter(), 9)[1:-1]
                out = np.array([_xyz(curve.Value(t)) for t in at.tolist()]) - origin
                out -= (out @ axis)[:, None] * axis
                length = np.linalg.norm(out, axis=1, keepdims=True)
                if length.min() > 1e-6 and abs(out / length - (out / length)[0]).max() < 1e-9:
                    candidates.append((out / length)[0])
        else:
            continue
        found += [c for c in candidates if not any(np.linalg.norm(np.cross(c, other)) < 1e-9 for other in found)]
    return found


class MovingFace:
    def __init__(self, face: TopoDS_Face, normal: np.ndarray):
        self.face, self.geometry, self._normal = face, FaceGeometry(face), normal
        g = self.geometry
        self.inner = interior_points(g)
        _, self.normals = g.evaluate(self.inner)
        self.axis = self.origin = None
        self.kind, self.psi = "free", None
        size = float(np.linalg.norm(np.ptp(g.evaluate(_corners(g))[0], axis=0)))
        x, middle = np.linspace(0, 1, 17), np.full(17, 0.5)
        lines = (g.evaluate(g.to_uv(np.stack(ab, axis=1)))[0] for ab in ((x, middle), (middle, x)))
        self.size = max(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) for line in lines)  # the longer one of u and v
        if abs(self.normals - self.normals[0]).max() < PARALLEL:
            tilt = np.linalg.norm(np.cross(self.normals[0], normal))
            self.kind = "sliding" if tilt * size < 1e-6 else "flat"
        elif g.type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_Sphere):
            self.origin, self.axis = g._analytic[0][0], g._analytic[0][3]
        elif g.type == GeomAbs_SurfaceOfExtrusion:
            self.axis = _xyz(g.surface.Direction())
        elif g.type == GeomAbs_SurfaceOfRevolution:
            axis = g.surface.AxeOfRevolution()
            self.origin, self.axis = _xyz(axis.Location()), _xyz(axis.Direction())
        if self.axis is not None:
            upright = np.linalg.norm(np.cross(self.axis, normal)) < PARALLEL
            lying = abs(self.axis @ normal) < PARALLEL
            if g.type == GeomAbs_Sphere:
                self.kind = "round"
            elif g.type in (GeomAbs_Cylinder, GeomAbs_SurfaceOfExtrusion):
                self.kind = "flat" if lying else "ruled"
            elif upright:
                self.kind = "round"
            elif g.type == GeomAbs_Cone:
                self.kind = "ruled"

    def crease(self):
        """f(points, normals) that changes sign where the normal is exactly across the path's plane, if there are such
        lines: the top of a lying cylinder, or of a ring. There the front starts and ends all along the way."""
        n = self._normal
        if self.kind == "flat" and self.axis is not None:
            across = np.cross(self.axis, n)
            return lambda points, normals: normals @ across
        if self.kind == "round" and self.geometry.type != GeomAbs_Sphere:

            def outwards(points, normals):
                away = points - self.origin
                away = away - (away @ n)[:, None] * n
                return (normals * away).sum(axis=1) / np.maximum(np.linalg.norm(away, axis=1), 1e-300)

            return outwards
        return None

    def holds(self, uv: np.ndarray) -> bool:
        return self.geometry.state(np.asarray(uv)[None])[0] == TopAbs_IN

    def curvature(self, uv: np.ndarray, along: np.ndarray) -> np.ndarray:
        """Curvature of the surface in the directions `along`: positive if it bends away from the outside."""
        uv = np.asarray(uv, float)
        points, normals = self.geometry.evaluate(uv)
        if self.geometry._analytic:
            return self._elementary_curvature(uv, points, normals, along)
        result = np.empty(len(uv))
        p, du, dv, duu, dvv, duv = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec()
        for i, (u, v) in enumerate(np.asarray(uv).tolist()):
            self.geometry.surface.D2(u, v, p, du, dv, duu, dvv, duv)
            a, b = _xyz(du), _xyz(dv)
            metric = np.array([[a @ a, a @ b], [a @ b, b @ b]])
            x, y = np.linalg.lstsq(metric, np.array([a @ along[i], b @ along[i]]), rcond=1e-14)[0]
            result[i] = -normals[i] @ (_xyz(duu) * x * x + 2 * _xyz(duv) * x * y + _xyz(dvv) * y * y)
        return result

    def _elementary_curvature(self, uv: np.ndarray, points: np.ndarray, normals: np.ndarray, along: np.ndarray) -> np.ndarray:
        """From the two principal curvatures: around the axis, and along the profile."""
        g = self.geometry
        (origin, x, y, _z), radii = g._analytic
        if g.type == GeomAbs_Plane:
            return np.zeros(len(uv))
        out, around = (np.cos(uv[:, :1]) * a + np.sin(uv[:, :1]) * b for a, b in ((x, y), (y, -x)))
        away = ((points - origin) * out).sum(axis=1)
        if g.type == GeomAbs_Sphere:
            return (normals * (points - origin)).sum(axis=1) / radii[0] ** 2 * (along**2).sum(axis=1)
        result = (normals * out).sum(axis=1) / np.where(away != 0, away, 1e-300) * (along * around).sum(axis=1) ** 2
        if g.type == GeomAbs_Torus:
            from_tube = points - origin - radii[0] * out
            profile = np.cross(normals, around)
            result += (normals * from_tube).sum(axis=1) / radii[1] ** 2 * (along * profile).sum(axis=1) ** 2
        return result


@dataclass
class _Side:
    """An edge as the border of one of its faces."""

    face: int
    border: _Border
    inset: bool  # the normal is across the plane all along: look a bit inside instead
    constant: float | None  # psi, if it is the same all along


@dataclass
class MovingEdge:
    shape: TopoDS_Edge
    curve: object  # Geom_Curve
    first: float
    last: float
    vertices: tuple[int, int] = (0, 0)
    sides: list[_Side] = field(default_factory=list)

    def points(self, t: np.ndarray) -> np.ndarray:
        return np.array([_xyz(p) for p in map(self.curve.Value, np.asarray(t, float).tolist())]).reshape(-1, 3)


class MovingBody:
    """Faces, edges and vertices of the body. Faces are cut at creases first."""

    def __init__(self, solid: TopoDS_Solid, route: Route):
        normal = self.normal = route.normal
        self._psi_of = route.angle_of
        faces = [MovingFace(f, normal) for f in unique(solid, TopAbs_FACE)]
        cuts = [trace(f.geometry, f.crease()) if f.crease() else [] for f in faces]
        if any(cuts):
            faces = [MovingFace(f, normal) for f in split_faces([f.face for f in faces], cuts).faces]
        self.faces = faces
        self.edges: list[MovingEdge] = []
        self.numbers, self.vertices = ShapeMap(), ShapeMap()
        for i, f in enumerate(faces):
            if f.kind == "flat":
                f.psi = float(self._psi_of(f.normals[[abs(f.normals @ normal).argmin()]])[0])
            forward = TopoDS.Face(f.face.Oriented(TopAbs_FORWARD))
            for e in explore(forward, TopAbs_EDGE):
                e = TopoDS.Edge(e)
                if BRep_Tool.Degenerated_s(e):
                    continue
                k = self.numbers.add(e)
                if k == len(self.edges):
                    self.edges.append(self._edge(e))
                self.edges[k].sides.append(self._side(i, f, e, forward))
        self.positions = np.array([_xyz(BRep_Tool.Pnt_s(v)) for v in self.vertices.shapes])
        self.edges_of_face = [[] for _ in faces]
        for k, e in enumerate(self.edges):
            for s in e.sides:
                if k not in self.edges_of_face[s.face]:
                    self.edges_of_face[s.face].append(k)

    def _edge(self, e: TopoDS_Edge) -> MovingEdge:
        e = TopoDS.Edge(e.Oriented(TopAbs_FORWARD))
        first, last = BRep_Tool.Range_s(e)
        ends = tuple(self.vertices.add(v) for v in (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)))
        return MovingEdge(e, BRep_Tool.Curve_s(e, 0.0, 1.0), first, last, ends)

    def _side(self, i: int, f: MovingFace, e: TopoDS_Edge, forward: TopoDS_Face) -> _Side:
        border = _Border(f.geometry, e, BRepAdaptor_Curve2d(e, forward))
        first, last = sorted((border.first, border.last))
        t = np.linspace(first, last, 35)[1:-1]
        normals = f.geometry.evaluate(f.geometry.to_uv(border.inside(t, 0.0)))[1]
        across = np.linalg.norm(np.cross(normals, self.normal), axis=1)
        side = _Side(i, border, bool(np.median(across) < 1e-4), f.psi)
        if f.kind != "sliding" and side.constant is None:
            psi = self.psi(side, f, t)
            if abs(np.unwrap(psi) - psi[0]).max() < 1e-9:
                side.constant = float(psi[0])
        return side

    def psi(self, side: _Side, face: MovingFace, t: np.ndarray, inset: float = 0.0) -> np.ndarray:
        """Direction of the face's normal along an edge, seen in the path's plane. inset: look that far inside the face."""
        t = np.asarray(t, float)
        if inset:
            return self._look(side, face, t, inset)[0]
        if side.constant is not None:
            return np.full(len(t), side.constant)
        if not side.inset:
            psi, tilt = self._look(side, face, t, 0.0)
            unknown = np.flatnonzero(tilt < 1e-8)  # at a pole the direction is known only next to it
            if len(unknown):
                first, last = sorted((side.border.first, side.border.last))
                room = 1e-6 * (last - first) * np.where(t[unknown] < (first + last) / 2, 1, -1)
                near, far = (self._look(side, face, t[unknown] + k * room, 0.0)[0] for k in (1, 2))
                psi[unknown] = near + (near - far + np.pi) % (2 * np.pi) - np.pi
            return psi
        near, far = (self._look(side, face, t, inset)[0] for inset in (1e-4, 2e-4))
        return near + (near - far + np.pi) % (2 * np.pi) - np.pi

    def _look(self, side: _Side, face: MovingFace, t: np.ndarray, inset: float) -> tuple[np.ndarray, np.ndarray]:
        normals = face.geometry.evaluate(face.geometry.to_uv(side.border.inside(t, inset)))[1]
        return self._psi_of(normals), np.linalg.norm(np.cross(normals, self.normal), axis=1)

    def uv(self, side: _Side, t: np.ndarray) -> np.ndarray:
        return self.faces[side.face].geometry.to_uv(side.border.inside(np.asarray(t, float), 0.0))

    def is_convex(self, edge: MovingEdge, moving: _Side, other: _Side, t: float) -> bool:
        """Does the body lie below the tangent plane of `other` next to the edge, on the side of `moving`?"""
        normal = lambda side: self.faces[side.face].geometry.evaluate(self.uv(side, np.array([t])))[1][0]
        below = self.into(edge, moving, t) @ normal(other), self.into(edge, other, t) @ normal(moving)
        return bool(max(below, key=abs) < 0)  # where a flat and a round face are tangent, only one of them says anything

    def into(self, edge: MovingEdge, side: _Side, t: float) -> np.ndarray:
        """From the edge into the face."""
        g = self.faces[side.face].geometry
        return g.evaluate(g.to_uv(side.border.inside(np.array([t]), 1e-3)))[0][0] - edge.points(np.array([t]))[0]


def _corners(g: FaceGeometry) -> np.ndarray:
    return g.to_uv(np.array([[a, b] for a in (0, 0.5, 1) for b in (0, 0.5, 1)]))
