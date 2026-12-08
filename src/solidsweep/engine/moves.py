"""The two moves under which the silhouette stays where it is on the body: a straight move, and a turn about a fixed
axis. Every point of the body runs along a path of its own that doesn't change: a line, or a circle about the axis. So
the straight method works for both (straight.py). Only what is here differs.
"""

import math

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.Geom import Geom_Circle
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_SurfaceOfRevolution, GeomAbs_Torus
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopoDS import TopoDS_Edge, TopoDS_Shape

from ..geom.sampling import FaceGeometry
from ..geom.snap import snap

ON_AXIS = 1e-9  # mm: points this close to the axis don't move
PARALLEL = 1e-12  # sine of an angle: axes of the body that are parallel to the turn's axis


class Translation:
    """A straight move by `vector`."""

    def __init__(self, vector: np.ndarray):
        self.vector = np.asarray(vector, float)
        self.length = float(np.linalg.norm(self.vector))
        self.direction = self.vector / self.length
        self.reach = self.length  # mm: the longest way a point goes

    def field(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """How fast the surface moves outwards, at most about 1. Its sign tells front from back."""
        return normals @ self.direction

    def velocity(self, points: np.ndarray) -> np.ndarray:
        """Direction and relative speed of the points, at most about 1."""
        return np.broadcast_to(self.direction, np.shape(points))

    def sweep(self, shape: TopoDS_Shape) -> BRepPrimAPI_MakePrism:
        return BRepPrimAPI_MakePrism(shape, gp_Vec(*self.vector.tolist()), False, True)

    def carry(self, point: np.ndarray, fractions) -> np.ndarray:
        """Where `point` is after these fractions of the move (negative: before it): (N, 3)."""
        return point + np.asarray(fractions, float)[:, None] * self.vector

    def skip(self, point: np.ndarray, distance: float) -> float:
        """The fraction of the move after which `point` has gone `distance` mm. At most a tenth."""
        return min(distance / self.length, 0.1)

    def cast(self, intersector: IntCurvesFace_ShapeIntersector, point: np.ndarray, way: int = 1, skip: float = 0.0, beyond: float = 0.0) -> bool:
        """Intersect the path of `point` with the shape loaded in the intersector: forwards (way 1), or back to where
        it came from (way -1). The first `skip` mm are left out, at most a tenth of the way, and the path goes on for
        `beyond` mm more. Parameters grow along the path. False if the point doesn't move."""
        line = gp_Lin(gp_Pnt(*point.tolist()), gp_Dir(*(way * self.direction).tolist()))
        intersector.Perform(line, self.skip(point, skip) * self.length, self.length + beyond)
        return True

    def path(self, point: np.ndarray, way: int = 1) -> TopoDS_Edge | None:
        """The whole path of `point` as an edge, forwards or backwards. None if the point doesn't move."""
        return BRepBuilderAPI_MakeEdge(gp_Pnt(*point.tolist()), gp_Pnt(*(point + way * self.vector).tolist())).Edge()

    def path_length(self, point: np.ndarray) -> float:
        return self.length


QUARTER = math.pi / 2


def cast_arc(intersector: IntCurvesFace_ShapeIntersector, circle: Geom_Circle, first: float, last: float) -> None:
    """Intersect the arc of `circle` from `first` to `last` (radians) with the shape loaded in the intersector. Afterwards
    it holds the hits of the first quarter that has any, or none.

    In quarters: OCCT takes 50 ms for a whole circle against a B-spline face, and 0.15 ms for a quarter."""
    curve = GeomAdaptor_Curve(circle)
    cuts = np.linspace(first, last, max(1, math.ceil((last - first) / QUARTER - 1e-9)) + 1)
    for a, b in zip(cuts, cuts[1:]):
        intersector.Perform(curve, float(a), float(b))
        if intersector.NbPnt() > 0:
            return


class Rotation:
    """A turn by `angle` radians (more than 0, at most 2 pi) about the axis through `origin` along `direction`, right
    handed. A point x moves with direction x (x - origin) per radian.

    scale: the body's largest distance from the axis (mm). The field is divided by it, so that it is about 1 at most.
    """

    def __init__(self, origin: np.ndarray, direction: np.ndarray, angle: float, scale: float = 1.0):
        self.origin = np.asarray(origin, float)
        self.direction = np.asarray(direction, float) / np.linalg.norm(direction)
        self.angle = float(angle)
        self.scale = float(scale)
        self.reach = self.scale * self.angle

    @property
    def full(self) -> bool:
        return self.angle >= 2 * math.pi

    @property
    def axis(self) -> gp_Ax1:
        return gp_Ax1(gp_Pnt(*self.origin.tolist()), gp_Dir(*self.direction.tolist()))

    def radius(self, points: np.ndarray) -> np.ndarray:
        """Distance from the axis."""
        return np.linalg.norm(np.cross(self.direction, np.atleast_2d(points) - self.origin), axis=1)

    def field(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return (normals * self.velocity(points)).sum(axis=1)

    def velocity(self, points: np.ndarray) -> np.ndarray:
        return np.cross(self.direction, np.atleast_2d(points) - self.origin) / self.scale

    def sweep(self, shape: TopoDS_Shape) -> BRepPrimAPI_MakeRevol:
        return BRepPrimAPI_MakeRevol(shape, self.axis, self.angle, False)

    def rotations(self, angles) -> np.ndarray:
        """(N, 3, 3)"""
        angles = np.atleast_1d(np.asarray(angles, float))
        x, y, z = self.direction
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        return np.eye(3)[None] + np.sin(angles)[:, None, None] * k + (1 - np.cos(angles))[:, None, None] * (k @ k)

    def carry(self, point: np.ndarray, fractions) -> np.ndarray:
        return self.origin + self.rotations(self.angle * np.asarray(fractions, float)) @ (point - self.origin)

    def skip(self, point: np.ndarray, distance: float) -> float:
        r = self.radius(point)[0]
        return 0.1 if r < ON_AXIS else min(distance / r / self.angle, 0.1)

    def circle(self, point: np.ndarray, way: int = 1) -> Geom_Circle | None:
        """The circle that `point` runs along, with parameter 0 at the point, growing the way it turns (way 1) or the
        other way (-1). None on the axis."""
        rel = point - self.origin
        out = rel - (rel @ self.direction) * self.direction
        r = float(np.linalg.norm(out))
        if r < ON_AXIS:
            return None
        frame = gp_Ax2(gp_Pnt(*(point - out).tolist()), gp_Dir(*(way * self.direction).tolist()), gp_Dir(*(out / r).tolist()))
        return Geom_Circle(frame, r)

    def cast(self, intersector: IntCurvesFace_ShapeIntersector, point: np.ndarray, way: int = 1, skip: float = 0.0, beyond: float = 0.0) -> bool:
        circle = self.circle(point, way)
        if circle is None:
            return False
        cast_arc(intersector, circle, self.skip(point, skip) * self.angle, min(self.angle + beyond / circle.Radius(), 2 * math.pi))
        return True

    def path(self, point: np.ndarray, way: int = 1) -> TopoDS_Edge | None:
        circle = self.circle(point, way)
        return None if circle is None else BRepBuilderAPI_MakeEdge(circle, 0.0, self.angle).Edge()

    def path_length(self, point: np.ndarray) -> float:
        return float(self.radius(point)[0]) * self.angle

    def snapped(self, faces: list[FaceGeometry], special: np.ndarray, vertices: np.ndarray, box: np.ndarray, limit: float) -> "Rotation":
        """The same turn about an axis that runs exactly along or across the body's special directions, and exactly
        through the axes of its round faces, its sphere centres, its flat faces and its corners where it nearly does.
        That moves no point of the body by more than `limit`: half of it for the direction, half for the place.

        A turn of almost 360 degrees becomes a full one, if the gap left is narrower than a fourth of `limit`.
        vertices: (N, 3) the body's corners. box: (8, 3) the corners of a box around the body. The new scale comes from it
        """
        rotation = Rotation(self.origin, self.direction, self.angle, self.scale)
        if limit <= 0:
            rotation.scale = max(float(rotation.radius(box).max()), 1e-9)
            rotation.reach = rotation.scale * rotation.angle
            return rotation
        # the direction: about the point of the axis nearest to the body
        pivot = rotation.origin + ((box.mean(axis=0) - rotation.origin) @ rotation.direction) * rotation.direction
        lever = 2 * max(float(np.linalg.norm(box - pivot, axis=1).max()), 1e-9)  # turning the axis by d moves points by up to lever * d
        if len(special):
            turned = snap(rotation.direction * lever, special, limit / 2)
            rotation.direction = turned / np.linalg.norm(turned)
        rotation.origin = pivot
        # the place: moving the axis by d moves points by up to 2 d
        rotation.origin = rotation.origin + _shift(rotation, faces, vertices, limit / 4)
        rotation.scale = max(float(rotation.radius(box).max()), 1e-9)
        if (2 * math.pi - rotation.angle) * rotation.scale <= limit / 4:
            rotation.angle = 2 * math.pi
        rotation.reach = rotation.scale * rotation.angle
        return rotation


def _shift(rotation: Rotation, faces: list[FaceGeometry], vertices: np.ndarray, limit: float) -> np.ndarray:
    """How to move the axis (across itself) onto the nearest axis of a round face, or into one or two flat faces, or
    through a centre or corner, in that order. No more than `limit`."""
    w, a = rotation.direction, rotation.origin
    across = lambda d: d - (d @ w) * w
    lines, planes, points = [], [], [*vertices]
    for g in faces:
        if g.type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus):
            (origin, _, _, z), _ = g._analytic
            if np.linalg.norm(np.cross(z, w)) < PARALLEL:
                lines.append(across(origin - a))
        elif g.type == GeomAbs_SurfaceOfRevolution:
            axis = g.surface.AxeOfRevolution()
            z = np.array(axis.Direction().Coord())
            if np.linalg.norm(np.cross(z, w)) < PARALLEL:
                lines.append(across(np.array(axis.Location().Coord()) - a))
        elif g.type == GeomAbs_Sphere:
            points.append(g._analytic[0][0])
        elif g.type == GeomAbs_Plane:
            (origin, _, _, n), _ = g._analytic
            if abs(n @ w) < PARALLEL:
                planes.append((n, float(n @ (origin - a))))
    near = [d for d in lines if np.linalg.norm(d) <= limit]
    if near:
        return min(near, key=np.linalg.norm)
    planes = sorted((p for p in planes if abs(p[1]) <= limit), key=lambda p: abs(p[1]))
    if planes:
        n1, s1 = planes[0]
        best = s1 * n1
        for n2, s2 in planes[1:]:
            gram = np.array([[n1 @ n1, n1 @ n2], [n2 @ n1, n2 @ n2]])
            if abs(np.linalg.det(gram)) < 1e-6:
                continue
            c = np.linalg.solve(gram, [s1, s2])
            both = c[0] * n1 + c[1] * n2  # in both planes
            if np.linalg.norm(both) <= limit:
                best = both
                break
        return best
    near = [across(p - a) for p in points]
    near = [d for d in near if np.linalg.norm(d) <= limit]
    return min(near, key=np.linalg.norm) if near else np.zeros(3)


Move = Translation | Rotation
