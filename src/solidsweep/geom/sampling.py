"""Points and outward normals on trimmed faces."""

from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d
from OCP.IntTools import IntTools_FClass2d
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_IN, TopAbs_REVERSED
from OCP.TopoDS import TopoDS, TopoDS_Face

from .topo import explore

_xyz = lambda p: (p.X(), p.Y(), p.Z())


class FaceGeometry:
    """The surface of a face, evaluated for many (u, v) at once. Normals point out of the body."""

    def __init__(self, face: TopoDS_Face):
        self.face = face
        self.surface = BRepAdaptor_Surface(face)
        self.type = self.surface.GetType()
        self.flip = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        self.low, self.size = np.array([u0, v0]), np.array([u1 - u0, v1 - v0])
        self._trim = IntTools_FClass2d(face, 1e-9)
        self._analytic = self._elementary()
        self.is_plane = self.type == GeomAbs_Plane

    def grid_size(self) -> tuple[int, int]:
        """Cells per direction that show every wave of the surface."""
        if self.type == GeomAbs_BSplineSurface:
            s = self.surface
            return tuple(int(np.clip(6 * n, 20, 240)) for n in (s.NbUKnots() - 1, s.NbVKnots() - 1))
        if self._analytic:
            periodic = (True, self.type in (GeomAbs_Sphere, GeomAbs_Torus))
            return tuple(int(np.clip(np.ceil(self.size[i] / np.radians(10)), 12, 36)) if periodic[i] else 12 for i in (0, 1))
        return 36, 36

    # --- evaluation
    def _elementary(self):
        """(axes, radii) of a plane, cylinder, cone, sphere or torus."""
        s, t = self.surface, self.type
        if t == GeomAbs_Plane:
            shape, radii = s.Plane(), ()
        elif t == GeomAbs_Cylinder:
            shape, radii = s.Cylinder(), (s.Cylinder().Radius(),)
        elif t == GeomAbs_Cone:
            shape, radii = s.Cone(), (s.Cone().RefRadius(), s.Cone().SemiAngle())
        elif t == GeomAbs_Sphere:
            shape, radii = s.Sphere(), (s.Sphere().Radius(),)
        elif t == GeomAbs_Torus:
            shape, radii = s.Torus(), (s.Torus().MajorRadius(), s.Torus().MinorRadius())
        else:
            return None
        axes = shape.Position()
        return np.array([_xyz(axes.Location()), _xyz(axes.XDirection()), _xyz(axes.YDirection()), _xyz(axes.Direction())]), radii

    def axes(self) -> np.ndarray:
        """X, Y and Z axis of a plane, cylinder, cone, sphere or torus as rows. Nothing for other surfaces."""
        return self._analytic[0][1:] if self._analytic else np.empty((0, 3))

    def _evaluate_elementary(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        (origin, x, y, z), radii = self._analytic
        u, v = u[:, None], v[:, None]
        if self.type == GeomAbs_Plane:
            return origin + u * x + v * y, np.broadcast_to(np.cross(x, y), (len(u), 3))
        out, around = np.cos(u) * x + np.sin(u) * y, -np.sin(u) * x + np.cos(u) * y
        if self.type == GeomAbs_Cylinder:
            radius, height, dv = radii[0] + 0 * v, v, np.broadcast_to(z, out.shape)
        elif self.type == GeomAbs_Cone:
            radius, height = radii[0] + v * np.sin(radii[1]), v * np.cos(radii[1])
            dv = np.sin(radii[1]) * out + np.cos(radii[1]) * z
        else:
            big, small = (0.0, radii[0]) if self.type == GeomAbs_Sphere else radii
            radius, height, dv = big + small * np.cos(v), small * np.sin(v), -np.sin(v) * out + np.cos(v) * z
        # `around` instead of the derivative: no trouble where the radius is 0. Only its sign counts, and that is
        # the same on the whole face
        return origin + radius * out + height * z, np.cross(around, dv) * (np.sign(radius[np.argmax(abs(radius))]) if len(radius) else 1)

    def evaluate(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points and outward unit normals at (N, 2) parameters -> (N, 3), (N, 3)."""
        uv = np.asarray(uv, float)
        if self._analytic:
            points, normals = self._evaluate_elementary(uv[:, 0], uv[:, 1])
            return points, self.flip * normals
        points, normals = np.empty((len(uv), 3)), np.empty((len(uv), 3))
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        for i, (u, v) in enumerate(uv.tolist()):
            self.surface.D1(u, v, p, du, dv)
            points[i] = _xyz(p)
            a, b = _xyz(du), _xyz(dv)
            normals[i] = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
        length = np.linalg.norm(normals, axis=1)
        flat = length < 1e-9 * max(length.max(initial=0), 1e-30)
        if flat.any():  # a collapsed edge: take the normal a little inside the face
            inner = uv[flat] + 1e-5 * (self.low + self.size / 2 - uv[flat])
            for i, (u, v) in zip(np.flatnonzero(flat), inner.tolist()):
                self.surface.D1(u, v, p, du, dv)
                normals[i] = np.cross(_xyz(du), _xyz(dv))
                length[i] = np.linalg.norm(normals[i])
        return points, self.flip * normals / np.maximum(length, 1e-300)[:, None]

    # --- normalised parameters: the face's (u, v) box becomes the unit square
    def to_uv(self, ab: np.ndarray) -> np.ndarray:
        return self.low + np.asarray(ab) * self.size

    def to_ab(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv) - self.low) / self.size

    def state(self, uv: np.ndarray) -> list:
        """TopAbs_IN, TopAbs_ON or TopAbs_OUT of the trimmed face, per point."""
        return [self._trim.Perform(gp_Pnt2d(float(u), float(v))) for u, v in uv]

    def inside(self, uv: np.ndarray) -> np.ndarray:
        return np.array([s == TopAbs_IN for s in self.state(uv)], bool)


@dataclass
class FaceSamples:
    """A grid of samples on one face."""

    face: TopoDS_Face
    uv: np.ndarray  # (M, K, 2)
    inside: np.ndarray  # (M, K), False where the face is trimmed away
    points: np.ndarray  # (M, K, 3), body coordinates
    normals: np.ndarray  # (M, K, 3), outward unit normals


class FaceSampler:
    """Samples a face on an M x K grid of cell centers."""

    def __init__(self, face: TopoDS_Face, shape: tuple[int, int] | None = None):
        self.geometry = FaceGeometry(face)
        self.shape = shape or self.geometry.grid_size()

    def sample(self) -> FaceSamples:
        m, k = self.shape
        a, b = np.meshgrid((np.arange(m) + 0.5) / m, (np.arange(k) + 0.5) / k, indexing="ij")
        uv = self.geometry.to_uv(np.stack([a, b], axis=-1))
        flat = uv.reshape(-1, 2)
        points, normals = self.geometry.evaluate(flat)
        inside = self.geometry.inside(flat).reshape(m, k)
        return FaceSamples(self.geometry.face, uv, inside, points.reshape(m, k, 3), normals.reshape(m, k, 3))


def interior_points(geometry: FaceGeometry, want: int = 12) -> np.ndarray:
    """At least one (u, v) well inside the face, if it can be found. Finer grids only for faces that are hard to hit."""
    found = np.empty((0, 2))
    if abs(np.concatenate([geometry.low, geometry.size])).max() > 1e7:  # broken, and OCCT would count angles down to 0 for hours
        return found
    for n in (5, 11, 23, 47, 95):
        a, b = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
        uv = geometry.to_uv(np.stack([a, b], axis=-1).reshape(-1, 2))
        found = uv[geometry.inside(uv)]
        if len(found) >= want:
            break
    return found[:: max(1, len(found) // 40)]


def points_in_sliver(geometry: FaceGeometry) -> np.ndarray:
    """(u, v) inside a face that is too thin for interior_points(): a few steps inwards from its borders."""
    forward, found = TopoDS.Face(geometry.face.Oriented(TopAbs_FORWARD)), []
    for e in explore(forward, TopAbs_EDGE):
        curve = BRepAdaptor_Curve2d(TopoDS.Edge(e), forward)
        a, b = curve.FirstParameter(), curve.LastParameter()
        for share in (0.5, 0.31, 0.73):
            p, d = gp_Pnt2d(), gp_Vec2d()
            curve.D1(a + share * (b - a), p, d)
            at, across = geometry.to_ab(np.array([p.X(), p.Y()])), np.array([-d.Y(), d.X()]) / geometry.size[::-1]
            across /= max(np.linalg.norm(across), 1e-300)
            steps = np.geomspace(1e-7, 0.2, 30)
            inner = geometry.to_uv(np.vstack([at + steps[:, None] * across, at - steps[:, None] * across]))
            inside = np.flatnonzero(geometry.inside(inner))
            if len(inside):
                found.append(inner[inside[len(inside) // 2]])
    return np.array(found).reshape(-1, 2)
