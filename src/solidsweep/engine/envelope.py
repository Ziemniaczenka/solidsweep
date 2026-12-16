"""Surfaces that a body leaves behind on a curved path: strips behind its edges, and envelopes of its round faces.

A point x of a face is on the envelope at the moment at which it changes from front to back, or from back to front:
x + d(w) with n(x) . v(w) = 0. Each class here gives the envelope of one face within one slab, as a surface with its own
parameter plane ("coords"), and translates between this plane, the body and the surface.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from OCP.Geom import (
    Geom_Circle,
    Geom_ConicalSurface,
    Geom_Curve,
    Geom_CylindricalSurface,
    Geom_Line,
    Geom_Plane,
    Geom_Surface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
)
from OCP.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineCurve,
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Line,
    GeomAbs_OffsetSurface,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Vec
from scipy.interpolate import BSpline
from scipy.optimize import brentq

from ..geom.fit import Fitted, fit_by_length, interpolate_with_joints, sign_changes, surface_from_poles, to_curve
from ..geom.tracer import circle_through
from ..geom.weld import interpolate_along
from .facing import MovingFace
from .result import SweepError
from .route import Slab

FIT = 1e-7  # mm
NOISE = 1e-9  # 1 / mm: along the top of a ring, face and path both bend by 0. What is left is rounding
_pnt = lambda p: gp_Pnt(*np.asarray(p, float).tolist())
_dir = lambda d: gp_Dir(*np.asarray(d, float).tolist())
_vec = lambda d: gp_Vec(*np.asarray(d, float).tolist())
_xyz = lambda p: np.array([p.X(), p.Y(), p.Z()])


# --- when does a line of normals change sides?
@dataclass
class Flip:
    """From a to b, parameters of a line on the body, points change sides during the slab, at w = when(parameter)."""

    a: float
    b: float
    when: Callable[[np.ndarray], np.ndarray]
    kinks: np.ndarray
    folds: tuple[bool, bool] = (False, False)  # does the envelope fold at a, and at b?


def turning_point(psi: np.ndarray, slab: Slab) -> np.ndarray:
    """The direction of travel, close to those of the slab, for which a normal at psi is sideways."""
    middle = (slab.phi0 + slab.phi1) / 2
    return middle + (psi - middle) % np.pi - np.pi / 2


def flips(psi: Callable[[np.ndarray], np.ndarray], first: float, last: float, slab: Slab) -> list[Flip]:
    """Where, and when, the points of a line change sides. psi isn't constant along it."""
    low, high = sorted((slab.phi0, slab.phi1))
    turn = lambda t: turning_point(psi(t), slab)
    inside = lambda t: (turn(t) > low) & (turn(t) < high)
    t = first + (last - first) * np.unique(np.concatenate([np.linspace(0, 1, 193), [1e-6, 1e-4, 1 - 1e-4, 1 - 1e-6]]))
    states, result = inside(t), []
    marks = []
    for k in np.flatnonzero(states[:-1] != states[1:]):
        a, b = t[k], t[k + 1]
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if inside(np.array([m]))[0] == states[k] else (a, m)
        marks.append(a if states[k] else b)
    if states[0]:
        marks.insert(0, first)
    if states[-1]:
        marks.append(last)
    when = lambda x: slab.when(np.clip(turn(x), low, high))
    for a, b in zip(marks[::2], marks[1::2]):
        if b - a > 1e-12 * (last - first):
            result.append(Flip(a, b, when, _kinks(turn, a, b, slab.angle(slab.knots()))))
    return result


def _kinks(turn, a: float, b: float, angles: np.ndarray) -> np.ndarray:
    """Where points change sides just when the path is less smooth."""
    if not len(angles):
        return np.empty(0)
    t = np.linspace(a, b, 129)
    f, found = turn(t), []
    for angle in angles:
        for k in np.flatnonzero((f[:-1] < angle) != (f[1:] < angle)):
            found.append(brentq(lambda x: turn(np.array([x]))[0] - angle, t[k], t[k + 1], xtol=1e-14 * (b - a)))
    return np.array(sorted(found))


def bends_less(face: MovingFace, uv: np.ndarray, w: np.ndarray, slab: Slab) -> np.ndarray:
    """Curvature of the face minus curvature of the path, both towards the inside and along the path.

    Below 0 the envelope is on the inner side of what the body covers later or has covered before. Where it is 0, the envelope
    folds back.
    """
    _, d1, d2 = slab.piece(w, 2)
    speed = np.linalg.norm(d1, axis=1, keepdims=True)
    along = d1 / speed
    bend = (d2 - (d2 * along).sum(axis=1, keepdims=True) * along) / speed**2
    return face.curvature(uv, along) - (face.geometry.evaluate(uv)[1] * bend).sum(axis=1)


def curve_of(points: np.ndarray, spline: BSpline) -> tuple[Geom_Curve, Callable[[np.ndarray], np.ndarray]]:
    """An OCCT curve through a line of points -> (curve, its parameter at a length). Lines and circles are exact."""
    size = np.linalg.norm(points - points[0], axis=1).max()
    chord = points[-1] - points[0]
    length = np.linalg.norm(chord)
    if length > 0.5 * size:
        along = chord / length
        away = points - points[0]
        if np.linalg.norm(away - (away @ along)[:, None] * along, axis=1).max() < 1e-9 * max(size, 1):
            return Geom_Line(_pnt(points[0]), _dir(along)), lambda s: s
    circle = circle_through(points) if len(points) > 4 else None
    if circle is not None and circle[4] < 1e-8 * max(circle[3], 1):
        center, x, z, radius, _ = circle
        angle = np.unwrap(np.arctan2((points - center) @ np.cross(z, x), (points - center) @ x))
        if angle[-1] < 0:
            z, angle = -z, -angle
        if abs(angle[-1]) < 2 * np.pi - 1e-6 and (np.diff(angle) > 0).all():
            return Geom_Circle(gp_Ax2(_pnt(center), _dir(z), _dir(x)), float(radius)), lambda s: s * angle[-1] / spline.t[-1]
    return to_curve(BSpline(spline.t, spline.c[:, :3], spline.k)), lambda s: s


# --- strips behind edges
def strip(curve: Geom_Curve, first: float, last: float, slab: Slab) -> tuple[Geom_Surface, Callable | None]:
    """The surface curve(t) + d(w) -> (surface, (t, w) -> (u, v)). None instead of the latter: a plane."""
    t, w = np.linspace(first, last, 17), np.linspace(slab.first, slab.last, 17)
    points = np.array([_xyz(p) for p in map(curve.Value, t.tolist())])
    shifts = slab.shift(w)
    grid = (points[:, None] + shifts[None]).reshape(-1, 3)
    center = grid.mean(axis=0)
    _, size, axes = np.linalg.svd(grid - center, full_matrices=False)
    if size[2] < 1e-9 * max(size[0], 1):
        normal = axes[2]
        for exact in (slab.route.normal, *np.eye(3)):
            if np.linalg.norm(np.cross(normal, exact)) < 1e-7:
                normal = exact
        return Geom_Plane(_pnt(grid[0]), _dir(normal)), None
    adaptor = GeomAdaptor_Curve(curve, first, last)
    if adaptor.GetType() == GeomAbs_Line:  # the path, extruded
        direction = _xyz(adaptor.Line().Direction())
        start = points[0] - slab.route.origin
        base = Geom_Curve.Translated(slab.piece.geom, _vec(start))
        height = lambda t_: np.asarray(t_) - first
        if slab.piece.kind == "circle" and np.linalg.norm(np.cross(direction, slab.route.normal)) < 1e-10:
            circle = GeomAdaptor_Curve(base).Circle()
            up = float(np.sign(direction @ _xyz(circle.Axis().Direction())))
            surface = Geom_CylindricalSurface(gp_Ax3(circle.Position()), circle.Radius())
            return surface, lambda c: np.stack([c[:, 1], up * height(c[:, 0])], axis=1)
        return Geom_SurfaceOfLinearExtrusion(base, _dir(direction)), lambda c: np.stack([c[:, 1], height(c[:, 0])], axis=1)
    if slab.piece.kind == "line":  # the edge, extruded
        along = slab.direction(np.array([slab.first]))[0]
        before = slab.shift(np.array([slab.first]))[0]
        base = Geom_Curve.Translated(curve, _vec(before))
        if adaptor.GetType() == GeomAbs_Circle:
            circle = GeomAdaptor_Curve(base).Circle()
            axis = _xyz(circle.Axis().Direction())
            if np.linalg.norm(np.cross(along, axis)) < 1e-10:
                up = float(np.sign(along @ axis))
                to_uv = lambda c: np.stack([c[:, 0], up * (c[:, 1] - slab.first)], axis=1)
                return Geom_CylindricalSurface(gp_Ax3(circle.Position()), circle.Radius()), to_uv
        return Geom_SurfaceOfLinearExtrusion(base, _dir(along)), lambda c: np.stack([c[:, 0], c[:, 1] - slab.first], axis=1)

    def value(a, b):
        return np.array([_xyz(p) for p in map(curve.Value, a.tolist())]) + slab.shift(b)

    return _sum_surface(curve, first, last, slab, value), lambda c: c


def _sum_surface(curve: Geom_Curve, first: float, last: float, slab: Slab, value) -> Geom_Surface:
    """The sum of two curves as one spline surface: fitted one by one, because their shapes don't mix."""
    point = lambda t: np.array([_xyz(p) for p in map(curve.Value, t.tolist())])
    kinks = np.empty(0)
    adaptor = GeomAdaptor_Curve(curve, first, last)
    if adaptor.GetType() == GeomAbs_BSplineCurve:
        b = adaptor.BSpline()
        kinks = np.array([b.Knot(i) for i in range(1, b.NbKnots() + 1) if first < b.Knot(i) < last])
    along = _fit_parameter(point, first, last, kinks, FIT)
    moved = _fit_parameter(slab.shift, slab.first, slab.last, slab.knots(), FIT)
    return surface_from_poles(along.c[:, None] + moved.c[None], along, moved)


def _fit_parameter(function, a: float, b: float, kinks: np.ndarray, tolerance: float, limit: int = 700) -> BSpline:
    """Spline through function(t) -> (N, D), with the same parameter. Dense only where it has to be."""
    t = np.unique(np.concatenate([np.linspace(x, y, 9) for x, y in zip([a, *kinks], [*kinks, b])]))
    while True:
        spline = interpolate_with_joints(t, function(t), np.flatnonzero(np.isin(t, kinks)))
        step = np.diff(t)
        between = (t[:-1, None] + step[:, None] * [0.3, 0.7]).ravel()
        errors = np.linalg.norm(spline(between) - function(between), axis=1).reshape(-1, 2).max(axis=1)
        if errors.max() <= tolerance or len(t) > limit:
            return spline
        bad = errors > tolerance
        t = np.sort(np.concatenate([t, (t[:-1] + step / 2)[bad]]))


# --- envelopes
class Ruled:
    """Cylinders, cones and extruded faces: at each moment the silhouette is a straight line.

    coords: for cones (length along the envelope, v of the face), for the others (length, height along the axis).
    """

    turns_round = False  # is the second coordinate an angle that can go round and round?

    def __init__(self, face: MovingFace, slab: Slab, flip: Flip):
        self.face, self.slab, self.flip, g = face, slab, flip, face.geometry
        self._cone = g.type == GeomAbs_Cone
        v = g.low[1] + g.size[1] / 2
        self._v0, self._v1 = g.low[1], g.low[1] + g.size[1]
        a = face.axis

        def line(u):
            w = flip.when(u)
            uv = np.stack([u, np.full(len(u), v)], axis=1)
            points = g.evaluate(uv)[0] + slab.shift(w)
            if self._cone:
                low, high = (g.evaluate(np.stack([u, np.full(len(u), x)], axis=1))[0] for x in (self._v0, self._v1))
                return np.hstack([points, (high - low) / g.size[1], np.stack([u, w], axis=1)])
            return np.hstack([points - (points @ a)[:, None] * a, np.stack([u, w], axis=1)])

        start = np.unique(np.concatenate([np.linspace(flip.a, flip.b, 17), flip.kinks]))
        self.fit: Fitted | None = fit_by_length(line, start, flip.kinks, FIT)
        if self.fit is None:
            return
        self._table = np.linspace(0, self.fit.length, 4001)
        self._uw = self.fit.spline(self._table)[:, -2:]
        self._scale = np.maximum(np.ptp(self._uw, axis=0), 1e-12)

    def coords(self, uv: np.ndarray, w: np.ndarray) -> np.ndarray:
        s = interpolate_along(self._uw / self._scale, self._table[:, None], np.stack([uv[:, 0], w], axis=1) / self._scale)[:, 0]
        return np.stack([s, uv[:, 1] if self._cone else (self.face.geometry.evaluate(uv)[0] + self.slab.shift(w)) @ self.face.axis], axis=1)

    def fold_lines(self) -> list[tuple[int, float]]:
        """(0 or 1, value): lines in the parameter plane where this coordinate has a value and the envelope folds."""
        return [(0, end) for end, folds in zip((0.0, self.fit.length), self.flip.folds) if folds]

    def places(self, coords: np.ndarray) -> list[np.ndarray]:
        return [coords]

    def is_first(self, coords: np.ndarray) -> bool:
        return True

    def on_body(self, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = self.fit.spline(np.clip(coords[:, 0], 0, self.fit.length))
        u, w = at[:, -2], at[:, -1]
        if self._cone:
            return np.stack([u, coords[:, 1]], axis=1), w
        zero = np.stack([u, np.full(len(u), self._v0)], axis=1)
        height = (self.face.geometry.evaluate(zero)[0] + self.slab.shift(w)) @ self.face.axis
        return np.stack([u, self._v0 + coords[:, 1] - height], axis=1), w

    def surface(self, coords: np.ndarray) -> tuple[Geom_Surface, Callable]:
        spline, s = self.fit.spline, self.fit.s
        if self._cone:
            middle = (self._v0 + self._v1) / 2
            poles = [spline.c[:, :3] + (v - middle) * spline.c[:, 3:6] for v in (self._v0, self._v1)]
            across = BSpline(np.repeat([self._v0, self._v1], 2), np.eye(2), 1)
            along = BSpline(spline.t, spline.c[:, :3], spline.k)
            return surface_from_poles(np.stack(poles, axis=1), along, across), lambda c: c
        curve, parameter = curve_of(spline(s)[:, :3], spline)
        if isinstance(curve, Geom_Circle) and abs(abs(_xyz(curve.Axis().Direction()) @ self.face.axis) - 1) < 1e-9:
            up = float(np.sign(_xyz(curve.Axis().Direction()) @ self.face.axis))
            return Geom_CylindricalSurface(gp_Ax3(curve.Position()), curve.Radius()), lambda c: np.stack([parameter(c[:, 0]), up * c[:, 1]], axis=1)
        if isinstance(curve, Geom_Line):
            return Geom_Plane(curve.Value(0.0), _dir(np.cross(_xyz(curve.Lin().Direction()), self.face.axis))), None
        return Geom_SurfaceOfLinearExtrusion(curve, _dir(self.face.axis)), lambda c: np.stack([parameter(c[:, 0]), c[:, 1]], axis=1)


class Round:
    """Surfaces of revolution around the normal of the path's plane, and all spheres.

    At each moment the silhouette is the profile, turned to the left (side = 1) or right (-1) of the direction of travel. The
    silhouette of a sphere is a whole circle, so it has one side only.
    coords: (w, v of the face). For spheres (w, angle over the path's plane, from the left).
    """

    def __init__(self, face: MovingFace, slab: Slab, side: float):
        self.face, self.slab, self.side = face, slab, side
        g = face.geometry
        self._normal = slab.route.normal
        self._sphere = self.turns_round = g.type == GeomAbs_Sphere
        if self._sphere:
            self._radius = g._analytic[1][0]

    def _left(self, w: np.ndarray) -> np.ndarray:
        return np.cross(self._normal, self.slab.direction(w))

    def _profile(self, q: np.ndarray) -> np.ndarray:
        """(distance from the axis, height) at q."""
        if self._sphere:
            return self._radius * np.stack([np.cos(q), np.sin(q)], axis=1)
        g = self.face.geometry
        points = g.evaluate(np.stack([np.full(len(q), g.low[0] + g.size[0] / 2), q], axis=1))[0] - self.face.origin
        height = points @ self._normal
        away = points - height[:, None] * self._normal
        middle = away[abs(away).sum(axis=1).argmax()]
        return np.stack([away @ (middle / np.linalg.norm(middle)), height], axis=1)

    def coords(self, uv: np.ndarray, w: np.ndarray) -> np.ndarray:
        if not self._sphere:
            return np.stack([w, uv[:, 1]], axis=1)
        out = (self.face.geometry.evaluate(uv)[0] - self.face.origin) / self._radius
        return np.stack([w, np.unwrap(np.arctan2(out @ self._normal, (out * self._left(w)).sum(axis=1)))], axis=1)

    def fold_lines(self) -> list[tuple[int, float]]:
        """(0 or 1, value): lines in the parameter plane where this coordinate has a value and the envelope folds.

        On an arc, that is where the profile meets the axis of the arc. So in space the line is only a point.
        """
        piece = self.slab.piece
        if piece.kind != "circle" or (piece.spin * self.side < 0 and not self._sphere):
            return []
        if self._sphere:
            if self._radius <= piece.radius:
                return []
            q = float(np.arccos(piece.radius * piece.spin / self._radius))
            return [(1, q), (1, -q)]
        low = self.face.geometry.low[1]
        return [(1, q) for q in sign_changes(lambda q: self._profile(q)[:, 0] - piece.radius, low, low + self.face.geometry.size[1])]

    def places(self, coords: np.ndarray) -> list[np.ndarray]:
        """All places of a line in the parameter plane. The silhouette of a sphere goes round and round."""
        if not self._sphere:
            return [coords]
        back = 2 * np.pi * np.round(coords[0, 1] / (2 * np.pi))
        return [coords + [0, turn - back] for turn in (-2 * np.pi, 0, 2 * np.pi)]

    def is_first(self, coords: np.ndarray) -> bool:
        """Of the same area at several places, is this the one to take?"""
        return not self._sphere or 0 <= coords[1] + 2.9 < 2 * np.pi

    def on_body(self, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, q = coords.T
        g, left = self.face.geometry, self._left(w)
        if self._sphere:
            out = np.cos(q)[:, None] * left + np.sin(q)[:, None] * self._normal
            (_, x, y, z), _ = g._analytic
            uv = np.stack([np.arctan2(out @ y, out @ x), np.arcsin(np.clip(out @ z, -1, 1))], axis=1)
        else:
            (_, x, y, _) = g._analytic[0] if g._analytic else self._axes()
            out = self.side * left
            uv = np.stack([np.arctan2(out @ y, out @ x), q], axis=1)
        middle = g.low[0] + g.size[0] / 2
        uv[:, 0] = middle + (uv[:, 0] - middle + np.pi) % (2 * np.pi) - np.pi
        return uv, w

    def _axes(self):
        g = self.face.geometry
        point = g.evaluate(np.array([[0.0, g.low[1] + g.size[1] / 2]]))[0][0] - self.face.origin
        x = point - (point @ self.face.axis) * self.face.axis
        x /= np.linalg.norm(x)
        return None, x, np.cross(self.face.axis, x), self.face.axis

    def surface(self, coords: np.ndarray) -> tuple[Geom_Surface, Callable]:
        slab, normal = self.slab, self._normal
        low, high = coords[:, 1].min(), coords[:, 1].max()
        if self.slab.piece.kind == "circle":
            return self._around(low, high)
        way = lambda w: np.hstack([slab.shift(w), self._left(w)])
        along = _fit_parameter(way, slab.first, slab.last, slab.knots(), FIT / 4)
        if self.face.geometry.type == GeomAbs_Cone:
            across = BSpline(np.repeat([low, high], 2), self._profile(np.array([low, high])), 1)
        else:
            across = _fit_parameter(self._profile, low, high, np.empty(0), FIT / 4)
        poles = self.face.origin + along.c[:, None, :3] + self.side * across.c[None, :, :1] * along.c[:, None, 3:] + across.c[None, :, 1:] * normal
        return surface_from_poles(poles, along, across), lambda c: c

    def _around(self, low: float, high: float) -> tuple[Geom_Surface, Callable]:
        """On an arc: the profile turned around the axis of the arc, at another distance."""
        piece, g = self.slab.piece, self.face.geometry
        spin, side = piece.spin, self.side
        up = spin * self._normal  # so that the angle around the axis is w
        center = self.face.origin + piece.center - self.slab.route.origin
        x = piece(np.array([0.0]))[0][0] - piece.center
        axes = lambda height, turned=False: gp_Ax3(_pnt(center + height * self._normal), _dir(up), _dir(-x if turned else x))
        if g.type in (GeomAbs_Sphere, GeomAbs_Torus):
            if self._sphere:
                major, minor, bent = piece.radius, self._radius, -spin
                angle = lambda q: q  # radial: major + bent * minor * cos(q), height: minor * sin(q)
                lift = 0.0
            else:
                major, minor = g._analytic[1]
                major, bent = piece.radius - spin * side * major, -spin * side
                if abs(major) < 1e-9:
                    raise SweepError("the envelope of a torus on an arc of the same radius isn't possible yet")
                same = float(np.sign(self.face.axis @ self._normal))
                angle = lambda q: same * q
                lift = 0.0
            turned = major < 0
            if turned:  # the profile is on the other side of the axis
                major, bent = -major, -bent
            # bent * cos(q) = cos(V), sin(q) = spin * sin(V)
            flat = lambda q: spin * angle(q) if bent > 0 else spin * (np.pi - angle(q))
            middle = float(flat(np.array([(low + high) / 2]))[0])
            whole = -2 * np.pi * np.floor(middle / (2 * np.pi))
            surface = Geom_ToroidalSurface(axes(lift, turned), float(major), float(minor))
            return surface, lambda c: np.stack([c[:, 0], flat(c[:, 1]) + whole], axis=1)
        if g.type == GeomAbs_Cone:
            radii, heights = self._profile(np.array([low, high])).T
            radii, rises = piece.radius - spin * side * radii, spin * heights
            k = int(abs(radii).argmax())  # the profile can cross the axis of the arc: start at the larger end
            turned = radii[k] < 0
            angle = np.arctan((radii[1] - radii[0]) / (rises[1] - rises[0]) * (-1 if turned else 1))
            surface = Geom_ConicalSurface(axes(heights[k], turned), float(angle), float(abs(radii[k])))
            rise = lambda q: rises[0] + (q - low) / (high - low) * (rises[1] - rises[0])
            return surface, lambda c: np.stack([c[:, 0], (rise(c[:, 1]) - rises[k]) / np.cos(angle)], axis=1)
        profile = _fit_parameter(self._profile, low, high, np.empty(0), FIT / 4)
        line = profile.c[:, :1] * (-spin * side) + piece.radius
        poles = center + line * x / piece.radius + profile.c[:, 1:] * self._normal
        curve = to_curve(BSpline(profile.t, poles, profile.k))
        return Geom_SurfaceOfRevolution(curve, gp_Ax1(_pnt(center), _dir(up))), lambda c: c


def _without_folds(face: MovingFace, slab: Slab, flip: Flip) -> list[Flip]:
    """Cylinders and extruded faces bend the same along each line. So the envelope folds along a line, too."""
    v = face.geometry.low[1] + face.geometry.size[1] / 2
    folds = sign_changes(lambda u: bends_less(face, np.stack([u, np.full(len(u), v)], axis=1), flip.when(u), slab), flip.a, flip.b, noise=NOISE)
    marks = [flip.a, *folds, flip.b]
    last = len(marks) - 2
    return [
        Flip(a, b, flip.when, flip.kinks[(flip.kinks > a) & (flip.kinks < b)], (k > 0, k < last)) for k, (a, b) in enumerate(zip(marks, marks[1:]))
    ]


def envelopes(face: MovingFace, slab: Slab, psi: Callable) -> list:
    """All envelopes of one face within a slab that turns."""
    g = face.geometry
    if face.kind == "ruled":
        v = g.low[1] + g.size[1] / 2
        found = flips(lambda u: psi(g.evaluate(np.stack([u, np.full(len(u), v)], axis=1))[1]), g.low[0], g.low[0] + g.size[0], slab)
        if g.type != GeomAbs_Cone:
            found = [part for f in found for part in _without_folds(face, slab, f)]
        sheets = [Ruled(face, slab, f) for f in found]
        return [s for s in sheets if s.fit is not None]
    if face.kind == "round":
        return [Round(face, slab, side) for side in ((1.0,) if g.type == GeomAbs_Sphere else (1.0, -1.0))]
    raise SweepError(_not_possible(face))


_KINDS = {
    GeomAbs_Torus: "a torus",
    GeomAbs_SurfaceOfRevolution: "a surface of revolution",
    GeomAbs_BSplineSurface: "a freeform face (B-spline)",
    GeomAbs_BezierSurface: "a freeform face (Bezier)",
    GeomAbs_SurfaceOfExtrusion: "an extruded face",
    GeomAbs_OffsetSurface: "an offset face",
}


def _not_possible(face: MovingFace) -> str:
    """Which face, and what does work instead."""
    g = face.geometry
    x, y, z = g.evaluate((g.low + g.size / 2)[None])[0][0]
    what = f"{_KINDS.get(g.type, 'a freeform face')} near ({x:.4g}, {y:.4g}, {z:.4g}) can't be swept along a curved path yet"
    if g.type in (GeomAbs_Torus, GeomAbs_SurfaceOfRevolution):
        what += (
            ", because its axis isn't perpendicular to the plane of the path. Fillets around holes and rounded corners "
            "are tori: they work when the hole or corner is perpendicular to that plane"
        )
    return what + ". Straight moves work with any face"
