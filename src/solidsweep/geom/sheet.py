"""A surface that new faces are built on: values for many (u, v) at once, nearest points, and curves on it."""

from collections.abc import Callable

import numpy as np
from OCP.ElSLib import ElSLib
from OCP.Geom import Geom_Curve, Geom_Surface
from OCP.Geom2d import Geom2d_Curve, Geom2d_Line
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.GeomAdaptor import GeomAdaptor_Surface
from OCP.gp import gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec

from .fit import interpolate, to_curve

_ELEMENTARY = {
    GeomAbs_Plane: (GeomAdaptor_Surface.Plane, (False, False)),
    GeomAbs_Cylinder: (GeomAdaptor_Surface.Cylinder, (True, False)),
    GeomAbs_Cone: (GeomAdaptor_Surface.Cone, (True, False)),
    GeomAbs_Sphere: (GeomAdaptor_Surface.Sphere, (True, False)),
    GeomAbs_Torus: (GeomAdaptor_Surface.Torus, (True, True)),
}  # how to get the shape, and which of u and v are angles that go round
_xyz = lambda p: (p.X(), p.Y(), p.Z())


class Sheet:
    def __init__(self, geom: Geom_Surface):
        self.geom, self._adaptor = geom, GeomAdaptor_Surface(geom)
        self.type = self._adaptor.GetType()
        self.is_plane = self.type == GeomAbs_Plane
        self._shape, self._periodic = None, (False, False)
        if self.type in _ELEMENTARY:
            get, self._periodic = _ELEMENTARY[self.type]
            self._shape = get(self._adaptor)
        self._low = np.array([self._adaptor.FirstUParameter(), self._adaptor.FirstVParameter()])
        self._high = np.array([self._adaptor.LastUParameter(), self._adaptor.LastVParameter()])
        self._closed = self._adaptor.IsUPeriodic(), self._adaptor.IsVPeriodic()

    def points(self, uv: np.ndarray) -> np.ndarray:
        return np.array([_xyz(self._adaptor.Value(u, v)) for u, v in np.asarray(uv, float).tolist()]).reshape(-1, 3)

    def normals(self, uv: np.ndarray) -> np.ndarray:
        """Unit normals, along du x dv."""
        p, du, dv, result = gp_Pnt(), gp_Vec(), gp_Vec(), []
        for u, v in np.asarray(uv, float).tolist():
            self._adaptor.D1(u, v, p, du, dv)
            result.append(np.cross(_xyz(du), _xyz(dv)))
        result = np.array(result).reshape(-1, 3)
        return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-300)

    def nearest(self, points: np.ndarray, near: np.ndarray) -> np.ndarray:
        """(u, v) of the surface points closest to `points`, starting from the guesses `near`."""
        near = np.asarray(near, float)
        if self._shape is not None:
            uv = np.array([ElSLib.Parameters_s(self._shape, gp_Pnt(*p)) for p in points.tolist()]).reshape(-1, 2)
            if self._periodic[0]:  # on the axis every angle is right
                axis = self._shape.Position()
                off = np.cross(points - _xyz(axis.Location()), _xyz(axis.Direction()))
                uv[:, 0] = np.where(np.linalg.norm(off, axis=1) < 1e-7, near[:, 0], uv[:, 0])
            for i in (0, 1):
                if self._periodic[i]:
                    uv[:, i] += 2 * np.pi * np.round((near[:, i] - uv[:, i]) / (2 * np.pi))
            return uv
        result = np.empty_like(near)
        for k, (target, (u, v)) in enumerate(zip(points, near.tolist())):
            result[k] = self._nearest(target, u, v)
        return result

    def _nearest(self, target: np.ndarray, u: float, v: float) -> tuple[float, float]:
        p, du, dv, duu, dvv, duv = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec()
        best, best_at = np.inf, (u, v)
        for _ in range(25):
            for i, closed in enumerate(self._closed):  # stay on the surface
                if not closed:
                    if i == 0:
                        u = min(max(u, self._low[0]), self._high[0])
                    else:
                        v = min(max(v, self._low[1]), self._high[1])
            self._adaptor.D2(u, v, p, du, dv, duu, dvv, duv)
            off = np.array(_xyz(p)) - target
            distance = float(off @ off)
            if distance < best - 1e-30:
                best, best_at = distance, (u, v)
            a, b = np.array(_xyz(du)), np.array(_xyz(dv))
            g = np.array([off @ a, off @ b])
            h = np.array([[a @ a + off @ np.array(_xyz(duu)), a @ b + off @ np.array(_xyz(duv))], [0.0, b @ b + off @ np.array(_xyz(dvv))]])
            h[1, 0] = h[0, 1]
            det = h[0, 0] * h[1, 1] - h[0, 1] ** 2
            if det <= 1e-14 * (a @ a) * (b @ b) or h[0, 0] <= 0:  # too far away for second derivatives
                h = np.array([[a @ a, a @ b], [a @ b, b @ b]]) + 1e-12 * np.eye(2) * max(a @ a, b @ b, 1e-300)
            step = np.linalg.solve(h, g)
            step *= min(1.0, 0.25 * min((self._high - self._low).min(), 1e3) / max(abs(step).max(), 1e-300))
            u, v = u - step[0], v - step[1]
            if abs(step[0]) * np.sqrt(a @ a) + abs(step[1]) * np.sqrt(b @ b) < 1e-13:
                break
        return best_at

    def curve(
        self, curve: Geom_Curve, first: float, last: float, near: Callable[[np.ndarray], np.ndarray], tolerance: float = 1e-7
    ) -> tuple[Geom2d_Curve | None, float]:
        """The curve in (u, v) that runs along a 3D curve with the same parameter -> (curve, largest distance between them).

        None on planes: there OCCT finds it itself. `near` gives roughly where it is.
        """
        value = lambda t: np.array([_xyz(curve.Value(x)) for x in t.tolist()])
        if self.is_plane:
            t = np.linspace(first, last, 33)
            points = value(t)
            return None, float(np.linalg.norm(self.points(self.nearest(points, np.zeros((len(t), 2)))) - points, axis=1).max())
        t = np.linspace(first, last, 9)
        uv = self.nearest(value(t), near(t))
        rate = (uv[-1] - uv[0]) / (last - first)
        if abs(np.linalg.norm(rate) - 1) < 1e-10 and abs(uv[0] + (t - first)[:, None] * rate - uv).max() < 1e-10:
            start = uv[0] - first * rate
            line = Geom2d_Line(gp_Pnt2d(*start.tolist()), gp_Dir2d(*rate.tolist()))
            return line, self._gap(value, line, first, last)
        while True:
            spline = interpolate(t, uv)
            step = np.diff(t)
            between = (t[:-1, None] + step[:, None] * [0.2, 0.5, 0.8]).ravel()
            off = np.linalg.norm(self.points(spline(between)) - value(between), axis=1).reshape(-1, 3).max(axis=1)
            if off.max() <= tolerance or len(t) > 1200:
                return to_curve(spline), float(off.max())
            bad = off > tolerance
            bad[1:] |= off[:-1] > tolerance
            bad[:-1] |= off[1:] > tolerance
            bad &= step > 1e-9 * (last - first)
            if not bad.any():
                return to_curve(spline), float(off.max())
            new = (t[:-1] + step / 2)[bad]
            uv = np.insert(uv, np.flatnonzero(bad) + 1, self.nearest(value(new), near(new)), axis=0)
            t = np.insert(t, np.flatnonzero(bad) + 1, new)

    def _gap(self, value, on_surface: Geom2d_Curve, first: float, last: float) -> float:
        t = np.linspace(first, last, 17)
        uv = np.array([(p.X(), p.Y()) for p in map(on_surface.Value, t.tolist())])
        return float(np.linalg.norm(self.points(uv) - value(t), axis=1).max())
