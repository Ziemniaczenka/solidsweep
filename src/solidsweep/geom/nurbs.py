"""OCCT curves as piecewise polynomials that numpy evaluates for many parameters at once."""

from copy import copy

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.Geom import Geom_BSplineCurve, Geom_TrimmedCurve
from OCP.GeomAbs import (
    GeomAbs_BezierCurve,
    GeomAbs_BSplineCurve,
    GeomAbs_C2,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_Hyperbola,
    GeomAbs_Line,
    GeomAbs_Parabola,
)
from OCP.GeomConvert import GeomConvert, GeomConvert_ApproxCurve
from OCP.gp import gp_Pnt
from scipy.interpolate import BSpline

_EXACT = (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Hyperbola, GeomAbs_Parabola, GeomAbs_BezierCurve, GeomAbs_BSplineCurve)
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(16)


class Curve:
    """The 3D curve of an edge, in the direction of the edge, as a rational B-spline."""

    def __init__(self, edge, backwards: bool = False):
        self.edge, self.backwards = edge, backwards
        adaptor = BRepAdaptor_Curve(edge)
        curve = BRep_Tool.Curve_s(edge, 0.0, 1.0)
        first, last = adaptor.FirstParameter(), adaptor.LastParameter()
        curve = Geom_TrimmedCurve(curve, first, last)
        if adaptor.GetType() in _EXACT:
            spline = GeomConvert.CurveToBSplineCurve_s(curve)
        else:  # offset curves and the like
            spline = GeomConvert_ApproxCurve(curve, 1e-9, GeomAbs_C2, 1000, 9).Curve()
        if spline.IsPeriodic():
            spline.SetNotPeriodic()
        if backwards:
            spline.Reverse()
        self.geom = spline  # the same curve for OCCT, with the same parameter
        self.degree = spline.Degree()
        self.knots = np.array([spline.Knot(i) for i in range(1, spline.NbKnots() + 1)])
        self.multiplicity = np.array([spline.Multiplicity(i) for i in range(1, spline.NbKnots() + 1)])
        self.poles = np.array([[p.X(), p.Y(), p.Z()] for p in map(spline.Pole, range(1, spline.NbPoles() + 1))])
        self._weights = np.array([spline.Weight(i) for i in range(1, spline.NbPoles() + 1)])[:, None]
        self._spline = BSpline(np.repeat(self.knots, self.multiplicity), np.hstack([self.poles * self._weights, self._weights]), self.degree)

    def with_poles(self, poles: np.ndarray) -> "Curve":
        """The same curve with other poles. It has nothing to do with the edge any more."""
        new = copy(self)
        new.poles, new.geom = poles, Geom_BSplineCurve.DownCast(self.geom.Copy()) if hasattr(Geom_BSplineCurve, "DownCast") else self.geom.Copy()
        for i, p in enumerate(poles.tolist(), 1):
            new.geom.SetPole(i, gp_Pnt(*p))
        new._spline = BSpline(self._spline.t, np.hstack([poles * self._weights, self._weights]), self.degree)
        return new

    def __call__(self, u: np.ndarray, derivatives: int = 0) -> list[np.ndarray]:
        """[point, first, second, third derivative] at u, as many as asked for. Each is (N, 3)."""
        u = np.asarray(u, float)
        h = [self._spline(u, nu=k) for k in range(derivatives + 1)]
        w = [x[..., 3:] for x in h]
        out = [h[0][..., :3] / w[0]]
        if derivatives >= 1:
            out.append((h[1][..., :3] - w[1] * out[0]) / w[0])
        if derivatives >= 2:
            out.append((h[2][..., :3] - 2 * w[1] * out[1] - w[2] * out[0]) / w[0])
        if derivatives >= 3:
            out.append((h[3][..., :3] - 3 * w[1] * out[2] - 3 * w[2] * out[1] - w[3] * out[0]) / w[0])
        return out

    def possible_kinks(self) -> np.ndarray:
        """Inner knots where the curve is only continuous, not necessarily smooth."""
        return self.knots[1:-1][self.multiplicity[1:-1] >= self.degree]


class ArcLength:
    """Length along a smooth piece [u0, u1] of a curve, and the parameter at a given length."""

    def __init__(self, curve: Curve, u0: float, u1: float):
        inner = curve.knots[(curve.knots > u0) & (curve.knots < u1)]
        marks = np.unique(np.concatenate([[u0], inner, [u1]]))
        self.curve, self.u0, self.u1 = curve, u0, u1
        for pieces in (4, 8, 16, 32, 64, 128, 256):
            self._u = np.unique(np.concatenate([np.linspace(a, b, pieces + 1) for a, b in zip(marks, marks[1:])]))
            lengths = self._integrate(self._u[:-1], self._u[1:])
            middle = (self._u[:-1] + self._u[1:]) / 2
            halves = self._integrate(self._u[:-1], middle) + self._integrate(middle, self._u[1:])
            if abs(halves - lengths).sum() <= 1e-12 * halves.sum():
                break
        self._s = np.concatenate([[0], np.cumsum(halves)])
        self.length = float(self._s[-1])

    def _integrate(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        half, mid = (b - a) / 2, (a + b) / 2
        speed = np.linalg.norm(self.curve(mid[:, None] + half[:, None] * _GAUSS_X, 1)[1], axis=-1)
        return half * (speed @ _GAUSS_W)

    def parameter(self, s: np.ndarray) -> np.ndarray:
        """Curve parameter at length s (bracketed Newton)."""
        s = np.clip(np.asarray(s, float), 0, self.length)
        k = np.clip(np.searchsorted(self._s, s, side="right") - 1, 0, len(self._u) - 2)
        lo, hi, start = self._u[k].copy(), self._u[k + 1].copy(), self._u[k]
        u = lo + (hi - lo) * (s - self._s[k]) / (self._s[k + 1] - self._s[k])
        for _ in range(30):
            error = self._s[k] + self._integrate(start, u) - s
            lo, hi = np.where(error < 0, u, lo), np.where(error > 0, u, hi)
            speed = np.linalg.norm(self.curve(u, 1)[1], axis=-1)
            step = np.where(speed > 0, error / np.where(speed > 0, speed, 1), 0)
            new = u - step
            new = np.where((new < lo) | (new > hi), (lo + hi) / 2, new)
            done = np.abs(new - u) <= 1e-15 * (abs(self.u0) + abs(self.u1))
            u = new
            if done.all() or np.abs(error).max() <= 1e-14 * self.length:
                break
        return u

    def knot_lengths(self) -> np.ndarray:
        """Length at the curve's inner knots."""
        inner = self.curve.knots[(self.curve.knots > self.u0) & (self.curve.knots < self.u1)]
        return self._s[np.searchsorted(self._u, inner)]
