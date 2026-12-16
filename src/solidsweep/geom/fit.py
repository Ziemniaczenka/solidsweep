"""Functions -> B-spline curves and surfaces, refined until they are accurate enough.

The splines interpolate the samples at known parameters (degree 5). So a curve in 3D and its pcurve on a face,
fitted on the same parameters, belong together point by point. OCCT's own point fitters choose the parameters.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import OCP.collections as oc
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.gp import gp_Pnt, gp_Pnt2d
from scipy.interpolate import BSpline, make_interp_spline

DEGREE = 5


def interpolate(t: np.ndarray, values: np.ndarray) -> BSpline:
    """Smooth spline through values (N, D) at the parameters t."""
    return make_interp_spline(t, values, k=min(DEGREE, len(t) - 1))


def interpolate_with_joints(t: np.ndarray, values: np.ndarray, joints: np.ndarray) -> BSpline:
    """Like interpolate(), but only once differentiable at t[joints]. There the curvature may jump."""
    if not len(joints):
        return interpolate(t, values)
    spans = [(a, b) for a, b in zip([0, *joints], [*joints, len(t) - 1])]
    if min(b - a for a, b in spans) < DEGREE:
        return interpolate(t, values)
    knots, keep = [np.repeat(t[0], DEGREE + 1)], np.ones(len(t), bool)
    for i, (a, b) in enumerate(spans):
        knots.append(make_interp_spline(t[a : b + 1], t[a : b + 1], k=DEGREE).t[DEGREE + 1 : -DEGREE - 1])
        knots.append(np.repeat(t[b], DEGREE + 1 if b == len(t) - 1 else DEGREE - 1))
        keep[a + 1] = i == 0  # a joint has one condition more than it needs
    return make_interp_spline(t[keep], values[keep], k=DEGREE, t=np.concatenate(knots))


@dataclass
class Fitted:
    """A spline by length through function(x), and which x belongs to which length."""

    spline: BSpline  # of all components
    s: np.ndarray
    x: np.ndarray
    error: float

    @property
    def length(self) -> float:
        return float(self.s[-1])


def fit_by_length(
    function: Callable[[np.ndarray], np.ndarray], x: np.ndarray, kinks: np.ndarray, tolerance: float, limit: int = 1500
) -> Fitted | None:
    """Spline through function(x) -> (N, 3 + more), by the length of the first three components.

    The function may stand still or rush in places: the samples get as dense as the curve needs them, from the start
    samples x on. kinks: those x at which the curvature may jump. None if the curve has no length.
    """
    values = function(x)
    if len(x) < 2:
        return None
    while True:
        step = np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1)
        keep = np.append(True, step > 1e-9)
        if not keep[-1]:  # the end stays, the sample before it goes
            keep[np.flatnonzero(keep[:-1])[-1]] = len(np.flatnonzero(keep)) == 1
            keep[-1] = True
        if not keep.all():
            x, values = x[keep], values[keep]
            if len(x) < 2:
                return None
            continue
        s = np.concatenate([[0], np.cumsum(step)])
        joints = np.flatnonzero(np.isin(x, kinks))
        spline = interpolate_with_joints(s, np.hstack([values, x[:, None]]), joints[(joints > 0) & (joints < len(x) - 1)])
        tangent, gap = spline.derivative(), np.diff(s)
        between = (s[:-1, None] + gap[:, None] * [0.2, 0.5, 0.8]).ravel()
        low, high = np.repeat(np.minimum(x[:-1], x[1:]), 3), np.repeat(np.maximum(x[:-1], x[1:]), 3)
        there, along = spline(between), tangent(between)
        at, slope = np.clip(there[:, -1], low, high), along[:, -1]
        there, along = there[:, :3], along[:, :3]
        for _ in range(2):
            off = there - function(at)[:, :3]
            at = np.clip(at + (off * along).sum(axis=1) * slope, low, high)
        off = there - function(at)[:, :3]
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-300)
        sideways = np.linalg.norm(off - (off * along).sum(axis=1, keepdims=True) * along, axis=1)
        errors = np.maximum(sideways, np.minimum(np.linalg.norm(off, axis=1), 1e-2 * np.repeat(gap, 3)) / 100).reshape(-1, 3).max(axis=1)
        result = Fitted(BSpline(spline.t, spline.c[:, :-1], spline.k), s, x, float(errors.max()))
        if errors.max() <= tolerance or len(x) > limit:
            return result
        bad = errors > tolerance
        bad[1:] |= errors[:-1] > tolerance
        bad[:-1] |= errors[1:] > tolerance
        bad &= gap > 1e-8  # samples closer than 1e-9 are removed above, and would come back here again and again
        new = at[1::3][bad]
        order = np.sign(x[-1] - x[0])
        fresh = np.array([v for v in new.tolist() if abs(x - v).min() > 1e-15 * max(abs(x).max(), 1)])
        if not len(fresh):
            return result
        x = np.concatenate([x, fresh])
        values = np.vstack([values, function(fresh)])
        sort = np.argsort(order * x, kind="stable")
        x, values = x[sort], values[sort]


def _knots(t: np.ndarray):
    values, counts = np.unique(t, return_counts=True)
    knots, multiplicities = oc.Array1_double(1, len(values)), oc.Array1_int(1, len(values))
    for i, (k, m) in enumerate(zip(values, counts), 1):
        knots.SetValue(i, float(k))
        multiplicities.SetValue(i, int(m))
    return knots, multiplicities


def to_curve(spline: BSpline) -> Geom_BSplineCurve | Geom2d_BSplineCurve:
    """scipy spline -> OCCT curve, 2D or 3D."""
    flat = spline.c.shape[1] == 2
    poles = (oc.Array1_gp_Pnt2d if flat else oc.Array1_gp_Pnt)(1, len(spline.c))
    for i, p in enumerate(spline.c.tolist(), 1):
        poles.SetValue(i, gp_Pnt2d(*p) if flat else gp_Pnt(*p))
    return (Geom2d_BSplineCurve if flat else Geom_BSplineCurve)(poles, *_knots(spline.t), spline.k)


def fit_curve(function: Callable[[np.ndarray], np.ndarray], a: float, b: float, tolerance: float, start: int = 9, limit: int = 2049):
    """Spline through function(t) on [a, b] -> (spline, largest error at the middles between the samples)."""
    n = start
    while True:
        t = np.linspace(a, b, n)
        spline = interpolate(t, function(t))
        middle = (t[1:] + t[:-1]) / 2
        error = float(np.linalg.norm(spline(middle) - function(middle), axis=1).max())
        if error <= tolerance or 2 * n - 1 > limit:
            return spline, error
        n = 2 * n - 1


def fit_surface(
    function: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u: tuple[float, float],
    v: tuple[float, float],
    tolerance: float,
    start: tuple[int, int] = (9, 9),
    limit: int = 257,
) -> tuple[Geom_BSplineSurface, float]:
    """B-spline surface through function(u, v) -> (surface, largest error at the middles between the samples).

    `function` takes two arrays (N,) and returns points (N, 3). Only the direction that needs it is refined.
    """
    counts = list(start)

    def sample(us, vs):
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        return function(uu.ravel(), vv.ravel()).reshape(len(us), len(vs), 3)

    while True:
        us, vs = np.linspace(*u, counts[0]), np.linspace(*v, counts[1])
        along_u = make_interp_spline(us, sample(us, vs), k=min(DEGREE, len(us) - 1), axis=0)
        along_v = make_interp_spline(vs, along_u.c, k=min(DEGREE, len(vs) - 1), axis=1)
        poles = np.moveaxis(along_v.c, 0, 1)  # (u, v, 3)

        def value(at_u, at_v):
            rows = BSpline(along_u.t, poles, along_u.k)(at_u)
            return BSpline(along_v.t, np.moveaxis(rows, 1, 0), along_v.k)(at_v).transpose(1, 0, 2)

        mid_u, mid_v = (us[1:] + us[:-1]) / 2, (vs[1:] + vs[:-1]) / 2
        errors = [np.linalg.norm(value(p, q) - sample(p, q), axis=-1).max() for p, q in ((mid_u, vs), (us, mid_v), (mid_u, mid_v))]
        if max(errors) <= tolerance or max(counts) >= limit:
            return surface_from_poles(poles, along_u, along_v), float(max(errors))
        for i in (0, 1):
            if errors[i] > tolerance / 3 or errors[i] == max(errors[:2]):
                counts[i] = 2 * counts[i] - 1


def surface_from_poles(poles: np.ndarray, along_u: BSpline, along_v: BSpline) -> Geom_BSplineSurface:
    """Surface with poles (U, V, 3) and the knots and degrees of two splines."""
    grid = oc.Array2_gp_Pnt(1, poles.shape[0], 1, poles.shape[1])
    for i, row in enumerate(poles.tolist(), 1):
        for j, p in enumerate(row, 1):
            grid.SetValue(i, j, gp_Pnt(*p))
    (ku, mu), (kv, mv) = _knots(along_u.t), _knots(along_v.t)
    return Geom_BSplineSurface(grid, ku, kv, mu, mv, along_u.k, along_v.k)


def sign_changes(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, count: int = 129, noise: float = 0.0) -> list[float]:
    """Where f changes its sign between a and b, not at the ends. It may jump, or be nowhere near 0.

    noise: if f never gets any larger, it is 0 everywhere and has no signs
    """
    t = a + (b - a) * np.concatenate([[1e-7], (np.arange(1, count) - 0.493) / (count - 1), [1 - 1e-7]])
    value = np.nan_to_num(f(t))
    low, high = t[:-1], t[1:]
    change = np.flatnonzero(value[:-1] * value[1:] < 0) if abs(value).max() > noise else []
    low, high, below = low[change], high[change], np.sign(value[change])
    for _ in range(52 if len(change) else 0):
        middle = (low + high) / 2
        first = np.sign(f(middle)) == below
        low, high = np.where(first, middle, low), np.where(first, high, middle)
    return ((low + high) / 2).tolist()
