"""Functions -> B-spline curves and surfaces, refined until they are accurate enough.

The splines interpolate the samples at known parameters (degree 5). So a curve in 3D and its pcurve on a face,
fitted on the same parameters, belong together point by point. OCCT's own point fitters choose the parameters.
"""

from collections.abc import Callable

import numpy as np
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.gp import gp_Pnt, gp_Pnt2d
import OCP.collections as oc
from scipy.interpolate import BSpline, make_interp_spline

DEGREE = 5


def interpolate(t: np.ndarray, values: np.ndarray) -> BSpline:
    """Smooth spline through values (N, D) at the parameters t."""
    return make_interp_spline(t, values, k=min(DEGREE, len(t) - 1))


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
    function: Callable[[np.ndarray, np.ndarray], np.ndarray], u: tuple[float, float], v: tuple[float, float], tolerance: float, start: tuple[int, int] = (9, 9), limit: int = 257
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
            return _to_surface(poles, along_u, along_v), float(max(errors))
        for i in (0, 1):
            if errors[i] > tolerance / 3 or errors[i] == max(errors[:2]):
                counts[i] = 2 * counts[i] - 1


def _to_surface(poles: np.ndarray, along_u: BSpline, along_v: BSpline) -> Geom_BSplineSurface:
    grid = oc.Array2_gp_Pnt(1, poles.shape[0], 1, poles.shape[1])
    for i, row in enumerate(poles.tolist(), 1):
        for j, p in enumerate(row, 1):
            grid.SetValue(i, j, gp_Pnt(*p))
    (ku, mu), (kv, mv) = _knots(along_u.t), _knots(along_v.t)
    return Geom_BSplineSurface(grid, ku, kv, mu, mv, along_u.k, along_v.k)
