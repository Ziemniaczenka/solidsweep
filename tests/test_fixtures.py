"""M0: every fixture builds and is a valid solid."""

import math

import fixtures as fx
import numpy as np
import pytest
from build123d import GeomType


@pytest.mark.parametrize("name", fx.BODIES)
def test_body(name):
    fx.assert_valid_solid(fx.BODIES[name]())


@pytest.mark.parametrize("name", fx.PATHS)
def test_path(name):
    assert fx.PATHS[name]().length > 1


def test_known_volumes():
    assert fx.l_shape().volume == pytest.approx((400 - 144) * 5)
    assert fx.tombstone().volume == pytest.approx((fx.TOMBSTONE_PROFILE - fx.TOMBSTONE_HOLE) * 5)
    assert fx.step_round_trip().volume == pytest.approx(fx.tombstone().volume)
    assert fx.cavity_box().volume == pytest.approx(7000)


def _curvature_radius(edge, n=400):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.gp import gp_Pnt, gp_Vec

    curve = BRepAdaptor_Curve(edge.edge().wrapped)
    radii = []
    for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), n):
        p, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
        curve.D2(t, p, d1, d2)
        bend = d1.Crossed(d2).Magnitude()
        radii.append(d1.Magnitude() ** 3 / bend if bend > 1e-12 else math.inf)
    return np.array(radii)


def test_planar_spline_is_never_tighter_than_10():
    assert _curvature_radius(fx.planar_spline()).min() > 10


def test_fold_cases_really_fold():
    """The envelope folds where a face's radius in the travel direction equals the bend radius."""
    assert _curvature_radius(fx.tight_arc()).max() < 10  # T-F10: sphere r 10
    radii = _curvature_radius(fx.spline_through_r50())  # T-F11: face r 50
    assert radii.min() < 45 and radii.max() > 55
    crown = fx.crowned_block().faces().filter_by(GeomType.CYLINDER)
    assert len(crown) == 1 and crown[0].radius == pytest.approx(50)
    assert fx.crowned_block().bounding_box().max.Y > 5.9  # convex: it bulges out, 1 mm over the 20 mm width
