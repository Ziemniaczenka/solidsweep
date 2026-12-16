"""The oracle against bodies and sweeps whose answer is known."""

import math

import numpy as np
import pytest
from build123d import *

import fixtures as fx
from solidsweep import swept_volume
from solidsweep.motion import LinearMotion, PathMotion, SweepOrientation
from solidsweep.oracle import SweptOracle, boundary_check, mc_compare, mc_volume
from solidsweep.oracle.field import BodyField


def box_distance(q, size):
    """Signed distance to a box centered at the origin."""
    d = abs(q) - np.array(size) / 2
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)


def torus_distance(q, big, small):
    return np.hypot(np.hypot(q[:, 0], q[:, 1]) - big, q[:, 2]) - small


KNOWN = {
    "box": (fx.box, lambda q: box_distance(q, (20, 10, 5))),
    "sphere": (fx.sphere, lambda q: np.linalg.norm(q, axis=1) - 5),
    "torus": (fx.torus, lambda q: torus_distance(q, 10, 3)),
}


@pytest.mark.parametrize("name", KNOWN)
def test_field_bounds_are_never_wrong(name):
    make, true = KNOWN[name]
    field = BodyField(make())
    q = np.random.default_rng(2).uniform(-16, 16, (20_000, 3))
    want = true(q)
    for low, high in (field.bounds(q), field.mesh_bounds(q)):
        assert (low <= want + 1e-9).all() and (want <= high + 1e-9).all()
    assert abs(field.exact(q[:300]) - want[:300]).max() < 1e-6


@pytest.mark.parametrize(
    "name", [n if n not in ("nurbs_blob", "circle_to_square", "torus") else pytest.param(n, marks=pytest.mark.slow) for n in fx.BODIES]
)
def test_field_signs(name):
    """Near the surface the mesh may not decide. Compare every sign it gives with OCCT's classifier."""
    field = BodyField(fx.BODIES[name]())
    rng = np.random.default_rng(3)
    anywhere = rng.uniform(field.vertices.min(axis=0) - 1, field.vertices.max(axis=0) + 1, (1500, 3))
    close = field._corners.mean(axis=1)[rng.integers(len(field._corners), size=1500)] + rng.normal(size=(1500, 3)) * rng.choice(
        [0.005, 0.03, 0.2], (1500, 1)
    )
    q = np.vstack([anywhere, close])
    state = field.classify(q)
    for low, high in (field.bounds(q), field.mesh_bounds(q)):
        assert (state[low > 0] == 1).all() and (state[high < 0] == -1).all()
    assert (np.sign(field.exact(q[-300:])) == state[-300:]).all()
    assert (field.inside(q) == (state < 0))[state != 0].all()


def test_field_at_the_poles_of_a_moved_sphere():
    """Where (u, v) collapses, a local search can stop before it has found the closest point."""
    field = BodyField(Pos(40, 0, 0) * fx.sphere())
    assert field.near < 0.02
    rng = np.random.default_rng(8)
    tilt, turn, r = rng.uniform(0, 0.12, 2000), rng.uniform(0, 2 * np.pi, 2000), rng.uniform(4.5, 5.5, 2000)
    q = r[:, None] * np.stack([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt) * rng.choice([-1, 1], 2000)], axis=1) + [
        40,
        0,
        0,
    ]
    low, high = field.mesh_bounds(q)
    assert (low <= r - 5 + 1e-9).all() and (r - 5 <= high + 1e-9).all()
    assert abs(field.exact(q) - (r - 5)).max() < 1e-9


def test_straight_sweep_of_a_box_point_by_point():
    """The box moved along X is a longer box, so the answer is known everywhere."""
    oracle = SweptOracle(fx.box(), LinearMotion((10, 0, 0)))
    y = np.random.default_rng(4).uniform((-12, -7, -4), (22, 7, 4), (3000, 3))
    want = box_distance(y - [5, 0, 0], (30, 10, 5))
    assert (oracle.contains(y) == (want < 0)).all()
    outside = np.flatnonzero(want > 0)[:200]
    assert abs(oracle.signed_distance(y[outside]) - want[outside]).max() < 1e-6


def test_signed_distance_of_a_tube():
    arc = fx.quarter_arc()
    oracle = SweptOracle(Pos(*(arc @ 0)) * fx.sphere(), PathMotion(arc))
    rng = np.random.default_rng(5)
    a, b, r = rng.uniform(0, np.pi / 2, 150), rng.uniform(0, 2 * np.pi, 150), rng.uniform(3, 8, 150)
    r[:50] = 5  # on the boundary
    y = np.stack([(40 + r * np.cos(b)) * np.cos(a), (40 + r * np.cos(b)) * np.sin(a), r * np.sin(b)], axis=1)
    found, outside = oracle.signed_distance(y), r >= 5
    assert abs(found - (r - 5))[outside].max() < 1e-5
    assert (found[~outside] < 0.8 * (r - 5)[~outside]).all() and (found > r - 5 - 1e-5).all()  # inside: an estimate


def _arc_sphere():
    arc = fx.quarter_arc()
    return Pos(*(arc @ 0)) * fx.sphere(), PathMotion(arc), math.pi * 25 * arc.length + 4 / 3 * math.pi * 125


def _spline_cylinder():
    path = fx.planar_spline()
    return fx.cylinder(), PathMotion(path), 20 * (2 * 5 * path.length + math.pi * 25)


def _vector_box(v):
    x, y, z = v
    return fx.box(), LinearMotion(v), 1000 + 10 * 5 * x + 20 * 5 * y + 20 * 10 * z


@pytest.mark.parametrize(
    "make",
    [
        *(pytest.param(lambda v=v: _vector_box(v), id=f"T-A1 {v}", marks=pytest.mark.slow) for v in fx.VECTORS),
        pytest.param(_arc_sphere, id="T-F1"),
        pytest.param(_spline_cylinder, id="T-F3"),
    ],
)
def test_mc_volume_matches_the_formula(make):
    body, motion, want = make()
    volume, sigma = mc_volume(motion, body)
    assert abs(volume - want) < 3 * sigma


@pytest.mark.slow
def test_boundary_drawn_by_a_curved_surface_and_by_edges():
    """0.005 mm off must show up here too, in both directions."""
    body, motion = fx.cylinder(), LinearMotion((10, 0, 0))
    oracle = SweptOracle(body, motion)
    slot = lambda r: extrude(SlotCenterToCenter(10, 2 * r), 10, both=True).moved(Pos(5, 0, 0)).solid()
    assert boundary_check(slot(5), motion, body, 500, oracle=oracle).max() < 1e-5
    for r in (4.995, 5.005):
        off = boundary_check(slot(r), motion, body, 500, oracle=oracle)
        assert off.max() == pytest.approx(0.005, abs=1e-5)


@pytest.mark.slow
def test_distance_where_occts_own_is_too_large():
    """On one wall of this sweep, OCCT's distance between a line and the solid is up to 2e-4 too large."""
    body, motion = fx.nurbs_blob(), LinearMotion((-0.269, -0.341, -0.706))
    assert boundary_check(swept_volume(body, motion).solid, motion, body, 3000).max() < 1e-5


def test_rotation():
    """A box revolved about Z: its corners draw the circles."""
    body = Pos(40, 0, 0) * Box(6, 8, 5).solid()
    volume, sigma = mc_volume(PathMotion(fx.circle(), SweepOrientation.FOLLOW), body)
    want = math.pi * (43**2 + 4**2 - 37**2) * 5
    assert abs(volume - want) < 3 * sigma


@pytest.mark.slow
def test_comparison_finds_mistakes():
    """It must accept the right solid, and reject one that is 0.05 mm too big on one side or misses a piece."""
    body, motion = fx.box(), LinearMotion((10, 0, 0))
    oracle = SweptOracle(body, motion)
    right = (Pos(5, 0, 0) * Box(30, 10, 5)).solid()
    assert mc_compare(right, motion, body, oracle=oracle).mismatch == 0
    assert boundary_check(right, motion, body, 300, oracle=oracle).max() < 1e-6

    big = (Pos(5, 0.025, 0) * Box(30, 10.05, 5)).solid()
    assert len(mc_compare(big, motion, body, oracle=oracle).too_much) > 0
    assert boundary_check(big, motion, body, 300, oracle=oracle).max() == pytest.approx(0.05, abs=1e-6)

    # less than the mesh of the body is accurate: only the exact test can see this
    small = (Pos(5, 0.0025, 0) * Box(30, 9.995, 5)).solid()
    assert oracle.field.near > 0.005
    assert boundary_check(small, motion, body, 300, oracle=oracle).max() == pytest.approx(0.005, abs=1e-6)

    holed = (Pos(5, 0, 0) * Box(30, 10, 5) - Pos(5, 0, 0) * Box(3, 3, 3)).solid()
    assert len(mc_compare(holed, motion, body, oracle=oracle).missed) > 0
    assert boundary_check(holed, motion, body, 300, oracle=oracle).max() > 0.9
