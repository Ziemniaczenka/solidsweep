"""Moves that are almost along or across a face or an axis: rounding noise must not matter."""

import math
import re

import numpy as np
import pytest
from build123d import *

import fixtures as fx
from solidsweep import LinearMotion, PathMotion, SweepError, swept_volume
from solidsweep.engine import boolean
from solidsweep.engine.assemble import GAP
from solidsweep.engine.route import Route
from solidsweep.geom.measure import volume
from solidsweep.geom.snap import almost_parallel, snap
from test_curved import sizes
from test_straight import tapered_and_filleted

slow = pytest.mark.slow
TOLERANCE = fx.TOLERANCE
AXES = np.eye(3)


# --- one vector
@pytest.mark.parametrize("noise", [(1e-12, 0, 0), (0, 0, -1e-12), (1e-12, 0, 1e-12), (3e-5, 0, 0), (6e-5, 0, 6e-5)])
def test_rounding_noise_is_removed(noise):
    assert tuple(snap(np.array([0, 20, 0]) + noise, AXES, TOLERANCE)) == (0, 20, 0)


def test_nothing_moves_by_more_than_the_tolerance():
    beyond = np.array([1.1e-4, 20, 0])
    assert (snap(beyond, AXES, TOLERANCE) == beyond).all()
    assert tuple(snap(np.array([8e-5, 20, 8e-5]), AXES, TOLERANCE)) in ((0, 20, 8e-5), (8e-5, 20, 0))  # only one of them
    rng = np.random.default_rng(0)
    special = np.vstack([AXES, rng.normal(size=(30, 3))])
    special /= np.linalg.norm(special, axis=1, keepdims=True)
    for _ in range(300):
        vector = 20 * special[rng.integers(len(special))] + rng.normal(size=3) * 10 ** rng.uniform(-13, -3)
        assert np.linalg.norm(snap(vector, special, TOLERANCE) - vector) <= TOLERANCE


def test_the_exact_direction_wins_over_the_closest():
    """The axis of a turned cone is 5e-12 off. Along the closest of the directions within reach, a rest of that stays, and it costs."""
    off = np.array([1, 5e-12, 0]) / np.linalg.norm([1, 5e-12, 0])
    assert tuple(snap(np.array([0, 20, 1e-10]), np.vstack([off, AXES]), TOLERANCE)) == (0, 20, 0)


def test_almost_parallel():
    assert almost_parallel(np.array([0, 1.0, 0]), AXES) == 0
    assert almost_parallel(np.array([math.sin(1e-5), math.cos(1e-5), 0]), AXES) == pytest.approx(1e-5)
    assert almost_parallel(np.array([0.6, 0.8, 0]), AXES[:2]) == 0


# --- straight moves. Without snapping these take the cell method, up to 200 s, or fail
def lying_cylinder():
    return (Rot(0, 90, 0) * Cylinder(5, 20)).solid()


MAKERS = {
    "cylinder": fx.cylinder,
    "lying cylinder": lying_cylinder,
    "filleted box": fx.filleted_box,
    "tapered": tapered_and_filleted,
    "plate": fx.plate_with_holes,
    "cone": fx.cone,
}


@pytest.mark.parametrize(
    "name, noise",
    [
        ("cylinder", (1e-12, 0, 0)),
        ("cylinder", (5e-5, 0, 0)),
        ("lying cylinder", (1e-12, 0, 1e-12)),
        *(
            pytest.param(n, d, marks=slow)
            for n in MAKERS
            for d in ((1e-12, 0, 0), (0, 0, 1e-10), (1e-8, 0, 1e-8), (5e-5, 0, 5e-5))
            if (n, d) != ("cylinder", (1e-12, 0, 0))
        ),
    ],
)
def test_straight_move_with_noise(name, noise):
    body = MAKERS[name]()
    exact, noisy = (swept_volume(body, LinearMotion((n[0], 20 + n[1], n[2]))) for n in ((0, 0, 0), noise))
    assert len(noisy.solid.faces()) == len(exact.solid.faces())
    assert noisy.report.fallback_used == exact.report.fallback_used
    assert volume(noisy.solid.wrapped) == pytest.approx(volume(exact.solid.wrapped), rel=1e-9)


# --- paths
def line_and_arc():
    return Wire([Line((0, 0), (20, 0)).edge(), CenterArc((20, 20, 0), 20, -90, 90).edge()])


def slot():
    """Closed: two lines and two half circles."""
    return Wire(
        [
            Line((0, 0), (30, 0)).edge(),
            CenterArc((30, 12, 0), 12, -90, 180).edge(),
            Line((30, 24), (0, 24)).edge(),
            CenterArc((0, 12, 0), 12, 90, 180).edge(),
        ]
    )


def spline():
    return Spline((0, 0), (20, 5), (35, 25), tangents=[(1, 0), (0, 1)])


PATHS = {
    "arc": fx.quarter_arc,
    "line and arc": line_and_arc,
    "corners": lambda: Polyline((0, 0), (30, 0), (30, 30), (10, 40)),
    "slot": slot,
    "spline": spline,
}
TURNS = {"in its plane": (0, 0, 1), "out of its plane": (0.8, 0.6, 0)}


def route(body, path) -> Route:
    return Route(PathMotion(path), *sizes(body))


def turned(path, how: str, angle: float):
    return Rot(*(math.degrees(angle) * x for x in TURNS[how])) * path


@pytest.mark.parametrize("angle", [1e-15, 1e-12, 1e-9, 7e-7])
@pytest.mark.parametrize("how", TURNS)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("make", [fx.box, lying_cylinder], ids=["box", "lying cylinder"])
def test_a_path_is_made_exact(make, path, how, angle):
    """The slabs of a path that is turned by almost nothing start and end in the same directions, as exactly as ever."""
    exact, noisy = route(make(), PATHS[path]()), route(make(), turned(PATHS[path](), how, angle))
    assert len(noisy.slabs) == len(exact.slabs) and noisy.closed == exact.closed
    assert abs(noisy.normal @ exact.normal) == pytest.approx(1, abs=1e-15)
    for a, b in zip(noisy.slabs, exact.slabs):
        for end in ("phi0", "phi1"):
            u, v = a.route.vector(getattr(a, end)), b.route.vector(getattr(b, end))
            parallel = abs(v).max() > 1 - 1e-12
            assert np.linalg.norm(u - v) < (1e-14 if parallel else 2 * angle + 1e-14)
    w = PathMotion(turned(PATHS[path](), how, angle)).poses(np.linspace(0, 1, 50))[1]
    ends = np.array([s.shift(np.array([s.last]))[0] for s in noisy.slabs])
    assert np.linalg.norm(ends[-1] - w[-1]) <= 1.01 * TOLERANCE


def test_pieces_stay_together():
    noisy = route(fx.box(), turned(slot(), "in its plane", 7e-7)).slabs
    for a, b in zip(noisy, [*noisy[1:], noisy[0]]):
        assert np.linalg.norm(a.shift(np.array([a.last])) - b.shift(np.array([b.first]))) < 1e-9


def test_a_path_beyond_the_tolerance_stays_as_it_is():
    """1e-5 radians move the end of this path by 0.0006 mm."""
    found = route(fx.box(), turned(fx.quarter_arc(), "in its plane", 1e-5))
    assert abs(found.vector(found.slabs[0].phi0) @ AXES[0]) == pytest.approx(1e-5, rel=1e-3)


@slow  # the quick version is test_a_path_is_made_exact()
@pytest.mark.parametrize("angle", [1e-12, 1e-9, 7e-7])
@pytest.mark.parametrize("how", TURNS)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", ["lying cylinder", "filleted box", "tapered"])
def test_curved_move_with_noise(name, path, how, angle):
    body = MAKERS[name]()
    exact, noisy = (swept_volume(body, PathMotion(p)) for p in (PATHS[path](), turned(PATHS[path](), how, angle)))
    fx.assert_valid_solid(noisy.solid)
    assert len(noisy.solid.faces()) == len(exact.solid.faces())
    assert fx.mesh_volume(noisy.solid.wrapped) == pytest.approx(fx.mesh_volume(exact.solid.wrapped), abs=0.02)


# --- results that were wrong or lost once, 30 to 110 s each. The quick test of the rule that catches them is
# test_a_solid_with_a_huge_tolerance_is_rejected() in test_straight.py
def rounded_slot():
    return fillet((Box(24, 14, 6) - extrude(SlotOverall(12, 5), 6, both=True)).edges().group_by(Axis.Z)[-1], 0.8).solid()


@slow
def test_a_path_turned_by_almost_nothing_was_66_mm3_too_large():
    """A Boolean gave one vertex a tolerance of 1.8 mm, and BRepCheck found nothing. Right: 5640.2 mm3"""
    body, motion = tapered_and_filleted(), PathMotion(turned(slot(), "in its plane", 1e-7))
    solid = fx.assert_valid_solid(swept_volume(body, motion).solid)
    assert volume(solid.wrapped) == pytest.approx(5640.2, abs=0.1)
    fx.assert_covers(solid, body, motion)


def test_a_gap_along_an_edge_hid_a_wrong_solid(monkeypatch):
    """A wall missed a plane by 0.004 mm along 4.6 mm, and the solid was 0.025 mm off. Now that solid is rejected.

    The cell method makes it after a Boolean that runs into its limit, and then again for every fuzzy value and version of
    the faces, until its own limit. The whole sweep takes 200 s, 540 s under pytest -n. Here a Boolean gets 15 s and the
    sweep 30 s, and the error says what was rejected until then.
    """
    monkeypatch.setattr(boolean, "TIME_LIMIT", 15.0)
    body, motion = rounded_slot(), LinearMotion((4.999931461237134, 0.026165960301185218, 0.0008517350615943128))
    with pytest.raises(SweepError, match=r"(?s)stopped after 30 s.*Rejected before that:.*edges that don't meet") as error:
        swept_volume(body, motion, max_gap=GAP, method="cells", time_limit=30)  # max_gap as by default: a long edge never may
    assert 0.003 < float(re.search(r"a gap of ([\d.]+) mm", str(error.value)).group(1)) < 0.005


@slow
@pytest.mark.xfail(raises=SweepError, strict=True, reason="was lost for more than 10 minutes, now gives up within two minutes")
def test_ring_moved_slightly_off_its_plane():
    swept_volume(fx.torus(), LinearMotion((-2.091, -7.424, -0.56)))


# --- what can't be snapped
def test_a_move_beyond_the_tolerance_gets_a_warning():
    assert "0.0029 degrees off" in swept_volume(fx.box(), LinearMotion((1e-3, 20, 0))).report.warnings[0]
    assert swept_volume(fx.box(), LinearMotion((1e-5, 20, 0))).report.warnings == []


def test_errors_say_it_too():
    with pytest.raises(SweepError, match=r"(?s)silhouette.*degrees off being exactly along or across"):
        swept_volume(fx.torus(), LinearMotion((0, 5, 1e-3)))
