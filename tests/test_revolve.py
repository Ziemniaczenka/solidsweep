"""Turns about a fixed axis: partial ones with the straight method, full ones from the outline around the axis."""

import math
import re

import pytest
from build123d import *

import fixtures as fx
from solidsweep import solid_revolve
from solidsweep.engine import SweepError, swept_volume
from solidsweep.motion import RevolveMotion


def box_volume(x0: float, x1: float, b: float, h: float, degrees: float) -> float:
    """A box x0..x1 (x0 > 0), |y| <= b, h high, turned about Z (T-R1).

    Circles beyond x = x1 meet the box twice, at its two outer corners. Once the turn is wider than the gap between
    them, the gap is covered too: the circular segment beyond x1. Valid while the turned box doesn't reach its start."""
    outer = x1 * x1 + b * b
    if abs(degrees) >= 360:
        return math.pi * (outer - x0 * x0) * h
    segment = outer * math.acos(x1 / math.sqrt(outer)) - x1 * b
    return h * (2 * b * (x1 - x0) + segment + math.radians(abs(degrees)) / 2 * (outer - x0 * x0))


def off_axis_box():
    return (Pos(15, 0, 4) * Box(10, 6, 8)).solid()  # x 10..20, |y| <= 3, z 0..8


def revolve(body, degrees, axis=Axis.Z, **options):
    return swept_volume(body, RevolveMotion(axis, degrees), **options)


# --- T-R1 and the angles
@pytest.mark.parametrize("degrees", [30, 90, 180, 270, 360, -90])
def test_off_axis_box_has_the_volume_of_the_formula(degrees):
    result = revolve(off_axis_box(), degrees)
    fx.assert_valid_solid(result.solid)
    assert result.solid.volume == pytest.approx(box_volume(10, 20, 3, 8, degrees), rel=1e-9)


@pytest.mark.parametrize("degrees", [90, 360])
def test_off_axis_box_is_right_everywhere(degrees):
    body = off_axis_box()
    motion = RevolveMotion(Axis.Z, degrees)
    fx.assert_covers(swept_volume(body, motion).solid, body, motion)


def test_reversing_axis_and_angle_gives_the_same_solid():
    body = off_axis_box()
    a = revolve(body, 120).solid
    b = revolve(body, -120, Axis((0, 0, 0), (0, 0, -1))).solid
    assert a.volume == pytest.approx(b.volume, rel=1e-12)
    assert (a - b).volume < 1e-6 and (b - a).volume < 1e-6


def test_a_turn_by_almost_360_degrees_is_a_full_one():
    result = revolve(off_axis_box(), 359.9999999)
    assert result.solid.volume == pytest.approx(box_volume(10, 20, 3, 8, 360), rel=1e-12)
    assert len(result.solid.faces()) == 4


# --- the axis
TOUCHING = {
    "face on the axis": lambda: (Pos(5, 0, 4) * Box(10, 6, 8)).solid(),
    "edge on the axis": lambda: (Pos(5, 3, 4) * Box(10, 6, 8)).solid(),
    "box across the axis": lambda: (Pos(2, 0, 4) * Box(10, 6, 8)).solid(),
    "lever with a hub": lambda: (Box(40, 6, 4) + Cylinder(5, 8)).solid(),
}


def touching():
    for name in TOUCHING:
        for degrees in (90, 270, 360):
            slow = name == "lever with a hub" and degrees != 270  # half a minute each
            yield pytest.param(name, degrees, id=f"{name}-{degrees}", marks=[pytest.mark.slow] if slow else [])


@pytest.mark.parametrize("name, degrees", list(touching()))
def test_bodies_on_or_across_the_axis(name, degrees):
    body = TOUCHING[name]()
    motion = RevolveMotion(Axis.Z, degrees)
    result = swept_volume(body, motion)
    fx.assert_covers(result.solid, body, motion)
    if name == "box across the axis" and degrees == 360:
        assert result.solid.volume == pytest.approx(math.pi * (7**2 + 3**2) * 8, rel=1e-9)


ROUND = {
    "cylinder": lambda: Cylinder(5, 10).solid(),
    "cone": lambda: Cone(5, 2, 8).solid(),
    "torus": lambda: Torus(10, 3).solid(),
    "sphere": lambda: Sphere(6).solid(),
    "revolved profile with fillets": lambda: (fillet(Cylinder(8, 6).edges(), 1) - Cylinder(3, 6)).solid(),
}


@pytest.mark.parametrize("degrees", [90, 360])
@pytest.mark.parametrize("name", ROUND)
def test_bodies_of_revolution_about_the_axis_give_back_themselves(name, degrees):
    body = ROUND[name]()
    result = revolve(body, degrees)
    assert result.solid.volume == pytest.approx(body.volume, rel=1e-9)
    assert len(result.solid.faces()) == len(body.faces())


@pytest.mark.parametrize("name", ROUND)
def test_an_axis_a_hair_off_is_snapped(name):
    body = ROUND[name]()
    result = revolve(body, 90, Axis((1e-9, -1e-9, 0), (1e-10, 0, 1)))
    assert result.solid.volume == pytest.approx(body.volume, rel=1e-9)
    assert len(result.solid.faces()) == len(body.faces())


# --- where the axis passes through the surface at a point
PIERCED = {
    "pin across the axis": lambda: (Rot(0, 90, 0) * Cylinder(3, 30)).solid(),
    "tilted cone through the axis": lambda: (Rot(20, 0, 0) * Cone(5, 0, 10)).solid(),
    "sphere across the axis": lambda: (Pos(3, 0, 0) * Sphere(5)).solid(),
}


@pytest.mark.parametrize("name", PIERCED)
def test_full_turns_work_where_the_axis_passes_through_the_surface(name):
    body = PIERCED[name]()
    motion = RevolveMotion(Axis.Z, 360)
    result = swept_volume(body, motion)
    fx.assert_covers(result.solid, body, motion)
    if name == "sphere across the axis":  # by Pappus: the disc of radius 5 around r = 3, without what lies beyond the axis
        assert result.solid.volume == pytest.approx(1537.7403278, rel=1e-8)


def test_a_filleted_box_beside_the_axis():
    body = (Pos(20, 0, 0) * fx.filleted_box()).solid()
    motion = RevolveMotion(Axis.Z, 90)
    fx.assert_covers(swept_volume(body, motion).solid, body, motion)


def filleted_lever():
    """The lever of the README's picture: an arm with a rounded tip, and a hub with a hole that the axis runs through."""
    lever = Pos(15, 0, 0) * Box(30, 6, 4) + Cylinder(5, 8) - Cylinder(2, 8)
    return fillet(lever.edges().filter_by(Axis.Z).group_by(Axis.X)[-1], 2.5).solid()


def test_a_filleted_lever_by_any_angle():
    """Partial turns of this lever failed at 120, 200, 270 and 359 degrees. The arcs at the top of the fillets drew
    walls that OCCT made surfaces of revolution: flat, but not planes, so a Boolean couldn't join them with the planar
    walls of the flat tip lying on them. As long as neither end reaches the start, each further degree adds the same
    ring: the arm, 4 high, from r = 5 to the farthest point of the fillets."""
    body = filleted_lever()
    small, large = revolve(body, 120).solid, revolve(body, 270).solid
    for result in (small, large):
        fx.assert_valid_solid(result)
        flat = [f for f in result.faces() if f.bounding_box().size.Z < 1e-9]
        assert flat and all(f.geom_type == GeomType.PLANE for f in flat)
    reach = math.hypot(27.5, 0.5) + 2.5
    assert large.volume - small.volume == pytest.approx(math.radians(150) * 4 * (reach**2 - 5**2) / 2, rel=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("degrees", [200, 359])
def test_a_filleted_lever_is_right_everywhere(degrees):
    body = filleted_lever()
    motion = RevolveMotion(Axis.Z, degrees)
    fx.assert_covers(swept_volume(body, motion).solid, body, motion)


ZERO = r"-?0\.000"
FIRST_PIERCED = {  # where the error says the axis passes through the surface: the lowest such point
    "pin across the axis": rf"\({ZERO}, {ZERO}, -3\.000\)",
    "tilted cone through the axis": rf"\({ZERO}, {ZERO}, -?\d+\.\d{{3}}\)",
    "sphere across the axis": rf"\({ZERO}, {ZERO}, -4\.000\)",
}


@pytest.mark.xfail(strict=True, raises=SweepError, reason="partial turns of bodies whose surface the axis passes through (0.1.0)")
@pytest.mark.parametrize("name", PIERCED)
def test_known_failures(name):
    """0.1.0 can't do these: Booleans fail where walls meet the body only at the axis, and BRepAlgoAPI_Check aborts on
    the sphere's result. When one starts to work, its test fails: then make it a normal one."""
    body = PIERCED[name]()
    motion = RevolveMotion(Axis.Z, 90)
    try:
        result = swept_volume(body, motion)
    except SweepError as problem:
        assert re.search(rf"the axis passes through the body's surface at {FIRST_PIERCED[name]}.*revolution_arc=360", str(problem), re.S), problem
        raise
    fx.assert_covers(result.solid, body, motion)


# --- the public function
def test_solid_revolve():
    body = off_axis_box()
    result = solid_revolve(body, Axis.Z, 90)
    assert isinstance(result, Part) and result.volume == pytest.approx(box_volume(10, 20, 3, 8, 90), rel=1e-9)
    assert len(body.faces()) == 6 and body.volume == pytest.approx(480)
    assert solid_revolve(body).volume == pytest.approx(box_volume(10, 20, 3, 8, 360), rel=1e-9)  # a full turn about Z

    shaft = Cylinder(15, 10)
    groove = shaft - solid_revolve(Pos(15, 0, 0) * Sphere(2))  # half of a torus, by Pappus
    inside = 2 * math.pi * (15 - 8 / (3 * math.pi)) * (math.pi * 4 / 2)
    assert groove.volume == pytest.approx(shaft.volume - inside, rel=1e-8)


def test_solid_revolve_of_several_solids():
    two = Part([(Pos(10, 0, 0) * Box(4, 4, 4)).solid(), (Pos(-10, 0, 0) * Box(4, 4, 4)).solid()])
    ring = solid_revolve(two, Axis.Z, 180)  # each makes half of it
    assert len(ring.solids()) == 1 and ring.volume == pytest.approx(box_volume(8, 12, 2, 4, 360), rel=1e-9)


@pytest.mark.parametrize(
    "call, error, message",
    [
        (lambda: solid_revolve(Box(1, 1, 1).faces()[0]), ValueError, "no solid"),
        (lambda: solid_revolve(Box(1, 1, 1), Axis.Z, 0), ValueError, "between -360 and 360"),
        (lambda: solid_revolve(Box(1, 1, 1), Axis.Z, 361), ValueError, "between -360 and 360"),
        (lambda: solid_revolve(Box(1, 1, 1), (0, 0, 1)), TypeError, "must be a build123d Axis"),
        (lambda: solid_revolve(Box(1, 1, 1), Axis.Z, 90, 1e-3), TypeError, "positional"),  # options by name only: mode= may come
    ],
)
def test_clear_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


# --- the catalogue
AXES = {
    "beside": Axis((30, 0, 0), (0, 1, 0)),
    "skew": Axis((-25, 5, 0), (0.3, 0.2, 1)),
}


FAILS = {  # partial turns that raise a SweepError in 0.1.0. When one starts to work, its test fails: then remove it here
    ("tombstone", "skew"): "test points missing, then the cell method gives up: a face of the body can't be meshed",
    ("step_round_trip", "skew"): "test points missing, then the cell method gives up: a face of the body can't be meshed",
    ("filleted_box", "skew"): "faces that cross (BRepAlgoAPI_Check)",
    ("plate_with_holes", "beside"): "gaps and test points missing",
    ("torus", "skew"): "runs out of time in the cell method",  # not strict: on a faster machine it may finish
}


def catalogue():
    for name in fx.BODIES:
        for axis in AXES:
            for degrees in (75, 360):
                reason = FAILS.get((name, axis)) if degrees < 360 else None
                marks = [pytest.mark.xfail(strict=name != "torus", raises=SweepError, reason=reason)] if reason else []
                yield pytest.param(name, axis, degrees, id=f"{name}-{axis}-{degrees}", marks=marks)


@pytest.mark.slow
@pytest.mark.parametrize("name, axis, degrees", list(catalogue()))
def test_catalogue(name, axis, degrees):
    body = fx.BODIES[name]()
    motion = RevolveMotion(AXES[axis], degrees)
    fx.assert_covers(swept_volume(body, motion).solid, body, motion)
