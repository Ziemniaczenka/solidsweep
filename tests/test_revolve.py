"""Turns about a fixed axis: partial ones with the straight method, full ones from the outline around the axis."""

import math
import re

import fixtures as fx
import numpy as np
import pytest
from build123d import *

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


@pytest.mark.parametrize("name, degrees", touching())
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


# --- the catalogue
AXES = {
    "beside": Axis((30, 0, 0), (0, 1, 0)),
    "skew": Axis((-25, 5, 0), (0.3, 0.2, 1)),
}


@pytest.mark.slow
@pytest.mark.parametrize("degrees", [75, 360])
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("name", fx.BODIES)
def test_catalogue(name, axis, degrees):
    body = fx.BODIES[name]()
    motion = RevolveMotion(AXES[axis], degrees)
    fx.assert_covers(swept_volume(body, motion).solid, body, motion)
