"""Motions, checked against the path and against finite differences of their own poses."""

import math

import fixtures as fx
import numpy as np
import pytest
from build123d import *

from solidsweep.motion import (
    LinearMotion,
    Motion,
    MotionKind,
    PathMotion,
    RevolveMotion,
    SweepOrientation,
    angles,
    gizmo_axes,
    keyframes,
)
from solidsweep.motion.rotations import about, rotation_angle

FIXED, FOLLOW = SweepOrientation.FIXED, SweepOrientation.FOLLOW
T = np.linspace(0, 1, 301)


def cases():
    for name, make in fx.PATHS.items():
        yield pytest.param(lambda m=make: PathMotion(m()), id=f"{name}-fixed")
        yield pytest.param(lambda m=make: PathMotion(m(), FOLLOW), id=f"{name}-follow")
        yield pytest.param(lambda m=make: PathMotion(m(), FOLLOW, twist=200), id=f"{name}-twist")
        yield pytest.param(
            lambda m=make: PathMotion(m(), rotation=angles(x=lambda s: 80 * s**2, y=lambda s: 50 * math.sin(3 * s)), anchor=(3, 4, 5)),
            id=f"{name}-law",
        )
    yield pytest.param(lambda: LinearMotion((7, 5, 3)), id="vector")
    yield pytest.param(lambda: LinearMotion((7, 5, 3), twist=90, anchor=(1, 2, 3)), id="vector-twist")
    yield pytest.param(lambda: PathMotion(fx.helix(), FOLLOW, frame_method=FrameMethod.FRENET), id="frenet")
    yield pytest.param(lambda: PathMotion(fx.spline_3d(), FOLLOW, up=(0, 0, 1)), id="up")
    yield pytest.param(lambda: PathMotion(fx.planar_spline(), FOLLOW, guide=Pos(0, 0, 10) * fx.planar_spline()), id="guide")
    yield pytest.param(lambda: PathMotion(fx.quarter_arc(), rotation=keyframes([(0, 0), (0.5, 30), (1, 90)], axis="Z")), id="keyframes")


H = 2e-5


def assert_velocity_is_right(motion, t):
    """body_velocity() against central differences of the trajectories of a few body points."""
    x = np.array([[0, 0, 0], [20, 0, 0], [5, -12, 7.0]])
    (ra, da), (rb, db), (r, _) = motion.poses(t - H), motion.poses(t + H), motion.poses(t)
    world = (np.einsum("nij,pj->npi", rb, x) + db[:, None] - np.einsum("nij,pj->npi", ra, x) - da[:, None]) / (2 * H)
    omega, v = motion.body_velocity(t)
    body = np.cross(omega[:, None], x) + v[:, None]
    error = np.linalg.norm(np.einsum("nij,npj->npi", r, body) - world, axis=-1)
    assert error.max() < 1e-6 * np.linalg.norm(world, axis=-1).max()


@pytest.mark.parametrize("make", list(cases()))
def test_every_motion(make):
    motion = make()
    assert isinstance(motion, Motion)
    rotation, shift = motion.poses(T)

    assert np.allclose(rotation[0], np.eye(3), atol=1e-12) and np.allclose(shift[0], 0, atol=1e-12)  # g(0) = 1
    assert abs(rotation @ np.swapaxes(rotation, 1, 2) - np.eye(3)).max() < 1e-12
    assert np.allclose(np.linalg.det(rotation), 1)

    # velocity of body points against central differences of their trajectories, not over break points and path knots
    marks = motion.breakpoints()
    side = lambda t: (np.searchsorted(marks, t), np.searchsorted(motion.track.knots, motion.s_at(t)))
    t = T[1:-1]
    t = t[np.all([a == b for a, b in zip(side(t - 1.5 * H), side(t + 1.5 * H))], axis=0)]
    assert_velocity_is_right(motion, t)

    for b in motion.breakpoints():  # continuous
        (ra, rb), (da, db) = motion.poses(np.array([b - 1e-9, b + 1e-9]))
        assert abs(ra - rb).max() < 1e-6 and abs(da - db).max() < 1e-5


@pytest.mark.parametrize("name", fx.PATHS)
def test_positions_follow_the_path_by_length(name):
    path = fx.PATHS[name]()
    _, shift = PathMotion(path).poses(T)
    want = np.array([tuple(path.position_at(t)) for t in T])  # build123d also goes by length fraction
    assert abs(shift + want[0] - want).max() < 1e-9 * path.length


def test_kinds():
    assert LinearMotion((1, 2, 3)).kind == MotionKind.STRAIGHT
    assert PathMotion(Line((0, 0), (10, 0))).kind == MotionKind.STRAIGHT
    assert PathMotion(Polyline((0, 0), (10, 0), (25, 0))).kind == MotionKind.STRAIGHT
    assert PathMotion(Line((0, 0), (10, 0)), FOLLOW).kind == MotionKind.STRAIGHT
    assert PathMotion(fx.quarter_arc()).kind == MotionKind.TRANSLATION
    assert PathMotion(fx.quarter_arc(), FOLLOW).kind == MotionKind.GENERAL
    assert LinearMotion((1, 2, 3), twist=10).kind == MotionKind.GENERAL


@pytest.mark.parametrize("name", ["quarter_arc", "s_curve", "planar_spline", "helix", "spline_3d", "circle"])
def test_rotation_minimising_frame_does_not_spin(name):
    motion = PathMotion(fx.PATHS[name](), FOLLOW)
    h = 1e-5
    t = T[np.abs(T[:, None] - np.array([0, *motion.breakpoints(), 1])).min(axis=1) > 2 * h]
    rate = (motion.poses(t + h)[0] - motion.poses(t - h)[0]) / (2 * h) @ np.swapaxes(motion.poses(t)[0], 1, 2)
    spin = np.stack([rate[:, 2, 1] - rate[:, 1, 2], rate[:, 0, 2] - rate[:, 2, 0], rate[:, 1, 0] - rate[:, 0, 1]], -1) / 2
    tangent = motion.track.evaluate(t, motion.track.piece_of(t))[1]
    assert abs((spin * tangent).sum(-1)).max() < 1e-6 * np.linalg.norm(spin, axis=-1).max()


def test_follow_keeps_gizmo_z_on_the_tangent():
    path = fx.helix()
    motion = PathMotion(path, FOLLOW, twist=lambda s: 100 * s**2)
    z = motion.poses(T)[0] @ motion.axes[:, 2]
    assert abs(z - np.array([tuple(path.tangent_at(t)) for t in T])).max() < 1e-9


def test_full_circle_is_a_revolve():
    rotation, shift = PathMotion(fx.circle(), FOLLOW).poses(T)
    assert abs(rotation - about(np.array([0, 0, 1.0]), 2 * np.pi * T)).max() < 1e-8
    assert abs(shift).max() < 1e-6


def test_twist_is_exact():
    motion = LinearMotion((0, 0, 20), twist=90)
    assert abs(motion.poses(T)[0] - about(np.array([0, 0, 1.0]), np.pi / 2 * T)).max() < 1e-12

    path, twist = fx.planar_spline(), lambda s: 170 * s**2
    plain, twisted = PathMotion(path, FOLLOW).poses(T)[0], PathMotion(path, FOLLOW, twist=twist).poses(T)[0]
    assert abs(rotation_angle(plain, twisted) - np.radians(twist(T))).max() < 1e-9
    by_law = PathMotion(path, FOLLOW, rotation=angles(z=twist)).poses(T)[0]  # the same thing, said differently
    assert abs(by_law - twisted).max() < 1e-12


def test_law_is_reproduced_and_starts_where_the_body_is():
    law = lambda s: Rotation(30 + 60 * s, 20 * s, 0)
    matrix = lambda r: np.array([[r.wrapped.Transformation().Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    motion = PathMotion(fx.planar_spline(), rotation=law, anchor=(1, 2, 3))
    want = np.stack([matrix(law(0)).T @ matrix(law(t)) for t in T])
    assert abs(motion.poses(T)[0] - want).max() < 1e-12
    quaternion = lambda s: np.array([np.sin(s / 2), 0, 0, np.cos(s / 2)])
    assert abs(PathMotion(fx.planar_spline(), rotation=quaternion).poses(T)[0] - about(np.array([1.0, 0, 0]), T)).max() < 1e-12


@pytest.mark.parametrize("order", ["XYZ", "ZYX"])
def test_angles_equals_gizmo_axes(order):
    law = angles(x=lambda s: 90 * s, y=lambda s: 90 * s, order=order)
    twin = gizmo_axes(x_dir=lambda s: tuple(law(s)[:, 0]), z_dir=lambda s: tuple(law(s)[:, 2]))
    a, b = (LinearMotion((30, 0, 0), rotation=f).poses(T) for f in (law, twin))
    assert abs(a[0] - b[0]).max() < 1e-12 and abs(a[1] - b[1]).max() < 1e-12


def test_angles_default_order_is_build123ds():
    r = Rotation(10, 20, 30).wrapped.Transformation()
    assert np.allclose(angles(10, 20, 30)(0), [[r.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])


def test_anchor():
    path, body = fx.quarter_arc(), fx.box()
    start = path @ 0
    point = PathMotion(path, anchor=(10, 5, 2.5))
    assert tuple(point.placement.position) == pytest.approx(tuple(start - Vector(10, 5, 2.5)))
    assert PathMotion(path).placement.position.length == 0

    gizmo = Location((10, 5, 2.5), (0, 90, 0))  # gizmo Z along the body's X
    follow = PathMotion(path, FOLLOW, anchor=gizmo)
    moved = follow.placement * gizmo
    assert tuple(moved.position) == pytest.approx(tuple(start))
    assert tuple(Plane(moved).z_dir) == pytest.approx(tuple(path % 0), abs=1e-12)
    assert body.moved(follow.placement).volume == pytest.approx(body.volume)

    linear = LinearMotion((30, 0, 0), rotation=angles(x=lambda s: 90 * s), anchor=(1, 2, 3))
    assert linear.placement.position.length == pytest.approx(0)  # a vector starts at the anchor: nothing moves
    assert tuple((linear.location(1) * Pos(1, 2, 3)).position) == pytest.approx((31, 2, 3))


def test_corner_under_follow_turns_about_the_corner_point():
    motion = PathMotion(fx.corner_polyline(), FOLLOW)
    a, b = motion.breakpoints()
    rotation, shift = motion.poses(np.linspace(a, b, 21))
    assert abs(rotation @ motion.origin + shift - [30, 0, 0]).max() < 1e-12
    assert rotation_angle(rotation[0], rotation[-1]) == pytest.approx(np.pi / 2)
    assert list(motion.s_at(np.array([a, (a + b) / 2, b]))) == pytest.approx([0.5] * 3)
    assert PathMotion(fx.corner_polyline()).breakpoints() == pytest.approx([0.5])


def test_velocity_at_a_corner_depends_on_the_side():
    motion = PathMotion(fx.corner_polyline())
    before, after = (motion.body_velocity(np.array([0.5]), within)[1][0] for within in ((0, 0.5), (0.5, 1)))
    assert before == pytest.approx([60, 0, 0]) and after == pytest.approx([0, 60, 0])


def test_turning():
    assert PathMotion(fx.quarter_arc()).turning(0, 1) == pytest.approx(np.pi / 2)
    assert PathMotion(fx.s_curve()).turning(0, 1) == pytest.approx(np.pi)
    assert PathMotion(fx.quarter_arc(), FOLLOW).turning(0.5, 1) == pytest.approx(np.pi / 4)
    assert LinearMotion((1, 0, 0), twist=90).turning(0, 1) == pytest.approx(np.pi / 2)
    assert PathMotion(fx.corner_polyline()).turning(0, 1) == pytest.approx(0)


@pytest.mark.parametrize("degrees", [90, -135, 360])
def test_revolve_motion(degrees):
    axis = Axis((3, -2, 1), (1, 2, 2))
    motion = RevolveMotion(axis, degrees)
    assert isinstance(motion, Motion) and motion.kind == MotionKind.ROTATION and motion.full == (degrees == 360)
    rotation, shift = motion.poses(T)
    assert np.allclose(rotation[0], np.eye(3), atol=1e-12) and np.allclose(shift[0], 0, atol=1e-12)
    assert abs(rotation - about(np.array(tuple(axis.direction)), np.radians(degrees) * T)).max() < 1e-12
    assert_velocity_is_right(motion, T[1:-1])

    on_axis = np.array([tuple(axis.position + k * axis.direction) for k in (-5, 0, 7)])  # stays put
    assert abs(np.einsum("nij,pj->npi", rotation, on_axis) + shift[:, None] - on_axis).max() < 1e-12
    x = Vector(5, -12, 7)  # turns the way build123d turns shapes. Vector.rotate() would turn about a parallel axis through the origin
    for t in (0.3, 1.0):
        want = np.array(tuple(Vertex(x).rotate(axis, degrees * t).center()))
        rotation, shift = motion.poses(np.array([t]))
        assert abs(rotation[0] @ tuple(x) + shift[0] - want).max() < 1e-12
        assert abs(np.array(tuple((motion.location(t) * Location(x)).position)) - want).max() < 1e-12


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: LinearMotion((0, 0, 0)), "no length"),
        (lambda: PathMotion(fx.quarter_arc(), twist=90), "twist needs"),
        (lambda: PathMotion(fx.quarter_arc(), rotation=lambda s: np.full((3, 3), np.nan)), "isn't finite"),
        (lambda: PathMotion(fx.quarter_arc(), rotation=lambda s: 2 * np.eye(3)), "must return a Rotation"),
        (lambda: PathMotion(fx.quarter_arc(), rotation=gizmo_axes((1, 0, 0), (2, 0, 0))), "parallel"),
        (lambda: PathMotion(fx.quarter_arc(), rotation=angles(x=lambda s: 40 * (s > 0.3))), "jumps at s = 0.3"),
        (lambda: PathMotion(fx.s_curve(), FOLLOW, frame_method=FrameMethod.FRENET), "FRENET frame flips"),
        (lambda: PathMotion(fx.planar_spline(), FOLLOW, frame_method=FrameMethod.FRENET), "FRENET"),
        (lambda: PathMotion(Line((0, 0, 0), (0, 0, 9)), FOLLOW, up=(0, 0, 1)), "parallel to `up`"),
        (lambda: angles(order="XXZ"), "order"),
        (lambda: RevolveMotion(Axis.Z, 0), "between -360 and 360"),
        (lambda: RevolveMotion(Axis.Z, -400), "between -360 and 360"),
    ],
)
def test_clear_errors(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_revolve_needs_an_axis():
    with pytest.raises(TypeError, match="must be a build123d Axis"):
        RevolveMotion((0, 0, 1), 90)
