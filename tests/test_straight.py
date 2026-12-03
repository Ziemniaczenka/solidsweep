"""Straight sweeps: T-A1 to T-A7, and the cases that broke on the way there."""

import math

import fixtures as fx
import numpy as np
import pytest
from build123d import *
from OCP.TopAbs import TopAbs_FACE

from solidsweep import LinearMotion, PathMotion, SweepError, solid_sweep, swept_volume
from solidsweep.engine.assemble import cancel_pairs, problem_with, self_intersections, solid_from_faces
from solidsweep.engine.boolean import fuse
from solidsweep.engine.straight import StraightPointTest
from solidsweep.geom.measure import volume
from solidsweep.geom.prepare import prepare
from solidsweep.geom.topo import unique
from solidsweep.oracle import SweptOracle, boundary_check, mc_compare
from solidsweep.oracle.montecarlo import surface_points

TOLERANCE = 1e-4


def sweep(body, vector) -> Solid:
    """Sweep, and check what every result must fulfil."""
    result = swept_volume(body, LinearMotion(vector))
    solid = fx.assert_valid_solid(result.solid)
    assert self_intersections(solid.wrapped) is None
    # Step 1 of the engine cuts closed faces in two, so the faces are counted after it. This matters only for the
    # NURBS blob: its freeform side can't be joined again afterwards
    assert len(solid.faces()) <= 3 * len(unique(prepare(body), TopAbs_FACE))
    assert result.report.fit_error < 1e-6
    return solid


def compare(body, vector, solid, n=20_000):
    """Monte Carlo and boundary check against the definition of the swept volume."""
    motion = LinearMotion(vector)
    oracle = SweptOracle(body, motion)
    found = mc_compare(solid, motion, body, n, TOLERANCE, oracle=oracle)
    assert found.mismatch < 0.002
    assert abs(volume(solid.wrapped) - found.volume) < 3 * found.sigma
    assert boundary_check(solid, motion, body, 2000, oracle=oracle).max() < 10 * TOLERANCE


# --- T-A1 to T-A4: the volume is known. For convex bodies: V0 + length * area of the shadow along the move
@pytest.mark.parametrize("vector", fx.VECTORS)
def test_a1_box(vector):
    x, y, z = vector
    solid = sweep(fx.box(), vector)
    assert volume(solid.wrapped) == pytest.approx(20 * 10 * 5 + 10 * 5 * x + 20 * 5 * y + 20 * 10 * z, rel=1e-6)
    compare(fx.box(), vector, solid)


@pytest.mark.parametrize("degrees", [0, 90, 37])
def test_a2_cylinder(degrees):
    """`degrees` between the move and the cylinder's axis."""
    a, length, r, h = math.radians(degrees), 12, 5, 20
    vector = (length * math.sin(a) * 0.6, length * math.sin(a) * 0.8, length * math.cos(a))
    solid = sweep(fx.cylinder(), vector)
    shadow = 2 * r * h * math.sin(a) + math.pi * r**2 * math.cos(a)
    assert volume(solid.wrapped) == pytest.approx(math.pi * r**2 * h + length * shadow, rel=1e-6)
    compare(fx.cylinder(), vector, solid)


def test_a3_sphere():
    solid = sweep(fx.sphere(), (7, 5, 3))
    assert volume(solid.wrapped) == pytest.approx(4 / 3 * math.pi * 125 + math.pi * 25 * math.sqrt(83), rel=1e-6)
    assert len(solid.faces()) == 3  # half sphere, cylinder, half sphere
    compare(fx.sphere(), (7, 5, 3), solid)


def test_a4_tombstone_along_its_hole():
    solid = sweep(fx.tombstone(), (0, 0, 10))
    assert volume(solid.wrapped) == pytest.approx((fx.TOMBSTONE_PROFILE - fx.TOMBSTONE_HOLE) * 15, rel=1e-6)
    assert not solid.is_inside((-3, -1, 7))  # in the hole, which survives
    compare(fx.tombstone(), (0, 0, 10), solid)


# --- T-A5 to T-A7: compared with the oracle
@pytest.mark.parametrize(
    "name, vector",
    [
        pytest.param("tombstone", (10, 0, 0), id="T-A5"),
        pytest.param("l_shape", (10, 10, 0), id="T-A6"),
        *(pytest.param(n, (7, 5, 3), id=f"T-A7 {n}") for n in ("filleted_box", "plate_with_holes", "cavity_box", "nurbs_blob", "step_round_trip")),
    ],
)
def test_a5_to_a7(name, vector):
    body = fx.BODIES[name]()
    compare(body, vector, sweep(body, vector))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tombstone", "l_shape", "filleted_box", "plate_with_holes", "cavity_box", "nurbs_blob", "step_round_trip"])
def test_many_points(name):
    body = fx.BODIES[name]()
    compare(body, (7, 5, 3), sweep(body, (7, 5, 3)), n=200_000)


# --- cases beyond the catalogue
def u_shape():
    return (Box(20, 10, 10) - Pos(0, 0, 3) * Box(8, 10, 10)).solid()


def post_on_a_plate():
    """The fillet runs out into the plate: all along that circle the surface slides when the post moves sideways."""
    stand = (Align.CENTER, Align.CENTER, Align.MIN)
    post = Box(16, 12, 2, align=stand) + Pos(0, 0, 2) * Cylinder(2, 6, align=stand)
    return fillet(post.edges().filter_by(GeomType.CIRCLE).group_by(Axis.Z)[1], 1).solid()


def tapered_and_filleted():
    """Its corners are pieces of spheres whose silhouette lies exactly on their border."""
    return fillet(extrude(Rectangle(10, 8), 5, taper=12).edges(), 0.8).solid()


@pytest.mark.parametrize(
    "make, vector",
    [
        pytest.param(u_shape, (5, 0, 0), id="wall slides along the floor"),
        pytest.param(u_shape, (8, 0, 0), id="exactly as far as the gap"),
        pytest.param(u_shape, (12, 0, 0), id="into the other leg"),
        pytest.param(post_on_a_plate, (6, 0, 0), id="post sideways"),
        pytest.param(post_on_a_plate, (5, 2.3, 3.1), id="post skew"),
        pytest.param(tapered_and_filleted, (6, 0, 0), id="silhouette on a border"),
        pytest.param(fx.filleted_box, (1, 2, -5), id="prisms OCCT builds inside out"),
        pytest.param(fx.torus, (10, 0, 0), id="torus: silhouettes that cross"),
        pytest.param(fx.cavity_box, (3, 2, 1), id="cavity survives"),
        pytest.param(fx.circle_to_square, (10, 10, 0), id="flat walls OCCT builds the wrong way round"),
    ],
)
def test_difficult(make, vector):
    body = make()
    result = swept_volume(body, LinearMotion(vector))
    fx.assert_valid_solid(result.solid)
    compare(body, vector, result.solid)


@pytest.mark.parametrize("vector", [(-2.091, -7.424, -0.56), (1.545, 2.871, -0.792), (0.087, -10.059, -1.219), (3, 4, 0.01), (0, 5, 1e-3)])
def test_sphere_with_a_silhouette_close_to_its_pole(vector):
    """There the silhouette's angle u turns by 180 degrees within a fraction of a millimetre."""
    solid = swept_volume(fx.sphere(), LinearMotion(vector)).solid
    length = np.linalg.norm(vector)
    assert volume(solid.wrapped) == pytest.approx(4 / 3 * math.pi * 125 + math.pi * 25 * length, rel=1e-6)
    points = surface_points(solid, 2000)
    along = np.clip(points @ vector / length**2, 0, 1)
    assert abs(np.linalg.norm(points - along[:, None] * vector, axis=1) - 5).max() < 1e-6


@pytest.mark.parametrize("name, tiny", [*((n, t) for n in ("sphere", "cylinder") for t in (1e-1, 1e-3, 1e-5, 1e-12)), ("filleted_box", 1e-3), ("filleted_box", 1e-12)])
def test_almost_along_an_axis(name, tiny):
    """Rounding makes (0, 5, 1e-12) of (0, 5, 0). Silhouettes then run almost along edges and through poles."""
    body, motion = fx.BODIES[name](), LinearMotion((tiny, 5, -0.3 * tiny))
    solid = fx.assert_valid_solid(swept_volume(body, motion).solid)
    exact = volume(swept_volume(body, LinearMotion((0, 5, 0))).solid.wrapped)
    assert volume(solid.wrapped) == pytest.approx(exact, abs=200 * tiny + 0.01)
    assert boundary_check(solid, motion, body, 1000).max() < TOLERANCE


@pytest.mark.xfail(raises=SweepError, strict=True, reason="two silhouettes almost cross right on an edge")
def test_ring_moved_almost_in_its_plane():
    swept_volume(fx.torus(), LinearMotion((0.001, 5, -0.0003)))


def test_test_points_on_the_boundary_do_not_count():
    """0.001 mm beside one face can be exactly on the next one: neither inside nor outside."""
    swept_volume(fx.circle_to_square(), LinearMotion((0, 7.416, 0)), method="fuse")


def test_cavity_survives():
    solid = sweep(fx.cavity_box(), (3, 2, 1))
    assert len(solid.shells()) == 2
    outside = 20**3 + 400 * (3 + 2 + 1)
    assert volume(solid.wrapped) == pytest.approx(outside - 7 * 8 * 9, rel=1e-9)


@pytest.mark.parametrize("vector", [(0, 20, 0), (0, 10, 5), (3, -8, 6), (0.626, -1.73, -1.367), (13.147, 0, 0)])
def test_real_part(vector):
    body = fx.ffc_guide()
    solid = fx.assert_valid_solid(swept_volume(body, LinearMotion(vector)).solid)
    motion = LinearMotion(vector)
    oracle = SweptOracle(body, motion)
    assert mc_compare(solid, motion, body, oracle=oracle).mismatch < 0.002
    assert boundary_check(solid, motion, body, 1000, oracle=oracle).max() < 10 * TOLERANCE


# --- the checks themselves must notice mistakes
def test_crossing_shell_is_rejected():
    """A shell that slides along itself: BRepCheck calls it valid, BRepAlgoAPI_Check doesn't."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    from solidsweep.geom.topo import compound

    body = u_shape()
    faces = unique(body.wrapped, TopAbs_FACE)
    front = [f.wrapped for f in body.faces() if f.normal_at().X > 0.5]
    prism = BRepPrimAPI_MakePrism(compound(front), gp_Vec(5, 0, 0), False, True).Shape()
    glued = solid_from_faces(cancel_pairs([*faces, *(f.wrapped for s in Compound(prism).solids() for f in s.faces())]))
    assert BRepCheck_Analyzer(glued).IsValid()
    assert "SelfIntersect" in problem_with(glued, StraightPointTest(body, np.array([5.0, 0, 0])), 1e-3)


def test_wrong_shape_is_rejected():
    covered = StraightPointTest(fx.box(), np.array([10.0, 0, 0]))
    right, short, long = ((Pos(x / 2, 0, 0) * Box(20 + x, 10, 5)).solid().wrapped for x in (10, 9.9, 10.1))
    assert problem_with(right, covered, 1e-3) is None
    assert "missing" in problem_with(short, covered, 1e-3)
    assert "too much" in problem_with(long, covered, 1e-3)


def test_a_boolean_that_takes_too_long_is_stopped():
    """OCCT's fuse can run forever, and can't be interrupted. So it runs in a process that ends itself."""
    solids = [Box(10, 10, 10).solid().wrapped, (Pos(5, 3, 2) * Box(10, 10, 10)).solid().wrapped]
    with pytest.raises(SweepError, match="longer than"):
        fuse(solids, 1e-4, limit=1e-4)
    result = fuse(solids, 1e-4)  # the next one gets a new process
    assert volume(result) == pytest.approx(2000 - 5 * 7 * 8)


# --- the public function, as far as it goes
def test_solid_sweep():
    box = Box(20, 10, 5)
    before = box.volume
    result = solid_sweep(box, (10, 0, 0))
    assert isinstance(result, Part) and result.volume == pytest.approx(1500)
    assert box.volume == before and len(box.faces()) == 6
    assert tuple(result.bounding_box().min) == pytest.approx((-10, -5, -2.5), abs=1e-5)
    assert solid_sweep(box, Line((3, 3, 3), (13, 3, 3))).volume == pytest.approx(1500)  # only its direction and length count
    assert (Box(60, 20, 5) - solid_sweep(box, (10, 0, 0))).volume == pytest.approx(60 * 20 * 5 - 1500)


def test_solid_sweep_of_several_solids():
    two = Part([Box(4, 4, 4).solid(), (Pos(8, 0, 0) * Box(4, 4, 4)).solid()])
    assert solid_sweep(two, (2, 0, 0)).volume == pytest.approx(2 * 6 * 16)  # still apart
    joined = solid_sweep(two, (6, 0, 0))
    assert len(joined.solids()) == 1 and joined.volume == pytest.approx(18 * 16)


def test_clean_false_keeps_the_cuts():
    assert len(solid_sweep(fx.box(), (10, 0, 0), clean=False).faces()) == 10
    assert len(solid_sweep(fx.box(), (10, 0, 0)).faces()) == 6


@pytest.mark.parametrize(
    "call, error, message",
    [
        (lambda: solid_sweep(Box(1, 1, 1), (0, 0, 0)), ValueError, "no length"),
        (lambda: solid_sweep(Box(1, 1, 1).faces()[0], (1, 0, 0)), ValueError, "no solid"),
        (lambda: solid_sweep(Box(1, 1, 1), (1, 0, 0), tolerance=0), ValueError, "tolerance"),
        (lambda: solid_sweep(Box(1, 1, 1), fx.quarter_arc()), NotImplementedError, "only straight"),
    ],
)
def test_clear_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


# --- T-F10 and T-F11, for later: on curved paths the envelope can fold. At first that should give a clear error
@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="curved paths aren't there yet")
@pytest.mark.parametrize(
    "make, path",
    [
        pytest.param(lambda: Sphere(10).solid(), fx.tight_arc, id="T-F10 sphere r 10 on an arc R 8"),
        pytest.param(fx.crowned_block, fx.spline_through_r50, id="T-F11 face r 50 on a spline through R 50"),
    ],
)
def test_fold_is_reported(make, path):
    with pytest.raises(SweepError, match="fold"):
        swept_volume(make(), PathMotion(path()))
