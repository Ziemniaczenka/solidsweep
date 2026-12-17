"""Straight sweeps: T-A1 to T-A7, and the cases that broke on the way there."""

import math

import numpy as np
import pytest
from build123d import *
from OCP.BRep import BRep_Builder
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCP.TopoDS import TopoDS

import fixtures as fx
from solidsweep import LinearMotion, SweepError, solid_sweep, swept_volume
from solidsweep.engine.assemble import GAP, PointCheck, cancel_pairs, problem_with, self_intersections, solid_from_faces
from solidsweep.engine.boolean import fuse
from solidsweep.engine.straight import StraightPointTest
from solidsweep.geom.measure import volume
from solidsweep.geom.prepare import prepare
from solidsweep.geom.topo import unique
from solidsweep.oracle import boundary_check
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
    assert result.report.fit_error <= 3 * TOLERANCE / 10  # curves are fitted to tolerance / 10. The tracer accepts 3 times that
    return solid


def compare(body, vector, solid, points=None):
    fx.assert_covers(solid, body, LinearMotion(vector), points)


# --- T-A1 to T-A4: the volume is known. For convex bodies: V0 + length * area of the shadow along the move
@pytest.mark.parametrize("vector", fx.VECTORS)
def test_a1_box(vector):
    x, y, z = vector
    solid = sweep(fx.box(), vector)
    assert volume(solid.wrapped) == pytest.approx(20 * 10 * 5 + 10 * 5 * x + 20 * 5 * y + 20 * 10 * z, rel=1e-6)
    compare(fx.box(), vector, solid)


@pytest.mark.parametrize("degrees", [37, *(pytest.param(d, marks=pytest.mark.slow) for d in (0, 90))])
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


def test_round_head_pin():
    """Convex: V0 + 10 * its shadow along X, a 4 x 6 rectangle with a half circle r 2."""
    solid = sweep(fx.round_head_pin(), (10, 0, 0))
    assert volume(solid.wrapped) == pytest.approx(24 * math.pi + 16 / 3 * math.pi + 10 * (24 + 2 * math.pi), rel=1e-6)
    compare(fx.round_head_pin(), (10, 0, 0), solid)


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
        pytest.param("filleted_box", (7, 5, 3), id="T-A7 filleted_box"),
        *(
            pytest.param(n, (7, 5, 3), id=f"T-A7 {n}", marks=pytest.mark.slow)
            for n in ("plate_with_holes", "cavity_box", "nurbs_blob", "step_round_trip")
        ),
    ],
)
def test_a5_to_a7(name, vector):
    body = fx.BODIES[name]()
    compare(body, vector, sweep(body, vector))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tombstone", "l_shape", "filleted_box", "plate_with_holes", "cavity_box", "nurbs_blob", "step_round_trip"])
def test_many_points(name):
    body = fx.BODIES[name]()
    compare(body, (7, 5, 3), sweep(body, (7, 5, 3)), points=200_000)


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
        pytest.param(u_shape, (5, 0, 0), id="wall slides along the floor", marks=pytest.mark.slow),
        pytest.param(u_shape, (8, 0, 0), id="exactly as far as the gap"),
        pytest.param(u_shape, (12, 0, 0), id="into the other leg", marks=pytest.mark.slow),
        pytest.param(post_on_a_plate, (6, 0, 0), id="post sideways"),
        pytest.param(post_on_a_plate, (5, 2.3, 3.1), id="post skew", marks=pytest.mark.slow),
        pytest.param(tapered_and_filleted, (6, 0, 0), id="silhouette on a border", marks=pytest.mark.slow),
        pytest.param(fx.filleted_box, (1, 2, -5), id="prisms OCCT builds inside out", marks=pytest.mark.slow),
        pytest.param(fx.torus, (10, 0, 0), id="torus: silhouettes that cross", marks=pytest.mark.slow),
        pytest.param(fx.cavity_box, (3, 2, 1), id="cavity survives", marks=pytest.mark.slow),
        pytest.param(fx.circle_to_square, (10, 10, 0), id="flat walls OCCT builds the wrong way round", marks=pytest.mark.slow),
    ],
)
def test_difficult(make, vector):
    body = make()
    result = swept_volume(body, LinearMotion(vector))
    fx.assert_valid_solid(result.solid)
    compare(body, vector, result.solid)


@pytest.mark.parametrize(
    "vector",
    [
        (-2.091, -7.424, -0.56),
        (0, 5, 1e-3),
        *(pytest.param(v, marks=pytest.mark.slow) for v in [(1.545, 2.871, -0.792), (0.087, -10.059, -1.219), (3, 4, 0.01)]),
    ],
)
def test_sphere_with_a_silhouette_close_to_its_pole(vector):
    """There the silhouette's angle u turns by 180 degrees within a fraction of a millimetre."""
    solid = swept_volume(fx.sphere(), LinearMotion(vector)).solid
    length = np.linalg.norm(vector)
    assert volume(solid.wrapped) == pytest.approx(4 / 3 * math.pi * 125 + math.pi * 25 * length, rel=1e-6)
    points = surface_points(solid, 2000)
    along = np.clip(points @ vector / length**2, 0, 1)
    assert abs(np.linalg.norm(points - along[:, None] * vector, axis=1) - 5).max() < 1e-6


@pytest.mark.parametrize(
    "name, tiny",
    [
        *(("sphere", 1e-3), ("cylinder", 1e-12)),
        *(
            pytest.param(n, t, marks=pytest.mark.slow)
            for n, t in [
                ("sphere", 1e-1),
                ("sphere", 1e-5),
                ("sphere", 1e-12),
                ("cylinder", 1e-1),
                ("cylinder", 1e-3),
                ("cylinder", 1e-5),
                ("filleted_box", 1e-3),
                ("filleted_box", 1e-12),
            ]
        ),
    ],
)
def test_almost_along_an_axis(name, tiny):
    """Rounding makes (0, 5, 1e-12) of (0, 5, 0). Silhouettes then run almost along edges and through poles."""
    body, motion = fx.BODIES[name](), LinearMotion((tiny, 5, -0.3 * tiny))
    solid = fx.assert_valid_solid(swept_volume(body, motion).solid)
    exact = volume(swept_volume(body, LinearMotion((0, 5, 0))).solid.wrapped)
    assert volume(solid.wrapped) == pytest.approx(exact, abs=200 * tiny + 0.01)
    assert boundary_check(solid, motion, body, 1000).max() < TOLERANCE


@pytest.mark.parametrize(
    "vector, method",
    [
        ((0.1, 5, -0.03), "fuse"),
        *(pytest.param(*c, marks=pytest.mark.slow) for c in [((0.1, 5, -0.03), "cells"), ((0.2, 5, -0.07), "fuse"), ((0.2, 5, -0.07), "cells")]),
    ],
)
def test_about_one_degree_off_an_axis(vector, method):
    """On curved paths this happens in almost every sweep of a filleted part. See test_silhouettes_never_run_back()"""
    solid = fx.assert_valid_solid(swept_volume(fx.filleted_box(), LinearMotion(vector), method=method).solid)
    compare(fx.filleted_box(), vector, solid)


@pytest.mark.slow
@pytest.mark.parametrize(
    "make, vector",
    [
        pytest.param(post_on_a_plate, (-3.89e-05, -7.81e-05, 5), id="a face with endless parameters: OCCT counted for hours"),
        pytest.param(tapered_and_filleted, (0.0087076, -4.9999924, 0.0005759), id="OCCT's check crashed"),
    ],
)
def test_almost_parallel_moves_that_took_python_down(make, vector):
    compare(make(), vector, sweep(make(), vector))


@pytest.mark.slow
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


@pytest.mark.parametrize(
    "vector", [(0, 20, 0), *(pytest.param(v, marks=pytest.mark.slow) for v in [(0, 10, 5), (3, -8, 6), (0.626, -1.73, -1.367), (13.147, 0, 0)])]
)
def test_real_part(vector):
    body = fx.ffc_guide()
    solid = fx.assert_valid_solid(swept_volume(body, LinearMotion(vector)).solid)
    compare(body, vector, solid)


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
    assert "SelfIntersect" in problem_with(glued, PointCheck(StraightPointTest(body, np.array([5.0, 0, 0])), 1e-3))


def test_wrong_shape_is_rejected():
    points = PointCheck(StraightPointTest(fx.box(), np.array([10.0, 0, 0])), 1e-3)
    right, short, long = ((Pos(x / 2, 0, 0) * Box(20 + x, 10, 5)).solid().wrapped for x in (10, 9.9, 10.1))
    assert problem_with(right, points) is None
    assert "missing" in problem_with(short, points)
    assert "too much" in problem_with(long, points)


def test_a_solid_with_a_huge_tolerance_is_rejected():
    """A Boolean once closed a gap of 1.8 mm by giving a vertex that tolerance. The volume was 66 mm3 wrong, and BRepCheck found nothing."""
    moved = StraightPointTest(Box(10, 10, 5).solid(), np.array([10.0, 0, 0]))
    points, strict = PointCheck(moved, 1e-3, max_gap=GAP), PointCheck(moved, 1e-3)  # by default, and as in all other tests
    shape = (Pos(5, 0, 0) * Box(20, 10, 5)).solid().wrapped
    assert problem_with(shape, points) is None and problem_with(shape, strict) is None
    vertices = [TopoDS.Vertex(v) for v in unique(shape, TopAbs_VERTEX)]
    for v in vertices:
        BRep_Builder().UpdateVertex(v, 0.01)  # that happens where faces touch at a very flat angle, and is harmless
    assert problem_with(shape, points) is None
    assert "a gap of 0.01 mm" in problem_with(shape, strict)
    BRep_Builder().UpdateEdge(TopoDS.Edge(unique(shape, TopAbs_EDGE)[0]), 0.004)  # but not along a whole edge
    assert BRepCheck_Analyzer(shape).IsValid() and "a gap of 0.004 mm" in problem_with(shape, points)
    BRep_Builder().UpdateVertex(vertices[0], 1.8)
    assert BRepCheck_Analyzer(shape).IsValid() and "a gap of 1.8 mm" in problem_with(shape, points)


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
    ],
)
def test_clear_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_public_names_and_report():
    """The package exports only what works, and a report prints as a short summary."""
    import solidsweep

    assert not {"SweepOrientation", "angles", "gizmo_axes", "keyframes"} & set(solidsweep.__all__)
    assert all(hasattr(solidsweep, name) for name in solidsweep.__all__)
    with pytest.raises(TypeError):
        swept_volume(fx.box(), LinearMotion((10, 0, 0)), 1e-3)  # options by name only
    text = str(swept_volume(fx.box(), LinearMotion((10, 0, 0))).report)
    assert "body faces" in text and "time:" in text and "total" in text, text
