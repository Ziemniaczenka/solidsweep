"""Paths in a plane, without rotation: T-F1 to T-F6, the folds T-F10 and T-F11, and what the engine is made of."""

import math

import numpy as np
import pytest
from build123d import *
from OCP.BRep import BRep_Tool
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import Geom_Line
from OCP.gp import gp_Dir, gp_Pnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE

import fixtures as fx
from solidsweep import LinearMotion, PathMotion, SweepError, solid_sweep, swept_volume
from solidsweep.engine.assemble import self_intersections
from solidsweep.engine.covers import PathPointTest
from solidsweep.engine.curved import Boundary, _FoldsOnSpline
from solidsweep.engine.facing import Special
from solidsweep.engine.route import Route
from solidsweep.geom.arrange import Loose, areas
from solidsweep.geom.measure import volume
from solidsweep.geom.prepare import prepare
from solidsweep.geom.sampling import FaceGeometry
from solidsweep.geom.topo import ShapeMap, explore, unique
from solidsweep.geom.weld import Weld
from solidsweep.motion import SweepOrientation
from solidsweep.oracle import SweptOracle
from test_straight import post_on_a_plate, tapered_and_filleted

slow = pytest.mark.slow


def sweep(body, path, **options):
    """Sweep, and check what every result must fulfil."""
    result = swept_volume(body, PathMotion(path), **options)
    solid = fx.assert_valid_solid(result.solid)
    assert self_intersections(solid.wrapped) is None
    assert len(solid.faces()) <= 3 * len(unique(prepare(body), TopAbs_FACE)) * len(result.report.intervals)
    assert result.report.fit_error < 1e-5
    return result


def sizes(body):
    """What Route needs to know about a body."""
    return Special([FaceGeometry(f) for f in unique(body.wrapped, TopAbs_FACE)]), 1e-4, body.bounding_box().diagonal


# --- T-F1 to T-F3: the volume is known, as long as the path bends less than the body
@pytest.mark.parametrize(
    "path", [pytest.param(fx.quarter_arc, id="T-F1"), pytest.param(fx.s_curve, id="T-F2 S-curve"), pytest.param(fx.planar_spline, id="T-F2 spline")]
)
def test_f1_f2_sphere(path):
    result = sweep(fx.sphere(), path())
    assert volume(result.solid.wrapped) == pytest.approx(math.pi * 25 * path().length + 4 / 3 * math.pi * 125, rel=1e-7)
    assert not result.report.fallback_used


def test_f3_cylinder():
    result = sweep(fx.cylinder(), fx.planar_spline())
    assert volume(result.solid.wrapped) == pytest.approx(20 * (2 * 5 * fx.planar_spline().length + math.pi * 25), rel=1e-7)
    assert len(result.solid.faces()) == 8  # 2 flat ones, 2 half cylinders, and 2 walls in 2 pieces: the path has an inflection
    assert not result.report.fallback_used


# --- T-F4 to T-F6: compared with the definition of the swept volume
@pytest.mark.parametrize(
    "body, path",
    [
        pytest.param("box", "quarter_arc", id="T-F4"),
        pytest.param("tombstone", "quarter_arc", id="T-F5 arc"),
        pytest.param("tombstone", "s_curve", id="T-F5 S-curve", marks=slow),
        pytest.param("l_shape", "planar_spline", id="T-F6 L spline", marks=slow),
        pytest.param("l_shape", "corner_polyline", id="T-F6 L corner"),
        pytest.param("filleted_box", "planar_spline", id="T-F6 fillets spline", marks=slow),
        pytest.param("filleted_box", "corner_polyline", id="T-F6 fillets corner", marks=slow),
        pytest.param("step_round_trip", "planar_spline", id="T-F6 STEP spline", marks=slow),
        pytest.param("step_round_trip", "corner_polyline", id="T-F6 STEP corner", marks=slow),
    ],
)
def test_f4_to_f6(body, path):
    body, path = fx.BODIES[body](), fx.PATHS[path]()
    fx.assert_covers(sweep(body, path).solid, body, PathMotion(path))


def test_box_on_an_arc():
    """Convex, so the volume is known: V0 + the length of the path * the mean width across it."""
    assert volume(sweep(fx.box(), fx.quarter_arc()).solid.wrapped) == pytest.approx(5 * (20 * 10 + 40 * (20 + 10)), rel=1e-9)


def test_round_head_pin_on_an_arc():
    body, path = fx.round_head_pin(), fx.quarter_arc()
    fx.assert_covers(sweep(body, path).solid, body, PathMotion(path))


# --- T-F10 and T-F11: the path bends more than a face of the body, so the envelope runs back over itself
FOLDS = [
    pytest.param(lambda: Sphere(10).solid(), fx.tight_arc, id="T-F10 sphere r 10 on an arc R 8"),
    pytest.param(fx.crowned_block, fx.spline_through_r50, id="T-F11 face r 50 on a spline through R 50"),
]


@pytest.mark.parametrize("make, path", FOLDS)
def test_folds_are_noticed(make, path):
    with pytest.raises(SweepError, match="envelope folds"):
        swept_volume(make(), PathMotion(path()), method="fuse")


@pytest.mark.parametrize("make, path", [FOLDS[0], pytest.param(*FOLDS[1].values, id=FOLDS[1].id, marks=slow)])
def test_folds_are_solved_by_cells(make, path):
    result = sweep(make(), path())
    assert result.report.fallback_used
    fx.assert_covers(result.solid, make(), PathMotion(path()))


def sharp_bend():
    """A spline whose bend radius goes down to 3.3 and up again."""
    return Spline((0, 0), (20, 20), tangents=[(1, 0), (0, 1)], tangent_scalars=(0.6, 0.6))


@pytest.mark.parametrize(
    "make, path",
    [
        pytest.param(lambda: Cylinder(10, 5).solid(), fx.tight_arc, id="cylinder", marks=slow),
        pytest.param(lambda: (Rot(90, 0, 30) * Cylinder(10, 5)).solid(), fx.tight_arc, id="lying cylinder", marks=slow),
        pytest.param(lambda: (Cylinder(12, 5) - Cylinder(10, 5)).solid(), fx.tight_arc, id="ring", marks=slow),
        pytest.param(lambda: Cone(12, 5, 6).solid(), fx.tight_arc, id="cone", marks=slow),
        pytest.param(lambda: Torus(7, 3).solid(), fx.tight_arc, id="torus", marks=slow),
        pytest.param(lambda: Cylinder(12, 5).solid(), sharp_bend, id="cylinder on a spline", marks=slow),
        pytest.param(fx.filleted_box, sharp_bend, id="fillets on a spline", marks=slow),
        pytest.param(fx.torus, fx.planar_spline, id="torus on a spline: OCCT counted its volume forever", marks=slow),
    ],
)
def test_more_folds(make, path):
    fx.assert_covers(sweep(make(), path()).solid, make(), PathMotion(path()))


# --- other paths and bodies
def groove(make_tool):
    return (Box(20, 10, 8) - Pos(0, 0, 4) * make_tool()).solid()


@pytest.mark.parametrize(
    "make, path",
    [
        pytest.param(fx.plate_with_holes, fx.quarter_arc, id="holes", marks=slow),
        pytest.param(fx.torus, fx.quarter_arc, id="complete ring", marks=slow),
        pytest.param(fx.nurbs_blob, fx.corner_polyline, id="freeform on straight lines", marks=slow),
        pytest.param(
            lambda: fillet((Box(30, 20, 6) - Cylinder(5, 6)).edges().filter_by(GeomType.CIRCLE), 1).solid(),
            lambda: CenterArc((0, 0, 0), 30, 0, 60),
            id="filleted hole",
            marks=slow,
        ),
        pytest.param(fx.cone, fx.s_curve, id="cone", marks=slow),
        pytest.param(fx.cavity_box, lambda: CenterArc((0, 0, 0), 12, 0, 30), id="cavity survives", marks=slow),
        pytest.param(lambda: groove(lambda: Box(4, 10, 4)), lambda: CenterArc((0, 0, 0), 30, 0, 60), id="groove along the start"),
        pytest.param(
            lambda: groove(lambda: Cylinder(2, 10, rotation=(90, 0, 0))), lambda: CenterArc((0, 0, 0), 30, 0, 60), id="round groove", marks=slow
        ),
        pytest.param(fx.filleted_box, lambda: Line((0, 0), (15, 0)) + CenterArc((15, 20, 0), 20, -90, 60), id="line, then arc", marks=slow),
        pytest.param(lambda: (Rot(20, 35, 50) * fx.box()).solid(), fx.quarter_arc, id="skew box", marks=slow),
        pytest.param(fx.box, lambda: Polyline((0, 0), (30, 0), (10, 25)), id="sharp corner", marks=slow),
        pytest.param(fx.box, fx.circle, id="box on a circle", marks=slow),
    ],
)
def test_more_paths(make, path):
    fx.assert_covers(sweep(make(), path()).solid, make(), PathMotion(path()))


def test_closed_path():
    """The whole circle gives a torus: no caps, and nothing is left of the body at the start."""
    solid = sweep(fx.sphere(), fx.circle()).solid
    assert volume(solid.wrapped) == pytest.approx(2 * math.pi**2 * 40 * 25, rel=1e-7)
    assert tuple(solid.bounding_box().size) == pytest.approx((90, 90, 10), abs=1e-3)


@pytest.mark.parametrize(
    "place",
    [Location((1, 2, 3), (20, 30, 40)), *(pytest.param(p, marks=slow) for p in (Location((3, 1, 2), (0, 0, 115)), Location((0, 0, 0), (90, 0, 0))))],
)
def test_turning_everything_changes_nothing(place):
    flat = sweep(fx.tombstone(), fx.quarter_arc()).solid
    turned = sweep((place * fx.tombstone()).solid(), place * fx.quarter_arc()).solid
    assert volume(turned.wrapped) == pytest.approx(volume(flat.wrapped), rel=1e-8)
    assert len(turned.faces()) == len(flat.faces())


@slow
def test_there_and_back():
    """From the end back to the start the body covers the same. The engine goes another way: what was front is back."""
    path = fx.quarter_arc()
    there = sweep(fx.l_shape(), path).solid
    back = sweep((Pos(path @ 1 - path @ 0) * fx.l_shape()).solid(), Edge(path.edge().reversed().wrapped)).solid
    assert volume(back.wrapped) == pytest.approx(volume(there.wrapped), rel=1e-9)
    assert tuple(back.bounding_box().min) == pytest.approx(tuple(there.bounding_box().min), abs=1e-4)


def test_two_lines_are_two_straight_moves():
    """Compared with the straight engine, which works in another way."""
    result = sweep(fx.l_shape(), fx.corner_polyline()).solid
    first = swept_volume(fx.l_shape(), LinearMotion((30, 0, 0))).solid
    second = swept_volume((Pos(30, 0, 0) * fx.l_shape()).solid(), LinearMotion((0, 30, 0))).solid
    assert volume(result.wrapped) == pytest.approx(first.fuse(second).volume, rel=1e-9)


@pytest.mark.parametrize("radius", [1e7, *(pytest.param(r, marks=slow) for r in (1e4, 1e5, 5e5, 1e6))])
def test_almost_straight_arcs(radius):
    """20 mm of R 100,000 are 0.0005 mm off a straight line. Less than 0.00005 mm counts as straight."""
    path = CenterArc((0, -radius, 0), radius, 90, -math.degrees(20 / radius))
    solid = sweep(fx.filleted_box(), path).solid
    fx.assert_covers(solid, fx.filleted_box(), PathMotion(path))
    straight = volume(swept_volume(fx.filleted_box(), LinearMotion((20, 0, 0))).solid.wrapped)
    sideways = 20**2 / (2 * radius) * 20 * 5  # the box also moves this far to the side, with its side of 20 x 5
    assert straight - 1e-6 * straight < volume(solid.wrapped) < straight + sideways + 1e-6 * straight


@pytest.mark.parametrize(
    "make, start, end",
    [
        pytest.param(fx.filleted_box, 30, 60.001, id="filleted box, 0.001 degrees too far"),
        pytest.param(fx.filleted_box, 1e-5, 60, id="filleted box, starts 0.00001 degrees late", marks=slow),
        pytest.param(fx.filleted_box, 30, 59.99, id="filleted box, 0.01 degrees short", marks=slow),
        pytest.param(post_on_a_plate, 30, 60.001, id="post, 0.001 degrees too far", marks=slow),
        pytest.param(post_on_a_plate, -0.01, 60, id="post, starts 0.01 degrees early", marks=slow),
    ],
)
def test_arcs_that_end_almost_along_a_flat_face(make, start, end):
    """The arc is parallel to a flat face at 0 and at 60 + 30 degrees."""
    path = CenterArc((0, 0, 0), 30, start, end)
    fx.assert_covers(sweep(make(), path).solid, make(), PathMotion(path))


@pytest.mark.parametrize(
    "body, path", [("sphere", "quarter_arc"), pytest.param("box", "quarter_arc", marks=slow), pytest.param("cylinder", "planar_spline", marks=slow)]
)
def test_cells_agree_with_the_glued_faces(body, path):
    glued, cells = (sweep(fx.BODIES[body](), fx.PATHS[path](), method=m) for m in ("fuse", "cells"))
    assert not glued.report.fallback_used and cells.report.fallback_used
    assert volume(cells.solid.wrapped) == pytest.approx(volume(glued.solid.wrapped), rel=1e-6)


@slow
@pytest.mark.parametrize("path", ["arc yz", "line, then arc"])
def test_real_part(path):
    body = fx.ffc_guide()
    path = {"arc yz": Plane.YZ * CenterArc((0, 0, 0), 40, 0, 45), "line, then arc": Line((0, 0), (15, 0)) + CenterArc((15, 20, 0), 20, -90, 60)}[path]
    fx.assert_covers(swept_volume(body, PathMotion(path)).solid, body, PathMotion(path))


# --- the public function, and what isn't possible yet
def test_solid_sweep():
    body, path = fx.box(), fx.quarter_arc()
    result = solid_sweep(body, path)
    assert isinstance(result, Part) and result.volume == pytest.approx(7000)
    assert solid_sweep(body, Pos(5, 6, 7) * path).volume == pytest.approx(7000)  # where the path is doesn't count
    assert tuple(result.bounding_box().min) == pytest.approx((-50, -5, -2.5), abs=1e-4)


@pytest.mark.parametrize(
    "call, error, message",
    [
        (lambda: solid_sweep(fx.box(), fx.helix()), NotImplementedError, "in a plane"),
        (lambda: solid_sweep(fx.box(), fx.spline_3d()), NotImplementedError, "in a plane"),
        (lambda: swept_volume(fx.box(), PathMotion(fx.quarter_arc(), SweepOrientation.FOLLOW)), NotImplementedError, "without rotation"),
        (lambda: solid_sweep(fx.nurbs_blob(), fx.quarter_arc()), SweepError, r"freeform face \(B-spline\) near \("),
        (lambda: solid_sweep(fx.torus(), Rot(90, 0, 0) * fx.quarter_arc()), SweepError, "a torus near .* axis isn't perpendicular"),
    ],
)
def test_clear_errors(call, error, message):
    with pytest.raises(error, match=message):
        call()


# --- the faces of the boundary
def boundary(body, path):
    route = PathMotion(path), *sizes(prepared := Solid(prepare(body)))
    try:
        return Boundary(prepared.wrapped, Route(*route))
    except _FoldsOnSpline:
        return Boundary(prepared.wrapped, Route(*route, finely=True))


QUICK = [
    ("box", "circle"),
    ("sphere", "planar_spline"),
    ("filleted_box", "corner_polyline"),
    ("l_shape", "s_curve"),
    ("plate_with_holes", "tight_arc"),
    ("crowned_block", "spline_through_r50"),
]
BODIES = [b for b in fx.BODIES if b not in ("nurbs_blob", "circle_to_square")]
PATHS = ["quarter_arc", "s_curve", "planar_spline", "corner_polyline", "circle", "tight_arc", "spline_through_r50"]


@pytest.mark.parametrize("body, path", [*QUICK, *(pytest.param(b, p, marks=slow) for b in BODIES for p in PATHS if (b, p) not in QUICK)])
def test_boundary_closes(body, path):
    """Faces that meet share their edges, so every edge has two faces. Nothing was sewn to get there."""
    found = boundary(fx.BODIES[body](), fx.PATHS[path]())
    # where an envelope folds, the flat strip next to it can overlap itself in a tiny corner. The cell method gets along with that
    assert found.folds or all(BRepCheck_Analyzer(f).IsValid() for f in found.faces)
    uses = faces_per_edge(found)
    assert found.weld.largest_gap < 1e-5
    # an edge of the body is there once per level, and draws about one more line per slab: 1.0 to 2.2 in all cases here.
    # Rounding once cut the ring on the polyline into 954 edges, that is 19.9
    assert len(uses) < 2.5 * len(found.body.edges) * len(found.levels)


def faces_per_edge(found):
    numbers, uses = ShapeMap(), {}
    for face in found.faces:
        for e in explore(face, TopAbs_EDGE):
            if not BRep_Tool.Degenerated_s(e):
                uses[numbers.add(e)] = uses.get(numbers.add(e), 0) + 1
    assert all(n in (2, 4) for n in uses.values())  # 4 where two parts of the boundary touch
    return uses


@pytest.mark.parametrize(
    "off", [pytest.param(o, marks=() if o in (6.5e-5, -3e-4) else slow) for o in (-3e-2, -3e-3, -3e-4, -6.5e-5, 1e-5, 3e-5, 6.5e-5, 3e-4, 3e-3, 3e-2)]
)
@pytest.mark.parametrize(
    "make",
    [lambda: Cylinder(20, 4).solid(), pytest.param(fx.filleted_box, marks=slow), pytest.param(tapered_and_filleted, marks=slow)],
    ids=["cylinder", "filleted box", "tapered"],
)
def test_boundary_closes_if_a_path_starts_almost_along_an_edge(make, off):
    """The silhouette is 0.00001 to 0.01 mm beside the edge at which a round face ends, or is cut in two. One of these once took forever."""
    faces_per_edge(boundary(make(), CenterArc((0, 0, 0), 30, off, 60 - off)))
    faces_per_edge(boundary(make(), CenterArc((0, 0, 0), 50, 30, 60 - off)))


# --- the path
def slabs(body, path):
    return Route(PathMotion(path), *sizes(body)).slabs


def test_a_path_is_cut_where_faces_start_or_stop_to_move_outwards():
    assert len(slabs(fx.box(), fx.quarter_arc())) == 1  # at its ends, where the arc is parallel to the faces
    assert len(slabs(fx.box(), CenterArc((0, 0, 0), 40, -30, 60))) == 1  # flips inside of a slab are no problem
    assert len(slabs(fx.sphere(), fx.planar_spline())) == 2  # inflection
    assert len(slabs(fx.box(), fx.corner_polyline())) == 2


def test_a_path_ends_exactly_along_a_flat_face_if_it_almost_does():
    tiny = math.radians(0.001)
    turn, tail = slabs(fx.box(), CenterArc((0, 0, 0), 40, 30, 60.001))
    assert not turn.straight and tail.straight
    assert tail.piece.length == pytest.approx(40 * tiny, rel=1e-6)
    assert np.linalg.norm(tail.shift(np.array([0.0])) - turn.shift(np.array([turn.last]))) < 1e-12
    assert (
        np.linalg.norm(tail.shift(np.array([tail.last]))[0] - np.subtract(*(tuple(CenterArc((0, 0, 0), 40, 30, 60.001) @ i) for i in (1, 0)))) < 1e-8
    )
    assert [s.straight for s in slabs(fx.box(), CenterArc((0, 0, 0), 40, -0.001, 60))] == [True, False]
    assert [s.straight for s in slabs(fx.box(), CenterArc((0, 0, 0), 40, 30, 60.1))] == [False]  # 0.00006 mm is a step


def test_ripples_on_a_straight_path_are_ignored():
    """CAD systems export straight lines as splines. Every tiny wave would be a slab."""
    x = np.linspace(0, 50, 11)
    path = Spline(*((a, 1e-9 * (-1) ** k) for k, a in enumerate(x)))
    assert [s.piece.kind for s in slabs(fx.box(), path)] == ["line"] or len(slabs(fx.box(), path)) == 1
    assert volume(sweep(fx.box(), path).solid.wrapped) == pytest.approx(70 * 10 * 5, rel=1e-6)


@pytest.mark.parametrize("path", [fx.quarter_arc, fx.planar_spline, fx.spline_through_r50])
def test_when_is_the_inverse_of_angle(path):
    for slab in (s for s in slabs(fx.sphere(), path()) if not s.straight):
        w = np.linspace(slab.first, slab.last, 101)
        assert abs(slab.when(slab.angle(w)) - w).max() < 1e-6 * (slab.last - slab.first)


# --- the point test
@pytest.mark.parametrize(
    "body, path",
    [
        ("tombstone", "quarter_arc"),
        pytest.param("filleted_box", "planar_spline", marks=slow),
        pytest.param("plate_with_holes", "corner_polyline", marks=slow),
    ],
)
def test_points_agree_with_the_oracle(body, path):
    body, motion = fx.BODIES[body](), PathMotion(fx.PATHS[path]())
    covered, oracle = PathPointTest(body, Route(motion, *sizes(body))), SweptOracle(body, motion)
    box = Compound([(Pos(*d) * body) for d in motion.poses(np.linspace(0, 1, 9))[1]]).bounding_box()
    points = np.random.default_rng(5).uniform(tuple(box.min), tuple(box.max), (4000, 3))
    want = oracle.contains(points)
    assert (covered(points) == want).all()
    assert (covered.surely(points[:40]) == want[:40]).all()


# --- areas between loose edges, and edges that faces share
def polyline(name, start, end, *points):
    points = np.array(points, float)
    return Loose(name, start, end, np.vstack([a + (b - a) * np.linspace(0, 1, 9)[:-1, None] for a, b in zip(points, points[1:])] + [points[-1:]]))


def test_areas():
    """A square in two halves. One has a hole, and an edge that ends in the open."""
    edges = [
        polyline("bottom", 1, 2, (0, 0), (4, 0)),
        polyline("right", 2, 3, (4, 0), (4, 4)),
        polyline("top", 3, 4, (4, 4), (0, 4)),
        polyline("left", 4, 1, (0, 4), (0, 0)),
        polyline("middle", 1, 3, (0, 0), (4, 4)),
        polyline("hole", 5, 5, (3, 1), (3, 2), (2.5, 1.5), (3, 1)),
        polyline("open", 4, 6, (0, 4), (1, 3)),
    ]
    found = {frozenset(name for loop in a.loops for name, _ in loop): a for a in areas(edges)}
    assert set(found) == {frozenset(["bottom", "right", "middle", "hole"]), frozenset(["top", "left", "middle"]), frozenset(["hole"])}
    lower = found[frozenset(["bottom", "right", "middle", "hole"])]
    assert lower.size() == pytest.approx(8 - 0.25) and len(lower.outlines) == 2
    assert lower.contains(np.array([[3.5, 0.5], [2.8, 1.5], [1, 3]])).tolist() == [True, False, False]


def test_weld_finds_the_edge_that_is_there_already():
    weld, line = Weld(), Geom_Line(gp_Pnt(1, 2, 3), gp_Dir(0, 0, 1))
    back = Geom_Line(gp_Pnt(1, 2, 8 + 1e-7), gp_Dir(0, 0, -1))
    (first, forward), (second, backward) = weld.edge(line, 0, 5), weld.edge(back, 0, 5)
    assert first == second and forward and not backward
    assert weld.edge(line, 0, 4)[0] != first
    assert weld.edge(line, 2, 2 + 1e-9) is None  # no length
    assert weld.vertex(np.array([1, 2, 3 + 1e-7])) == weld.vertex(np.array([1.0, 2, 3]))
