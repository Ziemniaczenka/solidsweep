"""The cell method and the inputs it needs: T-A8 to T-A13, which the fuse can't do, and all that it can do."""

import math
from time import perf_counter, sleep

import fixtures as fx
import numpy as np
import pytest
from build123d import *
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.Geom import Geom_BezierSurface
from OCP.gp import gp_Pnt, gp_Vec
import OCP.collections as oc
from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopoDS import TopoDS

from solidsweep import LinearMotion, PathMotion, SweepError, deadline, swept_volume
from solidsweep.engine.assemble import GAP, PointCheck, problem_with, self_intersections
from solidsweep.engine.straight import StraightPointTest, _Pieces
from solidsweep.engine import boolean, trimmer
from solidsweep.engine.boolean import BooleanFailed
from solidsweep.engine.contacts import cut_where_faces_touch
from solidsweep.engine.result import SweepReport
from solidsweep.engine.trimmer import CellError, cell_method, covered_boundary, covered_volume, missed_cut
from solidsweep.engine.walls import improve_wall
from solidsweep.geom.measure import area, volume
from solidsweep.geom.prepare import largest_tolerance, prepare
from solidsweep.geom.repair import largest_gap, tighten
from solidsweep.geom.sampling import FaceGeometry
from solidsweep.geom.split import split_body, split_faces
from solidsweep.geom.topo import ShapeMap, compound, explore, unique
from solidsweep.geom.tracer import cut_at_folds, trace

TOLERANCE = 1e-4
# Strict (max_gap=0, see conftest.py), no correct solid is found for these torus moves: OCCT leaves gaps of 0.005 to 0.01 mm
# at corners where faces touch at a very flat angle. They test the default, which allows that with a warning
NEEDS_ROOM = {(7, 5, 3), (0.087, -10.059, -1.219)}


def check(body, vector, result):
    solid = fx.assert_valid_solid(result.solid)
    assert self_intersections(solid.wrapped) is None
    fx.assert_covers(solid, body, LinearMotion(vector))


# --- what the fuse can't do
@pytest.mark.parametrize(
    "make, vector",
    [
        pytest.param(fx.torus, (7, 5, 3), id="T-A8", marks=pytest.mark.slow),
        pytest.param(fx.torus, (10.648, 12.382, 0.553), id="T-A9", marks=pytest.mark.slow),
        pytest.param(fx.torus, (-0.47, -0.316, 0.263), id="T-A10", marks=pytest.mark.slow),
        pytest.param(fx.nurbs_blob, (4.942, 5.869, -2.469), id="T-A11", marks=pytest.mark.slow),
        pytest.param(fx.circle_to_square, (-8.467, -2.414, -5.928), id="T-A12", marks=pytest.mark.slow),
        pytest.param(fx.ffc_guide, (6.907, 16.421, 6.604), id="T-A13", marks=pytest.mark.slow),
        # silhouettes almost along edges. Works since the faces that touch at a corner are cut (contacts.py)
        pytest.param(fx.circle_to_square, (-1.268, 4.501, 8.972), id="T-A14", marks=pytest.mark.slow),
    ],
)
def test_hard_cases(make, vector):
    body = make()
    check(body, vector, swept_volume(body, LinearMotion(vector), max_gap=GAP if vector in NEEDS_ROOM else None))


# --- the cell method alone gives the same as the normal way
A37 = math.radians(37)
CASES = [
    *(("box", v) for v in fx.VECTORS),
    ("cylinder", (0, 0, 12)),
    ("cylinder", (7.2, 9.6, 0)),
    ("cylinder", (7.2 * math.sin(A37), 9.6 * math.sin(A37), 12 * math.cos(A37))),
    ("sphere", (7, 5, 3)),
    ("tombstone", (0, 0, 10)),
    ("tombstone", (10, 0, 0)),
    ("l_shape", (10, 10, 0)),
    *((name, (7, 5, 3)) for name in ("filleted_box", "plate_with_holes", "cavity_box", "nurbs_blob", "step_round_trip")),
    ("cavity_box", (3, 2, 1)),
]


QUICK = [CASES[2], CASES[5], ("sphere", (7, 5, 3)), ("tombstone", (10, 0, 0)), ("l_shape", (10, 10, 0)), ("cavity_box", (3, 2, 1))]


@pytest.mark.parametrize(
    "name, vector", [pytest.param(n, v, id=f"{n} {tuple(round(x, 2) for x in v)}", marks=[] if (n, v) in QUICK else pytest.mark.slow) for n, v in CASES]
)
def test_cells_agree_with_the_fuse(name, vector):
    body, motion = fx.BODIES[name](), LinearMotion(vector)
    fused, cells = (swept_volume(body, motion, method=m) for m in ("fuse", "cells"))
    assert not fused.report.fallback_used and cells.report.fallback_used
    fx.assert_valid_solid(cells.solid)
    assert volume(cells.solid.wrapped) == pytest.approx(volume(fused.solid.wrapped), rel=1e-6)
    assert len(cells.solid.faces()) == len(fused.solid.faces())


# --- better inputs
def split(body, vector, negligible=0.0):
    direction = np.array(vector) / np.linalg.norm(vector)
    return split_body(prepare(body), lambda points, normals: normals @ direction, negligible=negligible), direction


def edge_lengths(faces):
    edges = [e for e in ShapeMap(e for f in faces for e in explore(f, TopAbs_EDGE)).shapes if not BRep_Tool.Degenerated_s(e)]
    return [GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(e)) for e in edges]


def test_silhouettes_that_only_cut_off_a_sliver_are_left_out():
    """0.0034 mm beside a tangent edge, on a fillet r 0.15. Leaving it out moves the boundary by 0.00004 mm."""
    with_slivers, _ = split(fx.ffc_guide(), (6.907, 16.421, 6.604))
    without, _ = split(fx.ffc_guide(), (6.907, 16.421, 6.604), TOLERANCE / 2)
    assert min(edge_lengths(with_slivers.faces)) < 0.004
    assert min(edge_lengths(without.faces)) > 0.009  # the part itself has edges of 0.01 mm
    assert len(with_slivers.faces) - len(without.faces) == 2
    # and only those: the blob's silhouettes all matter
    assert len(split(fx.nurbs_blob(), (7, 5, 3))[0].faces) == len(split(fx.nurbs_blob(), (7, 5, 3), TOLERANCE / 2)[0].faces)


def test_silhouettes_are_cut_where_they_run_along_the_move():
    cut, direction = split(fx.torus(), (7, 5, 3))
    folds = []
    for face, curves in zip(cut.parents, cut.curves):
        for curve in cut_at_folds(FaceGeometry(face), curves, direction):
            for end, at in ((curve.start, curve.first), (curve.end, curve.last)):
                if end.edge is None:
                    d = curve.curve.DN(at, 1)
                    tangent = np.array([d.X(), d.Y(), d.Z()]) / d.Magnitude()
                    assert np.linalg.norm(np.cross(tangent, direction)) < 1e-6
                    folds.append(tuple(np.round(end.point, 6)))
    assert len(set(folds)) == 4  # two on each half of the inside of the ring
    assert all(folds.count(f) == 2 for f in folds)  # each ends one piece and starts the next


def test_walls_with_better_surfaces_are_the_same_walls():
    cut, direction = split(fx.torus(), (7, 5, 3))
    vector = np.array([7.0, 5.0, 3.0])
    curves = [cut_at_folds(FaceGeometry(f), c, direction) for f, c in zip(cut.parents, cut.curves)]
    front = _Pieces.of(split_faces(cut.parents, curves).faces, vector, TOLERANCE).front
    prism = BRepPrimAPI_MakePrism(compound(front), gp_Vec(*vector.tolist()), False, True)
    improved = 0
    for edge in ShapeMap(e for f in front for e in explore(f, TopAbs_EDGE)).shapes:
        (wall,) = prism.Generated(edge)
        wall = TopoDS.Face(wall)
        points, normals = FaceGeometry(wall).evaluate(FaceGeometry(wall).to_uv(np.array([[0.3, 0.5], [0.8, 0.5]])))
        before = area(wall)
        if improve_wall(wall, TopoDS.Edge(edge), vector):
            improved += 1
            assert area(wall) == pytest.approx(before, rel=1e-4)  # the old surface can't be integrated any better
            assert abs(normals @ direction).max() < 1e-9 and BRepCheck_Analyzer(wall).IsValid()
    assert improved == 6
    assert BRepCheck_Analyzer(prism.Shape()).IsValid()


@pytest.mark.slow
def test_broken_shapes_do_not_crash_python():
    """One version of this result has an edge without a curve on its face. Asking OCCT for it is a memory error."""
    body, vector = fx.torus(), (0.087, -10.059, -1.219)
    check(body, vector, swept_volume(body, LinearMotion(vector), max_gap=GAP))


@pytest.mark.parametrize("vector", [(7, 5, 3), (1.545, 2.871, -0.792), (0.087, -10.059, -1.219)])
def test_joining_faces_must_not_cost_accuracy(vector):
    """OCCT's own curves on a sphere, for circles it has joined, are up to 0.02 mm off."""
    solid = swept_volume(fx.sphere(), LinearMotion(vector)).solid
    assert len(solid.faces()) == 3
    assert largest_gap(solid.wrapped) < 1e-6


# --- the stricter check
def test_a_filled_void_is_noticed():
    """A void of 0.7 mm3 in 8000 mm3. Random points hardly ever hit it. The faces that could bound it do."""
    body, vector = (Box(20, 20, 20) - Box(1.2, 1.2, 1.2)).solid(), np.array([0.4, 0.3, 0.2])
    result = swept_volume(body, LinearMotion(vector)).solid
    assert len(result.shells()) == 2
    filled = Solid(result.wrapped).fuse(Box(3, 3, 3)).solid().wrapped
    covered = StraightPointTest(body, vector)
    candidates = _Pieces.of(split(body, vector)[0].faces, vector, TOLERANCE).outside()
    assert problem_with(filled, PointCheck(covered, 1e-3)) is None  # this is how it slipped through
    assert "too much" in problem_with(filled, PointCheck(covered, 1e-3, candidates))
    assert problem_with(result.wrapped, PointCheck(covered, 1e-3, candidates)) is None


@pytest.mark.parametrize("name, vector", [("box", (7, 5, 3)), ("tombstone", (10, 0, 0)), ("l_shape", (10, 10, 0))])
def test_choosing_faces_gives_the_same_as_choosing_cells(name, vector):
    """For the cases in which OCCT cuts the faces correctly but loses a cell."""
    body, vector = fx.BODIES[name](), np.array(vector, float)
    faces, covered = _Pieces.of(split(body, vector)[0].faces, vector, TOLERANCE).outside(), StraightPointTest(body, vector)
    by_cells, by_faces = (method(faces, covered, TOLERANCE) for method in (covered_volume, covered_boundary))
    fx.assert_valid_solid(Solid(by_faces))
    assert volume(by_faces) == pytest.approx(volume(by_cells), rel=1e-9)


# --- giving up early. Going on takes minutes, and where OCCT misses a cut it does so every time
def test_a_missed_cut_is_found(monkeypatch):
    covered = StraightPointTest(fx.box(), np.array([10.0, 0, 0]))
    plate = Face.make_rect(60, 8).wrapped  # sticks out of the swept box on both sides
    walls = [f.wrapped for f in (Pos(5, 0, 0) * Box(30, 10, 5)).faces()]
    assert missed_cut([plate, *walls], covered, TOLERANCE) is None  # OCCT cuts it
    monkeypatch.setattr(trimmer, "split", lambda faces, fuzzy: faces)
    x, y, z = missed_cut([plate, *walls], covered, TOLERANCE)
    assert abs(x) < 30 and abs(y) < 4 and abs(z) < 1e-4


def attempts(monkeypatch, versions, outcome, wrong=lambda n: [], missed=None, before=()):
    """(number of faces, fuzzy) of each attempt of the cell method if `outcome` is all it gets, and the error in the end."""
    tried, points = [], PointCheck(None, 1e-3)
    points.wrong += before

    def way(faces, covered, fuzzy):
        tried.append((len(faces), fuzzy))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(trimmer, "covered_volume", way)
    monkeypatch.setattr(trimmer, "covered_boundary", lambda *a: way(*a))
    monkeypatch.setattr(trimmer, "missed_cut", lambda *a: missed)
    monkeypatch.setattr(trimmer, "self_intersections", lambda shape: None)
    with pytest.raises(SweepError) as problem:
        for _ in cell_method(versions, points, TOLERANCE, SweepReport()):
            points.wrong += wrong(len(tried))
        raise SweepError("all were wrong")
    return tried, str(problem.value)


def test_when_the_cell_method_stops(monkeypatch):
    few = [f.wrapped for f in fx.box().faces()]
    many, others = [*few, Face.make_rect(1, 1).wrapped], [f.wrapped for f in fx.box().faces()]
    here = lambda n: [np.array([1.0, 2, 3])]
    # no result at all: everything is tried
    assert len(attempts(monkeypatch, [few, many], BooleanFailed("no"))[0]) == 12
    # a missed cut: also useless with more faces, and for the other method, but not with other faces
    tried, message = attempts(monkeypatch, [few, many], SweepError("open"), missed=np.zeros(3))
    assert tried == [(6, TOLERANCE), (6, TOLERANCE / 10)] and "near (0.00, 0.00, 0.00) two faces cross" in message
    assert len(attempts(monkeypatch, [few, others], SweepError("open"), missed=np.zeros(3))[0]) == 4
    # wrong at the same place: the next version, then the end
    tried, message = attempts(monkeypatch, [few, others], fx.box().wrapped, wrong=here)
    assert [n for n, _ in tried] == [6, 6, 6] and "same place" in message
    assert len(attempts(monkeypatch, [few, others], fx.box().wrapped, wrong=here, before=here(0) * 3)[0]) == 2  # gluing counts as once
    tried, message = attempts(monkeypatch, [few, others], CellError("no point", np.array([1.0, 2, 3])))
    assert [n for n, _ in tried] == [6, 6, 6] and "same place" in message and "no point, near (1.00, 2.00, 3.00)" in message
    # wrong at other places: the end comes a bit later
    tried, message = attempts(monkeypatch, [few, others], fx.box().wrapped, wrong=lambda n: [np.array([n, 0.0, 0])])
    assert len(tried) == 4 and "after 4 wrong results" in message


def test_wrong_places_are_tried_first():
    """The point that showed that one solid is wrong is the first one the next solid has to get right."""
    points = PointCheck(StraightPointTest(fx.box(), np.array([10.0, 0, 0])), 1e-3)
    right, short = ((Pos(x / 2, 0, 0) * Box(20 + x, 10, 5)).solid().wrapped for x in (10, 9.9))
    assert "test points are missing" in problem_with(short, points)
    assert "a test point is missing" in problem_with(short, points)
    assert problem_with(right, points) is None


# --- faces that touch at a corner and cross from there: contacts.py
def touching_at_a_corner(bend: float) -> list:
    """A patch z = 0.1 y^2 - bend x^2 over the unit square, and a plane face z = 0 with the patch's corner at the origin."""
    poles = oc.Array2_gp_Pnt(1, 3, 1, 3)
    for i, x in enumerate((0, 0.5, 1)):
        for j, y in enumerate((0, 0.5, 1)):
            poles.SetValue(i + 1, j + 1, gp_Pnt(x, y, 0.1 * (j == 2) - bend * (i == 2)))  # Bezier poles of y^2 and x^2
    patch = BRepBuilderAPI_MakeFace(Geom_BezierSurface(poles), 1e-9).Face()
    corner = next(TopoDS.Vertex(v) for v in unique(patch, TopAbs_VERTEX) if BRep_Tool.Pnt_s(TopoDS.Vertex(v)).Distance(gp_Pnt(0, 0, 0)) < 1e-12)
    others = [BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex() for p in ((2, 0.5, 0), (2, 2, 0), (0.5, 2, 0))]
    plane = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(corner, *others, True).Wire(), True).Face()
    return [patch, plane]


def test_faces_that_touch_at_a_corner_and_cross_are_cut():
    """They cross along y = x / sqrt(2). OCCT loses the beginning of such curves, where the faces are a hair apart."""
    faces = cut_where_faces_touch(touching_at_a_corner(0.05))
    assert len(faces) == 3
    cut = [e for e in unique(faces[0], TopAbs_EDGE) if any(e.IsSame(f) for f in unique(faces[1], TopAbs_EDGE))]
    assert len(cut) == 1
    ends = sorted(tuple(BRep_Tool.Pnt_s(TopoDS.Vertex(v)).Coord()) for v in unique(cut[0], TopAbs_VERTEX))
    assert np.allclose(ends, [(0, 0, 0), (1, 1 / math.sqrt(2), 0)], atol=1e-7)
    curve = BRepAdaptor_Curve(TopoDS.Edge(cut[0]))
    heights = [curve.Value(t).Z() for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 50)]
    assert max(map(abs, heights)) < 1e-7  # on the plane


def test_faces_that_only_touch_stay_as_they_are():
    faces = touching_at_a_corner(-0.05)
    assert cut_where_faces_touch(faces) is faces


@pytest.mark.slow
def test_real_part_on_an_arc():
    """At the end of each groove, the strip that its edge draws leaves the groove's rounded bottom like the fourth power of the distance."""
    motion = PathMotion(CenterArc((0, 0, 0), 30, 0, 60))
    solid = fx.assert_valid_solid(swept_volume(fx.ffc_guide(), motion).solid)
    assert self_intersections(solid.wrapped) is None
    fx.assert_covers(solid, fx.ffc_guide(), motion)


@pytest.mark.slow
def test_real_part_that_still_fails(monkeypatch):
    """On an arc in XZ, two chamfers bend less than the path, and their envelopes fold. Near the fold OCCT doesn't find where two faces cross."""
    tried = []
    monkeypatch.setattr(trimmer, "cells", lambda *a, real=trimmer.cells: tried.append(1) or real(*a))
    with pytest.raises(SweepError, match="two faces cross, but OCCT doesn't find the curve"):
        swept_volume(fx.ffc_guide(), PathMotion(Plane.XZ * CenterArc((0, 0, 0), 30, 0, 60)))
    assert len(tried) <= 6


def test_tolerances_that_hide_nothing_are_reduced():
    """Booleans sometimes leave 0.001 mm at vertices where the edges meet within 1e-10. BRepCheck doesn't look inside of that."""
    solid = fx.box().wrapped
    vertex = TopoDS.Vertex(unique(solid, TopAbs_VERTEX)[0])
    BRep_Builder().UpdateVertex(vertex, 0.01)
    tighten(solid)
    assert largest_tolerance(solid) < 1e-6 and BRepCheck_Analyzer(solid).IsValid()


def test_method_argument():
    with pytest.raises(ValueError, match="method"):
        swept_volume(fx.box(), LinearMotion((1, 0, 0)), method="magic")


# --- the time limit of a whole sweep (deadline.py). Loops in our own process check it, Booleans get what is left
@pytest.fixture
def time_is_up(monkeypatch):
    monkeypatch.setattr(deadline, "_end", perf_counter() - 1)
    monkeypatch.setattr(deadline, "_seconds", 2.0)


def test_the_long_loops_check_the_time(time_is_up):
    box, sphere = fx.box(), Sphere(5).solid()
    with pytest.raises(deadline.TimeUp):  # tracing curves
        trace(FaceGeometry(sphere.faces()[0].wrapped), lambda points, normals: normals @ np.array([0.0, 0.0, 1.0]))
    with pytest.raises(deadline.TimeUp):  # cutting faces where they touch
        cut_where_faces_touch(touching_at_a_corner(0.05))
    with pytest.raises(deadline.TimeUp):  # the point test
        StraightPointTest(box, np.array([0.0, 20.0, 0.0]))(np.array([[0.0, 100.0, 0.0]]))
    with pytest.raises(deadline.TimeUp):  # Booleans don't even start
        boolean.fuse([box.wrapped, sphere.wrapped], 1e-5)


@pytest.mark.parametrize("path", [(7, 5, 3), fx.quarter_arc()], ids=["straight", "arc"])
def test_a_sweep_stops_at_its_time_limit(path):
    """Shortly after the limit, with a message that says how to give it more time."""
    motion = PathMotion(path) if isinstance(path, Edge) else LinearMotion(path)
    start = perf_counter()
    with pytest.raises(SweepError, match=r"stopped after 0\.5 s.*time_limit=None"):
        swept_volume(fx.torus(), motion, time_limit=0.5)
    assert perf_counter() - start < (0.5 + 2) * deadline.SCALE  # starting the helper process for Booleans can't be stopped


def test_a_time_limit_inside_another_ends_with_the_earlier_one():
    with deadline.limited(1000):
        with deadline.limited(0.01):
            sleep(0.02 * deadline.SCALE)
            with pytest.raises(deadline.TimeUp):
                deadline.check()
        deadline.check()  # the outer one isn't up
        assert deadline.left(5) == 5
    with deadline.limited(None):
        deadline.check()
    with pytest.raises(ValueError):
        with deadline.limited(0):
            pass
