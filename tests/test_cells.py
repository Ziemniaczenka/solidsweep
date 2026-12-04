"""The cell method and the inputs it needs: T-A8 to T-A13, which the fuse can't do, and all that it can do."""

import math

import fixtures as fx
import numpy as np
import pytest
from build123d import *
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.gp import gp_Vec
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS

from solidsweep import LinearMotion, SweepError, swept_volume
from solidsweep.engine.assemble import problem_with, self_intersections
from solidsweep.engine.straight import StraightPointTest, _Pieces
from solidsweep.engine.trimmer import covered_boundary, covered_volume
from solidsweep.engine.walls import improve_wall
from solidsweep.geom.measure import area, volume
from solidsweep.geom.prepare import prepare
from solidsweep.geom.repair import largest_gap
from solidsweep.geom.sampling import FaceGeometry
from solidsweep.geom.split import split_body, split_faces
from solidsweep.geom.topo import ShapeMap, compound, explore
from solidsweep.geom.tracer import cut_at_folds

TOLERANCE = 1e-4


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
    ],
)
def test_hard_cases(make, vector):
    body = make()
    check(body, vector, swept_volume(body, LinearMotion(vector)))


@pytest.mark.slow
@pytest.mark.xfail(raises=SweepError, strict=True, reason="silhouettes almost along edges: OCCT loses intersections there")
def test_loft_that_still_fails():
    swept_volume(fx.circle_to_square(), LinearMotion((-1.268, 4.501, 8.972)))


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
    check(body, vector, swept_volume(body, LinearMotion(vector)))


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
    assert problem_with(filled, covered, 1e-3) is None  # this is how it slipped through
    assert "too much" in problem_with(filled, covered, 1e-3, candidates)
    assert problem_with(result.wrapped, covered, 1e-3, candidates) is None


@pytest.mark.parametrize("name, vector", [("box", (7, 5, 3)), ("tombstone", (10, 0, 0)), ("l_shape", (10, 10, 0))])
def test_choosing_faces_gives_the_same_as_choosing_cells(name, vector):
    """For the cases in which OCCT cuts the faces correctly but loses a cell."""
    body, vector = fx.BODIES[name](), np.array(vector, float)
    faces, covered = _Pieces.of(split(body, vector)[0].faces, vector, TOLERANCE).outside(), StraightPointTest(body, vector)
    by_cells, by_faces = (method(faces, covered, TOLERANCE) for method in (covered_volume, covered_boundary))
    fx.assert_valid_solid(Solid(by_faces))
    assert volume(by_faces) == pytest.approx(volume(by_cells), rel=1e-9)


def test_method_argument():
    with pytest.raises(ValueError, match="method"):
        swept_volume(fx.box(), LinearMotion((1, 0, 0)), method="magic")
