"""Sampling, tracing, splitting and fitting."""

import math

import numpy as np
import pytest
from build123d import Box, Cylinder, Pos, Sphere
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import Geom_Circle, Geom_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from scipy import ndimage

import fixtures as fx
from solidsweep import LinearMotion, swept_volume
from solidsweep.geom.fit import fit_curve, fit_surface
from solidsweep.geom.measure import area, volume
from solidsweep.geom.prepare import prepare
from solidsweep.geom.sampling import FaceGeometry, FaceSampler
from solidsweep.geom.split import split_body, split_faces
from solidsweep.geom.topo import ShapeMap, explore, unique
from solidsweep.geom.tracer import trace
from solidsweep.oracle.field import BodyField

DIRECTIONS = [(1, 0, 0), (0, 0, 1), (1, 1, 0), (7, 5, 3), (0, -1, 0), (1, 2, -5)]


def along(direction):
    d = np.array(direction, float) / np.linalg.norm(direction)
    return lambda points, normals: normals @ d


def curves_on(body, direction):
    return [(FaceGeometry(f), c) for f in unique(prepare(body), TopAbs_FACE) for c in trace(FaceGeometry(f), along(direction))]


@pytest.mark.parametrize("name", fx.BODIES)
def test_normals_point_outwards(name):
    body = fx.BODIES[name]()
    field, step = BodyField(body), 1e-3
    for face in unique(body.wrapped, TopAbs_FACE):
        samples = FaceSampler(face, (9, 9)).sample()
        assert samples.inside.any()
        points, normals = samples.points[samples.inside], samples.normals[samples.inside]
        assert abs(np.linalg.norm(normals, axis=1) - 1).max() < 1e-12
        assert (field.classify(points + step * normals) == 1).all()
        assert (field.classify(points - step * normals) == -1).all()


@pytest.mark.parametrize("direction", [(0.1, 5, -0.03), (0.05, 5, -0.01), (0.15, 5, -0.04)])
def test_silhouettes_never_run_back(direction):
    """About 1 degree off an axis, they pass the poles of the rounded corners so closely that their samples once came in the
    wrong order. The curve then ran 0.04 mm back and forth, and nothing could be built from it."""
    for _, curve in curves_on(fx.filleted_box(), direction):
        p = np.array([[q.X(), q.Y(), q.Z()] for q in map(curve.curve.Value, np.linspace(curve.first, curve.last, 2001))])
        step = np.diff(p, axis=0)
        assert (step[1:] * step[:-1]).sum(axis=1).min() > 0


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_silhouette_of_a_sphere_is_a_great_circle(direction):
    length = 0.0
    for geometry, curve in curves_on(fx.sphere(), direction):
        assert isinstance(curve.curve, Geom_Circle)
        t = np.linspace(curve.first, curve.last, 501)
        p = np.array([[q.X(), q.Y(), q.Z()] for q in map(curve.curve.Value, t)])
        uv = np.array([[q.X(), q.Y()] for q in map(curve.pcurve.Value, t)])
        on_surface, normals = geometry.evaluate(uv)
        assert abs(along(direction)(on_surface, normals)).max() < 1e-7
        assert np.linalg.norm(on_surface - p, axis=1).max() < 1e-7
        length += 5 * (curve.last - curve.first)
    if direction != (0, -1, 0):  # there the silhouette lies on the line where the sphere was cut in two
        assert length == pytest.approx(2 * math.pi * 5, rel=1e-6)


@pytest.mark.parametrize("direction", [(1, 0, 0), (1, 1, 0), (7, 5, 3)])
def test_silhouettes_of_a_cylinder_are_two_lines(direction):
    curves = [c for _, c in curves_on(fx.cylinder(), direction)]
    assert len(curves) == 2 and all(isinstance(c.curve, Geom_Line) for c in curves)
    assert [c.last for c in curves] == pytest.approx([20, 20])


def test_torus_sideways_has_curves_that_cross():
    """n . X = cos(u) cos(v): the curves u = 90 degrees and v = 90 degrees cross. 4 faces, 4 arms each."""
    curves = [c for _, c in curves_on(fx.torus(), (1, 0, 0))]
    assert len(curves) == 16 and all(isinstance(c.curve, Geom_Circle) for c in curves)
    # two full circles r 10 (top and bottom) and two r 3 (left and right)
    assert sum(c.last * c.curve.Radius() for c in curves) == pytest.approx(2 * math.pi * (2 * 10 + 2 * 3))


def bumpy_face():
    """z = 2 sin(x) cos(0.8 y) over 14 x 12, as one B-spline face."""
    surface, error = fit_surface(lambda x, y: np.stack([x, y, 2 * np.sin(x) * np.cos(0.8 * y)], axis=1), (0, 14), (0, 12), 1e-6)
    assert error < 1e-6
    return BRepBuilderAPI_MakeFace(surface, 1e-7).Face()


@pytest.mark.parametrize("direction", [(1, 0, 0), *(pytest.param(d, marks=pytest.mark.slow) for d in [(1, 0, 1), (2, 1, 1.5), (0.3, 1, 0.2)])])
def test_bumpy_face_is_cut_into_as_many_pieces_as_a_dense_plot_shows(direction):
    face = bumpy_face()
    x, y = np.meshgrid(np.linspace(0, 14, 1500), np.linspace(0, 12, 1300), indexing="ij")
    dx, dy = 2 * np.cos(x) * np.cos(0.8 * y), -1.6 * np.sin(x) * np.sin(0.8 * y)
    front = -dx * direction[0] - dy * direction[1] + direction[2] > 0
    want = ndimage.label(front)[1] + ndimage.label(~front)[1]
    assert want > 5
    curves = trace(FaceGeometry(face), along(direction))
    pieces = split_faces([face], [curves]).faces
    assert len(pieces) == want
    assert sum(map(area, pieces)) == pytest.approx(area(face), rel=1e-6)


@pytest.mark.parametrize("direction", [d if d in ((1, 0, 0), (7, 5, 3)) else pytest.param(d, marks=pytest.mark.slow) for d in DIRECTIONS])
@pytest.mark.parametrize("name", fx.BODIES)
def test_split_bodies_stay_closed(name, direction):
    body = prepare(fx.BODIES[name]())
    split = split_body(body, along(direction))
    for parent, pieces in zip(split.parents, split.pieces):
        assert sum(map(area, pieces)) == pytest.approx(area(parent), rel=1e-6)
        for piece in pieces:
            assert BRepCheck_Analyzer(piece).IsValid()
            geometry = FaceGeometry(piece)
            samples = FaceSampler(piece, (15, 15)).sample()
            values = along(direction)(samples.points[samples.inside], samples.normals[samples.inside])
            assert values.size == 0 or values.min() > -1e-6 or values.max() < 1e-6, geometry.type
    uses = {}
    edges = ShapeMap()
    for face in split.faces:
        for e in explore(face, TopAbs_EDGE):
            if not BRep_Tool.Degenerated_s(e):
                uses.setdefault(edges.add(e), []).append(e.Orientation())
    assert all(len(u) == 2 and u[0] != u[1] for u in uses.values())  # every edge joins two pieces


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(fx.round_head_pin, id="pin"),
        pytest.param(lambda: Cylinder(2, 6) + Pos(0, 0, 3) * Sphere(2) + Pos(0, 0, -3) * Sphere(2), id="capsule"),
        pytest.param(lambda: Box(4, 4, 4) + Pos(0, 0, 2) * Sphere(1.5), id="dome on a box"),
    ],
)
def test_prepare_half_spheres(make):
    """Bodies that only broke in prepare(): ShapeDivideClosed flagged a former seam as not same-parameter."""
    body = make().solid()
    solid = prepare(body)
    assert BRepCheck_Analyzer(solid).IsValid()
    assert all(BRep_Tool.SameParameter_s(e) and BRep_Tool.SameRange_s(e) for e in unique(solid, TopAbs_EDGE))
    assert volume(solid) == pytest.approx(volume(body.wrapped), rel=1e-9)


def test_fitted_torus_patch():
    tolerance = 1e-6
    f = lambda u, v: np.stack([(10 + 3 * np.cos(v)) * np.cos(u), (10 + 3 * np.cos(v)) * np.sin(u), 3 * np.sin(v)], axis=1)
    surface, error = fit_surface(f, (0, 2), (-1, 3), tolerance)
    assert error < tolerance
    u, v = np.random.default_rng(6).uniform((0, -1), (2, 3), (3000, 2)).T
    p = np.array([[q.X(), q.Y(), q.Z()] for q in (surface.Value(float(a), float(b)) for a, b in zip(u, v))])
    assert abs(np.hypot(np.hypot(p[:, 0], p[:, 1]) - 10, p[:, 2]) - 3).max() < tolerance
    assert np.linalg.norm(p - f(u, v), axis=1).max() < 2 * tolerance  # same parameters, not only the same surface


def test_fitted_curve():
    f = lambda t: np.stack([np.cos(t), np.sin(t), 0.1 * t**2], axis=1)
    spline, error = fit_curve(f, 0, 5, 1e-8)
    t = np.linspace(0, 5, 777)
    assert error < 1e-8 and np.linalg.norm(spline(t) - f(t), axis=1).max() < 2e-8


def test_volume():
    assert volume(fx.sphere().wrapped) == pytest.approx(4 / 3 * math.pi * 125, rel=1e-6)
    assert volume(fx.torus().wrapped) == pytest.approx(2 * math.pi**2 * 10 * 9, rel=1e-6)
    assert volume(fx.nurbs_blob().wrapped) == pytest.approx(volume(prepare(fx.nurbs_blob())), rel=1e-6)


def torus_shadow_volume(vector, n=1500):
    """Volume a torus R 10, r 3 covers, without any solid: along each line the torus covers one or two intervals, given
    by a polynomial of degree 4. The move makes them longer by its length, until they meet."""
    length = np.linalg.norm(vector)
    d = np.array(vector) / length
    across = np.linalg.svd(d[None])[2][1:]
    h = 2 * 13.2 / n
    x = (np.arange(n) + 0.5) * h - 13.2
    total = 0.0
    for part in np.array_split(x, 12):
        a, b = np.meshgrid(x, part)
        o = (a[..., None] * across[0] + b[..., None] * across[1]).reshape(-1, 3)
        k = (o * o).sum(axis=1) + 91
        companion = np.zeros((len(o), 4, 4))
        companion[:, 1, 0] = companion[:, 2, 1] = companion[:, 3, 2] = 1
        companion[:, 0, 3] = -(k**2 - 400 * (o[:, 0] ** 2 + o[:, 1] ** 2))
        companion[:, 1, 3] = 800 * (o[:, 0] * d[0] + o[:, 1] * d[1])
        companion[:, 2, 3] = -(2 * k - 400 * (d[0] ** 2 + d[1] ** 2))
        roots = np.linalg.eigvals(companion)
        roots = np.sort(np.where(abs(roots.imag) < 1e-7, roots.real, np.inf), axis=1)
        hits = np.isfinite(roots).sum(axis=1)
        one, two = roots[hits == 2], roots[hits == 4]
        total += (one[:, 1] - one[:, 0] + length).sum()
        total += (two[:, 1] - two[:, 0] + two[:, 3] - two[:, 2] + np.minimum(two[:, 2] - two[:, 1], length) + length).sum()
    return total * h * h


@pytest.mark.slow
def test_volume_of_a_swept_torus():
    """OCCT's adaptive integration is 1 % off here."""
    solid = swept_volume(fx.torus(), LinearMotion((10.648, 12.382, 0.553))).solid
    assert volume(solid.wrapped) == pytest.approx(torus_shadow_volume((10.648, 12.382, 0.553)), rel=2e-4)
