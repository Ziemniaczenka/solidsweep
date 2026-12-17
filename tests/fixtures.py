"""Bodies and paths of the test catalogue (mm)."""

import math
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from build123d import *
from OCP.BRep import BRep_Tool
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_SHELL

from solidsweep.engine.assemble import GAP
from solidsweep.geom.measure import rough_volume
from solidsweep.geom.prepare import largest_tolerance
from solidsweep.geom.topo import explore
from solidsweep.motion import Motion
from solidsweep.oracle import SweptOracle, boundary_check, mc_compare

TOLERANCE = 1e-4  # mm, what swept_volume() uses by default
POINTS, ON_SURFACE = 1000, 200  # per comparison with the oracle. pytest --slow sets more, see conftest.py


def assert_valid_solid(shape) -> Solid:
    """Exactly one valid, closed solid with a positive volume. Returns it."""
    solids = shape.solids()
    assert len(solids) == 1, f"{len(solids)} solids instead of 1"
    solid = solids[0]
    assert BRepCheck_Analyzer(solid.wrapped).IsValid(), "BRepCheck says the solid is invalid"
    for shell in explore(solid.wrapped, TopAbs_SHELL):
        assert BRep_Tool.IsClosed_s(shell), "open shell"
    assert solid.volume > 0, f"volume {solid.volume}"
    assert (gap := largest_tolerance(solid.wrapped)) < GAP, f"a tolerance of {gap:.2g} mm"  # it can hide any gap
    return solid


def assert_covers(solid: Solid, body: Solid, motion: Motion, points: int | None = None) -> None:
    """Compare with the definition of the swept volume, at random points and on the solid's surface."""
    oracle = SweptOracle(body, motion)
    found = mc_compare(solid, motion, body, points or POINTS, TOLERANCE, oracle=oracle)
    assert len(found.missed) == len(found.too_much) == 0
    assert abs(rough_volume(solid.wrapped)[0] - found.volume) < 3 * found.sigma
    assert boundary_check(solid, motion, body, ON_SURFACE, oracle=oracle).max() < 2 * TOLERANCE


def mesh_volume(shape) -> float:
    """Of a fine mesh. A bit too small, but always by the same amount: for comparing two results with folds. See geom/measure.py"""
    BRepMesh_IncrementalMesh(shape, 0.02, False, 0.02, True)
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, True, False, True)
    return props.Mass()


# --- bodies
def box():
    return Box(20, 10, 5).solid()


def cylinder():
    return Cylinder(5, 20).solid()


def sphere():
    return Sphere(5).solid()


def cone():
    return Cone(5, 2, 10).solid()


def torus():
    return Torus(10, 3).solid()


def filleted_box():
    return fillet(Box(20, 10, 5).edges(), 2).solid()


def l_shape():
    """20 x 20 x 5 without the 12 x 12 corner at +X +Y."""
    return (Box(20, 20, 5) - Pos(4, 4, 0) * Box(12, 12, 5)).solid()


TOMBSTONE_HOLE = 8 * 6 / 2
TOMBSTONE_PROFILE = 20 * 20 + math.pi * 10**2 / 2


def tombstone():
    """20 x 20 with a half circle r 10 on top (+Y), 5 thick, with a triangular through-hole (legs 8 and 6)."""
    profile = Rectangle(20, 20) + Pos(0, 10) * Circle(10)
    hole = make_face(Polyline((-4, -2), (4, -2), (-4, 4), close=True))
    return extrude(profile - hole, 5).solid()


def plate_with_holes():
    return (Box(30, 20, 4) - [Pos(x, 0, 0) * Cylinder(3, 4) for x in (-8, 8)]).solid()


def cavity_box():
    return (Box(20, 20, 20) - Box(10, 10, 10)).solid()


def nurbs_blob():
    """Loft through 3 closed splines of different shapes: one freeform side face and two flat ends."""

    def section(z, a, b, wobble, turn):
        angles = [2 * math.pi * k / 8 for k in range(8)]
        points = [
            (a * (1 + wobble * math.cos(3 * w)) * math.cos(w + turn), b * (1 + wobble * math.cos(3 * w)) * math.sin(w + turn), z) for w in angles
        ]
        return Face(Wire([Spline(*points, periodic=True)]))

    return loft([section(0, 6, 4, 0.08, 0), section(7, 8, 6, 0.12, 0.3), section(14, 5, 5, 0.05, 0.6)]).solid()


def circle_to_square():
    """Loft from a circle to a rounded rectangle: ruled freeform faces, some of them saddle-shaped."""
    return loft([Circle(4), Pos(0, 0, 7) * RectangleRounded(6, 5, 1)]).solid()


@lru_cache
def _step_round_trip():
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "tombstone.step"
        export_step(Part([tombstone()]), file)
        return import_step(file).solids()[0]


def step_round_trip():
    return _step_round_trip()


@lru_cache
def ffc_guide():
    """A real part with 79 faces: the cable guide of the ReThink keyboard adapter. Slow, so it isn't in BODIES."""
    return import_step(Path(__file__).parent / "data" / "ffc_guide.step").solids()[0]


def crowned_block():
    """20 x 10 x 5 block whose +Y side is a cylinder face r 50. For the fold case T-F11."""
    side = RadiusArc((10, 5), (-10, 5), -50)
    if side.arc_center.Y > 0:
        side = RadiusArc((10, 5), (-10, 5), 50)
    return extrude(make_face(side + Polyline((-10, 5), (-10, -5), (10, -5), (10, 5))), 5).solid()


def round_head_pin():
    """Cylinder r 2, 6 long, with a half sphere on top: a Boolean. OCCT's cut of its closed faces left the quarter spheres
    invalid until Dec 17, 2026 (an edge flagged as not same-parameter). Not in BODIES: tested where it broke."""
    return (Cylinder(2, 6) + Pos(0, 0, 3) * Sphere(2)).solid()


BODIES = {
    f.__name__: f
    for f in (
        box,
        cylinder,
        sphere,
        cone,
        torus,
        filleted_box,
        l_shape,
        tombstone,
        plate_with_holes,
        cavity_box,
        nurbs_blob,
        circle_to_square,
        step_round_trip,
        crowned_block,
    )
}


# --- paths
VECTORS = [(10, 0, 0), (10, 10, 0), (7, 5, 3)]


def quarter_arc():
    return CenterArc((0, 0, 0), 40, 0, 90)


def s_curve():
    """Two tangent quarter arcs R 40 that turn opposite ways."""
    return Wire([CenterArc((0, 0, 0), 40, 0, 90).edge(), CenterArc((0, 80, 0), 40, 270, -90).edge()])


def planar_spline():
    return Spline((0, 0), (25, 12), (50, 5), (75, -12), (100, 0))


def helix():
    return Helix(pitch=30, height=45, radius=20)


def spline_3d():
    return Spline((0, 0, 0), (20, 10, 5), (40, 5, 20), (60, -10, 25), (80, 0, 45))


def corner_polyline():
    return Polyline((0, 0), (30, 0), (30, 30))


def circle():
    return CenterArc((0, 0, 0), 40, 0, 360)


def tight_arc():
    """R 8: tighter than the r 10 sphere that is swept along it in T-F10."""
    return CenterArc((0, 0, 0), 8, 0, 90)


def spline_through_r50():
    """Starts along +X and bends to +Y. The bend radius shrinks from infinity to 20 and passes 50 at 5.7 degrees.

    (A clothoid: curvature = 0.002 * length.)
    """
    s = np.linspace(0, 25, 2001)
    angle = 0.001 * s**2
    step = np.diff(s)[0]
    x, y = (np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2) * step]) for f in (np.cos(angle), np.sin(angle)))
    return Spline(*((x[i], y[i]) for i in range(0, 2001, 250)), tangents=[(1, 0), (math.cos(angle[-1]), math.sin(angle[-1]))])


PATHS = {f.__name__: f for f in (quarter_arc, s_curve, planar_spline, helix, spline_3d, corner_polyline, circle, tight_arc, spline_through_r50)}
