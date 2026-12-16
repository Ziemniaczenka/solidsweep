"""Solid sweeps along curved paths, without rotation, to look at.

Cells: Setup → Gallery → A track for a pin → Tight bends → Your own part.
"""

# %% Setup
import sys
from pathlib import Path
from time import perf_counter

from build123d import *
from ocp_vscode import show

from solidsweep import PathMotion, SweepError, solid_sweep, swept_volume

TESTS = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(TESTS))
import fixtures  # the test bodies and paths

# %% Gallery: gray = the body at the start, orange = what it covers. Rows = paths, columns = bodies. Takes about 2 minutes
BODIES = [fixtures.sphere, fixtures.cylinder, fixtures.box, fixtures.l_shape, fixtures.tombstone, fixtures.filleted_box]
PATHS = [fixtures.quarter_arc, fixtures.s_curve, fixtures.planar_spline, fixtures.corner_polyline]

bodies, sweeps, lines = [], [], []
for row, make_path in enumerate(PATHS):
    for column, make_body in enumerate(BODIES):
        spot, body, path = Pos(column * 140, -row * 120, 0), make_body(), make_path()
        start = perf_counter()
        bodies.append(spot * body)
        sweeps.append(spot * solid_sweep(body, path))
        lines.append(spot * Pos(-(path @ 0)) * path)  # only the shape of a path counts: the body starts where it is
        print(f"{make_body.__name__:13} {make_path.__name__:16} {perf_counter() - start:3.0f} s")
show(Compound(bodies), Compound(sweeps), Compound(lines), names=["bodies", "swept", "paths"], colors=["gray", "orange", "black"], alphas=[1, 0.45, 1])


# %% A track for a pin: straight, then around a corner. The pin slides in a block and keeps its orientation
track = Line((0, 0), (20, 0)) + CenterArc((20, 15, 0), 15, -90, 90)
pin = fillet(Box(8, 5, 6).edges().filter_by(Axis.Z), 1.5)
block = Pos(15, 10, -1) * Box(60, 45, 8) - solid_sweep(pin, track)
show(block, pin, track, names=["block", "pin", "track"], colors=["lightblue", "gray", "black"], alphas=[0.6, 1, 1])


# %% Tight bends: the path bends more than the body, so the surface it draws folds back over itself.
# Gluing the faces can't solve this, the cell method can
bodies, sweeps = [], []
for column, (body, path) in enumerate(
    [(Sphere(10), fixtures.tight_arc()), (Cylinder(10, 5), fixtures.tight_arc()), (fixtures.crowned_block(), fixtures.spline_through_r50())]
):
    spot, body = Pos(column * 45, 0, 0), body.solid()
    result = swept_volume(body, PathMotion(path))
    print(f"{len(result.solid.faces())} faces, cell method: {result.report.fallback_used}")
    bodies.append(spot * body)
    sweeps.append(spot * result.solid)
show(Compound(bodies), Compound(sweeps), names=["bodies", "swept"], colors=["gray", "orange"], alphas=[1, 0.45])


# %% Your own part: change the file and the path. A part of 79 faces takes about half a minute
part = import_step(TESTS / "data" / "ffc_guide.step").solids()[0]
path = Plane.YZ * CenterArc((0, 0, 0), 40, 0, 45)
try:
    room = solid_sweep(part, path)
    show(part, room, names=["part", "room"], colors=["gray", "orange"], alphas=[1, 0.4])
except SweepError as problem:  # never a wrong solid: it says what was tried
    print(problem)

# %%
