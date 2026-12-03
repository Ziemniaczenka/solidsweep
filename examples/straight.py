"""Straight solid sweeps, to look at.

Cells: Setup → Gallery → Difficult moves → Real part → Where the time goes.
"""

# %% Setup
import sys
from pathlib import Path
from time import perf_counter

from build123d import *
from ocp_vscode import show

from solidsweep import LinearMotion, solid_sweep, swept_volume

TESTS = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(TESTS))
import fixtures  # the test bodies


# %% Gallery: gray = the body, orange = what it covers. Rows = moves, columns = the test bodies
MOVES = [(10, 0, 0), (0, 0, 10), (10, 10, 0), (1, 2, -5)]

bodies, sweeps = [], []
for row, move in enumerate(MOVES):
    for column, make in enumerate(fixtures.BODIES.values()):
        spot, body = Pos(column * 50, -row * 50, 0), make()
        bodies.append(spot * body)
        sweeps.append(spot * solid_sweep(body, move))
show(Compound(bodies), Compound(sweeps), names=["bodies", "swept"], colors=["gray", "orange"], alphas=[1, 0.45])


# %% Difficult moves: OCCT's fuse can't do these, the cell method can. Takes about 1.5 minutes
DIFFICULT = [
    (fixtures.torus, (10.648, 12.382, 0.553)),  # the inside of the ring runs into itself, its silhouettes fold
    (fixtures.nurbs_blob, (4.942, 5.869, -2.469)),
    (fixtures.circle_to_square, (-8.467, -2.414, -5.928)),
]
bodies, sweeps = [], []
for column, (make, move) in enumerate(DIFFICULT):
    spot, body = Pos(column * 45, 0, 0), make()
    start = perf_counter()
    result = swept_volume(body, LinearMotion(move))
    print(f"{make.__name__:17} {perf_counter() - start:3.0f} s, {len(result.solid.faces())} faces, cell method: {result.report.fallback_used}")
    bodies.append(spot * body)
    sweeps.append(spot * result.solid)
show(Compound(bodies), Compound(sweeps), names=["bodies", "swept"], colors=["gray", "orange"], alphas=[1, 0.45])


# %% Real part: the room a cable guide needs to be pulled out of a block. Try other moves
MOVE = (0, 10, 5)
guide = import_step(TESTS / "data" / "ffc_guide.step").solids()[0]
room = solid_sweep(guide, MOVE)
block = Pos(0, -5, 1) * Box(34, 28, 12) - room
show(block, guide, room, names=["block", "guide", "room"], colors=["lightblue", "gray", "orange"], alphas=[0.5, 1, 0.3])


# %% Where the time goes, and how the result was made
start = perf_counter()
report = swept_volume(guide, LinearMotion(MOVE)).report
print(f"{report.body_faces} faces, {report.pieces} after cutting, {report.front} move outwards, {report.fused} of them had to be fused")
print(f"largest error of a fitted curve: {report.fit_error:.1e} mm")
print(", ".join(f"{stage} {seconds:.2f} s" for stage, seconds in report.timings.items()), f"| total {perf_counter() - start:.2f} s")

# %%
