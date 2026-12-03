"""Straight solid sweeps, to look at.

Cells: Setup → Gallery → Real part → Where the time goes.
"""

# %% Setup
import sys
from pathlib import Path
from time import perf_counter

from build123d import *
from ocp_vscode import show

from solidsweep import LinearMotion, solid_sweep, swept_volume

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import fixtures


# %% Gallery: gray = the body, orange = what it covers. Rows = moves, columns = the test bodies
MOVES = [(10, 0, 0), (0, 0, 10), (10, 10, 0), (1, 2, -5)]

bodies, sweeps = [], []
for row, move in enumerate(MOVES):
    for column, make in enumerate(fixtures.BODIES.values()):
        spot, body = Pos(column * 50, -row * 50, 0), make()
        bodies.append(spot * body)
        sweeps.append(spot * solid_sweep(body, move))
show(Compound(bodies), Compound(sweeps), names=["bodies", "swept"], colors=["gray", "orange"], alphas=[1, 0.45])


# %% Real part: the room a cable guide needs to be pulled out of a block. Try other moves
MOVE = (0, 10, 5)
guide = fixtures.ffc_guide()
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
