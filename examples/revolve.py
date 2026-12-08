"""Solid revolves, to look at.

Cells: Setup → Gallery → Through the axis → A groove → Room for a lever → What doesn't work yet.
"""

# %% Setup
import sys
from pathlib import Path
from time import perf_counter

from build123d import *
from ocp_vscode import show

from solidsweep import RevolveMotion, SweepError, solid_revolve, swept_volume

TESTS = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(TESTS))
import fixtures  # the test bodies

AXIS = Cylinder(0.3, 40)  # to show the Z axis


# %% Gallery: gray = the body, orange = what it covers, black = the axis. Rows = 90°, 270° and a full turn about Z. About 2 minutes
BODIES = {
    "box beside the axis": Pos(15, 0, 4) * Box(10, 6, 8),
    "filleted box": Pos(20, 0, 0) * fixtures.filleted_box(),
    "box across the axis": Pos(2, 0, 4) * Box(10, 6, 8),
    "lever with a hub": Box(40, 6, 4) + Cylinder(5, 8),
}
bodies, sweeps, axes = [], [], []
for row, degrees in enumerate((90, 270, 360)):
    for column, (name, body) in enumerate(BODIES.items()):
        spot = Pos(column * 80, -row * 80, 0)
        start = perf_counter()
        sweeps.append(spot * solid_revolve(body, Axis.Z, degrees))
        print(f"{name:20} {degrees:3}°  {perf_counter() - start:4.1f} s")
        bodies.append(spot * body)
        axes.append(spot * AXIS)
show(Compound(bodies), Compound(sweeps), Compound(axes), names=["bodies", "swept", "axes"], colors=["gray", "orange", "black"], alphas=[1, 0.45, 1])


# %% Through the axis: a full turn works for every body, also where the axis passes through its surface
PIERCED = {
    "pin across the axis": Rot(0, 90, 0) * Cylinder(3, 30),
    "tilted cone": Rot(20, 0, 0) * Cone(5, 0, 10),
    "ball beside the axis": Pos(3, 0, 0) * Sphere(5),
}
bodies, sweeps, axes = [], [], []
for column, (name, body) in enumerate(PIERCED.items()):
    spot = Pos(column * 50, 0, 0)
    start = perf_counter()
    sweeps.append(spot * solid_revolve(body))
    print(f"{name:20} {perf_counter() - start:4.1f} s")
    bodies.append(spot * body)
    axes.append(spot * AXIS)
show(Compound(bodies), Compound(sweeps), Compound(axes), names=["bodies", "swept", "axes"], colors=["gray", "orange", "black"], alphas=[1, 0.3, 1])


# %% A groove: the room a ball needs to run around a shaft
shaft = Cylinder(15, 10)
ball = Pos(15, 0, 0) * Sphere(2)
grooved = shaft - solid_revolve(ball)
show(grooved, ball, names=["shaft", "ball"], colors=["lightblue", "gray"])


# %% Room for a lever: it turns by 75° about its hub, inside a case. Try other angles
lever = Pos(15, 0, 0) * Box(40, 6, 4) + Cylinder(5, 8)
room = solid_revolve(lever, Axis.Z, 75)
case = Pos(10, 15, 0) * Box(60, 60, 12) - room
show(case, lever, room, names=["case", "lever", "room"], colors=["lightblue", "gray", "orange"], alphas=[0.5, 1, 0.3])


# %% What doesn't work yet: a partial turn of a body whose surface the axis passes through at a point
try:
    solid_revolve(PIERCED["pin across the axis"], Axis.Z, 90)
except SweepError as problem:
    print(str(problem).splitlines()[0])

result = swept_volume(PIERCED["pin across the axis"].solid(), RevolveMotion(Axis.Z, 360))  # what a full turn reports
print(result.report)
