"""The README's figures, drawn from the code: they change when the engine does.

    sweeps.png    three moves: the body at a few places on its way (blue), and what it covers (orange)
    in_parts.png  the same three results cut out of a block, which is cut open: the room the body needs
    faces.png     the pin's result beside a union of copies: real faces (colored by kind), not steps
    turns.png     where turns work: an axis through flat faces (any angle), and through a curved surface (full turns only)

Run it as a script, or cell by cell: each cell writes its picture into docs/. About a minute in all.
Needs Pillow (pip install -e ".[tools]").

Cells: Setup → Sweeps → In parts → Faces → Turns.
"""

# %% Setup
import importlib
import sys
import time
from pathlib import Path

import numpy as np
from build123d import *
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # the folder with render.py
    sys.path.insert(0, str(HERE))
import render  # noqa: E402

importlib.reload(render)  # the console keeps the OLD module until you reload it
from render import View, fit, text  # noqa: E402

from solidsweep import solid_revolve, solid_sweep  # noqa: E402

DOCS = HERE.parent / "docs"
BODY = (150, 175, 215)  # the moving body
SWEEP = (245, 150, 50)  # what it covers
PART, PART_CUT = (205, 205, 200), (150, 170, 200)  # a block the sweep is cut out of: outside, cut faces
GHOST = 0.45, 0.12  # how much of the sweep's color lies over the background, and over the bodies inside it
LOOK = (-1, 1.6, -1.1)  # from the front left, above
PANEL = (600, 520)  # pixels
KINDS = {  # the color of a face in faces.png, by the kind of its surface
    GeomType.PLANE: ("plane", (170, 185, 205)),
    GeomType.CYLINDER: ("cylinder", (245, 160, 70)),
    GeomType.CONE: ("cone", (240, 200, 80)),
    GeomType.SPHERE: ("sphere", (120, 190, 120)),
    GeomType.TORUS: ("torus", (95, 175, 165)),
    GeomType.BSPLINE: ("spline", (185, 135, 205)),
}
OTHER = ("other", (200, 120, 120))


# The three moves of the README's first example. Each returns the body, a name for the title, and the move:
# (vector or path,) for solid_sweep, (axis, degrees) for solid_revolve
def plug_move():
    """A plug with rounded sides and a grip slides into its socket, at a slant."""
    plug = fillet(Box(9, 4, 3.2).edges().filter_by(Axis.Y), 1.4)
    plug = fillet((plug + Pos(0, -3, 0) * Box(12, 3, 6)).edges().group_by(Axis.Y)[0], 0.8)
    return plug, "solid_sweep(plug, vector)", (Vector(0, 18, 4),)


def pin_move():
    """A pin with a rounded top runs along a straight line and a quarter circle."""
    pin = fillet(Cylinder(2, 6).edges().group_by(Axis.Z)[-1], 1.5)
    track = Line((0, 0), (16, 0)) + CenterArc((16, 14, 0), 14, -90, 90)
    return pin, "solid_sweep(pin, path)", (track,)


def lever_move():
    """A lever turns by 75° about its hub."""
    lever = Pos(15, 0, 0) * Box(30, 6, 4) + Cylinder(5, 8) - Cylinder(2, 8)
    lever = fillet(lever.edges().filter_by(Axis.Z).group_by(Axis.X)[-1], 2.5)
    return lever, "solid_revolve(lever, axis, 75)", (Axis.Z, 75)


MOVES = [plug_move, pin_move, lever_move]


def swept(body, move):
    return solid_sweep(body, move[0]) if len(move) == 1 else solid_revolve(body, *move)


def copies(body, move, count=4):
    """The body at `count` places on its way. In a turn, each copy leaves out what the earlier ones cover (the hub
    of a lever): faces that lie on each other flicker in the picture."""
    if len(move) == 2:
        axis, degrees = move
        placed = [body.rotate(axis, degrees * k / (count - 1)) for k in range(count)]
        return [placed[0]] + [p - Part(placed[:k]).fuse() if k > 1 else p - placed[0] for k, p in enumerate(placed) if k]
    path = move[0]
    if isinstance(path, Vector):
        return [Pos(path * (k / (count - 1))) * body for k in range(count)]
    start = path.position_at(0)
    return [Pos(path.position_at(k / (count - 1)) - start) * body for k in range(count)]


def ghost(bodies, sweep, view, title=""):
    """The bodies seen through the sweep: two renders blended, the bodies only lightly. Outside the sweep both are white."""
    shown = render.render([(b, BODY, None) for b in bodies], view)
    cover = render.render([(sweep, SWEEP, None)], view)
    on_body = Image.fromarray(((np.asarray(shown) < 250).any(axis=2) * 255).astype(np.uint8))
    im = Image.blend(shown, cover, GHOST[0])
    im.paste(Image.blend(shown, cover, GHOST[1]), mask=on_body)
    if title:
        text(im, (im.size[0] / 2, 18), title, size=30, anchor="ma")
    return im


def cut_open(sweep, margin=3.0):
    """A block around the sweep with the sweep cut out, and its top half taken off at the sweep's middle height."""
    box = sweep.bounding_box()
    block = Pos(box.center()) * Box(box.size.X + 2 * margin, box.size.Y + 2 * margin, box.size.Z + 2 * margin) - sweep
    plane = Plane.XY.offset(box.center().Z)
    return split(block, plane, keep=Keep.BOTTOM), plane


def side_by_side(images):
    out = Image.new("RGB", (sum(im.size[0] for im in images), max(im.size[1] for im in images)), "white")
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.size[0]
    return out


# %% Sweeps: the three moves of the README's first example
if __name__ == "__main__":
    started, panels, results = time.perf_counter(), [], []
    for make in MOVES:
        body, name, move = make()
        sweep = swept(body, move)
        results.append(sweep)
        view = fit(View(LOOK, size=PANEL), [sweep], pad=(0, 60, 0, 0))
        panels.append(ghost(copies(body, move), sweep, view, name))
        print(f"{name}: {time.perf_counter() - started:.0f} s")
    side_by_side(panels).save(DOCS / "sweeps.png")
    print("docs/sweeps.png")


# %% In parts: each result cut out of a block, the block cut open at the middle height of the move
if __name__ == "__main__":
    panels = []
    for sweep, title in zip(results, ("block - solid_sweep(...)", "block - solid_sweep(...)", "block - solid_revolve(...)")):
        part, plane = cut_open(sweep)
        o, n = plane.origin, plane.z_dir
        view = fit(View(LOOK, size=PANEL), [part], pad=(0, 60, 0, 0))
        im = render.render([(part, PART, PART_CUT)], view, cut=[((o.X, o.Y, o.Z), (n.X, n.Y, n.Z))], smooth=False)
        panels.append(text(im, (im.size[0] / 2, 18), title, size=30, anchor="ma"))
    side_by_side(panels).save(DOCS / "in_parts.png")
    print(f"docs/in_parts.png, {time.perf_counter() - started:.0f} s in all")


# %% Faces: the pin's result, its faces colored by kind, beside a union of 12 copies of the pin
if __name__ == "__main__":
    body, _, move = pin_move()
    result = results[1]
    union = Part(copies(body, move, 12)).fuse()
    view = fit(View(LOOK, size=(900, 520)), [result], pad=(0, 70, 0, 50))
    left = render.render([(union, BODY, None)], view, smooth=False)
    text(left, (450, 18), "12 copies, fused: steps", size=30, anchor="ma")
    kinds = [KINDS.get(f.geom_type, OTHER) for f in result.faces()]
    right = render.render([(f, color, None) for f, (_, color) in zip(result.faces(), kinds)], view)
    text(right, (450, 18), f"solid_sweep(pin, path): {len(kinds)} faces", size=30, anchor="ma")
    draw, x = ImageDraw.Draw(right), 40
    for name, color in sorted(set(kinds)):
        draw.rectangle([x, 470, x + 24, 494], fill=color, outline=(40, 40, 50))
        text(right, (x + 32, 468), name, size=24)
        x += 50 + 14 * len(name)
    side_by_side([left, right]).save(DOCS / "faces.png")
    print(f"docs/faces.png: {', '.join(f'{sum(k == kind for k in kinds)} {kind[0]}' for kind in sorted(set(kinds)))}")


# %% Turns: the axis through flat faces square to it works (here at 200). Through a curved surface at a point,
# partial turns aren't supported yet (a SweepError names the point): a full turn works
if __name__ == "__main__":
    axis_at = lambda view, low, high: (view.px((0, 0, low)), view.px((0, 0, high)))

    def with_axis(im, view, low, high):
        draw = ImageDraw.Draw(im)
        (x0, y0), (x1, y1) = axis_at(view, low, high)
        for k in range(0, 40, 2):  # dashed
            a, b = k / 40, (k + 1) / 40
            draw.line([(x0 + a * (x1 - x0), y0 + a * (y1 - y0)), (x0 + b * (x1 - x0), y0 + b * (y1 - y0))], fill=(200, 40, 40), width=3)
        return im

    # a solid hub, so the axis passes through its flat ends. Without the fillet: lever_move()'s fails at 200 (Dec 16, 2026)
    lever = Pos(15, 0, 0) * Box(30, 6, 4) + Cylinder(5, 8)
    hub_turn = solid_revolve(lever, Axis.Z, 200)
    pin = Rot(90, 0, 0) * Cylinder(1.5, 16)  # lies along Y, the axis Z passes through its round side
    pin_turn = solid_revolve(pin, Axis.Z, 360)
    panels = []
    for bodies, sweep, title, note in (
        (copies(lever, (Axis.Z, 200)), hub_turn, "axis through flat faces", "200: works"),
        ([pin], pin_turn, "axis through a round face", "360: works, less: not yet"),
    ):
        view = fit(View(LOOK, size=(600, 520)), [sweep], pad=(0, 60, 0, 60))
        im = with_axis(ghost(bodies, sweep, view, title), view, -9, 9)
        panels.append(text(im, (300, 480), note, size=26, anchor="ma"))
    side_by_side(panels).save(DOCS / "turns.png")
    print(f"docs/turns.png, {time.perf_counter() - started:.0f} s in all")

# %%
