# solidsweep

Solid sweep for [build123d](https://github.com/gumyr/build123d): the volume a solid covers while it slides along a path or turns about an axis, as one exact solid. Subtract it from a part to make room for whatever moves past it: a pin running in a groove, a lever swinging on its hub, or a board on its way into a case when the parts are put together.

![Three moves: a plug sliding into its socket at a slant, a pin with a rounded top running along a line and a quarter circle, and a lever turning by 75° about its hub. The body at a few places on its way in blue, what it covers in orange](docs/sweeps.png)

```python
from build123d import *
from solidsweep import solid_revolve, solid_sweep

# a plug with rounded sides and a grip slides into its socket, at a slant
plug = fillet(Box(9, 4, 3.2).edges().filter_by(Axis.Y), 1.4)
plug = fillet((plug + Pos(0, -3, 0) * Box(12, 3, 6)).edges().group_by(Axis.Y)[0], 0.8)
room = solid_sweep(plug, (0, 18, 4))

# a pin with a rounded top runs along a line and a quarter circle
pin = fillet(Cylinder(2, 6).edges().group_by(Axis.Z)[-1], 1.5)
track = Line((0, 0), (16, 0)) + CenterArc((16, 14, 0), 14, -90, 90)
groove = solid_sweep(pin, track)

# a lever turns by 75° about its hub
lever = Pos(15, 0, 0) * Box(30, 6, 4) + Cylinder(5, 8) - Cylinder(2, 8)
lever = fillet(lever.edges().filter_by(Axis.Z).group_by(Axis.X)[-1], 2.5)
swing = solid_revolve(lever, Axis.Z, 75)

block = Pos(15, 7, -2) * Box(40, 24, 6) - groove  # the room the pin needs, cut out of a block
```

![The three results cut out of blocks, which are cut open: the plug's slanted socket, the pin's groove, the lever's fan-shaped room around its hub](docs/in_parts.png)

build123d's own `sweep()` and `revolve()` move a 2D sketch; these move a solid. The result has real faces (planes, cylinders, tori, splines), not the steps of many copies fused together:

![Left: 12 copies of the pin along the path, fused, with steps between them. Right: the result of solid_sweep, 14 faces colored by kind: cylinders, planes and tori](docs/faces.png)

> [!IMPORTANT]
> Most of this repository was written by AI: the code, its tests, the tools and much of the text, from the author's ideas and requirements, then used in real project by the author. Every result is checked against the definition of the swept volume before you get it, and the tests compare results with code that doesn't share the engine that builds them.
>
> Do with that information as you will.

## What works

| | |
| --- | --- |
| Straight moves of any solid | works |
| Turns about a fixed axis, by any angle up to 360° | works, except partial turns of bodies whose surface the axis passes through at a point, see [below](#limits-on-turns) |
| Curved paths in one plane, with corners if you like. The body keeps its orientation | **beta**: works for bodies of planes, cylinders, cones and spheres, see [below](#limits-on-curved-paths) |
| Paths in space, like a helix | not yet |
| Rotation on a path: following it, twist, free rotation | not yet |
| Adding the result to a `BuildPart` by itself | not yet: use `add()` |

- **Every result is checked:** valid, closed, doesn't cross itself, and right at 1,000 to 20,000 test points. If nothing passes you get a `SweepError` instead of a doubtful solid. A body that a turn leaves where it is, like a cylinder about its own axis, comes back unchanged.
- **How often it works:** 236 of 240 random straight moves of 15 test bodies gave a result. Compared with the definition of the swept volume, none of them was more than 0.0001 mm off. The 4 others, with two freeform bodies and a complete ring, raised a `SweepError`. Changing the direction a little can help.
- **The hardest cases** are paths that run *almost* along a face or edge. 166 of 168 arcs that start or end 0.000001° to 2° off such a direction gave a correct result, with 7 test bodies, most of them with fillets. 2 raised a `SweepError`. For straight moves that miss an axis by 0.0001° to 10° it was 134 of 144: all of those with a filleted box, but not all with a slot or a ring with fillets.
- **Turns:** of 14 test bodies turned about an axis beside them and about a skew axis, all 28 full turns gave a correct result, and 23 of 28 turns by 75°. The 5 others, difficult bodies with fillets, holes or a skew axis, raised a `SweepError`.
- **Rounding doesn't matter:** a move that is almost along or across a face or an axis of the body becomes exactly that, if no point moves by more than the tolerance. (0.000000000001, 20, 0) is treated like (0, 20, 0). The same goes for an axis that nearly runs along or through an axis of the body, and for an angle that is that close to 360°.
- **How long it takes:** 1 to 4 s for simple bodies and straight moves, 2 to 10 s on curved paths, 10 to 30 s for a part with 79 faces, 2 to 30 s for turns, a minute or two for difficult moves. Most of that is the checking. If the engine can't do a move, it mostly says so within one and a half minutes.

### Limits on turns

![Left: a lever with a solid hub turned by 200°, the axis through the hub's flat ends: works. Right: a pin lying across the axis, which passes through its round side: a full turn works, less not yet](docs/turns.png)

Partial turns (less than 360°) of a body whose surface the axis passes through at a point aren't supported yet, unless the surface is flat and square to the axis there. A pin lying across the axis, a cone tilted through it or a ball around a point of it raise a `SweepError` that names the point. OCCT's Booleans fail there. A full turn (`revolution_arc=360`) works for them.

Bodies that the axis passes through flat faces square to it, like a lever with a hub, are no such case. Nor are bodies that touch the axis along a face or an edge.

### Limits on curved paths

Curved paths are a beta: what works is tested as thoroughly as straight moves, but not every kind of face works yet.

These raise a `SweepError`:

- freeform faces while the path is curved (lofts, for example). Fillets around a hole are tori, and work only if the hole is perpendicular to the plane of the path. Straight parts of a path have no such limit. The error comes within seconds and says which face it is
- a ball that is larger than the bend radius of a spline. On an arc it works
- some parts with small chamfers that are bent less than the path. The error says where. A slightly different path can help

The version is 0.x: names and arguments can still change. What changed in each version: [CHANGELOG.md](CHANGELOG.md).

## Install

Not on PyPI. Python 3.11 or newer; build123d 0.13 is installed if it is missing:

```
pip install "solidsweep @ git+https://github.com/Ziemniaczenka/solidsweep@v0.2.0"
```

The same line without the quotes works in a `requirements.txt`.

## Usage

`solid_sweep(body, path, tolerance=1e-4, clean=True, max_gap=None, time_limit=300)` returns a `Part`.

- `body`: a solid or a part. Several solids are swept one by one and joined.
- `path`: a vector, or an `Edge` or `Wire` that is straight or lies in one plane. Only its shape counts, not where it is. The body starts where it is, and moves the way the path goes from its start.
- `time_limit`: seconds for the whole sweep. After that it stops with a `SweepError`, which says so and lists the solids it found and rejected until then. `None` means no limit.
- `max_gap`: where two faces touch at a very flat angle, OCCT sometimes leaves a gap of up to 0.02 mm at a corner. By default (`None`) such a result is accepted, and the report of `swept_volume()` warns about it. `max_gap=0` rejects it instead. Along edges longer than 0.2 mm, no gap above 10 × the tolerance is ever accepted.

`solid_revolve(body, axis=Axis.Z, revolution_arc=360, tolerance=1e-4, clean=True, max_gap=None, time_limit=300)` returns a `Part`.

- `body`: a solid or a part, where the turn starts. Several solids are turned one by one and joined.
- `axis`: a build123d `Axis`. The turn is right-handed about its direction, as in build123d's `revolve()`.
- `revolution_arc`: degrees, from -360 to 360 but not 0. A negative angle turns the other way.

The other arguments are the same as for `solid_sweep()`. For both functions they have to be given by name. Inside a `BuildPart`, add the result with `add()`.

[examples/straight.py](examples/straight.py), [examples/curved.py](examples/curved.py) and [examples/revolve.py](examples/revolve.py) show galleries, difficult moves and real parts. They need the OCP CAD Viewer: `pip install -e ".[examples]"`.

### How a result was made

`swept_volume()` does the same with a motion, and also returns a report. `debug=` saves the intermediate shapes into a folder, to open with `import_brep()`:

```python
from solidsweep import LinearMotion, RevolveMotion, swept_volume

result = swept_volume(pin.solid(), LinearMotion((0, 20, 0)), debug="debug")  # or RevolveMotion(Axis.Z, 90)
print(result.report)  # pieces, method, fit error, time per stage, warnings
part = result.solid
```

### When it fails

If no correct solid is found, `SweepError` says what was tried and what was wrong with each try: a Boolean that failed, test points that were missing, faces that cross. What can help:

- a slightly different move: the direction or the angle changed a little
- for a turn whose axis passes through the body's surface at a point: a full turn, if the part allows it
- more time, if the error says the time ran out: `time_limit=600`, or `None`

## How it works

[docs/how_it_works.md](docs/how_it_works.md) explains the method and the math, the code, what comes next, and how to contribute. In short: the faces of the body are cut along their silhouettes (where they run along the move), the faces that look ahead are extruded or turned, and the pieces are joined, with a Boolean only where the body runs into itself.

## Used in

- [ReThink keyboard](https://github.com/Ziemniaczenka/ReThink_keyboard): older ThinkPad keyboards made into standalone Bluetooth and USB keyboards. Its 3D-printed case is generated in build123d, and solidsweep cuts the room that boards and cables need on their way into the case.

Using it somewhere? Open an issue or a pull request to add your project here.

## Development

```
git clone https://github.com/Ziemniaczenka/solidsweep
cd solidsweep
python -m venv .venv
.venv\Scripts\activate            (Linux, macOS: source .venv/bin/activate)
pip install -e ".[test,examples,tools]"
pytest -n auto                    about 3 minutes, for daily work
pytest -n auto --slow             everything, with 20 times as many test points: about an hour
```

`-n auto` runs one process per CPU core. Without it, the tests run one after another and take several times as long.

The tests compare each result with the definition of the swept volume. That code (`solidsweep/oracle`) doesn't use the engine that builds the solids. They only share the motion and the evaluation of points and normals on faces.

| | |
| --- | --- |
| `tools/figures.py` | the pictures in this README, drawn from the code (`tools/render.py`), about a minute |
| `examples/` | galleries and real parts, to look at in the OCP CAD Viewer |
| `ruff check src tests examples` | the linter, settings in `pyproject.toml` |

## License

[Apache 2.0](LICENSE), like build123d.
