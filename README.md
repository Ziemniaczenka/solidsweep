# solidsweep

Solid sweep for [build123d](https://github.com/gumyr/build123d): the volume a solid covers while it moves, as one exact solid.

```python
from build123d import *
from solidsweep import solid_revolve, solid_sweep

plug = fillet(Box(9, 20, 3.2).edges().filter_by(Axis.Y), 1.5)
case = Box(20, 40, 10) - solid_sweep(plug, (0, 15, 0))  # the room the plug needs to slide in

pin = Cylinder(2, 6)
track = Line((0, 0), (20, 0)) + CenterArc((20, 15, 0), 15, -90, 90)
block = Pos(15, 10, -2) * Box(60, 40, 6) - solid_sweep(pin, track)  # the same along a curved path

lever = Pos(15, 0, 0) * Box(40, 6, 4) + Cylinder(5, 8)
housing = Pos(10, 15, 0) * Box(60, 60, 12) - solid_revolve(lever, Axis.Z, 75)  # room for a lever to turn by 75°
```

The result has real faces (planes, cylinders, splines...), not a stack of copies. build123d's own `sweep()` and `revolve()` move a 2D sketch; these move a solid.

## What works

| | |
| --- | --- |
| Straight moves of any solid | works |
| Turns about a fixed axis, by any angle up to 360° | works, except partial turns of bodies whose surface the axis passes through at a point, see [below](#limits-on-turns) |
| Curved paths in one plane, with corners if you like. The body keeps its orientation | **beta**: works for bodies of planes, cylinders, cones and spheres, see [below](#limits-on-curved-paths) |
| Paths in space, like a helix | planned |
| Rotation on a path: following it, twist, free rotation | planned |
| Adding the result to a `BuildPart` by itself | planned: use `add()` for now |

- **Every result is checked:** valid, closed, doesn't cross itself, and right at 1,000 to 20,000 test points. If nothing passes you get a `SweepError` instead of a doubtful solid. A body that a turn leaves where it is, like a cylinder about its own axis, comes back unchanged.
- **How often it works:** 236 of 240 random straight moves of 15 test bodies gave a result. Compared with the definition of the swept volume, none of them was more than 0.0001 mm off. The 4 others, with two freeform bodies and a complete ring, raised a `SweepError`. Changing the direction a little can help.
- **The hardest cases** are paths that run *almost* along a face or edge. 166 of 168 arcs that start or end 0.000001° to 2° off such a direction gave a correct result, with 7 test bodies, most of them with fillets. 2 raised a `SweepError`. For straight moves that miss an axis by 0.0001° to 10° it was 134 of 144: all of those with a filleted box, but not all with a slot or a ring with fillets.
- **Turns:** of 14 test bodies turned about an axis beside them and about a skew axis, all 28 full turns gave a correct result, and 23 of 28 turns by 75°. The 5 others, difficult bodies with fillets, holes or a skew axis, raised a `SweepError`.
- **Rounding doesn't matter:** a move that is almost along or across a face or an axis of the body becomes exactly that, if no point moves by more than the tolerance. (0.000000000001, 20, 0) is treated like (0, 20, 0). The same goes for an axis that nearly runs along or through an axis of the body, and for an angle that is that close to 360°.
- **How long it takes:** 1 to 4 s for simple bodies and straight moves, 2 to 10 s on curved paths, 10 to 30 s for a part with 79 faces, 2 to 30 s for turns, a minute or two for difficult moves. Most of that is the checking. If the engine can't do a move, it mostly says so within one and a half minutes.

### Limits on turns

Partial turns (less than 360°) of a body whose surface the axis passes through at a point aren't supported in 0.1.0, unless the surface is flat and square to the axis there. A pin lying across the axis, a cone tilted through it or a ball around a point of it raise a `SweepError` that names the point. OCCT's Booleans fail there. A full turn (`revolution_arc=360`) works for them.

Bodies that the axis passes through flat faces square to it work at every angle, like a lever with a hub. So do bodies that touch the axis along a face or an edge.

### Limits on curved paths

Curved paths are a beta: what works is tested as thoroughly as straight moves, but not every kind of face works yet.

These raise a `SweepError`:

- freeform faces while the path is curved (lofts, for example). Fillets around a hole are tori, and work only if the hole is perpendicular to the plane of the path. Straight parts of a path have no such limit. The error comes within seconds and says which face it is
- a ball that is larger than the bend radius of a spline. On an arc it works
- some parts with small chamfers that are bent less than the path. The error says where. A slightly different path can help

The version is 0.x: names and arguments can still change. What changed in each version: [CHANGELOG.md](CHANGELOG.md).

## Install

Python 3.11 or newer, and build123d 0.13.0 (it is installed if it is missing):

```
pip install "solidsweep @ git+https://github.com/Ziemniaczenka/solidsweep@v0.1.0"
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

The other arguments are the same as for `solid_sweep()`. For both functions they have to be given by name.

[examples/straight.py](examples/straight.py), [examples/curved.py](examples/curved.py) and [examples/revolve.py](examples/revolve.py) show galleries, difficult moves and real parts. They need the OCP CAD Viewer: `pip install -e ".[examples]"`.

To see how a result is made, save the intermediate shapes and open them with `import_brep()`:

```python
from solidsweep import LinearMotion, RevolveMotion, swept_volume

result = swept_volume(solid, LinearMotion((0, 20, 0)), debug="debug")  # or RevolveMotion(Axis.Z, 90)
print(result.report)
```

## Development

```
git clone https://github.com/Ziemniaczenka/solidsweep
cd solidsweep
python -m venv .venv
.venv\Scripts\activate            (Linux, macOS: source .venv/bin/activate)
pip install -e ".[test,examples]"
pytest -n auto                    about 3 minutes, for daily work
pytest -n auto --slow             everything, with 20 times as many test points: about an hour
```

`-n auto` runs one process per CPU core (8 here). Without it, the tests run one after another and take several times as long.

The tests compare each result with the definition of the swept volume. That code (`solidsweep/oracle`) doesn't use the engine that builds the solids. They only share the motion and the evaluation of points and normals on faces.

[How it works](docs/how_it_works.md) explains the method and the math, the code, what comes next, and how to contribute.

## License

[Apache 2.0](LICENSE), like build123d.
