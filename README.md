# solidsweep

Solid sweep for [build123d](https://github.com/gumyr/build123d): the volume a solid covers while it moves, as one exact solid.

```python
from build123d import *
from solidsweep import solid_sweep

plug = fillet(Box(9, 20, 3.2).edges().filter_by(Axis.Y), 1.5)
case = Box(20, 40, 10) - solid_sweep(plug, (0, 15, 0))  # the room the plug needs to slide in

pin = Cylinder(2, 6)
track = Line((0, 0), (20, 0)) + CenterArc((20, 15, 0), 15, -90, 90)
block = Pos(15, 10, -2) * Box(60, 40, 6) - solid_sweep(pin, track)  # the same along a curved path
```

The result has real faces (planes, cylinders, splines...), not a stack of copies. build123d's own `sweep()` moves a 2D sketch along a path; this moves a solid.

## What works

| | |
| --- | --- |
| Straight moves of any solid | works |
| Curved paths in one plane, with corners if you like. The body keeps its orientation | **beta**: works for bodies of planes, cylinders, cones and spheres, see [below](#limits-on-curved-paths) |
| Paths in space, like a helix | planned |
| Rotation on the way: following the path, twist, free rotation | planned |
| Adding the result to a `BuildPart` by itself | planned: use `add()` for now |

- **Every result is checked:** valid, closed, doesn't cross itself, and right at 1,000 to 20,000 test points. If nothing passes you get a `SweepError` instead of a doubtful solid.
- **How often it works:** 236 of 240 random straight moves of 15 test bodies gave a result. Compared with the definition of the swept volume, none of them was more than 0.0001 mm off. The 4 others, with two freeform bodies and a complete ring, raised a `SweepError`. Changing the direction a little can help.
- **The hardest cases** are paths that run *almost* along a face or edge. 166 of 168 arcs that start or end 0.000001° to 2° off such a direction gave a correct result, with 7 test bodies, most of them with fillets. 2 raised a `SweepError`. For straight moves that miss an axis by 0.0001° to 10° it was 134 of 144: all of those with a filleted box, but not all with a slot or a ring with fillets.
- **Rounding doesn't matter:** a move that is almost along or across a face or an axis of the body becomes exactly that, if no point moves by more than the tolerance. (0.000000000001, 20, 0) is treated like (0, 20, 0).
- **How long it takes:** 1 to 4 s for simple bodies and straight moves, 2 to 10 s on curved paths, 10 to 30 s for a part with 79 faces, a minute or two for difficult moves. Most of that is the checking. If the engine can't do a move, it mostly says so within one and a half minutes.

### Limits on curved paths

Curved paths are a beta: what works is tested as thoroughly as straight moves, but not every kind of face works yet.

These raise a `SweepError`:

- freeform faces while the path is curved (lofts, for example). Fillets around a hole are tori, and work only if the hole is perpendicular to the plane of the path. Straight parts of a path have no such limit. The error comes within seconds and says which face it is
- a ball that is larger than the bend radius of a spline. On an arc it works
- some parts with small chamfers that are bent less than the path. The error says where. A slightly different path can help

The version is 0.x: names and arguments can still change.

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
- `time_limit`: seconds for the whole sweep. After that it stops with a `SweepError`, which says so. `None` means no limit.
- `max_gap`: where two faces touch at a very flat angle, OCCT sometimes leaves a gap of up to 0.02 mm at a corner. By default (`None`) such a result is accepted, and the report of `swept_volume()` warns about it. `max_gap=0` rejects it instead. Along edges longer than 0.2 mm, no gap above 10 × the tolerance is ever accepted.

[examples/straight.py](examples/straight.py) and [examples/curved.py](examples/curved.py) show galleries, difficult moves and a real part. They need the OCP CAD Viewer: `pip install -e ".[examples]"`.

To see how a result is made, save the intermediate shapes and open them with `import_brep()`:

```python
from solidsweep import LinearMotion, swept_volume

result = swept_volume(solid, LinearMotion((0, 20, 0)), debug="debug")
print(result.report)
```

## Development

```
git clone https://github.com/Ziemniaczenka/solidsweep
cd solidsweep
python -m venv .venv
.venv\Scripts\activate            (Linux, macOS: source .venv/bin/activate)
pip install -e ".[test,examples]"
pytest -n auto                    about 1.5 minutes, for daily work
pytest -n auto --slow             everything, with 20 times as many test points: about half an hour
```

`-n auto` runs one process per CPU core (8 here). Without it, the tests run one after another: 7 minutes, and one to two hours with `--slow`.

The tests compare each result with the definition of the swept volume. That code (`solidsweep/oracle`) doesn't use the engine that builds the solids. They only share the motion and the evaluation of points and normals on faces.

[How it works](docs/how_it_works.md) explains the method and the math, the code, what comes next, and how to contribute.

## License

[Apache 2.0](LICENSE), like build123d.
