# solidsweep

Solid sweep for [build123d](https://github.com/gumyr/build123d): the volume a solid covers while it moves, as one exact solid.

```python
from build123d import *
from solidsweep import solid_sweep

plug = fillet(Box(9, 20, 3.2).edges().filter_by(Axis.Y), 1.5)
case = Box(20, 40, 10) - solid_sweep(plug, (0, 15, 0))  # the room the plug needs to slide in
```

The result has real faces (planes, cylinders, splines...), not a stack of copies. build123d's own `sweep()` moves a 2D sketch along a path; this moves a solid.

## What works

| | |
| --- | --- |
| Straight moves of any solid, without rotation | works |
| Curved paths | planned |
| Rotation on the way: following the path, twist, free rotation | planned |
| Adding the result to a `BuildPart` by itself | planned: use `add()` for now |

- **Every result is checked:** valid, closed, doesn't cross itself, and right at 250 or more test points. If nothing passes you get a `SweepError` instead of a doubtful solid. No wrong result is known so far.
- **How often it works:** 196 of 200 random moves of 25 test bodies gave a result. The others raised a `SweepError`: a torus at an angle, and single directions of two lofts. Changing the direction a little can help.
- **How long it takes:** under 1 s for simple bodies, 5 to 20 s for a part with 79 faces. Most of that is the checking.

The version is 0.x: names and arguments can still change.

## Install

Python 3.11 or newer, and build123d 0.13.0 (it is installed if it is missing):

```
pip install "solidsweep @ git+https://github.com/Ziemniaczenka/solidsweep@v0.1.0"
```

The same line without the quotes works in a `requirements.txt`.

## Usage

`solid_sweep(body, path, tolerance=1e-4, clean=True)` returns a `Part`.

- `body`: a solid or a part. Several solids are swept one by one and joined.
- `path`: a vector, or a straight `Edge` or `Wire`. Only its direction and length count. The body starts where it is.

[examples/straight.py](examples/straight.py) shows a gallery and a real part. It needs the OCP CAD Viewer: `pip install -e ".[examples]"`.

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
pip install -e ".[test]"
pytest                            about 15 minutes
pytest -m slow                    200,000 random points per body, about 5 minutes
```

The tests compare each result with the definition of the swept volume. That code (`solidsweep/oracle`) doesn't use the engine that builds the solids. They only share the motion and the evaluation of points and normals on faces.

[PLAN.md](PLAN.md) is the implementation plan: the method, the math and the milestones. Milestones M0 to M4 are done. [PLAN_CHANGES.md](PLAN_CHANGES.md) lists where the code differs from it, and what comes next.

## License

[Apache 2.0](LICENSE), like build123d.
