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

- **Every result is checked:** valid, closed, doesn't cross itself, and right at 1,000 to 20,000 test points. If nothing passes you get a `SweepError` instead of a doubtful solid.
- **How often it works:** 237 of 240 random moves of 15 test bodies gave a result. Compared with the definition of the swept volume, none of them was more than 0.0001 mm off. The 3 others, with two lofts and a complete ring, raised a `SweepError`. Changing the direction a little can help.
- **How long it takes:** 1 to 4 s for simple bodies, 10 to 30 s for a part with 79 faces, up to a few minutes for difficult moves. Most of that is the checking.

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

[examples/straight.py](examples/straight.py) shows a gallery, some difficult moves and a real part. It needs the OCP CAD Viewer: `pip install -e ".[examples]"`.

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
pytest                            about 30 minutes
pytest -m slow                    200,000 random points per body, about 5 minutes
```

The tests compare each result with the definition of the swept volume. That code (`solidsweep/oracle`) doesn't use the engine that builds the solids. They only share the motion and the evaluation of points and normals on faces.

[How it works](docs/how_it_works.md) explains the method and the math, the code, what comes next, and how to contribute.

## License

[Apache 2.0](LICENSE), like build123d.
