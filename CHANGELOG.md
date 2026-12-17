# Changelog

## 0.2.0 (2026-12-17)

The first public release.

- `solid_sweep(body, path)`: everything a solid covers while it moves along a vector or a path, without turning.
  - Straight moves work for any solid.
  - Curved paths in one plane, with corners, are a beta. They work for bodies of planes, cylinders, cones and spheres. Other faces raise a `SweepError` that names the face.
- `solid_revolve(body, axis, revolution_arc)`: everything a solid covers while it turns about a fixed axis, by any angle up to 360°, like build123d's `revolve()` turns a face.
  - Full turns are built from the body's outline around the axis, with no Boolean in 3D.
  - Partial turns of a body whose surface the axis passes through at a point aren't supported yet, unless that surface is flat and square to the axis. They raise a `SweepError` that names the point. A full turn works for them.
- `swept_volume(body, motion)` with `LinearMotion`, `PathMotion` or `RevolveMotion` does the same, and also returns a report: `print(result.report)` shows the pieces, the method, the fit error, the time per stage and any warnings. `debug=` saves the intermediate shapes.
- Every result is checked: `BRepCheck_Analyzer`, `BRepAlgoAPI_Check`, gaps between faces, and 1,000 to 20,000 test points compared with the definition of the swept volume. If no correct solid is found, a `SweepError` says what went wrong.
- `time_limit` (300 s by default) stops a sweep that takes too long, with a `SweepError` that says how to allow more time and lists the solids found and rejected until then. `max_gap` sets the largest gap allowed at corners.
- Options are given by name. `solidsweep` exports only what works; the motions planned for rotation on a path are in `solidsweep.motion`.
- build123d `>=0.13,<0.14`, Python 3.11 or newer.
- Not yet: paths in space, rotation on a path (following it, twist, rotation laws), and `mode=` in a `BuildPart`.
