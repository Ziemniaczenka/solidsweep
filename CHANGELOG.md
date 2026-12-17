# Changelog

## Unreleased

- When a sweep runs into its `time_limit`, the `SweepError` also lists the solids it found and rejected until then, and why.
- `solidsweep` exports only what works: `SweepOrientation`, `angles`, `gizmo_axes` and `keyframes` (rotation on a path, planned) are now only in `solidsweep.motion`.
- `swept_volume()`: `tolerance` has to be given by name, like the other options and like in `solid_sweep()`.
- `print(result.report)` shows a short summary: pieces, method, fit error, time per stage, warnings.
- Fixed: a body with a half sphere on top, such as a cylinder with a round head (`Cylinder(2, 6) + Pos(0, 0, 3) * Sphere(2)`), stopped before the sweep began with a bare `ValueError` ("the closed faces of the body can't be cut in two"). Cutting its closed faces in two left an edge that OCCT's check rejected. That edge is now repaired. If the cut still fails for some body, the `SweepError` says what to try.
- Fixed: partial turns of a lever with a rounded tip (a box arm with filleted corners, a hub around the axis) failed at many angles, such as 120°, 200°, 270° and 359°. The arc at the top of a fillet drew a flat wall that OCCT describes as a surface of revolution. Where it lay on the plane wall of the flat tip, the Boolean couldn't join the two. Flat walls of a turn are now planes.
- build123d `>=0.13,<0.14` instead of exactly 0.13.0.
- The code passes ruff (settings in `pyproject.toml`); package links and keywords in `pyproject.toml`.

## 0.1.0 (2026-12-08)

The first release.

- `solid_sweep(body, path)`: everything a solid covers while it moves along a vector or a path, without turning.
  - Straight moves work for any solid.
  - Curved paths in one plane, with corners, are a beta. They work for bodies of planes, cylinders, cones and spheres. Other faces raise a `SweepError` that names the face.
- `solid_revolve(body, axis, revolution_arc)`: everything a solid covers while it turns about a fixed axis, by any angle up to 360°, like build123d's `revolve()` turns a face.
  - Full turns are built from the body's outline around the axis, with no Boolean in 3D.
  - Partial turns of a body whose surface the axis passes through at a point aren't supported yet, unless that surface is flat and square to the axis. They raise a `SweepError` that names the point. A full turn works for them.
- `swept_volume(body, motion)` with `LinearMotion`, `PathMotion` or `RevolveMotion` does the same, and also returns a report of the stages. `debug=` saves the intermediate shapes.
- Every result is checked: `BRepCheck_Analyzer`, `BRepAlgoAPI_Check`, gaps between faces, and 1,000 to 20,000 test points compared with the definition of the swept volume. If no correct solid is found, a `SweepError` says what went wrong.
- `time_limit` (300 s by default) stops a sweep that takes too long, with a `SweepError` that says how to allow more time. `max_gap` sets the largest gap allowed at corners.
- Not yet: paths in space, rotation on a path (following it, twist, rotation laws), and `mode=` in a `BuildPart`.
