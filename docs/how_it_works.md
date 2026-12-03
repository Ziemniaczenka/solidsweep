# How solidsweep works

This page explains the method behind `solid_sweep()`: for contributors, and for users who want to know why a result looks the way it does. You don't need it to use the package.

- [What is computed](#what-is-computed)
- [Only the front of the body matters](#only-the-front-of-the-body-matters)
- [Straight moves, step by step](#straight-moves-step-by-step)
  - [The cell method](#the-cell-method)
  - [Folds](#folds)
  - [When it doesn't work](#when-it-doesnt-work)
- [How results are checked](#how-results-are-checked)
- [Motions: path, gizmo and rotation](#motions-path-gizmo-and-rotation)
- [Curved paths and rotation (planned)](#curved-paths-and-rotation-planned)
- [The code](#the-code)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [References](#references)

## What is computed

A solid $S$ moves without changing its shape. At time $t$ from 0 to 1 its point $x$ is at

```math
g(t)\,x = R(t)\,x + d(t), \qquad g(0)\,x = x
```

with a rotation $R(t)$ and a shift $d(t)$. The **swept volume** is everything the solid covers on the way:

```math
SV = \bigcup_{t \in [0,1]} g(t)\,S
```

OpenCASCADE (OCCT), the geometry kernel of build123d, sweeps points, curves and faces, but not solids. So the volume has to be put together from sweeps of faces.

The goal is one valid solid with the surfaces you would expect: planes stay planes, a moved sphere leaves a cylinder. Fusing many copies of the body along the way would be easier, but gives a stepped surface with thousands of faces.

## Only the front of the body matters

Seen from the body, its surface point $x$ moves with the velocity

```math
v(x,t) = \Omega(t) \times x + V(t), \qquad \Omega = R^{\mathsf T}\omega, \qquad V = R^{\mathsf T}\dot d
```

where $\omega$ is the angular velocity. For a straight move, $\Omega = 0$ and $V$ is simply the vector. With the outward normal $n(x)$, one number decides everything:

```math
h(x,t) = n(x) \cdot v(x,t)
```

| $h$ | The surface at this point |
| --- | --- |
| $h > 0$ | is **front**: it moves outwards and covers new space |
| $h < 0$ | is **back**: it moves into space the body covers already |
| $h = 0$ | **slides** in its own plane, or lies on the **silhouette** between front and back |

New space is covered only by the front, so the body at its start plus the sweep of its front is the whole swept volume:

```math
SV = S \;\cup\; \overline{\{\, g(t)\,x \;:\; x \in \partial S,\; h(x,t) > 0 \,\}}
```

The reason: take a point that is outside the body at the start and covered later. Follow it backwards from the moment it is first covered. It enters the body through the surface, and the surface moves towards it there, so $h > 0$.

## Straight moves, step by step

Take a ball that moves to the right. Its right half is front, its left half is back, and the silhouette is the circle between them. The result is the left half where it was, the right half at the end, and a cylinder that the circle draws. That is what happens with every body:

1. **Prepare.** The body is copied, healed if necessary, and checked. A vector that misses an axis of the body by less than a quarter of the tolerance is aligned with it: (0, 20, 0.0000001) is usually meant to be (0, 20, 0). Faces that close on themselves, like the side of a cylinder, are cut in two to make them easier to handle.
2. **Trace the silhouettes.** On every face, the curves with $n(x) \cdot v = 0$ are found on a grid in the face's $(u, v)$ parameters, and refined. They are exact lines on cylinders and cones, exact circles on spheres, and splines elsewhere, less than $10^{-5}$ mm off and usually much less.
3. **Cut the faces along them.** Each piece is now front, back or sliding as a whole. The cuts from step 1 that aren't needed any more are removed. A silhouette that only cuts off a sliver beside an edge is left out, if that moves the result by less than half of the tolerance.
4. **Extrude the front pieces** along the vector, all in one operation. Neighbours share their walls.
5. **Cancel what comes twice.** A wall between two neighbours lies inside the result. So does a front piece itself, between the body and its extrusion. Without them, the remaining faces close exactly: the back and sliding pieces, the front pieces at their end position, and the walls that the silhouettes draw. No Boolean is needed.
6. **Fuse what meets the body again.** In a hole or a gap, a front piece can run into the body, or its wall can slide along it. Such pieces are found with rays along the move. They are kept out of step 5 and fused with a Boolean.
7. **Tidy up and check.** Faces on the same surface are joined, and the result is checked as described below. If it fails, other tolerances for the Boolean are tried, and then the cell method.

For a convex body the volume of the result is known, which makes a good test. With the length $L$ of the move and the area $A_\perp$ of the body's shadow along it:

```math
V = V_0 + L \cdot A_\perp
```

### The cell method

A fuse has to find out which parts of the solids are inside of others, and OCCT often gets that wrong when surfaces touch at a flat angle. The cell method asks the point test instead:

1. The boundary of the swept volume is a part of faces that are known from step 5. They may cross each other in any way.
2. Together, they divide space into cells. OCCT's `BOPAlgo_MakerVolume` finds them.
3. A cell is covered by the motion completely or not at all. One point inside tells which, some more confirm it.
4. The covered cells are joined by leaving out the faces between two of them.

This also works for everything the normal way can do, with the same result. It is the second choice only because it is slower.

### Folds

Where a silhouette runs along the move, the wall it draws folds back on itself. This happens on saddle-shaped surfaces, like the inside of a ring. For the cell method, such walls are prepared:

- The silhouette is cut exactly at the fold. On a surface with the normal $n$, that is where its tangent $c'$ changes sides:

```math
(c' \times v) \cdot n = 0
```

- The wall gets a better description. OCCT describes it by the curve itself, as $c(s) + \lambda\,v$. At the fold a step in $s$ doesn't move the point sideways at all, and OCCT loses track. The same wall can be described by its cross-section $p(\tau)$, the curve projected across the move, with its length $\tau$ as the parameter. Then every step counts.
- Where the wall starts, a result can contain a hair: two edges some micrometres long that lie on each other. They are merged.

### When it doesn't work

Some directions are still too much for OCCT, mostly when silhouettes run almost along the edges of a freeform body, or when the move is almost, but not exactly, parallel to fillets or to the plane of a complete ring. A slightly different direction usually works.

## How results are checked

The definition of the swept volume gives an exact test for any point $y$ that needs no swept solid at all. Instead of moving the body, move the point backwards. It is covered if it meets the resting body at some time:

```math
y \in SV \iff \exists\, t \in [0,1] : \; g(t)^{-1}\,y \in S
```

For a straight move, that is a line from $y$ back along the vector. Either it meets the body or it doesn't.

**Every result** that `solid_sweep()` returns has passed these checks:

- It is one closed solid, and OCCT's `BRepCheck_Analyzer` accepts it.
- `BRepAlgoAPI_Check` finds no faces that cross. The first check can't see that.
- The point test agrees with the solid at some 1,000 to 20,000 points: 0.001 mm inside and outside of its own faces, of all faces that the true boundary is a part of, and at random places. The second group finds what is missing: for example a small void that was filled by mistake.

**The test suite** goes further, with code that doesn't use the engine (`solidsweep/oracle`). It compares 20,000 random points per case, 200,000 in the slow tests. It also measures how far points on the result are from the true boundary, and compares volumes with formulas where there are any. The signed distance to the swept volume is

```math
\mathrm{dist}(y, SV) = \min_{t \in [0,1]} \mathrm{dist}\bigl(g(t)^{-1}\,y,\; S\bigr)
```

This is exact outside and on the boundary. Inside, the sign is right, but the point can be deeper than it says. In the tests the points on the results have to be within 0.001 mm. Most are within 0.000001 mm.

To be fast, the oracle first asks a triangle mesh of the body. The mesh may only decide about points that are farther from it than twice its deflection. Closer points get the exact test.

## Motions: path, gizmo and rotation

> The motions below exist and are tested, but `solid_sweep()` and `swept_volume()` accept only straight moves without rotation so far.

The body is attached to a **gizmo**: a point with three axes. The point rides along the path $\Gamma(s)$, where $s$ from 0 to 1 is the fraction of the path's *length*. The axes say how the body turns:

```math
g(s)\,x = \Gamma(s) + M(s)\,A^{\mathsf T}(x - a), \qquad M(s) = B(s)\,R(0)^{-1}R(s)
```

| Symbol | Meaning |
| --- | --- |
| $a$ | the gizmo's point at the start, on the start of the path |
| $A$ | the gizmo's axes at the start, as the columns of a matrix |
| $B(s)$ | how the axes move by themselves. `FIXED`: they don't, $B = A$. `FOLLOW`: they turn with the path, $B(s) = P(s)\,P(0)^{-1}A$, where $P(s)$ is a frame with its Z axis on the tangent |
| $R(s)$ | an extra rotation about the gizmo's own axes: `rotation` and `twist` |

Details that matter when you use or change it:

- **The path frame** is rotation-minimising by default: it never spins about the tangent. It is computed with the double reflection method. Frenet frames, a fixed `up` direction and a `guide` curve are available too.
- **Rotation laws** are functions of $s$ that return a rotation. `angles()`, `gizmo_axes()` and `keyframes()` build them. Only $R(0)^{-1}R(s)$ counts, so the body always starts where it is.
- **`twist`** turns about the direction of travel and comes before `rotation`.
- **Corners.** Under `FOLLOW` the body turns about the corner point before it goes on. That takes time but no length, so $t$ and $s$ differ there. Everywhere else $t = s$.

## Curved paths and rotation (planned)

On a curved path a surface point can be front for a part of the time only. The path is divided into intervals in which the direction turns by at most 90°. Then each face is cut where $h = 0$ at the beginning or at the end of the interval. Each piece has its own time window in which it is front:

| At the start | At the end | Sign changes | Front during |
| --- | --- | --- | --- |
| front | front | 0 | the whole interval |
| back | back | 0 | never |
| back | front | 1 | from $\tau$ to the end |
| front | back | 1 | from the start to $\tau$ |
| back | back | 2 | from $\tau_1$ to $\tau_2$ |
| front | front | 2 | from the start to $\tau_1$, and from $\tau_2$ to the end |

Here $\tau(x)$ is the time with $h(x, \tau) = 0$. At that time the point leaves the front and draws the **envelope**, the surface that the body touches all along its way:

```math
E = \bigcup_{t} \; g(t)\,\{\, x \in \partial S : h(x,t) = 0 \,\}, \qquad \partial SV \;\subseteq\; S_{\text{start}} \cup S_{\text{end}} \cup E
```

A ball on an arc is the simplest example: its envelope is a piece of a torus. As with straight moves, neighbours share their walls and the walls cancel.

The envelope folds where a face and the path bend equally, for example when a ball of radius 10 moves on an arc of radius 8. In general, with the normal curvature $\kappa_S$ of the surface in the direction of travel and the curvature $\kappa_\Gamma$ of the path towards the surface's normal, without rotation:

```math
\kappa_S = \kappa_\Gamma
```

Such sweeps need an extra step that sorts out which parts of the folded surface are on the outside.

## The code

| Folder | What it does |
| --- | --- |
| `motion/` | Where the body is at time $t$ and how fast it moves. `path.py` has `PathMotion` and `LinearMotion`, `gizmo.py` the formula above, `frames.py` the path frames, `laws.py` the rotation laws |
| `geom/` | Tools without any knowledge of sweeping: `sampling.py` (points and normals on faces), `tracer.py` (curves $f = 0$ on a face), `split.py` (cut faces along them), `fit.py` (splines through functions), `prepare.py` (heal a body), `repair.py` (curves on surfaces that don't fit) |
| `engine/` | Builds the solid. `straight.py` has the steps above, `trimmer.py` the cell method, `walls.py` the better walls, `assemble.py` puts faces together and checks, `boolean.py` runs Booleans in a process of their own |
| `oracle/` | The point test and the distance to the swept volume. Used by the tests. The engine borrows `field.py`, the distance to a resting solid, for its own check |
| `api.py` | `solid_sweep()` |

`swept_volume()` is the function below `solid_sweep()`. It also returns a report: how many faces were cut, moved and fused, how long each stage took, and how large the fitting error is.

### What we learned about OCCT

These cost time. Most of them only show when you compare with the point test.

| What | What to do |
| --- | --- |
| The glue option of the fuse (`BOPAlgo_GlueShift`) gives wrong volumes for solids that overlap, and the result passes `BRepCheck` | never use it here |
| `BRepCheck_Analyzer` accepts shells that cross or slide along themselves | also run `BRepAlgoAPI_Check` |
| The fuse can run forever, and can't be stopped from Python | `boolean.py` runs it in a helper process with a time limit |
| `BRepPrimAPI_MakePrism` sometimes builds a prism inside out, or a flat wall with its normal the wrong way round | compare the orientation of its base with the original face, and check the border of flat walls |
| `ShapeUpgrade_ShapeDivideClosed` approximates its cuts, up to 0.00001 mm off | replace them by the surface's exact curves |
| `ShapeUpgrade_UnifySameDomain` changes its input, even when it fails. The curves it makes for joined edges on spheres are up to 0.02 mm off, and it still claims a tolerance of 0.0000001 mm | give it a copy, and repair the curves (`geom/repair.py`) |
| Asking for things a broken shape doesn't have can crash Python | run `BRepCheck_Analyzer` first, and do nothing with shapes that fail it |
| `BRepClass3d_SolidClassifier` is wrong now and then close to a face | let the nearest surface point and its normal decide |
| The default volume, also build123d's `.volume`, is 0.6 % off for a freeform loft in the tests. The adaptive variant is 1 % off for a swept torus, and different for every accuracy one asks for | `geom/measure.py` uses `VolumePropertiesGK` |
| The distance between an edge and a solid (`BRepExtrema_DistShapeShape`) can be 0.0002 mm too large | refine it from the place that was found |
| Intersections lose curves where the parametrisation of a surface stands still | describe the surface differently, see [Folds](#folds) |

## Contributing

Set up the project as described in the [README](../README.md#development).

- **A part that fails:** a `SweepError` with a small example (the body as code or STEP file, and the vector) is a useful bug report. A wrong result is an urgent one.
- **See what happens inside:** `swept_volume(solid, LinearMotion(v), debug="debug")` saves the intermediate shapes as numbered BREP files. Open them with `import_brep()`.
- **Tests come first.** `tests/fixtures.py` has the bodies and paths. `compare()` in `tests/test_straight.py` checks any result against the point test. A new case is usually one line.
- **Never return an unchecked solid.** A `SweepError` is better than a solid that is slightly wrong.
- **Keep shapes connected.** Pieces that belong together share their edges and faces in OCCT's data structure. Where that isn't possible, gaps and tolerances cause trouble later.
- **The oracle stays independent** of the engine. It's only worth something as long as it can't make the same mistake.

## Roadmap

1. Curved paths without rotation, first in a plane, then in space
2. Rotation: following the path, twist, rotation laws
3. `solid_sweep()` with all options, and support for `BuildPart`
4. Exact surfaces in more cases, and speed

Not planned: bodies that change their size on the way, and moving faces or shells instead of solids.

## References

- H. Erdim, H. T. Ilieș, [Classifying points for sweeping solids](https://cdl.engr.uconn.edu/papers/erdim2008classifying.pdf), Computer-Aided Design, 2008. The point test.
- W. Wang, B. Jüttler, D. Zheng, Y. Liu, [Computation of rotation minimizing frames](https://i.cs.hku.hk/GraphicsGroup/publications/pdf/Computation%20of%20rotation%20minimizing%20frames.pdf), ACM Transactions on Graphics 27(1), 2008. The double reflection method.
- [Local and global analysis of parametric solid sweeps](https://ar5iv.labs.arxiv.org/html/1305.7351) and [A procedural framework and mathematical analysis for solid sweeps](https://arxiv.org/pdf/1204.0908). Envelopes and where they fold.
- S. Sellán, N. Aigerman, A. Jacobson, [Swept volumes via spacetime numerical continuation](https://www.dgp.toronto.edu/projects/swept-volumes/), SIGGRAPH 2021. A different way, for meshes.
