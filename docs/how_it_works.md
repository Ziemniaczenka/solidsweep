# How solidsweep works

This page explains the method behind `solid_sweep()` and `solid_revolve()`: for contributors, and for users who want to know why a result looks the way it does. You don't need it to use the package.

- [What is computed](#what-is-computed)
- [Only the front of the body matters](#only-the-front-of-the-body-matters)
- [Straight moves, step by step](#straight-moves-step-by-step)
  - [The cell method](#the-cell-method)
  - [Folds](#folds)
  - [When it doesn't work](#when-it-doesnt-work)
  - [Almost parallel](#almost-parallel)
- [Curved paths, step by step](#curved-paths-step-by-step)
  - [One angle decides](#one-angle-decides)
  - [The faces of the boundary](#the-faces-of-the-boundary)
  - [Tight bends](#tight-bends)
  - [What doesn't work yet](#what-doesnt-work-yet)
- [Turns about an axis](#turns-about-an-axis)
  - [Partial turns](#partial-turns)
  - [A full turn](#a-full-turn)
  - [Where the axis passes through a face](#where-the-axis-passes-through-a-face)
- [How results are checked](#how-results-are-checked)
- [Motions: path, gizmo and rotation](#motions-path-gizmo-and-rotation)
- [Paths in space and rotation (planned)](#paths-in-space-and-rotation-planned)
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

1. **Prepare.** The body is copied, healed if necessary, and checked. A vector that is almost along or across a face or an axis of the body becomes exactly that, if its tip moves by no more than the tolerance: (0.0000001, 20, 0) is usually meant to be (0, 20, 0), see [Almost parallel](#almost-parallel). Faces that close on themselves, like the side of a cylinder, are cut in two to make them easier to handle.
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

Sometimes OCCT cuts all faces correctly and still loses a cell. Then the faces alone are enough: a piece belongs to the result if it is covered on one side only.

Where two faces touch at a corner with the same tangent plane and cross from there, they are only a hair apart near the corner. OCCT loses the beginning of their curve there and doesn't cut them. So if a set of faces fails, it is tried again with such faces cut beforehand (`engine/contacts.py`). The curve is traced on one face along the surface of the other, which must be a plane, cylinder, cone, sphere or torus, because their height is exact. Then it is extended exactly to the corner. OCCT cuts the other face itself, from the new edge that lies on it.

This also works for everything the normal way can do, with the same result. It is the second choice only because it is slower.

The first attempt mostly succeeds: in all 83 cases on curved paths in the test suite that need it, and for 170 of 182 straight moves that were forced through it. If not, other tolerances for the Boolean and other descriptions of the walls are tried. That can take minutes, so after the second failure the engine checks if there is any hope. It cuts all faces once more and looks at some points of each piece, on both sides. If a piece is covered in one place and not in another, a cut is missing between them, and OCCT would miss it every time. The error then says where. It also stops when three different solids were wrong at the same place, or after four wrong attempts. Moves that work have at most one and two of these before.

### Folds

Where a silhouette runs along the move, the wall it draws folds back on itself. This happens on saddle-shaped surfaces, like the inside of a ring. For the cell method, such walls are prepared:

- The silhouette is cut exactly at the fold. On a surface with the normal $n$, that is where its tangent $c'$ changes sides:

```math
(c' \times v) \cdot n = 0
```

- The wall gets a better description. OCCT describes it by the curve itself, as $c(s) + \lambda\,v$. At the fold a step in $s$ doesn't move the point sideways at all, and OCCT loses track. The same wall can be described by its cross-section $p(\tau)$, the curve projected across the move, with its length $\tau$ as the parameter. Then every step counts.
- Where the wall starts, a result can contain a hair: two edges some micrometres long that lie on each other. They are merged.

### When it doesn't work

Some directions are still too much for OCCT, mostly when silhouettes run almost along the edges of a freeform body, or when the move is almost, but not exactly, parallel to small fillets or to the plane of a complete ring. A slightly different direction usually works.

### Almost parallel

A move exactly along a face is easy: the face slides. If it is 0.000001° off, the face moves out by a hair, silhouettes run beside edges, and walls nearly lie on each other. OCCT can't separate them. That is the normal case in CAD, because rounding turns (0, 20, 0) into (0.000000000001, 20, 0).

So the engine looks at all directions within the tolerance and takes the one that is exactly along or across the most faces and axes of the body (`geom/snap.py`). On curved paths it does the same with the plane of the path, and with the direction at both ends of every piece. Then it puts the pieces together again, end to end (`engine/pieces.py`). No point of the path moves by more than the tolerance.

A move that is farther off than that stays as it is, but the report contains a warning, and so does the message if it fails. Two things help: make the move exact, or allow a larger `tolerance`.

## Curved paths, step by step

This works for paths in one plane, if the body doesn't turn. Corners are allowed.

On a curved path a point of the surface can be front for a part of the time only. Take every surface point and all the times at which it is front. Together with the body at the start, that is the swept volume. The engine builds the border of this set, face by face.

### One angle decides

Without rotation, $h$ depends only on two directions in the plane of the path: $\varphi$, the direction of travel, and $\psi(x)$, the direction in which the normal points as seen in that plane. A point is front exactly when

```math
|\psi(x) - \varphi(t)| < 90^\circ
```

So the path is cut into **slabs** in which $\varphi$ only grows or only shrinks, by 100° at most. Then each point changes sides at most once per slab, and the time of it follows from the angle alone. There are cuts at corners and inflections, and where a straight part begins. The engine uses the parameter of the path's own curve as its clock, because the speed doesn't matter for the volume. So arcs and splines stay exact.

An arc often ends exactly where it is parallel to a flat face, or a tiny bit later. If it ends 0.001° later, the face first changes sides and then moves out by 0.000000005 mm, and nothing can tell its two positions apart. So the last bit of such a path is replaced by a straight line along the face, if that moves the end by less than a tenth of the tolerance. The same is done for the edges where a fillet begins, because a silhouette would only leave them by a hair.

### The faces of the boundary

| Face | What it is | Its surface |
| --- | --- | --- |
| **Caps** | the pieces of the body that are back at the start or front at the end. At a corner, the pieces that change sides there | the body's own |
| **Strips** | what an edge of the body draws while one of its two faces is front and the other is back | plane, cylinder, extrusion, or a spline surface |
| **Envelopes** | what the silhouette draws as it wanders over a round face | torus behind a ball on an arc, cylinder and cone behind cylinders and cones, otherwise a surface of revolution or a spline surface |
| **Flipped faces** | a flat face changes sides as a whole, at one moment. A copy of it stays at that position | the body's own |

All of these are built directly between the curves that border them. Two faces that meet use the same edge object, so nothing has to be sewn, and each edge has two faces by construction. Splines are fitted to $10^{-7}$ mm.

Which of the areas between the curves belong to the boundary is decided in the parameter plane of each surface: along the edge and along time for a strip, along the silhouette and along time for an envelope (`geom/arrange.py`).

For a convex body on a path that doesn't bend too much, these faces are the result. Some faces can't be on the outside anywhere: strips behind concave edges, and envelopes of hollow faces. If there are any of them, or if the faces cross each other, the [cell method](#the-cell-method) sorts out what is outside. It first tries without the hidden faces, then with them.

For a ball with radius $r$ on a path with length $L$ and for an upright cylinder with height $H$, the volume is known:

```math
V = \pi r^2 L + \tfrac43 \pi r^3, \qquad V = H\,(2 r L + \pi r^2)
```

### Tight bends

The envelope folds back over itself where a face and the path bend equally, for example when a ball of radius 10 moves on an arc of radius 8. With the normal curvature $\kappa_S$ of the surface in the direction of travel and the curvature $\kappa_\Gamma$ of the path towards the surface's normal, that is where

```math
\kappa_S = \kappa_\Gamma
```

On one side of the fold the envelope can be outside, on the other side it is hidden. So the envelopes are cut exactly along the folds, and the cell method does the rest. The folds are straight lines on cylinders, points on the axis of an arc for round faces, and traced curves on splines and cones.

### What doesn't work yet

These raise an error instead of giving a wrong solid:

- Freeform faces while the path is curved, like lofts. So do tori that don't lie in the plane of the path: the fillet around a hole, unless the hole is perpendicular to that plane. On straight parts of a path they are no problem.
- A ball that is larger than the bend radius of a *spline*. On an arc it works. The surfaces come so close to each other there that OCCT can't separate them.
- A torus on an arc with the same radius.
- Some moves where two faces of the boundary touch and cross from there, if neither of them is a plane, cylinder, cone, sphere or torus, or if they touch along a curve instead of at a corner. The angle between them is so flat at first that OCCT loses the beginning of the curve, and then doesn't cut the faces. This happens where a small chamfer is bent less than the path: its envelope folds, and where the fold starts it touches the strip behind the chamfer's edge. The error says where. A slightly different path can help.

## Turns about an axis

`solid_revolve()` turns the body by the angle $\theta$ about an axis through $a$ with the direction $\omega$, like build123d's `revolve()` turns a face:

```math
g(t)\,x = a + R(t\theta)\,(x - a)
```

Seen from the body, every point moves with $v(x) = \theta\,\omega \times (x - a)$, at all times. So $h(x) = n(x) \cdot v(x)$ doesn't depend on time, just as for a straight move, and each point of the surface is front, back or sliding for the whole turn.

### Partial turns

They use the [steps of straight moves](#straight-moves-step-by-step), with circles about the axis instead of lines:

- The silhouettes are traced where $n(x) \cdot \bigl(\omega \times (x - a)\bigr) = 0$. The speed is divided by the largest distance of the body from the axis, so that its values are about 1, like the vector of a straight move.
- Curves and edges that pass through the axis are cut there. A point on the axis doesn't move, so $h = 0$ there whatever the normal does.
- The front pieces are turned instead of extruded (`BRepPrimAPI_MakeRevol`). The walls that the silhouettes draw are surfaces of revolution. A curve square to the axis draws a flat wall, and it gets a plane: OCCT makes planes only from lines, and its Booleans can't join a flat surface of revolution with a plane that it lies on (`flatten_turned()` in `engine/walls.py`).
- The rays that find pieces running into the body, and the point test, follow circles: a point is covered if its arc back to where the turn started meets the body.
- An axis that is almost along an axis of the body, or almost through the centre of a sphere or the axis of a cylinder, becomes exactly that, if no point moves by more than the tolerance. An angle that is that close to 360° becomes a full turn.
- Faces that slide all the time are surfaces of revolution about the axis: planes across it, and cylinders, cones, spheres and tori around it. A body made of nothing else covers only itself, and is returned unchanged.

For a box $x_0 \le x \le x_1$ beside the axis, with $|y| \le b$ and the height $H$, the volume is known while the turned box doesn't reach its start. Circles beyond $x_1$ meet the box at its two outer corners. Once the turn is wider than the gap between them, the circular segment beyond $x_1$ is covered too:

```math
V = H \left( 2b\,(x_1 - x_0) + \rho^2 \arccos\frac{x_1}{\rho} - x_1 b + \frac{\theta}{2}\bigl(\rho^2 - x_0^2\bigr) \right), \qquad \rho^2 = x_1^2 + b^2
```

### A full turn

After a full turn, the swept volume is a body of revolution. In a half-plane through the axis, with the distance $r$ from the axis and the height $z$ along it, it covers every point whose circle about the axis meets the body: the body's outline, seen around the axis. So the engine draws that outline in 2D and revolves it once (`engine/full_turn.py`). There is no Boolean in 3D, so this also works where the axis passes through the surface of the body. All full turns in the tests give a correct result.

1. The faces are cut along the silhouettes, as for a partial turn.
2. The border of the outline is made of the images $\bigl(r(x), z(x)\bigr)$ of the silhouettes, of the edges between pieces that look different ways, and of flat faces across the axis. An image turns back where its edge runs along its circle, and is cut there. Edges that lie in a half-plane through the axis already are turned into it exactly. Straight images become lines, all others are fitted to $10^{-5}$ mm. Images that lie on each other, like those of the two halves of a symmetric body, are drawn once.
3. A rectangle of the half-plane is cut along these curves. The areas whose circle meets the body are kept and joined. Curves that end inside them are removed, and what is left is revolved by 360°.

Where an image turns back, it moves like the square of the distance from there. A curve fitted in the parameter of the edge would stand still at that end, and so would the surface it turns into. OCCT's distance searches then miss points right beside that surface. So the fit uses a parameter that runs like the square root of the edge's own there, and every step counts.

The volume of a full turn follows from Pappus's rule: the area $A$ of the outline times the length of the circle through its centroid, $V = 2\pi\,\bar r\,A$. For a ball with the radius $R$ whose centre is $c < R$ from the axis, the outline is the disc without the part beyond the axis.

### Where the axis passes through a face

Partial turns of a body whose surface the axis passes through at a point aren't supported in 0.1.0, unless the surface is flat and square to the axis there. Examples are a pin lying across the axis, a cone tilted through it, and a ball around a point of it. A silhouette runs through every such point, and the wall it draws has a pole there. For the pin it is a quarter of a sphere inside the pin that touches its surface only at the poles, and OCCT's Booleans fail on such contacts. For the ball the solid is right, but `BRepAlgoAPI_Check` aborts on it, so it can't be checked, and it is rejected.

These turns raise a `SweepError` that names the point and says that a full turn works. A flat face square to the axis is no problem: it slides and draws no wall. So a box or a lever with a hub that the axis passes through from top to bottom works, and so do bodies that touch the axis along a face or an edge. The tests keep the three cases above as expected failures, so a fix shows up.

## How results are checked

The definition of the swept volume gives an exact test for any point $y$ that needs no swept solid at all. Instead of moving the body, move the point backwards. It is covered if it meets the resting body at some time:

```math
y \in SV \iff \exists\, t \in [0,1] : \; g(t)^{-1}\,y \in S
```

For a straight move, that is a line from $y$ back along the vector, for a turn an arc about the axis. Either it meets the body or it doesn't.

**Every result** that `solid_sweep()` and `solid_revolve()` return has passed these checks:

- It is one closed solid, and OCCT's `BRepCheck_Analyzer` accepts it.
- No edge has a tolerance above 0.001 mm (10 × the one asked for). OCCT closes gaps by raising tolerances, and no other check looks inside of them. Only corners and edges shorter than 0.2 mm may have up to 0.02 mm: where two faces touch at a very flat angle, OCCT sometimes ends their curve too early. The report has a warning then. `max_gap` sets this limit, and `max_gap=0` rejects such gaps too. The tests run that way (`tests/conftest.py`).
- `BRepAlgoAPI_Check` finds no faces that cross. The first check can't see that.
- The point test agrees with the solid at some 1,000 to 20,000 points: 0.001 mm inside and outside of its own faces, of all faces that the true boundary is a part of, and at random places. The second group finds what is missing: for example a small void that was filled by mistake. 1,500 points of it are tested first, so most wrong solids are rejected within seconds.

A body that a turn takes onto itself, like a cylinder about its own axis, is returned as it is. It still has to pass `BRepCheck_Analyzer` and `BRepAlgoAPI_Check`, but there is nothing to compare.

**The test suite** goes further, with code that doesn't use the engine (`solidsweep/oracle`). It compares 1,000 random points per case, and 20,000 to 200,000 with `pytest --slow`. It also measures how far points on the result are from the true boundary, and compares volumes with formulas where there are any. The signed distance to the swept volume is

```math
\mathrm{dist}(y, SV) = \min_{t \in [0,1]} \mathrm{dist}\bigl(g(t)^{-1}\,y,\; S\bigr)
```

This is exact outside and on the boundary. Inside, the sign is right, but the point can be deeper than it says. In the tests the points on the results have to be within 0.0002 mm, which is twice the tolerance. Most are within 0.000001 mm.

To be fast, the oracle first asks a triangle mesh of the body. The mesh may only decide about points that are farther from it than twice its deflection. Closer points get the exact test.

## Motions: path, gizmo and rotation

> The motions below exist and are tested, but `solid_sweep()` and `swept_volume()` accept only paths in one plane without rotation so far. Turns about a fixed axis have a motion of their own, `RevolveMotion`, see [Turns about an axis](#turns-about-an-axis).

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
- **Rotation laws** are functions of $s$ that return a rotation. `angles()`, `gizmo_axes()` and `keyframes()` in `solidsweep.motion` build them (not exported at the top: sweeping a body that turns is planned). Only $R(0)^{-1}R(s)$ counts, so the body always starts where it is.
- **`twist`** turns about the direction of travel and comes before `rotation`.
- **Corners.** Under `FOLLOW` the body turns about the corner point before it goes on. That takes time but no length, so $t$ and $s$ differ there. Everywhere else $t = s$.

## Paths in space and rotation (planned)

On a helix, or when the body turns while it moves along a path, one angle isn't enough any more. A point can change sides several times, and the surface that it leaves is a general **envelope**:

```math
E = \bigcup_{t} \; g(t)\,\{\, x \in \partial S : h(x,t) = 0 \,\}, \qquad \partial SV \;\subseteq\; S_{\text{start}} \cup S_{\text{end}} \cup E
```

It has to be fitted for all kinds of faces. It folds where $h$ has a double root in time. The faces of the boundary, the cell method and the checks stay the same.

## The code

| Folder | What it does |
| --- | --- |
| `motion/` | Where the body is at time $t$ and how fast it moves. `path.py` has `PathMotion` and `LinearMotion`, `revolve.py` has `RevolveMotion`, `gizmo.py` the formula above, `frames.py` the path frames, `laws.py` the rotation laws |
| `geom/` | Tools without any knowledge of sweeping: `sampling.py` (points and normals on faces), `tracer.py` (curves $f = 0$ on a face), `split.py` (cut faces along them), `fit.py` (splines through functions), `snap.py` (exact directions instead of almost exact ones), `prepare.py` (heal a body), `repair.py` (curves on surfaces that don't fit), `arrange.py` (areas between curves), `sheet.py` (a surface to build faces on), `weld.py` (faces that share their edges) |
| `engine/` | Builds the solid. `straight.py` has the steps for straight moves and partial turns, with `moves.py` (what a straight move or a turn does to points and faces) and `axis.py` (cuts where curves pass through the axis). `full_turn.py` has the outline of a full turn. `curved.py` has those for curved paths, with `pieces.py` (the path, exactly along what it nearly is) and `route.py` (slabs), `facing.py` (the body and its angles $\psi$), `envelope.py` (strips and envelopes) and `covers.py` (the point test). For both: `trimmer.py` (the cell method) with `contacts.py` (faces that touch at a corner), `assemble.py` (puts faces together and checks), `boolean.py` (runs Booleans in a process of their own). `walls.py` has the better walls |
| `oracle/` | The point test and the distance to the swept volume. Used by the tests. The engine borrows `field.py`, the distance to a resting solid, for its own check |
| `api.py` | `solid_sweep()` and `solid_revolve()` |

`swept_volume()` is the function below `solid_sweep()` and `solid_revolve()`. It also returns a report: how many faces were cut, moved and fused, how long each stage took, and how large the fitting error is.

### What we learned about OCCT

These cost time. Most of them only show when you compare with the point test.

| What | What to do |
| --- | --- |
| The glue option of the fuse (`BOPAlgo_GlueShift`) gives wrong volumes for solids that overlap, and the result passes `BRepCheck` | never use it here |
| `BRepCheck_Analyzer` accepts shells that cross or slide along themselves | also run `BRepAlgoAPI_Check` |
| The fuse can run forever, and can't be stopped from Python. `BRepAlgoAPI_Check` can crash Python | `boolean.py` runs them in a helper process with a time limit |
| The 2D classifier (`IntTools_FClass2d`) never returns for faces with endless parameters, which Booleans sometimes make | look at the parameters first |
| Booleans close gaps by giving a vertex a larger tolerance, 1.8 mm in one case. The solid was 66 mm³ wrong, and valid for `BRepCheck` | reject large tolerances |
| They also give vertices 0.001 mm where the edges meet within 0.0000000001 mm | reduce them to what the edges need (`tighten()` in `geom/repair.py`), and check again |
| Intersections lose the first 0.01 mm of a curve where two faces are tangential at its start. Then the faces aren't cut at all | avoid such contacts, cut faces that touch at a corner ourselves (`engine/contacts.py`), and notice the rest early (`missed_cut()` in `engine/trimmer.py`) |
| `BOPAlgo_MakerVolume` sometimes loses a cell, although it has cut all faces correctly | choose among the cut faces instead |
| `BRepPrimAPI_MakePrism` sometimes builds a prism inside out, or a flat wall with its normal the wrong way round | compare the orientation of its base with the original face, and check the border of flat walls |
| `ShapeUpgrade_ShapeDivideClosed` approximates its cuts, up to 0.00001 mm off | replace them by the surface's exact curves |
| `ShapeUpgrade_UnifySameDomain` changes its input, even when it fails. The curves it makes for joined edges on spheres are up to 0.02 mm off, and it still claims a tolerance of 0.0000001 mm | give it a copy, and repair the curves (`geom/repair.py`) |
| In Python, OCCT's exceptions don't derive from `Standard_Failure` as they do in C++ | collect all exception classes of `OCP` (`engine/result.py`) |
| Asking for things a broken shape doesn't have can crash Python | run `BRepCheck_Analyzer` first, and do nothing with shapes that fail it |
| `BRepClass3d_SolidClassifier` is wrong now and then close to a face | let the nearest surface point and its normal decide |
| The default volume, also build123d's `.volume`, is 0.6 % off for a freeform loft in the tests. The adaptive variant is 1 % off for a swept torus, and different for every accuracy one asks for | `geom/measure.py` uses `VolumePropertiesGK` for exact values |
| `VolumePropertiesGK` never returns for some faces next to a fold, at any accuracy. The adaptive area can take a second per face | where the sign or the size is enough, the engine uses the default. Only flat cells get the exact value, in the helper process with a time limit |
| The distance between an edge and a solid (`BRepExtrema_DistShapeShape`) can be 0.0002 mm too large | refine it from the place that was found |
| Intersections lose curves where the parametrisation of a surface stands still | describe the surface differently, see [Folds](#folds) |
| Distance searches (`BRepExtrema_DistShapeShape`, also the local one) miss the closest point beside an edge where the parametrisation of a surface stands still. The point then seems inside | fit curves so that they never stand still, see [A full turn](#a-full-turn) |
| Booleans fail where a wall touches the body at a single point, like a surface of revolution with its pole on the axis | not solved yet, see [Where the axis passes through a face](#where-the-axis-passes-through-a-face) |
| `BRepAlgoAPI_Check` aborts on some correct solids, like a ball turned by 90° about an axis through it | the result is rejected |
| Intersecting a whole circle with a B-spline face (`IntCurvesFace_ShapeIntersector`) takes 50 ms, a quarter of it 0.15 ms | cast arcs in quarters (`cast_arc()` in `engine/moves.py`) |
| The splitter keeps curves that end inside an area as `INTERNAL` edges of its face. Revolved, they become faces inside the solid | remove them before revolving |

## Contributing

Set up the project as described in the [README](../README.md#development).

- **A part that fails:** a `SweepError` with a small example (the body as code or STEP file, and the vector, path or axis and angle) is a useful bug report. A wrong result is an urgent one.
- **See what happens inside:** `swept_volume(solid, LinearMotion(v), debug="debug")` saves the intermediate shapes as numbered BREP files. Open them with `import_brep()`.
- **Tests come first.** `tests/fixtures.py` has the bodies and paths. `assert_covers()` checks any result against the definition of the swept volume. A new case is usually one line.
- **Never return an unchecked solid.** A `SweepError` is better than a solid that is slightly wrong.
- **Keep shapes connected.** Pieces that belong together share their edges and faces in OCCT's data structure. Where that isn't possible, gaps and tolerances cause trouble later.
- **The oracle stays independent** of the engine. It's only worth something as long as it can't make the same mistake.

## Roadmap

1. Partial turns where the axis passes through a face at a point: an exact construction around those points, so that no Boolean is needed there. And a way to check a ball turned about an axis through it, where `BRepAlgoAPI_Check` aborts now
2. Paths in space without rotation, and freeform faces on curved paths
3. Rotation on a path: following it, twist, rotation laws
4. `solid_sweep()` with all options, and `mode=` for `BuildPart`
5. Exact surfaces in more cases, and speed

Not planned: bodies that change their size on the way, and moving faces or shells instead of solids.

## References

- H. Erdim, H. T. Ilieș, [Classifying points for sweeping solids](https://cdl.engr.uconn.edu/papers/erdim2008classifying.pdf), Computer-Aided Design, 2008. The point test.
- W. Wang, B. Jüttler, D. Zheng, Y. Liu, [Computation of rotation minimizing frames](https://i.cs.hku.hk/GraphicsGroup/publications/pdf/Computation%20of%20rotation%20minimizing%20frames.pdf), ACM Transactions on Graphics 27(1), 2008. The double reflection method.
- [Local and global analysis of parametric solid sweeps](https://ar5iv.labs.arxiv.org/html/1305.7351) and [A procedural framework and mathematical analysis for solid sweeps](https://arxiv.org/pdf/1204.0908). Envelopes and where they fold.
- S. Sellán, N. Aigerman, A. Jacobson, [Swept volumes via spacetime numerical continuation](https://www.dgp.toronto.edu/projects/swept-volumes/), SIGGRAPH 2021. A different way, for meshes.
