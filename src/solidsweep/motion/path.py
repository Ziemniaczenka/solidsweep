"""PathMotion and LinearMotion: the two motions users build."""

from collections.abc import Callable, Sequence

import numpy as np
from build123d import Edge, FrameMethod, Location, Vector, VectorLike, Wire

from .frames import Frames, Track
from .gizmo import GizmoMotion, SweepOrientation, attach
from .laws import Law, RotationLaw


class PathMotion(GizmoMotion):
    """A body riding along a path.

    swept_volume() takes only the path so far: the body keeps its orientation. The other arguments describe a body
    that turns on its way. They are complete here (the tests check them), but sweeping such a motion is planned and
    raises NotImplementedError.

    Args:
        path: Edge or Wire in world coordinates
        orientation: FIXED keeps the body's orientation, FOLLOW turns it with the path
        rotation: extra rotation about the gizmo's axes, a function of s (fraction of the path length)
        twist: degrees about the travel direction, a total or a function of s. Comes before `rotation`
        anchor: the gizmo. None = the path start; a point or Location of the body is first moved onto the path start
        breaks: s values where the rotation law or twist has kinks
        frame_method, up, guide: how FOLLOW picks the direction across the path

    `placement` is how the body has to be moved before the motion starts (the identity without an anchor).
    """

    def __init__(
        self,
        path: Edge | Wire,
        orientation: SweepOrientation = SweepOrientation.FIXED,
        *,
        rotation: RotationLaw | None = None,
        twist: float | Callable[[float], float] | None = None,
        anchor: VectorLike | Location | None = None,
        breaks: Sequence[float] = (),
        frame_method: FrameMethod = FrameMethod.CORRECTED,
        up: VectorLike | None = None,
        guide: Edge | Wire | None = None,
    ):
        follow = orientation == SweepOrientation.FOLLOW
        path = as_edge_or_wire(path)
        track = Track(path)
        straight = track.is_straight
        if twist is not None and not follow and not straight:
            raise ValueError("twist needs SweepOrientation.FOLLOW on a curved path: with FIXED the travel direction changes")
        first = np.zeros(1), np.zeros(1, int)  # s = 0, on the first piece
        start, tangent, _ = (x[0] for x in track.evaluate(*first))
        self.placement, axes = attach(anchor, start, tangent, follow)
        frames = Frames(path, track, frame_method, up, guide if guide is None else as_edge_or_wire(guide)) if follow else None
        if axes is None:
            axes = frames(*first)[0] if follow else np.eye(3)
        if follow and straight and guide is None:
            frames = None  # this frame doesn't turn
        super().__init__(track, frames, Law(rotation, twist, axes.T @ tangent, breaks), axes)


class LinearMotion(PathMotion):
    """A body moving straight by `vector`. It starts where it is.

    Takes the same orientation, rotation, twist, anchor and breaks as PathMotion, and swept_volume() doesn't take
    them yet either. A vector has no position, so the path starts at the anchor (without one: at the world origin).
    That is the point the rotations turn about.
    """

    def __init__(
        self,
        vector: VectorLike,
        orientation: SweepOrientation = SweepOrientation.FIXED,
        *,
        rotation: RotationLaw | None = None,
        twist: float | Callable[[float], float] | None = None,
        anchor: VectorLike | Location | None = None,
        breaks: Sequence[float] = (),
    ):
        self.vector = Vector(vector)
        if not self.vector.length > 1e-6:
            raise ValueError("the vector has no length")
        start = Vector() if anchor is None else anchor.position if isinstance(anchor, Location) else Vector(anchor)
        line = Edge.make_line(start, start + self.vector)
        super().__init__(line, orientation, rotation=rotation, twist=twist, anchor=anchor, breaks=breaks)


def as_edge_or_wire(path) -> Edge | Wire:
    """Also takes build123d's line objects (Line, Spline, Polyline...) and Curves."""
    if isinstance(path, (Edge, Wire)):
        return path
    edges = path.edges() if hasattr(path, "edges") else []
    if not edges:
        raise ValueError(f"the path must be a vector, an Edge or a Wire, not {type(path).__name__}")
    if len(edges) == 1:
        return edges[0]
    wires = Wire.combine(edges)
    if len(wires) != 1:
        raise ValueError("the path must be one connected wire")
    return wires[0]
