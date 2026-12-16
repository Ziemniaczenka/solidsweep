"""solid_sweep() and solid_revolve(): the functions to use in parts.

Their options are keyword-only, so that a builder mode (mode= in a BuildPart) can be added later without breaking calls.
"""

from build123d import Axis, Edge, Part, Solid, VectorLike, Wire
from OCP.BRepCheck import BRepCheck_Analyzer

from . import deadline
from .engine import SweepError, swept_volume
from .engine.assemble import self_intersections, unify
from .engine.boolean import fuse
from .motion import LinearMotion, Motion, PathMotion, RevolveMotion


def solid_sweep(
    body: Solid | Part,
    path: VectorLike | Edge | Wire,
    *,
    tolerance: float = 1e-4,
    clean: bool = True,
    max_gap: float | None = None,
    time_limit: float | None = 300.0,
) -> Part:
    """Everything `body` covers while it moves along `path`, without turning.

        pocket = block - solid_sweep(plug, (0, 20, 0))
        track = block - solid_sweep(pin, CenterArc((0, 0, 0), 30, 0, 90))

    The result is checked before you get it. If no correct solid is found, this raises SweepError. `body` itself
    isn't changed. Inside a BuildPart the result isn't added by itself: use add().

    Args:
        body: one or more solids. Several are swept one by one and joined
        path: a vector, or an Edge or Wire: straight, or in one plane. Only its shape counts, not where it is: the body
            starts where it is and moves the way the path goes from its start. Corners are allowed
        tolerance: mm
        clean: join faces that were only cut on the way
        max_gap: the largest gap allowed at corners (mm), see swept_volume(). 0: none. None: 0.02 mm
        time_limit: seconds for everything. Then it stops with a SweepError, which lists the solids rejected until then. None: no limit
    """
    motion = PathMotion(path) if hasattr(path, "edges") else LinearMotion(path)
    return _swept(body, motion, tolerance, clean, max_gap, time_limit)


def solid_revolve(
    body: Solid | Part,
    axis: Axis = Axis.Z,
    revolution_arc: float = 360.0,
    *,
    tolerance: float = 1e-4,
    clean: bool = True,
    max_gap: float | None = None,
    time_limit: float | None = 300.0,
) -> Part:
    """Everything `body` covers while it turns about `axis` by `revolution_arc` degrees, like build123d's revolve()
    turns a face.

        groove = shaft - solid_revolve(Pos(12, 0, 0) * Sphere(2))
        room = case - solid_revolve(lever, Axis((0, 0, 0), (0, 1, 0)), 75)

    The result is checked before you get it. If no correct solid is found, this raises SweepError. `body` itself
    isn't changed. Inside a BuildPart the result isn't added by itself: use add().

    Partial turns of a body whose surface the axis passes through at a point (a pin across the axis, a ball around a
    point of it) aren't supported yet: they raise a SweepError that says where. A full turn works for them.

    Args:
        body: one or more solids, where the turn starts. Several are turned one by one and joined
        axis: the axis to turn about. The turn is right-handed about its direction
        revolution_arc: degrees, -360 to 360 and not 0. Negative turns the other way
        tolerance: mm
        clean: join faces that were only cut on the way
        max_gap: the largest gap allowed at corners (mm), see swept_volume(). 0: none. None: 0.02 mm
        time_limit: seconds for everything. Then it stops with a SweepError, which lists the solids rejected until then. None: no limit
    """
    return _swept(body, RevolveMotion(axis, revolution_arc), tolerance, clean, max_gap, time_limit)


def _swept(body: Solid | Part, motion: Motion, tolerance: float, clean: bool, max_gap: float | None, time_limit: float | None) -> Part:
    """Each solid of `body` swept, and the results joined."""
    solids = body.solids()
    if not solids:
        raise ValueError("the body has no solid")
    with deadline.limited(time_limit):
        swept = [swept_volume(s, motion, tolerance=tolerance, clean=clean, max_gap=max_gap, time_limit=time_limit).solid for s in solids]
        if len(swept) == 1:
            return Part(swept)
        try:
            joined = fuse([s.wrapped for s in swept], tolerance)
        except deadline.TimeUp as up:
            raise SweepError(up.advice("joining the swept solids")) from None
    for shape in (unify(joined), joined) if clean else (joined,):
        if BRepCheck_Analyzer(shape).IsValid() and not self_intersections(shape):
            return Part(Part(shape).solids())
    raise SweepError("the solids were swept, but joining them failed: sweep body.solids() one by one")
