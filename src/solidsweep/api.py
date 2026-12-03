"""solid_sweep(): the function to use in parts. Straight moves only for now, the full version comes with M9."""

from build123d import Edge, Part, Solid, VectorLike, Wire
from OCP.BRepCheck import BRepCheck_Analyzer

from .engine import SweepError, swept_volume
from .engine.assemble import self_intersections, unify
from .engine.boolean import fuse
from .motion import LinearMotion, PathMotion


def solid_sweep(body: Solid | Part, path: VectorLike | Edge | Wire, *, tolerance: float = 1e-4, clean: bool = True) -> Part:
    """Everything `body` covers while it moves straight along `path`.

        pocket = block - solid_sweep(plug, (0, 20, 0))

    The result is checked before you get it. If no correct solid is found, this raises SweepError. `body` itself
    isn't changed. Inside a BuildPart the result isn't added by itself: use add().

    Args:
        body: one or more solids. Several are swept one by one and joined
        path: a vector, or a straight Edge or Wire. Only its direction and length count, the body starts where it is
        tolerance: mm
        clean: join faces that were only cut on the way
    """
    solids = body.solids()
    if not solids:
        raise ValueError("the body has no solid")
    motion = PathMotion(path) if hasattr(path, "edges") else LinearMotion(path)
    swept = [swept_volume(s, motion, tolerance, clean=clean).solid for s in solids]
    if len(swept) == 1:
        return Part(swept)
    joined = fuse([s.wrapped for s in swept], tolerance)
    for shape in (unify(joined), joined) if clean else (joined,):
        if BRepCheck_Analyzer(shape).IsValid() and not self_intersections(shape):
            return Part(Part(shape).solids())
    raise SweepError("the solids were swept, but joining them failed: sweep body.solids() one by one")
