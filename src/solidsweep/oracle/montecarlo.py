"""Checks of a swept solid with random points. They share no code with the engine that builds it."""

from dataclasses import dataclass

import numpy as np
from build123d import Solid
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt2d
from OCP.IntTools import IntTools_FClass2d
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN

from ..geom.measure import rough_area
from ..geom.topo import unique
from ..motion import Motion
from .field import BodyField
from .pmc import SweptOracle


def mc_volume(motion: Motion, body: Solid, n: int = 20_000, seed: int = 1, oracle: SweptOracle | None = None) -> tuple[float, float]:
    """(volume covered by the moving body, its standard deviation)."""
    oracle = oracle or SweptOracle(body, motion)
    low, high = oracle.bounding_box()
    points = np.random.default_rng(seed).uniform(low, high, (n, 3))
    share, box = oracle.contains(points).mean(), np.prod(high - low)
    return float(share * box), float(box * np.sqrt(share * (1 - share) / n))


@dataclass
class Comparison:
    """Random points: inside the candidate or not, against inside the true swept volume or not."""

    points: int
    missed: np.ndarray  # covered by the motion, but not in the candidate
    too_much: np.ndarray  # in the candidate, but never covered
    on_boundary: int  # different, but closer to the boundary than the tolerance allows to tell
    volume: float  # of the true swept volume, estimated from the same points
    sigma: float  # standard deviation of that estimate

    @property
    def mismatch(self) -> float:
        return (len(self.missed) + len(self.too_much)) / self.points


def mc_compare(
    candidate: Solid, motion: Motion, body: Solid, n: int = 20_000, tolerance: float = 1e-4, seed: int = 1, oracle: SweptOracle | None = None
) -> Comparison:
    """Compare a candidate with the true swept volume at n random points.

    Differences closer than 3 * tolerance to the true boundary don't count.
    """
    oracle = oracle or SweptOracle(body, motion)
    low, high = oracle.bounding_box()
    points = np.random.default_rng(seed).uniform(low, high, (n, 3))
    covered, found = oracle.contains(points), BodyField(candidate).inside(points)
    different = np.flatnonzero(covered != found)
    distance = oracle.signed_distance(points[different])
    covered[different] = distance < 0  # this looks closer than contains()
    real = (abs(distance) > 3 * tolerance) & (covered[different] != found[different])
    different = different[real]
    share, box = covered.mean(), np.prod(high - low)
    sigma = box * np.sqrt(share * (1 - share) / n)
    return Comparison(n, points[different[covered[different]]], points[different[~covered[different]]], int((~real).sum()), share * box, sigma)


def boundary_check(candidate: Solid, motion: Motion, body: Solid, n: int = 2000, seed: int = 1, oracle: SweptOracle | None = None) -> np.ndarray:
    """Distances between n points on the candidate's faces and the true boundary. All must be about zero."""
    oracle = oracle or SweptOracle(body, motion)
    return abs(oracle.signed_distance(surface_points(candidate, n, seed)))


def surface_points(solid: Solid, n: int, seed: int = 1) -> np.ndarray:
    """About n random points on the faces: by area, but at least 10 on each face."""
    rng, faces, found = np.random.default_rng(seed), unique(solid.wrapped, TopAbs_FACE), []
    areas = [rough_area(f) for f in faces]
    for face, size in zip(faces, areas):
        want = max(10, round(n * size / sum(areas)))
        surface, trim = BRepAdaptor_Surface(face), IntTools_FClass2d(face, 1e-9)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        mine, tries = [], 0
        while len(mine) < want and tries < 1000 * want:
            tries += 1
            u, v = float(rng.uniform(u0, u1)), float(rng.uniform(v0, v1))
            if trim.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                p = surface.Value(u, v)
                mine.append((p.X(), p.Y(), p.Z()))
        found += mine
    return np.array(found)
