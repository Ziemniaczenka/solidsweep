"""Areas that loose edges enclose in a plane of parameters.

The edges don't cross. They only meet at nodes, and nodes are known by name, not by position. So nothing here depends on
tolerances, except the order of the edges around a node.
"""

from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class Loose:
    """An edge from node `start` to node `end`. `points` (N, 2) follow it, dense towards both ends."""

    name: Hashable
    start: Hashable
    end: Hashable
    points: np.ndarray


class AreaError(ValueError):
    """The lines don't divide the surface into areas."""


@dataclass
class Area:
    """One connected area. The outer loop runs counterclockwise, the others, around holes, clockwise."""

    loops: list[list[tuple[Hashable, bool]]]  # (edge, True if the loop runs along it and not against it)
    outlines: list[np.ndarray]  # the same as closed polylines (N, 2)

    @cached_property
    def inner(self) -> np.ndarray:
        """A point well inside."""
        a = np.vstack([o[:-1] for o in self.outlines])
        d = np.vstack([np.diff(o, axis=0) for o in self.outlines])
        size = np.linalg.norm(d, axis=1)
        long = np.argsort(-size)[:40]
        normal = np.stack([-d[long, 1], d[long, 0]], axis=1) / np.maximum(size[long], 1e-300)[:, None]
        extent = np.ptp(self.outlines[0], axis=0).max()
        depth = extent * np.geomspace(0.5, 1e-8, 36)
        candidates = (a[long] + d[long] / 2) + depth[:, None, None] * normal  # (depth, edge, 2)
        candidates = np.vstack([self.outlines[0][:-1].mean(axis=0), candidates.reshape(-1, 2)])
        depth = np.concatenate([[np.inf], np.repeat(depth, len(long))])
        inside = self.contains(candidates)
        candidates, depth = candidates[inside], depth[inside]
        if not len(candidates):
            raise AreaError("an area without an inside")
        best, found = 0.0, candidates[0]
        for k in range(0, len(candidates), 40):  # the deepest first. None is farther from the border than its depth
            if depth[k] <= best:
                break
            distance = _distance(candidates[k : k + 40], a, d)
            if distance.max() > best:
                best, found = distance.max(), candidates[k + int(distance.argmax())]
        return found

    def contains(self, p: np.ndarray) -> np.ndarray:
        inside = np.zeros(len(p), bool)
        for o in self.outlines:
            inside ^= _winds(p, o)
        return inside

    def samples(self) -> np.ndarray:
        """Points all over the area."""
        low, high = self.outlines[0].min(axis=0), self.outlines[0].max(axis=0)
        a, b = np.meshgrid((np.arange(24) + 0.5) / 24, (np.arange(24) + 0.5) / 24, indexing="ij")
        p = low + np.stack([a, b], axis=-1).reshape(-1, 2) * (high - low)
        return np.vstack([self.inner, p[self.contains(p)]])

    def size(self) -> float:
        return sum(map(_signed_area, self.outlines))


def areas(edges: list[Loose]) -> list[Area]:
    """All bounded areas between the edges. Edges that end in the open are ignored."""
    edges = _without_loose_ends(edges)
    if not edges:
        return []
    everything = np.vstack([e.points for e in edges])
    low, size = everything.min(axis=0), np.maximum(np.ptp(everything, axis=0), 1e-300)
    lines = [(e.points - low) / size for e in edges]

    # half edges: 2 k runs along edge k, 2 k + 1 against it
    tail = [n for e in edges for n in (e.start, e.end)]
    around = defaultdict(list)
    for h, node in enumerate(tail):
        around[node].append(h)
    line = lambda h: lines[h // 2] if h % 2 == 0 else lines[h // 2][::-1]
    following = {}
    for mine in around.values():
        order = _by_angle([line(h) for h in mine])
        ordered = [mine[i] for i in order]
        for i, h in enumerate(ordered):  # arriving at the node against h, go on along the next edge clockwise
            following[h ^ 1] = ordered[i - 1]

    loops, seen = [], set()
    for start in range(len(tail)):
        if start in seen:
            continue
        loop, h = [], start
        while h not in seen:
            seen.add(h)
            loop.append(h)
            h = following[h]
        outline = np.vstack([line(h)[:-1] for h in loop] + [line(loop[0])[:1]])
        loops.append((loop, outline, _signed_area(outline)))

    outer = [x for x in loops if x[2] > 1e-14]
    found = [([x], x[1], x[2]) for x in outer]
    for loop in loops:
        if loop[2] > 1e-14:
            continue
        # the outside of a connected group of edges: a hole in the smallest area around it, or the outside of everything
        mine = {h ^ 1 for h in loop[0]}
        probe = loop[1][: max(1, len(loop[1]) - 1)]
        best = None
        for group in found:
            if mine & set(group[0][0][0]):
                continue
            if _winds(probe, group[1]).mean() > 0.5 and (best is None or group[2] < best[2]):
                best = group
        if best is not None and abs(loop[2]) > 1e-14:
            best[0].append(loop)
    name = lambda h: (edges[h // 2].name, h % 2 == 0)
    return [Area([[name(h) for h in loop] for loop, *_ in group], [outline * size + low for _, outline, _ in group]) for group, *_ in found]


def _without_loose_ends(edges: list[Loose]) -> list[Loose]:
    while True:
        count = defaultdict(int)
        for e in edges:
            count[e.start] += 1
            count[e.end] += 1
        keep = [e for e in edges if count[e.start] > 1 and count[e.end] > 1]
        if len(keep) == len(edges):
            return edges
        edges = keep


def _by_angle(lines: list[np.ndarray]) -> list[int]:
    """Order of edges that leave the same node, counterclockwise. They are compared at the same small distance."""
    if len(lines) < 3:
        return list(range(len(lines)))
    reach = min(np.linalg.norm(x - x[0], axis=1).max() for x in lines)
    best, clearest = None, -1.0
    for share in (1e-3, 1e-2, 1e-1):
        directions = np.array([_at_distance(x, share * reach) - x[0] for x in lines])
        angle = np.arctan2(directions[:, 1], directions[:, 0])
        order = np.argsort(angle)
        gaps = np.diff(np.append(angle[order], angle[order[0]] + 2 * np.pi))
        if gaps.min() > 1e-3:
            return order.tolist()
        if gaps.min() > clearest:
            best, clearest = order.tolist(), gaps.min()
    return best


def _at_distance(x: np.ndarray, radius: float) -> np.ndarray:
    """Where a polyline first gets this far from its start."""
    away = np.linalg.norm(x - x[0], axis=1)
    k = int(np.argmax(away >= radius))
    if k == 0:
        return x[-1]
    share = (radius - away[k - 1]) / (away[k] - away[k - 1])
    return x[k - 1] + share * (x[k] - x[k - 1])


def _signed_area(o: np.ndarray) -> float:
    p = o - o[0]
    return float((p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]).sum() / 2)


def _winds(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Is a point inside a closed polyline?"""
    a, b = o[:-1], o[1:]
    crosses = (a[:, 1] > p[:, None, 1]) != (b[:, 1] > p[:, None, 1])
    rise = np.where(b[:, 1] != a[:, 1], b[:, 1] - a[:, 1], 1)
    at = a[:, 0] + (p[:, None, 1] - a[:, 1]) / rise * (b[:, 0] - a[:, 0])
    return (crosses & (p[:, None, 0] < at)).sum(axis=1) % 2 == 1


def _distance(p: np.ndarray, a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """From points to the nearest of the segments a, a + d."""
    t = np.clip(((p[:, None] - a) * d).sum(axis=-1) / np.maximum((d * d).sum(axis=1), 1e-300), 0, 1)
    return np.linalg.norm(p[:, None] - a - t[..., None] * d, axis=-1).min(axis=1)
