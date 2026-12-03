"""The path as a function of length: points, tangents and the frame P(s) that FOLLOW uses (Z on the tangent)."""

import numpy as np
from build123d import Edge, FrameMethod, Plane, Vector, VectorLike, Wire
from OCP.BRep import BRep_Tool
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.TopAbs import TopAbs_REVERSED

from ..geom.nurbs import ArcLength, Curve
from .rotations import about, angle_between, unit

CORNER = 1e-5  # radians: a larger jump of the tangent is a corner
_NODES = 257  # frames stored per smooth piece


class Track:
    """A path by length fraction s in [0, 1], split into smooth pieces."""

    def __init__(self, path: Edge | Wire):
        edges = [(path.wrapped, path.wrapped.Orientation() == TopAbs_REVERSED)] if isinstance(path, Edge) else _ordered(path)
        self.pieces: list[ArcLength] = []
        for edge, backwards in edges:
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve = Curve(edge, backwards)
            marks = [curve.knots[0], *(u for u in curve.possible_kinks() if _is_kink(curve, u)), curve.knots[-1]]
            self.pieces += [ArcLength(curve, a, b) for a, b in zip(marks, marks[1:])]
        self.pieces = [p for p in self.pieces if p.length > 1e-9]
        lengths = np.array([p.length for p in self.pieces])
        self.length = float(lengths.sum())
        if not self.length > 1e-6:
            raise ValueError("the path has no length")
        self.bounds = np.concatenate([[0], np.cumsum(lengths)]) / self.length
        self.bounds[-1] = 1.0
        inner = [b + p.knot_lengths() / self.length for b, p in zip(self.bounds, self.pieces)]
        self.knots = np.unique(np.concatenate([self.bounds, *inner]))  # between two of these the path is infinitely smooth
        self._check_connected()

    def _check_connected(self):
        ends = [p.curve(np.array([p.u0, p.u1]))[0] for p in self.pieces]
        gap = max((np.linalg.norm(a[1] - b[0]) for a, b in zip(ends, ends[1:])), default=0)
        if gap > 1e-5:
            raise ValueError(f"the path isn't connected (gap {gap:.3g})")

    def piece_of(self, s: np.ndarray, within: tuple[float, float] | None = None) -> np.ndarray:
        """Number of the smooth piece s is on. At a joint: the piece inside `within`, else the next one."""
        s = np.asarray(s, float)
        if within is not None:
            s = np.clip(s, within[0] + 1e-9, max(within[1] - 1e-9, within[0] + 1e-9))
        return np.clip(np.searchsorted(self.bounds, s, side="right") - 1, 0, len(self.pieces) - 1)

    def evaluate(self, s: np.ndarray, piece: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point, unit tangent and curvature vector (dT per mm). Each (N, 3)."""
        s = np.asarray(s, float)
        out = np.empty((3, len(s), 3))
        for k in np.unique(piece):
            mine, arc = piece == k, self.pieces[k]
            point, d1, d2 = arc.curve(arc.parameter((s[mine] - self.bounds[k]) * self.length), 2)
            speed = np.linalg.norm(d1, axis=-1, keepdims=True)
            tangent = d1 / speed
            out[0, mine], out[1, mine] = point, tangent
            out[2, mine] = (d2 - (d2 * tangent).sum(-1, keepdims=True) * tangent) / speed**2
        return out[0], out[1], out[2]

    def joints(self) -> list[tuple[float, float, float]]:
        """(s, jump of the tangent in radians, jump of the curvature) between neighbouring pieces."""
        result = []
        for k, s in enumerate(self.bounds[1:-1]):
            _, t, c = self.evaluate(np.array([s, s]), np.array([k, k + 1]))
            result.append((float(s), float(angle_between(t[0], t[1])), float(np.linalg.norm(c[0] - c[1]))))
        return result

    @property
    def is_straight(self) -> bool:
        s = np.linspace(0, 1, 101)
        _, tangent, _ = self.evaluate(s, self.piece_of(s))
        return bool(angle_between(tangent, tangent[:1]).max() < 1e-9)


def _ordered(wire: Wire) -> list:
    """Edges of a wire from start to end, each with True if the wire runs it backwards."""
    found, explorer = [], BRepTools_WireExplorer(wire.wrapped)
    while explorer.More():
        edge = explorer.Current()
        found.append((edge, edge.Orientation() == TopAbs_REVERSED))
        explorer.Next()
    if len(found) != len(wire.edges()):
        raise ValueError("the path must be one connected wire without branches")
    return found


def _is_kink(curve: Curve, u: float) -> bool:
    span = curve.knots[-1] - curve.knots[0]
    before, after = curve(np.array([u - 1e-9 * span, u + 1e-9 * span]), 1)[1]
    return bool(angle_between(before, after) > CORNER)


class Frames:
    """P(s): columns X, Y, Z with Z on the tangent.

    Rotation-minimising by default: the frame never spins about the tangent. Built with the double reflection
    method (Wang et al. 2008) from node to node, plus one more step from the nearest node to s.
    """

    def __init__(self, path: Edge | Wire, track: Track, method: FrameMethod, up: VectorLike | None, guide: Edge | Wire | None):
        if up is not None and guide is not None:
            raise ValueError("give either up or guide, not both")
        self.track = track
        self.up = None if up is None else np.array(tuple(Vector(up).normalized()))
        self.guide = None if guide is None else Track(guide)
        self.frenet = method == FrameMethod.FRENET and up is None and guide is None
        self.minimising = not self.frenet and up is None and guide is None
        if self.minimising:
            self._build_nodes(np.array(tuple(Plane(path.location_at(0)).x_dir)))  # path ^ 0 shows the same axes
        else:
            self._check()

    def _build_nodes(self, start: np.ndarray):
        self._nodes = []  # per piece: s, points, tangents, X axes
        before = self.track.evaluate(np.zeros(1), np.zeros(1, int))[1][0]
        x = unit(start - (start @ before) * before)
        for k, (a, b) in enumerate(zip(self.track.bounds, self.track.bounds[1:])):
            s = np.linspace(a, b, _NODES)
            p, t, _ = self.track.evaluate(s, np.full(len(s), k))
            xs = [smallest_turn(before, t[0]) @ x]
            for i in range(len(s) - 1):
                xs.append(_double_reflection(p[i : i + 1], t[i : i + 1], xs[-1][None], p[i + 1 : i + 2], t[i + 1 : i + 2])[0])
            self._nodes.append((s, p, t, np.array(xs)))
            x, before = xs[-1], t[-1]

    def __call__(self, s: np.ndarray, piece: np.ndarray) -> np.ndarray:
        s = np.asarray(s, float)
        p, t, curvature = self.track.evaluate(s, piece)
        if self.minimising:
            x = np.empty_like(t)
            for k in np.unique(piece):
                mine = piece == k
                node_s, node_p, node_t, node_x = self._nodes[k]
                i = np.clip(np.round((s[mine] - node_s[0]) / (node_s[1] - node_s[0])).astype(int), 0, len(node_s) - 1)
                x[mine] = _double_reflection(node_p[i], node_t[i], node_x[i], p[mine], t[mine])
        elif self.frenet:
            x = curvature
        elif self.up is not None:
            x = np.cross(self.up, t)
        else:
            q, _, _ = self.guide.evaluate(s, self.guide.piece_of(s))
            x = np.cross(q - p, t)
        x = x - (x * t).sum(-1, keepdims=True) * t
        length = np.linalg.norm(x, axis=-1, keepdims=True)
        if (length < 1e-12).any():
            raise ValueError(self._undefined())
        x = x / length
        return np.stack([x, np.cross(t, x), t], axis=-1)

    def _undefined(self) -> str:
        if self.frenet:
            return "the FRENET frame isn't defined where the path is straight: use FrameMethod.CORRECTED"
        return "the path runs parallel to `up`" if self.up is not None else "the guide runs into the path's tangent"

    def _check(self):
        """FRENET flips at an inflection, the others where the reference direction crosses the tangent."""
        flips = "the FRENET frame flips on this path: use FrameMethod.CORRECTED" if self.frenet else self._undefined()
        for k, (a, b) in enumerate(zip(self.track.bounds, self.track.bounds[1:])):
            s = np.linspace(a, b, 1025)
            x = self(s, np.full(len(s), k))[..., 0]
            if (angle_between(x[:-1], x[1:]) > 0.5).any():
                raise ValueError(flips)
        for k, (s, bend, _) in enumerate(self.track.joints()):
            before, after = self(np.array([s, s]), np.array([k, k + 1]))
            if bend < CORNER and np.linalg.norm(before - after) > 1e-4:  # smooth path, but the frame jumps
                raise ValueError(flips)


def _double_reflection(p0, t0, x0, p1, t1) -> np.ndarray:
    """Carry the axis x0 at (p0, t0) to (p1, t1). All (N, 3)."""

    def reflect(v, normal):
        c = (normal * normal).sum(-1, keepdims=True)
        return v - np.where(c > 0, 2 * (normal * v).sum(-1, keepdims=True) / np.where(c > 0, c, 1), 0) * normal

    chord = p1 - p0
    chord = np.where((chord * chord).sum(-1, keepdims=True) > 0, chord, t0)
    return reflect(reflect(x0, chord), t1 - reflect(t0, chord))


def smallest_turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that takes the unit vector a to b."""
    axis, angle = np.cross(a, b), float(angle_between(a, b))
    if np.pi - angle < 1e-6:
        raise ValueError("the path turns back on itself (180 degrees) at a corner, or the gizmo's Z points against it")
    return np.eye(3) if np.linalg.norm(axis) < 1e-15 else about(unit(axis), np.array(angle))
