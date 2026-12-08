"""Signed distance to a resting solid: negative inside. Guaranteed bounds from a mesh, exact values from OCCT.

The mesh only ever decides points that are farther from it than `near` = its deflection plus a margin.
Closer points get the exact test: OCCT's solid classifier and its point-face distance.
"""

import numpy as np
from build123d import Solid
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.ElSLib import ElSLib
from OCP.Extrema import Extrema_GenLocateExtPS
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from scipy import ndimage
from scipy.spatial import cKDTree

from ..geom.sampling import FaceGeometry
from ..geom.topo import unique


class BodyField:
    """Distance bounds and exact distances to one solid.

    Args:
        solid: the body at rest
        deflection: how far the mesh may be off the surface. Default: 1/4000 of the body's diagonal
        rough: a coarser mesh and grid. Faster for up to some 10,000 points. The answers are just as exact
    """

    def __init__(self, solid: Solid, deflection: float | None = None, rough: bool = False):
        self.shape = BRepBuilderAPI_Copy(solid.wrapped, True, False).Shape()  # a copy: meshing writes into the shape
        box = solid.bounding_box()
        self.diagonal = box.diagonal
        deflection = deflection or self.diagonal / (1500 if rough else 4000)
        self._cells = 18 if rough else 36
        BRepMesh_IncrementalMesh(self.shape, deflection, False, 0.3, True)
        self.faces = unique(self.shape, TopAbs_FACE)
        self._geometry = [FaceGeometry(f) for f in self.faces]
        self._planes = [g.surface.Plane() if g.is_plane else None for g in self._geometry]
        self._locate = [None if g.is_plane else Extrema_GenLocateExtPS(g.surface, 1e-10, 1e-10) for g in self._geometry]
        nodes, triangles, owner, measured = self._collect()
        self.vertices = nodes[:, :3]
        self.near = 2 * max(deflection, measured) + 1e-6  # deflection + the same again as margin
        self._classifier = BRepClass3d_SolidClassifier(self.shape)

        corners, self._owner = _subdivide(nodes[triangles], owner, self.diagonal / (40 if rough else 90))
        corners, self._uv = corners[..., :3], corners[..., 3:]
        self._corners, self._triangles = corners, _Triangles(corners)
        centers = corners.mean(axis=1)
        self._reach = np.linalg.norm(corners - centers[:, None], axis=-1).max()  # no triangle goes farther from its center
        self._tree = cKDTree(centers)
        self._build_grid()

    # --- the mesh
    def _collect(self):
        """Nodes (x, y, z, u, v), triangles, face number per triangle, largest distance measured between mesh and surface."""
        vertices, triangles, owner, measured, offset = [], [], [], 0.0, 0
        for number, face in enumerate(self.faces):
            location = TopLoc_Location()
            mesh = BRep_Tool.Triangulation_s(face, location)
            if mesh is None:
                raise ValueError("a face of the body can't be meshed")
            trsf = location.Transformation()
            points = [mesh.Node(i).Transformed(trsf) for i in range(1, mesh.NbNodes() + 1)]
            points = np.array([[p.X(), p.Y(), p.Z()] for p in points])
            index = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)]) - 1
            if face.Orientation() == TopAbs_REVERSED:
                index = index[:, ::-1]  # so that the normals of the triangles point outwards
            uv = np.array([[p.X(), p.Y()] for p in map(mesh.UVNode, range(1, mesh.NbNodes() + 1))])
            some = index[:: max(1, len(index) // 300)]
            if not self._geometry[number].is_plane:
                for middle, start in zip(points[some].mean(axis=1).tolist(), uv[some].mean(axis=1).tolist()):
                    measured = max(measured, self._to_face(gp_Pnt(*middle), number, start, np.inf)[0])
            vertices.append(np.hstack([points, uv]))
            triangles.append(index + offset)
            owner.append(np.full(len(index), number))
            offset += len(points)
        return np.vstack(vertices), np.vstack(triangles), np.concatenate(owner), measured

    def mesh_range(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The distance to the mesh (without sign) lies between these two. They are equal close to the mesh and
        up to 20 % apart farther away, where more precision would only cost time."""
        low, high = np.empty(len(q)), np.full(len(q), np.inf)
        for start in range(0, len(q), 50_000):
            todo, k = np.arange(start, min(start + 50_000, len(q))), 8
            while len(todo):
                k = min(k, len(self._corners))
                center_distance, index = self._query(q[todo], k)
                high[todo] = self._triangles.distance(q[todo], index).min(axis=1)
                others = np.inf if k == len(self._corners) else center_distance[:, -1] - self._reach
                low[todo] = np.minimum(high[todo], others)  # no triangle that wasn't looked at is closer
                todo = todo[low[todo] < 0.8 * high[todo]]
                k *= 4
        return low, high

    def _query(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        center_distance, index = self._tree.query(q, k=k, workers=-1 if len(q) > 2000 else 1)
        return center_distance.reshape(len(q), k), index.reshape(len(q), k)

    def _faces_near(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(point number, triangle number, distance): the nearest triangle of every face that may hold the surface
        point closest to q. Sorted by point, then distance."""
        slack, found = 2 * self.near, []
        todo, k = np.arange(len(q)), 8
        while len(todo):
            k = min(k, len(self._corners))
            center_distance, index = self._query(q[todo], k)
            distance = self._triangles.distance(q[todo], index)
            limit = distance.min(axis=1) + slack
            done = (limit <= center_distance[:, -1] - self._reach) | (k == len(self._corners))
            row, column = np.nonzero((distance <= limit[:, None]) & done[:, None])
            found.append((todo[row], index[row, column], distance[row, column]))
            todo = todo[~done]
            k *= 4
        point, triangle, distance = (np.concatenate(x) for x in zip(*found))
        face = self._owner[triangle]
        order = np.lexsort((distance, face, point))
        first = np.ones(len(order), bool)
        first[1:] = (np.diff(point[order]) != 0) | (np.diff(face[order]) != 0)
        order = order[first]
        order = order[np.lexsort((distance[order], point[order]))]
        return point[order], triangle[order], distance[order]

    def _sign_of_nearest(self, q: np.ndarray) -> np.ndarray:
        """Which side of the nearest triangle: -1 inside, 1 outside, 0.5 if that isn't clear.

        On an edge several triangles are equally near. The one seen most from above knows the side.
        """
        if not len(q):
            return np.zeros(0)
        center_distance, index = self._query(q, min(16, len(self._corners)))
        distance = self._triangles.distance(q, index)
        nearest = distance.min(axis=1)
        height = np.einsum("nki,nki->nk", q[:, None] - self._triangles.a[index], self._triangles.normal[index])
        height = np.where(distance <= nearest[:, None] * (1 + 1e-6) + 1e-9, height, 0)
        height = height[np.arange(len(q)), abs(height).argmax(axis=1)]
        clear = (nearest <= center_distance[:, -1] - self._reach) & (abs(height) > 0.6 * nearest)
        return np.where(clear, np.sign(height), 0.5)

    # --- the grid: distance at nodes, and the sign where it is certain
    def _build_grid(self):
        low, high = self.vertices.min(axis=0), self.vertices.max(axis=0)
        self._step = float((high - low).max() / self._cells)
        self._low = low - 2 * self._step
        count = np.ceil((high - low) / self._step).astype(int) + 5
        axes = [self._low[i] + self._step * np.arange(count[i]) for i in range(3)]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        near, far = (d.reshape(nodes.shape[:3]) for d in self.mesh_range(nodes.reshape(-1, 3)))
        # Two neighbours that are both farther than half a step from the surface lie on the same side of it.
        # So one exact test per connected group of such nodes gives the sign of all of them
        groups, number = ndimage.label(near > self._step / 2 + self.near)
        sign = np.zeros(number + 1)
        for g, at in enumerate(ndimage.maximum_position(near, groups, range(1, number + 1)), 1):
            sign[g] = -1 if self.classify(nodes[at][None])[0] < 0 else 1
        self._count, self._low_distance, self._high_distance, self._sign = count, near, far, sign[groups]
        self._box = low, high

    def _node(self, q: np.ndarray, offset=None):
        """The grid node next to q (offset: one corner of its cell) -> distance from q, range of its distance to the mesh, sign."""
        cell = (q - self._low) / self._step
        index = np.clip(np.round(cell) if offset is None else np.floor(cell) + offset, 0, self._count - 1).astype(int)
        away = np.linalg.norm(q - (self._low + index * self._step), axis=1)
        at = tuple(index.T)
        return away, self._low_distance[at], self._high_distance[at], self._sign[at]

    def bounds(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast and rough: the signed distance lies between these two. Often enough to decide."""
        away, near, far, sign = self._node(q)
        slack = away + self.near
        low = np.where(sign > 0, near - slack, -far - slack)
        high = np.where(sign < 0, -near + slack, far + slack)
        outside = np.linalg.norm(np.maximum(0, np.maximum(self._box[0] - q, q - self._box[1])), axis=1)
        return np.where(outside > self.near, np.maximum(low, outside - self.near), low), high

    def mesh_bounds(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Better bounds, from the mesh. Points closer to it than `near` get a range that contains 0: not decided."""
        low, high = self.mesh_range(q)
        sign = np.where(low > self.near, np.nan, 0)
        for corner in np.ndindex(2, 2, 2):  # q is on the same side as a node if the surface can't pass between them
            todo = np.flatnonzero(np.isnan(sign))
            if not len(todo):
                break
            away, node_distance, _, node_sign = self._node(q[todo], corner)
            safe = (node_sign != 0) & (low[todo] + node_distance > away + 2 * self.near)
            sign[todo[safe]] = node_sign[safe]
        todo = np.flatnonzero(np.isnan(sign))
        sign[todo] = self._sign_of_nearest(q[todo])
        todo = np.flatnonzero(sign == 0.5)
        sign[todo] = np.where(self.exact(q[todo]) < 0, -1, 1)
        low, high = low - self.near, high + self.near
        return np.where(sign > 0, low, -high), np.where(sign < 0, -low, high)

    # --- exact
    def classify(self, q: np.ndarray) -> np.ndarray:
        """-1 inside, 0 on the surface, 1 outside. OCCT's exact test."""
        result = np.ones(len(q))
        for i, p in enumerate(q):
            self._classifier.Perform(gp_Pnt(*map(float, p)), 1e-7)
            state = self._classifier.State()
            result[i] = -1 if state == TopAbs_IN else 0 if state == TopAbs_ON else 1
        return result

    def inside(self, q: np.ndarray) -> np.ndarray:
        """True for points in the solid. Close to the surface the normal of the closest surface point decides: OCCT's
        classifier is wrong there now and then."""
        low, high = self.bounds(q)
        todo = np.flatnonzero((low <= 0) & (high >= 0))
        low[todo], high[todo] = self.mesh_bounds(q[todo])
        result = high < 0
        todo = np.flatnonzero((low <= 0) & (high >= 0))
        result[todo] = self.exact(q[todo]) < 0
        return result

    def exact(self, q: np.ndarray) -> np.ndarray:
        """Signed distance from OCCT, to every face the mesh can't rule out.

        Usually the closest surface point lies inside a face. Then a local search from the mesh finds it, and the
        normal there gives the sign. Near edges OCCT's full search takes over, and _sign_at_edge().
        """
        q = np.asarray(q, float)
        if not len(q):
            return np.zeros(0)
        point, triangle, mesh_distance = self._faces_near(q)
        face = self._owner[triangle]
        start = _barycentric(q[point], self._corners[triangle], self._uv[triangle])
        best, feet = np.full(len(q), np.inf), {}
        for k, (i, f, uv, d) in enumerate(zip(point.tolist(), face.tolist(), start.tolist(), mesh_distance.tolist())):
            if d - self.near >= best[i]:
                continue
            distance, uv = self._to_face(gp_Pnt(*q[i].tolist()), f, uv, d + self.near)
            if distance < best[i]:
                best[i], feet[i] = distance, (f, uv, k)
        sign, by_face = np.empty(len(q)), {}
        for i, (f, uv, _) in feet.items():
            by_face.setdefault(None if uv is None else f, []).append(i)
        again = []
        for f, mine in by_face.items():
            if f is None:
                for i in mine:
                    sign[i] = self._sign_at_edge(q[i], face[point == i], start[point == i])
                continue
            points, normals = self._geometry[f].evaluate(np.array([feet[i][1] for i in mine]))
            gap = q[mine] - points
            height = (gap * normals).sum(axis=1)
            sign[mine] = np.sign(height)
            # at a pole the search can stop too early. The way to the closest point is always along the normal
            off = np.linalg.norm(gap - height[:, None] * normals, axis=1) > 1e-7
            again += np.array(mine)[off].tolist()
        for i in again:
            best[i] = min(self._full_search(gp_Pnt(*q[i].tolist()), f) for f in face[point == i].tolist())
            sign[i] = self._sign_at_edge(q[i], face[point == i], start[point == i])
        return best * sign

    def _sign_at_edge(self, q: np.ndarray, faces: np.ndarray, starts: np.ndarray) -> float:
        """Side of a point whose closest surface point is on an edge: of the faces that meet there, the one that is seen
        most from above knows. OCCT's classifier is wrong now and then, so it is only asked if that isn't clear."""
        vertex, found = BRepBuilderAPI_MakeVertex(gp_Pnt(*q.tolist())).Vertex(), []
        for f, uv in zip(faces.tolist(), starts.tolist()):
            search = BRepExtrema_DistShapeShape(vertex, self.faces[f])
            at = search.PointOnShape2(1)
            if self._geometry[f].is_plane:
                uv = ElSLib.Parameters_s(self._planes[f], at)
            else:
                self._locate[f].Perform(at, *uv, False)
                if not self._locate[f].IsDone() or self._locate[f].SquareDistance() > 1e-12:
                    continue
                uv = self._locate[f].Point().Parameter()[-2:]
            normal = self._geometry[f].evaluate(np.array([uv]))[1][0]
            found.append((search.Value(), float((q - [at.X(), at.Y(), at.Z()]) @ normal)))
        closest = min((d for d, _ in found), default=0.0)
        height = max((h for d, h in found if d < closest + 1e-7), key=abs, default=0.0)
        return float(np.sign(height)) if abs(height) > 0.5 * closest > 0 else self.classify(q[None])[0]

    def line_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Smallest signed distance between the solid and the points of the line from a to b.

        OCCT's distance between an edge and a solid finds about the right place, but where the line runs along a surface
        the result can be some 1e-4 too large. So the search goes on from there, near and far.
        """
        line = BRepBuilderAPI_MakeEdge(gp_Pnt(*a.tolist()), gp_Pnt(*b.tolist())).Edge()
        at = BRepExtrema_DistShapeShape(line, self.shape).PointOnShape1(1)
        length = float(np.linalg.norm(b - a))
        t = np.linalg.norm(np.array([at.X(), at.Y(), at.Z()]) - a) / length
        distance = lambda i, x: self.exact(a + x[:, None] * (b - a))
        reach = np.array([0.3, 0.03, 0.003, 1e-4]) * self.diagonal / length
        low, high = np.clip(t - reach, 0, 1), np.clip(t + reach, 0, 1)
        return float(min(distance(None, np.array([t])).min(), minimum(distance, low, high, np.full(4, 1e-6 / length)).min()))

    def path_distance(self, path, at, length: float) -> float:
        """Smallest signed distance between the solid and the points at(x), x from 0 to 1, which run along the edge
        `path` with its parameter growing evenly. As line_distance(), for any path (mm long)."""
        found = BRepExtrema_DistShapeShape(path, self.shape).PointOnShape1(1)
        x = np.linspace(0.0, 1.0, 2001)
        t = float(x[np.linalg.norm(at(x) - [found.X(), found.Y(), found.Z()], axis=1).argmin()])
        distance = lambda i, x: self.exact(at(x))
        reach = np.array([0.3, 0.03, 0.003, 1e-4]) * self.diagonal / length
        low, high = np.clip(t - reach, 0, 1), np.clip(t + reach, 0, 1)
        return float(min(distance(None, np.array([t])).min(), minimum(distance, low, high, np.full(4, 1e-6 / length)).min()))

    def _to_face(self, p: gp_Pnt, face: int, uv: list[float], limit: float) -> tuple[float, tuple[float, float] | None]:
        """Distance to a face, and (u, v) of the closest point if it lies inside the face, not on its border.

        uv: where to start looking. limit: the distance can't be larger than this.
        """
        geometry = self._geometry[face]
        if geometry.is_plane:
            plane = self._planes[face]
            distance, at = plane.Distance(p), ElSLib.Parameters_s(plane, p)
        else:
            search = self._locate[face]
            search.Perform(p, *uv, False)
            if not search.IsDone():
                return self._full_search(p, face), None
            distance, at = search.SquareDistance() ** 0.5, search.Point().Parameter()[-2:]
        if distance <= limit and geometry.state([at])[0] == TopAbs_IN:
            return distance, at
        return self._full_search(p, face), None

    def _full_search(self, p: gp_Pnt, face: int) -> float:
        return BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), self.faces[face]).Value()


def _subdivide(corners: np.ndarray, owner: np.ndarray, longest: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut triangles until no edge is longer than `longest`. The shape stays the same. Corners are (x, y, z, u, v)."""
    done, done_owner = [], []
    while len(corners):
        edges = np.linalg.norm((np.roll(corners, -1, axis=1) - corners)[..., :3], axis=-1)
        big = edges.max(axis=1) > longest
        done.append(corners[~big])
        done_owner.append(owner[~big])
        corners, owner, edges = corners[big], owner[big], edges[big]
        rows, first = np.arange(len(corners)), edges.argmax(axis=1)
        sliver = edges.min(axis=1) <= longest / 2

        a, b, c = (corners[rows, (first + i) % 3][~sliver] for i in range(3))  # fat: halve the longest edge a-b
        middle = (a + b) / 2
        pieces, owners = [np.stack([a, middle, c], axis=1), np.stack([middle, b, c], axis=1)], [owner[~sliver]] * 2

        tip = (edges.argmin(axis=1) + 2) % 3  # sliver: strips across the two long edges that meet at the tip
        tip, u, v = (corners[rows, (tip + i) % 3][sliver] for i in range(3))
        count = np.ceil(1.5 * edges.max(axis=1)[sliver] / longest).astype(int)
        for n in np.unique(count):
            mine = count == n
            t, du, dv = tip[mine], (u - tip)[mine] / n, (v - tip)[mine] / n
            for k in range(n):
                a, b, c, d = t + k * du, t + (k + 1) * du, t + (k + 1) * dv, t + k * dv
                pieces.append(np.stack([a, b, c], axis=1))
                owners.append(owner[sliver][mine])
                if k:
                    pieces.append(np.stack([a, c, d], axis=1))
                    owners.append(owner[sliver][mine])
        corners, owner = np.concatenate(pieces), np.concatenate(owners)
    return np.concatenate(done), np.concatenate(done_owner)


class _Triangles:
    """Distances to many triangles. What depends only on the triangles is computed once."""

    def __init__(self, corners: np.ndarray):
        self.a, self.b, self.c = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        dot = lambda x, y: (x * y).sum(axis=1)
        self.bb, self.bc, self.cc = dot(self.b, self.b), dot(self.b, self.c), dot(self.c, self.c)
        size = self.bb * self.cc - self.bc**2
        normal = np.cross(self.b, self.c)
        self.normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        self.inverse = np.where(size > 1e-14 * self.bb * self.cc, 1 / np.maximum(size, 1e-300), 0)

    def distance(self, q: np.ndarray, index: np.ndarray) -> np.ndarray:
        """From points (N, 3) to K triangles each, given by number (N, K) -> (N, K)."""
        p = q[:, None] - self.a[index]
        pp = np.einsum("nki,nki->nk", p, p)
        pb, pc = np.einsum("nki,nki->nk", p, self.b[index]), np.einsum("nki,nki->nk", p, self.c[index])
        bb, bc, cc, inverse = self.bb[index], self.bc[index], self.cc[index], self.inverse[index]

        def to_segment(start, along, length):  # squared distances, from the products above
            t = np.clip(along / np.maximum(length, 1e-300), 0, 1)
            return start - 2 * t * along + t * t * length

        edges = np.minimum(to_segment(pp, pb, bb), to_segment(pp, pc, cc))
        edges = np.minimum(edges, to_segment(pp - 2 * pb + bb, pc - pb - bc + bb, bb + cc - 2 * bc))
        u, v = (cc * pb - bc * pc) * inverse, (bb * pc - bc * pb) * inverse
        above = (inverse > 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
        return np.sqrt(np.maximum(np.where(above, pp - u * pb - v * pc, edges), 0))


def _barycentric(q: np.ndarray, corners: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values given at the corners of triangles (N, 3, 2), interpolated at about the point closest to q."""
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    dot = lambda x, y: (x * y).sum(axis=1)
    g11, g12, g22, r1, r2 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(q - a, ab), dot(q - a, ac)
    det = g11 * g22 - g12**2
    det = np.where(det > 0, det, 1)
    weights = np.stack([(g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det], axis=1)
    weights = np.clip(np.hstack([1 - weights.sum(axis=1, keepdims=True), weights]), 0, 1)
    return np.einsum("nk,nkd->nd", weights / weights.sum(axis=1, keepdims=True), values)


def minimum(f, a: np.ndarray, b: np.ndarray, tolerance: np.ndarray, rounds: int = 40) -> np.ndarray:
    """Brent's bounded minimisation for many functions at once. f(i, x): values of the functions number i at x."""
    golden = (3 - np.sqrt(5)) / 2
    everyone = np.arange(len(a))
    x = a + golden * (b - a)
    w, v = x.copy(), x.copy()
    fx = f(everyone, x)
    fw, fv = fx.copy(), fx.copy()
    d, e = np.zeros_like(a), np.zeros_like(a)
    for _ in range(rounds):
        middle = (a + b) / 2
        i = np.flatnonzero(abs(x - middle) > 2 * tolerance - (b - a) / 2)
        if not len(i):
            break
        r, q = (x - w)[i] * (fx - fv)[i], (x - v)[i] * (fx - fw)[i]
        p = (x - v)[i] * q - (x - w)[i] * r
        q = 2 * (q - r)
        p = np.where(q > 0, -p, p)
        q = abs(q)
        parabola = (abs(p) < abs(q * e[i] / 2)) & (p > q * (a - x)[i]) & (p < q * (b - x)[i])
        rest = np.where(x[i] >= middle[i], (a - x)[i], (b - x)[i])
        e[i] = np.where(parabola, d[i], rest)
        d[i] = np.where(parabola, p / np.where(q > 0, q, 1), golden * rest)
        u = x[i] + np.where(abs(d[i]) >= tolerance[i], d[i], np.where(d[i] >= 0, tolerance[i], -tolerance[i]))
        u = np.clip(u, a[i], b[i])
        fu = f(i, u)
        better = fu <= fx[i]
        a[i] = np.where(better, np.where(u >= x[i], x[i], a[i]), np.where(u < x[i], u, a[i]))
        b[i] = np.where(better, np.where(u >= x[i], b[i], x[i]), np.where(u < x[i], b[i], u))
        second = ~better & ((fu <= fw[i]) | (w[i] == x[i]))
        third = ~better & ~second & ((fu <= fv[i]) | (v[i] == x[i]) | (v[i] == w[i]))
        v[i], fv[i] = np.where(better | second, w[i], np.where(third, u, v[i])), np.where(better | second, fw[i], np.where(third, fu, fv[i]))
        w[i], fw[i] = np.where(better, x[i], np.where(second, u, w[i])), np.where(better, fx[i], np.where(second, fu, fw[i]))
        x[i], fx[i] = np.where(better, u, x[i]), np.where(better, fu, fx[i])
    return fx
