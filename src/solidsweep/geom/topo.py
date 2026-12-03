"""Small helpers for walking and building OCCT topology."""

from collections import defaultdict
from collections.abc import Iterable, Iterator

from OCP.BRep import BRep_Builder
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape, TopoDS_Shell

_CAST = {
    TopAbs_VERTEX: TopoDS.Vertex, TopAbs_EDGE: TopoDS.Edge, TopAbs_WIRE: TopoDS.Wire,
    TopAbs_FACE: TopoDS.Face, TopAbs_SHELL: TopoDS.Shell, TopAbs_SOLID: TopoDS.Solid,
}  # fmt: skip


def explore(shape: TopoDS_Shape, kind) -> Iterator[TopoDS_Shape]:
    """All sub-shapes of one kind, with their orientation. A shared sub-shape comes once per use."""
    explorer, cast = TopExp_Explorer(shape, kind), _CAST[kind]
    while explorer.More():
        yield cast(explorer.Current())
        explorer.Next()


class ShapeMap:
    """Numbers shapes: the same shape (IsSame: orientation doesn't matter) always gets the same number."""

    def __init__(self, shapes: Iterable[TopoDS_Shape] = ()):
        self.shapes: list[TopoDS_Shape] = []
        self._buckets: dict[int, list[int]] = defaultdict(list)
        for s in shapes:
            self.add(s)

    def find(self, shape) -> int | None:
        return next((i for i in self._buckets.get(hash(shape), ()) if self.shapes[i].IsSame(shape)), None)

    def add(self, shape) -> int:
        i = self.find(shape)
        if i is None:
            i = len(self.shapes)
            self.shapes.append(shape)
            self._buckets[hash(shape)].append(i)
        return i

    def __contains__(self, shape) -> bool:
        return self.find(shape) is not None

    def __len__(self) -> int:
        return len(self.shapes)


def unique(shape: TopoDS_Shape, kind) -> list[TopoDS_Shape]:
    """All sub-shapes of one kind, each once."""
    return ShapeMap(explore(shape, kind)).shapes


def compound(shapes: Iterable[TopoDS_Shape]) -> TopoDS_Compound:
    builder, result = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(result)
    for s in shapes:
        builder.Add(result, s)
    return result


def shell(faces: Iterable[TopoDS_Shape]) -> TopoDS_Shell:
    """Faces that already share their edges -> one shell."""
    builder, result = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(result)
    for f in faces:
        builder.Add(result, f)
    return result
