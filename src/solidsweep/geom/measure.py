"""Areas and volumes that can be trusted.

OCCT has three ways to integrate. Its default, which build123d's .volume and .area use, takes a fixed number of points
per face: 0.6 % off for the loft in the tests. The adaptive one is worse on swept solids: up to 1 % off, and a different
result for every accuracy one asks for. Gauss-Kronrod agrees with fine meshes and with formulas. Only for results
with folds it's up to 0.003 % off, or doesn't end: compare meshes there.
"""

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape


def volume(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumePropertiesGK_s(shape, props, 1e-7, True, True)
    return props.Mass()


def rough_volume(shape: TopoDS_Shape) -> tuple[float, float]:
    """(volume, diagonal of the box around it), in OCCT's default way. The volume is off by up to 0.5 % of diagonal * surface."""
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    low, high = box.CornerMin(), box.CornerMax()
    props = GProp_GProps(gp_Pnt((low.X() + high.X()) / 2, (low.Y() + high.Y()) / 2, (low.Z() + high.Z()) / 2))
    BRepGProp.VolumeProperties_s(shape, props, True, False, False)
    return props.Mass(), low.Distance(high)


def area(face: TopoDS_Shape) -> float:
    """Of a face. There is no Gauss-Kronrod for areas. The adaptive way is fine for simple borders, but it can take seconds."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, 1e-9)
    return abs(props.Mass())


def rough_area(shape: TopoDS_Shape) -> float:
    """Up to 0.5 % off, and fast."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return abs(props.Mass())
