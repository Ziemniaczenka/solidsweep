"""Areas and volumes that can be trusted.

OCCT has three ways to integrate. Its default, which build123d's .volume and .area use, takes a fixed number of points
per face: 0.6 % off for the loft in the tests. The adaptive one is worse on swept solids: up to 1 % off, and a different
result for every accuracy one asks for. Gauss-Kronrod agrees with fine meshes and with formulas.
"""

from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape


def volume(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumePropertiesGK_s(shape, props, 1e-7, True, True)
    return props.Mass()


def area(face: TopoDS_Shape) -> float:
    """Of a face. There is no Gauss-Kronrod for areas. The adaptive way is fine for simple borders."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, 1e-9)
    return abs(props.Mass())
