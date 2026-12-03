"""Areas and volumes by adaptive integration.

OCCT's default, which build123d's .volume and .area use, integrates each face with a fixed number of points. On
freeform faces that can be off: by 0.6 % for the loft in the tests.
"""

from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape


def volume(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, True, False)
    return props.Mass()


def area(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props, 1e-9)
    return abs(props.Mass())
