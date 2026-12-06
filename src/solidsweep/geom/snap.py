"""Exact directions instead of almost exact ones.

(1e-12, 20, 0) is what rounding makes of (0, 20, 0). Along a direction that is parallel to a face or an axis of the body up
to a hair, silhouettes run beside edges and through poles, and walls nearly lie on each other. All of that is gone if the
move is exactly parallel. So it is, as long as that moves no point by more than the tolerance.
"""

from collections.abc import Iterable

import numpy as np

SAME = 1e-9  # sine of an angle: the axes of a body are parallel up to this
ROUNDING = 1e-15
MOST = 40  # normals that are combined with each other


def unique_directions(directions: Iterable[np.ndarray]) -> np.ndarray:
    """(N, 3). Opposite ones are the same."""
    found: list[np.ndarray] = []
    for d in directions:
        if not any(np.linalg.norm(np.cross(d, other)) < 1e-9 for other in found):
            found.append(d)
    return np.array(found).reshape(-1, 3)


def almost_parallel(direction: np.ndarray, special: np.ndarray, below: float = 2e-4) -> float:
    """The largest angle by which a unit vector is off being along or across one of the special directions, if it is less than
    `below` (radians) and more than rounding. 0 if there is none."""
    if not len(special):
        return 0.0
    off = np.minimum(abs(special @ direction), np.linalg.norm(np.cross(special, direction), axis=1))
    return float(off[(off > SAME) & (off < below)].max(initial=0.0))


def snap(vector: np.ndarray, special: np.ndarray, limit: float) -> np.ndarray:
    """The vector, turned so that it is exactly along or across as many of the special directions as possible.

    Its tip moves by at most `limit`.
    special: (N, 3) unit vectors, axes of the body and normals of its faces
    """
    options, along = [vector], special @ vector
    options += [a * s for a, s in zip(along, special)]
    near = np.flatnonzero(abs(along) <= limit)
    near = near[np.argsort(abs(along[near]), kind="stable")][:MOST]
    for i, k in enumerate(near):  # across one, or across two
        options.append(vector - along[k] * special[k])
        lines = np.cross(special[k], special[near[i + 1 :]])
        length = np.linalg.norm(lines, axis=1)
        lines = lines[length > 1e-3] / length[length > 1e-3, None]
        options += list((lines @ vector)[:, None] * lines)
    options = np.array(options)
    moved = np.linalg.norm(options - vector, axis=1)
    options, moved = options[moved <= limit], moved[moved <= limit]
    directions = options / np.linalg.norm(options, axis=1, keepdims=True)
    cosine = abs(directions @ special.T)
    sine = np.linalg.norm(np.cross(directions[:, None], special[None]), axis=2)
    off = np.minimum(cosine, sine)
    exact = (off < SAME).sum(axis=1)
    rest = np.where(off < SAME, off, 0).sum(axis=1)  # even 1e-12 makes silhouettes run beside edges
    return options[np.lexsort((moved, np.maximum(rest, ROUNDING), -exact))[0]]
