"""Rotation matrices, vectorised. All shapes are (..., 3) and (..., 3, 3)."""

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def skew(w: np.ndarray) -> np.ndarray:
    """The matrix [w]x with [w]x p = w x p."""
    w = np.asarray(w, float)
    m = np.zeros(w.shape[:-1] + (3, 3))
    m[..., 0, 1], m[..., 0, 2], m[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    m[..., 1, 0], m[..., 2, 0], m[..., 2, 1] = w[..., 2], -w[..., 1], w[..., 0]
    return m


def about(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation about a unit axis (radians), Rodrigues' formula."""
    angle = np.asarray(angle, float)[..., None, None]
    k = skew(np.broadcast_to(axis, angle.shape[:-2] + (3,)))
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def orthonormal(m: np.ndarray) -> np.ndarray:
    """The rotation matrix nearest to m."""
    u, _, vt = np.linalg.svd(m)
    flip = np.ones(m.shape[:-1])
    flip[..., 2] = np.sign(np.linalg.det(u @ vt))
    return (u * flip[..., None, :]) @ vt


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between vectors (radians), also accurate when it is tiny."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))


def rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle of the rotation that takes a to b (radians)."""
    sine = np.linalg.norm(a - b, axis=(-2, -1)) / (2 * np.sqrt(2))
    return 2 * np.arcsin(np.clip(sine, 0, 1))


def axis_angle(m: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis and angle (0..pi) of one rotation matrix."""
    w = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / 2
    sine, cosine = np.linalg.norm(w), (np.trace(m) - 1) / 2
    angle = float(np.arctan2(sine, cosine))
    if sine > 1e-9:
        return w / sine, angle
    if cosine > 0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    column = np.argmax(np.diag(m))  # half a turn: m = 2 a a^T - 1
    return unit((m + np.eye(3))[:, column]), np.pi
