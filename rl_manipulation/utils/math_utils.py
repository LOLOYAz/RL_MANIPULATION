"""Math utility functions for quaternion and transform operations."""

import numpy as np
from typing import Tuple


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions (w, x, y, z convention).

    Args:
        q1: First quaternion, shape (..., 4).
        q2: Second quaternion, shape (..., 4).

    Returns:
        Product quaternion, shape (..., 4).
    """
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of a quaternion (w, x, y, z convention).

    Args:
        q: Quaternion, shape (..., 4).

    Returns:
        Conjugate quaternion, shape (..., 4).
    """
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix.

    Args:
        q: Quaternion, shape (4,).

    Returns:
        Rotation matrix, shape (3, 3).
    """
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


def rot_matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z).

    Args:
        R: Rotation matrix, shape (3, 3).

    Returns:
        Quaternion, shape (4,).
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def quat_error(q_current: np.ndarray, q_desired: np.ndarray) -> np.ndarray:
    """Compute orientation error between two quaternions.

    Args:
        q_current: Current orientation quaternion (w, x, y, z).
        q_desired: Desired orientation quaternion (w, x, y, z).

    Returns:
        Error magnitude (scalar).
    """
    q_err = quat_multiply(quat_conjugate(q_current), q_desired)
    # Ensure shortest path
    if q_err[0] < 0:
        q_err = -q_err
    return 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert Euler angles (ZYX convention) to quaternion (w, x, y, z).

    Args:
        roll: Rotation about X axis (rad).
        pitch: Rotation about Y axis (rad).
        yaw: Rotation about Z axis (rad).

    Returns:
        Quaternion, shape (4,).
    """
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def hausdorff_distance(set_a: np.ndarray, set_b: np.ndarray) -> float:
    """Compute directed Hausdorff distance from set_a to set_b.

    Args:
        set_a: Point set, shape (N, D).
        set_b: Point set, shape (M, D).

    Returns:
        Directed Hausdorff distance (max of min distances from a to b).
    """
    if len(set_a) == 0 or len(set_b) == 0:
        return 0.0
    # pairwise distances
    dists = np.linalg.norm(set_a[:, None, :] - set_b[None, :, :], axis=-1)
    # min distance from each point in A to nearest point in B
    min_dists = np.min(dists, axis=1)
    return float(np.max(min_dists))


def sample_sphere_points(
    center: np.ndarray,
    radius: float,
    n_points: int,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Sample uniformly distributed points on a sphere surface.

    Args:
        center: Sphere center, shape (3,).
        radius: Sphere radius.
        n_points: Number of points to sample.
        rng: Random number generator.

    Returns:
        Points on sphere surface, shape (n_points, 3).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Use Marsaglia's method for uniform sphere sampling
    points = []
    while len(points) < n_points:
        u = rng.uniform(-1, 1, size=(n_points * 2, 2))
        s = u[:, 0]**2 + u[:, 1]**2
        mask = s < 1.0
        valid = u[mask]
        s_valid = s[mask]
        for i in range(min(len(valid), n_points - len(points))):
            x = 2 * valid[i, 0] * np.sqrt(1 - s_valid[i])
            y = 2 * valid[i, 1] * np.sqrt(1 - s_valid[i])
            z = 1 - 2 * s_valid[i]
            points.append(center + radius * np.array([x, y, z]))

    return np.array(points[:n_points])
