"""Coordinate frames.

Habitat world: Y up. Habitat camera: OpenGL (x right, y up, looking down -z).
ATLAS world:   Z up (its planners use x, y as the ground plane). ATLAS camera: OpenCV (x right, y down, +z forward).
"""
import numpy as np

# Habitat world (y-up) -> ATLAS world (z-up): x -> x, -z -> y, y -> z.
HAB_TO_ATLAS = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [0.0, 1.0, 0.0]])
GL_TO_CV = np.diag([1.0, -1.0, -1.0])


def quat_xyzw_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def habitat_sensor_to_cam2world(position, quat_xyzw):
    """Habitat sensor pose -> 4x4 OpenCV camera-to-world in the ATLAS (z-up) world."""
    c2w = np.eye(4)
    c2w[:3, :3] = HAB_TO_ATLAS @ quat_xyzw_to_matrix(quat_xyzw) @ GL_TO_CV
    c2w[:3, 3] = HAB_TO_ATLAS @ np.asarray(position, dtype=float)
    return c2w


def atlas_to_habitat(p):
    """ATLAS world point (x, y, z) -> Habitat world point."""
    return HAB_TO_ATLAS.T @ np.asarray(p, dtype=float)


def habitat_to_atlas(p):
    return HAB_TO_ATLAS @ np.asarray(p, dtype=float)
