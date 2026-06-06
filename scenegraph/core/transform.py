"""
Coordinate transformations for SceneSmith pose data.

Converts AngleAxis rotations to 3×3 rotation matrices (Rodrigues formula),
then transforms object-local poses to world coordinates via room frames.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..parsers.dmd_parser import AngleAxisRotation, RoomFrame


# ── AngleAxis → rotation matrix ───────────────────────────────────────────────

def angle_axis_to_matrix(rotation: Optional[AngleAxisRotation]) -> np.ndarray:
    """
    Convert an AngleAxis rotation to a 3×3 rotation matrix using Rodrigues' formula.

    Returns the identity matrix for None or zero angle.
    """
    if rotation is None or abs(rotation.angle_deg) < 1e-9:
        return np.eye(3)

    angle_rad = math.radians(rotation.angle_deg)
    axis = np.array(rotation.axis, dtype=float)

    # Normalise axis (guard against zero-length)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    axis = axis / norm

    # Rodrigues: R = I cos(θ) + sin(θ) [k]× + (1-cos(θ)) k⊗k
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    kx, ky, kz = axis

    R = np.array([
        [t * kx * kx + c,      t * kx * ky - s * kz, t * kx * kz + s * ky],
        [t * kx * ky + s * kz, t * ky * ky + c,       t * ky * kz - s * kx],
        [t * kx * kz - s * ky, t * ky * kz + s * kx,  t * kz * kz + c     ],
    ], dtype=float)

    return R


# ── Room-frame world positions ─────────────────────────────────────────────────

def build_room_world_origins(
    room_frames: list[RoomFrame],
    house_frame_translation: list[float],
) -> dict[str, np.ndarray]:
    """
    Resolve every room frame to its absolute world-coordinate origin.

    SceneSmith uses a two-level hierarchy:
      world → house_frame → room_*_frame

    This function supports arbitrary depth via iterative resolution
    (though in practice the depth is always 2).

    Returns:
        {frame_name: world_origin_array}  (includes "house_frame" and "world")
    """
    origins: dict[str, np.ndarray] = {
        "world": np.zeros(3),
        "house_frame": np.array(house_frame_translation, dtype=float),
    }

    # Iteratively resolve until all frames are resolved
    unresolved = list(room_frames)
    max_iterations = len(room_frames) + 1
    for _ in range(max_iterations):
        still_unresolved = []
        for rf in unresolved:
            if rf.base_frame in origins:
                origins[rf.name] = origins[rf.base_frame] + np.array(rf.translation, dtype=float)
            else:
                still_unresolved.append(rf)
        unresolved = still_unresolved
        if not unresolved:
            break

    # Warn about any unresolved frames (shouldn't happen in well-formed scenes)
    for rf in unresolved:
        origins[rf.name] = np.array(rf.translation, dtype=float)

    return origins


# ── Object local → world ───────────────────────────────────────────────────────

def local_to_world(
    local_translation: list[float],
    rotation: Optional[AngleAxisRotation],
    room_world_origin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transform a local pose (in a room frame) to world coordinates.

    Note: The rotation in the DMD file is the object's own orientation,
    NOT a rotation of the room frame itself.  So the world position is:
        world_pos = room_origin + local_translation
    The rotation matrix is the object's orientation in the room frame
    (same as in world frame since room frames only have translational offsets).

    Returns:
        (world_xyz: ndarray shape (3,), rotation_matrix: ndarray shape (3,3))
    """
    local_t = np.array(local_translation, dtype=float)
    R = angle_axis_to_matrix(rotation)

    world_xyz = room_world_origin + local_t
    return world_xyz, R


def rotation_matrix_to_list(R: np.ndarray) -> list[list[float]]:
    """Convert 3×3 numpy rotation matrix to nested Python list (for JSON serialisation)."""
    return R.tolist()


def rotation_matrix_to_yaw_deg(R) -> float:
    """
    Extract the yaw angle (rotation around the world Z-axis) from a 3×3 rotation matrix.

    Yaw is defined as atan2(R[1][0], R[0][0]), i.e. the in-plane heading of the
    object's local X-axis projected onto the world XY plane.

    Accepts either a numpy ndarray or a nested list (as stored in ObjectNode).
    Returns degrees in [-180, 180].
    """
    return round(math.degrees(math.atan2(float(R[1][0]), float(R[0][0]))), 2)


# ── Floor AABB ────────────────────────────────────────────────────────────────

def compute_floor_aabb(
    room_world_origin: np.ndarray,
    room_size: list[float],
) -> dict[str, float]:
    """
    Compute the axis-aligned bounding box of a room's floor in world coordinates.

    SceneSmith rooms have their frame at the centroid of the floor, so the
    floor spans ±(size/2) around the origin in X and Y.

    Args:
        room_world_origin: [x, y, z] of room frame origin
        room_size:          [width, depth, height]
    """
    ox, oy = float(room_world_origin[0]), float(room_world_origin[1])
    half_w = room_size[0] / 2.0
    half_d = room_size[1] / 2.0
    return {
        "xmin": ox - half_w,
        "xmax": ox + half_w,
        "ymin": oy - half_d,
        "ymax": oy + half_d,
    }
