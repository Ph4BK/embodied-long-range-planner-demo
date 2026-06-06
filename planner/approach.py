"""
Compute a reachable approach position for a target object.

Given a target object ID, the module finds the best (x, y) position for
the robot to navigate to in order to interact with the target:

  1. If the target rests ON a support object (scene-graph 'on' edge),
     sample candidates around the *support's* perimeter — the support
     surface (e.g. a table) blocks direct access to the target.
  2. Otherwise sample candidates around the *target's* own perimeter.
  3. Candidates are points spaced APPROACH_STEP apart along each of the
     four faces of the (possibly rotated) object, placed at exactly
     robot_radius from the face — consistent with the C-space grid.
  4. Keep only candidates that lie in free cells of the occupancy grid.
  5. Sort survivors by distance to the target's world position (closest
     first, so the robot ends up as close to the target as possible).
  6. Try plan_path() for each survivor in order; return the first
     (approach_xy, commands) pair for which a path exists.

Object IDs are plain strings matching the "id" field in scene_graph.json,
e.g. "bedroom_coffee_mug_0" or "hallway_catchall_tray_0".
"""
from __future__ import annotations

import math
from typing import Optional

from .grid     import build_grid
from .planner  import plan_path, PlannerError
from .commands import MoveCommand

APPROACH_STEP = 0.2   # sampling interval along each face (metres)


class ApproachError(Exception):
    """Raised when no reachable approach point can be found."""


# ── Public API ─────────────────────────────────────────────────────────────────

def get_approach_point(
    target_id:      str,
    scene_graph:    dict,
    robot_start:    tuple[float, float],
    robot_diameter: float,
    resolution:     float = 0.05,
) -> tuple[tuple[float, float], list[MoveCommand]]:
    """
    Find the closest reachable approach position for target_id.

    Args:
        target_id:      Object ID string (e.g. "bedroom_coffee_mug_0").
        scene_graph:    Parsed scene_graph.json dict (from load_scene()).
        robot_start:    (x, y) current robot position in metres.
        robot_diameter: Robot outer diameter in metres.
        resolution:     Grid cell size in metres (default 0.05).

    Returns:
        (approach_xy, commands) where approach_xy is the (x, y) world
        coordinate the robot should stop at, and commands is the ordered
        list of MoveCommand objects to get there from robot_start.

    Raises:
        ApproachError: target_id not found, object has no geometry data,
                       robot start is invalid, or no candidate is reachable.
    """
    robot_radius = robot_diameter / 2.0
    obj_map = {o["id"]: o for o in scene_graph["objects"]}

    # ── Look up target ────────────────────────────────────────────────────────
    target = obj_map.get(target_id)
    if target is None:
        raise ApproachError(f"Object '{target_id}' not found in scene graph.")

    target_xy = (target["world_center_m"][0], target["world_center_m"][1])

    # ── Choose the anchor object whose perimeter we sample ────────────────────
    # If the target sits on a support, approach the support instead —
    # the support surface blocks direct access from the floor.
    support = _find_support(target_id, scene_graph, obj_map)
    anchor  = support if support is not None else target

    if anchor.get("bbox_extent_m") is None:
        raise ApproachError(
            f"Object '{anchor['id']}' has no bbox_extent_m; "
            "cannot compute approach candidates."
        )

    # ── Build occupancy grid once (reused for filtering and planning) ─────────
    occ = build_grid(scene_graph, robot_radius=robot_radius, resolution=resolution)

    # ── Validate robot start ──────────────────────────────────────────────────
    start_cell = occ.world_to_cell(*robot_start)
    if not occ.in_bounds(*start_cell) or occ.is_obstacle(*start_cell):
        raise ApproachError(
            f"Robot start position {robot_start} is not a free cell."
        )

    # ── Generate candidates and filter to free cells ──────────────────────────
    # resolution is added as a one-cell discretisation correction: the
    # theoretical face distance places the candidate exactly on the inflated
    # obstacle boundary, where floor() rounding can push the grid cell centre
    # inside the obstacle.  Adding one cell width guarantees the cell centre
    # always lands in the free zone.
    candidates = _perimeter_candidates(anchor, robot_radius, resolution)
    valid = [
        p for p in candidates
        if occ.in_bounds(*occ.world_to_cell(*p))
        and not occ.is_obstacle(*occ.world_to_cell(*p))
    ]

    if not valid:
        raise ApproachError(
            f"No obstacle-free approach point found around '{anchor['id']}'."
        )

    # Sort by distance to target: closest first
    valid.sort(key=lambda p: math.hypot(p[0] - target_xy[0], p[1] - target_xy[1]))

    # ── Retry loop: try each candidate until one is path-reachable ────────────
    for approach_xy in valid:
        try:
            commands = plan_path(
                scene_graph    = scene_graph,
                start_xy       = robot_start,
                goal_xy        = approach_xy,
                robot_diameter = robot_diameter,
                resolution     = resolution,
            )
            return approach_xy, commands
        except PlannerError:
            continue  # not reachable from start — try next candidate

    raise ApproachError(
        f"No reachable approach point found for '{target_id}' "
        f"from {robot_start}.  Tried {len(valid)} candidate(s)."
    )


# ── Internal helpers ───────────────────────────────────────────────────────────

def _find_support(
    target_id:  str,
    scene_graph: dict,
    obj_map:    dict,
) -> Optional[dict]:
    """Return the support object if target has an outgoing 'on' edge, else None."""
    for edge in scene_graph["edges"]:
        if edge["relation"] == "on" and edge["src"] == target_id:
            return obj_map.get(edge["dst"])
    return None


def _perimeter_candidates(
    obj:          dict,
    robot_radius: float,
    resolution:   float = 0.05,
) -> list[tuple[float, float]]:
    """
    Sample approach points around the perimeter of obj.

    Each candidate is placed at distance (robot_radius + resolution) from an
    object face.  The extra one-cell offset is a discretisation correction:
    placing a candidate at the exact theoretical boundary (robot_radius from
    the face) can land the corresponding grid-cell centre inside the inflated
    obstacle due to floor() rounding.  Adding one cell width guarantees the
    cell centre always lies in the free zone.
    Points are spaced APPROACH_STEP apart along each face.
    Returns candidates in world coordinates.
    """
    bbox  = obj["bbox_extent_m"]
    hx    = bbox[0] / 2.0          # object half-extent along local X
    hy    = bbox[1] / 2.0          # object half-extent along local Y
    cx, cy = obj["world_center_m"][0], obj["world_center_m"][1]
    theta  = math.radians(obj.get("yaw_deg", 0.0))
    cos_t  = math.cos(theta)
    sin_t  = math.sin(theta)

    # One cell added as discretisation correction (not a safety margin)
    off_x = hx + robot_radius + resolution   # offset along local X for ±X faces
    off_y = hy + robot_radius + resolution   # offset along local Y for ±Y faces

    local_pts: list[tuple[float, float]] = []

    # ±X faces: candidate stands left/right of the object, varies along Y
    for ly in _face_samples(hy):
        local_pts.append(( off_x, ly))
        local_pts.append((-off_x, ly))

    # ±Y faces: candidate stands in front/behind the object, varies along X
    for lx in _face_samples(hx):
        local_pts.append((lx,  off_y))
        local_pts.append((lx, -off_y))

    # Transform local → world
    return [
        (cx + lx * cos_t - ly * sin_t,
         cy + lx * sin_t + ly * cos_t)
        for lx, ly in local_pts
    ]


def _face_samples(half_len: float) -> list[float]:
    """
    Sample positions from -half_len to +half_len at APPROACH_STEP intervals,
    always including both endpoints.

    Example: half_len=0.5, step=0.2 → [-0.5, -0.25, 0.0, 0.25, 0.5]  (n=4)
    """
    if half_len <= 0:
        return [0.0]
    n   = max(1, math.ceil(2 * half_len / APPROACH_STEP))
    inc = 2 * half_len / n
    return [-half_len + i * inc for i in range(n + 1)]
