"""
Top-level path-planning API.

Typical usage:
    from planner.planner import load_scene, plan_path

    scene    = load_scene("src/out/scene_graph.json")
    commands = plan_path(scene,
                         start_xy=(1.8, 7.5),
                         goal_xy=(1.8, 4.5),
                         robot_diameter=0.4)
    for cmd in commands:
        print(cmd)
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid     import OccupancyGrid, build_grid
from .astar    import astar
from .smoother import smooth_path
from .commands import MoveCommand, waypoints_to_commands


class PlannerError(Exception):
    """Raised when path planning cannot produce a valid result."""


# ── Public API ─────────────────────────────────────────────────────────────────

def load_scene(json_path: str | Path) -> dict:
    """Load and return a parsed scene_graph.json as a Python dict."""
    return json.loads(Path(json_path).read_text(encoding="utf-8"))


def plan_path(
    scene_graph:    dict,
    start_xy:       tuple[float, float],
    goal_xy:        tuple[float, float],
    robot_diameter: float,
    resolution:     float = 0.05,
) -> list[MoveCommand]:
    """
    Plan a collision-free path from start_xy to goal_xy.

    The planner:
      1. Checks that the robot diameter is smaller than every doorway.
      2. Builds a C-space occupancy grid (obstacles inflated by robot_radius).
      3. Verifies that start and goal cells are free.
      4. Runs A* to find the optimal grid path.
      5. Applies line-of-sight smoothing to reduce waypoint count.
      6. Converts the waypoint sequence to (heading, distance) commands.

    Args:
        scene_graph:    Parsed scene_graph.json dict (from load_scene).
        start_xy:       (x, y) start position in metres.
        goal_xy:        (x, y) goal position in metres.
        robot_diameter: Robot outer diameter in metres.
        resolution:     Grid cell size in metres (default 0.05 m).

    Returns:
        Ordered list of MoveCommand(heading_deg, distance_m).

    Raises:
        PlannerError: if the robot is too large for a doorway, start/goal
                      collide with an obstacle, or no path exists.
    """
    robot_radius = robot_diameter / 2.0

    # ── Pre-check: robot fits through every doorway ───────────────────────────
    doorway_widths = [
        e["properties"]["width_m"]
        for e in scene_graph.get("edges", [])
        if e["relation"] == "accessible"
        and "width_m" in e.get("properties", {})
    ]
    if doorway_widths:
        min_dw = min(doorway_widths)
        if robot_diameter >= min_dw:
            raise PlannerError(
                f"Robot diameter {robot_diameter:.3f} m ≥ narrowest doorway "
                f"{min_dw:.3f} m.  The robot cannot pass between rooms."
            )

    # ── Build grid ────────────────────────────────────────────────────────────
    occ = build_grid(scene_graph, robot_radius=robot_radius, resolution=resolution)

    # ── Validate start / goal ─────────────────────────────────────────────────
    start_cell = occ.world_to_cell(*start_xy)
    goal_cell  = occ.world_to_cell(*goal_xy)

    for label, pos, cell in [("Start", start_xy, start_cell),
                              ("Goal",  goal_xy,  goal_cell)]:
        if not occ.in_bounds(*cell):
            raise PlannerError(
                f"{label} {pos} is outside the scene bounds."
            )
        if occ.is_obstacle(*cell):
            raise PlannerError(
                f"{label} {pos} overlaps with an obstacle (or is within the "
                f"robot's inflation radius {robot_radius:.3f} m of one)."
            )

    # ── A* search ─────────────────────────────────────────────────────────────
    raw_path = astar(occ, start_cell, goal_cell)
    if raw_path is None:
        raise PlannerError(
            f"No collision-free path found from {start_xy} to {goal_xy}.  "
            "The route may be blocked by obstacles or impassable doorways."
        )

    # ── Smooth ────────────────────────────────────────────────────────────────
    smooth_cells = smooth_path(raw_path, occ)

    # ── Cells → world coordinates ──────────────────────────────────────────────
    waypoints: list[tuple[float, float]] = [
        occ.cell_to_world(r, c) for r, c in smooth_cells
    ]
    # Replace grid-snapped endpoints with exact input coordinates
    waypoints[0]  = start_xy
    waypoints[-1] = goal_xy

    # ── Waypoints → movement commands ─────────────────────────────────────────
    return waypoints_to_commands(waypoints)
