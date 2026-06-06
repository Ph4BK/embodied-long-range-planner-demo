"""
Convert smoothed waypoints into a human-readable movement command sequence.

Command types:
  MoveCommand  – turn to heading, then walk distance_m.
  TurnCommand  – rotate in place to face heading_deg (no translation).

Heading convention (both types): compass bearing,
  0° = north (+Y), 90° = east (+X), clockwise, range [0, 360).

Consecutive MoveCommands with the same heading (within merge_angle_tol_deg)
are merged into a single command so that perfectly straight runs become one step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MoveCommand:
    """One straight-line movement: turn to heading, then walk distance_m."""

    heading_deg: float   # compass: 0=north (+Y), 90=east (+X), clockwise, [0, 360)
    distance_m:  float   # metres

    def __str__(self) -> str:
        return f"heading {self.heading_deg:>7.2f}°,  distance {self.distance_m:.3f} m"


@dataclass
class TurnCommand:
    """Rotate in place to face heading_deg (no translation)."""

    heading_deg: float   # compass: 0=north (+Y), 90=east (+X), clockwise, [0, 360)

    def __str__(self) -> str:
        return f"turn to heading {self.heading_deg:>7.2f}°"


def face_heading(from_xy: tuple[float, float], to_xy: tuple[float, float]) -> TurnCommand:
    """Return a TurnCommand that points from from_xy toward to_xy."""
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    return TurnCommand(heading_deg=_compass(dx, dy))


def waypoints_to_commands(
    waypoints: list[tuple[float, float]],
    merge_angle_tol_deg: float = 1.0,
) -> list[MoveCommand]:
    """
    Convert a list of (x, y) world-coordinate waypoints to MoveCommands.

    Args:
        waypoints:           Ordered list of (x, y) positions in metres.
        merge_angle_tol_deg: Max heading difference to merge two consecutive
                             segments (default 1°).

    Returns:
        List of MoveCommand objects (empty if fewer than 2 waypoints).
    """
    if len(waypoints) < 2:
        return []

    raw: list[MoveCommand] = []
    for i in range(len(waypoints) - 1):
        x0, y0 = waypoints[i]
        x1, y1 = waypoints[i + 1]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        raw.append(MoveCommand(
            heading_deg=_compass(dx, dy),
            distance_m=round(dist, 4),
        ))

    return _merge(raw, merge_angle_tol_deg)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _compass(dx: float, dy: float) -> float:
    """
    Convert displacement vector (dx, dy) to a compass bearing.

    Compass convention: 0° = north (+Y), 90° = east (+X), clockwise.
    Returns a value in [0, 360).
    """
    bearing = math.degrees(math.atan2(dx, dy))
    return round(bearing % 360, 2)


def _merge(commands: list[MoveCommand], tol: float) -> list[MoveCommand]:
    if not commands:
        return []

    merged = [MoveCommand(commands[0].heading_deg, commands[0].distance_m)]
    for cmd in commands[1:]:
        prev = merged[-1]
        diff = abs(cmd.heading_deg - prev.heading_deg)
        diff = min(diff, 360.0 - diff)
        if diff <= tol:
            merged[-1] = MoveCommand(
                heading_deg=prev.heading_deg,
                distance_m=round(prev.distance_m + cmd.distance_m, 4),
            )
        else:
            merged.append(MoveCommand(cmd.heading_deg, cmd.distance_m))
    return merged
