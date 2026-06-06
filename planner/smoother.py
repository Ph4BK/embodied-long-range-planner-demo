"""
Path smoothing via greedy line-of-sight (string-pulling).

The raw A* path contains a dense sequence of grid cells; this module reduces
it to the minimal set of waypoints such that each consecutive pair has a
clear, unobstructed straight-line connection through the occupancy grid.

Algorithm (greedy forward scan):
  i = 0
  while i < last:
      j = last
      while j > i+1 and not LOS(path[i], path[j]):
          j -= 1
      emit path[j] as next waypoint
      i = j
"""
from __future__ import annotations

from .grid import OccupancyGrid


def smooth_path(
    path: list[tuple[int, int]],
    occ:  OccupancyGrid,
) -> list[tuple[int, int]]:
    """
    Reduce a dense grid-cell path to a sparse waypoint list using LOS checks.

    Args:
        path: Dense list of (row, col) cells as returned by A*.
        occ:  Occupancy grid for collision checks.

    Returns:
        Sparse list of (row, col) waypoints (always includes start and goal).
    """
    if len(path) <= 2:
        return list(path)

    smoothed = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _line_of_sight(occ, path[i], path[j]):
            j -= 1
        smoothed.append(path[j])
        i = j

    return smoothed


def _line_of_sight(
    occ: OccupancyGrid,
    a:   tuple[int, int],
    b:   tuple[int, int],
) -> bool:
    """
    Bresenham line traversal: returns True when no obstacle cell lies
    strictly between a and b along the rasterised line.
    """
    r0, c0 = a
    r1, c1 = b
    dr = abs(r1 - r0);  sr = 1 if r1 > r0 else -1
    dc = abs(c1 - c0);  sc = 1 if c1 > c0 else -1
    err = dr - dc
    r, c = r0, c0

    while (r, c) != (r1, c1):
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r   += sr
        if e2 < dr:
            err += dr
            c   += sc
        if (r, c) == (r1, c1):
            break
        if occ.is_obstacle(r, c):
            return False

    return True
