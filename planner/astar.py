"""
A* path search on a 2D occupancy grid.

Uses 8-connectivity (cardinal + diagonal moves).  Diagonal moves have cost
sqrt(2); cardinal moves cost 1.0 (in cell units).  The heuristic is the
Euclidean distance to the goal (admissible, so the found path is optimal).

Returns the raw list of (row, col) grid cells from start to goal inclusive,
or None if the goal is unreachable.
"""
from __future__ import annotations

import heapq
import math

from .grid import OccupancyGrid

# (row_delta, col_delta, cost)
_DIRS: list[tuple[int, int, float]] = [
    (-1,  0, 1.0),
    ( 1,  0, 1.0),
    ( 0, -1, 1.0),
    ( 0,  1, 1.0),
    (-1, -1, math.sqrt(2)),
    (-1,  1, math.sqrt(2)),
    ( 1, -1, math.sqrt(2)),
    ( 1,  1, math.sqrt(2)),
]


def astar(
    occ: OccupancyGrid,
    start: tuple[int, int],
    goal:  tuple[int, int],
) -> list[tuple[int, int]] | None:
    """
    Find an optimal collision-free path on the grid.

    Args:
        occ:   Occupancy grid (True = obstacle).
        start: (row, col) of the start cell.
        goal:  (row, col) of the goal cell.

    Returns:
        List of (row, col) cells from start to goal (inclusive), or None if
        no path exists.
    """
    if occ.is_obstacle(*start) or occ.is_obstacle(*goal):
        return None
    if start == goal:
        return [start]

    def h(r: int, c: int) -> float:
        return math.sqrt((r - goal[0]) ** 2 + (c - goal[1]) ** 2)

    # Min-heap entries: (f_score, g_score, row, col)
    open_heap: list[tuple[float, float, int, int]] = []
    heapq.heappush(open_heap, (h(*start), 0.0, start[0], start[1]))

    g_score:   dict[tuple[int, int], float]          = {start: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed:    set[tuple[int, int]]                   = set()

    while open_heap:
        _, g, r, c = heapq.heappop(open_heap)
        node = (r, c)

        if node in closed:
            continue
        closed.add(node)

        if node == goal:
            return _reconstruct(came_from, goal)

        for dr, dc, step_cost in _DIRS:
            nr, nc = r + dr, c + dc
            nb = (nr, nc)
            if not occ.in_bounds(nr, nc) or occ.is_obstacle(nr, nc):
                continue
            if nb in closed:
                continue
            new_g = g + step_cost
            if new_g < g_score.get(nb, math.inf):
                g_score[nb]   = new_g
                came_from[nb] = node
                heapq.heappush(open_heap, (new_g + h(nr, nc), new_g, nr, nc))

    return None


def _reconstruct(
    came_from: dict[tuple[int, int], tuple[int, int]],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    path: list[tuple[int, int]] = []
    node = goal
    while node in came_from:
        path.append(node)
        node = came_from[node]
    path.append(node)
    path.reverse()
    return path
