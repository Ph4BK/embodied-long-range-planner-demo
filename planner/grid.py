"""
2D occupancy grid for collision-aware path planning.

Grid construction pipeline:
  1. All cells start as obstacle.
  2. Each room's floor_aabb interior is marked free.
  3. Shared boundaries between adjacent rooms are re-marked as obstacle,
     except inside doorway openings (enforces wall topology).
  4. Each object's footprint is marked as obstacle.
     - ceiling_mounted: skipped entirely.
     - wall_mounted above WALL_MOUNT_Z_THRESHOLD_M: skipped (robot passes under).
     - Flat objects (bbox height < 5 cm, or no-bbox at z ≈ 0): skipped (walkable).
     - bbox_extent_m + yaw_deg available: precise rotated-rectangle footprint.
     - bbox unavailable: fallback circle per category.
  5. Grid is inflated by robot_radius (Minkowski sum with a disk), so a
     point robot on the inflated grid represents the real robot with that radius.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RESOLUTION_DEFAULT = 0.05   # metres per cell
GRID_MARGIN        = 0.3    # extra border around scene bounds (metres)

# Wall-mounted objects below this height obstruct ground-level robots.
WALL_MOUNT_Z_THRESHOLD_M = 0.3

# Fallback obstacle radii (metres) when bbox_extent_m is absent.
_FALLBACK_RADIUS: dict[str, float] = {
    "furniture":       0.4,
    "wall_mounted":    0.0,
    "ceiling_mounted": 0.0,
    "manipuland":      0.08,
}


@dataclass
class OccupancyGrid:
    """Binary occupancy grid in world coordinates (True = obstacle)."""

    data:       np.ndarray  # shape (rows, cols), dtype bool
    resolution: float       # metres per cell
    xmin:       float       # world x of left edge of column 0
    ymin:       float       # world y of bottom edge of row 0

    # ── Coordinate conversions ────────────────────────────────────────────────

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = math.floor((x - self.xmin) / self.resolution)
        row = math.floor((y - self.ymin) / self.resolution)
        return row, col

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        """Return the world-coordinate centre of the cell."""
        x = self.xmin + (col + 0.5) * self.resolution
        y = self.ymin + (row + 0.5) * self.resolution
        return x, y

    # ── Queries ───────────────────────────────────────────────────────────────

    @property
    def rows(self) -> int:
        return int(self.data.shape[0])

    @property
    def cols(self) -> int:
        return int(self.data.shape[1])

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_obstacle(self, row: int, col: int) -> bool:
        """Returns True for out-of-bounds cells (treat as walls)."""
        if not self.in_bounds(row, col):
            return True
        return bool(self.data[row, col])


# ── Public builder ─────────────────────────────────────────────────────────────

def build_grid(
    scene_graph: dict,
    robot_radius: float,
    resolution: float = RESOLUTION_DEFAULT,
    margin: float = GRID_MARGIN,
) -> OccupancyGrid:
    """
    Build a C-space occupancy grid from a parsed scene_graph dict.

    Args:
        scene_graph:  Parsed scene_graph.json (Python dict).
        robot_radius: Half the robot diameter, in metres.
        resolution:   Cell size in metres (default 0.05 m).
        margin:       Border added outside scene bounds (metres).

    Returns:
        OccupancyGrid with True = obstacle (including C-space inflation).
    """
    rooms   = scene_graph["rooms"]
    objects = scene_graph["objects"]
    edges   = scene_graph["edges"]

    # ── Scene bounds ──────────────────────────────────────────────────────────
    xmin = min(r["floor_aabb"]["xmin"] for r in rooms) - margin
    xmax = max(r["floor_aabb"]["xmax"] for r in rooms) + margin
    ymin = min(r["floor_aabb"]["ymin"] for r in rooms) - margin
    ymax = max(r["floor_aabb"]["ymax"] for r in rooms) + margin

    ncols = math.ceil((xmax - xmin) / resolution) + 1
    nrows = math.ceil((ymax - ymin) / resolution) + 1

    # ── Step 1: all cells = obstacle ──────────────────────────────────────────
    grid = np.ones((nrows, ncols), dtype=bool)

    # ── Step 2: mark room interiors as free ───────────────────────────────────
    room_map = {r["id"]: r for r in rooms}
    for room in rooms:
        _mark_aabb_free(grid, room["floor_aabb"], xmin, ymin, resolution)

    # ── Step 3: re-add walls between adjacent rooms (except doorways) ─────────
    accessible = [e for e in edges if e["relation"] == "accessible"]
    _mark_inter_room_walls(grid, room_map, accessible, xmin, ymin, resolution)

    # ── Step 4: mark object footprints as obstacle ────────────────────────────
    for obj in objects:
        _mark_object(grid, obj, xmin, ymin, resolution, nrows, ncols)

    # ── Step 5: C-space inflation ─────────────────────────────────────────────
    _inflate(grid, robot_radius, resolution)

    return OccupancyGrid(data=grid, resolution=resolution, xmin=xmin, ymin=ymin)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _rc(world_val: float, origin: float, res: float) -> int:
    """Convert a world coordinate to a grid index (floor)."""
    return math.floor((world_val - origin) / res)


def _mark_aabb_free(
    grid: np.ndarray,
    aabb: dict,
    xmin: float,
    ymin: float,
    res: float,
) -> None:
    nrows, ncols = grid.shape
    r0 = max(0, _rc(aabb["ymin"], ymin, res))
    r1 = min(nrows - 1, _rc(aabb["ymax"], ymin, res))
    c0 = max(0, _rc(aabb["xmin"], xmin, res))
    c1 = min(ncols - 1, _rc(aabb["xmax"], xmin, res))
    grid[r0:r1 + 1, c0:c1 + 1] = False


def _mark_inter_room_walls(
    grid: np.ndarray,
    room_map: dict,
    accessible: list[dict],
    xmin: float,
    ymin: float,
    res: float,
) -> None:
    """
    For every adjacent room pair, mark the shared boundary row/column as
    obstacle everywhere EXCEPT inside the doorway opening.
    """
    nrows, ncols = grid.shape
    seen: set[frozenset] = set()
    tol = res * 2   # tolerance for detecting shared boundary

    for edge in accessible:
        pair = frozenset([edge["src"], edge["dst"]])
        if pair in seen:
            continue
        seen.add(pair)

        ra = room_map.get(edge["src"])
        rb = room_map.get(edge["dst"])
        if ra is None or rb is None:
            continue

        props = edge.get("properties", {})
        dxyz  = props.get("doorway_world_xyz", [0.0, 0.0, 0.0])
        width = props.get("width_m", 0.9)
        aa, ab = ra["floor_aabb"], rb["floor_aabb"]

        # Horizontal shared boundary (constant y)
        if abs(aa["ymax"] - ab["ymin"]) < tol or abs(aa["ymin"] - ab["ymax"]) < tol:
            shared_y  = dxyz[1]
            x_lo      = max(aa["xmin"], ab["xmin"])
            x_hi      = min(aa["xmax"], ab["xmax"])
            door_xlo  = dxyz[0] - width / 2
            door_xhi  = dxyz[0] + width / 2

            row = _rc(shared_y, ymin, res)
            if not (0 <= row < nrows):
                continue
            c0 = max(0, _rc(x_lo, xmin, res))
            c1 = min(ncols - 1, _rc(x_hi, xmin, res))
            for c in range(c0, c1 + 1):
                wx = xmin + c * res
                if not (door_xlo <= wx <= door_xhi):
                    grid[row, c] = True

        # Vertical shared boundary (constant x)
        elif abs(aa["xmax"] - ab["xmin"]) < tol or abs(aa["xmin"] - ab["xmax"]) < tol:
            shared_x  = dxyz[0]
            y_lo      = max(aa["ymin"], ab["ymin"])
            y_hi      = min(aa["ymax"], ab["ymax"])
            door_ylo  = dxyz[1] - width / 2
            door_yhi  = dxyz[1] + width / 2

            col = _rc(shared_x, xmin, res)
            if not (0 <= col < ncols):
                continue
            r0 = max(0, _rc(y_lo, ymin, res))
            r1 = min(nrows - 1, _rc(y_hi, ymin, res))
            for r in range(r0, r1 + 1):
                wy = ymin + r * res
                if not (door_ylo <= wy <= door_yhi):
                    grid[r, col] = True


def _mark_object(
    grid: np.ndarray,
    obj: dict,
    xmin: float,
    ymin: float,
    res: float,
    nrows: int,
    ncols: int,
) -> None:
    """
    Mark the obstacle footprint of one object on the grid.

    When bbox_extent_m and yaw_deg are available the footprint is the precise
    rotated rectangle (dx × dy in the object's local XY plane, rotated by
    yaw_deg around world Z).  Otherwise a conservative fallback circle is used.
    """
    category = obj["category"]

    if category == "ceiling_mounted":
        return
    if category == "wall_mounted":
        if obj["world_center_m"][2] > WALL_MOUNT_Z_THRESHOLD_M:
            return

    cx, cy = obj["world_center_m"][0], obj["world_center_m"][1]
    bbox   = obj.get("bbox_extent_m")

    if bbox:
        # Skip flat objects (rugs, mats, floor decals): height < 5 cm
        if bbox[2] < 0.05:
            return
        _mark_rotated_rect(grid, cx, cy, bbox[0], bbox[1],
                           obj.get("yaw_deg", 0.0),
                           xmin, ymin, res, nrows, ncols)
    else:
        # No collision geometry → skip objects resting flat on the floor
        if obj["world_center_m"][2] < 0.05:
            return
        radius = _FALLBACK_RADIUS.get(category, 0.2)
        if radius < res * 0.5:
            return
        _mark_circle(grid, cx, cy, radius, xmin, ymin, res, nrows, ncols)


def _mark_rotated_rect(
    grid:   np.ndarray,
    cx:     float,
    cy:     float,
    dx:     float,   # full extent along object local X axis (metres)
    dy:     float,   # full extent along object local Y axis (metres)
    yaw_deg: float,  # rotation around world Z, compass convention
    xmin:   float,
    ymin:   float,
    res:    float,
    nrows:  int,
    ncols:  int,
) -> None:
    """
    Rasterise a yaw-rotated rectangle onto the obstacle grid.

    Algorithm:
      For each grid cell whose centre falls inside the rotated rectangle,
      mark it as obstacle.  The test is done in the object's local frame:
        local_x =  cos(θ)*(wx−cx) + sin(θ)*(wy−cy)
        local_y = −sin(θ)*(wx−cx) + cos(θ)*(wy−cy)
        inside  = |local_x| ≤ dx/2  and  |local_y| ≤ dy/2

    To avoid iterating over the whole grid, we first compute the
    axis-aligned bounding box of the rotated rectangle and only loop
    over those cells.
    """
    # yaw_deg = atan2(R[1][0], R[0][0]) — standard math convention:
    #   0° = object X-axis points world +X, positive = CCW.
    # Rotation matrix local→world:  R = [[cos_t, -sin_t], [sin_t, cos_t]]
    # Inverse (world→local) = R^T:  local = R^T * (world - centre)
    theta = math.radians(yaw_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # Half-extents in object local frame
    hx, hy = dx / 2.0, dy / 2.0

    # Axis-aligned bounding box of the rotated rectangle (standard formula)
    aabb_hw = hx * abs(cos_t) + hy * abs(sin_t)   # AABB half-width  (world X)
    aabb_hh = hx * abs(sin_t) + hy * abs(cos_t)   # AABB half-height (world Y)

    # Grid index range to scan
    c0 = max(0, _rc(cx - aabb_hw, xmin, res))
    c1 = min(ncols - 1, _rc(cx + aabb_hw, xmin, res) + 1)
    r0 = max(0, _rc(cy - aabb_hh, ymin, res))
    r1 = min(nrows - 1, _rc(cy + aabb_hh, ymin, res) + 1)

    for r in range(r0, r1 + 1):
        wy = ymin + (r + 0.5) * res     # cell centre world-y
        for c in range(c0, c1 + 1):
            wx = xmin + (c + 0.5) * res  # cell centre world-x
            # Transform to object local frame (inverse rotation = transpose)
            # yaw compass convention: world→local is R^T
            #   local_x =  cos_t*(wx-cx) + sin_t*(wy-cy)
            #   local_y = -sin_t*(wx-cx) + cos_t*(wy-cy)
            rel_x = wx - cx
            rel_y = wy - cy
            local_x =  cos_t * rel_x + sin_t * rel_y
            local_y = -sin_t * rel_x + cos_t * rel_y
            if abs(local_x) <= hx and abs(local_y) <= hy:
                grid[r, c] = True


def _mark_circle(
    grid:  np.ndarray,
    cx:    float,
    cy:    float,
    radius: float,
    xmin:  float,
    ymin:  float,
    res:   float,
    nrows: int,
    ncols: int,
) -> None:
    """Mark a circular obstacle footprint (fallback for objects without bbox)."""
    cr_c = _rc(cx, xmin, res)
    cr_r = _rc(cy, ymin, res)
    n    = int(radius / res) + 1
    r2   = (radius / res) ** 2
    for dr in range(-n, n + 1):
        for dc in range(-n, n + 1):
            if dr * dr + dc * dc <= r2:
                r, c = cr_r + dr, cr_c + dc
                if 0 <= r < nrows and 0 <= c < ncols:
                    grid[r, c] = True


def _inflate(grid: np.ndarray, robot_radius: float, res: float) -> None:
    """
    Expand every obstacle cell outward by robot_radius (Minkowski sum with
    a filled disk of the given radius).  Modifies grid in-place.
    """
    n = math.ceil(robot_radius / res)
    if n == 0:
        return

    nrows, ncols = grid.shape
    original = grid.copy()
    r2 = (robot_radius / res) ** 2

    for dr in range(-n, n + 1):
        for dc in range(-n, n + 1):
            if dr * dr + dc * dc > r2:
                continue
            # Shift `original` by (dr, dc) and OR into grid
            src_r0 = max(0,  dr);  src_r1 = min(nrows, nrows + dr)
            dst_r0 = max(0, -dr);  dst_r1 = min(nrows, nrows - dr)
            src_c0 = max(0,  dc);  src_c1 = min(ncols, ncols + dc)
            dst_c0 = max(0, -dc);  dst_c1 = min(ncols, ncols - dc)
            grid[dst_r0:dst_r1, dst_c0:dst_c1] |= original[src_r0:src_r1, src_c0:src_c1]
