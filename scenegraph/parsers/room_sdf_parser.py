"""
Parser for SceneSmith room_geometry/*.sdf files.

Extracts:
  - Room floor dimensions (from floor collision box)
  - Wall collision segments per cardinal direction
  - Doorways (gaps between wall segments)
  - Window positions (from visual elements named window_*)
  - Ceiling height (constant 2.7 m in SceneSmith scenes)
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import re


CEILING_HEIGHT_M = 2.7  # SceneSmith standard

# Wall directions mapped to the axis along which the wall runs
#   north/south walls run along X (perpendicular = Y)
#   east/west  walls run along Y (perpendicular = X)
_WALL_AXIS = {
    "north": "x",   # collision box X = width of gap search axis
    "south": "x",
    "east":  "y",
    "west":  "y",
}

# Indices into size/pose for each wall
_WALL_SIZE_IDX = {"north": 0, "south": 0, "east": 1, "west": 1}
_WALL_ALONG_IDX = {"north": 0, "south": 0, "east": 1, "west": 1}  # center coord index along wall


@dataclass
class WallSegment:
    direction: str          # "north", "south", "east", "west"
    center: list[float]     # [x, y, z] in room-local coords
    size: list[float]       # [sx, sy, sz]


@dataclass
class DoorwayLocal:
    """A doorway identified from a wall gap, in room-local coordinates."""
    wall: str               # "north", "south", ...
    wall_y: float           # perpendicular position of wall (room-local)
    center_along: float     # center position along the wall axis (room-local)
    width_m: float


@dataclass
class WindowLocal:
    name: str               # "window_1"
    wall: str
    local_center: list[float]   # [x, y, z] in room-local coords


@dataclass
class RoomGeometry:
    """Geometric description of one room extracted from its .sdf file."""
    room_id: str            # "bedroom"
    floor_size: list[float] # [width, depth]  (X, Y)
    ceiling_height: float
    wall_segments: list[WallSegment] = field(default_factory=list)
    doorways: list[DoorwayLocal] = field(default_factory=list)
    windows: list[WindowLocal] = field(default_factory=list)


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_room_sdf(sdf_path: Path) -> RoomGeometry:
    """
    Parse a room_geometry_*.sdf file.

    Returns a RoomGeometry with floor size, wall segments, doorways and windows
    all expressed in room-local coordinates (i.e. relative to the room's frame).
    """
    tree = ET.parse(sdf_path)
    root = tree.getroot()

    # Derive room_id from filename: room_geometry_bedroom.sdf → "bedroom"
    stem = sdf_path.stem  # "room_geometry_bedroom"
    room_id = re.sub(r"^room_geometry_", "", stem)

    link = root.find(".//link[@name='room_geometry_body_link']")
    if link is None:
        raise ValueError(f"No room_geometry_body_link in {sdf_path}")

    floor_size = _parse_floor_size(link)
    wall_segments = _parse_wall_segments(link)
    doorways = _detect_doorways(wall_segments, floor_size)
    windows = _parse_windows(link)

    return RoomGeometry(
        room_id=room_id,
        floor_size=floor_size,
        ceiling_height=CEILING_HEIGHT_M,
        wall_segments=wall_segments,
        doorways=doorways,
        windows=windows,
    )


def parse_all_room_sdfs(room_geometry_dir: Path) -> dict[str, RoomGeometry]:
    """Parse all room_geometry_*.sdf files in a directory."""
    result: dict[str, RoomGeometry] = {}
    for sdf_file in sorted(room_geometry_dir.glob("room_geometry_*.sdf")):
        geom = parse_room_sdf(sdf_file)
        result[geom.room_id] = geom
    return result


# ── Internal helpers ───────────────────────────────────────────────────────────

def _parse_pose(element: Optional[ET.Element]) -> list[float]:
    """Parse <pose>x y z r p y</pose> → [x, y, z].  Returns [0,0,0] if absent."""
    if element is None:
        return [0.0, 0.0, 0.0]
    text = (element.text or "").strip()
    parts = text.split()
    if len(parts) >= 3:
        return [float(parts[0]), float(parts[1]), float(parts[2])]
    return [0.0, 0.0, 0.0]


def _parse_size(box_element: ET.Element) -> list[float]:
    """Parse <size>sx sy sz</size> → [sx, sy, sz]."""
    size_el = box_element.find("size")
    if size_el is None or not size_el.text:
        return [0.0, 0.0, 0.0]
    return [float(v) for v in size_el.text.strip().split()]


def _parse_floor_size(link: ET.Element) -> list[float]:
    """Extract room floor dimensions [width_x, depth_y] from the floor collision box."""
    floor_col = link.find("collision[@name='floor_collision']")
    if floor_col is None:
        # fallback: first collision element
        floor_col = link.find("collision")
    if floor_col is None:
        return [0.0, 0.0]
    box = floor_col.find(".//box")
    if box is None:
        return [0.0, 0.0]
    size = _parse_size(box)
    return [size[0], size[1]]  # ignore thickness (Z)


def _parse_wall_segments(link: ET.Element) -> list[WallSegment]:
    """
    Collect all wall collision boxes and classify them by cardinal direction.

    Naming convention in room_geometry SDF:
      collision name="north_wall_collision",
                      north_wall_collision_0, north_wall_collision_1, ...
    We match by the prefix of the collision name.
    """
    segments: list[WallSegment] = []
    for col in link.findall("collision"):
        name_attr = (col.get("name") or "").lower()
        direction = _classify_wall_collision(name_attr)
        if direction is None:
            continue
        box = col.find(".//box")
        if box is None:
            continue
        pose_el = col.find("pose")
        center = _parse_pose(pose_el)
        size = _parse_size(box)
        segments.append(WallSegment(direction=direction, center=center, size=size))
    return segments


_WALL_NAMES = ("north_wall", "south_wall", "east_wall", "west_wall")

def _classify_wall_collision(name: str) -> Optional[str]:
    """Return 'north'/'south'/'east'/'west' based on collision element name."""
    for w in _WALL_NAMES:
        if name.startswith(w):
            # Exclude exterior walls — they are visual-only duplicates
            if "exterior" in name:
                return None
            return w.replace("_wall", "")
    return None


def _detect_doorways(
    wall_segments: list[WallSegment],
    floor_size: list[float],
) -> list[DoorwayLocal]:
    """
    Find doorway gaps in wall collision segments.

    Algorithm:
      For each wall direction:
        - Collect all segments for that wall
        - Sort segments by their center coordinate along the wall axis
        - Compute gaps between adjacent segment edges
        - Each gap wider than 0.3 m is considered a doorway
    """
    doorways: list[DoorwayLocal] = []
    MIN_DOORWAY_WIDTH = 0.3  # metres

    for direction in ("north", "south", "east", "west"):
        segs = [s for s in wall_segments if s.direction == direction]
        if not segs:
            continue

        along_idx = _WALL_ALONG_IDX[direction]  # 0=X for N/S, 1=Y for E/W
        perp_idx = 1 - along_idx                # perpendicular axis index

        # Total room span along this wall
        total_span = floor_size[along_idx]
        half_span = total_span / 2.0

        # Sort segments by center position along the wall
        segs_sorted = sorted(segs, key=lambda s: s.center[along_idx])

        # Perpendicular position of wall (from first segment — they share the same Y or X)
        wall_y = segs_sorted[0].center[perp_idx]

        # Build sorted (left_edge, right_edge) intervals
        intervals: list[tuple[float, float]] = []
        for seg in segs_sorted:
            center_along = seg.center[along_idx]
            half_size = seg.size[along_idx] / 2.0
            intervals.append((center_along - half_size, center_along + half_size))

        # Add virtual full-wall intervals at the extremes so we detect gaps at edges
        intervals = [(-half_span, -half_span)] + intervals + [(half_span, half_span)]

        # Find gaps between consecutive intervals
        for i in range(len(intervals) - 1):
            gap_start = intervals[i][1]
            gap_end = intervals[i + 1][0]
            gap_width = gap_end - gap_start
            if gap_width >= MIN_DOORWAY_WIDTH:
                gap_center = (gap_start + gap_end) / 2.0
                doorways.append(DoorwayLocal(
                    wall=direction,
                    wall_y=wall_y,
                    center_along=gap_center,
                    width_m=round(gap_width, 4),
                ))

    return doorways


def _parse_windows(link: ET.Element) -> list[WindowLocal]:
    """Extract window positions from visual elements named 'window_*'."""
    windows: list[WindowLocal] = []
    for vis in link.findall("visual"):
        name = vis.get("name", "")
        if not name.startswith("window_"):
            continue
        pose_el = vis.find("pose")
        center = _parse_pose(pose_el)
        # Determine wall from position: largest |coord| indicates which wall
        ax, ay, _ = center
        if abs(ax) > abs(ay):
            wall = "east" if ax > 0 else "west"
        else:
            wall = "north" if ay > 0 else "south"
        windows.append(WindowLocal(name=name, wall=wall, local_center=center))
    return windows
