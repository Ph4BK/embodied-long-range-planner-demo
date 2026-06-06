"""
Core data classes for the SceneSmith scene graph.

Nodes: RoomNode, ObjectNode
Edges: Edge
Container: SceneGraph
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Doorway:
    """A passage between two rooms inferred from a wall gap."""
    wall: str               # e.g. "north", "south"
    local_center: list[float]   # [x, y, z] in room-local coords
    world_center: list[float]   # [x, y, z] in world coords
    width_m: float


@dataclass
class Window:
    """A window opening on a wall."""
    name: str               # e.g. "window_1"
    wall: str               # "east", "west", "north", "south"
    local_center: list[float]   # [x, y, z] in room-local coords
    world_center: list[float]   # [x, y, z] in world coords


@dataclass
class RoomNode:
    """Represents a room in the scene."""
    id: str                     # "bedroom"
    label: str                  # "Bedroom"
    world_origin: list[float]   # [x, y, z] – frame origin in world
    size: list[float]           # [width, depth, height] in metres
    floor_aabb: dict            # {xmin, xmax, ymin, ymax} in world coords
    doorways: list[Doorway] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)

    def contains_point_xy(self, wx: float, wy: float, margin: float = 0.05) -> bool:
        """Return True if world (wx, wy) lies within this room's floor footprint."""
        return (
            self.floor_aabb["xmin"] - margin <= wx <= self.floor_aabb["xmax"] + margin
            and self.floor_aabb["ymin"] - margin <= wy <= self.floor_aabb["ymax"] + margin
        )


@dataclass
class ObjectNode:
    """Represents a physical object (furniture, fixture, or manipuland) in the scene."""

    id: str                         # "bedroom_coffee_mug_0"
    type: str                       # "coffee_mug"  (semantic category name)
    room: str                       # "bedroom"
    category: str                   # "furniture" | "wall_mounted" | "ceiling_mounted" | "manipuland"

    # Spatial pose
    world_xyz: list[float]          # [x, y, z] centre in world coords
    world_rotation: list[list[float]]  # 3×3 rotation matrix (row-major)
    local_xyz: list[float]          # [x, y, z] in parent room frame
    parent_frame: str               # "room_bedroom_frame"

    # Derived affordances (set by semantic.py)
    is_static: bool = True          # False for free-body manipulands/furniture
    graspable: bool = False
    supports_placement: bool = False

    # Optional physics (populated by asset_sdf_parser)
    mass_kg: Optional[float] = None
    friction_mu: Optional[float] = None

    # Optional geometry bbox in model-local frame (populated by asset_sdf_parser)
    # bbox_extent:       [dx, dy, dz] — full side lengths in metres
    # bbox_center_local: [cx, cy, cz] — centre of bbox relative to model origin
    bbox_extent: Optional[list[float]] = None
    bbox_center_local: Optional[list[float]] = None

    # Raw SDF path for traceability
    sdf_path: str = ""

    @property
    def world_center(self) -> list[float]:
        """Geometric centre of the bbox in world coordinates.

        Computed as world_xyz + R @ bbox_center_local.
        Falls back to world_xyz when bbox_center_local is unavailable.
        """
        if self.bbox_center_local is None:
            return list(self.world_xyz)
        R = self.world_rotation
        b = self.bbox_center_local
        return [
            self.world_xyz[0] + R[0][0]*b[0] + R[0][1]*b[1] + R[0][2]*b[2],
            self.world_xyz[1] + R[1][0]*b[0] + R[1][1]*b[1] + R[1][2]*b[2],
            self.world_xyz[2] + R[2][0]*b[0] + R[2][1]*b[1] + R[2][2]*b[2],
        ]


@dataclass
class Edge:
    """A directed relation between two graph nodes."""
    src: str            # node id
    dst: str            # node id
    relation: str       # "in_room" | "on" | "near" | "accessible" | "affords_grasp" | ...
    properties: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {"src": self.src, "dst": self.dst, "relation": self.relation}
        if self.properties:
            d["properties"] = self.properties
        return d


@dataclass
class SceneGraph:
    """The complete scene graph for one SceneSmith scene."""
    scene_id: str
    rooms: list[RoomNode] = field(default_factory=list)
    objects: list[ObjectNode] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    # Convenience indexes (populated by builder)
    _room_index: dict[str, RoomNode] = field(default_factory=dict, repr=False)
    _object_index: dict[str, ObjectNode] = field(default_factory=dict, repr=False)

    def get_room(self, room_id: str) -> Optional[RoomNode]:
        return self._room_index.get(room_id)

    def get_object(self, obj_id: str) -> Optional[ObjectNode]:
        return self._object_index.get(obj_id)

    def objects_in_room(self, room_id: str) -> list[ObjectNode]:
        return [o for o in self.objects if o.room == room_id]

    def objects_by_category(self, category: str) -> list[ObjectNode]:
        return [o for o in self.objects if o.category == category]

    def edges_from(self, node_id: str, relation: Optional[str] = None) -> list[Edge]:
        return [
            e for e in self.edges
            if e.src == node_id and (relation is None or e.relation == relation)
        ]

    def edges_to(self, node_id: str, relation: Optional[str] = None) -> list[Edge]:
        return [
            e for e in self.edges
            if e.dst == node_id and (relation is None or e.relation == relation)
        ]
