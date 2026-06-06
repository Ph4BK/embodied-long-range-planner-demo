"""
SceneGraph builder.

Orchestrates all parsers and inference steps to produce a complete SceneGraph:
  1. Parse DMD YAML → room frames + raw objects
  2. Parse room geometry SDFs → floor sizes, doorways, windows
  3. (Optional) Parse asset SDFs → physics properties
  4. Apply semantic extraction and coordinate transforms
  5. Build RoomNode / ObjectNode instances
  6. Infer spatial relation edges
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..parsers.dmd_parser import parse_dmd_file, RawObject
from ..parsers.room_sdf_parser import parse_all_room_sdfs, RoomGeometry, DoorwayLocal
from ..parsers.asset_sdf_parser import build_physics_map
from ..core.semantic import extract_object_semantic, room_label, ROOM_LABELS
from ..core.transform import (
    angle_axis_to_matrix,
    build_room_world_origins,
    local_to_world,
    rotation_matrix_to_list,
    compute_floor_aabb,
)
from ..core.relations import (
    RelationConfig,
    infer_all_relations,
    infer_accessible_edges,
)
from ..schema import (
    Doorway, Window,
    RoomNode, ObjectNode, Edge,
    SceneGraph,
)


def build_scene_graph(
    scene_dir: Path,
    scene_id: Optional[str] = None,
    dmd_filename: str = "house_furniture_welded.dmd.yaml",
    include_physics: bool = False,
    relation_config: Optional[RelationConfig] = None,
) -> SceneGraph:
    """
    Build a complete SceneGraph from a SceneSmith scene directory.

    Args:
        scene_dir:       Root of the scene, e.g. Path("src/scene_047")
        scene_id:        Identifier for the scene (defaults to directory name)
        dmd_filename:    Which DMD file to use (default: welded variant)
        include_physics: If True, parse individual asset SDFs for mass/friction
        relation_config: Spatial relation inference parameters

    Returns:
        A fully populated SceneGraph.
    """
    scene_dir = Path(scene_dir).resolve()
    if scene_id is None:
        scene_id = scene_dir.name

    # ── Step 1: Parse DMD YAML ─────────────────────────────────────────────────
    dmd_path = scene_dir / "combined_house" / dmd_filename
    dmd_result = parse_dmd_file(dmd_path)

    # ── Step 2: Parse room geometry SDFs ─────────────────────────────────────
    room_geom_dir = scene_dir / "room_geometry"
    room_geometries: dict[str, RoomGeometry] = {}
    if room_geom_dir.exists():
        room_geometries = parse_all_room_sdfs(room_geom_dir)

    # ── Step 3: Resolve room frame world origins ───────────────────────────────
    room_origins = build_room_world_origins(
        dmd_result.room_frames,
        dmd_result.house_frame_translation,
    )

    # ── Step 4: Build RoomNodes ────────────────────────────────────────────────
    room_nodes: list[RoomNode] = []
    room_index: dict[str, RoomNode] = {}

    for rf in dmd_result.room_frames:
        # room_id: strip "_frame" suffix and "room_" prefix
        # "room_bedroom_frame" → "bedroom"
        frame_base = rf.name.replace("_frame", "")
        room_id = frame_base.replace("room_", "", 1)

        world_origin = room_origins.get(rf.name, np.zeros(3))
        geom = room_geometries.get(room_id)

        if geom is not None:
            floor_size = geom.floor_size
            height = geom.ceiling_height
        else:
            floor_size = [0.0, 0.0]
            height = 2.7

        size = [floor_size[0], floor_size[1], height]
        floor_aabb = compute_floor_aabb(world_origin, size)

        doorways = _build_doorways(geom, world_origin) if geom else []
        windows = _build_windows(geom, world_origin) if geom else []

        node = RoomNode(
            id=room_id,
            label=room_label(room_id),
            world_origin=world_origin.tolist(),
            size=size,
            floor_aabb=floor_aabb,
            doorways=doorways,
            windows=windows,
        )
        room_nodes.append(node)
        room_index[room_id] = node

    # ── Step 5: Parse asset SDFs (bbox always; mass/friction only if requested) ──
    sdf_paths = {o.name: o.sdf_path for o in dmd_result.objects}
    physics_map = build_physics_map(
        scene_dir,
        [o.name for o in dmd_result.objects],
        sdf_paths,
    )

    # ── Step 6: Build ObjectNodes ──────────────────────────────────────────────
    object_nodes: list[ObjectNode] = []
    object_index: dict[str, ObjectNode] = {}

    for raw_obj in dmd_result.objects:
        sem = extract_object_semantic(raw_obj.name, raw_obj.sdf_path)
        parent_frame = raw_obj.pose.parent_frame
        room_world_origin = room_origins.get(parent_frame, np.zeros(3))

        world_xyz, R = local_to_world(
            raw_obj.pose.translation,
            raw_obj.pose.rotation,
            room_world_origin,
        )

        phys = physics_map.get(raw_obj.name)

        node = ObjectNode(
            id=raw_obj.name,
            type=sem.object_type,
            room=sem.room,
            category=sem.category,
            world_xyz=_round_list(world_xyz.tolist(), 4),
            world_rotation=rotation_matrix_to_list(R),
            local_xyz=_round_list(raw_obj.pose.translation, 4),
            parent_frame=parent_frame,
            is_static=raw_obj.is_welded or sem.is_static,
            graspable=sem.graspable,
            supports_placement=sem.supports_placement,
            # bbox is always populated (needed for on-edge inference and path planning)
            bbox_extent=phys.bbox_extent if phys else None,
            bbox_center_local=phys.bbox_center_local if phys else None,
            # mass/friction only when explicitly requested
            mass_kg=phys.mass_kg if (phys and include_physics) else None,
            friction_mu=phys.friction_mu if (phys and include_physics) else None,
            sdf_path=raw_obj.sdf_path,
        )
        object_nodes.append(node)
        object_index[raw_obj.name] = node

    # ── Step 7: Assemble initial SceneGraph ────────────────────────────────────
    graph = SceneGraph(
        scene_id=scene_id,
        rooms=room_nodes,
        objects=object_nodes,
        _room_index=room_index,
        _object_index=object_index,
    )

    # ── Step 8: Infer edges ────────────────────────────────────────────────────
    rel_edges = infer_all_relations(graph, relation_config)
    accessible_edges = infer_accessible_edges(graph)
    graph.edges = rel_edges + accessible_edges

    return graph


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_doorways(geom: RoomGeometry, room_origin: np.ndarray) -> list[Doorway]:
    """Convert room-local DoorwayLocal entries to world-coordinate Doorway objects."""
    doorways: list[Doorway] = []
    for dw in geom.doorways:
        # Reconstruct 3D local centre from wall direction + position
        if dw.wall in ("north", "south"):
            lx, ly = dw.center_along, dw.wall_y
        else:  # east / west
            lx, ly = dw.wall_y, dw.center_along
        local_center = [lx, ly, 0.0]
        world_center = (room_origin + np.array(local_center)).tolist()

        doorways.append(Doorway(
            wall=dw.wall,
            local_center=_round_list(local_center, 4),
            world_center=_round_list(world_center, 4),
            width_m=dw.width_m,
        ))
    return doorways


def _build_windows(geom: RoomGeometry, room_origin: np.ndarray) -> list[Window]:
    """Convert room-local WindowLocal entries to world-coordinate Window objects."""
    windows: list[Window] = []
    for win in geom.windows:
        world_center = (room_origin + np.array(win.local_center)).tolist()
        windows.append(Window(
            name=win.name,
            wall=win.wall,
            local_center=_round_list(win.local_center, 4),
            world_center=_round_list(world_center, 4),
        ))
    return windows


def _round_list(lst, decimals: int) -> list:
    return [round(float(v), decimals) for v in lst]
