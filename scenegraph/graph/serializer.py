"""
SceneGraph serializers.

Provides two output formats:
  1. JSON        – structured, suitable for both LLM prompts and local algorithms
  2. Plain text  – compact human/LLM-readable summary (save_text)

Each object node in JSON includes a `yaw_deg` field (rotation around world Z-axis)
derived from the 3×3 rotation matrix, enabling collision-aware path planning without
needing to retain the full matrix.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import SceneGraph, RoomNode, ObjectNode, Edge, Doorway, Window
from ..core.transform import rotation_matrix_to_yaw_deg


# ── JSON ───────────────────────────────────────────────────────────────────────

def scene_graph_to_dict(graph: SceneGraph) -> dict:
    """
    Convert a SceneGraph to a plain Python dict suitable for JSON serialisation.

    The output is designed to be readable in an LLM prompt:
      - rotation matrices are omitted (verbose, rarely needed by LLMs)
      - world_xyz is kept as a compact 3-element list
      - edges are grouped by relation type for readability
    """
    rooms = [_room_to_dict(r) for r in graph.rooms]
    objects = [_object_to_dict(o) for o in graph.objects]

    return {
        "scene_id": graph.scene_id,
        "summary": _make_summary(graph),
        "rooms": rooms,
        "objects": objects,
        "edges": [e.to_dict() for e in graph.edges],
    }


def save_json(graph: SceneGraph, path: Path, indent: int = 2) -> None:
    """Serialise the scene graph to a JSON file."""
    data = scene_graph_to_dict(graph)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=indent),
        encoding="utf-8",
    )



# ── LLM-oriented summary text ─────────────────────────────────────────────────

def scene_graph_to_text(graph: SceneGraph) -> str:
    """
    Generate a compact natural-language summary of the scene graph
    suitable for injection into an LLM prompt.
    """
    lines: list[str] = []
    lines.append(f"Scene: {graph.scene_id}")
    lines.append(f"Rooms ({len(graph.rooms)}): " +
                 ", ".join(f"{r.label} ({r.size[0]:.1f}×{r.size[1]:.1f} m)"
                           for r in graph.rooms))

    # Room connectivity
    acc_edges = [e for e in graph.edges if e.relation == "accessible"]
    if acc_edges:
        seen: set[frozenset] = set()
        connections: list[str] = []
        for e in acc_edges:
            pair = frozenset([e.src, e.dst])
            if pair not in seen:
                seen.add(pair)
                w = e.properties.get("width_m", "?")
                connections.append(f"{e.src} ↔ {e.dst} (doorway {w} m)")
        lines.append("Room connections: " + "; ".join(connections))

    lines.append("")

    # Per-room object listing
    for room in graph.rooms:
        room_objs = graph.objects_in_room(room.id)
        manipulands = [o for o in room_objs if o.category == "manipuland"]
        furniture = [o for o in room_objs if o.category == "furniture"]
        lines.append(f"[{room.label}]")
        if furniture:
            lines.append("  Furniture: " + ", ".join(o.type for o in furniture))
        if manipulands:
            items = []
            for o in manipulands:
                wc = o.world_center
                loc = f"({wc[0]:.2f}, {wc[1]:.2f}, {wc[2]:.2f})"
                items.append(f"{o.id} @ {loc}")
            lines.append("  Manipulands: " + "; ".join(items))

    return "\n".join(lines)


def save_text(graph: SceneGraph, path: Path) -> None:
    """Save the natural-language scene summary to a text file."""
    Path(path).write_text(scene_graph_to_text(graph), encoding="utf-8")


# ── Private helpers ────────────────────────────────────────────────────────────

def _room_to_dict(room: RoomNode) -> dict:
    return {
        "id": room.id,
        "label": room.label,
        "world_origin_m": room.world_origin,
        "size_wdh_m": room.size,
        "floor_aabb": room.floor_aabb,
        "doorways": [
            {
                "wall": dw.wall,
                "world_center": dw.world_center,
                "width_m": dw.width_m,
            }
            for dw in room.doorways
        ],
        "windows": [
            {
                "name": win.name,
                "wall": win.wall,
                "world_center": win.world_center,
            }
            for win in room.windows
        ],
    }


def _object_to_dict(obj: ObjectNode) -> dict:
    d: dict[str, Any] = {
        "id": obj.id,
        "type": obj.type,
        "room": obj.room,
        "category": obj.category,
        "world_center_m": [round(v, 4) for v in obj.world_center],
        "yaw_deg": rotation_matrix_to_yaw_deg(obj.world_rotation),
        "is_static": obj.is_static,
        "graspable": obj.graspable,
        "supports_placement": obj.supports_placement,
    }
    if obj.mass_kg is not None:
        d["mass_kg"] = obj.mass_kg
    if obj.friction_mu is not None:
        d["friction_mu"] = obj.friction_mu
    if obj.bbox_extent is not None:
        d["bbox_extent_m"] = obj.bbox_extent
    return d


def _make_summary(graph: SceneGraph) -> dict:
    categories: dict[str, int] = {}
    for obj in graph.objects:
        categories[obj.category] = categories.get(obj.category, 0) + 1
    return {
        "n_rooms": len(graph.rooms),
        "n_objects": len(graph.objects),
        "n_edges": len(graph.edges),
        "objects_by_category": categories,
    }
