"""
Extracts semantic information from SceneSmith file paths and object names.

All information is derived purely from naming conventions — no file I/O needed.

Path pattern:
  package://scene/room_{room}/generated_assets/{category}/sdf/{type}_{seed}/{type}.sdf

Object name pattern:
  {room_prefix}_{type}_{instance}
  e.g.  bedroom_coffee_mug_0,  walk_in_closet_wardrobe_2
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

VALID_CATEGORIES = {"furniture", "wall_mounted", "ceiling_mounted", "manipuland"}

ROOM_PREFIXES = {
    "bedroom": "bedroom",
    "hallway": "hallway",
    "walk_in_closet": "walk_in_closet",
}

# Human-readable labels
ROOM_LABELS = {
    "bedroom": "Bedroom",
    "hallway": "Hallway",
    "walk_in_closet": "Walk-in Closet",
}

# Seed suffix pattern at end of asset directory name: _<digits>
_SEED_RE = re.compile(r"_\d+$")

# Match room prefix in object id: room name may contain underscores
# We try longest prefix first (walk_in_closet before hallway/bedroom)
_ROOM_PREFIX_ORDER = ["walk_in_closet", "hallway", "bedroom"]


@dataclass
class ObjectSemantic:
    """Semantic attributes derived from a SceneSmith object name + SDF path."""
    room: str               # "bedroom" | "hallway" | "walk_in_closet"
    category: str           # "furniture" | "wall_mounted" | "ceiling_mounted" | "manipuland"
    object_type: str        # "coffee_mug", "bed", ...
    instance: int           # 0, 1, 2, ...
    graspable: bool
    supports_placement: bool
    is_static: bool


def extract_object_semantic(name: str, sdf_path: str) -> ObjectSemantic:
    """
    Derive semantic attributes from object name and SDF path.

    Args:
        name:     Object identifier, e.g. "bedroom_coffee_mug_0"
        sdf_path: Drake package path, e.g.
                  "package://scene/room_bedroom/generated_assets/manipuland/sdf/coffee_mug_1767846038/coffee_mug.sdf"
    """
    room = _extract_room(name, sdf_path)
    category = _extract_category(sdf_path)
    object_type = _extract_type(name, sdf_path)
    instance = _extract_instance(name)

    graspable = category == "manipuland"
    supports_placement = category == "furniture"
    is_static = category in ("wall_mounted", "ceiling_mounted")

    return ObjectSemantic(
        room=room,
        category=category,
        object_type=object_type,
        instance=instance,
        graspable=graspable,
        supports_placement=supports_placement,
        is_static=is_static,
    )


def room_label(room_id: str) -> str:
    """Return a human-readable room label."""
    return ROOM_LABELS.get(room_id, room_id.replace("_", " ").title())


# ── Private helpers ────────────────────────────────────────────────────────────

def _extract_room(name: str, sdf_path: str) -> str:
    # Primary: extract from package path  room_{room}/
    m = re.search(r"room_([a-z_]+)/generated_assets", sdf_path)
    if m:
        return m.group(1)

    # Fallback: object name prefix (longest match first)
    for prefix in _ROOM_PREFIX_ORDER:
        if name.startswith(prefix + "_"):
            return prefix

    return "unknown"


def _extract_category(sdf_path: str) -> str:
    # path: .../generated_assets/{category}/sdf/...
    m = re.search(r"generated_assets/([^/]+)/sdf", sdf_path)
    if m:
        cat = m.group(1)
        if cat in VALID_CATEGORIES:
            return cat
    return "unknown"


def _extract_type(name: str, sdf_path: str) -> str:
    # Primary: last component of sdf dir before .sdf, strip seed suffix
    # e.g. "coffee_mug_1767846038" → "coffee_mug"
    m = re.search(r"sdf/([^/]+)/[^/]+\.sdf", sdf_path)
    if m:
        dir_name = m.group(1)
        return _SEED_RE.sub("", dir_name)

    # Fallback: strip room prefix and trailing instance number from name
    for prefix in _ROOM_PREFIX_ORDER:
        if name.startswith(prefix + "_"):
            tail = name[len(prefix) + 1:]
            # remove trailing _N
            tail = re.sub(r"_\d+$", "", tail)
            return tail

    return name


def _extract_instance(name: str) -> int:
    m = re.search(r"_(\d+)$", name)
    if m:
        return int(m.group(1))
    return 0
