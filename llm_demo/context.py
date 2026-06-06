"""
Build a compact scene-graph context string for the LLM.

Only the fields useful for high-level reasoning are included:
  - Object id, semantic type, room
  - graspable / supports_placement affordances
  - pos: [x, y] world position rounded to 1 decimal place (metres)
  - on: support object id when the object rests on a surface

Geometry details (bbox, yaw, rotation) are intentionally omitted —
the local planner handles all low-level spatial reasoning.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_scene(path: Path | str) -> dict:
    """Load and return a parsed scene_graph.json dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_context(scene: dict) -> str:
    """
    Return a compact JSON string describing the scene for the LLM prompt.

    Format:
      {
        "rooms": [{"id": "bedroom", "label": "Bedroom", "size_m": [4.5, 5.2]}],
        "objects": [
          {
            "id": "bedroom_coffee_mug_0",
            "type": "coffee_mug",
            "room": "bedroom",
            "graspable": true,
            "supports_placement": false,
            "pos": [0.4, 4.1],         // [x, y] world centre, metres
            "on": "bedroom_writing_desk_0"  // present only when object is on something
          },
          ...
        ]
      }
    """
    # Build on-edge lookup: object_id → support_id
    on_map: dict[str, str] = {}
    for edge in scene.get("edges", []):
        if edge["relation"] == "on":
            on_map[edge["src"]] = edge["dst"]

    rooms = [
        {
            "id": r["id"],
            "label": r["label"],
            "size_m": [round(r["size_wdh_m"][0], 1), round(r["size_wdh_m"][1], 1)],
        }
        for r in scene["rooms"]
    ]

    objects = []
    for o in scene["objects"]:
        # Skip non-interactive ceiling/wall fixtures that LLM doesn't need to know
        if o["category"] in ("ceiling_mounted",):
            continue

        wc = o["world_center_m"]
        entry: dict = {
            "id":                 o["id"],
            "type":               o["type"],
            "room":               o["room"],
            "graspable":          o["graspable"],
            "supports_placement": o["supports_placement"],
            "pos":                [round(wc[0], 1), round(wc[1], 1)],
        }
        if o["id"] in on_map:
            entry["on"] = on_map[o["id"]]

        objects.append(entry)

    return json.dumps({"rooms": rooms, "objects": objects},
                      ensure_ascii=False, separators=(",", ":"))
