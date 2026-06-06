"""
Parser for Drake Model Directive (DMD) YAML files.

Handles both:
  - house_furniture_welded.dmd.yaml  (all objects use add_weld)
  - house.dmd.yaml                   (furniture uses default_free_body_pose)

Returns raw extraction results; coordinate transforms are done in core/transform.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


# ── YAML custom tag: !AngleAxis ────────────────────────────────────────────────

def _angle_axis_constructor(loader: yaml.Loader, node: yaml.MappingNode) -> dict:
    """Parse !AngleAxis {angle_deg: ..., axis: [...]} into a plain dict."""
    return loader.construct_mapping(node, deep=True)


# Register for all common Loader classes
for _loader_cls in (yaml.Loader, yaml.FullLoader, yaml.SafeLoader, yaml.UnsafeLoader):
    try:
        _loader_cls.add_constructor("!AngleAxis", _angle_axis_constructor)
    except Exception:
        pass


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class RoomFrame:
    """A room coordinate frame extracted from add_frame directives."""
    name: str           # "room_bedroom_frame"
    base_frame: str     # "house_frame"
    translation: list[float]   # [x, y, z] relative to base_frame


@dataclass
class AngleAxisRotation:
    angle_deg: float
    axis: list[float]   # unit vector [ax, ay, az]


@dataclass
class RawPose:
    """A 6-DoF pose from either add_weld X_PC or default_free_body_pose."""
    translation: list[float]        # [x, y, z]
    rotation: Optional[AngleAxisRotation]   # None → identity
    parent_frame: str               # room frame name


@dataclass
class RawObject:
    """All information extracted from a single add_model + its pose directive."""
    name: str           # "bedroom_coffee_mug_0"
    sdf_path: str       # "package://scene/room_bedroom/generated_assets/..."
    pose: RawPose
    is_welded: bool     # True = add_weld; False = default_free_body_pose


@dataclass
class DMDParseResult:
    """Output of parse_dmd_file()."""
    house_frame_translation: list[float]        # typically [0,0,0]
    room_frames: list[RoomFrame]
    objects: list[RawObject]


# ── Parser ─────────────────────────────────────────────────────────────────────

def parse_dmd_file(dmd_path: Path) -> DMDParseResult:
    """
    Parse a DMD YAML file and return structured extraction results.

    Supports both weld-only (house_furniture_welded.dmd.yaml) and
    mixed (house.dmd.yaml with default_free_body_pose) formats.
    """
    with open(dmd_path, "r", encoding="utf-8") as f:
        doc = yaml.load(f, Loader=yaml.FullLoader)

    directives: list[dict] = doc.get("directives", [])

    house_frame_translation = [0.0, 0.0, 0.0]
    room_frames: list[RoomFrame] = []
    objects: list[RawObject] = []

    # State
    pending_model_name: Optional[str] = None
    pending_model_path: Optional[str] = None

    for directive in directives:
        # ── add_frame ──────────────────────────────────────────────────────────
        if "add_frame" in directive:
            af = directive["add_frame"]
            name: str = af["name"]
            xpf = af.get("X_PF", {})
            translation = xpf.get("translation", [0.0, 0.0, 0.0])
            base_frame = xpf.get("base_frame", "world")

            if name == "house_frame":
                house_frame_translation = list(translation)
            elif name.endswith("_frame"):
                room_frames.append(RoomFrame(
                    name=name,
                    base_frame=base_frame,
                    translation=list(translation),
                ))

        # ── add_model ──────────────────────────────────────────────────────────
        elif "add_model" in directive:
            am = directive["add_model"]
            pending_model_name = am["name"]
            pending_model_path = am["file"]

        # ── add_weld ───────────────────────────────────────────────────────────
        elif "add_weld" in directive:
            aw = directive["add_weld"]
            child: str = aw.get("child", "")
            parent: str = aw.get("parent", "")

            # Only process welds that attach a model (child contains "::")
            # and we have a pending model that matches
            if "::" not in child:
                continue
            model_name_in_child = child.split("::")[0]
            if model_name_in_child != pending_model_name:
                continue

            # Skip room_geometry welds (they are structural, not objects)
            if pending_model_name and pending_model_name.startswith("room_geometry_"):
                pending_model_name = None
                pending_model_path = None
                continue

            xpc = aw.get("X_PC", {})
            translation = xpc.get("translation", [0.0, 0.0, 0.0])
            rotation_raw = xpc.get("rotation", None)
            rotation = _parse_rotation(rotation_raw)

            objects.append(RawObject(
                name=pending_model_name,
                sdf_path=pending_model_path or "",
                pose=RawPose(
                    translation=list(translation),
                    rotation=rotation,
                    parent_frame=parent,
                ),
                is_welded=True,
            ))
            pending_model_name = None
            pending_model_path = None

    # ── Second pass: handle house.dmd.yaml default_free_body_pose ─────────────
    # Re-parse looking for models whose pose was not consumed by a weld
    # (only needed for house.dmd.yaml, where furniture uses free_body_pose)
    if pending_model_name or _has_free_body_poses(directives):
        _extract_free_body_poses(directives, objects)

    return DMDParseResult(
        house_frame_translation=house_frame_translation,
        room_frames=room_frames,
        objects=objects,
    )


def _parse_rotation(raw) -> Optional[AngleAxisRotation]:
    """Convert a raw rotation value (dict or None) to AngleAxisRotation."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        angle = raw.get("angle_deg", 0.0)
        axis = raw.get("axis", [0.0, 0.0, 1.0])
        return AngleAxisRotation(angle_deg=float(angle), axis=list(axis))
    return None


def _has_free_body_poses(directives: list[dict]) -> bool:
    return any("add_model" in d and isinstance(d["add_model"], dict)
               and "default_free_body_pose" in d.get("add_model", {})
               for d in directives)


def _extract_free_body_poses(directives: list[dict], objects: list[RawObject]) -> None:
    """
    Handle add_model entries that carry default_free_body_pose inline
    (house.dmd.yaml format for furniture/manipuland).
    Skip models already captured via add_weld.
    """
    captured_names = {o.name for o in objects}

    # Also need room frame association: model name → room frame
    # We infer by looking at the nearest preceding room frame in the file
    last_room_frame: str = "world"

    for directive in directives:
        if "add_frame" in directive:
            name = directive["add_frame"]["name"]
            if name.endswith("_frame") and name != "house_frame":
                last_room_frame = name

        elif "add_model" in directive:
            am = directive["add_model"]
            model_name: str = am.get("name", "")
            sdf_path: str = am.get("file", "")

            if model_name in captured_names:
                continue
            if model_name.startswith("room_geometry_"):
                continue

            fbp = am.get("default_free_body_pose")
            if fbp is None:
                continue

            # default_free_body_pose structure:
            # {link_name: {base_frame: ..., translation: [...], rotation: !AngleAxis {...}}}
            for _link_name, pose_data in fbp.items():
                translation = pose_data.get("translation", [0.0, 0.0, 0.0])
                rotation = _parse_rotation(pose_data.get("rotation"))
                parent_frame = pose_data.get("base_frame", last_room_frame)

                objects.append(RawObject(
                    name=model_name,
                    sdf_path=sdf_path,
                    pose=RawPose(
                        translation=list(translation),
                        rotation=rotation,
                        parent_frame=parent_frame,
                    ),
                    is_welded=False,
                ))
                captured_names.add(model_name)
                break  # only take first link pose
