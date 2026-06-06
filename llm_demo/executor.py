"""
Execute a robot action sequence produced by the LLM.

Each action from plan_actions is dispatched to the local path planner.
Robot position is tracked between steps.

Execution result for each step is a StepResult with:
  - action      : the original action dict
  - commands    : list of MoveCommand / TurnCommand (empty for non-nav actions)
  - approach_xy : final (x, y) position after navigation (None for others)
  - ok          : True if step succeeded
  - error       : error message string if ok=False
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from planner.commands import MoveCommand, TurnCommand, face_heading
from planner.planner  import plan_path, PlannerError
from planner.approach import get_approach_point, ApproachError


@dataclass
class StepResult:
    action:      dict
    commands:    list = field(default_factory=list)
    approach_xy: Optional[tuple[float, float]] = None
    ok:          bool = True
    error:       str  = ""


def execute_plan(
    actions:        list[dict],
    scene:          dict,
    start_xy:       tuple[float, float],
    robot_diameter: float,
    resolution:     float = 0.05,
) -> list[StepResult]:
    """
    Execute the LLM action sequence, updating robot position after each step.

    Args:
        actions:        List of action dicts from plan_actions tool call.
        scene:          Parsed scene_graph.json dict.
        start_xy:       Initial robot (x, y) in metres.
        robot_diameter: Robot outer diameter in metres.
        resolution:     Planner grid resolution in metres.

    Returns:
        List of StepResult, one per action.
    """
    results: list[StepResult] = []
    current_xy = start_xy
    obj_map = {o["id"]: o for o in scene["objects"]}

    for action in actions:
        atype = action.get("type")

        # ── navigation ─────────────────────────────────────────────────────────
        if atype == "navigation":
            target = action.get("target", "")
            result = _exec_navigation(
                target, current_xy, scene, obj_map,
                robot_diameter, resolution, action,
            )
            if result.ok and result.approach_xy is not None:
                current_xy = result.approach_xy

        # ── face ───────────────────────────────────────────────────────────────
        elif atype == "face":
            angle = action.get("angle_deg")
            if angle is None:
                result = StepResult(action=action, ok=False,
                                    error="face action missing angle_deg")
            else:
                result = StepResult(
                    action=action,
                    commands=[TurnCommand(heading_deg=float(angle))],
                )

        # ── pick_up ────────────────────────────────────────────────────────────
        elif atype == "pick_up":
            obj_id = action.get("target", "")
            if obj_id not in obj_map:
                result = StepResult(action=action, ok=False,
                                    error=f"Object '{obj_id}' not found in scene.")
            else:
                result = StepResult(action=action)

        # ── put_down_on ────────────────────────────────────────────────────────
        elif atype == "put_down_on":
            surface_id = action.get("surface_id")
            if surface_id and surface_id not in obj_map:
                result = StepResult(action=action, ok=False,
                                    error=f"Surface '{surface_id}' not found in scene.")
            else:
                result = StepResult(action=action)

        else:
            result = StepResult(action=action, ok=False,
                                error=f"Unknown action type: {atype!r}")

        results.append(result)
        if not result.ok:
            break   # stop execution on first error

    return results


# ── Internal helpers ────────────────────────────────────────────────────────────

def _exec_navigation(
    target:         str,
    current_xy:     tuple[float, float],
    scene:          dict,
    obj_map:        dict,
    robot_diameter: float,
    resolution:     float,
    action:         dict,
) -> StepResult:
    """Handle a navigation action: object ID or 'x,y' coordinate string."""

    # ── Object ID navigation (approach + auto-turn) ───────────────────────────
    if target in obj_map:
        try:
            approach_xy, commands = get_approach_point(
                target_id      = target,
                scene_graph    = scene,
                robot_start    = current_xy,
                robot_diameter = robot_diameter,
                resolution     = resolution,
            )
        except ApproachError as exc:
            return StepResult(action=action, ok=False, error=str(exc))

        # Append turn-to-face command
        tgt_obj = obj_map[target]
        target_xy = (tgt_obj["world_center_m"][0], tgt_obj["world_center_m"][1])
        turn = face_heading(approach_xy, target_xy)
        return StepResult(
            action=action,
            commands=list(commands) + [turn],
            approach_xy=approach_xy,
        )

    # ── Coordinate navigation ("x,y") ────────────────────────────────────────
    try:
        parts = target.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError
        goal_xy = (float(parts[0]), float(parts[1]))
    except (ValueError, AttributeError):
        return StepResult(
            action=action, ok=False,
            error=f"navigation target {target!r} is neither a known object ID "
                  "nor a valid 'x,y' coordinate string.",
        )

    try:
        commands = plan_path(
            scene_graph    = scene,
            start_xy       = current_xy,
            goal_xy        = goal_xy,
            robot_diameter = robot_diameter,
            resolution     = resolution,
        )
    except PlannerError as exc:
        return StepResult(action=action, ok=False, error=str(exc))

    return StepResult(
        action=action,
        commands=list(commands),
        approach_xy=goal_xy,
    )
