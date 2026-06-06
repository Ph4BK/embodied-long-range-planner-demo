"""
OpenAI function-calling schema for robot action planning.

A single tool `plan_actions` is defined.  The LLM calls it once with an
ordered list of actions.  Using one tool (rather than parallel calls) preserves
execution order unambiguously.

Action types
------------
navigation
    target : str
        Object ID  → robot navigates to an auto-computed approach point and
                     automatically turns to face the object on arrival.
        "x,y"      → robot navigates to the exact coordinates (no auto-turn).
        Prefer object IDs unless precise coordinates are essential.

face
    angle_deg : float
        Absolute compass heading to face (0 = north / +Y, 90 = east / +X,
        clockwise).  Use when the desired orientation is known precisely.

pick_up
    object_id : str
        ID of the object to grasp.  The robot must already be at an approach
        position next to the object.

put_down_on
    surface_id : str | null
        ID of the surface object to place the held item on.
        Omit (or set to null) to place the item on the floor / current surface.
"""

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "plan_actions",
            "description": (
                "Output the complete, ordered sequence of actions the robot should "
                "execute to accomplish the task.  Call this tool exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "description": "Ordered list of atomic robot actions.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["navigation", "face", "pick_up", "put_down_on"],
                                    "description": "Action type.",
                                },
                                "target": {
                                    "type": "string",
                                    "description": (
                                        "navigation: object ID or 'x,y' coordinates.  "
                                        "pick_up: object ID to grasp.  "
                                        "Unused for face / put_down_on."
                                    ),
                                },
                                "angle_deg": {
                                    "type": "number",
                                    "description": (
                                        "face only: absolute compass heading in degrees "
                                        "(0=north, 90=east, clockwise)."
                                    ),
                                },
                                "surface_id": {
                                    "type": ["string", "null"],
                                    "description": (
                                        "put_down_on only: ID of the target surface object. "
                                        "Null to place on the floor."
                                    ),
                                },
                            },
                            "required": ["type"],
                        },
                    },
                    "reasoning": {
                        "type": "string",
                        "description": (
                            "Brief explanation of the plan (shown to the user). "
                            "Include which objects are relevant and why."
                        ),
                    },
                },
                "required": ["actions", "reasoning"],
            },
        },
    }
]

SYSTEM_PROMPT = """\
You are a robot task planner.  You will be given:
  1. A scene description (rooms and objects with positions).
  2. The robot's current position as [x, y] in metres.
  3. A natural-language task to accomplish.

Your job is to call `plan_actions` with a minimal, correct sequence of actions.

Guidelines:
- Use `navigation` with an object ID when you want the robot to approach and \
face that object (recommended for picking up or interacting with objects).
- Use `navigation` with "x,y" coordinates only when a specific position matters \
and no object ID applies.
- Use `face` when the robot needs to orient toward a direction not tied to an object.
- Use `pick_up` after navigating next to the target object.
- Use `put_down_on` after navigating next to the destination surface.
- The robot can only hold one object at a time.
- Do not include unnecessary actions.
"""
