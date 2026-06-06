"""
LLM-driven robot task planning demo.

Usage:
    python -m llm_demo \\
        --scene_graph out/scene_graph.json \\
        --start "2.7,0.7" \\
        --task "把桌上的咖啡杯拿到走廊的置物台上" \\
        --robot_diameter 0.4

Environment variable:
    REQUESTY_API_KEY  — API key for https://router.requesty.ai/v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _parse_xy(s: str) -> tuple[float, float]:
    parts = s.replace(",", " ").split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected 'x,y', got: {s!r}")
    return float(parts[0]), float(parts[1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m llm_demo",
        description="LLM-driven robot task planning demo.",
    )
    parser.add_argument("--scene_graph",    required=True, type=Path)
    parser.add_argument("--start",          required=True, type=_parse_xy, metavar="X,Y")
    parser.add_argument("--task",           required=True, type=str)
    parser.add_argument("--robot_diameter", type=float, default=0.4, metavar="METRES")
    parser.add_argument("--resolution",     type=float, default=0.05, metavar="METRES")
    parser.add_argument("--model",          type=str, default="openai/gpt-4o",
                        help="Requesty model name in 'provider/model' format (default: openai/gpt-4o)")
    parser.add_argument("--verbose", "-v",  action="store_true",
                        help="Print full LLM request/response")
    args = parser.parse_args(argv)

    # ── Imports ────────────────────────────────────────────────────────────────
    try:
        from openai import OpenAI
    except ImportError:
        print("Error: openai package not installed. Run: pip install openai",
              file=sys.stderr)
        return 1

    api_key = os.environ.get("REQUESTY_API_KEY")
    if not api_key:
        print("Error: REQUESTY_API_KEY environment variable not set.", file=sys.stderr)
        return 1

    from .context  import load_scene, build_context
    from .tools    import TOOLS, SYSTEM_PROMPT
    from .executor import execute_plan

    # ── Load scene ─────────────────────────────────────────────────────────────
    print(f"Loading scene graph: {args.scene_graph}")
    scene = load_scene(args.scene_graph)
    context_str = build_context(scene)

    if args.verbose:
        print(f"\n--- Scene context ({len(context_str)} chars) ---")
        print(context_str)
        print("---\n")

    # ── Call LLM ───────────────────────────────────────────────────────────────
    client = OpenAI(
        api_key=api_key,
        base_url="https://router.requesty.ai/v1",
    )

    user_message = (
        f"Scene:\n{context_str}\n\n"
        f"Robot start position: {list(args.start)}\n\n"
        f"Task: {args.task}"
    )

    print(f"\nTask: {args.task}")
    print(f"Start: {args.start}")
    print("\nCalling LLM...")

    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "plan_actions"}},
    )

    if args.verbose:
        print("\n--- Raw LLM response ---")
        print(response.model_dump_json(indent=2))
        print("---\n")

    # ── Parse tool call ────────────────────────────────────────────────────────
    message = response.choices[0].message
    if not message.tool_calls:
        print("Error: LLM did not call plan_actions.", file=sys.stderr)
        if message.content:
            print("LLM said:", message.content)
        return 1

    tool_call = message.tool_calls[0]
    try:
        plan = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as exc:
        print(f"Error: failed to parse LLM tool arguments: {exc}", file=sys.stderr)
        return 1

    reasoning = plan.get("reasoning", "")
    actions   = plan.get("actions", [])

    print(f"\n── LLM Reasoning ──────────────────────────────")
    print(reasoning)
    print(f"\n── Planned Actions ({len(actions)}) ────────────────────")
    for i, a in enumerate(actions, 1):
        print(f"  {i}. {_fmt_action(a)}")

    # ── Execute plan ───────────────────────────────────────────────────────────
    print(f"\n── Execution ──────────────────────────────────")
    results = execute_plan(
        actions        = actions,
        scene          = scene,
        start_xy       = args.start,
        robot_diameter = args.robot_diameter,
        resolution     = args.resolution,
    )

    total_dist = 0.0
    for i, res in enumerate(results, 1):
        status = "✓" if res.ok else "✗"
        print(f"\n  Step {i}: {_fmt_action(res.action)}  [{status}]")
        if not res.ok:
            print(f"    Error: {res.error}")
            break
        for cmd in res.commands:
            print(f"    {cmd}")
            if hasattr(cmd, "distance_m"):
                total_dist += cmd.distance_m
        if res.approach_xy:
            print(f"    → arrived at ({res.approach_xy[0]:.3f}, {res.approach_xy[1]:.3f})")

    if all(r.ok for r in results):
        print(f"\nPlan complete.  Total travel distance ≈ {total_dist:.2f} m")
        return 0
    else:
        return 1


def _fmt_action(a: dict) -> str:
    atype = a.get("type", "?")
    if atype == "navigation":
        return f"navigation({a.get('target', '?')})"
    if atype == "face":
        return f"face({a.get('angle_deg', '?')}°)"
    if atype == "pick_up":
        return f"pick_up({a.get('target', '?')})"
    if atype == "put_down_on":
        sid = a.get("surface_id")
        return f"put_down_on({sid})" if sid else "put_down()"
    return str(a)


if __name__ == "__main__":
    sys.exit(main())
