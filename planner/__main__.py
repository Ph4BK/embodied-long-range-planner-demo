"""
Path planner CLI — three sub-commands.

Run from the src/ directory:

  # 1. plan: coordinate-to-coordinate path planning
  python -m planner plan --scene_graph out/scene_graph.json \
      --start "1.8,7.5" --goal "1.8,4.5" --robot_diameter 0.4

  # 2. approach: navigate to an object (computes approach point automatically)
  python -m planner approach --scene_graph out/scene_graph.json \
      --start "1.8,7.5" --target "bedroom_coffee_mug_0" --robot_diameter 0.4

  # 3. approach-point: inspect the computed approach coordinates only
  python -m planner approach-point --scene_graph out/scene_graph.json \
      --target "bedroom_coffee_mug_0" --robot_diameter 0.4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _parse_xy(s: str) -> tuple[float, float]:
    parts = s.replace(",", " ").split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Expected 'x,y' (two numbers separated by a comma), got: {s!r}"
        )
    return float(parts[0]), float(parts[1])


def _load(path: Path):
    from .planner import load_scene
    try:
        return load_scene(path)
    except FileNotFoundError:
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)


# ── Sub-command handlers ───────────────────────────────────────────────────────

def _cmd_plan(args) -> int:
    """Coordinate-to-coordinate path planning."""
    from .planner import plan_path, PlannerError
    from .grid    import build_grid

    scene = _load(args.scene_graph)

    if args.visualize:
        occ = build_grid(scene, robot_radius=args.robot_diameter / 2.0,
                         resolution=args.resolution)
        _print_ascii(occ, args.start, args.goal)

    try:
        commands = plan_path(
            scene_graph    = scene,
            start_xy       = args.start,
            goal_xy        = args.goal,
            robot_diameter = args.robot_diameter,
            resolution     = args.resolution,
        )
    except PlannerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = sum(c.distance_m for c in commands)
    print(f"Path found: {len(commands)} move(s),  total distance {total:.3f} m\n")
    for i, cmd in enumerate(commands, 1):
        print(f"  Move {i:>2}: {cmd}")
    return 0


def _cmd_approach(args) -> int:
    """Navigate to an object: auto-compute approach point then plan the path."""
    from .approach import get_approach_point, ApproachError
    from .commands import face_heading
    from .grid     import build_grid

    scene   = _load(args.scene_graph)
    obj_map = {o["id"]: o for o in scene["objects"]}

    try:
        xy, commands = get_approach_point(
            target_id      = args.target,
            scene_graph    = scene,
            robot_start    = args.start,
            robot_diameter = args.robot_diameter,
            resolution     = args.resolution,
        )
    except ApproachError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Final turn: face the target object's centre from the approach point
    target = obj_map.get(args.target)
    if target is not None:
        target_xy = (target["world_center_m"][0], target["world_center_m"][1])
        turn = face_heading(xy, target_xy)
    else:
        turn = None

    if args.visualize:
        occ = build_grid(scene, robot_radius=args.robot_diameter / 2.0,
                         resolution=args.resolution)
        _print_ascii(occ, args.start, xy)

    total = sum(c.distance_m for c in commands)
    n_moves = len(commands)
    print(f"Approach point: ({xy[0]:.3f}, {xy[1]:.3f})")
    print(f"Path: {n_moves} move(s),  total distance {total:.3f} m\n")
    for i, cmd in enumerate(commands, 1):
        print(f"  Move {i:>2}: {cmd}")
    if turn is not None:
        print(f"  Turn  : {turn}  (face {args.target})")
    return 0


def _cmd_approach_point(args) -> int:
    """Inspect the computed approach coordinates without path planning."""
    from .approach import _find_support, _perimeter_candidates, ApproachError
    from .grid     import build_grid

    scene   = _load(args.scene_graph)
    obj_map = {o["id"]: o for o in scene["objects"]}

    target = obj_map.get(args.target)
    if target is None:
        print(f"Error: object '{args.target}' not found in scene graph.", file=sys.stderr)
        return 1

    support = _find_support(args.target, scene, obj_map)
    anchor  = support if support is not None else target

    if anchor.get("bbox_extent_m") is None:
        print(f"Error: '{anchor['id']}' has no bbox_extent_m.", file=sys.stderr)
        return 1

    robot_radius = args.robot_diameter / 2.0
    occ = build_grid(scene, robot_radius=robot_radius, resolution=args.resolution)

    candidates = _perimeter_candidates(anchor, robot_radius, args.resolution)
    free = [p for p in candidates
            if occ.in_bounds(*occ.world_to_cell(*p))
            and not occ.is_obstacle(*occ.world_to_cell(*p))]

    target_xy = (target["world_center_m"][0], target["world_center_m"][1])
    free.sort(key=lambda p: ((p[0]-target_xy[0])**2 + (p[1]-target_xy[1])**2) ** 0.5)

    print(f"Target  : {args.target}")
    print(f"  world position : ({target_xy[0]:.3f}, {target_xy[1]:.3f})")
    if support:
        sx, sy = support["world_center_m"][:2]
        print(f"  support object : {support['id']}  ({sx:.3f}, {sy:.3f})")
    print(f"  anchor for approach : {anchor['id']}")
    print(f"  total candidates : {len(candidates)}")
    print(f"  obstacle-free    : {len(free)}")

    if not free:
        print("  -> No obstacle-free approach point found.")
        return 1

    print(f"\nObstacle-free approach candidates (sorted by dist to target):")
    for i, p in enumerate(free[:10], 1):      # show at most 10
        import math
        d = math.hypot(p[0] - target_xy[0], p[1] - target_xy[1])
        print(f"  [{i:>2}] ({p[0]:.3f}, {p[1]:.3f})   dist_to_target={d:.3f} m")
    if len(free) > 10:
        print(f"  ... ({len(free) - 10} more)")

    best = free[0]
    print(f"\nBest approach point: ({best[0]:.3f}, {best[1]:.3f})")
    return 0


# ── Entry point ────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m planner",
        description="Collision-aware 2-D path planner for SceneSmith scenes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # coordinate-to-coordinate path
  python -m planner plan --scene_graph out/scene_graph.json \\
      --start "1.8,7.5" --goal "1.5,5.0" --robot_diameter 0.4

  # navigate to an object (approach point computed automatically)
  python -m planner approach --scene_graph out/scene_graph.json \\
      --start "1.8,7.5" --target "bedroom_coffee_mug_0" --robot_diameter 0.4

  # inspect approach candidates only (no path planning)
  python -m planner approach-point --scene_graph out/scene_graph.json \\
      --target "bedroom_coffee_mug_0" --robot_diameter 0.4
""",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    # ── plan ──────────────────────────────────────────────────────────────────
    p_plan = sub.add_parser("plan",
        help="Plan a path between two (x,y) coordinates.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_plan.add_argument("--scene_graph",    required=True, type=Path)
    p_plan.add_argument("--start",          required=True, type=_parse_xy, metavar="X,Y")
    p_plan.add_argument("--goal",           required=True, type=_parse_xy, metavar="X,Y")
    p_plan.add_argument("--robot_diameter", required=True, type=float, metavar="METRES")
    p_plan.add_argument("--resolution",     type=float, default=0.05, metavar="METRES")
    p_plan.add_argument("--visualize",      action="store_true",
                        help="Print an ASCII map of the occupancy grid")

    # ── approach ──────────────────────────────────────────────────────────────
    p_app = sub.add_parser("approach",
        help="Navigate to an object (approach point computed automatically).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_app.add_argument("--scene_graph",    required=True, type=Path)
    p_app.add_argument("--start",          required=True, type=_parse_xy, metavar="X,Y",
                       help="Robot start position in metres, e.g. '1.8,7.5'")
    p_app.add_argument("--target",         required=True, type=str, metavar="OBJECT_ID",
                       help="Target object id, e.g. 'bedroom_coffee_mug_0'")
    p_app.add_argument("--robot_diameter", required=True, type=float, metavar="METRES")
    p_app.add_argument("--resolution",     type=float, default=0.05, metavar="METRES")
    p_app.add_argument("--visualize",      action="store_true",
                       help="Print an ASCII map of the occupancy grid")

    # ── approach-point ────────────────────────────────────────────────────────
    p_appt = sub.add_parser("approach-point",
        help="Show computed approach coordinates only (no path planning).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p_appt.add_argument("--scene_graph",    required=True, type=Path)
    p_appt.add_argument("--target",         required=True, type=str, metavar="OBJECT_ID",
                        help="Target object id, e.g. 'bedroom_coffee_mug_0'")
    p_appt.add_argument("--robot_diameter", required=True, type=float, metavar="METRES")
    p_appt.add_argument("--resolution",     type=float, default=0.05, metavar="METRES")

    args = parser.parse_args(argv)

    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "approach":
        return _cmd_approach(args)
    if args.command == "approach-point":
        return _cmd_approach_point(args)
    return 0


# ── ASCII visualiser ───────────────────────────────────────────────────────────

def _print_ascii(occ, start_xy, goal_xy) -> None:
    step = max(1, int(0.2 / occ.resolution))
    data = occ.data[::step, ::step]

    sr, sc = occ.world_to_cell(*start_xy)
    gr, gc = occ.world_to_cell(*goal_xy)
    sr //= step;  sc //= step
    gr //= step;  gc //= step

    rows, cols = data.shape
    lines = []
    for r in range(rows - 1, -1, -1):
        line = []
        for c in range(cols):
            if (r, c) == (sr, sc):
                line.append("S")
            elif (r, c) == (gr, gc):
                line.append("G")
            elif data[r, c]:
                line.append("█")
            else:
                line.append("·")
        lines.append("".join(line))

    print("Occupancy grid (█=obstacle, ·=free, S=start, G=goal):")
    print("\n".join(lines))
    print()


if __name__ == "__main__":
    sys.exit(main())
