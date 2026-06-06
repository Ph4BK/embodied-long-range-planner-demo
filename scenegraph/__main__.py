"""
SceneSmith → Scene Graph parser.

Usage:
    python -m scenegraph --scene_dir scene_047 --output_json out/scene_graph.json

Run with --help for all options.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scenegraph",
        description="Parse a SceneSmith simulation scene into a structured scene graph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic JSON output (bbox always included)
  python -m scenegraph --scene_dir scene_047 --output_json out/scene_graph.json

  # JSON + plain-text summary, also include mass/friction
  python -m scenegraph \\
      --scene_dir scene_047 \\
      --output_json out/scene_graph.json \\
      --output_text out/scene_graph.txt \\
      --include_physics

  # Use the non-welded DMD file (house.dmd.yaml with free_body_pose)
  python -m scenegraph --scene_dir scene_047 --dmd house.dmd.yaml \\
      --output_json out/scene_graph.json

  # Adjust spatial relation thresholds
  python -m scenegraph --scene_dir scene_047 \\
      --near_threshold 0.8 --on_z_tolerance 0.15 \\
      --output_json out/scene_graph.json
""",
    )

    # Input
    p.add_argument(
        "--scene_dir", required=True, type=Path,
        metavar="DIR",
        help="Root directory of the SceneSmith scene (e.g. scene_047)",
    )
    p.add_argument(
        "--scene_id", default=None,
        help="Override scene identifier (defaults to scene directory name)",
    )
    p.add_argument(
        "--dmd", default="house_furniture_welded.dmd.yaml",
        metavar="FILENAME",
        help="DMD YAML filename inside combined_house/ (default: house_furniture_welded.dmd.yaml)",
    )

    # Output
    p.add_argument("--output_json", type=Path, default=None, metavar="FILE",
                   help="Write scene graph as JSON to this file")
    p.add_argument("--output_text", type=Path, default=None, metavar="FILE",
                   help="Write LLM-friendly plain-text summary to this file")

    # Physics
    p.add_argument(
        "--include_physics", action="store_true",
        help="Also include mass and friction coefficients from asset SDF files "
             "(bbox is always parsed regardless of this flag)",
    )

    # Relation thresholds
    p.add_argument("--near_threshold", type=float, default=1.0, metavar="METRES",
                   help="Horizontal distance threshold for 'near' edges (default: 1.0 m)")
    p.add_argument("--on_z_tolerance", type=float, default=0.12, metavar="METRES",
                   help="Vertical tolerance for 'on' edge inference (default: 0.12 m)")
    p.add_argument("--on_xy_radius", type=float, default=1.5, metavar="METRES",
                   help="Horizontal radius for 'on' edge candidates (default: 1.5 m)")

    # Misc
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print detailed progress information")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # Validate inputs
    scene_dir = args.scene_dir
    if not scene_dir.exists():
        print(f"Error: scene_dir does not exist: {scene_dir}", file=sys.stderr)
        return 1

    dmd_path = scene_dir / "combined_house" / args.dmd
    if not dmd_path.exists():
        print(f"Error: DMD file not found: {dmd_path}", file=sys.stderr)
        return 1

    if not any([args.output_json, args.output_text]):
        print("Warning: no output file specified. Use --output_json / --output_text "
              "to save results.", file=sys.stderr)

    # Import here so argparse --help works even without dependencies installed
    from .graph.builder import build_scene_graph
    from .graph.serializer import save_json, save_text
    from .core.relations import RelationConfig

    rel_config = RelationConfig(
        near_threshold_m=args.near_threshold,
        on_z_tolerance_m=args.on_z_tolerance,
        on_xy_radius_m=args.on_xy_radius,
    )

    if args.verbose:
        print(f"Building scene graph from: {scene_dir}")
        print(f"  DMD file  : {args.dmd}")
        print(f"  Physics   : {'yes' if args.include_physics else 'no'}")

    t0 = time.perf_counter()

    graph = build_scene_graph(
        scene_dir=scene_dir,
        scene_id=args.scene_id,
        dmd_filename=args.dmd,
        include_physics=args.include_physics,
        relation_config=rel_config,
    )

    elapsed = time.perf_counter() - t0

    if args.verbose or True:
        print(f"Scene graph built in {elapsed:.2f}s")
        print(f"  Rooms   : {len(graph.rooms)}")
        print(f"  Objects : {len(graph.objects)}")
        print(f"  Edges   : {len(graph.edges)}")
        _print_edge_summary(graph)

    # Save outputs
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        save_json(graph, args.output_json)
        print(f"JSON written to: {args.output_json}")

    if args.output_text:
        args.output_text.parent.mkdir(parents=True, exist_ok=True)
        save_text(graph, args.output_text)
        print(f"Text summary written to: {args.output_text}")

    return 0


def _print_edge_summary(graph) -> None:
    from collections import Counter
    counts = Counter(e.relation for e in graph.edges)
    for relation, count in sorted(counts.items()):
        print(f"    {relation:<20} {count}")


if __name__ == "__main__":
    sys.exit(main())
