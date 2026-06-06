"""
Spatial relation inference for the SceneSmith scene graph.

Infers edges between objects and rooms based on geometric reasoning.
All thresholds are configurable via the RelationConfig dataclass.

Edge types produced:
  in_room(object → room)       object lies within room's floor AABB
  on(object → surface_object)  object rests on top of a furniture surface
  near(object → object)        objects within horizontal distance threshold
  accessible(room → room)      rooms share a doorway (added by builder)
  affords_grasp(object → -)    manipulands (property edge, dst = object itself)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..schema import Edge, ObjectNode, RoomNode, SceneGraph


@dataclass
class RelationConfig:
    """Tunable thresholds for spatial relation inference."""
    # on: object considered "on" a surface if z-delta within this range
    on_z_tolerance_m: float = 0.12    # vertical proximity to surface top
    on_xy_radius_m: float = 1.5       # horizontal radius to associate with a surface

    # near: horizontal distance threshold (XY plane)
    near_threshold_m: float = 1.0

    # Minimum z-height to be considered "on" something (not just on the floor)
    on_min_surface_z: float = 0.2

    # Furniture surface height fallback (metres), used only when bbox is unavailable
    default_surface_height_m: float = 0.7

    # Extra XY margin when testing whether an object lies within a surface's footprint.
    # A generous value covers small bbox inaccuracies and overhanging objects.
    on_footprint_margin_m: float = 0.25


def infer_all_relations(graph: SceneGraph, config: RelationConfig | None = None) -> list[Edge]:
    """
    Infer all spatial relation edges for the given scene graph.

    Returns a list of Edge objects (caller should add them to graph.edges).
    """
    if config is None:
        config = RelationConfig()

    edges: list[Edge] = []

    edges.extend(_infer_in_room(graph))
    edges.extend(_infer_on(graph, config))
    edges.extend(_infer_near(graph, config))
    edges.extend(_infer_affordances(graph))

    return edges


# ── in_room ────────────────────────────────────────────────────────────────────

def _infer_in_room(graph: SceneGraph) -> list[Edge]:
    """
    Connect each object to the room whose floor AABB contains it.

    Adds: in_room(object → room)
    """
    edges: list[Edge] = []
    for obj in graph.objects:
        wc = obj.world_center
        wx, wy = wc[0], wc[1]
        # Try primary room from semantic extraction first (fast path)
        primary = graph.get_room(obj.room)
        if primary and primary.contains_point_xy(wx, wy):
            edges.append(Edge(src=obj.id, dst=primary.id, relation="in_room"))
            continue
        # Geometric fallback — useful if pose puts object slightly outside its nominal room
        matched = False
        for room in graph.rooms:
            if room.contains_point_xy(wx, wy):
                edges.append(Edge(src=obj.id, dst=room.id, relation="in_room"))
                matched = True
                break
        if not matched:
            # Assign to closest room by centroid distance
            closest = _closest_room(wx, wy, graph.rooms)
            if closest:
                edges.append(Edge(
                    src=obj.id,
                    dst=closest.id,
                    relation="in_room",
                    properties={"note": "assigned_by_proximity"},
                ))
    return edges


# ── on ─────────────────────────────────────────────────────────────────────────

def _infer_on(graph: SceneGraph, config: RelationConfig) -> list[Edge]:
    """
    Identify objects resting on top of furniture surfaces.

    Strategy:
      - Candidate surfaces: furniture objects with supports_placement=True
      - For each manipuland or furniture object with z > on_min_surface_z:
          find the furniture piece F such that:
            1. Same room
            2. dist_xy(obj, F) < on_xy_radius_m
            3. F.world_z < obj.world_z  (surface is below the object)
            4. (obj.world_z - F.world_z) within on_z_tolerance_m of an
               estimated surface top height

    Adds: on(object → furniture)
    """
    edges: list[Edge] = []
    surfaces = [o for o in graph.objects if o.supports_placement]
    candidates = [o for o in graph.objects
                  if o.world_xyz[2] > config.on_min_surface_z
                  and o.category in ("manipuland", "furniture")]

    for obj in candidates:
        best = _find_best_surface(obj, surfaces, config)
        if best is not None:
            edges.append(Edge(
                src=obj.id,
                dst=best.id,
                relation="on",
                properties={
                    "delta_z_m": round(obj.world_center[2] - best.world_center[2], 3),
                    "dist_xy_m": round(_dist_xy(obj, best), 3),
                },
            ))
    return edges


def _find_best_surface(
    obj: ObjectNode,
    surfaces: list[ObjectNode],
    config: RelationConfig,
) -> ObjectNode | None:
    """Return the furniture piece most likely supporting `obj`, or None.

    Surface-top estimation priority:
      1. bbox_center_local[2] + bbox_extent[2]/2  (most accurate)
      2. bbox_extent[2]                            (when center_local unavailable)
      3. default_surface_height_m                  (pure fallback)

    Scoring: lower is better.
      score = dxy + 2*dz + footprint_penalty
      footprint_penalty = 1.0 when obj XY lies outside the surface's rotated
                          rectangle footprint (soft penalty, not a hard filter).
    """
    best: ObjectNode | None = None
    best_score = float("inf")

    oz = obj.world_center[2]

    for surf in surfaces:
        if surf.id == obj.id:
            continue
        if surf.room != obj.room:
            continue

        dxy = _dist_xy(obj, surf)
        if dxy > config.on_xy_radius_m:
            continue

        sz = surf.world_center[2]
        if sz >= oz:
            continue  # surface must be below object

        # Estimate the height of the surface top using actual bbox when available.
        # world_center[2] is already the geometric centre of the bbox, so the top
        # is simply centre_z + half_height.
        if surf.bbox_extent is not None:
            estimated_top = sz + surf.bbox_extent[2] / 2.0
        else:
            estimated_top = sz + config.default_surface_height_m

        dz = abs(oz - estimated_top)
        if dz >= config.on_z_tolerance_m:
            continue

        # Prefer surfaces whose horizontal footprint contains the object
        in_fp = _xy_in_footprint(obj, surf, margin=config.on_footprint_margin_m)
        footprint_penalty = 0.0 if in_fp else 1.0

        score = dxy + 2.0 * dz + footprint_penalty
        if score < best_score:
            best_score = score
            best = surf

    return best


def _xy_in_footprint(obj: ObjectNode, surf: ObjectNode, margin: float = 0.25) -> bool:
    """Return True if obj's XY position lies within surf's rotated rectangle footprint.

    Uses the surface's rotation matrix (R maps local→world) to transform the
    relative vector into the surface-local frame, then checks against half-extents.
    A margin is added to tolerate bbox inaccuracies and overhanging objects.
    """
    if surf.bbox_extent is None:
        return False

    R = surf.world_rotation
    # surf.world_center already accounts for bbox_center_local
    cx, cy = surf.world_center[0], surf.world_center[1]

    rel_x = obj.world_center[0] - cx
    rel_y = obj.world_center[1] - cy

    # Rotate into surface-local frame: R^T maps world→local
    local_x = R[0][0] * rel_x + R[1][0] * rel_y
    local_y = R[0][1] * rel_x + R[1][1] * rel_y

    hx = surf.bbox_extent[0] / 2.0 + margin
    hy = surf.bbox_extent[1] / 2.0 + margin
    return abs(local_x) <= hx and abs(local_y) <= hy


# ── near (MST-pruned) ─────────────────────────────────────────────────────────

def _infer_near(graph: SceneGraph, config: RelationConfig) -> list[Edge]:
    """
    Create near edges using a per-room Minimum Spanning Tree (MST).

    ConceptGraphs (Gu et al., 2023) prunes a dense pairwise proximity graph
    via an MST to keep only the most informative O(N) proximity edges rather
    than the O(N²) full set.  We apply the same strategy per room:

      1. Build a complete weighted graph over all objects in the room,
         with edge weight = XY Euclidean distance.
      2. Compute the MST (Kruskal/Prim via NetworkX).
      3. Optionally drop MST edges whose distance exceeds near_threshold_m
         (avoids linking objects across a large room that happen to be the
         nearest available pair but are still semantically far apart).

    Result: at most (N_room - 1) undirected near edges per room, emitted
    as two directed edges (A→B and B→A) for consistency with the rest of
    the graph.
    """
    try:
        import networkx as nx
    except ImportError as e:
        raise ImportError(
            "networkx is required for MST-pruned near edges. "
            "Install it with: pip install networkx"
        ) from e

    # Group objects by room
    by_room: dict[str, list[ObjectNode]] = {}
    for obj in graph.objects:
        by_room.setdefault(obj.room, []).append(obj)

    edges: list[Edge] = []

    for room_id, objs in by_room.items():
        if len(objs) < 2:
            continue

        # Build complete undirected weighted graph for this room
        G = nx.Graph()
        for obj in objs:
            G.add_node(obj.id)

        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                d = _dist_xy(objs[i], objs[j])
                G.add_edge(objs[i].id, objs[j].id, weight=d)

        # MST gives exactly (N-1) edges — the minimal spanning backbone
        mst = nx.minimum_spanning_tree(G, weight="weight")

        for u, v, data in mst.edges(data=True):
            d = data["weight"]
            # Optionally prune MST edges that are too distant to be meaningful
            if d > config.near_threshold_m:
                continue
            props = {"dist_xy_m": round(d, 3)}
            edges.append(Edge(src=u, dst=v, relation="near", properties=props))
            edges.append(Edge(src=v, dst=u, relation="near", properties=props))

    return edges


# ── accessible ────────────────────────────────────────────────────────────────

def infer_accessible_edges(graph: SceneGraph) -> list[Edge]:
    """
    Create accessible(room_A → room_B) edges based on shared doorways.

    Called separately because it requires the room's doorway world positions,
    which are computed by the builder after room geometry is loaded.

    Algorithm:
      For each pair of rooms, check if any doorway in room_A world-aligns
      (XY distance < 0.15 m) with a doorway in room_B.
    """
    edges: list[Edge] = []
    rooms = graph.rooms
    ALIGN_TOL = 0.15  # metres

    for i, room_a in enumerate(rooms):
        for j, room_b in enumerate(rooms):
            if j <= i:
                continue
            for dwa in room_a.doorways:
                for dwb in room_b.doorways:
                    dx = dwa.world_center[0] - dwb.world_center[0]
                    dy = dwa.world_center[1] - dwb.world_center[1]
                    dist = math.sqrt(dx * dx + dy * dy)
                    if dist < ALIGN_TOL:
                        props = {
                            "doorway_world_xyz": [
                                round((dwa.world_center[0] + dwb.world_center[0]) / 2, 3),
                                round((dwa.world_center[1] + dwb.world_center[1]) / 2, 3),
                                0.0,
                            ],
                            "width_m": round((dwa.width_m + dwb.width_m) / 2, 3),
                        }
                        edges.append(Edge(src=room_a.id, dst=room_b.id,
                                         relation="accessible", properties=props))
                        edges.append(Edge(src=room_b.id, dst=room_a.id,
                                         relation="accessible", properties=props))

    return edges


# ── affordances ────────────────────────────────────────────────────────────────

def _infer_affordances(graph: SceneGraph) -> list[Edge]:
    """
    Add affordance self-edges:
      affords_grasp(manipuland → manipuland)   — marks it as a grasp target
      affords_support(furniture → furniture)   — marks it as a placement surface
    """
    edges: list[Edge] = []
    for obj in graph.objects:
        if obj.graspable:
            edges.append(Edge(
                src=obj.id,
                dst=obj.id,
                relation="affords_grasp",
                properties={"mass_kg": obj.mass_kg},
            ))
        if obj.supports_placement:
            edges.append(Edge(src=obj.id, dst=obj.id, relation="affords_support"))
    return edges


# ── Utilities ──────────────────────────────────────────────────────────────────

def _dist_xy(a: ObjectNode, b: ObjectNode) -> float:
    dx = a.world_center[0] - b.world_center[0]
    dy = a.world_center[1] - b.world_center[1]
    return math.sqrt(dx * dx + dy * dy)


def _closest_room(wx: float, wy: float, rooms: list[RoomNode]) -> RoomNode | None:
    best: RoomNode | None = None
    best_d = float("inf")
    for room in rooms:
        ox, oy = room.world_origin[0], room.world_origin[1]
        d = math.sqrt((wx - ox) ** 2 + (wy - oy) ** 2)
        if d < best_d:
            best_d = d
            best = room
    return best
