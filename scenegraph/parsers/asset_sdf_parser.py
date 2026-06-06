"""
Optional parser for individual asset SDF files.

Extracts physical properties (mass, friction) and geometry (bbox_extent,
bbox_center_local) to enrich ObjectNode fields.

Bounding-box strategy:
  SceneSmith asset SDFs use mesh-based collision (`.obj` convex hulls), not
  primitive <box> shapes.  The AABB is therefore computed by:
    1. Enumerating all <collision>/<geometry>/<mesh> elements in the SDF.
    2. Parsing vertex `v x y z` lines from every referenced .obj file.
    3. Applying the uniform <scale> factor declared in each <mesh> element.
    4. Taking the union AABB across all vertices from all collision meshes.

Only reads the first <link> encountered — SceneSmith assets are single-link models.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AssetPhysics:
    mass_kg: Optional[float]
    friction_mu: Optional[float]
    # Axis-aligned bounding box in the model's local frame (metres)
    bbox_extent: Optional[list[float]] = field(default=None)        # [dx, dy, dz]
    bbox_center_local: Optional[list[float]] = field(default=None)  # [cx, cy, cz]


def parse_asset_sdf(sdf_path: Path) -> AssetPhysics:
    """
    Parse mass, friction, and AABB from a single asset SDF file.

    Returns AssetPhysics with None values for any fields that are absent or
    whose source files cannot be read.
    """
    try:
        tree = ET.parse(sdf_path)
    except (ET.ParseError, FileNotFoundError):
        return AssetPhysics(mass_kg=None, friction_mu=None)

    root = tree.getroot()
    sdf_dir = sdf_path.parent

    mass_kg = _parse_mass(root)
    friction_mu = _parse_friction(root)
    bbox_extent, bbox_center_local = _parse_bbox(root, sdf_dir)

    return AssetPhysics(
        mass_kg=mass_kg,
        friction_mu=friction_mu,
        bbox_extent=bbox_extent,
        bbox_center_local=bbox_center_local,
    )


# ── Physics helpers ────────────────────────────────────────────────────────────

def _parse_mass(root: ET.Element) -> Optional[float]:
    mass_el = root.find(".//inertial/mass")
    if mass_el is not None and mass_el.text:
        try:
            return float(mass_el.text.strip())
        except ValueError:
            pass
    return None


def _parse_friction(root: ET.Element) -> Optional[float]:
    for tag in (".//friction/ode/mu", ".//friction/ode/mu2"):
        el = root.find(tag)
        if el is not None and el.text:
            try:
                return float(el.text.strip())
            except ValueError:
                pass
    return None


# ── Geometry / AABB helpers ────────────────────────────────────────────────────

def _parse_bbox(
    root: ET.Element, sdf_dir: Path
) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """
    Compute the axis-aligned bounding box from all collision mesh .obj files.

    Returns (bbox_extent, bbox_center_local) both as [x, y, z] float lists,
    or (None, None) if no vertices could be read.
    """
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for collision_el in root.findall(".//collision"):
        mesh_el = collision_el.find("geometry/mesh")
        if mesh_el is None:
            continue

        uri_el = mesh_el.find("uri")
        if uri_el is None or not uri_el.text:
            continue
        obj_path = sdf_dir / uri_el.text.strip()

        # Parse uniform scale (space-separated "sx sy sz", often all equal)
        scale = _parse_mesh_scale(mesh_el)

        verts = _read_obj_vertices(obj_path)
        for vx, vy, vz in verts:
            xs.append(vx * scale[0])
            ys.append(vy * scale[1])
            zs.append(vz * scale[2])

    if not xs:
        return None, None

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)

    extent = [round(xmax - xmin, 4), round(ymax - ymin, 4), round(zmax - zmin, 4)]
    center = [
        round((xmin + xmax) / 2, 4),
        round((ymin + ymax) / 2, 4),
        round((zmin + zmax) / 2, 4),
    ]
    return extent, center


def _parse_mesh_scale(mesh_el: ET.Element) -> tuple[float, float, float]:
    """Extract <scale> from a <mesh> element; default is (1, 1, 1)."""
    scale_el = mesh_el.find("scale")
    if scale_el is not None and scale_el.text:
        parts = scale_el.text.strip().split()
        if len(parts) == 3:
            try:
                return (float(parts[0]), float(parts[1]), float(parts[2]))
            except ValueError:
                pass
        elif len(parts) == 1:
            try:
                s = float(parts[0])
                return (s, s, s)
            except ValueError:
                pass
    return (1.0, 1.0, 1.0)


def _read_obj_vertices(obj_path: Path) -> list[tuple[float, float, float]]:
    """
    Parse vertex positions from a Wavefront OBJ file.

    Only reads lines starting with 'v ' (vertex positions).
    Returns an empty list if the file cannot be read.
    """
    verts: list[tuple[float, float, float]] = []
    try:
        with open(obj_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.startswith("v "):
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                    except ValueError:
                        pass
    except OSError:
        pass
    return verts


# ── Public map builder ─────────────────────────────────────────────────────────

def build_physics_map(
    scene_dir: Path,
    object_names: list[str],
    sdf_paths: dict[str, str],
) -> dict[str, AssetPhysics]:
    """
    Build a mapping from object name → AssetPhysics for all objects.

    Args:
        scene_dir:    Root directory of the scene (contains room_* directories).
        object_names: List of object IDs to look up.
        sdf_paths:    {object_name: package:// SDF path} from DMD parser.

    Returns:
        {object_name: AssetPhysics}
    """
    result: dict[str, AssetPhysics] = {}
    for obj_name in object_names:
        pkg_path = sdf_paths.get(obj_name, "")
        local_path = _resolve_package_path(pkg_path, scene_dir)
        if local_path is not None and local_path.exists():
            result[obj_name] = parse_asset_sdf(local_path)
        else:
            result[obj_name] = AssetPhysics(mass_kg=None, friction_mu=None)
    return result


def _resolve_package_path(package_path: str, scene_dir: Path) -> Optional[Path]:
    """
    Convert a Drake package:// path to an absolute filesystem path.

    SceneSmith convention:
      package://scene/<relative_path>
      → <scene_dir>/<relative_path>
    """
    prefix = "package://scene/"
    if not package_path.startswith(prefix):
        return None
    relative = package_path[len(prefix):]
    return scene_dir / relative
