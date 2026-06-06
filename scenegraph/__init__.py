"""
scenegraph — SceneSmith simulation scene → structured scene graph parser.

Quick start:
    from scenegraph.graph.builder import build_scene_graph
    from scenegraph.graph.serializer import save_json, scene_graph_to_text

    graph = build_scene_graph("src/scene_047")
    save_json(graph, "scene_graph.json")
    print(scene_graph_to_text(graph))
"""
from .schema import RoomNode, ObjectNode, Edge, SceneGraph
from .graph.builder import build_scene_graph

__all__ = ["RoomNode", "ObjectNode", "Edge", "SceneGraph", "build_scene_graph"]
