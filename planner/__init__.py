"""
Collision-aware 2-D path planner for SceneSmith scenes.

Usage:
    from planner.planner import load_scene, plan_path
    scene = load_scene("src/out/scene_graph.json")
    commands = plan_path(scene, start_xy=(1.8, 7.5), goal_xy=(1.8, 4.5),
                         robot_diameter=0.4)
"""
