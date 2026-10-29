"""CPU-only checks of frame conversions and the planner (no Habitat/CUDA needed). Run: python tests/test_logic.py"""
import os
import sys

import numpy as np
from networkx import Graph
from networkx.readwrite import json_graph

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import atlas_to_habitat, habitat_sensor_to_cam2world, habitat_to_atlas  # noqa: E402
from atlas_sim.planner import Explorer, TopoPlanner  # noqa: E402

# Frames: Habitat camera with identity rotation looks down Habitat -z, up = Habitat +y.
c2w = habitat_sensor_to_cam2world([1.0, 1.25, 2.0], [0, 0, 0, 1])
fwd, up = c2w[:3, 2], -c2w[:3, 1]                  # OpenCV: +z forward, -y up
assert np.allclose(up, [0, 0, 1]), up              # ATLAS world is z-up
assert np.allclose(fwd, habitat_to_atlas([0, 0, -1])), fwd
assert np.allclose(c2w[:3, 3], [1.0, -2.0, 1.25])
assert np.allclose(atlas_to_habitat(habitat_to_atlas([3, 4, 5])), [3, 4, 5])
assert np.isclose(np.linalg.det(c2w[:3, :3]), 1)

# Planner: two submaps; the far one holds a highly relevant region -> plan must end there.
g = Graph()
g.add_node("s0", pos=(0.0, 0.0), predicted=False, utility=0.0, frontier=False, relevancy=0.0)
g.add_node("s1", pos=(6.0, 0.0), predicted=False, utility=0.0, frontier=False, relevancy=0.0)
g.add_edge("s0", "s1")
g.add_node("r2", pos=("1.0", "1.0"), submap_id="s0", relevancy="0.1", predicted=False, utility=0.0, frontier=False)
g.add_node("r3", pos=("7.0", "1.5"), submap_id="s1", relevancy="0.9", predicted=False, utility=0.0, frontier=False)
g.add_node("l4", pos=("4.0", "-2.0"), local_region=True, relevancy="0.2", predicted=False, utility=0.0, frontier=False)
planner = TopoPlanner()
wps = planner.plan(json_graph.adjacency_data(g), (0.0, -4.0))
# ATLAS maximizes relevancy accumulated along the path, so it is a tour through regions incl. the best one.
assert wps and any(np.allclose(w, (7.0, 1.5)) for w in wps), wps
print("planner path:", [tuple(round(float(v), 2) for v in w) for w in wps])

# After visiting there, it's suppressed (3 m around visited positions) and drops out of the plan.
wps = planner.plan(json_graph.adjacency_data(g), (7.0, 1.0))
assert not any(np.allclose(w, (7.0, 1.5)) for w in wps), wps

# Explorer: picks the nearest unobserved candidate beyond min distance.
ex = Explorer(cell=0.25, min_goal_dist=1.0)
ex.observe(np.array([[x, y] for x in np.arange(0, 2, 0.1) for y in np.arange(0, 2, 0.1)]))
goal = ex.goal(np.array([[0.5, 0.5], [3.0, 0.0], [5.0, 5.0]]), (0.5, 0.5))
assert np.allclose(goal, [3.0, 0.0]), goal
print("all logic checks passed")
