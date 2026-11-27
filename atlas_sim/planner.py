"""ATLAS hierarchical semantic planner without ROS, plus an exploration fallback.

`TopoPlanner` is a port of atlasnav's `TopoTree` (active_3dgs/src/core/topological_graph.py): level 0 plans over
submap nodes, level 1 over region nodes inside the chosen submaps, maximizing accumulated task relevancy under a
travel budget. Changes from upstream are marked "PORT:" (ROS tf lookup -> position argument; no RViz markers).

`Explorer` is new (docs/engineering_log.md, A8): upstream has no exploration term, so with nothing relevant in view
the agent would just wander to an arbitrary node. We go to the nearest unobserved navigable point instead.
"""
import heapq

import networkx as nx
import numpy as np
from networkx.readwrite import json_graph


class TopoPlanner:
    def __init__(self, budget=5000.0, wire_dist=10.0, relevancy_suppression=3.0):
        self.budget, self.wire_dist, self.relevancy_suppression = budget, wire_dist, relevancy_suppression
        self.num_levels = 2
        self.odom_history = None
        self.graph = nx.Graph()

    def reset_history(self):
        """New task: forget where we've been (upstream does this in set_task_cb)."""
        self.odom_history = None

    def plan(self, json_data, position_xy):
        """Returns a list of (x, y) waypoints ending at the most task-relevant reachable region, or [] if none."""
        self.position = np.asarray(position_xy, dtype=np.float32)
        self.odom_history = self.position[None] if self.odom_history is None else np.vstack([self.odom_history, self.position])
        self._load_graph(json_data)
        self.planning_graph = [nx.Graph() for _ in range(self.num_levels)]
        self._make_graphs()
        path, waypoints = None, []
        for level in range(self.num_levels):
            if len(self.planning_graph[level].nodes) < 1:
                break
            path = self._plan_level(level, path)
            waypoints = [tuple(self.planning_graph[level].nodes[n]["pos"][:2]) for n in path]
        # Only the start node -> nothing relevant to go to.
        return waypoints[1:] if waypoints and len(waypoints) > 1 else []

    # --- upstream logic -------------------------------------------------------------------
    def _load_graph(self, json_data):
        self.graph = json_graph.adjacency_graph(json_data)
        for node, data in self.graph.nodes(data=True):
            for k in list(data.keys()):
                if isinstance(data[k], str) and k != "submap_id":
                    data[k] = float(data[k])
                if k == "pos":
                    data[k] = np.array(data[k]).astype(np.float32)
        for node, data in self.graph.nodes(data=True):   # region relevancy adds up into its submap
            if node[0] == "r" and data["submap_id"] in self.graph.nodes:
                self.graph.nodes[data["submap_id"]]["relevancy"] += data["relevancy"]

    def _add_start(self, level):
        # PORT: upstream looked up the robot pose through ROS tf here.
        self.planning_graph[level].add_node("x0", pos=self.position, utility=0.0, submap_id="x0")

    def _make_graphs(self):
        for i in range(self.num_levels):
            g = self.planning_graph[i]
            for node, data in self.graph.nodes(data=True):
                d = np.linalg.norm(np.asarray(data["pos"]).reshape(1, 2) - self.odom_history.reshape(-1, 2), axis=1)
                if np.min(d) < self.relevancy_suppression:   # already visited around here
                    continue
                if node[0] == "s" and i == 0:
                    g.add_node(node, pos=data["pos"], utility=data["relevancy"], submap_id=node)
                if node[0] == "r" and i == 1:
                    g.add_node(node, pos=data["pos"], utility=data["relevancy"], submap_id=data["submap_id"])
                if node[0] == "l" and i == 1:
                    g.add_node(node, pos=data["pos"], utility=data["relevancy"], submap_id="x0")
            self._wire(i)
            self._add_start(i)
            self._wire_closest(i)

    def _cost(self, g, a, b):
        return float(np.linalg.norm(np.asarray(g.nodes[a]["pos"]) - np.asarray(g.nodes[b]["pos"])))

    def _wire(self, level):
        g = self.planning_graph[level]
        nodes = list(g.nodes)
        if level == 1:   # connect each pair of submap clusters through their closest nodes
            by_sub = {}
            for n, d in g.nodes(data=True):
                by_sub.setdefault(d["submap_id"], []).append(n)
            subs = list(by_sub)
            for a in range(len(subs)):
                for b in range(a + 1, len(subs)):
                    pairs = [(self._cost(g, u, v), u, v) for u in by_sub[subs[a]] for v in by_sub[subs[b]]]
                    if pairs:
                        _, u, v = min(pairs)
                        g.add_edge(u, v)
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                if self._cost(g, nodes[a], nodes[b]) <= self.wire_dist:
                    g.add_edge(nodes[a], nodes[b])

    def _wire_closest(self, level):
        g = self.planning_graph[level]
        others = [n for n in g.nodes if n != "x0"]
        if others:
            g.add_edge("x0", min(others, key=lambda n: self._cost(g, "x0", n)))

    def _plan_level(self, level, valid):
        _, utilities, paths = self._dijkstra("x0", level, valid)
        best = max(utilities, key=utilities.get)
        return paths[best]

    def _dijkstra(self, start, level, valid):
        g = self.planning_graph[level]
        distances = {n: 0.0 for n in g}
        utilities = {n: 0.0 for n in g}
        paths = {n: [start] for n in g}
        queue = [(0.0, 0.0, start)]
        while queue:
            cur_u, cur_d, cur = heapq.heappop(queue)
            if valid is not None and g.nodes[cur]["submap_id"] not in valid:
                continue
            for nb in g[cur]:
                if nb in paths[cur]:
                    continue
                dist = cur_d + self._cost(g, cur, nb)
                util = -cur_u + g.nodes[nb]["utility"]
                if dist >= self.budget:
                    continue
                if util >= utilities[nb]:
                    utilities[nb], distances[nb] = util, dist
                    paths[nb] = paths[cur] + [nb]
                    heapq.heappush(queue, (-util, dist, nb))
        return distances, utilities, paths


class Explorer:
    """Nearest-unobserved-navigable-point exploration on a 2D observed-cells grid (ATLAS world x, y)."""

    def __init__(self, cell=0.25, min_goal_dist=1.0):
        self.cell, self.min_goal_dist = cell, min_goal_dist
        self.observed = set()
        self.failed = []
        self.reached = []      # explore goals the robot got to (ATLAS planner only): excluded at 0.5 m, not 0.75 (A83)

    def observe(self, points_xy):
        cells = np.floor(np.asarray(points_xy) / self.cell).astype(np.int64)
        self.observed.update(map(tuple, np.unique(cells, axis=0)))

    def coverage_cells(self):
        return len(self.observed)

    def goal_frontier(self, frontiers_xy, position_xy):
        """Closest frontier of the robot's OWN map (no simulator knowledge) farther than min_goal_dist, not failed."""
        if frontiers_xy is None or len(frontiers_xy) == 0:
            return None
        c = np.asarray(frontiers_xy, float)
        d = np.linalg.norm(c - np.asarray(position_xy), axis=1)
        ok = self.usable(c, position_xy)
        return c[ok][np.argmin(d[ok])] if ok.any() else None

    def usable(self, c, position_xy):
        ok = np.linalg.norm(c - np.asarray(position_xy), axis=1) > self.min_goal_dist
        for f in self.failed:
            ok &= np.linalg.norm(c - f, axis=1) > 0.75
        for f in self.reached:
            ok &= np.linalg.norm(c - f, axis=1) > 0.5
        return ok

    def goal(self, candidates_xy, position_xy):
        """Closest candidate whose cell (and neighbours) are unobserved; None when everything is explored."""
        c = np.asarray(candidates_xy)
        cells = np.floor(c / self.cell).astype(np.int64)
        unseen = np.array([sum((cx + dx, cy + dy) in self.observed for dx in (-1, 0, 1) for dy in (-1, 0, 1)) < 3
                           for cx, cy in cells])
        d = np.linalg.norm(c - np.asarray(position_xy), axis=1)
        ok = unseen & (d > self.min_goal_dist)
        for f in self.failed:
            ok &= np.linalg.norm(c - f, axis=1) > 0.5
        return c[ok][np.argmin(d[ok])] if ok.any() else None
