"""ATLAS's own local planner in Habitat: motion-primitive A* on the robot's Gaussian map (no navmesh knowledge).

Upstream: mpl_py (github.com/tyuezhan/mpl_py, vendored in third_party/mpl_py), the local planner submodule of
atlasnav. What is the paper's and what is ours:

  paper / upstream code (unchanged, vendored):
    - unicycle motion primitives, A* (GraphSearch.Astar), heuristic, plan time limit   (mpl/*.py)
    - collision rule: a trajectory point collides with a Gaussian if their distance < 3 * radius + robot radius;
      a primitive is rejected if the count exceeds collision_tol                         (mpl/map_util.py)
    - parameters from atlasnav/active_3dgs/config/local_planner.yaml: v_max 0.9, yaw_max 0.9, num_discretization 1
      (15 controls), dt 1.0, plan_t_max 0.3, goal_tolerance 0.5, collision_tol 0, robot_size 1.2, horizon 3 m
    - local goal: first path node farther than the horizon (planner_ros.get_local_goal, along_path False)
  ours (Habitat glue; stated as deviations):
    - "ground" Gaussians (upstream: more than height_filter = 0.2 m below the CAMERA, a Jackal-height ZED) are those
      below floor + ground_band (0.15 m): with our 1.25 m camera, the upstream rule would drop all furniture
    - the Jackal MPC tracker is replaced by Habitat's discrete actions (turn 10 deg / forward 0.25 m) following the
      planned trajectory sampled every 0.25 m; Habitat's own collision flag records when the map-based plan was wrong
    - if the start pose itself collides in the map, the Gaussians touching it are ignored for that plan (upstream
      reverses along the previous trajectory; the test run got stuck turning in place 267-410 times otherwise)
    - on a failed plan upstream reverses the previous trajectory; here the robot turns in place (new view) and, after
      `max_fail` failures in a row, reports the goal unreachable (the agent then marks it failed, as with the navmesh)
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "mpl_py"))
from mpl.env_map_gs import EnvMap  # noqa: E402
from mpl.graph_search import GraphSearch  # noqa: E402
from mpl.map_util import MapUtil  # noqa: E402
from mpl.state_space import StateSpace  # noqa: E402
from mpl.trajectory import Trajectory  # noqa: E402
from mpl.waypoint import Waypoint  # noqa: E402

UPSTREAM = dict(v_max=0.9, yaw_max=0.9, num=1, dt=1.0, plan_t_max=0.3, goal_tol=0.5, collision_tol=0,
                robot_size=1.2, horizon=3.0, yaw_tol=0.5, ftr_goal_tol=2.0)


class AtlasLocalPlanner:
    def __init__(self, env, robot_size=None, ground_band=0.15, max_fail=3, **over):
        self.env, self.p = env, {**UPSTREAM, **over}
        if robot_size is not None:
            self.p["robot_size"] = robot_size
        self.ground_band, self.max_fail = ground_band, max_fail
        self.final_tol = self.p["ftr_goal_tol"]          # global goal reached (upstream topo-tree ftr_goal_tol)
        v, w, n = self.p["v_max"], self.p["yaw_max"], self.p["num"]
        self.U = [(dv, dw) for dv in np.linspace(0.2 * v, v, 3 * n) for dw in np.linspace(-w, w, 5 * n)]
        self.map_util = MapUtil(-1e9, 1e9, -1e9, 1e9, self.p["robot_size"] / 2.0, self.p["collision_tol"])
        self.traj_pts, self.fails, self.goal_xy = [], 0, None
        self.stats = {"plans": 0, "plan_fail": 0, "start_not_free": 0, "plan_s": [], "partial": 0}
        self._turn_sign = None

    # --- pose in the ATLAS frame (x, y on the floor, z up) --------------------------------------------------------
    def _pose(self):
        _, _, c2w = self.env.observe()
        fwd = c2w[:3, 2]
        pos = self.env.position_atlas()
        return np.array([pos[0], pos[1], pos[2]]), math.atan2(fwd[1], fwd[0])

    def _turn_left_sign(self):
        """+1 if Habitat's turn_left increases our yaw, else -1 (measured once, state restored)."""
        if self._turn_sign is None:
            s = self.env.save_state()
            _, y0 = self._pose()
            self.env.sim.step("turn_left")
            _, y1 = self._pose()
            self.env.restore_state(s)
            self._turn_sign = 1 if math.sin(y1 - y0) > 0 else -1
        return self._turn_sign

    # --- map -------------------------------------------------------------------------------------------------------
    def set_map(self, mapper, floor_z):
        means = mapper.local_means_world()
        if not torch.is_tensor(means):
            means = torch.as_tensor(means, device="cuda")
        radius = torch.exp(mapper.params["log_scales"].detach()).reshape(-1)
        keep = means[:, 2] > floor_z + self.ground_band
        self._g = {"means3D": means[keep].float(), "radius": radius[keep].float()}
        self.map_util.set_gaussians(self._g)
        return int(keep.sum())

    def _clear_start(self, p):
        """The robot's own cell collides in the map (3-sigma inflation of nearby wall/furniture Gaussians): drop the
        Gaussians that touch the start pose for this plan only, so A* can leave. Upstream reverses along the previous
        trajectory instead; Habitat's physics still stops any real contact (counted in habitat_collisions)."""
        g = self._g
        d = torch.linalg.norm(g["means3D"] - torch.as_tensor(p, device=g["means3D"].device, dtype=torch.float32), dim=-1)
        ok = d >= 3 * g["radius"] + self.map_util.agent_radius
        self.map_util.set_gaussians({"means3D": g["means3D"][ok], "radius": g["radius"][ok]})
        return int((~ok).sum())

    # --- planning --------------------------------------------------------------------------------------------------
    def local_goal(self, pos, path):
        """upstream get_local_goal (along_path False): first node farther than the horizon, else the last."""
        for q in path:
            if np.linalg.norm(np.asarray(q) - pos[:2]) > self.p["horizon"]:
                return np.asarray(q, float)
        return np.asarray(path[-1], float)

    def plan(self, path):
        pos, yaw = self._pose()
        g = self.local_goal(pos, path)
        start = Waypoint(control="VEL", pos=np.array([pos[0], pos[1], pos[2]]), yaw=yaw)
        goal = Waypoint(control="VEL", pos=np.array([g[0], g[1], pos[2]]), yaw=math.atan2(g[1] - pos[1], g[0] - pos[0]))
        env = EnvMap(self.map_util, None)
        env.set_u(self.U)
        env.set_dt(self.p["dt"])
        env.set_v_max(self.p["v_max"])
        env.set_tol_pos(self.p["goal_tol"])
        env.set_tol_vel(-1)
        env.set_tol_acc(-1)
        env.set_tol_yaw(self.p["yaw_tol"])     # upstream setTolYaw(yaw_tolerance)
        env.set_plan_t_max(self.p["plan_t_max"])
        self.stats["plans"] += 1
        t0 = time.perf_counter()
        if not env.is_free(start.pos):
            self.stats["start_not_free"] += 1
            self._clear_start(start.pos)
            if not env.is_free(start.pos):
                self.stats["plan_s"].append(time.perf_counter() - t0)
                return False
        env.set_goal(goal)
        ss = StateSpace(self.p["dt"])
        ss.dt_ = self.p["dt"]
        cost, prs = GraphSearch(False).Astar(start, env, ss, Trajectory(), -1)
        self.stats["plan_s"].append(time.perf_counter() - t0)
        if cost == 0:                        # already within tolerance of the local goal
            self.traj_pts = []
            return True
        if not prs or np.isinf(cost):
            self.stats["plan_fail"] += 1
            return False
        if np.linalg.norm(prs[-1].p(prs[-1].t)[:2] - g) > self.p["goal_tol"]:
            self.stats["partial"] += 1        # time limit hit: upstream follows the best partial trajectory too
        pts = []
        for pr in prs:
            for t in np.linspace(0, pr.t, 5)[1:]:
                pts.append(pr.p(t)[:2])
        # resample every 0.25 m (one Habitat forward step)
        out, last = [], pos[:2]
        for q in pts:
            if np.linalg.norm(q - last) >= 0.25:
                out.append(q)
                last = q
        self.traj_pts = out
        return True

    # --- acting ----------------------------------------------------------------------------------------------------
    def next_action(self, mapper, path, replan):
        """path: remaining ATLAS-frame waypoints [(x, y), ...] ending at the goal. Returns a Habitat action, None when
        the final waypoint is within self.final_tol (2.0 m, upstream ftr_goal_tol; callers may set it lower), or "unreachable" after max_fail failed plans in a row."""
        pos, yaw = self._pose()
        if np.linalg.norm(np.asarray(path[-1]) - pos[:2]) <= self.final_tol:
            self.traj_pts = []
            return None
        if replan or not self.traj_pts:
            self.set_map(mapper, pos[2])
            if self.plan(path):
                self.fails = 0
            else:
                self.fails += 1
                if self.fails >= self.max_fail:
                    self.fails = 0
                    return "unreachable"
                return "turn_left"            # new view, try again (upstream: reverse the previous trajectory)
        while self.traj_pts and np.linalg.norm(self.traj_pts[0] - pos[:2]) < 0.15:
            self.traj_pts.pop(0)
        if not self.traj_pts:
            return "turn_left"
        q = self.traj_pts[0]
        err = (math.atan2(q[1] - pos[1], q[0] - pos[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(err) > math.radians(10):
            return "turn_left" if err * self._turn_left_sign() > 0 else "turn_right"
        self.traj_pts.pop(0)
        return "move_forward"

    def summary(self):
        s = dict(self.stats)
        ps = s.pop("plan_s")
        s["plan_s_median"] = round(float(np.median(ps)), 3) if ps else None
        s["plan_s_max"] = round(float(np.max(ps)), 3) if ps else None
        s["robot_size"] = self.p["robot_size"]
        return s
