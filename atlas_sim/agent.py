"""Closed-loop ATLAS agent in Habitat: map -> plan (semantic, else explore) -> move -> check task -> repeat.

Mirrors the robot loop of the paper (Sec. III): mapping at a fixed rate, discrete semantic planner on the
submap/region hierarchy, VLM-based termination. Low-level motion uses Habitat's navmesh follower in place of the
robot's motion-primitive planner (no wheel dynamics in simulation).
"""
import math
import time

import numpy as np
import torch

from atlas_sim.frames import habitat_to_atlas
from atlas_sim.planner import Explorer, TopoPlanner
from atlas_sim.viz import TopDown, compose


class AtlasAgent:
    def __init__(self, env, mapper, verifier=None, map_every=4, replan_every=2, max_steps=500,
                 check_every=2, check_rel=0.6, check_depth=2.5, log=print):
        self.env, self.mapper, self.verifier = env, mapper, verifier
        self.map_every, self.replan_every, self.max_steps = map_every, replan_every, max_steps
        self.check_every, self.check_rel, self.check_depth = check_every, check_rel, check_depth
        self.log = log
        self.planner, self.explorer = TopoPlanner(), Explorer()
        grid, origin = env.topdown(0.05)
        self.topdown = TopDown(grid, origin, 0.05)
        self.candidates = np.array([habitat_to_atlas(p)[:2] for p in env.navigable_samples()])
        self.task = None

    def set_task(self, task):
        """Set or change the target mid-episode; the same map is re-scored, nothing is rebuilt."""
        self.task = task
        self.mapper.set_task(task)
        self.planner.reset_history()
        self.goal, self.goal_hab, self.goal_kind, self.waypoints = None, None, "", []

    def run(self, task, task_schedule=None):
        """Generator yielding video frames; final stats in self.result. task_schedule: {step: new_task}."""
        self.set_task(task)
        rgb, depth, c2w = self.env.observe()
        trail, path_len, n_maps, status, t0 = [], 0.0, 0, "exploring", time.time()
        last_pos, found, answer, json_data = self.env.position_atlas()[:2], False, "", None
        rel_img = np.zeros(depth.shape, np.float32)
        lookaround = 360 // 10   # initial 360-degree turn to seed the map (10-degree turns)

        for step in range(self.max_steps):
            if task_schedule and step in task_schedule:
                self.set_task(task_schedule[step])
                status = f"task changed -> {self.task}"
                self.log(f"[step {step}] task changed to '{self.task}'")

            # --- mapping ---------------------------------------------------------------
            if step % self.map_every == 0:
                json_data = self.mapper.step(rgb, depth, c2w)
                n_maps += 1
                self._observe_cells(depth, c2w)
                rel_img = self.mapper.frame_relevancy().cpu().numpy()
                if self.verifier is not None and n_maps % self.check_every == 0 and step >= lookaround:
                    found, answer = self._check_task()
                    if found:
                        status = "TASK COMPLETE"
                        self.log(f"[step {step}] VLM: {answer}")

            # --- planning --------------------------------------------------------------
            if step >= lookaround and not found and (self.goal is None or (step % (self.map_every * self.replan_every) == 0)):
                self._replan(json_data)
                if self.goal is not None:
                    status = f"{'semantic goal' if self.goal_kind == 'semantic' else 'exploring'}"

            # --- frame -----------------------------------------------------------------
            pos = self.env.position_atlas()[:2]
            trail.append(tuple(pos))
            path_len += float(np.linalg.norm(pos - last_pos))
            last_pos = pos
            fwd = c2w[:3, 2]
            yield compose(rgb, rel_img, self._topdown(trail, pos, math.atan2(fwd[1], fwd[0])), self.task, step,
                          status, info=answer[:110] if answer else f"maps {n_maps}  submaps {len(self.mapper.submap_manager.submaps)}  path {path_len:.1f} m")

            if found:
                break
            # --- act -------------------------------------------------------------------
            if step < lookaround:
                action = "turn_left"
            else:
                action = self._next_action()
            rgb, depth, c2w = self.env.step(action)

        self.result = {"task": self.task, "success_vlm": found, "vlm_answer": answer, "steps": step + 1,
                       "path_length_m": round(path_len, 2), "mapping_updates": n_maps,
                       "submaps": len(self.mapper.submap_manager.submaps), "seconds": round(time.time() - t0, 1),
                       "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}

    # --- helpers ---------------------------------------------------------------------------
    def _observe_cells(self, depth, c2w):
        h, w = depth.shape
        fx, fy, cx, cy = self.env.intrinsics
        v, u = np.mgrid[0:h:4, 0:w:4]
        z = depth[::4, ::4]
        ok = (z > 0.1) & (z < self.mapper.max_depth)
        pts = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok], np.ones(ok.sum())])
        world = (c2w @ pts)[:3].T
        self.explorer.observe(world[:, :2])

    def _replan(self, json_data):
        """Upstream follows the whole planned path (its local planner tracks the waypoints in order)."""
        pos = self.env.position_atlas()[:2]
        waypoints = self.planner.plan(json_data, pos) if json_data is not None else []
        self.waypoints = [np.asarray(w) for w in waypoints]
        if self.waypoints:
            self.goal_kind = "semantic"
            self._next_waypoint()
        else:
            g = self.explorer.goal(self.candidates, pos)
            self.goal, self.goal_kind = (g, "explore") if g is not None else (None, "")
            self._snap()

    def _next_waypoint(self):
        self.goal = self.waypoints.pop(0) if self.waypoints else None
        self._snap()

    def _snap(self):
        self.goal_hab = self.env.snap_goal(self.goal) if self.goal is not None else None
        if self.goal is not None and self.goal_hab is None:
            self.explorer.failed.append(self.goal)
            self.goal = None

    def _next_action(self):
        if self.goal is None or self.goal_hab is None:
            return "turn_left"
        a = self.env.next_action(self.goal_hab)
        if a is None or a == "unreachable":    # reached (or can't reach) this waypoint
            if a == "unreachable" or self.goal_kind == "explore":
                self.explorer.failed.append(self.goal)
            if self.goal_kind == "semantic" and self.waypoints:
                self._next_waypoint()
            else:
                self.goal = None               # replan next step
            return "turn_left"
        return a

    def _check_task(self):
        """Paper's termination rule: relevant pixels within range -> ask the VLM (yes/no + description)."""
        rel = self.mapper.lfm.clipdino.get_relevancy(self.mapper.last["feat_full"].unsqueeze(0))[0][1]
        near = (self.mapper.last["depth"] > 0) & (self.mapper.last["depth"] < self.check_depth)
        if not bool(((rel > self.check_rel) & near).any()):
            return False, ""
        return self.verifier.ask(self.mapper.last["rgb"], self.task)

    def _topdown(self, trail, pos, heading):
        m = self.mapper
        xy = rel = None
        if not m.first:
            world = m.local_means_world()
            floor = float(self.env.position[1])                     # Habitat y = ATLAS z of the floor
            keep = (world[:, 2] > floor + 0.15) & (world[:, 2] < floor + 1.9)   # furniture/objects, no floor/ceiling
            xy = world[keep][::4, :2].cpu().numpy()
            rel = m.params["relevancy"].detach()[keep][::4].cpu().numpy()
        regions = []
        for s in m.submap_manager.submaps:
            regions += [(r[0][:2], float(r[1])) for r in s.regions]
        return self.topdown.render(xy, rel, trail, self.goal, self.goal_kind, regions, (pos, heading))
