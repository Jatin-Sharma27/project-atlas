"""Closed-loop ATLAS agent in Habitat: map -> plan (semantic, else explore) -> move -> check task -> repeat.

Mirrors the robot loop of the paper (Sec. III): mapping at a fixed rate, discrete semantic planner on the
submap/region hierarchy, VLM-based termination. Low-level motion uses Habitat's navmesh follower in place of the
robot's motion-primitive planner (no wheel dynamics in simulation).

Round 2 additions (docs/rounds.md): stuck detection, stop only after `confirm` consecutive VLM "yes" answers,
every VLM query logged with the image it saw, Habitat collision flag + wall-crossing check logged per step.
"""
import math
import os
import time
from collections import deque

import imageio
import numpy as np
import torch

from atlas_sim.frames import habitat_to_atlas
from atlas_sim.planner import Explorer, TopoPlanner
from atlas_sim.viz import TopDown, compose, relevancy_overlay


class AtlasAgent:
    def __init__(self, env, mapper, verifier=None, map_every=4, replan_every=2, max_steps=500,
                 check_every=2, check_rel=0.6, check_depth=2.5, confirm=2, stuck_steps=20, stuck_dist=0.3,
                 log_dir=None, log=print):
        self.env, self.mapper, self.verifier = env, mapper, verifier
        self.map_every, self.replan_every, self.max_steps = map_every, replan_every, max_steps
        self.check_every, self.check_rel, self.check_depth = check_every, check_rel, check_depth
        self.confirm, self.stuck_steps, self.stuck_dist = confirm, stuck_steps, stuck_dist
        self.log_dir, self.log = log_dir, log
        if log_dir:
            os.makedirs(os.path.join(log_dir, "vlm"), exist_ok=True)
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
        self.yes_streak = 0

    def run(self, task, task_schedule=None):
        """Generator yielding video frames; final stats in self.result. task_schedule: {step: new_task}."""
        self.set_task(task)
        rgb, depth, c2w = self.env.observe()
        trail, path_len, n_maps, status, t0 = [], 0.0, 0, "exploring", time.time()
        last_pos, found, answer, json_data = self.env.position_atlas()[:2], False, "", None
        rel_img = np.zeros(depth.shape, np.float32)
        lookaround = 360 // 10   # initial 360-degree turn to seed the map (10-degree turns)
        recent = deque(maxlen=self.stuck_steps)
        self.events = {"vlm": [], "stuck": [], "collisions": [], "crossings": []}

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
                    q = self._check_task(step, rel_img)
                    if q is not None:
                        answer = q["answer"]
                        self.yes_streak = self.yes_streak + 1 if q["yes"] else 0
                        if q["yes"] and self.yes_streak < self.confirm:
                            status = f"VLM yes {self.yes_streak}/{self.confirm}, confirming"
                        found = self.yes_streak >= self.confirm
                        if found:
                            status = "TASK COMPLETE"
                            self.log(f"[step {step}] VLM confirmed ({self.confirm}x yes): {answer}")

            # --- stuck detection -------------------------------------------------------
            pos = self.env.position_atlas()[:2]
            if step >= lookaround:
                recent.append(pos)
                if len(recent) == recent.maxlen and np.linalg.norm(recent[-1] - recent[0]) < self.stuck_dist:
                    self.events["stuck"].append({"step": step, "pos": pos.round(2).tolist(), "goal_kind": self.goal_kind,
                                                 "goal": None if self.goal is None else np.asarray(self.goal).round(2).tolist()})
                    self.log(f"[step {step}] stuck (moved < {self.stuck_dist} m in {self.stuck_steps} steps): dropping goal")
                    if self.goal is not None:
                        self.explorer.failed.append(np.asarray(self.goal))
                    self.goal, self.waypoints = None, []
                    recent.clear()
                    status = "stuck: new goal"

            # --- planning --------------------------------------------------------------
            if step >= lookaround and not found and (self.goal is None or (step % (self.map_every * self.replan_every) == 0)):
                self._replan(json_data)
                if self.goal is not None and not status.startswith("VLM yes"):
                    status = "semantic goal" if self.goal_kind == "semantic" else "exploring"

            # --- frame -----------------------------------------------------------------
            trail.append(tuple(pos))
            path_len += float(np.linalg.norm(pos - last_pos))
            last_pos = pos
            fwd = c2w[:3, 2]
            info = answer[:110] if answer else f"maps {n_maps}  submaps {len(self.mapper.submap_manager.submaps)}  path {path_len:.1f} m"
            yield compose(rgb, rel_img, self._topdown(trail, pos, math.atan2(fwd[1], fwd[0])), self.task, step, status, info=info)

            if found:
                break
            # --- act -------------------------------------------------------------------
            action = "turn_left" if step < lookaround else self._next_action()
            rgb, depth, c2w = self.env.step(action)
            if self.env.last_collided:
                self.events["collisions"].append(step)
            if self.env.last_crossing:
                self.events["crossings"].append({"step": step, "pos": self.env.position.round(2).tolist()})

        self.result = {"task": self.task, "success_vlm": found, "vlm_answer": answer, "steps": step + 1,
                       "path_length_m": round(path_len, 2), "mapping_updates": n_maps,
                       "submaps": len(self.mapper.submap_manager.submaps), "seconds": round(time.time() - t0, 1),
                       "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "vlm_queries": len(self.events["vlm"]), "vlm_yes": sum(q["yes"] for q in self.events["vlm"]),
                       "stuck_events": len(self.events["stuck"]), "collision_steps": len(self.events["collisions"]),
                       "wall_crossings": len(self.events["crossings"]), "confirm_required": self.confirm,
                       "events": self.events}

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
        # Round 2: skip waypoints we already got stuck at.
        waypoints = [w for w in waypoints if all(np.linalg.norm(np.asarray(w) - f) > 0.5 for f in self.explorer.failed)]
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

    def _check_task(self, step, rel_img):
        """Paper's termination rule: relevant pixels within range -> ask the VLM (yes/no + description).
        Returns the logged query, or None if the check didn't trigger."""
        rel = self.mapper.lfm.clipdino.get_relevancy(self.mapper.last["feat_full"].unsqueeze(0))[0][1]
        near = (self.mapper.last["depth"] > 0) & (self.mapper.last["depth"] < self.check_depth)
        trig = (rel > self.check_rel) & near
        if not bool(trig.any()):
            return None
        yes, answer = self.verifier.ask(self.mapper.last["rgb"], self.task)
        q = {"step": step, "yes": yes, "answer": answer, "trigger_pixels_pct": round(100 * trig.float().mean().item(), 2),
             "max_relevancy": round(rel.max().item(), 3)}
        self.events["vlm"].append(q)
        self.log(f"[step {step}] VLM asked ({q['trigger_pixels_pct']}% pixels triggered): {answer}")
        if self.log_dir:   # what the VLM saw | which pixels triggered the check (red)
            rgb = self.mapper.last["rgb"]
            mask = rgb.copy()
            mask[trig.cpu().numpy()] = (255, 40, 40)
            sheet = np.hstack([rgb, relevancy_overlay(rgb, rel_img), mask])
            imageio.imwrite(os.path.join(self.log_dir, "vlm", f"step{step:04d}_{'yes' if yes else 'no'}.jpg"), sheet)
        return q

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
