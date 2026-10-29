"""Closed-loop ATLAS agent in Habitat: map -> plan (semantic, else explore) -> move -> check task -> repeat.

Mirrors the robot loop of the paper (Sec. III): mapping at a fixed rate, discrete semantic planner on the
submap/region hierarchy, VLM-based termination. Low-level motion uses Habitat's navmesh follower in place of the
robot's motion-primitive planner (no wheel dynamics in simulation).

Round 2 (docs/rounds.md): stuck detection, VLM "yes" must repeat `confirm` times, VLM queries + collisions logged.
Round 3: approach-and-verify. Relevant pixels -> their 3D spot -> walk there, face it, ask the VLM close up; a "no"
rejects the spot. With no goals left, verify the most relevant remaining spot, else end as "not found".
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


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class AtlasAgent:
    def __init__(self, env, mapper, verifier=None, map_every=4, replan_every=2, max_steps=500,
                 check_rel=0.6, min_trigger_pct=0.3, confirm=2, stuck_steps=20, stuck_dist=0.3,
                 approach_dist=1.5, face_tol_deg=15, max_approach_steps=80, reject_radius=1.0,
                 log_dir=None, log=print):
        self.env, self.mapper, self.verifier = env, mapper, verifier
        self.map_every, self.replan_every, self.max_steps = map_every, replan_every, max_steps
        self.check_rel, self.min_trigger_pct, self.confirm = check_rel, min_trigger_pct, confirm
        self.stuck_steps, self.stuck_dist = stuck_steps, stuck_dist
        self.approach_dist, self.face_tol = approach_dist, math.radians(face_tol_deg)
        self.max_approach_steps, self.reject_radius = max_approach_steps, reject_radius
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
        self.mode, self.target, self.rejected, self.yes_streak = "search", None, [], 0

    # ======================================================================================
    def run(self, task, task_schedule=None):
        """Generator yielding video frames; final stats in self.result. task_schedule: {step: new_task}."""
        self.set_task(task)
        rgb, depth, c2w = self.env.observe()
        trail, path_len, n_maps, status, t0 = [], 0.0, 0, "exploring", time.time()
        last_pos, found, answer, json_data, end_reason = self.env.position_atlas()[:2], False, "", None, "max steps"
        rel_img = np.zeros(depth.shape, np.float32)
        lookaround = 360 // 10   # initial 360-degree turn to seed the map (10-degree turns)
        recent = deque(maxlen=self.stuck_steps)
        self.events = {"vlm": [], "stuck": [], "collisions": [], "crossings": [], "approaches": []}

        for step in range(self.max_steps):
            if task_schedule and step in task_schedule:
                self.set_task(task_schedule[step])
                status = f"task changed -> {self.task}"
                self.log(f"[step {step}] task changed to '{self.task}'")
            pos = self.env.position_atlas()[:2]
            heading = math.atan2(c2w[1, 2], c2w[0, 2])            # camera forward (+z) projected on the ground

            # --- mapping + candidate detection --------------------------------------------
            if step % self.map_every == 0:
                json_data = self.mapper.step(rgb, depth, c2w)
                n_maps += 1
                self._observe_cells(depth, c2w)
                rel_img = self.mapper.frame_relevancy().cpu().numpy()
                if self.verifier is not None and self.mode == "search" and step >= lookaround:
                    cand = self._detect_candidate()
                    if cand is not None:
                        self._start_approach(cand, step, "seen relevant pixels")
                        status = "approaching candidate"

            # --- stuck detection (search only) -------------------------------------------
            if step >= lookaround and self.mode == "search":
                recent.append(pos)
                if len(recent) == recent.maxlen and np.linalg.norm(recent[-1] - recent[0]) < self.stuck_dist:
                    self.events["stuck"].append({"step": step, "pos": pos.round(2).tolist(), "goal_kind": self.goal_kind})
                    if self.goal is not None:
                        self.explorer.failed.append(np.asarray(self.goal))
                    self.goal, self.waypoints = None, []
                    recent.clear()
            elif self.mode != "search":
                recent.clear()

            # --- approach / face / verify ----------------------------------------------------
            action = None
            if self.mode == "approach":
                if np.linalg.norm(pos - self.target) < self.approach_dist or self.goal is None:
                    self.mode = "face"
                elif step - self.approach_step > self.max_approach_steps:
                    self._reject(step, "approach timed out")
                    status = "candidate unreachable"
            if self.mode == "face":
                diff = _wrap(math.atan2(*(self.target - pos)[::-1]) - heading)
                if abs(diff) > self.face_tol:
                    action = "turn_left" if diff > 0 else "turn_right"
                    status = "facing candidate"
                else:
                    self.mode = "verify"
            if self.mode == "verify":
                q = self._ask_vlm(step, rgb, depth)
                answer = q["answer"]
                if q["yes"]:
                    self.yes_streak += 1
                    if self.yes_streak >= self.confirm:
                        found, end_reason, status = True, "VLM confirmed", "TASK COMPLETE"
                        self.events["approaches"][-1]["outcome"] = "confirmed"
                        self.log(f"[step {step}] confirmed ({self.confirm}x yes): {answer}")
                    else:   # second look from a slightly different viewpoint
                        action, status = "move_forward", f"VLM yes {self.yes_streak}/{self.confirm}, confirming"
                else:
                    self._reject(step, "VLM said no")
                    status = "candidate rejected"

            # --- planning (search only) ------------------------------------------------------
            if step >= lookaround and not found and self.mode == "search" and \
                    (self.goal is None or step % (self.map_every * self.replan_every) == 0):
                if not self._replan(json_data, step):
                    end_reason, status = "explored everything, target not confirmed", "NOT FOUND"
                    self.log(f"[step {step}] nothing left to explore or verify: ending")
                elif self.mode == "search":
                    status = "semantic goal" if self.goal_kind == "semantic" else "exploring"
                else:
                    status = "re-checking best spot"

            # --- frame -----------------------------------------------------------------------
            trail.append(tuple(pos))
            path_len += float(np.linalg.norm(pos - last_pos))
            last_pos = pos
            info = answer[:110] if answer else f"maps {n_maps}  submaps {len(self.mapper.submap_manager.submaps)}  path {path_len:.1f} m"
            yield compose(rgb, rel_img, self._topdown(trail, pos, heading), self.task, step, status, info=info)
            if found or status == "NOT FOUND":
                break

            # --- act -------------------------------------------------------------------------
            if action is None:
                action = "turn_left" if step < lookaround else self._next_action(step)
            rgb, depth, c2w = self.env.step(action)
            if self.env.last_collided:
                self.events["collisions"].append(step)
            if self.env.last_crossing:
                self.events["crossings"].append({"step": step, "pos": self.env.position.round(2).tolist()})

        appr = self.events["approaches"]
        self.result = {"task": self.task, "success_vlm": found, "end_reason": end_reason, "vlm_answer": answer,
                       "steps": step + 1, "path_length_m": round(path_len, 2), "mapping_updates": n_maps,
                       "submaps": len(self.mapper.submap_manager.submaps), "seconds": round(time.time() - t0, 1),
                       "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "vlm_queries": len(self.events["vlm"]), "vlm_yes": sum(q["yes"] for q in self.events["vlm"]),
                       "approaches": len(appr), "rejected": sum(a.get("outcome", "").startswith("rejected") for a in appr),
                       "stuck_events": len(self.events["stuck"]), "collision_steps": len(self.events["collisions"]),
                       "wall_crossings": len(self.events["crossings"]), "confirm_required": self.confirm,
                       "events": self.events}

    # ======================================================================================
    def _detect_candidate(self):
        """3D ground position of task-relevant pixels in the latest mapped frame (full 512-d features), or None."""
        last = self.mapper.last
        rel = self.mapper.lfm.clipdino.get_relevancy(last["feat_full"].unsqueeze(0))[0][1]
        trig = ((rel > self.check_rel) & (last["depth"] > 0)).cpu().numpy()
        if 100 * trig.mean() < self.min_trigger_pct:
            return None
        v, u = np.nonzero(trig)
        z = last["depth"].cpu().numpy()[v, u]
        fx, fy, cx, cy = self.env.intrinsics
        pts = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)])
        xy = np.median((last["pose"] @ pts)[:2], axis=1)            # median: robust to stray pixels
        if any(np.linalg.norm(xy - r) < self.reject_radius for r in self.rejected):
            return None
        return xy

    def _start_approach(self, target_xy, step, why):
        self.mode, self.target, self.approach_step, self.yes_streak = "approach", np.asarray(target_xy), step, 0
        self.goal, self.goal_kind, self.waypoints = self.target, "verify", []
        self._snap()
        self.events["approaches"].append({"step": step, "target": self.target.round(2).tolist(), "why": why})
        self.log(f"[step {step}] approaching candidate at {self.target.round(2).tolist()} ({why})")
        if self.goal is None:            # not near any walkable floor: verify from here
            self.mode = "face"

    def _reject(self, step, why):
        self.rejected.append(self.target)
        if self.events["approaches"]:
            self.events["approaches"][-1]["outcome"] = f"rejected: {why}"
        self.log(f"[step {step}] candidate {self.target.round(2).tolist()} rejected ({why})")
        self.mode, self.target, self.goal, self.yes_streak = "search", None, None, 0

    def _ask_vlm(self, step, rgb, depth):
        yes, answer = self.verifier.ask(rgb, self.task)
        dist = float(np.linalg.norm(self.env.position_atlas()[:2] - self.target))
        q = {"step": step, "yes": yes, "answer": answer, "distance_to_candidate_m": round(dist, 2)}
        self.events["vlm"].append(q)
        self.log(f"[step {step}] VLM asked at {dist:.1f} m from candidate: {answer}")
        if self.log_dir:   # what the VLM saw | relevancy of that exact frame (full 512-d features)
            color = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255
            with torch.no_grad():
                _, full = self.mapper.lfm.get_features(color)
                rel = self.mapper.lfm.clipdino.get_relevancy(full.unsqueeze(0))[0][1].cpu().numpy()
            imageio.imwrite(os.path.join(self.log_dir, "vlm", f"step{step:04d}_{'yes' if yes else 'no'}.jpg"),
                            np.hstack([rgb, relevancy_overlay(rgb, rel)]))
        return q

    def _best_remaining_spot(self):
        """Most task-relevant place in the map not yet rejected (submap regions + local Gaussians)."""
        spots = []
        for s in self.mapper.submap_manager.submaps:
            spots += [(np.asarray(r[0][:2]), float(r[1])) for r in s.regions]
        if not self.mapper.first:
            world = self.mapper.local_means_world()
            rel = self.mapper.params["relevancy"].detach()
            floor = float(self.env.position[1])
            keep = (world[:, 2] > floor + 0.15) & (world[:, 2] < floor + 1.9) & (rel > self.check_rel)
            if keep.any():
                pts, r = world[keep][:, :2].cpu().numpy(), rel[keep].cpu().numpy()
                cells = np.floor(pts / 0.5).astype(int)
                for c in np.unique(cells, axis=0):
                    m = (cells == c).all(1)
                    if m.sum() >= 20:
                        spots.append((pts[m].mean(0), float(r[m].mean())))
        spots = [s for s in spots if all(np.linalg.norm(s[0] - rj) > self.reject_radius for rj in self.rejected)]
        return max(spots, key=lambda s: s[1])[0] if spots else None

    # --- search: plan / explore -----------------------------------------------------------
    def _observe_cells(self, depth, c2w):
        h, w = depth.shape
        fx, fy, cx, cy = self.env.intrinsics
        v, u = np.mgrid[0:h:4, 0:w:4]
        z = depth[::4, ::4]
        ok = (z > 0.1) & (z < self.mapper.max_depth)
        pts = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok], np.ones(ok.sum())])
        world = (c2w @ pts)[:3].T
        self.explorer.observe(world[:, :2])

    def _replan(self, json_data, step):
        """Semantic plan, else exploration, else re-check the best spot. Returns False when nothing is left."""
        pos = self.env.position_atlas()[:2]
        waypoints = self.planner.plan(json_data, pos) if json_data is not None else []
        waypoints = [w for w in waypoints if all(np.linalg.norm(np.asarray(w) - f) > 0.5 for f in self.explorer.failed)]
        self.waypoints = [np.asarray(w) for w in waypoints]
        if self.waypoints:
            self.goal_kind = "semantic"
            self._next_waypoint()
            return True
        g = self.explorer.goal(self.candidates, pos)
        if g is not None:
            self.goal, self.goal_kind = g, "explore"
            self._snap()
            return True
        spot = self._best_remaining_spot() if self.verifier is not None else None   # Round 3: no spinning
        if spot is not None:
            self._start_approach(spot, step, "no goals left: re-check most relevant spot")
            return True
        return False

    def _next_waypoint(self):
        self.goal = self.waypoints.pop(0) if self.waypoints else None
        self._snap()

    def _snap(self):
        self.goal_hab = self.env.snap_goal(self.goal) if self.goal is not None else None
        if self.goal is not None and self.goal_hab is None:
            self.explorer.failed.append(self.goal)
            self.goal = None

    def _next_action(self, step):
        if self.goal is None or self.goal_hab is None:
            return "turn_left"
        a = self.env.next_action(self.goal_hab)
        if a is None or a == "unreachable":    # reached (or can't reach) this waypoint
            if self.goal_kind == "verify":
                if a == "unreachable":
                    self._reject(step, "unreachable")
                else:
                    self.mode, self.goal = "face", None
                return "turn_left"
            if a == "unreachable" or self.goal_kind == "explore":
                self.explorer.failed.append(self.goal)
            if self.goal_kind == "semantic" and self.waypoints:
                self._next_waypoint()
            else:
                self.goal = None               # replan next step
            return "turn_left"
        return a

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
        return self.topdown.render(xy, rel, trail, self.goal if self.target is None else self.target,
                                   self.goal_kind, regions, (pos, heading), rejected=self.rejected)
