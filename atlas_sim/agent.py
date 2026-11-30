"""Closed-loop ATLAS agent in Habitat: map -> plan (semantic, else explore) -> move -> check task -> repeat.

Mirrors the robot loop of the paper (Sec. III): mapping at a fixed rate, discrete semantic planner on the
submap/region hierarchy, VLM-based termination. Low-level motion uses Habitat's navmesh follower in place of the
robot's motion-primitive planner (no wheel dynamics in simulation).

Stop rules (docs/rounds.md):
  "paper" - Round 1 / the paper: every 2nd map update, if a pixel within 2.5 m scores > 0.6 for the task (2-way
            CLIP softmax), ask LLaVA about the whole image; the first "yes" ends the episode.
  "ours"  - Round 4: contrastive CLIP finds a candidate -> walk to its 3D spot -> face it -> ask LLaVA about a crop
            around it -> P(yes) > 0.5 from two viewpoints ends the episode; a "no" rejects the spot.
Measurements (Round 4): ground-truth visibility, CLIP accuracy at the target, every LLaVA query with its P(yes),
"where" and "why" heatmaps, success / false stop / SPL against hand-labelled targets.
"""
import math
import os
import time
from collections import deque

import imageio
import numpy as np
import torch

from atlas_sim.frames import habitat_to_atlas
from atlas_sim.metrics import SUCCESS_RADIUS, clip_at, clip_top1_hit
from atlas_sim.planner import Explorer, TopoPlanner
from atlas_sim.viz import TopDown, compose, relevancy_overlay


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class AtlasAgent:
    def __init__(self, env, mapper, verifier=None, stop_rule="ours", gt=None, map_every=4, replan_every=2,
                 max_steps=500, check_rel=0.6, min_trigger_pct=0.3, confirm=2, p_yes_th=0.5, paper_check_depth=2.5, paper_upstream=False,
                 stuck_steps=20, stuck_dist=0.3, approach_dist=2.5, final_dist=1.2, face_tol_deg=15, max_approach_steps=80,
                 reject_radius=1.0, llava_maps=True, crop_verify=True, depth_noise=0.0, pose_drift=0.0,
                 noise_seed=0, log_dir=None, log=print, decomposition=None, imagine=False, imagine_gate=False,
                 imagine_no=0.3, imagine_cover=0.5, local_planner=None, paper_approach=False, explore_v4=False):
        assert stop_rule in ("paper", "ours")
        self.env, self.mapper, self.verifier, self.stop_rule, self.gt = env, mapper, verifier, stop_rule, gt
        self.crop_verify = crop_verify       # ablation: False = ask LLaVA about the whole image after walking up
        # Sim-to-real (Round 5): what the robot BELIEVES. Depth noise grows with distance squared like stereo
        # (sigma = depth_noise * z^2) plus 2% dropped pixels; the pose estimate drifts as a random walk
        # (pose_drift metres per step, pose_drift * 10 degrees per step). Mapping, CLIP detection and crops use the
        # noisy belief; the simulator (motion) and ground-truth scoring use the true pose.
        self.depth_noise, self.pose_drift = depth_noise, pose_drift
        self.noise_rng = np.random.default_rng(noise_seed)
        self.map_every, self.replan_every, self.max_steps = map_every, replan_every, max_steps
        self.check_rel, self.min_trigger_pct, self.confirm = check_rel, min_trigger_pct, confirm
        self.p_yes_th, self.paper_check_depth = p_yes_th, paper_check_depth
        # paper_upstream: the paper's stop rule exactly as atlasnav language_features.check_termination + active_gs
        # (relevancy of the frame's 512-d features > 0.7 on a pixel closer than 6 m, checked every 11th mapped frame,
        # upstream question wording). False keeps rounds 1-7's version (0.6, 2.5 m, every 2nd, our wording; A78).
        self.paper_upstream = paper_upstream
        # paper_approach (ablation, 30 Nov): the paper's check decides, then the robot drives to the relevant spot as
        # our rule does after confirming (final_dist), so the gain of our rule can be split into check vs drive.
        self.paper_approach = paper_approach
        # explore_v4 (L13 fix, 30 Nov): (1) look at a frontier from ~1.75 m back, facing its unknown side: from on top
        # of it the cell lies in the camera's blind zone (floor visible only beyond ~1.7 m at 1.25 m height, 74 deg
        # vertical FOV), so it never became seen (A84); (2) obstacle cells that depth rays pass through cleanly are
        # cleared, so one noisy Gaussian in a doorway no longer closes it for the whole episode.
        self.explore_v4 = explore_v4
        self._look, self._look_frontier, self._look_at, self._look_t = None, None, None, 0
        self._carve, self._ohit, self._free, self._known = {}, {}, set(), set()
        self._heading = 0.0
        self.paper_rel = 0.7 if paper_upstream else check_rel
        self.paper_every = 11 if paper_upstream else 2
        if paper_upstream:
            self.paper_check_depth = 6.0
        self.stuck_steps, self.stuck_dist = stuck_steps, stuck_dist
        self.approach_dist, self.final_dist, self.face_tol = approach_dist, final_dist, math.radians(face_tol_deg)
        self.max_approach_steps, self.reject_radius = max_approach_steps, reject_radius
        self.llava_maps, self.log_dir, self.log = llava_maps, log_dir, log
        if log_dir:
            os.makedirs(os.path.join(log_dir, "vlm"), exist_ok=True)
        self.planner, self.explorer = TopoPlanner(), Explorer()
        self._fl_seen, self._ob_seen = set(), set()   # floor / obstacle cells of the robot's own map, all submaps (A81)
        self._fr_stats, self.frontier_log = {}, []    # why exploration runs out (A82 diagnostics)
        # local_planner: None = Habitat's navmesh follower (privileged); an AtlasLocalPlanner = the paper's motion-
        # primitive planner on the robot's own Gaussian map (atlas_sim/local_planner.py)
        self.lp, self._lp_goal = local_planner, None
        grid, origin = env.topdown(0.05)
        self.topdown = TopDown(grid, origin, 0.05)
        self.navigable_area_m2 = float(grid.sum()) * 0.05 ** 2
        self.candidates = np.array([habitat_to_atlas(p)[:2] for p in env.navigable_samples()])
        self.task = None
        self.decomposition = decomposition or {}   # Part 2 Step 4: {task phrase: {"words": [...], "drop": [...]}}
        # Part 2 Step 5, "imagine before driving": before walking to a candidate, render the robot's own map from the
        # spot it would verify from and ask LLaVA about that view. imagine = render + ask + log (decisions unchanged);
        # imagine_gate = also skip the drive when the render is a clear no (P(yes) < imagine_no, the same threshold
        # as the real first look) AND the map covers the crop (mean silhouette >= imagine_cover). Both fixed before runs.
        self.imagine, self.imagine_gate = imagine or imagine_gate, imagine_gate
        self.imagine_no, self.imagine_cover = imagine_no, imagine_cover
        self._cur = None

    def set_task(self, task):
        """Set or change the target mid-episode; the same map is re-scored, nothing is rebuilt."""
        self.task = task
        d = self.decomposition.get(task)
        if d:   # abstract task: CLIP scores the object words; LLaVA is asked about the objects ("a bed, couch or chair")
            self.mapper.set_task(task, words=d["words"], drop=d.get("drop", ()))
            w = d["words"]
            self.check_phrase = w[0] if len(w) == 1 else ", ".join(w[:-1]) + " or " + w[-1]
        else:
            self.mapper.set_task(task)
            self.check_phrase = task
        self.planner.reset_history()
        self.goal, self.goal_hab, self.goal_kind, self.waypoints = None, None, "", []
        self.mode, self.target, self.rejected, self.yes_streak = "search", None, [], 0
        self.llava_panel = None

    # ======================================================================================
    def run(self, task, task_schedule=None, lookaround=True, gt=None):
        """Generator yielding video frames; final stats in self.result. task_schedule: {step: new_task}."""
        if gt is not None:
            self.gt = gt
        self.set_task(task)
        rgb, depth, c2w = self.env.observe()
        start_hab, t0 = self.env.position.copy(), time.time()
        trail, path_len, n_maps, status = [], 0.0, 0, "exploring"
        last_pos, found, answer, json_data, end_reason = self.env.position_atlas()[:2], False, "", None, "max steps"
        rel_img = np.zeros(depth.shape, np.float32)
        n_look = 360 // 10 if lookaround else 0     # initial 360-degree turn to seed the map (10-degree turns)
        recent = deque(maxlen=self.stuck_steps)
        self.events = {"vlm": [], "stuck": [], "collisions": [], "crossings": [], "approaches": [], "clip": []}
        first_seen, map_time, clip_cur = None, 0.0, None
        self.series = {"dist": [], "clip": [], "vis": [], "vlm": []}   # per-step, for the video graph + plots
        shortest = self.gt.shortest_path(self.env, start_hab) if self.gt else None
        if not hasattr(self, "_dxy"):          # pose-drift state persists across tasks on the same map
            self._dxy, self._dyaw, self._drift_origin = np.zeros(2), 0.0, self.env.position_atlas()[:2].copy()

        for step in range(self.max_steps):
            if task_schedule and step in task_schedule:
                self.set_task(task_schedule[step])
                status = f"task changed -> {self.task}"
            # Belief (noisy) vs truth: equal when depth_noise = pose_drift = 0.
            T = self._drift_T()
            c2w_b, depth_b = T @ c2w, self._noisy_depth(depth)
            pos_true = self.env.position_atlas()[:2]
            pos = (T @ np.append(self.env.position_atlas(), 1.0))[:2]
            heading = math.atan2(c2w_b[1, 2], c2w_b[0, 2])        # camera forward (+z) projected on the ground
            self._belief_pos, self._heading = pos, heading
            self._cur = (rgb, c2w_b)                              # what the robot sees now (Step 5's "here" crop)
            sem = self.env.semantic_frame() if (self.gt and getattr(self.env, "semantic", False)) else None
            uvs = self.gt.project(c2w, depth, self.env.intrinsics, sem=sem) if self.gt else []   # ground truth only
            if uvs and first_seen is None:
                first_seen = step

            # --- mapping + CLIP measurements + candidate detection / paper-rule check ---------
            if step % self.map_every == 0:
                tm = time.time()
                json_data = self.mapper.step(rgb, depth_b, c2w_b)
                map_time += time.time() - tm
                n_maps += 1
                self._observe_cells(depth_b, c2w_b)
                if self.lp is not None:
                    self._map_frontiers()          # record this map's floor/obstacle cells before a submap switch
                rel_img = self.mapper.frame_relevancy().cpu().numpy()
                rel_full = self._rel_full()
                clip_cur = float(rel_full.max())
                if uvs:
                    self.events["clip"].append({"step": step, "clip_at_target": round(clip_at(rel_full, uvs[0]), 3),
                                                "clip_max": round(float(rel_full.max()), 3),
                                                "top1_on_target": clip_top1_hit(rel_full, uvs)})
                if self.verifier is not None and step >= n_look:
                    if self.stop_rule == "paper" and self.mode == "search" and n_maps % self.paper_every == 0:
                        near = (depth_b > 0) & (depth_b < self.paper_check_depth)
                        if ((rel_full > self.paper_rel) & near).any():
                            q = self._query(step, rgb, depth_b, c2w_b, None, uvs,
                                            question=self.verifier.upstream_question(self.check_phrase)
                                            if self.paper_upstream else None)
                            answer, found = q["answer"], q["yes"]
                            if found and self.paper_approach:
                                tgt = self._trigger_xyz(rel_full > self.paper_rel)
                                if tgt is not None:      # ablation: drive up to it first, report on arrival
                                    found, self.target = False, tgt
                                    ray = self.target[:2] - pos
                                    self.goal = self.target[:2] - ray / max(np.linalg.norm(ray), 1e-6) * self.final_dist
                                    self.goal_kind, self.mode, self._final_step = "final", "final", step
                                    self._look, self.waypoints = None, []
                                    self._snap()
                                    end_reason, status = "VLM yes (paper rule) + final approach", "going to it"
                            if found:
                                end_reason, status = "VLM yes (paper rule)", "TASK COMPLETE"
                    elif self.stop_rule == "ours" and self.mode == "search":
                        cand = self._detect_candidate(rel_full)
                        if cand is not None:
                            self._start_approach(cand, step, "relevant pixels", viewpoint=c2w_b[:2, 3])
                            status = "approaching candidate"

            # --- stuck detection (search only) -----------------------------------------------
            if step >= n_look and self.mode == "search" and self._look is None:
                recent.append(pos_true)                          # physical progress
                if len(recent) == recent.maxlen and np.linalg.norm(recent[-1] - recent[0]) < self.stuck_dist:
                    self.events["stuck"].append({"step": step, "goal_kind": self.goal_kind})
                    if self.goal is not None:
                        self.explorer.failed.append(np.asarray(self.goal))
                    if self._look_frontier is not None:      # v4: the frontier behind a failed standpoint fails too
                        self.explorer.failed.append(self._look_frontier)
                        self._look_frontier = None
                    self.goal, self.waypoints = None, []
                    recent.clear()
            else:
                recent.clear()

            # --- ours: approach / face / verify / final approach --------------------------------
            action = None
            if self.mode == "final":
                if np.linalg.norm(pos - self.target[:2]) <= self.final_dist + 0.3 or self.goal is None \
                        or step - self._final_step > 40:
                    found, status = True, "TASK COMPLETE"
            if self.mode == "approach":
                if np.linalg.norm(pos - self.target[:2]) < self.approach_dist or self.goal is None:
                    self.mode = "face"
                elif step - self.approach_step > self.max_approach_steps:
                    self._reject(step, "approach timed out")
            if self.mode == "face":
                diff = _wrap(math.atan2(*(self.target[:2] - pos)[::-1]) - heading)
                if abs(diff) > self.face_tol:
                    action, status = ("turn_left" if diff > 0 else "turn_right"), "facing candidate"
                else:
                    self.mode = "verify"
            if self.mode == "verify":
                # Two looks from the same distance (2nd after a 10-degree turn), decided on the MEAN P(yes). Round 4
                # stepped closer for the 2nd look and rejected the real TV twice (0.74 -> 0.20 at 1.75 m; A47).
                q = self._query(step, rgb, depth_b, c2w_b, self._crop_box(c2w_b) if self.crop_verify else None, uvs)
                answer = q["answer"]
                self._looks.append(q["p_yes"])
                p_mean = float(np.mean(self._looks))
                if len(self._looks) == 1 and q["p_yes"] < 0.3:
                    self._reject(step, "VLM clearly no")
                    status = "candidate rejected"
                elif len(self._looks) < self.confirm:
                    action, status = "turn_left", f"LLaVA look {len(self._looks)}/{self.confirm}: P(yes) {q['p_yes']:.2f}"
                elif p_mean > self.p_yes_th:
                    # Confirmed from ~2.5 m: now drive up to it (a robot would), then report. Stopping at the
                    # verification distance scored real finds as false stops (2 m success radius; A48).
                    end_reason = f"VLM confirmed (mean P(yes) {p_mean:.2f})"
                    self.events["approaches"][-1]["outcome"] = f"confirmed, mean P(yes) {p_mean:.2f}"
                    self.events["approaches"][-1]["looks"] = list(self._looks)
                    ray = self.target[:2] - pos
                    self.goal = self.target[:2] - ray / max(np.linalg.norm(ray), 1e-6) * self.final_dist
                    self.goal_kind, self.mode, self._final_step = "final", "final", step
                    self._snap()
                    status = "confirmed: going to it"
                else:
                    self._reject(step, f"VLM mean P(yes) {p_mean:.2f}")
                    status = "candidate rejected"

            # --- planning (search only) ------------------------------------------------------
            if step >= n_look and not found and self.mode == "search" and self._look is None and \
                    (self.goal is None or step % (self.map_every * self.replan_every) == 0):
                if not self._replan(json_data, step):
                    end_reason, status = "explored everything, target not confirmed", "NOT FOUND"
                elif self.mode == "search":
                    status = "semantic goal" if self.goal_kind == "semantic" else "exploring"

            # --- frame -----------------------------------------------------------------------
            trail.append(tuple(pos_true))                        # drawn and measured in the true frame
            path_len += float(np.linalg.norm(pos_true - last_pos))
            last_pos = pos_true
            self.series["dist"].append(round(self.gt.dist_xy(pos_true), 3) if self.gt else None)
            self.series["clip"].append(None if clip_cur is None else round(clip_cur, 3))
            self.series["vis"].append(bool(uvs))
            info = answer[:110] if answer else f"maps {n_maps}  submaps {len(self.mapper.submap_manager.submaps)}  path {path_len:.1f} m"
            yield compose(rgb, rel_img, self._topdown(trail, pos_true, math.atan2(c2w[1, 2], c2w[0, 2])), self.task,
                          step, status, info=info, llava=self.llava_panel,
                          clip_label="CLIP (contrastive)" if self.mapper.contrastive else "CLIP",
                          series=self.series, max_steps=self.max_steps,
                          clip_words=self.check_phrase if self.check_phrase != self.task else None)
            if found or status == "NOT FOUND":
                break

            # --- act -------------------------------------------------------------------------
            if action is None:
                action = "turn_left" if step < n_look else self._next_action(step)
            rgb, depth, c2w = self.env.step(action)
            if self.pose_drift > 0:                               # random-walk drift of the pose estimate
                self._dxy += self.noise_rng.normal(0, self.pose_drift, 2)
                self._dyaw += self.noise_rng.normal(0, math.radians(10 * self.pose_drift))
            if self.env.last_collided:
                self.events["collisions"].append(step)
            if self.env.last_crossing:
                self.events["crossings"].append(step)

        self.result = self._summary(found, end_reason, answer, step, path_len, n_maps, map_time, t0, shortest,
                                    first_seen)

    # ======================================================================================
    def _summary(self, found, end_reason, answer, step, path_len, n_maps, map_time, t0, shortest, first_seen):
        ev, pos = self.events, self.env.position_atlas()[:2]
        r = {"frontier_log": self.frontier_log,
             "task": self.task, "stop_rule": self.stop_rule, "contrastive": self.mapper.contrastive,
             "crop_verify": self.crop_verify, "depth_noise": self.depth_noise, "pose_drift": self.pose_drift,
             "end_position": [round(float(v), 3) for v in pos],
             "final_pose_error_m": round(float(np.linalg.norm(self._dxy)), 3),
             "final_heading_error_deg": round(math.degrees(abs(self._dyaw)), 2),
             "stopped_found": found, "end_reason": end_reason, "last_answer": answer, "steps": step + 1,
             "path_length_m": round(path_len, 2), "mapping_updates": n_maps,
             "submaps": len(self.mapper.submap_manager.submaps), "seconds": round(time.time() - t0, 1),
             "seconds_per_map_update": round(map_time / max(n_maps, 1), 2),
             "gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
             "observed_area_m2": round(self.explorer.coverage_cells() * self.explorer.cell ** 2, 1),
             "navigable_area_m2": round(self.navigable_area_m2, 1),
             "vlm_queries": len(ev["vlm"]), "approaches": len(ev["approaches"]),
             "stuck_events": len(ev["stuck"]), "collision_steps": len(ev["collisions"]),
             "corner_cuts": len(ev["crossings"])}
        if self.gt is not None:
            d_end = self.gt.dist_xy(pos)
            success = bool(found and d_end <= SUCCESS_RADIUS)
            # SPL / path ratio only when the target wasn't already within reach at the start (needed path >= 0.5 m).
            spl_ok = np.isfinite(shortest) and shortest >= 0.5
            r.update(success=success, false_stop=bool(found and not success), miss=not found,
                     end_dist_to_target_m=round(d_end, 2), shortest_path_m=round(shortest, 2),
                     spl=round(success * shortest / max(path_len, shortest), 3) if spl_ok else None,
                     path_ratio=round(min(1.0, shortest / path_len), 3) if spl_ok and success and path_len > 0 else None,
                     first_seen_step=first_seen)
            clip = ev["clip"]
            r.update(clip_frames_target_visible=len(clip),
                     clip_top1_on_target_rate=round(np.mean([c["top1_on_target"] for c in clip]), 3) if clip else None,
                     clip_mean_at_target=round(np.mean([c["clip_at_target"] for c in clip]), 3) if clip else None)
            appr = ev["approaches"]
            if appr:
                r["candidate_precision"] = round(np.mean([a["dist_to_target_m"] <= 1.5 for a in appr]), 3)
            vq = ev["vlm"]
            if vq:
                r.update(llava_accuracy=round(np.mean([q["yes"] == q["target_in_scope"] for q in vq]), 3),
                         llava_false_yes=int(sum(q["yes"] and not q["target_in_scope"] for q in vq)),
                         llava_false_no=int(sum((not q["yes"]) and q["target_in_scope"] for q in vq)),
                         llava_mean_p_target_in_scope=_mean([q["p_yes"] for q in vq if q["target_in_scope"]]),
                         llava_mean_p_target_absent=_mean([q["p_yes"] for q in vq if not q["target_in_scope"]]),
                         llava_evidence_on_target=_mean([q["evidence_on_target"] for q in vq
                                                         if q.get("evidence_on_target") is not None]))
        r["events"] = ev
        r["series"] = self.series
        return r

    # --- sim-to-real noise (Round 5) -------------------------------------------------------
    def _drift_T(self):
        """Belief-from-true transform: rotation by the accumulated yaw error about the start, plus position error."""
        T = np.eye(4)
        c, s = math.cos(self._dyaw), math.sin(self._dyaw)
        R = np.array([[c, -s], [s, c]])
        T[:2, :2] = R
        T[:2, 3] = self._drift_origin - R @ self._drift_origin + self._dxy
        return T

    def _noisy_depth(self, depth):
        if self.depth_noise <= 0:
            return depth
        d = depth + self.noise_rng.normal(0, 1, depth.shape).astype(np.float32) * self.depth_noise * depth ** 2
        d[self.noise_rng.random(depth.shape) < 0.02] = 0          # dropped pixels, as in stereo depth
        return np.clip(d, 0, None).astype(np.float32)

    # --- CLIP ----------------------------------------------------------------------------
    def _rel_full(self):
        """Task relevancy of the latest mapped frame from the full 512-d features (HxW numpy)."""
        last = self.mapper.last
        with torch.no_grad():
            rel = self.mapper.lfm.clipdino.get_relevancy(last["feat_full"].unsqueeze(0))[0][1]
        return rel.float().cpu().numpy()

    def _detect_candidate(self, rel_full):
        """3D position (median) of task-relevant pixels in the latest mapped frame, or None."""
        last = self.mapper.last
        depth = last["depth"].cpu().numpy()
        trig = (rel_full > self.check_rel) & (depth > 0)
        if 100 * trig.mean() < self.min_trigger_pct:
            return None
        v, u = np.nonzero(trig)
        z = depth[v, u]
        fx, fy, cx, cy = self.env.intrinsics
        xyz = np.median((last["pose"] @ np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)]))[:3], axis=1)
        if any(np.linalg.norm(xyz[:2] - r[:2]) < self.reject_radius for r in self.rejected):
            return None
        return xyz

    def _trigger_xyz(self, mask):
        """Median 3D point of the latest mapped frame's pixels in `mask` within the paper check's depth range."""
        last = self.mapper.last
        depth = last["depth"].cpu().numpy()
        trig = mask & (depth > 0) & (depth < self.paper_check_depth)
        if not trig.any():
            return None
        v, u = np.nonzero(trig)
        z = depth[v, u]
        fx, fy, cx, cy = self.env.intrinsics
        return np.median((last["pose"] @ np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z, np.ones_like(z)]))[:3],
                         axis=1)

    # --- ours: approach / verify ------------------------------------------------------------
    def _start_approach(self, target_xyz, step, why, viewpoint=None):
        """Walk toward a candidate. With the viewpoint it was seen from, stop `approach_dist` short of it ALONG THAT
        LINE OF SIGHT: that space was just seen to be open. Snapping the object itself to the nearest walkable floor
        can land on the far side of the wall it hangs on (docs/engineering_log.md, A42)."""
        self.mode, self.target, self.approach_step, self.yes_streak = "approach", np.asarray(target_xyz), step, 0
        self._looks = []                                  # P(yes) of each verification look at this candidate
        goal = self.target[:2]
        if viewpoint is not None:
            ray = self.target[:2] - np.asarray(viewpoint)
            dist = float(np.linalg.norm(ray))
            goal = np.asarray(viewpoint) if dist <= self.approach_dist else self.target[:2] - ray / dist * self.approach_dist
        self.goal, self.goal_kind, self.waypoints = goal, "verify", []
        self._snap()
        a = {"step": step, "target": self.target.round(2).tolist(), "why": why}
        if self.gt is not None:
            a["dist_to_target_m"] = round(self.gt.dist_xy(self.target[:2]), 2)
        self.events["approaches"].append(a)
        self.log(f"[step {step}] approaching candidate {self.target[:2].round(2).tolist()} ({why})"
                 + (f", {a['dist_to_target_m']} m from the real {self.task}" if self.gt is not None else ""))
        if self.goal is None:            # not near walkable floor: verify from here
            self.mode = "face"
        elif self.imagine and self.verifier is not None and self._cur is not None and                 np.linalg.norm(self._belief_pos - self.goal) > 0.5 and self._imagine(step, a):
            self._reject(step, "imagined view: clearly no")

    def _imagine(self, step, a):
        """Step 5: render the map from the verify standpoint (self.goal, camera height, facing the candidate) and ask
        LLaVA the crop question there. Also asks about a crop of the CURRENT image (control: does rendering add
        anything over looking harder at what is already in view?). Returns True when the drive should be skipped."""
        rgb, c2w = self._cur
        eye = np.array([self.goal[0], self.goal[1], c2w[2, 3]])
        f = np.append(self.target[:2] - self.goal, 0.0)
        f /= max(np.linalg.norm(f), 1e-6)
        right = np.cross(f, [0.0, 0.0, 1.0])
        right /= max(np.linalg.norm(right), 1e-6)
        C = np.eye(4)
        C[:3, 0], C[:3, 1], C[:3, 2], C[:3, 3] = right, np.cross(f, right), f, eye   # x right, y down, z forward
        img, sil = self.mapper.render_view(C)
        q = self.verifier.question(self.check_phrase, crop=True)
        out = {"standpoint": eye[:2].round(2).tolist(), "from_m": round(float(np.linalg.norm(self._belief_pos - self.goal)), 2)}
        box, hbox = self._crop_box(C), self._crop_box(c2w)
        if img is not None and box is not None:
            x0, y0, s = box
            out["cover"] = round(float(sil[y0:y0 + s, x0:x0 + s].mean()), 3)
            out["p_render"] = round(self.verifier.p_yes(img[y0:y0 + s, x0:x0 + s], q), 3)
        here, here_sil = self.mapper.render_view(c2w)           # fidelity: the map rendered where the camera IS
        if here is not None:                                      # (PSNR on covered pixels; SplaTAM reports PSNR)
            m = here_sil > 0.5
            if m.any():
                mse = float(np.mean((here[m].astype(np.float32) - rgb[m].astype(np.float32)) ** 2))
                out["psnr_here"] = round(10 * np.log10(255.0 ** 2 / max(mse, 1e-6)), 2)
        if hbox is not None:
            x0, y0, s = hbox
            out["p_here"] = round(self.verifier.p_yes(rgb[y0:y0 + s, x0:x0 + s], q), 3)
        gate = bool(self.imagine_gate and out.get("p_render") is not None and out["cover"] >= self.imagine_cover
                    and out["p_render"] < self.imagine_no)
        out["skipped_drive"] = gate
        a["imagine"] = out
        self.log(f"[step {step}] imagined view from {out['from_m']} m away: P(yes) render {out.get('p_render')}, "
                 f"here {out.get('p_here')}, map cover {out.get('cover')}" + (" -> skip the drive" if gate else ""))
        if img is not None:
            tile = img.copy()
            if box is not None:
                x0, y0, s = box
                tile[y0:y0 + 2, x0:x0 + s] = tile[y0 + s - 2:y0 + s, x0:x0 + s] = (255, 0, 255)
                tile[y0:y0 + s, x0:x0 + 2] = tile[y0:y0 + s, x0 + s - 2:x0 + s] = (255, 0, 255)
            self.llava_panel = {"image": tile, "why": None, "box": None, "step": step,
                                "p_yes": out.get("p_render") or 0.0, "title": "Imagined view (robot's own map)"}
            if self.log_dir:
                sil3 = (np.repeat(sil[..., None], 3, 2) * 255).astype(np.uint8)
                imageio.imwrite(os.path.join(self.log_dir, "vlm", f"step{step:04d}_imagine.jpg"), np.hstack([rgb, tile, sil3]))
        return gate

    def _reject(self, step, why):
        self.rejected.append(self.target)
        if self.events["approaches"]:
            self.events["approaches"][-1]["outcome"] = f"rejected: {why}"
            self.events["approaches"][-1]["looks"] = list(getattr(self, "_looks", []))
        self.mode, self.target, self.goal, self.yes_streak = "search", None, None, 0

    def _crop_box(self, c2w):
        """Square box (x0, y0, side) around the candidate in the current image covering ~3 m of scene; None if not in
        view. 3 m measured best (scripts/diag_crop_context.py): real TV P(yes) >= 0.81, lampshade/painting/plant
        <= 0.23. A 1.2 m crop showed the TV as a featureless black rectangle (0.27) and rated the lampshade higher (0.57)."""
        x, y, z = (np.linalg.inv(c2w) @ np.append(self.target, 1.0))[:3]
        if z < 0.3:
            return None
        fx, fy, cx, cy = self.env.intrinsics
        u, v = fx * x / z + cx, fy * y / z + cy
        h, w = self.env.height, self.env.width
        if not (0 <= u < w and 0 <= v < h):
            return None
        side = int(np.clip(3.0 * fx / z, 128, 240))
        return int(np.clip(u - side / 2, 0, w - side)), int(np.clip(v - side / 2, 0, h - side)), side

    def _query(self, step, rgb, depth, c2w, box, uvs, question=None):
        """Ask LLaVA (whole image if box is None, else the crop). Logs P(yes), ground truth and LLaVA heatmaps."""
        if box is None:
            yes, answer, p = self.verifier.ask(rgb, self.check_phrase, question=question)
            in_scope = bool(uvs)
        else:
            x0, y0, s = box
            p = self.verifier.p_yes(rgb[y0:y0 + s, x0:x0 + s], self.verifier.question(self.check_phrase, crop=True))
            yes = p > self.p_yes_th
            answer = f"LLaVA on crop: P(yes) = {p:.2f} -> {'yes' if yes else 'no'}"
            in_scope = any(x0 <= u < x0 + s and y0 <= v < y0 + s for u, v in uvs)
        q = {"step": step, "yes": bool(yes), "p_yes": round(p, 3), "answer": answer, "crop": box,
             "target_in_view": bool(uvs), "target_in_scope": in_scope}
        if self.target is not None:
            q["distance_to_candidate_m"] = round(float(np.linalg.norm(self.env.position_atlas()[:2] - self.target[:2])), 2)
        if self.llava_maps:
            where = self.verifier.window_map(rgb, self.check_phrase)
            why, _ = self.verifier.evidence_map(rgb, self.check_phrase)
            if uvs and why.max() > 0:
                q["evidence_on_target"] = round(float(max(clip_at(why, uv, 20) for uv in uvs) / why.max()), 3)
            self.llava_panel = {"image": rgb, "where": where, "why": why, "step": step, "p_yes": p, "box": box}
            if self.log_dir:
                tiles = [rgb, relevancy_overlay(rgb, where), relevancy_overlay(rgb, why / max(why.max(), 1e-6))]
                if box is not None:
                    tiles[0] = rgb.copy()
                    x0, y0, s = box
                    tiles[0][y0:y0 + 2, x0:x0 + s] = tiles[0][y0 + s - 2:y0 + s, x0:x0 + s] = (255, 0, 255)
                    tiles[0][y0:y0 + s, x0:x0 + 2] = tiles[0][y0:y0 + s, x0 + s - 2:x0 + s] = (255, 0, 255)
                imageio.imwrite(os.path.join(self.log_dir, "vlm", f"step{step:04d}_{'yes' if yes else 'no'}.jpg"),
                                np.hstack(tiles))
        self.events["vlm"].append(q)
        self.series["vlm"].append((step, round(p, 3)))
        self.log(f"[step {step}] LLaVA P(yes)={p:.2f} ({'crop' if box else 'whole image'}), target in scope: {in_scope}")
        return q

    def _best_remaining_spot(self):
        """Most task-relevant place in the WHOLE map (offloaded submaps too), not yet rejected; 3D.
        Round 4 only looked at the GPU-resident local map, so with a reused map a target seen earlier (in an offloaded
        submap) was invisible and the next task ended after 1 step (A47)."""
        if self.mapper.first:
            return None
        floor = float(self.env.position[1])
        pts, rel = self.mapper.all_means_relevancy()
        keep = (pts[:, 2] > floor + 0.15) & (pts[:, 2] < floor + 1.9) & (rel > self.check_rel)
        spots = []
        if keep.any():
            pts, rel = pts[keep], rel[keep]
            cells = np.floor(pts[:, :2] / 0.5).astype(int)
            uniq, inv = np.unique(cells, axis=0, return_inverse=True)
            for k in range(len(uniq)):
                m = inv.ravel() == k
                if m.sum() >= 20:
                    spots.append((pts[m].mean(0), float(rel[m].mean())))
        spots = [s for s in spots if all(np.linalg.norm(s[0][:2] - rj[:2]) > self.reject_radius for rj in self.rejected)]
        return max(spots, key=lambda s: s[1])[0] if spots else None

    # --- search: plan / explore ---------------------------------------------------------------
    def _map_frontiers(self, dilate=True):
        """Frontier cells of the robot's own Gaussian map (used with ATLAS's planner; ATLAS itself has no exploration
        term, A8/A76): floor cells (Gaussians < floor + 0.15 m) with no obstacle Gaussian (floor + 0.15 .. 1.5 m) within
        one cell, next to a cell where the map has nothing at all. Cells accumulate over ALL submaps: the local submap
        alone forgets everything behind the robot after a switch, which made the robot declare the house explored
        with a third of it seen (A81).
        A cell counts as unknown only if neither the map nor any depth reading has touched it: the Gaussian map alone
        leaves holes on seen floor, which stayed "frontiers" forever and, with reached goals excluded at 0.75 m, used up
        the frontier list with half the house unseen (A83). dilate=False drops the one-cell obstacle margin (fallback
        for cramped starts, where the margin removed every floor cell)."""
        m = self.mapper
        if m.first:
            return None
        world = m.local_means_world()
        world = (world if torch.is_tensor(world) else torch.as_tensor(world)).detach().float().cpu().numpy()
        floor = float(self.env.position[1])
        cell = self.explorer.cell
        z = world[:, 2]
        ij = np.floor(world[:, :2] / cell).astype(np.int64)
        self._fl_seen |= {tuple(c) for c in np.unique(ij[z < floor + 0.15], axis=0)}
        self._ob_seen |= {tuple(c) for c in np.unique(ij[(z >= floor + 0.15) & (z < floor + 1.5)], axis=0)}
        fl, ob = self._fl_seen, self._ob_seen
        if self.explore_v4:      # obstacle evidence cleared by clean depth rays (>= 3 passes, more than twice the hits)
            ob = {c for c in ob if not (self._carve.get(c, 0) >= 3 and self._carve[c] > 2 * self._ohit.get(c, 0))}
        known = fl | ob | self.explorer.observed
        near_ob = {(a + da, b + db) for a, b in ob for da in (-1, 0, 1) for db in (-1, 0, 1)} if dilate else ob
        free = fl - near_ob
        fr = [(a, b) for a, b in free
              if any((a + da, b + db) not in known for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)))]
        if dilate:
            self._fr_stats = {"floor": len(fl), "obstacle": len(ob), "free": len(free), "frontier": len(fr)}
            self._free, self._known = free, known
        return (np.asarray(fr, float) + 0.5) * cell if fr else None


    def _standpoint(self, g):
        """v4: a free cell ~1.75 m back from frontier g on its known side, so its unknown neighbour is looked at from
        outside the camera's blind zone. Sets self._look_at (a point on the unknown side). Falls back to g."""
        cell = self.explorer.cell
        a, b = (int(x) for x in np.floor(g / cell))
        unk = [(da, db) for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (a + da, b + db) not in self._known]
        if not unk:
            self._look_at = None
            return g
        d = np.mean(np.asarray(unk, float), axis=0)
        d = d / max(np.linalg.norm(d), 1e-6)
        self._look_at = g + d * cell
        if not self._free:
            return g
        want = g - d * 1.75
        c = (np.asarray(list(self._free), float) + 0.5) * cell
        k = int(np.argmin(np.linalg.norm(c - want, axis=1)))
        return c[k] if np.linalg.norm(c[k] - want) < 0.75 else g

    def _observe_cells(self, depth, c2w):
        h, w = depth.shape
        fx, fy, cx, cy = self.env.intrinsics
        v, u = np.mgrid[0:h:4, 0:w:4]
        z = depth[::4, ::4]
        ok = (z > 0.1) & (z < self.mapper.max_depth)
        pts = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok], np.ones(ok.sum())])
        hit = (c2w @ pts)[:3].T
        self.explorer.observe(hit[:, :2])
        if self.explore_v4 and len(hit):     # free-space carving along each ray, obstacle band floor + 0.15 .. 1.0 m
            floor, cell, cam = float(self.env.position[1]), self.explorer.cell, np.asarray(c2w)[:3, 3]
            band = lambda q: q[(q[:, 2] >= floor + 0.15) & (q[:, 2] < floor + 1.0)]
            through = np.concatenate([cam + t * (hit - cam) for t in (0.2, 0.4, 0.6, 0.8)])
            for d, q in ((self._ohit, band(hit)), (self._carve, band(through))):
                if len(q):
                    cs, ns = np.unique(np.floor(q[:, :2] / cell).astype(np.int64), axis=0, return_counts=True)
                    for c, n in zip(map(tuple, cs), ns):
                        d[c] = d.get(c, 0) + int(n)

    def _replan(self, json_data, step):
        """Semantic plan, else exploration, else (ours) re-check the best spot. Returns False when nothing is left."""
        pos = self._belief_pos                                  # the planner works in the (believed) map frame
        waypoints = self.planner.plan(json_data, pos) if json_data is not None else []
        waypoints = [w for w in waypoints if all(np.linalg.norm(np.asarray(w) - f) > 0.5 for f in self.explorer.failed)]
        self.waypoints = [np.asarray(w) for w in waypoints]
        if self.waypoints:
            self.goal_kind = "semantic"
            self._next_waypoint()
            return True
        if self.lp is not None:      # ATLAS planner: explore to frontiers of the robot's own map, not navmesh samples
            fxy = self._map_frontiers()
            g = self.explorer.goal_frontier(fxy, pos)
            if fxy is not None and len(fxy):
                far = np.linalg.norm(np.asarray(fxy) - np.asarray(pos), axis=1) > self.explorer.min_goal_dist
                self._fr_stats.update(beyond_min_dist=int(far.sum()),
                                      usable=int(self.explorer.usable(np.asarray(fxy), pos).sum()))
            if g is None:                                       # cramped start: retry without the obstacle margin
                g = self.explorer.goal_frontier(self._map_frontiers(dilate=False), pos)
                self._fr_stats["undilated_fallback"] = g is not None
            self.frontier_log.append({"step": step, "failed_goals": len(self.explorer.failed),
                                      "reached_goals": len(self.explorer.reached),
                                      "goal": None if g is None else [round(float(v), 2) for v in g], **self._fr_stats})
        else:
            g = self.explorer.goal(self.candidates, pos)
        if g is not None:
            self.goal, self.goal_kind = g, "explore"
            if self.lp is not None and self.explore_v4:
                self._look_frontier = np.asarray(g, float)
                self.goal = self._standpoint(self._look_frontier)
            self._snap()
            return True
        if self.stop_rule == "ours" and self.verifier is not None:
            spot = self._best_remaining_spot()
            if spot is not None:
                self._start_approach(spot, step, "no goals left: re-check most relevant spot")
                return True
        return self.stop_rule == "paper"     # the paper rule has no "not found" ending: it keeps turning

    def _next_waypoint(self):
        self.goal = self.waypoints.pop(0) if self.waypoints else None
        self._snap()

    def _snap(self):
        if self.lp is not None:                 # no navmesh snapping: the map-based planner goes to the raw goal
            self.goal_hab = self.goal
            return
        self.goal_hab = self.env.snap_goal(self.goal) if self.goal is not None else None
        if self.goal is not None and self.goal_hab is None:
            self.explorer.failed.append(self.goal)
            self.goal = None

    def _next_action(self, step):
        if self._look is not None:             # v4: face the frontier's unknown side, then hold for one map update
            diff = _wrap(math.atan2(*(self._look - self._belief_pos)[::-1]) - self._heading)
            self._look_t += 1
            if abs(diff) > self.face_tol and self._look_t <= 18:
                return "turn_left" if diff > 0 else "turn_right"
            if step % self.map_every == 0 or self._look_t > 18 + self.map_every:   # mapped while facing it
                self.explorer.reached.append(self._look_frontier)
                self._look, self._look_frontier, self._look_at = None, None, None
            return "turn_left" if self._look_t % 2 else "turn_right"     # small wiggle, keeps facing it
        if self.goal is None or self.goal_hab is None:
            return "turn_left"
        if self.lp is not None:
            path = [np.asarray(self.goal)] + (list(self.waypoints) if self.goal_kind == "semantic" else [])
            self.lp.final_tol = (self.lp.p["ftr_goal_tol"] if self.goal_kind in ("semantic", "explore")
                                 else 0.25 if self.goal_kind == "final" else self.lp.p["goal_tol"])
            key = (self.goal_kind, tuple(np.round(np.asarray(self.goal, float), 2)))
            replan = key != self._lp_goal or step % self.map_every == 0      # paper: continuous planner at 1 Hz
            self._lp_goal = key
            a = self.lp.next_action(self.mapper, path, replan)
        else:
            a = self.env.next_action(self.goal_hab)
        if a is None or a == "unreachable":    # reached (or can't reach) this waypoint
            if self.goal_kind == "final":      # at the object (or as close as walkable): report next step
                self.goal = None
                return "turn_left"
            if self.goal_kind == "verify":
                if a == "unreachable":
                    self._reject(step, "unreachable")
                else:
                    self.mode, self.goal = "face", None
                return "turn_left"
            if a is None and self.goal_kind == "explore" and self.lp is not None and self.explore_v4 \
                    and self._look_frontier is not None and self._look_at is not None:
                self._look, self._look_t, self.goal = self._look_at, 0, None    # v4: look before calling it reached
                return "turn_left"
            if a is None and self.goal_kind == "explore" and self.lp is not None:
                self.explorer.reached.append(np.asarray(self._look_frontier if self._look_frontier is not None
                                                        else self.goal))   # only its own cell is excluded (A83)
                self._look_frontier = None
            elif a == "unreachable" or self.goal_kind == "explore":
                self.explorer.failed.append(self.goal)
                if self._look_frontier is not None:
                    self.explorer.failed.append(self._look_frontier)
                    self._look_frontier = None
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
        goal = self.goal if self.target is None else self.target[:2]
        targets = self.gt.pts[:, :2] if self.gt is not None else ()
        return self.topdown.render(xy, rel, trail, goal, self.goal_kind, regions, (pos, heading),
                                   rejected=[r[:2] for r in self.rejected], targets=targets)


def _mean(xs):
    return round(float(np.mean(xs)), 3) if xs else None
