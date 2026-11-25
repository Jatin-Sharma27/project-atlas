"""Thin Habitat-Sim wrapper: an agent with an RGB-D camera that ATLAS can map from and drive around."""
import math

import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis, quat_to_coeffs

from atlas_sim.frames import atlas_to_habitat, habitat_sensor_to_cam2world, habitat_to_atlas


class HabitatEnv:
    def __init__(self, scene, width=320, height=240, hfov=90.0, sensor_height=1.25,
                 forward_step=0.25, turn_deg=10.0, goal_radius=0.5, seed=0, dataset_config=None, semantic=False,
                 navmesh=None):
        """navmesh: None = the scene's own; a .navmesh path; or "static_objects" = recompute from the stage + all
        furniture objects (ReplicaCAD ships a navmesh of the empty stage, so the agent would walk through sofas)."""
        self.width, self.height, self.hfov = width, height, hfov
        self.rng = np.random.default_rng(seed)

        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = scene
        if dataset_config:   # e.g. mp3d.scene_dataset_config.json: orients the render vs. semantic meshes
            sim_cfg.scene_dataset_config_file = dataset_config
        sim_cfg.gpu_device_id = -1   # MIG slices: render with Mesa llvmpipe (see hpc/common.sh)
        sim_cfg.random_seed = seed
        sensors = []
        kinds = [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]
        if semantic:          # per-pixel object ids (labelled datasets only); used for evaluation, never by the agent
            kinds.append(("semantic", habitat_sim.SensorType.SEMANTIC))
        self.semantic = semantic
        for uuid, kind in kinds:
            s = habitat_sim.CameraSensorSpec()
            s.uuid, s.sensor_type, s.resolution = uuid, kind, [height, width]
            s.position, s.hfov = [0.0, sensor_height, 0.0], hfov
            sensors.append(s)
        agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=sensors)
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=forward_step)),
            "turn_left": habitat_sim.agent.ActionSpec("turn_left", habitat_sim.agent.ActuationSpec(amount=turn_deg)),
            "turn_right": habitat_sim.agent.ActionSpec("turn_right", habitat_sim.agent.ActuationSpec(amount=turn_deg)),
        }
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
        if navmesh == "static_objects":
            rom = self.sim.get_rigid_object_manager()
            for h in rom.get_object_handles():
                rom.get_object_by_handle(h).motion_type = habitat_sim.physics.MotionType.STATIC
            ns = habitat_sim.NavMeshSettings()
            ns.set_defaults()
            ns.include_static_objects = True
            self.sim.recompute_navmesh(self.sim.pathfinder, ns)
        elif navmesh:
            self.sim.pathfinder.load_nav_mesh(navmesh)
        assert self.sim.pathfinder.is_loaded, f"no navmesh for {scene}"
        self.sim.pathfinder.seed(seed)
        self.agent = self.sim.get_agent(0)
        self.follower = self.sim.make_greedy_follower(0, goal_radius=goal_radius)
        self.last_collided, self.last_crossing = False, False

        f = width / (2 * math.tan(math.radians(hfov) / 2))
        self.intrinsics = (f, f, width / 2, height / 2)   # fx, fy, cx, cy (square pixels)

    # --- agent state ------------------------------------------------------------------
    def reset(self, start=None, yaw_deg=None):
        """Place the agent at `start` (Habitat coords) or a random navigable point."""
        state = habitat_sim.AgentState()
        state.position = np.asarray(start if start is not None else self.sim.pathfinder.get_random_navigable_point())
        yaw = math.radians(yaw_deg if yaw_deg is not None else self.rng.uniform(0, 360))
        state.rotation = quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
        self.agent.set_state(state)
        return self.observe()

    def reset_good(self, tries=60, headings=4, min_valid=0.85):
        """Random start whose views (all headings) see real geometry, not holes in the scan."""
        best, best_score = None, -1.0
        for _ in range(tries):
            start = np.asarray(self.sim.pathfinder.get_random_navigable_point())
            scores = []
            for k in range(headings):
                rgb, depth, _ = self.reset(start, yaw_deg=360 * k / headings)
                scores.append(((depth > 0.3) & (rgb.mean(-1) > 12)).mean())
            if min(scores) > best_score:
                best, best_score = start, min(scores)
            if best_score >= min_valid:
                break
        return self.reset(best, yaw_deg=self.rng.uniform(0, 360))

    def observe_at_sensor_pose(self, position, quat_xyzw):
        """Render every sensor at an exact camera pose (Habitat world frame), as HOV-SG's
        gen_hm3dsem_walks_from_poses.py does: sensor states set directly, not inferred from the agent body."""
        from habitat_sim.utils.common import quat_from_coeffs
        state = self.agent.get_state()
        q = quat_from_coeffs(np.asarray(quat_xyzw, dtype=np.float64))
        for k in state.sensor_states:
            state.sensor_states[k].position = np.asarray(position, dtype=np.float64)
            state.sensor_states[k].rotation = q
        self.agent.set_state(state, reset_sensors=True, infer_sensor_states=False)
        return self.observe()

    def save_state(self):
        return self.agent.get_state()

    def restore_state(self, state):
        self.agent.set_state(state)
        return self.observe()

    def semantic_frame(self):
        """Per-pixel object ids of the current view (evaluation only)."""
        if getattr(self, "_last_sem", None) is not None:          # rendered with the last observe(): no second render
            return self._last_sem
        return self.sim.get_sensor_observations()["semantic"].astype(np.int64)

    def observe(self):
        obs = self.sim.get_sensor_observations()
        self._last_sem = obs["semantic"].astype(np.int64) if self.semantic else None
        s = self.agent.get_state().sensor_states["rgb"]
        cam2world = habitat_sensor_to_cam2world(s.position, quat_to_coeffs(s.rotation))
        return obs["rgb"][..., :3].copy(), obs["depth"].astype(np.float32), cam2world

    def step(self, action):
        before = self.position
        obs = self.sim.step(action)
        self.last_collided = bool(obs.get("collided", False))        # Habitat's own collision flag
        self.last_crossing = self._crosses_non_navigable(before, self.position)
        return self.observe()

    def is_navigable(self, p):
        return bool(self.sim.pathfinder.is_navigable(np.asarray(p, dtype=np.float32), 0.5))

    def _crosses_non_navigable(self, a, b, samples=6):
        """Did the straight move a -> b pass over floor that isn't walkable (i.e. through a wall)?"""
        if np.linalg.norm(b - a) < 1e-3:
            return False
        return any(not self.is_navigable(a + (b - a) * t) for t in np.linspace(0, 1, samples))

    @property
    def position(self):
        return np.asarray(self.agent.get_state().position)

    def position_atlas(self):
        return habitat_to_atlas(self.position)

    # --- navigation -------------------------------------------------------------------
    def snap_goal(self, atlas_xy):
        """ATLAS (x, y) on the current floor -> nearest navigable Habitat point, or None."""
        p = atlas_to_habitat([atlas_xy[0], atlas_xy[1], 0.0])
        p[1] = self.position[1]
        snapped = np.asarray(self.sim.pathfinder.snap_point(p))
        return None if np.isnan(snapped).any() else snapped

    def next_action(self, goal_hab):
        """Greedy geodesic step toward the goal: an action name, None at the goal, or 'unreachable'."""
        try:
            return self.follower.next_action_along(goal_hab)
        except habitat_sim.errors.GreedyFollowerError:
            return "unreachable"

    def geodesic(self, a, b):
        path = habitat_sim.ShortestPath()
        path.requested_start, path.requested_end = a, b
        return path.geodesic_distance if self.sim.pathfinder.find_path(path) else float("inf")

    def navigable_samples(self, n=1500):
        """Navigable points on the agent's floor (Habitat coords), for exploration targets."""
        y = self.position[1]
        pts = [np.asarray(self.sim.pathfinder.get_random_navigable_point()) for _ in range(n)]
        return np.array([p for p in pts if abs(p[1] - y) < 0.5])

    def topdown(self, meters_per_pixel=0.05):
        """Navigable-area image (rows = z, cols = x) and its Habitat-coordinate origin."""
        grid = self.sim.pathfinder.get_topdown_view(meters_per_pixel, self.position[1])
        return np.asarray(grid), np.asarray(self.sim.pathfinder.get_bounds()[0])

    def close(self):
        self.sim.close()
