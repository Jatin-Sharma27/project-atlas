import sys, math, time, numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim.local_planner as LP
from atlas_sim.local_planner import AtlasLocalPlanner
# wall along x = 2, from y=-4..4, with a gap |y| < gap/2; Gaussians every 5 cm, heights 0.2..1.0, radius 0.03
def wall(gap):
    ys = np.arange(-4, 4, 0.05); ys = ys[np.abs(ys) > gap / 2]
    zs = np.arange(0.2, 1.0, 0.1)
    P = np.array([[2.0, y, z] for y in ys for z in zs], np.float32)
    return torch.tensor(P), torch.full((len(P),), math.log(0.03))
class Env:
    def __init__(s): s.pos = np.array([0.0, 0.0, 0.0]); s.yaw = 0.0
    def observe(s):
        c2w = np.eye(4); c2w[:3, 2] = [math.cos(s.yaw), math.sin(s.yaw), 0]; return None, None, c2w
    def position_atlas(s): return s.pos.copy()
    def save_state(s): return (s.pos.copy(), s.yaw)
    def restore_state(s, st): s.pos, s.yaw = st[0].copy(), st[1]
    class _Sim:
        pass
class Sim:
    def __init__(s, e): s.e = e
    def step(s, a): s.e.yaw += math.radians(10) if a == "turn_left" else -math.radians(10)
class Mapper:
    def __init__(s, m, ls): s.m, s.params = m, {"log_scales": ls[:, None]}
    def local_means_world(s): return s.m
for gap, rs in [(2.0, 1.2), (2.0, 0.6), (1.0, 1.2), (1.0, 0.6), (0.6, 0.6)]:
    e = Env(); e.sim = Sim(e)
    m, ls = wall(gap)
    lp = AtlasLocalPlanner(e, robot_size=rs); lp.final_tol = 0.5
    mp = Mapper(m, ls); goal = np.array([4.0, 0.0]); path = [goal]
    crossed_wall_bad, steps = False, 0
    for steps in range(200):
        a = lp.next_action(mp, path, replan=(steps % 4 == 0))
        if a is None or a == "unreachable": break
        if a == "move_forward":
            nxt = e.pos + 0.25 * np.array([math.cos(e.yaw), math.sin(e.yaw), 0])
            if (e.pos[0] - 2) * (nxt[0] - 2) <= 0 and abs(e.pos[1]) > gap / 2: crossed_wall_bad = True
            e.pos = nxt
        elif a == "turn_left": e.yaw += math.radians(10)
        else: e.yaw -= math.radians(10)
    print(f"gap {gap} m robot {rs} m: result {a!r} at {e.pos[:2].round(2)}, steps {steps}, through wall {crossed_wall_bad}, {lp.summary()}")
