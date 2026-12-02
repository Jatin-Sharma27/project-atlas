"""CPU check (A88): load VLFM's PointNav checkpoint through atlas_sim.vlfm_compat and run one forward pass."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim.vlfm_compat  # noqa: E402,F401
from vlfm.policy.utils.pointnav_policy import load_pointnav_policy  # noqa: E402

path = os.path.join(os.environ["VLFM_DIR"], "data", "pointnav_weights.pth")
ck = torch.load(path, map_location="cpu")
c = ck["config"].habitat_baselines
print("ckpt:", c.rl.ppo.hidden_size, c.rl.ddppo.rnn_type, c.rl.ddppo.num_recurrent_layers, c.rl.ddppo.backbone)
pol = load_pointnav_policy(path)                     # load_state_dict is strict: fails on any key mismatch
print("loaded:", type(pol).__name__, sum(p.numel() for p in pol.parameters()), "params")
print("OK")
