"""Make VLFM (written for habitat-baselines 0.2.4) run on habitat-baselines 0.3.x. Import before any vlfm module (A88).

Only constructor and config plumbing is changed; no policy behaviour.
"""
from habitat_baselines.rl.ppo.policy import Policy as _HBPolicy

# habitat-baselines 0.3.x: Policy.__init__(self, action_space) is required; VLFM (written for 0.2.4) calls
# super().__init__() with no argument and never reads _action_space. Default it to None (A88).
_hb_policy_init = _HBPolicy.__init__
_HBPolicy.__init__ = lambda self, action_space=None: _hb_policy_init(self, action_space)

# VLFM's PointNav checkpoint stores a habitat-baselines 0.2.4 config, where rl.policy is ONE policy config; 0.3.x
# from_config reads rl.policy[<agent name>] ("Key 'main_agent' not in 'PolicyConfig'", A88). Build the network from the
# same checkpoint fields directly. policy_config=None = categorical actions (the checkpoint's 4 discrete actions);
# aux losses are training-only.
from habitat_baselines.rl.ddppo.policy.resnet_policy import PointNavResNetPolicy as _PNPolicy


def _pointnav_from_config(cls, config, observation_space, action_space, **kwargs):
    hb = config.habitat_baselines
    return cls(observation_space=observation_space, action_space=action_space, hidden_size=hb.rl.ppo.hidden_size,
               rnn_type=hb.rl.ddppo.rnn_type, num_recurrent_layers=hb.rl.ddppo.num_recurrent_layers,
               backbone=hb.rl.ddppo.backbone, normalize_visual_inputs="rgb" in observation_space.spaces,
               force_blind_policy=hb.get("force_blind_policy", False), policy_config=None, aux_loss_config=None)


_PNPolicy.from_config = classmethod(_pointnav_from_config)
