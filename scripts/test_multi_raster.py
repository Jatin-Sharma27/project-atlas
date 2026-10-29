"""How many channels does diff_gaussian_rasterization_multi actually output? (GPU, seconds)"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402,F401
import diff_gaussian_rasterization as base  # noqa: E402
import diff_gaussian_rasterization_multi as multi  # noqa: E402
from utils.recon_helpers import setup_camera  # noqa: E402

print("multi module:", multi.__file__, "| _C:", multi._C.__file__)
print("base  module:", base.__file__, "| _C:", base._C.__file__)
W, H, n = 320, 240, 2000
cam = setup_camera(W, H, np.array([[160, 0, 160], [0, 160, 120], [0, 0, 1]]), np.eye(4))
means = torch.rand(n, 3, device="cuda") * 2 - 1 + torch.tensor([0, 0, 3.0], device="cuda")
common = dict(means3D=means, rotations=torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(n, 1),
              opacities=torch.full((n, 1), 0.9, device="cuda"), scales=torch.full((n, 3), 0.03, device="cuda"))
for name, R, settings_cls in [("multi, base settings", multi.GaussianRasterizer, None),
                              ("multi, multi settings", multi.GaussianRasterizer, multi.GaussianRasterizationSettings)]:
    s = cam if settings_cls is None else settings_cls(**cam._asdict())
    for ch in (3, 12):
        try:
            out = R(raster_settings=s)(colors_precomp=torch.rand(n, ch, device="cuda"),
                                       means2D=torch.zeros(n, 3, device="cuda", requires_grad=True), **common)
            print(f"{name:24s} colors {ch:2d} -> output {tuple(out[0].shape)}")
        except Exception as e:
            print(f"{name:24s} colors {ch:2d} -> ERROR {e}")
