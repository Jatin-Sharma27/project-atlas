"""ATLAS Navigator (Ong et al., 2026) ported from a ROS robot stack to a Habitat-Sim simulation."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Vendored ATLAS modules (`core.*`, `utils.*`) and CLIP-DINOiser (`clip_dinoiser`) live here.
sys.path.insert(0, os.path.join(ROOT, "third_party", "atlas"))

# Load both Gaussian rasterizers with private (RTLD_LOCAL) symbols BEFORE habitat_sim is imported.
# They are compiled from the same C++ sources (3 vs 12 channels) and export identical symbol names.
# habitat_sim switches Python's dlopen flags to RTLD_GLOBAL; a rasterizer loaded after that exposes its
# symbols process-wide and the 12-channel module ends up calling the 3-channel module's kernels
# (docs/engineering_log.md, A27).
try:
    import torch  # noqa: F401  (the extensions link against libtorch)
except ImportError:   # CPU-only machine (e.g. running tests/test_logic.py on a laptop): nothing to load
    torch = None
if torch is not None and hasattr(sys, "getdlopenflags"):
    _flags = sys.getdlopenflags()
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_LOCAL)
    import diff_gaussian_rasterization  # noqa: E402,F401
    import diff_gaussian_rasterization_multi  # noqa: E402,F401
    sys.setdlopenflags(_flags)
