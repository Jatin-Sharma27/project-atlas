"""Environment check for Project Atlas. Run inside a GPU job (see hpc/check_env.sbatch).

Checks, in order of how likely they are to block us:
  1. torch sees the GPU and supports its architecture
  2. the ATLAS Gaussian rasterizer renders on it
  3. Habitat-Sim renders headless (EGL) on this GPU slice
  4. CLIP-DINOiser loads and produces features for a Habitat frame
Writes check_env_frame.png / check_env_relevancy.png to the output dir.
"""
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "atlas"))

DATA_DIR = os.environ.get("ATLAS_DATA", f"/scratch/{os.environ.get('USER', '')}/atlas_data")
OUT_DIR = os.environ.get("ATLAS_OUT", os.path.join(ROOT, "outputs", "check_env"))
TEST_SCENE = os.path.join(DATA_DIR, "scene_datasets", "habitat-test-scenes", "skokloster-castle.glb")
H, W = 240, 320

results = {}


def check(name):
    def wrap(fn):
        def run():
            t0 = time.time()
            try:
                out = fn()
                results[name] = f"OK ({time.time() - t0:.1f}s){'  ' + out if out else ''}"
            except Exception:
                traceback.print_exc()
                results[name] = "FAILED (see traceback above)"
        return run
    return wrap


@check("torch + GPU")
def check_torch():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    assert arch in torch.cuda.get_arch_list(), f"{arch} not in torch arch list {torch.cuda.get_arch_list()}"
    x = torch.randn(1024, 1024, device="cuda")
    (x @ x).sum().item()
    free, total = torch.cuda.mem_get_info()
    return f"{name}, {arch}, torch {torch.__version__}, {total / 2**30:.0f} GB"


@check("Gaussian rasterizer")
def check_rasterizer():
    import torch
    from diff_gaussian_rasterization import GaussianRasterizer as Renderer
    from utils.recon_helpers import setup_camera
    from utils.slam_helpers import params2rendervar

    n = 2000
    params = {
        "means3D": torch.rand(n, 3, device="cuda") * 2 - 1 + torch.tensor([0, 0, 3.0], device="cuda"),
        "rgb_colors": torch.rand(n, 3, device="cuda"),
        "unnorm_rotations": torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(n, 1),
        "logit_opacities": torch.zeros(n, 1, device="cuda"),
        "log_scales": torch.full((n, 1), np.log(0.02), device="cuda"),
    }
    k = np.array([[W / 2, 0, W / 2], [0, W / 2, H / 2], [0, 0, 1]])
    cam = setup_camera(W, H, k, np.eye(4))
    im, radius, _ = Renderer(raster_settings=cam)(**params2rendervar(params))
    assert im.shape == (3, H, W) and im.abs().sum() > 0, "empty render"
    import diff_gaussian_rasterization_multi  # noqa: F401  (feature renderer, import check only)
    return f"rendered {int((radius > 0).sum())} visible Gaussians"


frame = {}


@check("Habitat-Sim headless render")
def check_habitat():
    import habitat_sim
    assert os.path.isfile(TEST_SCENE), f"test scene missing: {TEST_SCENE} (run hpc/setup_env.sh)"
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = TEST_SCENE
    sim_cfg.gpu_device_id = -1   # MIG slices: no CUDA<->EGL matching, render with Mesa llvmpipe (see hpc/common.sh)
    specs = []
    for uuid, kind in [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]:
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution, s.position = uuid, kind, [H, W], [0.0, 1.25, 0.0]
        specs.append(s)
    agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
    try:
        if sim.pathfinder.is_loaded:
            state = habitat_sim.AgentState()
            state.position = sim.pathfinder.get_random_navigable_point()
            sim.get_agent(0).set_state(state)
        t0 = time.time()
        for _ in range(20):
            obs = sim.step("turn_left")
        fps = 20 / (time.time() - t0)
        rgb = obs["rgb"][..., :3]
        assert rgb.std() > 1, "rendered image is blank"
        frame["rgb"], frame["depth"] = rgb.copy(), obs["depth"].copy()
        import imageio
        os.makedirs(OUT_DIR, exist_ok=True)
        imageio.imwrite(os.path.join(OUT_DIR, "check_env_frame.png"), rgb)
        return f"{fps:.0f} steps/s, navmesh {'loaded' if sim.pathfinder.is_loaded else 'MISSING'}"
    finally:
        sim.close()


@check("CLIP-DINOiser features")
def check_clipdino():
    import torch
    from core.language_features import LanguageFeaturesManager
    assert "rgb" in frame, "needs the Habitat frame from the previous check"
    lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24,
                                  data_path=os.path.join(ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt"))
    lfm.set_prompt("painting,background")
    color = torch.from_numpy(frame["rgb"]).cuda().float().permute(2, 0, 1) / 255
    feat, _ = lfm.get_features(color)
    rel = lfm.get_relevancy(feat)[0].cpu().numpy()
    import imageio
    imageio.imwrite(os.path.join(OUT_DIR, "check_env_relevancy.png"), (rel * 255).astype(np.uint8))
    return f"features {tuple(feat.shape)}, 'painting' relevancy max {rel.max():.2f}"


if __name__ == "__main__":
    for fn in (check_torch, check_rasterizer, check_habitat, check_clipdino):
        fn()
    print("\n================ SUMMARY ================")
    for k, v in results.items():
        print(f"{k:32s} {v}")
    sys.exit(0 if all(v.startswith("OK") for v in results.values()) else 1)
