"""Find a way to make Habitat-Sim render headless on a MIG slice.

Failure seen on the RTX PRO 6000 Blackwell MIG 1g.24gb slice:
  WindowlessEglApplication::tryCreateContext(): unable to find CUDA device 0 among 2 EGL devices
Magnum matches EGL devices to CUDA device IDs, which doesn't work under MIG. Each variant below runs in its
own subprocess (a failed context creation aborts the process), and reports whether a frame was rendered.
"""
import json
import os
import subprocess
import sys

SCENE = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", "skokloster-castle.glb")
NV_ONLY = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
MESA_ONLY = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"

CHILD = r"""
import json, sys, time, habitat_sim
gpu_id = int(sys.argv[1]); scene = sys.argv[2]
cfg = habitat_sim.SimulatorConfiguration(); cfg.scene_id = scene; cfg.gpu_device_id = gpu_id
s = habitat_sim.CameraSensorSpec(); s.uuid = "rgb"; s.resolution = [240, 320]; s.position = [0.0, 1.25, 0.0]
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=[s])]))
t0 = time.time()
for _ in range(30): obs = sim.step("turn_left")
print("RESULT " + json.dumps({"fps": round(30 / (time.time() - t0)), "std": float(obs["rgb"][..., :3].std())}))
import torch; print("RESULT_CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
import imageio; imageio.imwrite("outputs_egl_frame.png", obs["rgb"][..., :3])
sim.close()
"""

# Round 1 result: NVIDIA EGL exposes NO devices on the MIG slice (compute-only MIG profile), so hardware GL
# is unavailable. The 2 EGL devices are Mesa's; device 1 is EGL_MESA_device_software (llvmpipe, CPU).
# Round 2: select that software device without CUDA matching (gpu_device_id=-1).
SW = {"__EGL_VENDOR_LIBRARY_FILENAMES": MESA_ONLY, "LIBGL_ALWAYS_SOFTWARE": "1",
      "LP_NUM_THREADS": os.environ.get("SLURM_CPUS_PER_TASK", "4")}
# Round 2 result: Habitat ignores MAGNUM_DEVICE and always takes EGL device 0 = Mesa's view of the NVIDIA
# DRM node (no driver, /dev/dri/card1 not readable). Round 3: hide /dev/dri in a private user+mount
# namespace (`unshare`, no root needed) so Mesa's software device becomes device 0. CUDA uses /dev/nvidia*.
HIDE_DRI = ["unshare", "--user", "--map-root-user", "--mount", "sh", "-c",
            'mount -t tmpfs none /dev/dri && exec "$0" "$@"']
variants = [
    ("hide /dev/dri, id=-1", -1, {}),
    ("hide /dev/dri, id=-1, Mesa sw", -1, SW),
    ("hide /dev/dri, id=0, Mesa sw", 0, SW),
]
VERBOSE = len(sys.argv) > 1 and sys.argv[1] == "-v"

for name, gpu_id, extra in variants:
    env = {**os.environ, **extra, "MAGNUM_LOG": "verbose"}
    p = subprocess.run(HIDE_DRI + [sys.executable, "-c", CHILD, str(gpu_id), SCENE], env=env,
                       capture_output=True, text=True, timeout=180)
    res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    renderer = [l.strip() for l in (p.stdout + p.stderr).splitlines() if "Renderer:" in l or "Using" in l][:2]
    if res:
        r = json.loads(res[0][7:])
        ok = "OK  " if r["std"] > 1 else "BLANK"
        cuda = [l for l in p.stdout.splitlines() if l.startswith("RESULT_CUDA")]
        print(f"{ok} {name:42s} {r['fps']:5d} fps   {' | '.join(renderer)}   {cuda[0][12:] if cuda else ''}")
    else:
        err = [l for l in (p.stdout + p.stderr).splitlines() if l.strip() and "Habitat-Sim" not in l]
        print(f"FAIL {name:42s} exit={p.returncode}")
        for line in err[-(8 if VERBOSE else 1):]:
            print(f"       | {line[:150]}")
    sys.stdout.flush()
