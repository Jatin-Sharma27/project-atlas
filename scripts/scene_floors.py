"""Part 2, more scenes: floors and walkable area of every labelled HM3D val scene, from the navmesh only (CPU).
A floor = a peak of walkable heights holding >= 5% of 3000 random navigable samples (same rule as label_hm3d.py, A61).
Also, per floor, which of the 8 tasks have a candidate answer category there (semantic.txt has no positions, so this
uses the scene's region-free category list only when the scene is single-floor; multi-floor scenes need label_hm3d)."""
import glob, json, os
import numpy as np
import habitat_sim
root = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d", "val")
out = {}
for d in sorted(glob.glob(os.path.join(root, "*"))):
    if not glob.glob(os.path.join(d, "*.semantic.txt")):
        continue
    pf = habitat_sim.PathFinder()
    pf.load_nav_mesh(glob.glob(os.path.join(d, "*.basis.navmesh"))[0])
    pf.seed(0)
    h = np.array([pf.get_random_navigable_point()[1] for _ in range(3000)])
    bins = np.round(h / 0.5) * 0.5
    vals, cnt = np.unique(bins, return_counts=True)
    floors = {}
    for v, c in sorted(zip(vals, cnt)):          # merge neighbouring 0.5 m bins into one floor
        if floors and v - max(floors) <= 0.5:
            k = max(floors); floors[k] += c
        else:
            floors[v] = c
    floors = {float(k): round(c / len(h), 2) for k, c in floors.items() if c / len(h) >= 0.05}
    out[os.path.basename(d)] = {"floors": floors, "navigable_area_m2": round(pf.navigable_area, 1)}
    print(os.path.basename(d), out[os.path.basename(d)], flush=True)
json.dump(out, open("outputs/part2/scenes/hm3d_val_floors.json", "w"), indent=1)
