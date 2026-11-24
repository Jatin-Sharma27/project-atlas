"""Part 2, more scenes: which labelled HM3D scenes contain answers for the 8 abstract tasks (reads *.semantic.txt only;
no rendering). Used to choose scenes by a fixed rule before any run.  python scripts/list_hm3d_scenes.py --split val"""
import argparse, collections, csv, glob, json, os
p = argparse.ArgumentParser()
p.add_argument("--split", default="val")
p.add_argument("--root", default=os.path.expandvars("/scratch/$USER/atlas_data/scene_datasets/hm3d"))
p.add_argument("--out", default="outputs/part2/scenes/hm3d_val_categories.json")
a = p.parse_args()
res = {}
for f in sorted(glob.glob(os.path.join(a.root, a.split, "*", "*.semantic.txt"))):
    scene = os.path.basename(os.path.dirname(f))
    cats = collections.Counter()
    for row in csv.reader(open(f)):
        if len(row) >= 3 and row[0].strip().isdigit():
            cats[row[2].strip().strip('"').lower()] += 1
    res[scene] = dict(cats)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=0)
print(len(res), "labelled scenes ->", a.out)
