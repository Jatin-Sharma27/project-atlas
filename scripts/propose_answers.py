"""Part 2, more scenes: draft each scene's accepted answers for the 8 frozen abstract tasks, by the Step 2 rule
("an object a typical person would use for the stated purpose as it stands, judged from the category alone"), from the
scene's Step 0 label list (data/targets/<scene>_objects.json), never from any run. Category names are matched exactly
against the lists below (written once for all scenes, before any run in them). Output is a DRAFT for review.

  python scripts/propose_answers.py --scenes 00814-p53SfW6mjZe ...
"""
import argparse, collections, json

ACCEPT = {   # task id -> categories accepted as answers (exact HM3D category names, lower case)
    "rest": ["bed", "couch", "sofa", "sofa chair", "bench", "armchair", "loveseat", "sectional", "futon", "recliner",
             "chaise lounge", "bunk bed", "day bed", "daybed", "sofa bed", "lounge chair", "massage chair",
             "bed small", "rocking chair", "circular sofa", "sofa seat", "sofa set", "l-shaped sofa"],   # last five: hand review 24 Nov
    "wash": ["sink", "bathroom sink", "kitchen sink", "washbasin", "wash basin", "basin", "bath sink"],
    "cold": ["refrigerator", "fridge", "freezer", "mini fridge", "wine fridge"],
    "meal": ["dining table", "kitchen table"],
    "toilet": ["toilet"],
    "cook": ["stove", "oven", "microwave", "stovetop", "cooktop", "range", "kitchen stove", "oven and stove",
             "range hood oven", "kitchen range", "cooker"],
    "work": ["desk", "computer desk", "office desk", "writing desk", "work desk"],
    "warm": ["fireplace"],
}
NOT = {      # look-alikes recorded as NOT answers (the Step 2 reasons)
    "rest": {"chair": "plain chair", "dining chair": "made for eating, not resting", "stool": "no back",
             "desk chair": "made for working", "office chair": "made for working", "bed frame": "frame only",
             "bedframe": "frame only", "dog bed": "for a dog", "computer chair": "made for working",
             "folding chair": "plain chair", "highchair": "for a baby, at meals", "piano bench": "for playing the piano",
             "shower bench": "inside the shower", "patio chair": "plain outdoor chair", "bar chair": "bar stool, no rest"},
    "cold": {"refrigerator cabinet": "the cupboard above it, not the fridge"},
    "meal": {"kitchen counter": "counter, not a table for a family meal", "table": "plain table: purpose unknown",
             "coffee table": "too low for a meal"},
    "work": {"dining table": "possible, but not what the house is set up for", "table": "plain table"},
    "warm": {"fireplace wall": "the wall around a fireplace, not the fireplace", "radiator": "heats the room, not a place one goes to warm up (as in 00824: fireplace only)",
             "heater": "as radiator"},
}
p = argparse.ArgumentParser()
p.add_argument("--scenes", nargs="+", required=True)
a = p.parse_args()
base = json.load(open("data/tasks/00824-Dd4bFSTQ8gi_abstract.json"))
summary = {}
for scene in a.scenes:
    objs = json.load(open(f"data/targets/{scene}_objects.json"))
    by = collections.defaultdict(list)
    for o in objs:
        by[o["category"].lower()].append(o["id"])
    tasks = []
    for t in base["tasks"]:
        ans = {c: sorted(by[c]) for c in ACCEPT[t["id"]] if by.get(c)}
        nots = {c: r for c, r in NOT.get(t["id"], {}).items() if by.get(c)}
        tasks.append({"id": t["id"], "task": t["task"], "kind": t["kind"], "answers": ans, "not_answers": nots or None,
                      "twin": [], "why": "drafted by scripts/propose_answers.py from the Step 0 labels; see ACCEPT/NOT"})
    out = {"status": "DRAFT (not frozen): proposed from labels before any run in this scene", "scene": scene,
           "source": base["source"], "rules": base["rules"], "tasks": tasks}
    json.dump(out, open(f"data/tasks/{scene}_abstract.json", "w"), indent=1)
    summary[scene] = {t["id"]: sum(len(v) for v in t["answers"].values()) for t in tasks}
    # categories that LOOK related but matched no list: for the hand review
    keys = ["bed", "sofa", "couch", "chair", "sink", "basin", "fridge", "refrig", "freez", "table", "toilet", "stove",
            "oven", "microwave", "cook", "desk", "fire", "heat", "radiat", "bench"]
    listed = {c for v in ACCEPT.values() for c in v} | {c for v in NOT.values() for c in v}
    summary[scene]["unlisted_lookalikes"] = sorted({c for c in by if any(k in c for k in keys) and c not in listed})
print(json.dumps(summary, indent=1))
