"""One command after the official ObjectNav runs come back: rebuild everything that quotes their numbers, from the
result JSONs, so no number is typed by hand (Plan D: no drift).

  python scripts/finalize_objectnav.py

Steps: report (scripts/report_objectnav.py) -> plot (scripts/plot_objectnav.py) -> numbers written into the marked
blocks below -> docs/claims.md (scripts/build_claims.py; ATLAS-planner rows lose PROVISIONAL once all 8 houses x 12
episodes are in) -> talk script (scripts/build_talk_script.py). Safe to rerun: it only rewrites text between
<!-- on:begin NAME --> and <!-- on:end NAME --> markers (plus slide 19's spoken note and image alt text).

  docs/rounds.md                           atlas        ATLAS-planner results table
  docs/presentation/talk/index.html        card-atlas   slide 19, ATLAS-planner card
  docs/presentation/talk/explanations.md   expl-atlas   slide 19, "Understand it" status sentence
"""
import datetime
import glob
import json
import re
import statistics
import subprocess
import sys

REPORT = "outputs/objectnav_report/report.json"
V3 = "outputs/objectnav_atlaslp_v3"
SLIDES = "docs/presentation/talk/index.html"


def run(script):
    print(f"== {script}")
    subprocess.run([sys.executable, script], check=True)


def pct(x):
    return f"{100 * x:.0f}%"


def frac(a):
    return f"{a['success']}/{a['episodes']} = {pct(a['sr'])}"


def ci(c):
    lo, hi = c["ci95_house_bootstrap"]
    return f"{100 * c['diff']:+.0f} pts [{100 * lo:+.0f}, {100 * hi:+.0f}]"


def pval(p):
    return f"{p:.2g}" if p >= 0.001 else "< 0.001"


def give_ups():
    """Our-rule ATLAS-planner runs that ended 'explored everything': how many had seen the whole house (A84)."""
    seen = []
    for f in glob.glob(f"{V3}/*/*_ours_atlasLP.json"):
        d = json.load(open(f))
        if "explored" in (d.get("end_reason") or "") and d.get("navigable_area_m2"):
            seen.append(d["observed_area_m2"] / d["navigable_area_m2"])
    return {"n": len(seen), "whole": sum(r >= 0.95 for r in seen), "early": sum(r < 0.95 for r in seen),
            "under40": sum(r < 0.4 for r in seen), "median": statistics.median(seen) if seen else None}


def put(path, name, text):
    s = open(path, encoding="utf-8").read()
    pat = re.compile(rf"(<!-- on:begin {re.escape(name)}[^>]*-->)(.*?)(<!-- on:end {re.escape(name)} -->)", re.S)
    if not pat.search(s):
        sys.exit(f"marker {name} missing in {path}")
    s = pat.sub(lambda m: m.group(1) + text + m.group(3), s, count=1)
    open(path, "w", encoding="utf-8", newline="\n").write(s)
    return s


def main():
    run("scripts/report_objectnav.py")
    run("scripts/plot_objectnav.py")
    r = json.load(open(REPORT))
    A, P = r["arms"], r["paired"]
    ap, ao = A.get("atlas/paper"), A.get("atlas/ours")
    if not (ap and ao):
        sys.exit("no ATLAS-planner results yet")
    final = all(a["episodes"] == 96 and a["houses"] == 8 for a in (ap, ao))
    c_rule = P["atlas: ours vs paper"]
    c_pp, c_po = P["paper: ATLAS planner vs Habitat follower"], P["ours: ATLAS planner vs Habitat follower"]
    g = give_ups()
    tag = "final" if final else f"interim, {ao['houses']} of 8 houses"
    today = datetime.date.today().strftime("%d %b").lstrip("0")

    # --- docs/rounds.md --------------------------------------------------------------------------------------------
    gu = (f"{g['n']}/{ao['episodes']}: {g['whole']} had seen the whole house, {g['early']} had not "
          f"({g['under40']} under 40% seen)") if g["n"] else "0"
    put("docs/rounds.md", "atlas", f"""
**ATLAS's planner (v3, after the exploration fixes A81, A83; {tag}, {today}).**

| | paper's rule | ours |
|---|---|---|
| official success | {frac(ap)} [{pct(ap['sr_wilson95'][0])}, {pct(ap['sr_wilson95'][1])}] | **{frac(ao)} [{pct(ao['sr_wilson95'][0])}, {pct(ao['sr_wilson95'][1])}]** |
| SPL | {ap['spl']:.3f} | {ao['spl']:.3f} |
| episodes / houses | {ap['episodes']} / {ap['houses']} | {ao['episodes']} / {ao['houses']} |
| gave up (explored everything) | - | {gu} |

Paired: ours - paper **{ci(c_rule)}**, {c_rule['a_only']} won / {c_rule['b_only']} lost, McNemar p = {pval(c_rule['mcnemar_p'])}, better in {c_rule['houses_a_better']} houses, worse in {c_rule['houses_b_better']}.
ATLAS planner vs Habitat follower (same episodes): paper's rule {ci(c_pp)}, p = {pval(c_pp['mcnemar_p'])}; ours {ci(c_po)}, p = {pval(c_po['mcnemar_p'])}.
""")

    # --- slide 19 card, spoken note, alt text ------------------------------------------------------------------------
    head = "Final: ATLAS's own planner" if final else f"Interim: ATLAS's own planner ({ao['houses']} of 8 houses)"
    card = f"""
      <div class="card{' new' if final else ' warn'}" style="gap:4px">
        <h3>{head}</h3>
        <ul class="tight"><li>paper's rule <b>{frac(ap)}</b>; ours <b>{frac(ao)}</b></li>
        <li>{ci(c_rule)}, {c_rule['a_only']} vs {c_rule['b_only']} discordant, p = {pval(c_rule['mcnemar_p'])}; better in {c_rule['houses_a_better']} houses, worse in {c_rule['houses_b_better']}</li>
        <li>ATLAS has no exploration; ours (nearest frontier of its own map) still gives up early in {g['early']} of {ao['episodes']} runs (L13)</li>
        <li>vs the Habitat follower on the same episodes, our rule: {ci(c_po)}, McNemar p = {pval(c_po['mcnemar_p'])}</li></ul>
      </div>
      """
    s = put(SLIDES, "card-atlas", card)
    say = (f"With ATLAS's own planner the gap is {'the same' if c_rule['diff'] > 0 and c_rule['ci95_house_bootstrap'][0] > 0 else 'not clear'}: "
           f"{pct(ap['sr'])} against {pct(ao['sr'])}, plus {100 * c_rule['diff']:.0f} points. "
           + ("" if final else "That arm is still running, so these numbers are interim. ")
           + "ATLAS has no exploration of its own; the one we added still gives up early in some runs, which hurts both rules equally.")
    s = re.sub(r"With ATLAS's own planner[^\"]*", say.replace('"', "&quot;"), s, count=1)
    s = re.sub(r"(ATLAS's own planner )\d+% and \d+%(?: \((?:provisional|interim)\))*",
               lambda m: f"{m.group(1)}{pct(ap['sr'])} and {pct(ao['sr'])}{'' if final else ' (interim)'}", s, count=1)
    s = re.sub(r"(ATLAS in Habitat · official ObjectNav \()[^)]*\)", rf"\g<1>{today})", s, count=1)
    open(SLIDES, "w", encoding="utf-8", newline="\n").write(s)

    put("docs/presentation/talk/explanations.md", "expl-atlas",
        "Both arms are complete (8 houses, 96 episodes each)." if final else
        f"That arm is still running on the cluster ({ao['houses']} of 8 houses); the numbers on the slide are interim.")

    run("scripts/build_claims.py")
    run("scripts/build_talk_script.py")
    print(f"done ({tag}): paper {frac(ap)}, ours {frac(ao)}, {ci(c_rule)}, p = {pval(c_rule['mcnemar_p'])}")


if __name__ == "__main__":
    main()
