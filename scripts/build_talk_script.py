"""Build the talk script from the deck: spoken text (each slide's data-notes in index.html) + the plain-language
explanation for that slide (explanations.md) -> script.md -> script.html.

  python scripts/build_talk_script.py
"""
import html
import os
import re
import subprocess
import sys

D = os.path.join("docs", "presentation", "talk")


def retime(s):
    """Rewrite each slide's "[start–end]" note prefix from the cumulative data-time values (slides get inserted)."""
    out, t, pos = [], 0, 0
    for m in re.finditer(r'<section class="slide[^"]*" data-time="(\d+):(\d+)" data-notes="<b>\[[^\]]*\]</b>', s):
        d = int(m.group(1)) * 60 + int(m.group(2))
        a, b = f"{t // 60}:{t % 60:02d}", f"{(t + d) // 60}:{(t + d) % 60:02d}"
        out.append(s[pos:m.start()] + re.sub(r"<b>\[[^\]]*\]</b>", f"<b>[{a}–{b}]</b>", m.group(0)))
        pos, t = m.end(), t + d
    return "".join(out) + s[pos:]


def main():
    s = open(os.path.join(D, "index.html"), encoding="utf-8").read()
    s2 = retime(s)
    if s2 != s:
        open(os.path.join(D, "index.html"), "w", encoding="utf-8", newline=chr(10)).write(s2)
        s = s2
    slides = re.findall(r'<section class="slide[^"]*" data-time="([^"]+)" data-notes="([^"]*)">(.*?)</section>', s, re.S)
    ex = open(os.path.join(D, "explanations.md"), encoding="utf-8").read()
    ex = re.sub(r"\s*<!--.*?-->", "", ex, flags=re.S)       # generated-block markers (finalize_objectnav.py)
    expl = {int(n): body.strip() for n, body in re.findall(r"^## (\d+)\s*\n(.*?)(?=^## \d+|\Z)", ex, re.S | re.M)}

    fmt = lambda x: f"{x // 60}:{x % 60:02d}"
    lines = ["# ATLAS in Habitat: talk script (20-minute slot)", "",
             "Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** "
             "slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, "
             "**N** show the spoken script on screen, **F** full screen.", "",
             "Each slide below has **Say** (the spoken script, timed) and **Understand it** (what's behind it, in plain "
             "language, so you can put it in your own words). Record at 1920×1080 and press **V** at the line marked "
             "**Press V**. Which videos to show: `../demo_videos/README.md`.", "",
             "| # | Slide | Time |", "|---|---|---|"]
    rows, body, tot = [], [], 0
    for k, (tm, notes, content) in enumerate(slides, 1):
        mm, ss = map(int, tm.split(":"))
        tot += mm * 60 + ss
        h = re.search(r"<h[12]>(.*?)</h[12]>", content, re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", h.group(1)).strip())
        rows.append(f"| {k} | {title} | {tm} |")
        say = html.unescape(notes)
        say = re.sub(r"<b>(.*?)</b>", r"**\1**", say)
        say = re.sub(r"<i>(.*?)</i>", r"*\1*", say)
        say = re.sub(r"<[^>]+>", "", say)
        body += [f"## {k}. {title}  ({tm})", "", "### Say", "", say, f"*({len(say.split())} words)*", ""]
        if k in expl:
            body += ["### Understand it", "", expl[k], ""]
    lines += rows + [f"| | **Total** | **{fmt(tot)}** |", ""] + body
    lines += ["---", "", "Log entry numbers (A30, A47, …) refer to `docs/engineering_log.md`: one row per problem with "
              "evidence, cause, fix and status. Other sources: `docs/rounds.md`, `outputs/stats/stats.md`."]
    open(os.path.join(D, "script.md"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("wrote script.md, total", fmt(tot), "| explanations for", sorted(expl))
    subprocess.run([sys.executable, os.path.join("scripts", "script_to_html.py")], check=True)


if __name__ == "__main__":
    main()
