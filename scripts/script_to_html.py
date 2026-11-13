"""Convert the talk script (docs/presentation/talk/script.md) to a readable, printable HTML page.

Handles only what the script uses: # / ## / ### headings, pipe tables, paragraphs, "- " and "1. " lists, **bold**,
*italic*, `code`, ---. A "### Understand it" section becomes a collapsible box (open by default).

  python scripts/script_to_html.py      -> docs/presentation/talk/script.html
"""
import html
import os
import re

SRC = os.path.join("docs", "presentation", "talk", "script.md")
DST = SRC[:-3] + ".html"


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
    return t


def convert(md):
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln:
            i += 1
        elif ln.startswith("### Understand it"):
            i += 1
            inner = []
            while i < len(lines) and not lines[i].startswith(("## ", "---")):
                inner.append(lines[i])
                i += 1
            out.append('<details open class="explain"><summary>Understand it</summary>' + convert("\n".join(inner))
                       + "</details>")
        elif ln.startswith("### "):
            out.append(f'<h3 class="{ln[4:].strip().lower().replace(" ", "-")}">{inline(ln[4:])}</h3>')
            i += 1
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:].strip())
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ul>")
        elif re.match(r"\d+\. ", ln):
            items = []
            while i < len(lines) and re.match(r"\d+\. ", lines[i]):
                items.append(lines[i].split(". ", 1)[1].strip())
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ol>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
            i += 1
        elif ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
            i += 1
        elif ln.strip() == "---":
            out.append("<hr>")
            i += 1
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "---", "- "))                     and not re.match(r"\d+\. ", lines[i]):
                if para and re.fullmatch(r"\*\(\d+ words\)\*", lines[i].strip()):
                    break                                   # word count gets its own small line
                para.append(lines[i].strip())
                i += 1
            cls = ' class="count"' if len(para) == 1 and re.fullmatch(r"\*\(\d+ words\)\*", para[0]) else ""
            out.append(f"<p{cls}>{inline(' '.join(para))}</p>")
    return "\n".join(out)


CSS = """
:root { --ink:#151a24; --muted:#5b6475; --line:#d9dee8; --accent:#2450b8; --bg:#f7f8fb; --card:#ffffff; --mark:#9fb9ff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --ink:#e8ecf5; --muted:#a3abbb; --line:#2c3446; --accent:#8fb0ff; --bg:#0f1420; --card:#161c2b; } }
:root[data-theme="dark"] { --ink:#e8ecf5; --muted:#a3abbb; --line:#2c3446; --accent:#8fb0ff; --bg:#0f1420; --card:#161c2b; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 19px/1.65 "Segoe UI", system-ui, -apple-system, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 36px 16px 72px; }
h1 { font-size: 32px; line-height: 1.2; margin: 0 0 14px; }
h2 { font-size: 22px; line-height: 1.3; color: var(--accent); margin: 34px 0 8px; padding-top: 18px; border-top: 1px solid var(--line); }
p { margin: 8px 0; }
p.count { color: var(--muted); font-size: 14px; margin-top: 2px; }
p.count em { font-style: normal; }
code { font: 15px Consolas, "Cascadia Mono", ui-monospace, monospace; background: var(--card); border: 1px solid var(--line);
  padding: 1px 5px; border-radius: 4px; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; background: var(--card); font-size: 16px; }
th, td { border-bottom: 1px solid var(--line); padding: 7px 10px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
td:first-child, th:first-child { width: 2.5em; color: var(--muted); }
td:last-child, th:last-child { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
strong { font-weight: 650; }
h3 { font-size: 13px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); margin: 14px 0 2px; }
h3.say + p { font-size: 20px; }
details.explain { background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--accent);
  border-radius: 8px; padding: 6px 16px 10px; margin: 14px 0 6px; }
details.explain summary { cursor: pointer; font: 600 13px/2 "Segoe UI", system-ui, sans-serif; letter-spacing: .1em;
  text-transform: uppercase; color: var(--accent); }
details.explain ul, details.explain ol { margin: 4px 0 0; padding-left: 20px; }
details.explain li { font-size: 16.5px; line-height: 1.55; margin: 5px 0; }
hr { border: 0; border-top: 1px solid var(--line); margin: 36px 0 16px; }
@media print { :root { --bg:#fff; --card:#fff; --ink:#000; --accent:#1a3d8f; } body { font-size: 12.5pt; }
  h2 { break-after: avoid; } details.explain { break-inside: avoid-page; } p { orphans: 3; widows: 3; } }
"""

if __name__ == "__main__":
    body = convert(open(SRC, encoding="utf-8").read())
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>ATLAS Talk Script</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n")
    open(DST, "w", encoding="utf-8", newline="\n").write(page)
    print("wrote", DST)
