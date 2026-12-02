"""Convert every Markdown file under docs/ to a standalone HTML file next to it.

  python scripts/docs_md_to_html.py

Skips docs/presentation/talk/script.md (its HTML is built by scripts/script_to_html.py).
Links to other .md files are rewritten to point at the .html versions.
"""
import html
import pathlib
import re

import markdown

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SKIP = {DOCS / "presentation" / "talk" / "script.md"}

CSS = """
:root { --ink:#151a24; --muted:#5b6475; --line:#d9dee8; --accent:#2450b8; --bg:#f7f8fb; --card:#ffffff; }
@media (prefers-color-scheme: dark) { :root { --ink:#e8ecf5; --muted:#a3abbb; --line:#2c3446;
  --accent:#8fb0ff; --bg:#0f1420; --card:#161c2b; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:17px/1.6 "Segoe UI", system-ui, -apple-system, sans-serif; }
main { max-width: 920px; margin: 0 auto; padding: 32px 18px 72px; }
h1 { font-size: 30px; line-height: 1.2; }
h2 { font-size: 22px; color: var(--accent); margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--line); }
h3 { font-size: 18px; margin-top: 24px; }
a { color: var(--accent); }
code { font: 14px Consolas, "Cascadia Mono", ui-monospace, monospace; background: var(--card);
  border: 1px solid var(--line); padding: 1px 4px; border-radius: 4px; }
pre { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 12px; overflow-x: auto; }
pre code { border: 0; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; background: var(--card); font-size: 15px; display: block; overflow-x: auto; }
th, td { border: 1px solid var(--line); padding: 6px 9px; text-align: left; vertical-align: top; }
th { background: var(--bg); }
blockquote { margin: 12px 0; padding: 4px 14px; border-left: 4px solid var(--accent); color: var(--muted); }
img, video { max-width: 100%; }
hr { border: 0; border-top: 1px solid var(--line); }
"""

MD_LINK = re.compile(r'href="(?!https?://)([^"#]+?)\.md(#[^"]*)?"')


def convert(md_path: pathlib.Path) -> pathlib.Path:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"]
    )
    body = MD_LINK.sub(lambda m: f'href="{m.group(1)}.html{m.group(2) or ""}"', body)
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = html.escape(m.group(1).strip() if m else md_path.stem)
    out = md_path.with_suffix(".html")
    out.write_text(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n"
        f"{body}\n</main>\n</body>\n</html>\n",
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    n = 0
    for p in sorted(DOCS.rglob("*.md")):
        if p in SKIP:
            print(f"skip  {p.relative_to(ROOT)}")
            continue
        print(f"wrote {convert(p).relative_to(ROOT)}")
        n += 1
    print(f"{n} files converted")
