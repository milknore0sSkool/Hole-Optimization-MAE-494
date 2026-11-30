"""docs/index.html -> REPORT.md (GitHub-flavoured Markdown, $-math). Standard library only.

    python -m src.markdown
"""
import re
from html.parser import HTMLParser

from src.config import ROOT

SKIP = {"script", "style", "nav", "canvas", "select", "label", "input", "head"}
LIVE = "https://teddy3011.github.io/MAE494-project4/"


class _MD(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.buf = [], []
        self.skip = 0           # depth inside skipped elements
        self.lists = []         # "ul" / "ol" stack
        self.rows = None        # table rows being collected
        self.href = None
        self.kpi = None         # inside a stat-card value ("v") or label ("l") div

    def flush(self, prefix=""):
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        self.buf = []
        if text:
            self.blocks.append(prefix + text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip or tag in SKIP or "hidden" in a:
            self.skip += tag not in ("input", "br", "img", "meta", "link")
            return
        if tag == "section" and a.get("id") == "viewer":
            self.blocks.append(f"*The interactive 3D comparison viewer is on the live report: {LIVE}*")
            self.skip = 1
        elif tag == "div" and a.get("class") in ("v", "l"):  # summary stat card: "- **value**: label"
            self.buf.append("- **" if a["class"] == "v" else "")
            self.kpi = a["class"]
        elif tag in ("h1", "h2", "h3", "p", "div", "figure", "figcaption", "li"):
            self.flush()
            if tag == "figcaption":
                self.buf.append("*")
        elif tag in ("ul", "ol"):
            self.flush()
            self.lists.append(tag)
        elif tag == "table":
            self.flush()
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.rows.append([])
        elif tag in ("td", "th"):
            self.buf = []
        elif tag == "b":
            self.buf.append("**")
        elif tag == "i":
            self.buf.append("*")
        elif tag == "code":
            self.buf.append("`")
        elif tag in ("sub", "sup"):
            self.buf.append(f"<{tag}>")
        elif tag == "br":
            self.buf.append("<br>" if self.rows is not None else "\n")
        elif tag == "a":
            self.href = a.get("href")
            self.buf.append("[")
        elif tag == "img":
            self.blocks.append(f"![{a.get('alt', '')}](docs/{a['src']})")

    def handle_endtag(self, tag):
        if self.skip:
            self.skip -= tag not in ("input", "br", "img", "meta", "link")
            return
        heads = {"h1": "# ", "h2": "## ", "h3": "### "}
        if tag in heads:
            self.flush(heads[tag])
        elif tag == "figcaption":
            self.buf.append("*")
            self.flush()
        elif tag == "li":
            self.flush("- " if self.lists[-1] == "ul" else "1. ")
        elif tag == "div" and self.kpi:
            self.buf.append("**: " if self.kpi == "v" else "")
            self.kpi = None
        elif tag in ("p", "div", "figure"):
            self.flush()
        elif tag in ("ul", "ol"):
            self.lists.pop()
        elif tag in ("td", "th") and self.rows is not None:
            self.rows[-1].append(re.sub(r"\s+", " ", "".join(self.buf)).strip().replace("|", "\\|"))
            self.buf = []
        elif tag == "table" and self.rows is not None:
            rows, self.rows = [r for r in self.rows if r], None
            if rows:
                n = max(map(len, rows))
                rows = [r + [""] * (n - len(r)) for r in rows]
                self.blocks.append("\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * n]
                                             + ["| " + " | ".join(r) + " |" for r in rows[1:]]))
        elif tag == "b":
            self.buf.append("**")
        elif tag == "i":
            self.buf.append("*")
        elif tag == "code":
            self.buf.append("`")
        elif tag in ("sub", "sup"):
            self.buf.append(f"</{tag}>")
        elif tag == "a":
            self.buf.append(f"]({self.href})")

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)


def convert(html):
    body = html[html.index("<main>"):html.index("</main>")]
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    p = _MD()
    p.feed(body)
    p.flush()
    md = "\n\n".join(p.blocks)
    md = re.sub(r"\\\[(.+?)\\\]", lambda m: "\n\n$$" + m[1].strip() + "$$\n\n", md, flags=re.S)
    md = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m[1].strip() + "$", md, flags=re.S)
    md = re.sub(r"\*\*\s*\*\*|\[\]\([^)]*\)", "", md)  # empty bold, empty links
    md = re.sub(r"\n{3,}", "\n\n", md)
    head = f"<!-- GENERATED from docs/index.html by src/markdown.py. Live report with the 3D viewer: {LIVE} -->\n\n"
    return head + md.strip() + "\n"


def write():
    (ROOT / "REPORT.md").write_text(convert((ROOT / "docs" / "index.html").read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    write()
