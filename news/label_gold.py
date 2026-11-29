"""Hand labelling of the gold set (doc 22, L1, check V1): a small local web page, standard library only.

Shows the first 300 check articles (title + abstract only, no MIND category, no model output) one at a time and
saves every answer at once to output/news/llm_labels/gold_<annotator>.csv. Closing the page and starting again
resumes at the first unlabelled article. Label definitions are the ones the models get (llm_labels.DEFINITIONS).

Usage:  python news/label_gold.py [annotator] [port]     then open http://localhost:<port>  (defaults: yahya, 8765)
"""
import csv
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_labels as ll   # noqa: E402

N_GOLD = 300
ANNOTATOR = sys.argv[1] if len(sys.argv) > 1 else "yahya"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
OUT = ll.OUT / f"gold_{ANNOTATOR}.csv"
FIELDS = ["position", "news_id", "t", "s", "k", "h", "unsure"]
ARTICLES = ll.check_articles(N_GOLD).to_dict("records")

NAMES = {"t": ("Tone", {"pos": "positive", "neu": "neutral / mixed", "neg": "negative"}),
         "k": ("Kind", {"news": "news event", "feature": "feature", "opinion": "opinion / review",
                        "service": "service", "celebrity": "celebrity"}),
         "h": ("Headline", {"info": "informative", "bait": "clickbait", "list": "list", "question": "question"})}


def saved():
    if not OUT.exists():
        return {}
    with OUT.open(encoding="utf-8") as f:
        return {r["news_id"]: r for r in csv.DictReader(f)}


def save(row):
    rows = saved()
    rows[row["news_id"]] = row
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: int(r["position"])):
            w.writerow(r)


def page(pos):
    done = saved()
    if pos is None:
        pos = next((i for i, a in enumerate(ARTICLES) if a["news_id"] not in done), len(ARTICLES))
    if pos >= len(ARTICLES):
        return f"<h2>All {len(ARTICLES)} articles labelled.</h2><p>Saved in {html.escape(str(OUT))}.</p>"
    a = ARTICLES[pos]
    prev = done.get(a["news_id"], {})
    part = "codebook set (1–100)" if pos < 100 else "test set (101–300)"

    def radios(key):
        title, options = NAMES[key]
        cells = "".join(
            f'<label><input type="radio" name="{key}" value="{v}" required '
            f'{"checked" if prev.get(key) == v else ""}> {html.escape(lab)}</label>' for v, lab in options.items())
        return f"<fieldset><legend>{title}</legend>{cells}</fieldset>"

    chosen = set(json.loads(prev["s"])) if prev.get("s") else set()
    sens = "".join(f'<label><input type="checkbox" name="s" value="{v}" {"checked" if v in chosen else ""}> {v}'
                   f"</label>" for v in ll.SENSITIVE)
    return f"""
<p class="meta">Article {pos + 1} of {len(ARTICLES)} · {part} · {len(done)} labelled · annotator {ANNOTATOR}</p>
<h2>{html.escape(a['title'])}</h2>
<p class="abstract">{html.escape(a['abstract']) or '<i>(no abstract)</i>'}</p>
<form method="post" action="/save">
<input type="hidden" name="pos" value="{pos}">
{radios('t')}
<fieldset><legend>Sensitive content (any; none = leave empty)</legend>{sens}</fieldset>
{radios('k')}
{radios('h')}
<label class="unsure"><input type="checkbox" name="unsure" value="1" {"checked" if prev.get("unsure") == "1" else ""}>
 I am unsure about at least one label</label>
<p><button type="submit">Save and next</button>
{f'<a href="/?pos={pos - 1}">back</a>' if pos > 0 else ''}</p>
</form>
<details><summary>Label definitions (the same text the models get)</summary><pre>{html.escape(ll.DEFINITIONS)}</pre></details>
"""


STYLE = """<style>
body{font-family:system-ui,sans-serif;max-width:780px;margin:24px auto;padding:0 16px;line-height:1.45}
h2{font-size:1.3em;margin:.4em 0} .abstract{font-size:1.05em} .meta{color:#666;font-size:.9em}
fieldset{border:1px solid #ccc;border-radius:6px;margin:10px 0;padding:8px 12px}
fieldset label{display:inline-block;margin:4px 14px 4px 0;cursor:pointer} legend{font-weight:600}
button{font-size:1.05em;padding:8px 22px;margin-right:16px} pre{white-space:pre-wrap;font-size:.85em}
.unsure{display:block;margin:8px 0;color:#555}
</style>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, code=200):
        data = f"<!doctype html><meta charset=utf-8><title>Gold labels</title>{STYLE}{body}".encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        query = parse_qs(self.path.partition("?")[2])
        pos = int(query["pos"][0]) if "pos" in query else None
        self.send(page(pos))

    def do_POST(self):
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        pos = int(form["pos"][0])
        a = ARTICLES[pos]
        save({"position": pos + 1, "news_id": a["news_id"], "t": form["t"][0], "s": json.dumps(form.get("s", [])),
              "k": form["k"][0], "h": form["h"][0], "unsure": form.get("unsure", ["0"])[0]})
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"gold labelling for {ANNOTATOR}: http://localhost:{PORT}  -> {OUT}", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
