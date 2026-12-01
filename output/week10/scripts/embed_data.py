"""Embed the run data and the course figures in the report page, so the one file works everywhere.

    python output/week10/scripts/embed_data.py   # updates output/week10/explorer/homework2_explorer.html in place

The page reads runs.json and rollouts.json with fetch() and shows the course figures from part4_compare/.
This script stores both JSON files in a block at the top of the page that answers those fetch() calls, and
stores every figure as a data URI (each <img> keeps the file name in data-file). The result opens offline
by double-click and publishes as a single file. Re-run it after export_runs.py or export_rollouts.py, or
after a new figure; running it twice changes nothing.
"""

import base64
import json
import re
from pathlib import Path

W10 = Path(__file__).resolve().parents[1]
PAGE = W10 / "explorer" / "homework2_explorer.html"
FIGS = W10 / "part4_compare"
START, END = "<!-- embedded data: written by scripts/embed_data.py -->", "<!-- end of embedded data -->"
HEAD = '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
TAIL = "\n</body></html>\n"

SHIM = """<script>
window.__EMBED = %s;
(function () {
  const real = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = function (url, opts) {
    const name = String(url).split('/').pop().split('?')[0];
    if (name in window.__EMBED) {
      return Promise.resolve(new Response(JSON.stringify(window.__EMBED[name]), {status: 200, headers: {'Content-Type': 'application/json'}}));
    }
    return real ? real(url, opts) : Promise.reject(new Error('offline'));
  };
})();
</script>"""


def data_uri(name):
    return "data:image/png;base64," + base64.b64encode((FIGS / name).read_bytes()).decode("ascii")


def main():
    html = PAGE.read_text(encoding="utf-8")
    if not html.startswith("<!doctype"):  # first run: the page was a fragment
        html = HEAD + START + "\n" + END + "\n</head><body>\n" + html + TAIL
    data = {name: json.loads((W10 / name).read_text(encoding="utf-8")) for name in ("runs.json", "rollouts.json")}
    block = SHIM % json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    i, j = html.index(START) + len(START), html.index(END)
    html = html[:i] + "\n" + block + "\n" + html[j:]
    html = re.sub(r'<img src="([^"]+\.png)"', r'<img data-file="\1" src="\1"', html)  # plain figures get a data-file
    html = re.sub(r'data-file="([^"]+)" src="[^"]*"', lambda m: f'data-file="{m[1]}" src="{data_uri(m[1])}"', html)
    PAGE.write_text(html, encoding="utf-8")
    n = len(re.findall(r'data-file="', html))
    print(f"{PAGE.relative_to(W10.parents[1])}: {PAGE.stat().st_size / 1e6:.1f} MB, {n} figures, 2 data files")


if __name__ == "__main__":
    main()
