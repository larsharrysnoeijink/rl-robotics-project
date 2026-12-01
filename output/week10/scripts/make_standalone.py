"""Build a single-file copy of the report page that opens offline by double-click.

    python output/week10/scripts/make_standalone.py   # writes output/week10/explorer/homework2_explorer_standalone.html

The published page loads runs.json and rollouts.json with fetch() and the course figures as PNG files.
This copy embeds both JSON files and answers the page's fetch() calls from them, and turns every PNG
into a data URI. Re-run it after export_runs.py or export_rollouts.py.
"""

import base64
import json
from pathlib import Path

W10 = Path(__file__).resolve().parents[1]
PAGE = W10 / "explorer" / "homework2_explorer.html"
OUT = W10 / "explorer" / "homework2_explorer_standalone.html"
DATA = {name: json.loads((W10 / name).read_text(encoding="utf-8")) for name in ("runs.json", "rollouts.json")}
PNGS = sorted((W10 / "part4_compare").glob("*.png"))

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
</script>
""" % json.dumps(DATA, separators=(",", ":")).replace("</", "<\\/")

html = PAGE.read_text(encoding="utf-8")
for png in PNGS:
    uri = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
    html = html.replace(f'src="{png.name}"', f'src="{uri}"')
head = '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
OUT.write_text(head + SHIM + "</head><body>\n" + html + "\n</body></html>\n", encoding="utf-8")
print(f"{OUT.relative_to(W10.parents[1])}: {OUT.stat().st_size / 1e6:.1f} MB, {len(PNGS)} images, 2 data files")
