#!/bin/sh
# Extend the existing local translation bundle. No web image or API changes.
set -eu
cd "$(dirname "$0")"
target=${1:-"$HOME/services/langfuse-local/zh-proxy"}
test -f "$target/ui/translate.js" && test -x "$target/bundle.sh" || exit 1
node --check scorecard.js
python3 - "$target" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
bundle = root / "bundle.sh"
src = bundle.read_text()
for anchor, addition in (
    ("cat ui/dictionary.js ui/extra.js ui/translate.js", " ui/scorecard.js"),
    ('cp ui/ui.css "$tmp/ui.css"', '\ncat ui/scorecard.css >> "$tmp/ui.css"'),
):
    if src.count(anchor) != 1:
        raise SystemExit("Unexpected Langfuse proxy. Inspect the local bundle before installation.")
    if anchor + addition not in src:
        src = src.replace(anchor, anchor + addition)
rubric = json.loads(Path("../../evaluations/scorecard.json").read_text())
labels = {}
for section in rubric["sections"]:
    labels[section["id"]] = section["name"]
    for subject in section["subjects"]:
        labels[subject["id"]] = subject["name"]
        labels.update((q["id"], q["name"]) for q in subject["questions"])
ui = root / "ui"
js = Path("scorecard.js").read_text().replace("/* rubric */ {}", json.dumps(labels, ensure_ascii=False))
(ui / "scorecard.js").write_text(js)
(ui / "scorecard.css").write_bytes(Path("scorecard.css").read_bytes())
if bundle.read_text() != src:
    bundle.write_text(src)
PY
"$target/bundle.sh"
