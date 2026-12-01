#!/usr/bin/env bash
# Usage: kaggle/fetch_run.sh <kernel-slug>
# Downloads results/, the executed notebook and the log of a finished kernel into kaggle/runs/<slug>/
set -euo pipefail
slug=$1
dest="$(dirname "$0")/runs/$slug"
rm -rf "$dest"; mkdir -p "$dest"
kaggle kernels output "onethybeing/$slug" -p "$dest" --file-pattern '.*results/.*|.*\.log$|.*\.ipynb$'
python - "$dest/$slug.log" <<'PY'
import json, sys
p = sys.argv[1]
txt = "".join(e.get("data", "") for e in json.load(open(p, encoding="utf-8")))
open(p.replace(".log", "_stdout.txt"), "w", encoding="utf-8").write(txt)
PY
echo "$dest"
