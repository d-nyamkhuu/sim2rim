#!/usr/bin/env bash
# Generate and verify the broadcast, director and dataset examples.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
out=${SAMPLES_OUT:-out/samples}
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "Choose a fresh SAMPLES_OUT directory." >&2; exit 1; }
"$PY" -m sim2rim generate --out "$out/a_broadcast_arena" --seed 101 --duration 8 \
  --quality draft --camera broadcast_main --env arena --start halfcourt \
  --outcomes make_three,block,dunk 2>&1 | tee "$out/a.log"
"$PY" -m sim2rim generate --out "$out/b_director_gym" --seed 202 --duration 8 \
  --quality draft --camera director --env gym --start transition \
  --outcomes steal_pass,make_layup 2>&1 | tee "$out/b.log"
"$PY" -m sim2rim dataset --out "$out/dataset_n3" --n 3 --duration 3 \
  --quality preview --seed 300 2>&1 | tee "$out/d.log"
for clip in "$out/a_broadcast_arena" "$out/b_director_gym" "$out/dataset_n3/clips/clip_000"{300,301,302}; do
  "$PY" -m sim2rim verify "$clip"
done
"$PY" -m tools.contact_sheet "$out" "$out/contact_sheet.jpg"
