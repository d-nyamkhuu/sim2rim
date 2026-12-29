#!/usr/bin/env bash
# Render one inclusive, one-based range per prepared view. Stagger auto-exposure.
set -eu
if (( $# < 5 )); then
  echo "usage: qa_render.sh REPO LOGDIR FIRST LAST VIEW [VIEW ...]" >&2
  exit 2
fi
repo=$(cd "$1" && pwd)
mkdir -p -- "$2"
logs=$(cd "$2" && pwd)
first=$3
last=$4
shift 4
if [[ ! $first =~ ^[1-9][0-9]*$ || ! $last =~ ^[1-9][0-9]*$ ]] || (( last < first )); then
  echo "Expected a positive increasing frame range" >&2
  exit 2
fi
caller=$PWD
cd "$repo"
# Prefer an activated environment, then the checkout's own.
if [[ -n ${VIRTUAL_ENV:-} && -x $VIRTUAL_ENV/bin/python ]]; then python=$VIRTUAL_ENV/bin/python
elif [[ -x $repo/.venv/bin/python ]]; then python=$repo/.venv/bin/python
else python=python; fi
jobs=()
declare -A used
for view in "$@"; do
  if [[ $view != /* ]]; then view="$caller/$view"; fi
  name=$(basename "$view")
  log="$logs/$name.log"
  if [[ -n ${used[$log]+present} ]]; then log="$logs/$name-${#jobs[@]}.log"; fi
  used[$log]=1
  : > "$log"
  "$python" - "$view" "$first" "$last" "$log" <<'PY' &
import json, sys
from pathlib import Path
from sim2rim.pipeline import ClipConfig, run_blender

view = Path(sys.argv[1]).resolve()
first, last = map(int, sys.argv[2:4])
if last > json.loads((view / "scene.json").read_text())["n_frames"]:
    raise ValueError(f"Frame {last} is beyond the end of {view}")
run_blender(ClipConfig(), str(view), stage="rgb", frame_start=first, frame_end=last, log_path=sys.argv[4], env={"SIM2RIM_FRAMES": ""})
PY
  pid=$!
  jobs+=("$pid")
  while kill -0 "$pid" 2>/dev/null && ! grep -q 'Saved:.*rgb_' "$log"; do sleep 1; done
done
failed=0
for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
