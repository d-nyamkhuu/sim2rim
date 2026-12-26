#!/usr/bin/env bash
# Exercise a source distribution rebuilt into a wheel without the checkout on sys.path.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset PYTHONPATH SIM2RIM_ASSETS_DIR
uv build --quiet --out-dir "$work/dist"
uv venv "$work/venv"
cd "$work"
export PATH="$work/venv/bin:$PATH"
wheel=("$work"/dist/*.whl)
uv pip install --python "$work/venv/bin/python" "${wheel[0]}"
python -m rim.game --duration 0.1 --out native.npz
rim inspect native.npz >native.json
python -m rim inspect native.npz | cmp - native.json
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

import rim
import sim2rim
from sim2rim.core.paths import ASSETS_DIR
from rim.game import simulate

for module in (rim, sim2rim):
    assert Path(module.__file__).is_relative_to(sys.prefix), module
assert find_spec("cv2") is None
assert find_spec("scipy") is None
assert len(simulate(duration=0.1)) == 12
assets = Path(ASSETS_DIR)
assert assets.is_relative_to(sys.prefix)
assert {p.name for p in assets.iterdir()} == {"hdri", "crowd"}
assert len(list(assets.glob("hdri/*/*.hdr"))) == 9
assert len(list(assets.glob("crowd/c1_*.npz"))) == 60
PY
uv pip install --python "$work/venv/bin/python" "${wheel[0]}[production]"
sim2rim list
python -m sim2rim simulate --out clip --duration 0.25 --fps 24 --seed 1 --env outdoor
sim2rim verify clip
sim2rim replay --out replay --duration 0.1 --seed 1
python -m tools.motion_catalog --help
python - <<'PY'
import json
from pathlib import Path
from sim2rim.core.paths import resolve_scene_paths
from tools.evaluation import transfer
from tools.realism import pose_audit

root = Path("clip")
scene = json.loads((root / "scene.json").read_text())
assert scene["env"]["hdri"].startswith("@assets/hdri/outdoor/")
assert Path(resolve_scene_paths(scene, root)["env"]["hdri"]).is_file()
assert Path("replay/index.html").is_file()
assert (transfer.HERE / "nba_players.csv").is_file()
assert (transfer.HERE / "nba_sources.json").is_file()
PY
