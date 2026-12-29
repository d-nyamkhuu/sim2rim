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
python -m sim2rim.engine.game --duration 0.1 --out native.npz
sim2rim inspect native.npz >native.json
python -m sim2rim inspect native.npz | cmp - native.json
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

import sim2rim
import sim2rim.engine
import sim2rim.native.world
from sim2rim.core.paths import ASSETS_DIR
from sim2rim.engine.game import simulate

assert find_spec("rim") is None
for module in (sim2rim, sim2rim.engine, sim2rim.native):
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
# An offline failure must leave the setup retryable in the same asset directory.
pkg=$(python -c 'from pathlib import Path; import sim2rim; print(Path(sim2rim.__file__).parent)')
setup="$pkg/../tools/mpfb/setup.sh"
mkdir offline
printf '#!/bin/sh\necho attempted >> attempts\nexit 1\n' >offline/curl
chmod +x offline/curl
if PATH="$work/offline:$PATH" bash "$setup" --data-only >failure.log 2>&1; then exit 1; fi
test -d "$pkg/_bundled/addons"
mkdir -p "external assets/addons"
echo truncated >"external assets/addons/mpfb-2.0.18.zip"
if PATH="$work/offline:$PATH" SIM2RIM_ASSETS_DIR="external assets" bash "$setup" --data-only >>failure.log 2>&1; then exit 1; fi
test "$(wc -l <attempts)" -eq 2
test -f "external assets/crowd/c1_00.npz"
test -f "external assets/hdri/indoor/gym_01_2k.hdr"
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
