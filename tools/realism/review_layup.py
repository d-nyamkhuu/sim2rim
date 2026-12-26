"""Build the seed-1 comparison, pose both shooter tracks and verify the offline viewer.

Run from the repository root with python -m tools.realism.review_layup.
Set SIM2RIM_BLENDER for an external Blender or install bpy in the active environment.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sim2rim.sim.replay import Replay
from sim2rim.viewer import write_viewer


def _audit(path, model, directory):
    args = [str(path), str(model), "--player", "0", "--output", str(directory)]
    blender = os.environ.get("SIM2RIM_BLENDER")
    if not blender and find_spec("bpy"):
        command = [sys.executable, "-c", "import bpy,sys; from tools.realism import audit_clip; audit_clip.main(sys.argv[1:])"]
    else:
        command = [blender or "blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", "tools/realism/audit_clip.py", "--"]
    subprocess.run([*command, *args], check=True)


def review(output, model, catalog, cache):
    if not model.is_file():
        raise FileNotFoundError(f"Specify an exported human body with --model. Missing {model}")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        subprocess.run([
            sys.executable, "-m", "sim2rim", "replay", "--out", folder, "--start", "horns_split", "--seed", "1",
            "--duration", "6", "--outcomes", "make_layup", "--require-event", "made:layup", "--max-event-attempts", "1",
            "--motion-catalog", str(catalog), "--solve-contacts", "--cache-dir", str(cache),
        ], check=True)
        current, baseline = (Replay.load(root / f"{name}.npz") for name in ("replay", "baseline"))
        if current.events != baseline.events or not current.metadata["matching"]["selections"]:
            raise ValueError("Expected matched clips and unchanged events")
        for key in ("ball_pos", "ball_vel", "ball_quat"):
            np.testing.assert_array_equal([f[key] for f in current.frames], [f[key] for f in baseline.frames])
        for name in ("replay", "baseline"):
            _audit(root / f"{name}.npz", model, root / f"{name}-audit")
        page = root / "index.html"
        write_viewer(current, page, baseline, pose_audit=root / "replay-audit", baseline_pose_audit=root / "baseline-audit")
        html = page.read_text(encoding="utf-8")
        data = json.loads(html.split('<script id="replay-data" type="application/json">')[1].split("</script>")[0])
        for label, track in (("Replay", data), ("Baseline", data["baseline"])):
            for key in ("issues", "scorecard", "audit"):
                print(label, key, [(row["label"], row["tick"]) for row in track[key]])
        shutil.copytree(root, output, dirs_exist_ok=True)
    print("Open", (output / "index.html").resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("assets/humans/v2_m_african_mu60_w60_h100.npz"))
    parser.add_argument("--out", type=Path, default=Path("out/replays/layup-comparison"))
    parser.add_argument("--catalog", type=Path, default=Path("datasets/synthetic_motion_v3"))
    parser.add_argument("--cache", type=Path, default=Path("out/replay-cache"))
    args = parser.parse_args()
    review(args.out, args.model, args.catalog, args.cache)
