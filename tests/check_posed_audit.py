"""Exercise the fitted uniform, report and pose cache on a short production clip with bpy."""

import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def check(clip, model):
    with np.load(clip / "gt.npz") as data:
        frames = len(data["joints"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache = root / "cache"
        for run in ("first", "cached"):
            out = root / run
            subprocess.run(
                [
                    sys.executable,
                    "tools/realism/audit_clip.py",
                    str(clip / "gt.npz"),
                    str(model),
                    "--player",
                    "0",
                    "--output",
                    str(out),
                    "--cache",
                    str(cache),
                ],
                check=True,
            )
            with (out / "results/extended_summary.csv").open() as f:
                rules = [row["rule"] for row in csv.DictReader(f)]
            assert len(rules) == 38
            with np.load(out / "measures/0.npz") as data:
                assert data["x"].shape == (frames, 2, len(rules))
                np.testing.assert_array_equal(data["keys"], rules)
                if run == "first":
                    expected = data["x"]
                else:
                    np.testing.assert_array_equal(expected, data["x"])
        assert len(list(cache.glob("*.npz"))) == 1


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
