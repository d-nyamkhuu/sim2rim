"""Run both Blender QA exporters on a prepared production view with at least two frames."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.realism.rig_data import validate
from tools.realism.rom_check import forearm_twist


def check(clip):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for kind in ("bodies", "bones"):
            subprocess.run(
                [
                    os.environ.get("SIM2RIM_BLENDER", "blender"),
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-P",
                    f"tools/realism/export_{kind}.py",
                    "--",
                    str(clip),
                    str(folder / f"{kind}.npz"),
                    "0",
                    "1",
                    "--pids",
                    "0",
                    "2",
                ],
                check=True,
                cwd=ROOT,
            )
        with np.load(folder / "bodies.npz") as bodies, np.load(folder / "bones.npz") as bones, np.load(clip / "gt.npz") as gt:
            tracks, _ = validate(clip, bodies)
            for archive in (bodies, bones):
                np.testing.assert_array_equal(archive["frames"], [0, 1])
                np.testing.assert_array_equal(archive["pids"], [0, 2])
                assert int(archive["n_frames"]) == len(gt["joints"])
            for pid in (0, 2):
                prefix = f"p{pid}_"
                assert len(bodies[prefix + "dom"]) == len(bodies[prefix + "rest"])
                assert bodies[prefix + "w"].shape == (len(bodies[prefix + "rest"]), len(bodies["groups"]))
                order = list(bones[prefix + "names"])
                indices = [order.index(name) for name in bodies[prefix + "posebones"]]
                for frame in (0, 1):
                    mesh = bodies[f"{prefix}f{frame}"]
                    assert mesh.shape == bodies[prefix + "rest"].shape and np.isfinite(mesh).all()
                    normals = bodies[f"{prefix}n{frame}"]
                    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1, atol=1e-5)
                    matrices = bones[f"{prefix}f{frame}"][indices]
                    np.testing.assert_allclose(matrices[:, :3, :3], bodies[f"{prefix}bonemat_f{frame}"], atol=1e-5)
                    heads = bodies[f"{prefix}bonepos_f{frame}"][:, 0]
                    world = bones[prefix + "mw"]
                    np.testing.assert_allclose(matrices[:, :3, 3] @ world[:3, :3].T + world[:3, 3], heads, atol=1e-5)
                    pelvis = heads[list(bodies[prefix + "posebones"]).index("pelvis")]
                    assert np.linalg.norm(pelvis[:2] - gt["pos"][frame, tracks[pid]]) < 0.6
        twists = forearm_twist(folder / "bodies.npz")
        assert set(twists) == {(p, side) for p in (0, 2) for side in ("left", "right")}


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
