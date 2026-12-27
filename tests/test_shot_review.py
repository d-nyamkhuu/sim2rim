import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from tools.realism import qa_prepare


class ShotReviewTests(unittest.TestCase):
    def test_framing_rejects_trailing_and_offscreen_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = Path(tmp)
            poses = np.zeros((3, 1, 29, 3))
            poses[..., 2] = 1
            poses[1, 0, 0, 0] = -20
            poses[2, 0, 0, 2] = -1
            np.savez(
                view / "gt.npz",
                joints=poses,
                cam_K=[[[1, 0, 10], [0, 1, 10], [0, 0, 1]]] * 3,
                cam_R=[np.eye(3)] * 3,
                cam_t=np.zeros((3, 3)),
            )
            event = dict(type="shot_start", player=0, frame=0, observed=False)
            scene = dict(
                events=[event],
                camera="broadcast_main",
                n_frames=3,
                width=20,
                height=20,
                env={"type": "arena"},
                people_meta=[{"left_handed": False}],
            )
            with self.assertRaisesRegex(ValueError, "observed"):
                qa_prepare.framing(view, scene)
            event["observed"] = True
            with redirect_stdout(io.StringIO()) as text:
                self.assertEqual(qa_prepare.framing(view, scene), 0)
            self.assertIn("fully visible 1/3", text.getvalue())
            scene["selection"] = dict(type="shot_start", frame=1, tick=4)
            scene["events"].append(dict(event, frame=1, tick=4))
            with redirect_stdout(io.StringIO()) as text:
                qa_prepare.framing(view, scene)
            self.assertIn("gather f1", text.getvalue())

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_one_based_ranges_and_worker_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            view = destination / "shot"
            view.mkdir()
            (view / "scene.json").write_text(json.dumps(dict(n_frames=10)))
            worker = destination / "worker.py"
            worker.write_text("import sys\nprint('Saved: rgb_0002.jpg', flush=True)\nraise SystemExit(int(sys.argv[1]))")
            repo = Path(__file__).resolve().parents[1]
            args = ["bash", str(repo / "tools/realism/qa_render.sh"), str(repo), "logs", "2", "4", "shot"]
            for code in (0, 1):
                env = dict(os.environ, SIM2RIM_BLENDER=f'"{sys.executable}" "{worker}" {code}', SIM2RIM_BLENDER_DAEMON="0")
                result = subprocess.run(args, env=env, cwd=destination, capture_output=True)
                self.assertEqual(result.returncode, code)
                self.assertIn("--stage rgb --frame-start 2 --frame-end 4", (destination / "logs/shot.log").read_text())
