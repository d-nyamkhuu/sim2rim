"""Host-side clip pipeline contracts, without Blender or production assets."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sim2rim import clip_cache, pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_split_sources_invalidate_only_dependent_stages(self):
        (self.root / "scene.json").write_text('{"world_input_key": "sample"}')
        (self.root / "world.npz").write_bytes(b"world")
        (self.root / "gt.npz").write_bytes(b"camera")
        source = self.root / "src"

        def keys():
            return clip_cache.clip_keys(self.root, "config", [], render=False)

        with patch.object(clip_cache, "PKG_DIR", source):
            initial = keys()
            for filename in ("pipeline_scene.py", "sim/replay_frames.py", "render/rig_pose.py"):
                with self.subTest(filename=filename):
                    path = source / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("changed")
                    changed = keys()
                    expected = {"render", "master", "export"} if filename.startswith("render/") else set(initial)
                    self.assertEqual({k for k in initial if initial[k] != changed[k]}, expected)
                    path.unlink()

    def test_daemon_pool_separates_devices_and_resets_between_batches(self):
        from sim2rim.pipeline_blender import _DAEMON_WORKERS

        cfg = pipeline.ClipConfig(blender_cmd='"/path with spaces/blender"')
        env = dict(SIM2RIM_BLENDER_DAEMON="1", SIM2RIM_DEVICE="gpu", SIM2RIM_BLENDER_TIMEOUT="9",
                   CUDA_VISIBLE_DEVICES="0", TMPDIR="/jobs/_tmp")
        folder = str(self.root)
        views = [folder, str(self.root / "second")]
        with (patch.dict(_DAEMON_WORKERS, clear=True),
              patch.object(pipeline.BlenderDaemon, "run_job", autospec=True) as submit,
              patch.object(pipeline.BlenderDaemon, "close", autospec=True) as close):
            for device in ("0", "0", "1"):
                pipeline.run_blender(cfg, folder, stage="rgb", views=views, env={**env, "CUDA_VISIBLE_DEVICES": device})
            first, same, other = [call.args[0] for call in submit.call_args_list]
            self.assertIs(first, same)
            self.assertIsNot(first, other)
            self.assertEqual(first.env["TMPDIR"], "/tmp")
            self.assertEqual(first.cmd[0], "/path with spaces/blender")
            self.assertEqual(submit.call_args.args[1]["views"], views)
            self.assertEqual(submit.call_args.kwargs["timeout"], 9)
            pipeline.close_blender_daemons()
            self.assertEqual([call.args[0] for call in close.call_args_list], [first, other])
            self.assertFalse(_DAEMON_WORKERS)

    def test_interrupted_job_cannot_answer_the_next_one(self):
        import sys
        from unittest.mock import MagicMock

        # Each reply names its job, after the noise that Blender prints while it works.
        script = self.root / "daemon.py"
        script.write_text(
            "import json, sys, time\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('cmd') == 'quit': break\n"
            "    print('working', flush=True); time.sleep(.2)\n"
            "    print('__SIM2RIM_DONE__ ' + json.dumps(dict(ok=False, error=req['job'])), flush=True)\n")
        daemon = pipeline.BlenderDaemon([sys.executable])
        daemon.cmd = [sys.executable, str(script)]
        self.addCleanup(daemon.close)
        full = MagicMock()
        full.__enter__.return_value.write.side_effect = [None, OSError(28, "No space left on device")]
        with patch("sim2rim.pipeline_blender.open", return_value=full, create=True), self.assertRaises(OSError):
            daemon.run_job(dict(job="first"), "log")
        for job in ("second", "third"):
            with self.assertRaisesRegex(RuntimeError, f"blender failed: {job}"):
                daemon.run_job(dict(job=job), str(self.root / "log"), timeout=20)
        # A reported failure is a clean end, so the warm process stays.
        self.assertIsNone(daemon.proc.poll())

    def test_mpfb_check_only_remembers_a_clear_answer(self):
        import subprocess
        from types import SimpleNamespace
        from sim2rim.pipeline_blender import _MPFB_OK, _mpfb_cmd

        cfg = pipeline.ClipConfig(blender_cmd="blender")
        reply = lambda text, code=0: SimpleNamespace(stdout=text, stderr="", returncode=code)
        slow = subprocess.TimeoutExpired("blender", 120)
        with patch.dict(_MPFB_OK, clear=True), patch.object(pipeline.subprocess, "run") as run:
            run.side_effect = [slow, reply("Segmentation fault", -11)]
            with self.assertRaisesRegex(RuntimeError, "could not check Blender for MPFB.*-11"):
                _mpfb_cmd(cfg)
            self.assertFalse(_MPFB_OK)
            run.side_effect = [slow, reply("MPFB_PRESENT")]
            self.assertEqual(_mpfb_cmd(cfg), ["blender"])
            run.side_effect = AssertionError("asked twice")
            self.assertEqual(_mpfb_cmd(cfg), ["blender"])
            _MPFB_OK.clear()
            run.side_effect = [reply("MPFB_MISSING")]
            self.assertIsNone(_mpfb_cmd(cfg))
            self.assertIsNone(_mpfb_cmd(cfg))
            _MPFB_OK.clear()
            run.side_effect = FileNotFoundError("blender")
            self.assertIsNone(_mpfb_cmd(cfg))

    def test_one_shot_worker_forwards_range_and_environment(self):
        cfg = pipeline.ClipConfig(blender_cmd="blender")
        env = dict(SIM2RIM_BLENDER_DAEMON="0", SIM2RIM_DEVICE="cpu", SIM2RIM_BLENDER_TIMEOUT="0")
        with patch.dict(os.environ, SIM2RIM_DEVICE="gpu"), patch.object(pipeline.subprocess, "run") as run:
            run.return_value.returncode = 0
            pipeline.run_blender(cfg, str(self.root), stage="labels", frame_start=0, frame_end=2, env=env)
            self.assertEqual(run.call_args.args[0][-6:], ["--stage", "labels", "--frame-start", "0", "--frame-end", "2"])
            self.assertEqual(run.call_args.kwargs["env"]["SIM2RIM_DEVICE"], "cpu")
            self.assertIsNone(run.call_args.kwargs["timeout"])
            self.assertEqual(os.environ["SIM2RIM_DEVICE"], "gpu")

    def test_failed_split_render_resets_assets_and_discards_preparation(self):
        cfg = pipeline.ClipConfig()
        override = {"SIM2RIM_DEVICE": "gpu", "SIM2RIM_SPLIT_LABELS": "1", "SIM2RIM_ASSETS_DIR": "worker"}
        dest = self.root / "clip"

        def prepare(cfg, folder, progress):
            self.assertEqual(clip_cache.render_assets_dir.get(), "worker")
            Path(folder, "scene.json").write_text("{}")

        def render(cfg, view, stage, **kwargs):
            if stage == "labels":
                raise RuntimeError("failed ray pass")

        token = clip_cache.render_assets_dir.set("outer")
        self.addCleanup(clip_cache.render_assets_dir.reset, token)
        with (patch.object(pipeline, "prepare_clip", prepare),
              patch.object(pipeline, "run_blender", render),
              patch.object(pipeline, "finish_clip") as finish):
            with self.assertRaisesRegex(RuntimeError, "failed ray pass"):
                pipeline.generate_clip(cfg, dest, env=override)
            finish.assert_not_called()
        self.assertFalse(dest.exists())
        self.assertEqual(clip_cache.render_assets_dir.get(), "outer")
