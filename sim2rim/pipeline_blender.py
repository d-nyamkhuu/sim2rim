"""Host-side Blender command selection, MPFB probing and process lifecycle."""
from __future__ import annotations

import atexit
import json
import os
import shlex
import shutil
import subprocess
import threading
import time

from .core.paths import PKG_DIR, read_scene

MPFB_OK = {}


def mpfb_cmd(cfg):
    """Blender command for MPFB body baking, or None when disabled / Blender or extension missing."""
    if not cfg.mpfb or not cfg.render:
        return None
    try:
        cmd = tuple(blender_command(cfg))
    except FileNotFoundError:
        return None
    if cmd not in MPFB_OK:
        probe = list(cmd) + ["-b", "--factory-startup", "-noaudio", "--python-expr",
                             "import addon_utils; m=[x.__name__ for x in addon_utils.modules()]; "
                             "print('MPFB_PRESENT' if 'bl_ext.user_default.mpfb' in m else 'MPFB_MISSING')"]
        # Only a clear answer is remembered. Treating a slow or crashed probe as "missing" would give
        # the rest of the run other bodies than the seed chose.
        for _ in range(2):
            try:
                out = subprocess.run(probe, capture_output=True, text=True, errors="replace", timeout=120)
            except subprocess.TimeoutExpired:
                problem = "Blender did not answer within 120 s"
                continue
            except FileNotFoundError:
                return None  # A preparation host can lack the render worker's Blender.
            except OSError as exc:
                problem = str(exc)
                continue
            if "MPFB_PRESENT" in out.stdout or "MPFB_MISSING" in out.stdout:
                MPFB_OK[cmd] = "MPFB_PRESENT" in out.stdout
                break
            problem = f"Blender exited with {out.returncode}: {(out.stderr or out.stdout)[-500:].strip()}"
        else:
            raise RuntimeError(f"could not check Blender for MPFB ({problem}). "
                               "Check the Blender command, or pass --no-mpfb for reduced-detail bodies.")
    return list(cmd) if MPFB_OK[cmd] else None


def blender_command(cfg):
    if cfg.blender_cmd:
        return shlex.split(cfg.blender_cmd)
    if env := os.environ.get("SIM2RIM_BLENDER"):
        return shlex.split(env)
    if shutil.which("blender"):
        return ["blender"]
    raise FileNotFoundError(
        "Blender executable not found on PATH. Install Blender 5.3 or set SIM2RIM_BLENDER=/path/to/blender."
    )


_DAEMON_SENTINEL = "__SIM2RIM_DONE__ "
_DAEMON_LOCK = threading.Lock()
_DAEMON_WORKERS: dict[tuple, BlenderDaemon] = {}


class BlenderDaemon:
    """Long-lived headless Blender process serving clip jobs without cold startup overhead."""

    def __init__(self, cmd: list[str], env: dict[str, str] | None = None):
        self.cmd = list(cmd) + ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1",
                                "-P", os.path.join(PKG_DIR, "render", "blender_main.py"), "--", "--daemon"]
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> subprocess.Popen:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=self.env,
            )
            # A reader thread lets run_job wait on stdout with a timeout (a hung Blender must not block forever).
            import queue
            self._lines: queue.Queue = queue.Queue()
            threading.Thread(target=self._pump, args=(self.proc, self._lines), daemon=True).start()
        return self.proc

    @staticmethod
    def _pump(proc: subprocess.Popen, lines) -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put("")

    def run_job(self, req: dict, log_path: str, timeout: float | None = None) -> None:
        with self._lock:
            answered = False
            try:
                res = self._exchange(req, log_path, timeout)
                answered = True
            finally:
                # Blender may still be working on this job. Its late reply would answer the next one.
                if not answered:
                    self._kill()
            if not res.get("ok"):
                raise RuntimeError(f"blender failed: {res.get('error', 'unknown error')}")

    def _exchange(self, req: dict, log_path: str, timeout: float | None) -> dict:
        import queue
        proc = self._ensure()
        assert proc.stdin is not None and proc.stdout is not None
        with open(log_path, "a") as lf:
            lf.write(f"$ [daemon] {json.dumps(req)}\n")
            lf.flush()
            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                self.close()
                proc = self._ensure()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
            deadline = None if timeout is None else time.monotonic() + timeout
            lines = self._lines
            while True:
                try:
                    line = lines.get(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError(f"blender daemon job exceeded {timeout:.0f}s; killed") from None
                if not line:
                    raise RuntimeError(f"blender daemon exited unexpectedly ({proc.wait()})")
                if line.startswith(_DAEMON_SENTINEL):
                    return json.loads(line[len(_DAEMON_SENTINEL):])
                lf.write(line)
                lf.flush()

    def _kill(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 - a daemon that cannot quit is killed
            proc.kill()


def close_blender_daemons() -> None:
    with _DAEMON_LOCK:
        for d in _DAEMON_WORKERS.values():
            d.close()
        _DAEMON_WORKERS.clear()


atexit.register(close_blender_daemons)


def blender_timeout(clip_dir, n_views: int = 1, env=None) -> float | None:
    """Seconds a Blender job may run before it is treated as hung (`SIM2RIM_BLENDER_TIMEOUT`, 0 = none).

    Default: 10 min of scene build plus 2 min per frame per view, far above any normal render speed."""
    raw = (env or os.environ).get("SIM2RIM_BLENDER_TIMEOUT")
    if raw is not None and raw.strip() != "":
        return float(raw) if float(raw) > 0 else None
    try:
        n = int(read_scene(clip_dir)["n_frames"])
    except (OSError, ValueError, KeyError):
        return None
    return 600.0 + 120.0 * n * max(1, n_views)


def run_blender(cfg, clip_dir, stage="all", log_path=None, views=None, frame_start=None, frame_end=None,
                env=None, load_blend=None):
    log_path = log_path or os.path.join(clip_dir, "blender.log")
    run_env = {**os.environ, **env} if env else None
    eff_env = run_env if run_env is not None else os.environ
    timeout = blender_timeout(clip_dir, len(views or ()), eff_env)
    if eff_env.get("SIM2RIM_BLENDER_DAEMON", "0") == "1":
        base_cmd = tuple(blender_command(cfg))
        dev = eff_env.get("SIM2RIM_DEVICE", "cpu")
        cuda = eff_env.get("CUDA_VISIBLE_DEVICES", "")
        key = (base_cmd, dev, cuda, *(eff_env.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "EGL_VISIBLE_DEVICES", "SIM2RIM_THREADS", "SIM2RIM_ASSETS_DIR")))
        with _DAEMON_LOCK:
            daemon = _DAEMON_WORKERS.get(key)
            if daemon is None:
                d_env = dict(eff_env)
                for tk in ("TMPDIR", "TEMP", "TMP"):
                    if d_env.get(tk, "").endswith("/_tmp"):
                        d_env[tk] = "/tmp"
                daemon = _DAEMON_WORKERS[key] = BlenderDaemon(list(base_cmd), env=d_env)
        req = dict(
            clip_dir=os.path.abspath(clip_dir),
            stage=stage,
            views=[os.path.abspath(v) for v in views] if (views and len(views) > 1) else None,
            frame_start=int(frame_start) if frame_start is not None else None,
            frame_end=int(frame_end) if frame_end is not None else None,
            load_blend=os.path.abspath(load_blend) if load_blend else None,
            frames=eff_env.get("SIM2RIM_FRAMES", ""),
            device=dev,
        )
        daemon.run_job(req, log_path, timeout=timeout)
        return
    cmd = blender_command(cfg) + ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "-P",
                                  os.path.join(PKG_DIR, "render", "blender_main.py"), "--", clip_dir, "--stage", stage]
    if views and len(views) > 1:
        cmd += ["--views", ",".join(views)]
    if frame_start is not None:
        cmd += ["--frame-start", str(int(frame_start))]
    if frame_end is not None:
        cmd += ["--frame-end", str(int(frame_end))]
    if load_blend:
        cmd += ["--load-blend", os.path.abspath(load_blend)]
    with open(log_path, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        try:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=run_env, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"blender exceeded {timeout:.0f}s (SIM2RIM_BLENDER_TIMEOUT); killed, see {log_path}") from None
    if p.returncode != 0:
        with open(log_path, "rb") as log:
            log.seek(max(0, os.path.getsize(log_path) - 4096))
            raise RuntimeError(f"blender failed ({p.returncode}):\n{log.read().decode(errors='replace')}")
