"""Local / multi-GPU workstation / Docker Blender execution backend."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing
import os
import queue
import subprocess
import threading
import time


def detect_gpus() -> list[str]:
    """Detect available GPU indices from `CUDA_VISIBLE_DEVICES` or `nvidia-smi`."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env = os.environ["CUDA_VISIBLE_DEVICES"]
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def parse_gpus(gpus: str | list | tuple | None) -> list[str]:
    """Normalize GPU spec (`None`, `'auto'`, `'0,1,2'`, or `[0, 1]`) into string IDs."""
    if gpus is None or gpus == "":
        return []
    if isinstance(gpus, str):
        return detect_gpus() if gpus.strip().lower() == "auto" else [g.strip() for g in gpus.split(",") if g.strip()]
    return [str(g).strip() for g in gpus if str(g).strip()]


_WORKER = threading.local()  # per worker thread/process: env overrides of the GPU it is bound to


def gpu_env(gpu_id: str | None) -> dict[str, str]:
    if gpu_id is None:
        return {}
    return {"CUDA_VISIBLE_DEVICES": gpu_id, "EGL_VISIBLE_DEVICES": gpu_id, "HIP_VISIBLE_DEVICES": gpu_id,
            "SIM2RIM_DEVICE": "gpu"}


def _init_worker(gpu_queue, threads_per_worker: int | None = None, process_worker=False) -> None:
    """Bind this worker (process or thread) to one GPU for its whole lifetime."""
    gpu_id = gpu_queue.get() if gpu_queue is not None else None
    env = {"SIM2RIM_BLENDER_DAEMON": os.environ.get("SIM2RIM_BLENDER_DAEMON", "1"), **gpu_env(gpu_id)}
    if threads_per_worker is not None and not os.environ.get("SIM2RIM_THREADS"):
        env["SIM2RIM_THREADS"] = str(threads_per_worker)
        if process_worker:  # A thread must never change other workers’ limits.
            os.environ["SIM2RIM_THREADS"] = str(threads_per_worker)
    _WORKER.env = env
    _WORKER.gpu = gpu_id


def _attempt(cfg, out_dir, retries, phase, *, progress, env=None, on_retry=None) -> str | None:
    """Generate one clip, retrying unexpected failures. Return the final error, if any."""
    from ..pipeline import generate_clip
    from ..sim.events import EventNotFound

    options = {**({"phase": phase} if phase != "all" else {}), **({"env": env} if env is not None else {})}
    for attempt in range(retries + 1):
        try:
            generate_clip(cfg, out_dir, progress=progress, **options)
            return None
        except EventNotFound as exc:
            return f"EventNotFound: {exc}"
        except (FileNotFoundError, ValueError) as exc:  # Another attempt would fail the same way.
            return str(exc)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            if attempt < retries:
                if on_retry:
                    on_retry(attempt + 1, exc)
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return error


def _run_one_worker(args: tuple) -> tuple[str, str | None, str | None]:
    cfg, out_dir, retries, phase = args
    error = _attempt(cfg, out_dir, retries, phase, progress=lambda *_a, **_k: None, env=getattr(_WORKER, "env", {}))
    return out_dir, error, getattr(_WORKER, "gpu", None)


class LocalBackend:
    """Runs `generate_clip` sequentially or across parallel multi-GPU worker processes."""

    def __init__(self, *, workers: int | None = None, gpus: str | list | tuple | None = None,
                 retries: int = 0, use_threads: bool = False):
        self.gpu_ids = parse_gpus(gpus)
        self.workers = max(1, workers if workers is not None else (len(self.gpu_ids) or 1))
        self.retries = max(0, int(retries))
        self.use_threads = use_threads

    def run_clips(self, jobs: list[tuple], *, phase: str = "all", progress=print) -> list[tuple[str, str | None]]:
        if not jobs:
            return []
        if self.workers == 1 and not self.gpu_ids:
            return self._run_in_process(jobs, phase, progress)

        if self.gpu_ids:
            progress(f"[sim2rim/local] launching {self.workers} worker(s) across GPUs {','.join(self.gpu_ids)} for {len(jobs)} clip(s) (phase={phase})")
        else:
            progress(f"[sim2rim/local] launching {self.workers} parallel worker(s) for {len(jobs)} clip(s) (phase={phase})")

        # Each worker binds to one GPU for life (worker w -> gpu w % n), so jobs never double up on a GPU while
        # another idles, and each worker keeps at most one warm Blender daemon.
        gpu_queue = None
        if self.gpu_ids:
            gpu_queue = queue.Queue() if self.use_threads else multiprocessing.get_context().Queue()
            for w in range(self.workers):
                gpu_queue.put(self.gpu_ids[w % len(self.gpu_ids)])
        threads_per_worker = max(1, (os.cpu_count() or 1) // self.workers) if self.workers > 1 else None
        pool = (ThreadPoolExecutor if self.use_threads else ProcessPoolExecutor)(
            max_workers=self.workers, initializer=_init_worker, initargs=(gpu_queue, threads_per_worker, not self.use_threads))
        by_dir: dict[str, str | None] = {}
        with pool:
            futs = {pool.submit(_run_one_worker, (cfg, out_dir, self.retries, phase)): (cfg.seed, out_dir) for cfg, out_dir in jobs}
            done = 0
            for fut in as_completed(futs):
                seed, out_dir = futs[fut]
                done += 1
                gpu_id = None
                try:
                    _, err, gpu_id = fut.result()
                except Exception as exc:  # noqa: BLE001
                    err = str(exc)
                by_dir[out_dir] = err
                tag = f" gpu={gpu_id}" if gpu_id is not None else ""
                if err is None:
                    progress(f"[sim2rim/local] [{done}/{len(jobs)}] seed={seed}{tag} done → {out_dir}")
                else:
                    progress(f"[sim2rim/local] [{done}/{len(jobs)}] seed={seed}{tag} failed: {err}")
        return [(out_dir, by_dir[out_dir]) for _, out_dir in jobs]

    def _run_in_process(self, jobs, phase, progress):
        from ..pipeline import close_blender_daemons

        env = {"SIM2RIM_BLENDER_DAEMON": "1"} if len(jobs) > 1 and "SIM2RIM_BLENDER_DAEMON" not in os.environ else None
        results = []
        try:
            for cfg, out_dir in jobs:
                def on_retry(attempt, exc, seed=cfg.seed):
                    progress(f"[sim2rim] clip {seed} retry {attempt}/{self.retries}: {exc}")

                error = _attempt(cfg, out_dir, self.retries, phase, progress=progress, env=env, on_retry=on_retry)
                if error is not None:
                    progress(f"[sim2rim] clip {cfg.seed} failed: {error}")
                results.append((out_dir, error))
        finally:
            if len(jobs) > 1:
                close_blender_daemons()
        return results
