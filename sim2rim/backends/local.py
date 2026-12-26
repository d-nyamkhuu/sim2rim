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
    if env := os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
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


def _gpu_env(gpu_id: str | None) -> dict[str, str]:
    if gpu_id is None:
        return {}
    return {"CUDA_VISIBLE_DEVICES": gpu_id, "EGL_VISIBLE_DEVICES": gpu_id, "HIP_VISIBLE_DEVICES": gpu_id,
            "SIM2RIM_DEVICE": "gpu"}


def _init_worker(gpu_queue, threads_per_worker: int | None = None) -> None:
    """Bind this worker (process or thread) to one GPU for its whole lifetime."""
    gpu_id = gpu_queue.get() if gpu_queue is not None else None
    env = {"SIM2RIM_BLENDER_DAEMON": os.environ.get("SIM2RIM_BLENDER_DAEMON", "1"), **_gpu_env(gpu_id)}
    if threads_per_worker is not None and not os.environ.get("SIM2RIM_THREADS"):
        env["SIM2RIM_THREADS"] = str(threads_per_worker)
        if not isinstance(gpu_queue, queue.Queue):  # ProcessPoolExecutor worker: cap in-process thread pools too
            os.environ["SIM2RIM_THREADS"] = str(threads_per_worker)
    _WORKER.env = env
    _WORKER.gpu = gpu_id


def _run_one_worker(args: tuple) -> tuple[str, str | None, str | None]:
    cfg, out_dir, retries, phase = args
    from ..pipeline import generate_clip
    from ..sim.events import EventNotFound

    env, gpu_id = getattr(_WORKER, "env", {}), getattr(_WORKER, "gpu", None)
    call_kw = {"phase": phase} if phase != "all" else {}
    for attempt in range(retries + 1):
        try:
            generate_clip(cfg, out_dir, progress=lambda *_a, **_k: None, env=env, **call_kw)
            return out_dir, None, gpu_id
        except EventNotFound as exc:
            return out_dir, f"EventNotFound: {exc}", gpu_id
        except (FileNotFoundError, ValueError) as exc:
            return out_dir, str(exc), gpu_id
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries:
                return out_dir, str(exc), gpu_id
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return out_dir, "unknown error", gpu_id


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
        call_kw = {"phase": phase} if phase != "all" else {}
        if self.workers == 1 and not self.gpu_ids:
            from ..pipeline import close_blender_daemons, generate_clip
            from ..sim.events import EventNotFound
            prev_daemon = os.environ.get("SIM2RIM_BLENDER_DAEMON")
            if len(jobs) > 1:
                os.environ.setdefault("SIM2RIM_BLENDER_DAEMON", "1")
            results = []
            try:
                for cfg, out_dir in jobs:
                    err = None
                    for attempt in range(self.retries + 1):
                        try:
                            generate_clip(cfg, out_dir, progress=progress, **call_kw)
                            err = None
                            break
                        except EventNotFound as exc:
                            err = f"EventNotFound: {exc}"
                            break
                        except (FileNotFoundError, ValueError) as exc:
                            err = str(exc)
                            break
                        except Exception as exc:  # noqa: BLE001
                            err = str(exc)
                            if attempt < self.retries:
                                progress(f"[sim2rim] clip {cfg.seed} retry {attempt + 1}/{self.retries}: {exc}")
                                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    if err is not None:
                        progress(f"[sim2rim] clip {cfg.seed} failed: {err}")
                    results.append((out_dir, err))
            finally:
                if len(jobs) > 1:
                    close_blender_daemons()
                    if prev_daemon is None:
                        os.environ.pop("SIM2RIM_BLENDER_DAEMON", None)
            return results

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
            max_workers=self.workers, initializer=_init_worker, initargs=(gpu_queue, threads_per_worker))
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
