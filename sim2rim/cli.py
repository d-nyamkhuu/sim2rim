"""Command line interface.

  python -m sim2rim generate --out out/clip1 --seed 1 --duration 8 --quality draft --outcomes make_three,block
  python -m sim2rim dataset  --out datasets/run1 --n 20 --duration 6 --quality preview
  python -m sim2rim bulk     --out datasets/hoops_10h --hours 10 --tasks detect,pose,track --env-mix arena=0.5,gym=0.3,outdoor=0.2
  python -m sim2rim simulate --out out/sim1 --duration 20          (engine only: 3D ground truth, no render)
  python -m sim2rim replay --out out/replays/layup --start horns_split --seed 1 --duration 6 --outcomes make_layup
  python -m sim2rim overlay  out/clip1 | verify | relabel | slice | inspect | list
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys

from .camera import CAMERA_TYPES
from .export.bulk import ALL_FORMATS, TASKS, BulkSpec, parse_mix, parse_splits, parse_worker_slice, run_bulk
from .pipeline import PHASES, ClipConfig, ENVIRONMENTS, QUALITY, generate_clip
from .sim.events import EVENT_LABELS, EventNotFound, event_selector
from .bridge import DEFENSE_SCHEMES, OUTCOMES, START_MODES as STARTS

_CAM_CHOICES = CAMERA_TYPES + ["director"]
_REPLAY_STAGES = [
    ("--motion-catalog", dict(metavar="PATH", help="match poses using the synthetic v3 catalog at 120 Hz")),
    ("--solve-contacts", dict(action="store_true", help="refine body, ball and foot contacts at 120 Hz")),
    ("--autonomous", dict(action="store_true", help="enable autonomous decisions at 120 Hz unless a plan or event is requested")),
    ("--cache-dir", dict(metavar="PATH", help="reuse 120 Hz simulation, matching and contact stages across clips")),
]
_COMMON_ARGS = [
    *_REPLAY_STAGES,
    ("--seed", dict(type=int, default=0)), ("--duration", dict(type=float, default=8.0)),
    ("--fps", dict(type=float, default=30.0)), ("--court", dict(choices=["nba", "wnba", "ncaa", "fiba"])),
    ("--fixed-clock", dict(action="store_true", default=True, help="use the native 120 Hz clock (always enabled)")),
    ("--start", dict(choices=STARTS)), ("--outcomes", dict(help="comma list of forced possession outcomes (see `list`)")),
    ("--weights", dict(help='JSON dict of outcome weights, e.g. \'{"block": 0.3}\'')),
    ("--defense", dict(choices=DEFENSE_SCHEMES)),
    ("--camera", dict(choices=_CAM_CHOICES)),
    ("--cameras", dict(type=lambda s: [v.strip() for v in s.split(",")], help="comma-separated synchronized camera views")),
    ("--env", dict(choices=sorted(set(ENVIRONMENTS)))),
    ("--require-event", dict(help="accept only a clip containing this observed event or outcome")),
    ("--max-event-attempts", dict(type=int, default=8, help="maximum simulation candidates per clip")),
    ("--renderer", dict(choices=["cycles", "eevee"], default="cycles", help="RGB render engine")),
    ("--quality", dict(choices=list(QUALITY), default="draft")),
    ("--width", dict(type=int)), ("--height", dict(type=int)), ("--samples", dict(type=int)),
    ("--motion-blur", dict(type=int, choices=[0, 1])),
    ("--lens-distortion", dict(action="store_true")), ("--save-blend", dict(action="store_true")),
    ("--no-overlay", dict(action="store_true")),
    ("--prune-intermediates", dict(action="store_true", help="delete frames_id, assets, and logs after export")),
    ("--drop-frames", dict(action="store_true", help="delete frames/rgb_*.jpg after video.mp4 and labels are written")),
    ("--blender", dict(help="blender command (default: $SIM2RIM_BLENDER or `blender` on PATH)")),
    ("--formats", dict(default=None, help=f"comma list of export formats ({','.join(ALL_FORMATS)})")),
    ("--pace", dict(type=float, default=1.0, help="event density (1.0 ≈ real pace)")),
    ("--scenario-share", dict(type=float, default=0.2, help="share of random-start clips routed to game-phase scenarios (0..1)")),
    ("--no-id-pass", dict(action="store_true", help="skip Workbench ID pass and pixel masks (keeps ray-cast pose/boxes/tracks/events)")),
    ("--gpus", dict(default=None, help="local GPU IDs (`auto` or comma list like `0,1,2,3`). Single clips use the first ID")),
    ("--workers", dict(type=int, default=None, help="local parallel worker processes (default: GPU count or 1)")),
    ("--no-mpfb", dict(action="store_true", help="build bodies without the MPFB extension")),
]
_BULK_ARGS = [
    ("--spec", dict(help="path to a JSON BulkSpec recipe (overridden by explicit CLI flags)")),
    ("--hours", dict(type=float, help="target total video hours across all views (e.g. 10.0)")),
    ("--n", dict(type=int, help="explicit total number of clips")),
    ("--splits", dict(help="explicit split seed ranges, e.g. train=0:3600,val=100000:450,test=200000:450")),
    ("--split-ratios", dict(default=None, help="split ratios when using --hours/--n (default train=0.8,val=0.1,test=0.1)")),
    ("--split-seed-stride", dict(type=int, default=1_000_000, help="seed offset between splits")),
    ("--env-mix", dict(help="stratified venue mix, e.g. arena=0.5,gym=0.3,outdoor=0.2")),
    ("--camera-mix", dict(help="stratified camera mix, e.g. broadcast_main=0.45,broadcast_left=0.15,broadcast_right=0.15")),
    ("--event-mix", dict(help="guaranteed rare-event shares (sum <= 1), e.g. block=0.08,tov_charge=0.05,dunk=0.10")),
    ("--court-mix", dict(help="stratified court mix, e.g. nba=0.6,fiba=0.25,ncaa=0.15")),
    ("--defense-mix", dict(help="stratified defense mix, e.g. man=0.7,zone=0.2,press=0.1")),
    ("--tasks", dict(help=f"comma-separated ML tasks ({','.join(TASKS)})")),
    ("--shard-size", dict(type=int, default=100, help="clips per COCO/YOLO/HF shard")),
    ("--hf-export", dict(action="store_true", help="export Hugging Face Hub Hybrid dataset under <out>/hf/")),
    ("--phase", dict(choices=list(PHASES), default="all", help="decoupled execution phase (prepare, cpu-build, render, finish, or all)")),
    ("--worker-slice", dict(default=None, help="multi-machine slice `k/N` (e.g. 0/4) processing manifest rows i %% N == k")),
    ("--no-merge", dict(action="store_true", help="skip sharded dataset export after rendering")),
    ("--keep-intermediates", dict(action="store_true", help="keep frames_id, assets, scene.blend, and logs (pruned by default in bulk)")),
    ("--overlay", dict(action="store_true", help="render overlay.mp4 per clip (disabled by default in bulk)")),
    ("--no-resume", dict(action="store_true", help="re-run clips even if phase completion marker already exists")),
    ("--retries", dict(type=int, default=2, help="retries per failed clip")),
    ("--dry-run", dict(action="store_true", help="write manifest.jsonl and print plan without rendering")),
    ("--shards-only", dict(action="store_true", help="export shards / HF dataset from already-completed clips without rendering")),
    ("--no-render", dict(action="store_true", help="simulate + export 3D ground truth only (no Blender)")),
    ("--video-only", dict(action="store_true", help="skip label rendering, export, and overlay")),
]


def _cfg(a, **over):
    default_formats = list(ALL_FORMATS)
    fmts = [f.strip() for f in a.formats.split(",") if f.strip()] if a.formats else default_formats
    kw = dict(
        seed=a.seed, duration=a.duration, fps=a.fps, court=a.court, start=a.start,
        outcomes=a.outcomes.split(",") if a.outcomes else None,
        outcome_weights=json.loads(a.weights) if a.weights else None, defense=a.defense,
        camera=a.camera, cameras=a.cameras, environment=a.env, quality=a.quality, width=a.width, height=a.height,
        samples=a.samples, motion_blur=None if a.motion_blur is None else bool(a.motion_blur),
        save_blend=a.save_blend, keep_frames=not a.drop_frames, prune_intermediates=a.prune_intermediates,
        overlay=not a.no_overlay, blender_cmd=a.blender, formats=fmts, pace=a.pace,
        scenario_share=a.scenario_share,
        mpfb=not a.no_mpfb and a.cmd != "simulate", renderer=a.renderer, lens_distortion=a.lens_distortion,
        video_only=getattr(a, "video_only", False), id_pass=not a.no_id_pass,
        required_event=a.require_event, max_event_attempts=a.max_event_attempts,
        autonomous=a.autonomous, cache_dir=a.cache_dir,
        motion_catalog=a.motion_catalog, solve_contacts=a.solve_contacts, fixed_clock=a.fixed_clock,
    )
    kw.update(over)
    return ClipConfig(**kw)


def _backend_opts(a) -> dict:
    return dict(workers=a.workers, gpus=a.gpus)


# CLI dest -> ClipConfig field for flags that map onto a bulk recipe's base clip config.
_BASE_FIELDS = {
    "duration": "duration", "fps": "fps", "court": "court", "start": "start", "outcomes": "outcomes",
    "motion_catalog": "motion_catalog", "solve_contacts": "solve_contacts", "fixed_clock": "fixed_clock",
    "autonomous": "autonomous", "cache_dir": "cache_dir",
    "weights": "outcome_weights", "defense": "defense", "camera": "camera", "cameras": "cameras", "env": "environment",
    "require_event": "required_event", "max_event_attempts": "max_event_attempts", "renderer": "renderer",
    "quality": "quality", "width": "width", "height": "height", "samples": "samples", "motion_blur": "motion_blur",
    "lens_distortion": "lens_distortion", "save_blend": "save_blend", "no_overlay": "overlay",
    "prune_intermediates": "prune_intermediates", "drop_frames": "keep_frames", "blender": "blender_cmd",
    "pace": "pace", "scenario_share": "scenario_share", "no_id_pass": "id_pass",
    "no_mpfb": "mpfb", "no_render": "render", "video_only": "video_only",
    "keep_intermediates": "prune_intermediates", "overlay": "overlay",
}


def _explicit_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Dests of the options literally present on the command line (so recipe values are only overridden on request)."""
    present = {tok.split("=", 1)[0] for tok in argv if tok.startswith("--")}
    return {act.dest for act in parser._actions if any(o in present for o in act.option_strings)}


def _publish_replay(stage, out, obsolete):
    """Roll back the recording and its companions together on any publication error."""
    from contextlib import ExitStack

    staged = list(stage.iterdir())
    with ExitStack() as rollback:
        for dest in [*obsolete, *(out / file.name for file in staged)]:
            if dest.exists() or dest.is_symlink():
                if dest.is_dir() and not dest.is_symlink():
                    raise IsADirectoryError(dest)
                backup = dest.replace(stage / ("old-" + dest.name))
                rollback.callback(backup.replace, dest)
        for file in staged:
            dest = file.replace(out / file.name)
            rollback.callback(dest.unlink)
        rollback.pop_all()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sim2rim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    replay = sub.add_parser("replay", help="record or reopen a 120 Hz possession in an offline 3D viewer", allow_abbrev=False)
    replay.add_argument("--out", required=True, help="output directory for index.html and new recordings")
    replay.add_argument("--load", help="reopen an existing replay.npz without simulating")
    replay.add_argument("--compare", metavar="PATH", help="compare against a saved baseline replay.npz")
    replay.add_argument("--pose-audit", metavar="DIR", help="pose audit results for the main replay")
    replay.add_argument("--baseline-pose-audit", metavar="DIR", help="pose audit results for the baseline")
    replay_flags = {"--seed", "--duration", "--start", "--court", "--outcomes", "--weights", "--defense",
                    "--require-event", "--max-event-attempts"}
    replay_flags.update(flag for flag, _ in _REPLAY_STAGES)
    for flag, kwargs in _COMMON_ARGS:
        if flag in replay_flags:
            replay.add_argument(flag, **kwargs)
    subparsers = {}
    for name, hlp, extra in (
        ("generate", "render one clip + labels", [
            ("--video-only", dict(action="store_true", help="skip label rendering, export and overlay")),
            ("--phase", dict(choices=list(PHASES), default="all", help="decoupled execution phase (prepare, cpu-build, render, finish, or all)")),
        ]),
        ("dataset", "render N randomized clips and merge labels", [
            ("--video-only", dict(action="store_true", help="write videos and dataset index, skip label passes")),
            ("--n", dict(type=int, default=10)),
            ("--resume", dict(action="store_true", help="skip clips that already have _DONE.json")),
        ]),
        ("bulk", "plan & run stratified multi-hour batch generation with resume and sharded exports", _BULK_ARGS),
        ("simulate", "engine only (3D ground truth + events, no rendering)", []),
    ):
        # allow_abbrev=False: `bulk --spec` detects explicitly passed flags by their exact spelling.
        p = subparsers[name] = sub.add_parser(name, help=hlp, allow_abbrev=False)
        p.add_argument("--out", required=True)
        for flag, kw in extra + _COMMON_ARGS:
            p.add_argument(flag, **kw)
    for name, hlp, args in (
        ("overlay", "(re)draw the label overlay video for a clip", [("clip_dir", {})]),
        ("verify", "verify exported labels (COCO/YOLO/MOT/TrackNet/Events) and redraw QA frame",
         [("clip_dir", {}), ("--frame", dict(type=int, default=None)), ("--no-redraw", dict(action="store_true"))]),
        ("relabel", "re-run Blender labels pass, exporters, and overlay for an existing clip",
         [("clip_dir", {}), ("--formats", dict(default=None)), ("--no-overlay", dict(action="store_true")), ("--blender", dict(default=None))]),
        ("slice", "slice a prepared clip's gt.npz and scene.json to an inclusive frame window",
         [("clip_dir", {}), ("--start-frame", dict(type=int, required=True)), ("--end-frame", dict(type=int, required=True)), ("--out", dict(required=True))]),
        ("prebake-humans", "pre-bake all quantized MakeHuman body variants into assets/humans/ on CPU",
         [("--blender", dict(default=None, help="blender command (default: $SIM2RIM_BLENDER or `blender` on PATH)")),
          ("--no-mpfb", dict(action="store_true", help="bake pure-NumPy bodies without MPFB extension")),
          ("--male-only", dict(action="store_true", help="skip female (WNBA) variants")),
          ("--out", dict(default=None, help="output directory (default: assets/humans/)"))]),
        ("inspect", "validate a native engine recording and print its JSON summary", [("file", {})]),
        ("list", "list outcomes, cameras, environments, starts, tasks, and formats", []),
    ):
        p = sub.add_parser(name, help=hlp)
        for flag, kw in args:
            p.add_argument(flag, **kw)
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)

    if a.cmd in ("generate", "simulate", "dataset", "bulk", "replay"):
        if a.weights:
            try:
                if not isinstance(json.loads(a.weights), dict):
                    raise ValueError("not a JSON object")
            except ValueError as exc:
                ap.error(f"--weights must be a JSON object of outcome weights: {exc}")
        if (views := getattr(a, "cameras", None)) and (len(set(views)) != len(views) or any(v not in _CAM_CHOICES for v in views)):
            ap.error("--cameras requires distinct supported camera names")
        if getattr(a, "formats", None):
            unknown = [f.strip() for f in a.formats.split(",") if f.strip() not in ALL_FORMATS]
            if unknown:
                ap.error(f"Unsupported export formats: {unknown}")
        if a.max_event_attempts < 1:
            ap.error("--max-event-attempts must be positive")
        if a.require_event is not None:
            try:
                event_selector(a.require_event)
            except ValueError as exc:
                ap.error(str(exc))

    if a.cmd == "replay":
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .sim.replay import Replay, record
        from .viewer import write_viewer

        out = Path(a.out)
        display_options = {"out", "load", "compare", "pose_audit", "baseline_pose_audit"}
        if a.load and _explicit_dests(replay, argv) - display_options:
            ap.error("--load takes a saved replay and cannot change simulation options")
        try:
            def same_input(path, dest):
                return path and dest.exists() and Path(path).samefile(dest)

            def checksum(path):
                with path.open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").hexdigest()

            marker = out / ".sim2rim-baseline.sha256"
            if any(same_input(path, out / "index.html") for path in (a.load, a.compare)):
                ap.error("Viewer output would overwrite an input file")
            if not a.load and any(same_input(a.compare, path) for path in (out / "replay.npz", marker)):
                ap.error("Recording would overwrite --compare. Choose a different output directory")
            recording = Replay.load(a.load) if a.load else record(
                duration=a.duration, seed=a.seed, start=a.start, court=a.court or "nba", defense=a.defense or "man",
                outcomes=a.outcomes.split(",") if a.outcomes else None, weights=json.loads(a.weights) if a.weights else None,
                required_event=a.require_event, max_event_attempts=a.max_event_attempts,
                motion_catalog=a.motion_catalog, solve_contacts=a.solve_contacts,
                autonomous=a.autonomous, cache_dir=a.cache_dir, keep_baseline=not a.compare)
            baseline = Replay.load(a.compare) if a.compare else recording.baseline
            if a.baseline_pose_audit and not baseline:
                ap.error("--baseline-pose-audit requires a comparison replay")
            out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out) as temp:
                stage = Path(temp)
                write_viewer(recording, stage / "index.html", baseline=baseline, pose_audit=a.pose_audit,
                             baseline_pose_audit=a.baseline_pose_audit)
                obsolete = []
                if not a.load:
                    recording.save(stage / "replay.npz")
                    target = out / "baseline.npz"
                    if baseline and not same_input(a.compare, target):
                        baseline.save(stage / target.name)
                        digest = checksum(stage / target.name)
                        (stage / marker.name).write_text(digest)
                    elif marker.is_file() and not marker.is_symlink():
                        # Only remove a baseline generated here and still unchanged.
                        if (not baseline and target.is_file() and not target.is_symlink()
                                and marker.read_text() == checksum(target)):
                            obsolete.append(target)
                        obsolete.append(marker)
                _publish_replay(stage, out, obsolete)
        except (ValueError, OSError, KeyError) as exc:
            ap.error(str(exc))
        print(f"{len(recording.frames)} ticks at {recording.clock['tick_hz']} Hz. Open {(out / 'index.html').resolve()}")
        return 0

    if a.cmd == "inspect":
        from .engine.__main__ import main as inspect
        return inspect(argv)
    if a.cmd == "list":
        for k, vals in (
            ("outcomes    ", OUTCOMES), ("events      ", EVENT_LABELS), ("cameras     ", _CAM_CHOICES),
            ("environments", sorted(set(ENVIRONMENTS))), ("starts      ", STARTS),
            ("tasks       ", [f"{t} -> {','.join(f) or 'video_only'}" for t, f in TASKS.items()]),
            ("formats     ", ALL_FORMATS),
            ("quality     ", [f"{k} {v['width']}x{v['height']} {v['samples']}spp" for k, v in QUALITY.items()]),
        ):
            print(f"{k}: {', '.join(vals)}")
        return 0
    if a.cmd == "overlay":
        from .export.viz import overlay_video
        try:
            print(overlay_video(a.clip_dir))
        except (ValueError, OSError, KeyError) as exc:
            ap.error(str(exc))
        return 0
    if a.cmd == "verify":
        from .export.verify import verify_clip
        return 0 if verify_clip(a.clip_dir, redraw_frame=a.frame, redraw=not a.no_redraw).ok else 1
    if a.cmd == "relabel":
        from .clip import relabel_clip
        relabel_clip(a.clip_dir, formats=a.formats.split(",") if a.formats else None,
                     overlay=False if a.no_overlay else None, blender_cmd=a.blender)
        return 0
    if a.cmd == "slice":
        from .clip import slice_clip
        try:
            print(slice_clip(a.clip_dir, a.out, a.start_frame, a.end_frame))
        except (ValueError, OSError, KeyError) as exc:
            ap.error(str(exc))
        return 0
    if a.cmd == "prebake-humans":
        from .assets import humans
        from .pipeline import _mpfb_cmd
        bcmd = None if a.no_mpfb else _mpfb_cmd(ClipConfig(blender_cmd=a.blender, mpfb=True, render=True))
        if not a.no_mpfb and bcmd is None:
            print("sim2rim: MPFB baking unavailable, prebaking NumPy variants (see tools/mpfb/setup.sh)")
        kw = {"out_dir": a.out} if a.out else {}
        humans.prebake_all_variants(blender_cmd=bcmd, include_female=not a.male_only, **kw)
        return 0
    if a.cmd in ("generate", "simulate"):
        cfg = _cfg(a, render=a.cmd == "generate")
        phase = getattr(a, "phase", "all") if a.cmd == "generate" else "all"
        try:
            from .backends.local import _gpu_env, parse_gpus
            devices = parse_gpus(a.gpus) if cfg.render else []
            routing = {"env": _gpu_env(devices[0])} if devices else {}
            generate_clip(cfg, a.out, phase=phase, **routing)
        except (EventNotFound, FileNotFoundError, ValueError) as exc:
            print(f"[sim2rim] {exc}", file=sys.stderr)
            return 1
        return 0
    if a.cmd == "dataset":
        from .export.dataset import generate_dataset
        clips = generate_dataset(a.out, a.n, seed0=a.seed, base=_cfg(a), backend="local",
                                 resume=a.resume, backend_opts=_backend_opts(a))
        return 0 if len(clips) == a.n else 1
    if a.cmd == "bulk":
        explicit = _explicit_dests(subparsers["bulk"], argv)
        try:
            if a.spec:
                # A JSON recipe is the baseline; only flags typed on the command line override it.
                spec = BulkSpec.from_json(a.spec, out_dir=a.out)
                full = _cfg(a, render=not a.no_render)
                base_over = {f: getattr(full, f) for d, f in _BASE_FIELDS.items() if d in explicit}
                if "no_overlay" in explicit:
                    base_over["overlay"] = False
                if "overlay" in explicit:
                    base_over["overlay"] = True
                if "keep_intermediates" in explicit:
                    base_over["prune_intermediates"] = False
                elif "prune_intermediates" in explicit:
                    base_over["prune_intermediates"] = True
                if "no_mpfb" in explicit or "no_render" in explicit:
                    base_over["mpfb"] = not a.no_mpfb and not a.no_render
                # Explicit single choices also supersede mutually exclusive
                # recipe options that would otherwise mask them in plan_bulk.
                over = {}
                if "video_only" not in explicit and (a.formats or (
                        a.tasks and any(task.strip() != "video" for task in a.tasks.split(",")))):
                    base_over["video_only"] = False
                if "cameras" in explicit:
                    base_over["camera"] = None
                    over["camera_mix"] = None
                elif "camera" in explicit or "camera_mix" in explicit:
                    base_over["cameras"] = None
                    if "camera_mix" in explicit:
                        base_over["camera"] = None
                    else:
                        over["camera_mix"] = None
                for option, mix in (("env", "env_mix"), ("court", "court_mix"),
                                    ("defense", "defense_mix"), ("require_event", "event_mix")):
                    if option in explicit and mix not in explicit:
                        over[mix] = None
                if {"n", "hours", "splits"}.intersection(explicit):
                    over.update(splits=None, n_clips=None, hours=None)
                if base_over:
                    over["base"] = replace(spec.base, **base_over)
            else:
                base = _cfg(a, render=not a.no_render, overlay=a.overlay,
                            prune_intermediates=not a.keep_intermediates,
                            mpfb=not a.no_mpfb and not a.no_render)
                spec, over = BulkSpec(out_dir=a.out, base=base), {}
                explicit |= {"shard_size", "hf_export", "phase", "worker_slice", "no_merge", "no_resume", "retries", "split_seed_stride"}
            for dest, field_name, value in (
                ("hours", "hours", a.hours), ("n", "n_clips", a.n), ("seed", "seed0", a.seed),
                ("splits", "splits", a.splits and parse_splits(a.splits)),
                ("split_ratios", "split_ratios", a.split_ratios and parse_mix(a.split_ratios)),
                ("split_seed_stride", "split_seed_stride", a.split_seed_stride),
                ("env_mix", "env_mix", a.env_mix and parse_mix(a.env_mix)),
                ("camera_mix", "camera_mix", a.camera_mix and parse_mix(a.camera_mix)),
                ("event_mix", "event_mix", a.event_mix and parse_mix(a.event_mix)),
                ("court_mix", "court_mix", a.court_mix and parse_mix(a.court_mix)),
                ("defense_mix", "defense_mix", a.defense_mix and parse_mix(a.defense_mix)),
                ("tasks", "tasks", a.tasks and [t.strip() for t in a.tasks.split(",") if t.strip()]),
                ("formats", "formats", a.formats and [f.strip() for f in a.formats.split(",") if f.strip()]),
                ("shard_size", "shard_size", a.shard_size), ("hf_export", "hf_export", a.hf_export),
                ("phase", "phase", a.phase),
                ("worker_slice", "worker_slice", a.worker_slice and parse_worker_slice(a.worker_slice)),
                ("no_merge", "merge", not a.no_merge), ("no_resume", "resume", not a.no_resume),
                ("retries", "retries", a.retries),
            ):
                if dest in explicit:
                    over[field_name] = value
            spec = replace(spec, **over)
            spec.validate()
            res = run_bulk(spec, backend="local", backend_opts=_backend_opts(a), dry_run=a.dry_run, shards_only=a.shards_only)
        except ValueError as exc:
            ap.error(str(exc))
        return 0 if res.get("failed", 0) == 0 else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
