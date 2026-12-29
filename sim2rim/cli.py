"""Command line interface.

  python -m sim2rim generate --out out/clip1 --seed 1 --duration 8 --quality draft --outcomes make_three,block
  python -m sim2rim dataset  --out datasets/run1 --n 20 --duration 6 --quality preview
  python -m sim2rim bulk     --out datasets/hoops_10h --hours 10 --tasks detect,pose,track --env-mix arena=0.5,gym=0.3,outdoor=0.2
  python -m sim2rim simulate --out out/sim1 --duration 20          (engine only: 3D ground truth, no render)
  python -m sim2rim replay --out out/replays/layup --start horns_split --seed 1 --duration 6 --outcomes make_layup
  python -m sim2rim overlay  out/clip1 | verify | relabel | slice | inspect | list
"""
from __future__ import annotations

import sys

from .bridge import OUTCOMES, START_MODES
from .cli_options import CAMERAS, build_parser, bulk_spec, clip_config, explicit_dests, validate
from .export.bulk import ALL_FORMATS, TASKS, run_bulk
from .pipeline import ENVIRONMENTS, QUALITY, ClipConfig, generate_clip
from .sim.events import EVENT_LABELS, EventNotFound


def _backend_opts(args) -> dict:
    return dict(workers=args.workers, gpus=args.gpus)


def _list():
    for name, values in (
        ("outcomes    ", OUTCOMES), ("events      ", EVENT_LABELS), ("cameras     ", CAMERAS),
        ("environments", sorted(set(ENVIRONMENTS))), ("starts      ", START_MODES),
        ("tasks       ", [f"{t} -> {','.join(f) or 'video_only'}" for t, f in TASKS.items()]),
        ("formats     ", ALL_FORMATS),
        ("quality     ", [f"{k} {v['width']}x{v['height']} {v['samples']}spp" for k, v in QUALITY.items()]),
    ):
        print(f"{name}: {', '.join(values)}")
    return 0


def _overlay(args):
    from .export.viz import overlay_video
    print(overlay_video(args.clip_dir))
    return 0


def _verify(args):
    from .export.verify import verify_clip
    return 0 if verify_clip(args.clip_dir, redraw_frame=args.frame, redraw=not args.no_redraw).ok else 1


def _relabel(args):
    from .clip import relabel_clip
    relabel_clip(args.clip_dir, formats=args.formats.split(",") if args.formats else None,
                 overlay=False if args.no_overlay else None, blender_cmd=args.blender)
    return 0


def _slice(args):
    from .clip import slice_clip
    print(slice_clip(args.clip_dir, args.out, args.start_frame, args.end_frame))
    return 0


def _prebake_humans(args):
    from .assets import humans
    from .pipeline import _mpfb_cmd
    blender = None if args.no_mpfb else _mpfb_cmd(ClipConfig(blender_cmd=args.blender, mpfb=True, render=True))
    if not args.no_mpfb and blender is None:
        print("sim2rim: MPFB baking unavailable, prebaking NumPy variants (see tools/mpfb/setup.sh)")
    out = {"out_dir": args.out} if args.out else {}
    humans.prebake_all_variants(blender_cmd=blender, include_female=not args.male_only, **out)
    return 0


def _generate(args):
    if args.cmd == "simulate":
        config, phase = clip_config(args, render=False, mpfb=False), "all"
    else:
        config, phase = clip_config(args), args.phase
    try:
        from .backends.local import _gpu_env, parse_gpus
        devices = parse_gpus(args.gpus) if config.render else []
        routing = {"env": _gpu_env(devices[0])} if devices else {}
        generate_clip(config, args.out, phase=phase, **routing)
    except (EventNotFound, FileNotFoundError, ValueError) as exc:
        print(f"[sim2rim] {exc}", file=sys.stderr)
        return 1
    return 0


def _dataset(args):
    from .export.dataset import generate_dataset
    clips = generate_dataset(args.out, args.n, seed0=args.seed, base=clip_config(args), backend="local",
                             resume=args.resume, backend_opts=_backend_opts(args))
    return 0 if len(clips) == args.n else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, commands = build_parser(__doc__)
    args = parser.parse_args(argv)
    if args.cmd in ("generate", "simulate", "dataset", "bulk", "replay"):
        validate(parser, args)

    if args.cmd == "replay":
        from .cli_replay import run
        return run(parser, commands["replay"], args, argv)
    if args.cmd == "inspect":
        from .engine.__main__ import main as inspect
        return inspect(argv)
    if args.cmd == "list":
        return _list()
    if args.cmd in ("overlay", "slice"):
        try:
            return {"overlay": _overlay, "slice": _slice}[args.cmd](args)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
    if args.cmd == "bulk":
        try:
            spec = bulk_spec(args, explicit_dests(commands["bulk"], argv))
            result = run_bulk(spec, backend="local", backend_opts=_backend_opts(args),
                              dry_run=args.dry_run, shards_only=args.shards_only)
        except ValueError as exc:
            parser.error(str(exc))
        return 0 if result.get("failed", 0) == 0 else 1
    return {"verify": _verify, "relabel": _relabel, "prebake-humans": _prebake_humans,
            "generate": _generate, "simulate": _generate, "dataset": _dataset}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
