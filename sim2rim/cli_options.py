"""Command line flags, and how each one maps onto a clip or bulk setting.

Defaults come from `ClipConfig`. To expose a clip setting, add one row to `CLIP_FLAGS`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import MISSING, dataclass, field, fields, replace
from collections.abc import Callable

from .bridge import DEFENSE_SCHEMES, START_MODES
from .camera import CAMERA_TYPES
from .export.bulk import ALL_FORMATS, TASKS, BulkSpec, parse_mix, parse_splits, parse_worker_slice
from .pipeline_config import ENVIRONMENTS, PHASES, QUALITY, ClipConfig
from .sim.events import event_selector

CAMERAS = CAMERA_TYPES + ["director"]
_DEFAULTS = {f.name: f.default for f in fields(ClipConfig) if f.default is not MISSING}


def _names(text):
    return [part.strip() for part in text.split(",") if part.strip()]


@dataclass(frozen=True)
class Flag:
    """One option. A valued flag fills `setting`. A switch applies the constants in `sets`."""

    name: str
    setting: str | None = None
    convert: Callable | None = None  # applied after argparse, where a bad value should fail later than parsing
    sets: dict | None = None
    replay: bool = False  # also accepted by the `replay` command
    argument: dict = field(default_factory=dict)

    @property
    def dest(self):
        return self.name[2:].replace("-", "_")

    def add_to(self, parser):
        kwargs = dict(self.argument)
        if self.sets is not None:
            kwargs["action"] = "store_true"
        elif self.setting in _DEFAULTS:
            kwargs.setdefault("default", _DEFAULTS[self.setting])
        parser.add_argument(self.name, **kwargs)

    def changes(self, args):
        """Settings this flag selects, or none when it was left unset."""
        value = getattr(args, self.dest, None)
        if self.sets is not None:
            return self.sets if value else {}
        if value is None or self.setting is None:
            return {}
        return {self.setting: self.convert(value) if self.convert else value}


def valued(name, setting, *, convert=None, replay=False, **argument):
    return Flag(name, setting, convert, replay=replay, argument=argument)


def switch(name, sets, *, replay=False, **argument):
    return Flag(name, sets=sets, replay=replay, argument=argument)


# Order fixes the help text. Where two switches set the same field, the later row wins.
CLIP_FLAGS = [
    valued("--motion-catalog", "motion_catalog", replay=True, metavar="PATH", help="match poses using the synthetic v3 catalog at 120 Hz"),
    switch("--solve-contacts", {"solve_contacts": True}, replay=True, help="refine body, ball and foot contacts at 120 Hz"),
    switch("--autonomous", {"autonomous": True}, replay=True,
           help="enable autonomous decisions at 120 Hz unless a plan or event is requested"),
    valued("--cache-dir", "cache_dir", replay=True, metavar="PATH",
           help="reuse 120 Hz simulation, matching and contact stages across clips"),
    valued("--seed", "seed", replay=True, type=int),
    valued("--duration", "duration", replay=True, type=float),
    valued("--fps", "fps", type=float),
    valued("--court", "court", replay=True, choices=["nba", "wnba", "ncaa", "fiba"]),
    Flag("--fixed-clock", sets={"fixed_clock": True},
         argument=dict(default=True, help="use the native 120 Hz clock (always enabled)")),
    valued("--start", "start", replay=True, choices=START_MODES),
    valued("--outcomes", "outcomes", convert=lambda s: s.split(",") if s else None, replay=True,
           help="comma list of forced possession outcomes (see `list`)"),
    valued("--weights", "outcome_weights", convert=lambda s: json.loads(s) if s else None, replay=True,
           help='JSON dict of outcome weights, e.g. \'{"block": 0.3}\''),
    valued("--defense", "defense", replay=True, choices=DEFENSE_SCHEMES),
    valued("--camera", "camera", choices=CAMERAS),
    valued("--cameras", "cameras", type=lambda s: [v.strip() for v in s.split(",")], help="comma-separated synchronized camera views"),
    valued("--env", "environment", choices=sorted(set(ENVIRONMENTS))),
    valued("--require-event", "required_event", replay=True, help="accept only a clip containing this observed event or outcome"),
    valued("--max-event-attempts", "max_event_attempts", replay=True, type=int, help="maximum simulation candidates per clip"),
    valued("--renderer", "renderer", choices=["cycles", "eevee"], help="RGB render engine"),
    valued("--quality", "quality", choices=list(QUALITY)),
    valued("--width", "width", type=int),
    valued("--height", "height", type=int),
    valued("--samples", "samples", type=int),
    valued("--motion-blur", "motion_blur", convert=bool, type=int, choices=[0, 1]),
    switch("--lens-distortion", {"lens_distortion": True}),
    switch("--save-blend", {"save_blend": True}),
    switch("--no-overlay", {"overlay": False}),
    switch("--prune-intermediates", {"prune_intermediates": True}, help="delete frames_id, assets, and logs after export"),
    switch("--drop-frames", {"keep_frames": False}, help="delete frames/rgb_*.jpg after video.mp4 and labels are written"),
    valued("--blender", "blender_cmd", help="blender command (default: $SIM2RIM_BLENDER or `blender` on PATH)"),
    valued("--formats", "formats", convert=lambda s: _names(s) if s else list(ALL_FORMATS), default=None,
           help=f"comma list of export formats ({','.join(ALL_FORMATS)})"),
    valued("--pace", "pace", type=float, help="event density (1.0 ≈ real pace)"),
    valued("--scenario-share", "scenario_share", type=float, help="share of random-start clips routed to game-phase scenarios (0..1)"),
    switch("--no-id-pass", {"id_pass": False}, help="skip Workbench ID pass and pixel masks (keeps ray-cast pose/boxes/tracks/events)"),
    Flag("--gpus", argument=dict(default=None, help="local GPU IDs (`auto` or comma list like `0,1,2,3`). Single clips use the first ID")),
    Flag("--workers", argument=dict(type=int, default=None, help="local parallel worker processes (default: GPU count or 1)")),
    switch("--no-mpfb", {"mpfb": False}, help="build bodies without the MPFB extension"),
]


def _video_only(help):
    return switch("--video-only", {"video_only": True}, help=help)


def _phase():
    return Flag("--phase", argument=dict(choices=list(PHASES), default="all",
                                         help="decoupled execution phase (prepare, cpu-build, render, finish, or all)"))


# Clip settings that only `bulk` can change.
BULK_CLIP_FLAGS = [
    switch("--keep-intermediates", {"prune_intermediates": False},
           help="keep frames_id, assets, scene.blend, and logs (pruned by default in bulk)"),
    switch("--overlay", {"overlay": True}, help="render overlay.mp4 per clip (disabled by default in bulk)"),
    switch("--no-render", {"render": False, "mpfb": False}, help="simulate + export 3D ground truth only (no Blender)"),
    _video_only("skip label rendering, export, and overlay"),
]


# `setting` names a `BulkSpec` field here. A recipe keeps its own value unless the flag is typed.
def _mix(name, setting, **argument):
    return Flag(name, setting, parse_mix, argument=argument)


BULK_FLAGS = [
    Flag("--spec", argument=dict(help="path to a JSON BulkSpec recipe (overridden by explicit CLI flags)")),
    Flag("--hours", "hours", argument=dict(type=float, help="target total video hours across all views (e.g. 10.0)")),
    Flag("--n", "n_clips", argument=dict(type=int, help="explicit total number of clips")),
    Flag("--splits", "splits", parse_splits,
         argument=dict(help="explicit split seed ranges, e.g. train=0:3600,val=100000:450,test=200000:450")),
    _mix("--split-ratios", "split_ratios", default=None, help="split ratios when using --hours/--n (default train=0.8,val=0.1,test=0.1)"),
    Flag("--split-seed-stride", "split_seed_stride", argument=dict(type=int, default=1_000_000, help="seed offset between splits")),
    _mix("--env-mix", "env_mix", help="stratified venue mix, e.g. arena=0.5,gym=0.3,outdoor=0.2"),
    _mix("--camera-mix", "camera_mix", help="stratified camera mix, e.g. broadcast_main=0.45,broadcast_left=0.15,broadcast_right=0.15"),
    _mix("--event-mix", "event_mix", help="guaranteed rare-event shares (sum <= 1), e.g. block=0.08,tov_charge=0.05,dunk=0.10"),
    _mix("--court-mix", "court_mix", help="stratified court mix, e.g. nba=0.6,fiba=0.25,ncaa=0.15"),
    _mix("--defense-mix", "defense_mix", help="stratified defense mix, e.g. man=0.7,zone=0.2,press=0.1"),
    Flag("--tasks", "tasks", _names, argument=dict(help=f"comma-separated ML tasks ({','.join(TASKS)})")),
    Flag("--shard-size", "shard_size", argument=dict(type=int, default=100, help="clips per COCO/YOLO/HF shard")),
    Flag("--hf-export", sets={"hf_export": True}, argument=dict(help="export Hugging Face Hub Hybrid dataset under <out>/hf/")),
    replace(_phase(), setting="phase"),
    Flag("--worker-slice", "worker_slice", parse_worker_slice,
         argument=dict(default=None, help="multi-machine slice `k/N` (e.g. 0/4) processing manifest rows i %% N == k")),
    switch("--no-merge", {"merge": False}, help="skip sharded dataset export after rendering"),
    switch("--no-resume", {"resume": False}, help="re-run clips even if phase completion marker already exists"),
    Flag("--retries", "retries", argument=dict(type=int, default=2, help="retries per failed clip")),
    switch("--dry-run", {}, help="write manifest.jsonl and print plan without rendering"),
    switch("--shards-only", {}, help="export shards / HF dataset from already-completed clips without rendering"),
]
# These clip flags also steer the plan itself.
_PLAN_FLAGS = [Flag("--seed", "seed0"), Flag("--formats", "formats", _names)]


def _changes(flags, args, only=None):
    found = {}
    for flag in flags:
        if only is None or flag.dest in only:
            found.update(flag.changes(args))
    return found


def clip_config(args, base=None, **overrides) -> ClipConfig:
    """Apply every clip flag to `base`, then any settings fixed by the command."""
    changes = _changes([*CLIP_FLAGS, *BULK_CLIP_FLAGS], args)
    changes.setdefault("formats", list(ALL_FORMATS))
    return replace(base or ClipConfig(), **{**changes, **overrides})


def replay_options(args) -> dict:
    """Arguments for `sim.replay.record`, which always samples at the native tick rate."""
    config = clip_config(args, court=args.court or "nba", defense=args.defense or "man")
    options = config.simulation_kwargs()
    del options["fps"]
    return options


def bulk_spec(args, explicit) -> BulkSpec:
    """Build a plan from flags, or change only the typed settings of a saved recipe."""
    if not args.spec:
        spec = BulkSpec(out_dir=args.out)
        spec = replace(spec, base=clip_config(args, spec.base), **_changes([*BULK_FLAGS, *_PLAN_FLAGS], args))
        spec.validate()
        return spec

    spec = BulkSpec.from_json(args.spec, out_dir=args.out)
    plan = _changes([*BULK_FLAGS, *_PLAN_FLAGS], args, explicit)
    clip = _changes([*CLIP_FLAGS, *BULK_CLIP_FLAGS], args, explicit - {"seed", "formats"})
    # Explicit single choices also supersede mutually exclusive
    # recipe options that would otherwise mask them in plan_bulk.
    if "video_only" not in explicit and (args.formats or any(task != "video" for task in _names(args.tasks or ""))):
        clip["video_only"] = False
    if "cameras" in explicit:
        clip["camera"] = None
        plan.setdefault("camera_mix", None)
    elif "camera_mix" in explicit:
        clip.update(cameras=None, camera=None)
    elif "camera" in explicit:
        clip["cameras"] = None
        plan["camera_mix"] = None
    for option, mix in (("env", "env_mix"), ("court", "court_mix"), ("defense", "defense_mix"), ("require_event", "event_mix")):
        if option in explicit:
            plan.setdefault(mix, None)
    if {"n", "hours", "splits"} & explicit:
        plan = {"splits": None, "n_clips": None, "hours": None, **plan}
    spec = replace(spec, base=replace(spec.base, **clip), **plan)
    spec.validate()
    return spec


def explicit_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Dests of the options literally present on the command line (so recipe values are only overridden on request)."""
    present = {tok.split("=", 1)[0] for tok in argv if tok.startswith("--")}
    return {act.dest for act in parser._actions if any(o in present for o in act.option_strings)}


def validate(parser, args):
    """Reject bad clip flags as usage errors before any work starts."""
    if args.weights:
        try:
            if not isinstance(json.loads(args.weights), dict):
                raise ValueError("not a JSON object")
        except ValueError as exc:
            parser.error(f"--weights must be a JSON object of outcome weights: {exc}")
    if (views := getattr(args, "cameras", None)) and (len(set(views)) != len(views) or any(v not in CAMERAS for v in views)):
        parser.error("--cameras requires distinct supported camera names")
    if getattr(args, "formats", None):
        unknown = [name for name in _names(args.formats) if name not in ALL_FORMATS]
        if unknown:
            parser.error(f"Unsupported export formats: {unknown}")
    if args.max_event_attempts < 1:
        parser.error("--max-event-attempts must be positive")
    if args.require_event is not None:
        try:
            event_selector(args.require_event)
        except ValueError as exc:
            parser.error(str(exc))


def build_parser(description):
    """Return the parser and its subparsers by command name."""
    parser = argparse.ArgumentParser(prog="sim2rim", description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    commands = {}
    # allow_abbrev=False: `bulk --spec` and `replay --load` detect typed flags by their exact spelling.
    replay = commands["replay"] = sub.add_parser(
        "replay", help="record or reopen a 120 Hz possession in an offline 3D viewer", allow_abbrev=False)
    replay.add_argument("--out", required=True, help="output directory for index.html and new recordings")
    replay.add_argument("--load", help="reopen an existing replay.npz without simulating")
    replay.add_argument("--compare", metavar="PATH", help="compare against a saved baseline replay.npz")
    replay.add_argument("--pose-audit", metavar="DIR", help="pose audit results for the main replay")
    replay.add_argument("--baseline-pose-audit", metavar="DIR", help="pose audit results for the baseline")
    for flag in CLIP_FLAGS:
        if flag.replay:
            flag.add_to(replay)

    resume = Flag("--resume", argument=dict(action="store_true", help="skip clips that already have _DONE.json"))
    for name, text, extra in (
        ("generate", "render one clip + labels", [_video_only("skip label rendering, export and overlay"), _phase()]),
        ("dataset", "render N randomized clips and merge labels", [
            _video_only("write videos and dataset index, skip label passes"),
            Flag("--n", argument=dict(type=int, default=10)), resume]),
        ("bulk", "plan & run stratified multi-hour batch generation with resume and sharded exports", [*BULK_FLAGS, *BULK_CLIP_FLAGS]),
        ("simulate", "engine only (3D ground truth + events, no rendering)", []),
    ):
        command = commands[name] = sub.add_parser(name, help=text, allow_abbrev=False)
        command.add_argument("--out", required=True)
        for flag in (*extra, *CLIP_FLAGS):
            flag.add_to(command)

    clip = ("clip_dir", {})
    for name, text, arguments in (
        ("overlay", "(re)draw the label overlay video for a clip", [clip]),
        ("verify", "verify exported labels (COCO/YOLO/MOT/TrackNet/Events) and redraw QA frame",
         [clip, ("--frame", dict(type=int, default=None)), ("--no-redraw", dict(action="store_true"))]),
        ("relabel", "re-run Blender labels pass, exporters, and overlay for an existing clip",
         [clip, ("--formats", dict(default=None)), ("--no-overlay", dict(action="store_true")), ("--blender", dict(default=None))]),
        ("slice", "slice a prepared clip's gt.npz and scene.json to an inclusive frame window",
         [clip, ("--start-frame", dict(type=int, required=True)), ("--end-frame", dict(type=int, required=True)),
          ("--out", dict(required=True))]),
        ("prebake-humans", "pre-bake all quantized MakeHuman body variants into assets/humans/ on CPU",
         [("--blender", dict(default=None, help="blender command (default: $SIM2RIM_BLENDER or `blender` on PATH)")),
          ("--no-mpfb", dict(action="store_true", help="bake pure-NumPy bodies without MPFB extension")),
          ("--male-only", dict(action="store_true", help="skip female (WNBA) variants")),
          ("--out", dict(default=None, help="output directory (default: assets/humans/)"))]),
        ("inspect", "validate a native engine recording and print its JSON summary", [("file", {})]),
        ("list", "list outcomes, cameras, environments, starts, tasks, and formats", []),
    ):
        command = commands[name] = sub.add_parser(name, help=text)
        for flag, kwargs in arguments:
            command.add_argument(flag, **kwargs)
    return parser, commands
