"""The `replay` command: record or reopen a possession and publish its viewer without half-written output."""
from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .cli_options import explicit_dests, replay_options


def _same_input(path, dest):
    return path and dest.exists() and Path(path).samefile(dest)


def _checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(stage, out, obsolete):
    """Roll back the recording and its companions together on any publication error."""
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


def _stage_recording(recording, baseline, compare, stage, out, marker):
    """Save the recording and its baseline. Return published files that this run makes obsolete."""
    recording.save(stage / "replay.npz")
    target, obsolete = out / "baseline.npz", []
    if baseline and not _same_input(compare, target):
        baseline.save(stage / target.name)
        (stage / marker.name).write_text(_checksum(stage / target.name))
    elif marker.is_file() and not marker.is_symlink():
        # Only remove a baseline generated here and still unchanged.
        if not baseline and target.is_file() and not target.is_symlink() and marker.read_text() == _checksum(target):
            obsolete.append(target)
        obsolete.append(marker)
    return obsolete


def run(parser, replay_parser, args, argv):
    from .sim.replay import Replay, record
    from .viewer import write_viewer

    out = Path(args.out)
    marker = out / ".sim2rim-baseline.sha256"
    display_options = {"out", "load", "compare", "pose_audit", "baseline_pose_audit"}
    if args.load and explicit_dests(replay_parser, argv) - display_options:
        parser.error("--load takes a saved replay and cannot change simulation options")
    try:
        if any(_same_input(path, out / "index.html") for path in (args.load, args.compare)):
            parser.error("Viewer output would overwrite an input file")
        if not args.load and any(_same_input(args.compare, path) for path in (out / "replay.npz", marker)):
            parser.error("Recording would overwrite --compare. Choose a different output directory")
        recording = Replay.load(args.load) if args.load else record(**replay_options(args), keep_baseline=not args.compare)
        baseline = Replay.load(args.compare) if args.compare else recording.baseline
        if args.baseline_pose_audit and not baseline:
            parser.error("--baseline-pose-audit requires a comparison replay")
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            write_viewer(recording, stage / "index.html", baseline=baseline, pose_audit=args.pose_audit,
                         baseline_pose_audit=args.baseline_pose_audit)
            obsolete = [] if args.load else _stage_recording(recording, baseline, args.compare, stage, out, marker)
            _publish(stage, out, obsolete)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(recording.frames)} ticks at {recording.clock['tick_hz']} Hz. Open {(out / 'index.html').resolve()}")
    return 0
