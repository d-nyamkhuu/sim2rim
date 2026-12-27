"""Inspect native recordings. Needs only NumPy, so it runs without the production extra."""

import argparse
import json
from pathlib import Path

from .timeline import FORMAT, HZ, Replay


def _inspect(args: argparse.Namespace) -> None:
    replay = Replay.load(args.file)
    print(json.dumps({
        "format": FORMAT,
        "hz": HZ,
        "ticks": len(replay),
        "seconds": len(replay) / HZ,
        "actors": replay.actors,
        "events": replay.events,
        "meta": replay.meta,
    }, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sim2rim")
    commands = parser.add_subparsers(required=True)
    inspect = commands.add_parser("inspect", help="Validate a replay and print its JSON summary")
    inspect.add_argument("file", type=Path)
    inspect.set_defaults(run=_inspect)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
