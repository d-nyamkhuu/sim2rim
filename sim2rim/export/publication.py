"""Replace generated dataset indexes only after all shards have been written."""
from __future__ import annotations

import shutil
import stat
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..clip import _publication_lock


@contextmanager
def staged_dataset(target: Path):
    """Use a sibling directory so relative image and MOT links survive publication."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # mkdir respects the process umask. TemporaryDirectory would publish a
    # private 0700 directory, unreadable to a separate training account.
    stage = target.with_name(f".sim2rim-shards-{uuid.uuid4().hex}")
    stage.mkdir()
    try:
        yield stage
        with _publication_lock(target.parent):
            if not target.exists():
                stage.rename(target)
                return
            if target.is_symlink() or not target.is_dir():
                raise NotADirectoryError(target)
            stage.chmod(stat.S_IMODE(target.stat().st_mode))
            with tempfile.TemporaryDirectory(prefix=".sim2rim-old-", dir=target.parent) as backup:
                old = Path(backup) / target.name
                target.rename(old)
                preserved = []
                try:
                    for item in old.iterdir():
                        if target.name == "hf":
                            generated = item.name in {"README.md", "data", "annotations", "masks", "videos"}
                        else:
                            generated = (item / "clips.jsonl").is_file() or item.name in {
                                "yolo_detect.yaml", "yolo_pose.yaml", "yolo_court.yaml"}
                        if not generated:
                            item.rename(stage / item.name)
                            preserved.append(item.name)
                    stage.rename(target)
                except BaseException:
                    for name in preserved:
                        (stage / name).rename(old / name)
                    old.rename(target)
                    raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)
