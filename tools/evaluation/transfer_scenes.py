"""Sample the two fixed player-transfer training sets described in docs/transfer-scenes.md."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tools.evaluation.transfer import synthetic_frames


# Clip name, original frame count. The archived runs have different frame rates.
SETS = {
    "varied": {"rim_01": 72, "rim_03": 41, "rim_06": 42, "rim_15": 130,
               **{f"rim_{s}": 10 for s in range(71, 75)}},
    "broadcast": {f"arena_{s}": 10 for s in range(81, 89)},
}


def sample(src: Path, dst: Path, count: int, size: tuple[int, int]) -> list[int]:
    scene = json.loads((src / "scene.json").read_text())
    rows = (src / "labels/master.jsonl").read_text().splitlines()
    if len(rows) != count or scene["n_frames"] != count or scene["seed"] != int(src.name.split("_")[1]):
        raise ValueError(f"Wrong seed or frame count in {src}")
    if (scene["width"], scene["height"]) != size:
        raise ValueError(f"Unexpected resolution in {src}")

    indices = [round((count - 1) * j / 9) for j in range(10)]
    (dst / "labels").mkdir(parents=True)
    (dst / "frames").mkdir()
    scene.update(source_n_frames=count, n_frames=10)
    (dst / "scene.json").write_text(json.dumps(scene))
    with (dst / "labels/master.jsonl").open("w") as master:
        for j, i in enumerate(indices):
            row = json.loads(rows[i])
            image = f"frames/rgb_{i + 1:04d}.jpg"
            if row["frame"] != i or row["image"] != image:
                raise ValueError(f"Unexpected frame or image at {src}, row {i}")
            shutil.copyfile(src / image, dst / image)
            row.update(source_frame=i, frame=j)
            master.write(json.dumps(row) + "\n")
    # The archived clips were subsampled. Their original GPU time covers many more frames.
    if count == 10:
        for log in ("blender.log", "blender_rgb.log"):
            if (src / log).is_file():
                shutil.copyfile(src / log, dst / log)
    return indices


def prepare(arm: str, source: Path, out: Path) -> str:
    """Write a detection-only subset after all 80 images pass the training loader."""
    if out.exists():
        raise FileExistsError(out)
    size = (960, 540) if arm == "broadcast" else (640, 360)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / arm
        indices = {name: sample(source / name, tmp / name, count, size)
                   for name, count in SETS[arm].items()}
        ledger = []
        if sum(1 for _ in synthetic_frames(tmp, ledger)) != 80:
            raise ValueError("Expected 80 usable samples")
        lines = [f"{c['clip']} {c['rgb_sha256']} {c['labels_sha256']}\n" for c in ledger]
        digest = hashlib.sha256("".join(lines).encode()).hexdigest()
        manifest = dict(arm=arm, indices=indices, ledger=ledger, data_sha256=digest)
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.rename(out)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=SETS)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(prepare(args.arm, args.source, args.out))
