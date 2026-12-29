"""Convert validated labels to common single-view dataset formats."""

import csv
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ..engine.timeline import HZ, J
from .world import validate

FORMATS = (
    "coco",
    "yolo",
    "pose",
    "mot",
    "tracknet",
    "court",
    "events",
    "actions",
    "play_by_play",
    "masks",
    "crops",
)
_POSE = (
    "nose",
    "l_eye",
    "r_eye",
    "l_ear",
    "r_ear",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
)
_BONES = [
    (16, 14),
    (14, 12),
    (17, 15),
    (15, 13),
    (12, 13),
    (6, 12),
    (7, 13),
    (6, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (9, 11),
    (2, 3),
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 7),
]


def _text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _json(path, value):
    return _text(path, json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def _objects(frame):
    for player in frame["players"]:
        if player["bbox"][2]:
            yield 0, player["id"] + 1, player
    if frame["ball"]["bbox"][2]:
        yield 1, len(frame["players"]) + 1, frame["ball"]


def _pose(record):
    for joint in _POSE:
        x, y, v = record["keypoints"][J[joint]]
        yield (x, y, v) if v else (0.0, 0.0, 0)


def _coco(master, root):
    categories = [
        {
            "id": 1,
            "name": "person",
            "keypoints": [k.replace("l_", "left_").replace("r_", "right_") for k in _POSE],
            "skeleton": _BONES,
        },
        {"id": 2, "name": "basketball"},
    ]
    images, annotations = [], []
    for n, frame in enumerate(master["frames"], 1):
        images.append(
            {
                "id": n,
                "file_name": f"images/{n:06d}.png",
                "width": master["width"],
                "height": master["height"],
            }
        )
        for cls, track, obj in _objects(frame):
            _, _, w, h = obj["bbox"]
            row = {
                "id": len(annotations) + 1,
                "image_id": n,
                "category_id": cls + 1,
                "track_id": track,
                "bbox": obj["bbox"],
                "area": w * h,
                "iscrowd": 0,
            }
            if "mask" in obj:
                row.update(segmentation=obj["mask"], area=sum(obj["mask"]["counts"][1::2]))
            if cls == 0:
                points = list(_pose(obj))
                row.update(
                    keypoints=[v for pt in points for v in pt],
                    num_keypoints=sum(v > 0 for x, y, v in points),
                )
            annotations.append(row)
    yield _json(
        root / "coco.json", {"categories": categories, "images": images, "annotations": annotations}
    )
    people = [row for row in annotations if row["category_id"] == 1]
    yield _json(
        root / "person_keypoints.json",
        {"categories": categories[:1], "images": images, "annotations": people},
    )


def _yolo(master, root, pose):
    width, height = master["width"], master["height"]
    if pose:
        root = root / "pose"
    label_dir = root / "labels"
    config = "train: images\nval: images\nnames:\n  0: person\n"
    if pose:
        config += (
            "kpt_shape: [17, 3]\n"
            "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\n"
        )
    else:
        config += "  1: basketball\n"
    yield _text(root / "data.yaml", config)
    names = ["person"] if pose else ["person", "basketball"]
    yield _text(label_dir / "classes.txt", "\n".join(names) + "\n")
    for n, frame in enumerate(master["frames"], 1):
        rows = []
        for cls, _, obj in _objects(frame):
            if pose and cls:
                continue
            x, y, w, h = obj["bbox"]
            values = [cls, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
            if pose:
                for u, v, visible in _pose(obj):
                    values.extend([u / width, v / height, visible])
            rows.append(" ".join(str(v) for v in values) + "\n")
        yield _text(label_dir / f"{n:06d}.txt", "".join(rows))


def _mot(master, root):
    rows = []
    for n, frame in enumerate(master["frames"], 1):
        for cls, track, obj in _objects(frame):
            if cls == 0:
                x, y, w, h = obj["bbox"]
                # MOTChallenge uses one-based pixels and pedestrian class 1.
                rows.append(f"{n},{track},{x + 1},{y + 1},{w},{h},1,1,1\n")
    yield _text(root / "gt" / "gt.txt", "".join(rows))
    yield _text(
        root / "seqinfo.ini",
        "[Sequence]\n"
        f"name={master['view']}\nimDir=images\nframeRate={master['fps']}\n"
        f"seqLength={len(master['frames'])}\nimWidth={master['width']}\n"
        f"imHeight={master['height']}\nimExt=.png\n",
    )


def _tracknet(master, root):
    path = root / "tracknet.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        rows = csv.writer(output)
        rows.writerow(["Frame", "Visibility", "X", "Y"])
        for n, frame in enumerate(master["frames"]):
            x, y, visible = frame["ball"]["keypoints"][0]
            rows.writerow([n, 1, int(x), int(y)] if visible == 2 else [n, 0, 0, 0])
    yield path


def _actions(master):
    """Intervals are half-open. Split supported actions at cuts and state changes."""
    cuts = {math.ceil(t * master["fps"] / HZ) for t in master["meta"].get("cuts", [])}
    active = {}
    for n in range(len(master["frames"]) + 1):
        now = set()
        if n < len(master["frames"]):
            frame = master["frames"][n]
            for player in frame["players"]:
                actor = player["id"]
                if frame["ball"]["owner"] == actor:
                    now.add((actor, "possession"))
                for key, name in (("feet", "plant"), ("hands", "contact")):
                    for side, flag in zip(("left", "right"), player[key]):
                        if flag:
                            now.add((actor, f"{side}_{name}"))
        for pair in sorted(active):
            if pair not in now or n in cuts:
                yield {"actor": pair[0], "action": pair[1], "start": active.pop(pair), "stop": n}
        for pair in now:
            active.setdefault(pair, n)


def _play_by_play(master):
    for event in master["events"]:
        actor = event["actor"]
        role = "Game" if actor < 0 else f"{master['actors'][actor]['role'].title()} {actor}"
        event_name = event["type"].replace("_", " ")
        target = f" to {event['target']}" if "target" in event else ""
        points = f" ({event['points']} points)" if "points" in event else ""
        yield f"{event['tick'] / HZ:08.3f}  {role}  {event_name}{target}{points}\n"


def export(master, destination, formats=("coco",), *, video=None):
    """Write one view to a fresh output directory. Return paths to generated files."""
    validate(master)
    root = Path(destination)
    formats = (formats,) if isinstance(formats, str) else tuple(formats)
    if not formats or set(formats).difference(FORMATS) or len(set(formats)) != len(formats):
        raise ValueError(f"Expected distinct formats from {FORMATS}")
    if "masks" in formats and not master["masks"]:
        raise ValueError("Generate the master with masks=True first")
    if "crops" in formats and video is None:
        raise ValueError("Crops require matching video")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        temp = Path(directory)
        paths = _write(master, temp, formats, video)
        outputs = list(temp.iterdir())
        for path in outputs:
            if (root / path.name).exists() or (root / path.name).is_symlink():
                raise FileExistsError(f"Output already exists: {root / path.name}")
        for path in outputs:
            path.rename(root / path.name)
        return [root / path.relative_to(temp) for path in paths]


def _write(master, root, formats, video):
    paths = []
    if video is not None:
        from .images import extract

        paths.extend(extract(master, root, video, "crops" in formats))
    for fmt in formats:
        if fmt == "coco":
            paths.extend(_coco(master, root))
        elif fmt in ("yolo", "pose"):
            paths.extend(_yolo(master, root, fmt == "pose"))
        elif fmt == "mot":
            paths.extend(_mot(master, root))
        elif fmt == "tracknet":
            paths.extend(_tracknet(master, root))
        elif fmt == "court":
            paths.append(
                _json(
                    root / "court.json",
                    {
                        "xyz": master["court"],
                        "frames": [
                            {"frame": f["frame"], "camera": f["camera"], "points": f["court"]}
                            for f in master["frames"]
                        ],
                    },
                )
            )
        elif fmt == "events":
            paths.append(_json(root / "events.json", master["events"]))
        elif fmt == "actions":
            paths.append(_json(root / "actions.json", list(_actions(master))))
        elif fmt == "play_by_play":
            paths.append(_text(root / "play_by_play.txt", "".join(_play_by_play(master))))
        elif fmt == "masks":
            paths.append(
                _json(
                    root / "masks.json",
                    [
                        {
                            "frame": f["frame"],
                            "players": {str(p["id"]): p["mask"] for p in f["players"]},
                            "ball": f["ball"]["mask"],
                        }
                        for f in master["frames"]
                    ],
                )
            )
    if video is not None:
        for n in range(len(master["frames"])):
            source = root / "images" / f"{n + 1:06d}.png"
            aliases = []
            if "pose" in formats:
                aliases.append(root / "pose" / "images" / source.name)
            if "tracknet" in formats:
                aliases.append(root / "tracknet" / f"{n}.png")
            for path in aliases:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, path)
                except OSError:
                    shutil.copyfile(source, path)
                paths.append(path)
    return paths
