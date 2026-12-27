"""Leave one broadcast game out. Train a linear player detector from scratch in each data condition."""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
SIZE = (640, 360)
WINDOW = (32, 64)
HEIGHTS = (40, 50, 64, 80, 100, 126, 158, 200)
SIZE_BINS = ("<80", "80-149", "150-249", ">=250")
BUDGET_STEPS = 300
NEGATIVE_POOL_FACTOR = 8
SPEED_BINS = ("<1", "1-2", ">=2", "unknown")


@dataclass
class Frame:
    game: str
    index: int
    camera: str
    motion: str
    gray: np.ndarray
    boxes: np.ndarray
    speeds: list[float | None]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def game_groups(games):
    """Keep all excerpts, replays and alternate cameras of a game in one fold."""
    groups = {}
    for recording, spec in games.items():
        group = spec.get("game_id", recording)
        for name in (recording, group):
            if not isinstance(name, str) or not name.strip() or Path(name).name != name or name == "..":
                raise ValueError(f"Invalid game identifier {name!r}")
        groups.setdefault(group, []).append(recording)
    if len(groups) < 2:
        raise ValueError("Need at least two independent games")
    return groups


def read_labels(labels, sources):
    games = json.loads(sources.read_text())
    rows = {game: {} for game in games}
    if len(games) < 2 or len({s["sha256"] for s in games.values()}) != len(games):
        raise ValueError("Use at least two distinct game videos")
    game_groups(games)
    for name, game in games.items():
        if not np.isfinite(game["fps"]) or game["fps"] <= 0:
            raise ValueError(f"Invalid FPS for {name}")
    with labels.open() as f:
        for row in csv.DictReader(f):
            game, index = row["game"], int(row["frame"])
            boxes = np.array([b.split() for b in row["boxes_xyxy_640x360"].split("|") if b], float)
            if boxes.size and boxes.shape[1:] != (4,):
                raise ValueError(f"Expected four coordinates per box at {game}/{index}")
            boxes = boxes.reshape(-1, 4)
            if game not in rows or index < 0 or index in rows[game] or not row["camera"] or not row["motion"]:
                raise ValueError(f"Bad/duplicate frame {game}/{index}")
            if not (np.all(boxes[:, :2] >= 0) and np.all(boxes[:, 2:] <= SIZE) and np.all(boxes[:, 2:] > boxes[:, :2])):
                raise ValueError(f"Invalid xyxy box at {game}/{index}")
            rows[game][index] = (row["camera"], row["motion"], boxes)
    if any(not frames for frames in rows.values()):
        raise ValueError("Each game needs annotated frames")
    return games, rows


def apparent_speeds(image, following, boxes, fps):
    """Median optical flow of nine central points. For evaluation only, includes camera pan."""
    if following is None or not len(boxes):
        return [None] * len(boxes)
    xy = np.array([(x, y) for x in (0.35, 0.5, 0.65) for y in (0.3, 0.45, 0.6)])
    points = boxes[:, None, :2] + xy * (boxes[:, None, 2:] - boxes[:, None, :2])
    points = points.astype(np.float32).reshape(-1, 2)
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(image, following, points, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(following, image, forward, None)
    reliable = (ok & valid).ravel().astype(bool) & (np.linalg.norm(back - points, axis=1) < 1.5)
    distances = np.linalg.norm(forward - points, axis=1)
    speeds = []
    for d, mask, height in zip(distances.reshape(-1, 9), reliable.reshape(-1, 9), boxes[:, 3] - boxes[:, 1]):
        speeds.append(float(np.median(d[mask]) * fps / height) if mask.sum() >= 5 else None)
    return speeds


def _frame_spec(rows, games):
    """Bind a local cache to the recordings, frame indices, annotation order and FPS."""
    entries = [
        [game, games[game]["sha256"], games[game]["fps"], i, camera, motion, boxes.tolist()]
        for game in games for i, (camera, motion, boxes) in sorted(rows[game].items())
    ]
    return hashlib.sha256(json.dumps(entries, allow_nan=False).encode()).hexdigest()


def _cached_frames(folder, games, rows):
    meta = json.loads((folder / "frames.json").read_text())
    if meta["spec"] != _frame_spec(rows, games):
        raise ValueError("Frame cache does not match the source manifest and annotations")
    seen = set()
    for game in games:
        for index, (camera, motion, boxes) in sorted(rows[game].items()):
            key = f"{game}/{index:06d}"
            entry = meta["frames"][key]
            for suffix in (".png", ".gray.png"):
                if digest(folder / (key + suffix)) != entry[suffix]:
                    raise ValueError(f"Unexpected cached image for {key}{suffix}")
            gray = cv2.imread(str(folder / (key + ".gray.png")), cv2.IMREAD_UNCHANGED)
            if gray is None or gray.shape != SIZE[::-1] or gray.dtype != np.uint8:
                raise ValueError(f"Invalid grayscale frame at {key}")
            image_hash = hashlib.sha256(gray).digest()
            if image_hash in seen:
                raise ValueError(f"Repeated real image at {key}")
            seen.add(image_hash)
            if len(entry["speeds"]) != len(boxes):
                raise ValueError(f"Missing cached speeds at {key}")
            yield Frame(game, index, camera, motion, gray, boxes, entry["speeds"])


def real_frames(folder, games, rows, *, extract=None):
    """Decode verified videos in order, or read a trusted local extraction with per-image hashes."""
    if (folder / "frames.json").is_file() and extract is None:
        if any((folder / f"{game}.mp4").exists() for game in games):
            raise ValueError("Use separate directories for cached frames and original videos")
        yield from _cached_frames(folder, games, rows)
        return
    if extract is not None:
        extract.mkdir(mode=0o700, parents=True, exist_ok=False)
        entries = {}
    seen = set()
    for game, spec in games.items():
        path = folder / f"{game}.mp4"
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Unexpected video for {game}, check the source manifest")
        cap = cv2.VideoCapture(str(path))
        try:
            ok, image = cap.read()
            for index in range(max(rows[game]) + 1):
                if not ok:
                    raise ValueError(f"Missing {game} frame {index}")
                current = image
                ok, image = cap.read()
                if index not in rows[game]:
                    continue
                gray = cv2.resize(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA)
                following = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA) if ok else None
                key = hashlib.sha256(gray).digest()
                if key in seen:
                    raise ValueError(f"Repeated real image at {game}/{index}")
                seen.add(key)
                camera, motion, boxes = rows[game][index]
                speeds = apparent_speeds(gray, following, boxes, spec["fps"])
                if extract is not None:
                    key = f"{game}/{index:06d}"
                    (extract / game).mkdir(exist_ok=True)
                    entry = entries[key] = {"speeds": speeds}
                    color = cv2.resize(current, SIZE, interpolation=cv2.INTER_AREA)
                    for suffix, pixels in ((".png", color), (".gray.png", gray)):
                        path = extract / (key + suffix)
                        if not cv2.imwrite(str(path), pixels):
                            raise OSError(f"Failed to write {path}")
                        entry[suffix] = digest(path)
                yield Frame(game, index, camera, motion, gray, boxes, speeds)
        finally:
            cap.release()
    if extract is not None:
        meta = {"spec": _frame_spec(rows, games), "opencv": cv2.__version__, "frames": entries}
        (extract / "frames.json").write_text(json.dumps(meta, sort_keys=True, allow_nan=False) + "\n")


def render_cost(clip):
    """Recover RGB stage wall time only for single-GPU logs. Unknown is distinct from CPU."""
    for log in (clip / "blender_rgb.log", clip / "blender.log"):
        if not log.exists():
            continue
        text = log.read_text()
        device = re.findall(r"cycles device (?:OPTIX|CUDA) \['([^']+)'\]", text)
        seconds = re.findall(r"\s([\d.]+)s\] rgb done", text)
        if len(seconds) == len(device) == 1:
            return device[0], float(seconds[0])
        if len(seconds) == 1 and "cycles device CPU" in text and not device:
            return "cpu", 0.0
    return None, None


def synthetic_frames(root, ledger, *, color=False):
    """Yield grayscale or BGR training images from complete renders, excluding held-out splits."""
    if (root / "clips").is_dir():
        root = root / "clips"
    if any((root / part).is_dir() for part in ("train", "val", "test")):
        root = root / "train"
    for master in sorted(root.rglob("labels/master.jsonl")):
        # Root can be above several bulk jobs, inside a view, or a symlink to another split.
        if any(part.parent.name == "clips" and part.name in ("val", "test")
               for path in (master.absolute(), master.resolve()) for part in path.parents):
            continue
        clip = master.parents[1]
        scene = json.loads((clip / "scene.json").read_text())
        gpu, seconds = render_cost(clip)
        count = usable = 0
        images = hashlib.sha256()
        with master.open() as f:
            for line in f:
                row = json.loads(line)
                if row["frame"] != count:
                    raise ValueError(f"Nonconsecutive labels at {master} frame {count}")
                count += 1
                boxes = [
                    o.get("bbox_visible") or o["bbox"]
                    for o in row["objects"]
                    if o["category"] == "player" and o["in_view"] and o.get("visible_pixels") != 0
                ]
                data = (clip / row["image"]).read_bytes()
                images.update(data)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape[:2] != (scene["height"], scene["width"]):
                    raise ValueError(f"Invalid RGB frame in {clip} at {row['frame']}")
                scaled = np.asarray(boxes, float).reshape(-1, 4) * np.tile(np.array(SIZE) / image.shape[:2][::-1], 2)
                if not np.any(trainable(scaled)):
                    continue
                usable += 1
                yield cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), scaled
        if count != scene["n_frames"]:
            raise ValueError(f"Frame count mismatch for {clip}")
        ledger.append(
            {
                "clip": str(clip.relative_to(root)),
                "seed": scene["seed"],
                "camera": scene["camera"],
                "world_input_key": scene.get("world_input_key"),
                "start": scene.get("start"),
                "fps": scene["fps"],
                "frames": count,
                "usable_frames": usable,
                "usable_seconds": usable / scene["fps"],
                "gpu": gpu,
                "gpu_seconds": seconds,
                "labels_sha256": digest(master),
                "rgb_sha256": images.hexdigest(),
            }
        )
    if not ledger or not sum(row["usable_frames"] for row in ledger):
        raise ValueError(f"No usable labeled clips in {root}")


def trainable(boxes):
    wh = boxes[:, 2:] - boxes[:, :2]
    return (wh[:, 1] >= 32) & (wh[:, 0] >= 10)


def iou(a, b):
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])).prod(2)
    return intersection / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1) - intersection)


def hog(image):
    """Unsigned gradients, nine soft orientation bins per 8x8 cell, 16x16 L2-Hys blocks on a 4px grid."""
    image = image[: image.shape[0] // 4 * 4, : image.shape[1] // 4 * 4]
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    angle /= 20
    lower = angle.astype(int)
    fraction = angle - lower
    h, w = (d // 4 for d in image.shape)
    offset = (np.arange(h)[:, None] * w + np.arange(w)) * 9
    offsets = np.repeat(np.repeat(offset, 4, axis=0), 4, axis=1)
    hist = np.zeros((h, w, 9), np.float32)
    for bins, weight in ((lower, 1 - fraction), (lower + 1, fraction)):
        hist += np.bincount((offsets + bins % 9).ravel(), (magnitude * weight).ravel(), minlength=hist.size).reshape(hist.shape)
    cells = hist[:-1, :-1] + hist[:-1, 1:] + hist[1:, :-1] + hist[1:, 1:]
    blocks = np.concatenate([cells[:-2, :-2], cells[:-2, 2:], cells[2:, :-2], cells[2:, 2:]], axis=-1)
    for iteration in range(2):
        blocks /= np.sqrt((blocks * blocks).sum(axis=-1, keepdims=True) + 1e-6)
        if iteration == 0:
            np.minimum(blocks, 0.2, out=blocks)
    return blocks


def features(frames, repeats, seed):
    """Jitter positives, use four random background windows per positive and random horizontal flips."""
    rng = np.random.default_rng(seed)
    positives, negatives = [], []
    for image, boxes in frames:
        good = np.repeat(boxes[trainable(boxes)], repeats, axis=0)
        h = (good[:, 3] - good[:, 1]) * rng.uniform(0.92, 1.12, len(good))
        wh = np.stack((h / 2, h), axis=1)
        xy = (good[:, :2] + good[:, 2:]) / 2 - wh * rng.uniform(0.43, 0.57, wh.shape)
        n = max(repeats, len(good)) * 4
        height = rng.choice(HEIGHTS, 2 * n)
        neg_wh = np.stack((height / 2, height), axis=1)
        neg_xy = rng.random(neg_wh.shape) * (SIZE - neg_wh)
        negative = np.column_stack([neg_xy, neg_xy + neg_wh])
        background = negative[(iou(negative, boxes) < 0.2).all(axis=1)][:n]
        for windows, dest in ((np.column_stack([xy, xy + wh]), positives), (background, negatives)):
            for x, y, right, bottom in np.rint(windows).astype(int):
                patch = image[max(y, 0) : bottom, max(x, 0) : right]
                patch = cv2.resize(patch, WINDOW, interpolation=cv2.INTER_LINEAR)
                if rng.random() < 0.5:
                    patch = cv2.flip(patch, 1)
                dest.append(hog(patch)[::2, ::2].ravel())
    if not positives or not negatives:
        raise ValueError("Each training source requires usable player boxes and background windows")
    return np.stack(positives), np.stack(negatives)


def pyramid(image):
    """Produce the detector's full-frame descriptors, in scan order."""
    for height in HEIGHTS:
        scale = WINDOW[1] / height
        blocks = hog(cv2.resize(image, None, fx=scale, fy=scale))
        yield height, blocks, (blocks.shape[0] - 12, blocks.shape[1] - 4)


def scan_boxes(height, shape):
    """Match the detector's rounded integer top-left corners and widths, including odd widths."""
    y, x = np.indices(shape).reshape(2, -1)
    x, y = (x * height // 16), (y * height // 16)
    return np.column_stack([x, y, x + height // 2, y + height])


def pyramid_features(frames, repeats, seed):
    """Train on windows from the exact image pyramid used by detect, with full surrounding context."""
    rng = np.random.default_rng(seed)
    positives, negatives = [], []
    for image, boxes in frames:
        if rng.random() < 0.5:
            image = cv2.flip(image, 1)
            boxes = boxes.copy()
            boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
        levels = list(pyramid(image))
        candidates = np.vstack([scan_boxes(h, shape) for h, _, shape in levels])
        overlaps = iou(candidates, boxes)
        positive = np.zeros(len(candidates), dtype=bool)
        for column in overlaps[:, trainable(boxes)].T:
            good = np.flatnonzero(column >= 0.5)
            best = good[np.argsort(-column[good], kind="stable")[:repeats]]
            positive[best] = True
        background = np.flatnonzero((overlaps < 0.2).all(axis=1))
        count = max(repeats, int(positive.sum())) * 4 * NEGATIVE_POOL_FACTOR
        negative = np.zeros(len(candidates), dtype=bool)
        negative[rng.choice(background, min(count, len(background)), replace=False)] = True
        start = 0
        for _, blocks, shape in levels:
            stop = start + shape[0] * shape[1]
            for selected, dest in ((positive, positives), (negative, negatives)):
                idx = np.flatnonzero(selected[start:stop])
                if len(idx):
                    y, x = np.unravel_index(idx, shape)
                    patches = blocks[y[:, None, None] + 2 * np.arange(7)[:, None], x[:, None, None] + 2 * np.arange(3)]
                    dest.append(patches.reshape(len(idx), -1))
            start = stop
    if not positives or not negatives:
        raise ValueError("Each training source requires matchable player boxes and background windows")
    return np.vstack(positives), np.vstack(negatives)


def sample_windows(pool, positives, seed, *, negative_factor=1):
    """Draw distinct candidates without replacement. Mixed fits take half of each draw."""
    if positives <= 0 or positives % 2:
        raise ValueError("--budget-positives must be a positive even number")
    pos, neg = pool
    backgrounds = 4 * positives * negative_factor
    if len(pos) < positives or len(neg) < backgrounds:
        raise ValueError(f"Need {positives} player and {backgrounds} background windows, "
                         f"found {len(pos)} and {len(neg)}. Reduce --budget-positives.")
    rng = np.random.default_rng(seed)
    return pos[rng.permutation(len(pos))[:positives]], neg[rng.permutation(len(neg))[:backgrounds]]


def mine_backgrounds(domains, model):
    """Per domain, retain the hardest half of the first batch and refill from unused training windows."""
    updated = []
    for pos, pool in domains:
        n = 4 * len(pos)
        if len(pool) < n + n // 2:
            raise ValueError("Insufficient unused training negatives for mining")
        scores = pool @ model[:-1] + model[-1]
        keep = np.argsort(-scores[:n], kind="stable")[:n // 2]
        add = np.argsort(-scores[n:], kind="stable")[:n // 2] + n
        updated.append((pos, pool[np.concatenate([keep, add])]))
    return updated


def fit_mined(domains):
    """Two equal stages of full-batch fitting. Only the training fold is available for mining."""
    initial = [(p, pool[:4 * len(p)]) for p, pool in domains]
    model = fit(initial, steps=BUDGET_STEPS // 2)
    return fit(mine_backgrounds(domains, model), steps=BUDGET_STEPS // 2, initial=model)


def fit(domains, *, steps=None, initial=None):
    """Linear squared-hinge SVM, averaging equally by domain then per candidate."""
    samples, signs, weights = [], [], []
    for pos, neg in domains:
        samples.extend((pos, neg))
        signs.extend([1] * len(pos) + [-1] * len(neg))
        weights.extend([1 / (len(domains) * (len(pos) + len(neg)))] * (len(pos) + len(neg)))
    x, y, w = np.vstack(samples), np.asarray(signs), np.asarray(weights)

    def loss(theta):
        margin = np.einsum("ij,j->i", x, theta[:-1]) + theta[-1]
        error = np.maximum(0, 1 - y * margin)
        delta = -2 * w * y * error
        grad = np.append(np.einsum("ij,i->j", x, delta), delta.sum())
        grad[:-1] += 0.002 * theta[:-1]
        return np.sum(w * error**2) + 0.001 * np.sum(theta[:-1] ** 2), grad

    if steps is not None:
        # Accelerated gradient descent with one full gradient per update. Each HOG window
        # contains 21 blocks of norm <= 1. Including the intercept, the squared hinge
        # gradient has Lipschitz constant <= 2*(21+1) + .002, so 1/45 is a safe step.
        theta = point = np.zeros(x.shape[1] + 1) if initial is None else initial.astype(float)
        for step in range(steps):
            _, gradient = loss(point)
            updated = point - gradient / 45
            point = updated + step / (step + 3) * (updated - theta)
            theta = updated
        return theta.astype(np.float32)

    result = minimize(loss, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.astype(np.float32)


def detect(image, model, *, diagnostics=None):
    """Score the complete frame at a fixed pyramid of sizes, then apply score-ordered suppression."""
    kernels = model[:-1].reshape(7, 3, 36)
    boxes, scores = [], []
    n_scan = 0
    for height, blocks, (rows, cols) in pyramid(image):
        scale = 64 / height
        n_scan += rows * cols
        margins = np.full((rows, cols), model[-1], np.float32)
        for r, c in np.ndindex(7, 3):
            margins += blocks[2 * r : 2 * r + rows, 2 * c : 2 * c + cols] @ kernels[r, c]
        y, x = np.nonzero(margins > -1)
        boxes.extend([[int(a * 4 / scale), int(b * 4 / scale), height // 2, height] for a, b in zip(x, y)])
        scores.extend(margins[y, x])
    # OpenCV NMS requires nonnegative scores.
    keep = cv2.dnn.NMSBoxes(boxes, (np.asarray(scores) + 1).tolist(), 0, 0.35, top_k=1500)
    ranked = [(float(scores[i]), [x, y, x + w, y + h]) for i in keep for x, y, w, h in (boxes[i],)]
    if diagnostics is not None:
        diagnostics.update(scanned=n_scan, above_prefilter=len(scores), nms_input=min(len(scores), 1500), post_nms=ranked)
    return ranked[:100]


def match(boxes, detections):
    """Match in descending score order to the best as-yet unmatched ground truth at IoU >= 0.5."""
    ranked = sorted(detections, key=lambda p: -p[0])
    overlaps = iou(np.asarray([b for _, b in ranked]).reshape(-1, 4), boxes)
    hits = np.full(len(boxes), -np.inf)
    result = []
    for (score, _), row in zip(ranked, overlaps):
        row[np.isfinite(hits)] = 0
        matched = bool(row.max(initial=0) >= 0.5)
        if matched:
            hits[row.argmax()] = score
        result.append((score, matched))
    return hits, result


def scores(n, predictions):
    ranked = sorted(predictions, key=lambda p: -p[0])
    true = np.array([hit for _, hit in ranked], dtype=bool)
    selected = sum(score >= 0 for score, _ in ranked)
    tp = int(true[:selected].sum())
    precision = np.cumsum(true) / np.arange(1, len(true) + 1)
    ap = np.maximum.accumulate(precision[::-1])[::-1][true].sum() / n if n else None
    return {
        "players": n,
        "tp": tp,
        "fp": selected - tp,
        "fn": n - tp,
        "precision": tp / selected if selected else None,
        "recall": tp / n if n else None,
        "ap50": ap,
    }


def evaluate(records):
    groups = {"all": [], **{name: {} for name in ("game", "camera", "motion")}}
    size = {name: [] for name in SIZE_BINS}
    speed = {name: [] for name in SPEED_BINS}
    for frame, predictions in records:
        hits, ranked = match(frame.boxes, predictions)
        sample = len(hits), ranked
        groups["all"].append(sample)
        for key in ("game", "camera", "motion"):
            groups[key].setdefault(getattr(frame, key), []).append(sample)
        for height, velocity, score in zip(2 * (frame.boxes[:, 3] - frame.boxes[:, 1]), frame.speeds, hits, strict=True):
            size[SIZE_BINS[np.searchsorted([80, 150, 250], height, side="right")]].append(score >= 0)
            group = "unknown" if velocity is None else SPEED_BINS[np.searchsorted([1, 2], velocity, side="right")]
            speed[group].append(score >= 0)

    def summary(rows):
        return dict(frames=len(rows), **scores(sum(n for n, _ in rows), [p for _, ranked in rows for p in ranked]))

    result = {"all": summary(groups.pop("all"))}
    result.update({key: {name: summary(rows) for name, rows in values.items()} for key, values in groups.items()})
    for key, groups in (("height_at_720p", size), ("apparent_heights_per_second", speed)):
        result[key] = {name: {"players": len(v), "tp": int(sum(v)), "recall": np.mean(v) if v else None} for name, v in groups.items()}
    return result


def run(args):
    games, rows = read_labels(args.labels, args.sources)
    groups = game_groups(games)
    frames = list(real_frames(args.real, games, rows))
    budget = getattr(args, "budget_positives", None)
    training = getattr(args, "training", "crop")
    if training != "crop" and budget is None:
        raise ValueError("Pyramid training requires --budget-positives")
    feature_fn = features if training == "crop" else pyramid_features
    factor = NEGATIVE_POOL_FACTOR if training == "mined" else 1
    real = {game: feature_fn(((f.gray, f.boxes) for f in frames if f.game == game), 8, args.seed) for game in games}
    ledger = []
    synthetic = feature_fn(synthetic_frames(args.synthetic, ledger), 1, args.seed)
    seconds = sum(c["usable_seconds"] for c in ledger)
    gpu = None if any(c["gpu_seconds"] is None for c in ledger) else sum(c["gpu_seconds"] for c in ledger)
    report = {
        "seed": args.seed,
        "opencv": cv2.__version__,
        "sources": games,
        "held_out_groups": groups,
        "synthetic_root": str(args.synthetic),
        "labels_sha256": digest(args.labels),
        "labeled_real_seconds": sum(len(rows[g]) / s["fps"] for g, s in games.items()),
        "synthetic": ledger,
        "usable_synthetic_seconds": seconds,
        "rgb_gpu_hours_per_usable_hour": gpu / seconds if gpu is not None else None,
        "training_gpu_hours": 0,
        "synthetic_training_windows": {"positive": len(synthetic[0]), "negative": len(synthetic[1])},
        "folds": {},
        "results": {},
    }
    if args.real is not None and (args.real / "frames.json").is_file():
        cache = args.real / "frames.json"
        report["frame_cache_sha256"] = digest(cache)
        report["frame_cache_opencv"] = json.loads(cache.read_text()).get("opencv")
    args.out.mkdir(parents=True, exist_ok=True)
    pooled = {name: [] for name in ("synthetic", "real", "mixed")}
    if training != "crop":
        report["training"] = training
    if budget is None:
        synthetic_model = fit([synthetic])
    else:
        report["budget_per_fit"] = {
            "positive": budget, "negative": 4 * budget,
            "optimizer": "accelerated gradient descent", "full_batch_steps": BUDGET_STEPS,
            "mixed_fraction_real": 0.5, "sampling": "without replacement",
        }
        if training == "mined":
            report["budget_per_fit"].update(
                negative_candidates=4 * budget * factor, replaced_negatives=2 * budget,
                refresh_after_step=BUDGET_STEPS // 2, sampling="without replacement from training fold, one hard negative refresh",
            )
        synthetic = sample_windows(synthetic, budget, [args.seed, 0], negative_factor=factor)
    log_scans = getattr(args, "log_scans", False)
    scan_file = (args.out / "scan.jsonl").open("w") if log_scans else nullcontext()
    with scan_file as scans, (args.out / "detections.jsonl").open("w") as out:
        for held, test in groups.items():
            train = [g for g in games if g not in test]
            train_real = tuple(np.vstack([real[g][i] for g in train]) for i in (0, 1))
            report["folds"][held] = {
                "real_train": train,
                "test_recordings": test,
                "test_frames": sorted(rows[test[0]]) if len(test) == 1 else {g: sorted(rows[g]) for g in test},
                "real_training_windows": {"positive": len(train_real[0]), "negative": len(train_real[1])},
            }
            if budget is not None:
                train_real = sample_windows(train_real, budget, [args.seed, 1], negative_factor=factor)
            for name, domains in (("synthetic", [synthetic]), ("real", [train_real]), ("mixed", [train_real, synthetic])):
                if budget is None:
                    model = synthetic_model if name == "synthetic" else fit(domains)
                else:
                    if name == "mixed":
                        domains = [(p[:budget // 2], n[:2 * budget * factor]) for p, n in domains]
                    model = fit_mined(domains) if training == "mined" else fit(domains, steps=BUDGET_STEPS)
                np.save(args.out / f"{held}-{name}.npy", model)
                for frame in frames:
                    if frame.game not in test:
                        continue
                    if log_scans:
                        stats = dict(game=frame.game, game_id=held, frame=frame.index, condition=name)
                        detections = detect(frame.gray, model, diagnostics=stats)
                        print(json.dumps(stats, allow_nan=False), file=scans)
                    else:
                        detections = detect(frame.gray, model)
                    pooled[name].append((frame, detections))
                    print(json.dumps({"game": frame.game, "game_id": held, "frame": frame.index, "condition": name, "detections": detections}), file=out)
    for name, records in pooled.items():
        report["results"][name] = evaluate(records)
        grouped = report["results"][name]["group"] = {}
        for held, recordings in groups.items():
            grouped[held] = evaluate([(frame, pred) for frame, pred in records if frame.game in recordings])["all"]
        print(name, report["results"][name]["all"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=Path("out/_dev/nba_reference/sources"))
    parser.add_argument("--labels", type=Path, default=HERE / "nba_players.csv")
    parser.add_argument("--sources", type=Path, default=HERE / "nba_sources.json")
    parser.add_argument("--synthetic", type=Path, default=Path("out/samples"))
    parser.add_argument("--out", type=Path, default=Path("out/transfer"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budget-positives", type=int,
                        help="Equalize fits with this even number of positive windows, 4x backgrounds and fixed full-batch steps")
    parser.add_argument("--training", choices=["crop", "pyramid", "mined"], default="crop",
                        help="Legacy crops, full-frame pyramid features, or pyramid with a training-only hard negative refresh")
    parser.add_argument("--log-scans", action="store_true", help="Write scan counts and post-NMS detections before the 100-box cap")
    parser.add_argument("--extract-frames", type=Path,
                        help="Save only annotated frames from verified videos to a fresh private folder, then exit")
    args = parser.parse_args()
    if args.extract_frames is None:
        run(args)
    else:
        games, rows = read_labels(args.labels, args.sources)
        for _ in real_frames(args.real, games, rows, extract=args.extract_frames):
            pass
