"""Offline COCO person proposals, a player-specific linear head and game-held-out evaluation."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.special import expit

from tools.evaluation import transfer as t

# TorchVision FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1. Never fetch weights implicitly.
WEIGHTS = "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"
STEPS, POSITIVES, NEGATIVES = 300, 16, 48
LR, MOMENTUM, DECAY = 0.05, 0.9, 0.001
SEEDS = (17, 23, 41)
FLOOR, NMS, CAP = 0.0001, 0.50, 100


@dataclass
class Regions:
    boxes: np.ndarray
    logits: np.ndarray
    features: np.ndarray

    def ranked(self, weights=None):
        scores = self.logits if weights is None else self.logits + self.features @ weights
        order = np.argsort(-scores, kind="stable")
        return list(zip(scores[order].tolist(), self.boxes[order].tolist(), strict=True))


class Extractor:
    """One image per forward pass. Both the proposal set and its coordinates stay frozen."""

    def __init__(self, weights, device):
        if t.digest(weights) != WEIGHTS:
            raise ValueError("Expected TorchVision fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth")
        import torch
        import torchvision

        self.device = torch.device(device)
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)
        self.info = dict(
            torch=torch.__version__, torchvision=torchvision.__version__, opencv=cv2.__version__, numpy=np.__version__,
            weights_sha256=WEIGHTS, device=str(self.device),
            gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            class_id=1, person_probability_floor=FLOOR, nms_iou=NMS, cap=CAP, decision_logit=0.0,
            evaluation_size=t.SIZE, min_size=self.model.transform.min_size, max_size=self.model.transform.max_size,
        )

    def __call__(self, image):
        import torch

        with torch.inference_mode():
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255
            return self._regions(tensor)

    def _regions(self, tensor):
        import torch
        from torch.nn.functional import normalize
        from torchvision.ops import clip_boxes_to_image, nms, remove_small_boxes, roi_align

        model, head = self.model, self.model.roi_heads
        images, _ = model.transform([tensor])
        (h, w), = images.image_sizes
        pyramid = model.backbone(images.tensors)
        proposals, _ = model.rpn(images, pyramid)
        pooled = head.box_roi_pool(pyramid, proposals, images.image_sizes)
        hidden = head.box_head(pooled)
        logits, offsets = head.box_predictor(hidden)
        # Retain the COCO person branch only. Fold all other classes into the negative logit.
        person = logits[:, 1] - torch.logsumexp(torch.cat((logits[:, :1], logits[:, 2:]), 1), 1)
        boxes = clip_boxes_to_image(head.box_coder.decode(offsets, proposals)[:, 1], (h, w))
        keep = remove_small_boxes(boxes, 1e-2)
        keep = keep[person[keep].sigmoid() > FLOOR]
        keep = keep[nms(boxes[keep], person[keep], NMS)]
        boxes, person = boxes[keep], person[keep]

        # Learn which people are playing. Capture uniform, lower body and nearby floor context
        # in addition to the generic person representation. No fit-time frame statistics.
        x1, y1, x2, y2 = boxes.unbind(1)
        bw, bh = x2 - x1, y2 - y1
        context = torch.stack((x1 - bw / 4, y1, x2 + bw / 4, y2 + bh / 2), 1)
        strips = roi_align(pyramid["1"], [context], (3, 1), spatial_scale=1/8, sampling_ratio=3, aligned=True)
        geometry = torch.stack((
            (x1 + x2) / w - 1, (y1 + y2) / h - 1,
            (bw / bh).log().clamp(-3, 3), (bh / h).log(), person / 5, torch.ones_like(person),
        ), 1)
        features = torch.cat([3 * normalize(hidden[keep]), 2 * normalize(strips).flatten(1), geometry], 1)
        # The transform pads on the right/bottom. Undo just the resize using actual integer dimensions.
        height, width = tensor.shape[-2:]
        boxes *= boxes.new_tensor([width / w, height / h, width / w, height / h])
        return Regions(boxes.cpu().numpy(), person.cpu().numpy(), features.cpu().numpy())


@dataclass
class Pool:
    x: np.ndarray
    logits: np.ndarray
    labels: np.ndarray

    @classmethod
    def from_examples(cls, examples, *, one_to_one=False):
        rows = []
        for region, target in examples:
            if one_to_one:
                # Train once against frozen COCO ordering, before the evaluation cap.
                # Restore feature row order, including stable ties.
                _, matches = t.match(target, region.ranked())
                labels = np.empty(len(region.logits), dtype=bool)
                labels[np.argsort(-region.logits, kind="stable")] = [hit for _, hit in matches]
            else:
                labels = t.iou(region.boxes, target).max(axis=1, initial=0.0) >= 0.5
            rows.append((region.features, region.logits, labels))
        if not rows:
            raise ValueError("Missing training frames")
        return cls(*(np.concatenate(column) for column in zip(*rows, strict=True)))

    def draw(self, rng, domains):
        pos, neg = np.flatnonzero(self.labels), np.flatnonzero(~self.labels)
        if not (pos.size and neg.size):
            raise ValueError("Each domain needs positive and negative proposals")
        # Emphasize high-confidence people such as officials without dropping low scores.
        mass = 0.02 + expit(self.logits[neg].astype(float))
        return np.column_stack([
            rng.choice(pos, (STEPS, POSITIVES // domains)),
            rng.choice(neg, (STEPS, NEGATIVES // domains), p=mass / mass.sum()),
        ])


def fit(domains, seed, *, initial=None):
    """One stage, resetting momentum. Uniform weight per domain with a fixed batch size and step count."""
    draws = [(pool, pool.draw(np.random.default_rng([seed, stream]), len(domains))) for stream, pool in domains.items()]
    weights = np.zeros(draws[0][0].x.shape[1], dtype=np.float32) if initial is None else initial.copy()
    velocity = np.zeros_like(weights)
    for step in range(STEPS):
        grad = np.zeros_like(weights)
        for pool, order in draws:
            indices = order[step]
            x = pool.x[indices]
            err = expit(pool.logits[indices] + x @ weights) - pool.labels[indices]
            grad += err @ x
        velocity = MOMENTUM * velocity + grad / (POSITIVES + NEGATIVES) + DECAY * weights
        weights -= LR * velocity
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite fitted weights")
    return weights


def eligible_frames(frames, first_only):
    """Sort by decoded frame number within each recording when determining eligibility."""
    if not first_only:
        return list(range(len(frames)))
    earliest = {}
    for i, frame in enumerate(frames):
        if frame.game not in earliest or frame.index < frames[earliest[frame.game]].index:
            earliest[frame.game] = i
    return sorted(earliest.values())


def training_sets(frames, groups, eligible):
    for held, recordings in groups.items():
        train = [i for i in eligible if frames[i].game not in recordings]
        test = [i for i, f in enumerate(frames) if f.game in recordings]
        yield held, train, test


def real_heads(real, synthetic, common, seed, staged):
    heads = {"real": fit({0: real}, seed)}
    for name, pool in synthetic.items():
        heads[f"mixed-{name}"] = fit({0: real, 1: pool}, seed)
    if staged:
        # Identical final real draws across all initializations. Real→real controls total updates.
        starts = {"real": heads["real"], **{name: head for name, head in common.items() if head is not None}}
        for name, initial in starts.items():
            heads[f"{name}-then-real"] = fit({2: real}, seed, initial=initial)
    return heads


def experiment(out, frames, regions, groups, synthetic, seed, *, first_only=False, staged=False, one_to_one=False):
    out.mkdir()
    folds, pooled = {}, {}
    def real_pool(indices):
        return Pool.from_examples(((regions[i], frames[i].boxes) for i in indices), one_to_one=one_to_one)

    eligible = eligible_frames(frames, first_only)
    common = {"pretrained": None}
    for name, pool in synthetic.items():
        common[f"synthetic-{name}"] = fit({1: pool}, seed)
        np.save(out / f"all-synthetic-{name}.npy", common[f"synthetic-{name}"])
    with (out / "detections.jsonl").open("w") as capped, (out / "uncapped.jsonl").open("w") as raw:
        for fold, (held, train, test) in enumerate(training_sets(frames, groups, eligible)):
            real = real_pool(train)
            heads = real_heads(real, synthetic, common, seed, staged)
            saved = {name: f"all-{name}.npy" for name in common if name != "pretrained"}
            for name, weights in heads.items():
                saved[name] = f"fold{fold}-{name}.npy"
                np.save(out / saved[name], weights)
            folds[held] = {
                "real_train": sorted({frames[i].game for i in train}),
                "train_frames": [[frames[i].game, frames[i].index] for i in train],
                "test_frames": [[frames[i].game, frames[i].index] for i in test],
                "test_recordings": groups[held], "checkpoints": saved,
            }
            for name, weights in (common | heads).items():
                for i in test:
                    frame = frames[i]
                    ranked = regions[i].ranked(weights)
                    pooled.setdefault(name, []).append((frame, ranked[:CAP]))
                    row = dict(game=frame.game, game_id=held, frame=frame.index, condition=name)
                    for file, predictions in [(raw, ranked), (capped, ranked[:CAP])]:
                        print(json.dumps(dict(**row, detections=predictions), allow_nan=False), file=file)
    results = {}
    for name, records in pooled.items():
        results[name] = t.evaluate(records)
        results[name]["group"] = {
            held: t.evaluate([(f, det) for f, det in records if f.game in recordings])["all"]
            for held, recordings in groups.items()
        }
        print(seed, name, results[name]["all"], flush=True)
    # Separate deployment fits use every real game. Synthetic-only heads already use all their data.
    all_real = real_pool(eligible)
    for name, head in real_heads(all_real, synthetic, common, seed, staged).items():
        np.save(out / f"all-{name}.npy", head)
    return dict(seed=seed, folds=folds, results=results,
                eligible_real_frames=[[frames[i].game, frames[i].index] for i in eligible],
                deployment={name: f"all-{name}.npy" for name in pooled if name != "pretrained"},
                heads_sha256={p.name: t.digest(p) for p in sorted(out.glob("*.npy"))})


def load_real(args, extract):
    games, rows = t.read_labels(args.labels, args.sources)
    with TemporaryDirectory() as temporary:
        cache = None if (args.real / "frames.json").is_file() else Path(temporary) / "frames"
        frames = list(t.real_frames(args.real, games, rows, extract=cache))
        root = cache or args.real
        regions = []
        for frame in frames:
            image = cv2.imread(str(root / frame.game / f"{frame.index:06d}.png"))
            if image is None or image.shape[:2] != t.SIZE[::-1]:
                raise ValueError("Invalid color frame")
            regions.append(extract(image))
        return games, frames, regions, t.digest(root / "frames.json")


def run(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    extract = Extractor(args.weights, args.device)
    games, frames, regions, cache_hash = load_real(args, extract)
    groups = t.game_groups(games)
    print(f"{len(frames)} real frames processed", flush=True)
    synthetic, ledger = {}, {}
    for name, source in (("single", args.single), ("varied", args.varied)):
        ledger[name] = []
        examples = t.synthetic_frames(source, ledger[name], color=True)
        pool = synthetic[name] = Pool.from_examples(((extract(image), boxes) for image, boxes in examples), one_to_one=args.one_to_one)
        print(name, len(ledger[name]), "clips", len(pool.labels), "regions", int(pool.labels.sum()), "positives", flush=True)
    protocol = dict(
        extractor=extract.info, sources=games, labels_sha256=t.digest(args.labels), frame_cache_sha256=cache_hash,
        synthetic=ledger, held_out_groups=groups,
        detector_sha256=t.digest(Path(__file__)), evaluator_sha256=t.digest(Path(t.__file__)),
        budget_per_fit=dict(steps=STEPS, positives_per_step=POSITIVES, negatives_per_step=NEGATIVES,
                            mixed_fraction_real=0.5, replacement=True, lr=LR, momentum=MOMENTUM, decay=DECAY),
        one_to_one=args.one_to_one, first_only=args.first_only, extra_real_steps_for_then_real=STEPS if args.staged else 0,
        seeds=SEEDS, extraction_seconds=time.monotonic()-start,
    )
    for seed in SEEDS:
        out = args.out / str(seed)
        report = experiment(out, frames, regions, groups, synthetic, seed,
                            first_only=args.first_only, staged=args.staged, one_to_one=args.one_to_one)
        (out / "report.json").write_text(json.dumps(protocol | report, indent=2, allow_nan=False) + "\n")
    protocol.update(seconds=time.monotonic()-start, deployment=f"{SEEDS[0]}/all-mixed-varied.npy")
    if extract.device.type == "cuda":
        import torch
        protocol["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(extract.device)
    (args.out / "run.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")


def predict(args):
    extract = Extractor(args.weights, args.device)
    weights = np.load(args.head, allow_pickle=False)
    if weights.shape != (1798,) or not np.isfinite(weights).all():
        raise ValueError("Expected 1798 finite player head coefficients")

    sidecar = args.out.with_name(args.out.name + ".meta.json")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    if args.min_score is not None and not np.isfinite(args.min_score):
        raise ValueError("Expected finite --min-score")
    meta = dict(
        coordinates="decoded_xyxy_pixels", source_sha256=t.digest(args.image or args.video), head_sha256=t.digest(args.head),
        weights_sha256=WEIGHTS, cap=CAP, min_score=args.min_score, evaluation_size=t.SIZE,
        detector_sha256=t.digest(Path(__file__)), extractor=extract.info,
    )

    def record_count(decoded, expected):
        if not np.isfinite(expected) or expected <= 0:
            expected = None
        status = "unknown" if expected is None else "matched" if decoded == expected else "mismatch"
        meta.update(decoded_frames=decoded, expected_frames=expected, count_status=status)
        if status == "mismatch":
            warnings.warn(f"Decoded {decoded} frames, video metadata reports {expected:g}. Check for truncation.", stacklevel=2)

    @contextmanager
    def output():
        stream = args.out.open("x")
        try:
            with stream:
                yield stream
            meta["export_sha256"] = t.digest(args.out)
            file = sidecar.open("x")
            try:
                with file:
                    print(json.dumps(meta, indent=2, allow_nan=False), file=file)
            except BaseException:
                sidecar.unlink(missing_ok=True)
                raise
        except BaseException:
            args.out.unlink(missing_ok=True)
            raise

    def emit(out, index, image):
        height, width = image.shape[:2]
        if not index and width * t.SIZE[1] != height * t.SIZE[0]:
            warnings.warn("Non-16:9 input is stretched for inference. Output uses decoded dimensions.", stacklevel=2)
        regions = extract(cv2.resize(image, t.SIZE, interpolation=cv2.INTER_AREA))
        scale = np.tile(np.asarray(image.shape[1::-1]) / t.SIZE, 2)
        detections = [
            (s, (b * scale).tolist()) for s, b in regions.ranked(weights)[:CAP]
            if args.min_score is None or s >= args.min_score
        ]
        row = dict(frame=index, width=width, height=height, coordinates=meta["coordinates"], detections=detections)
        print(json.dumps(row, allow_nan=False), file=out)

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise ValueError("Cannot decode image")
        with output() as out:
            emit(out, 0, frame)
            record_count(1, 1)
        return

    video = cv2.VideoCapture(str(args.video))
    try:
        if not video.isOpened():
            raise ValueError("Cannot open video")
        expected = video.get(cv2.CAP_PROP_FRAME_COUNT)
        with output() as out:
            index = 0
            while True:
                ok, image = video.read()
                if not ok:
                    break
                emit(out, index, image)
                index += 1
            if not index:
                raise ValueError("No decodable frames")
            record_count(index, expected)
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    tasks = parser.add_subparsers(required=True)
    train = tasks.add_parser("train")
    train.add_argument("--labels", type=Path, default=t.HERE / "nba_players.csv")
    train.add_argument("--sources", type=Path, default=t.HERE / "nba_sources.json")
    for flag in ("real", "single", "varied"):
        train.add_argument(f"--{flag}", type=Path, required=True)
    train.add_argument("--first-only", action="store_true", help="Fit on only the earliest annotated frame per training recording")
    train.add_argument("--staged", action="store_true", help="Also compare pure-domain heads after a second real-only stage")
    train.add_argument("--one-to-one", action="store_true", help="Label proposals greedily in frozen COCO person score order")
    train.set_defaults(command=run)
    infer = tasks.add_parser("predict")
    media = infer.add_mutually_exclusive_group(required=True)
    media.add_argument("--video", type=Path)
    media.add_argument("--image", type=Path)
    infer.add_argument("--head", type=Path, required=True)
    infer.add_argument("--min-score", type=float, help="Use 0 for the study operating point. Omit to keep the ranked top 100 for AP.")
    infer.set_defaults(command=predict)
    args = parser.parse_args()
    args.command(args)
