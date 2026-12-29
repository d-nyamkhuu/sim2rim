"""Per-frame master label record builder, instance-mask store, RLE helpers, and interaction edges."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from ..core.paths import read_scene
from ..assets.gfx import parallel_map
from ..camera import distort_pixels, floor_homography, project, warp_radial
from ..core.court import get_court
from ..core.frames import ARRAY_NAMES, FIELDS
from ..core.skeleton import COCO17_IDX, HALPE26_IDX, J
from ..sim.events import after_last_sample
from ..sim.footwork import GatherTracker
from ..sim.interactions import InteractionState
from ..world import read_world_view

DET_CLASSES = ["player", "referee", "ball", "rim", "backboard"]
ACTION_MAP = {
    "finger_roll": "layup", "reverse_layup": "layup", "euro_step": "layup", "dunk_onehand": "dunk",
    "pump_fake": "hold_ball", "pass_handoff": "pass", "pass_skip": "pass", "spin_move": "dribble",
    "hesitation": "dribble", "behind_back": "dribble", "dribble": "dribble", "dribble_protect": "dribble",
    "hold": "hold_ball", "triple_threat": "hold_ball", "jump_shot": "shoot", "set_shot": "shoot",
    "free_throw": "free_throw", "layup": "layup", "floater": "shoot", "hook_shot": "shoot", "dunk": "dunk",
    "tip_in": "shoot", "pass_chest": "pass", "pass_bounce": "pass", "pass_overhead": "pass",
    "pass_onehand": "pass", "inbound_pass": "pass", "catch": "catch", "running_catch": "catch",
    "pickup": "pick_up_ball", "rebound": "rebound", "block": "block", "contest": "contest_shot",
    "steal_reach": "steal_attempt", "rim_swat": "contest_shot", "charge_fall": "defend", "deflect": "deflect",
    "defense": "defend", "deny": "defend", "closeout": "defend", "screen": "screen", "box_out": "box_out",
    "post_up": "post_up", "call_for_ball": "call_for_ball", "celebrate": "celebrate", "fist_pump": "celebrate",
    "clap": "celebrate", "handshake": "celebrate", "hands_on_knees": "rest", "jump_ball": "jump_ball",
    "ref_whistle": "referee_signal", "ref_point": "referee_signal", "ref_three": "referee_signal",
    "ref_foul": "referee_signal", "ref_charge": "referee_signal", "ref_travel": "referee_signal",
    "ref_count": "referee_signal", "ref_timeout": "referee_signal", "idle": None, "ready": None,
}
MOVE_LABELS = ["stand", "walk", "jog", "run", "sprint", "backpedal", "shuffle", "airborne"]
BALL_ACTIONS = sorted({v for v in ACTION_MAP.values() if v})
AVA_ACTIONS = MOVE_LABELS + BALL_ACTIONS
INST_VALUES = dict(ball=200, rim_L=210, rim_R=211, backboard_L=212, backboard_R=213, floor=250)


# --------------------------------------------------------------------------- Geometry & RLE helpers
def _rle_cols(sub: np.ndarray, H: int, W: int, x0: int, x1: int) -> dict:
    m = sub.ravel(order="F").astype(np.uint8)
    counts = np.diff(np.r_[0, np.flatnonzero(np.diff(m)) + 1, m.size]).tolist()
    if m.size and m[0] == 1:
        counts = [0] + counts
    if x0:
        counts[0] += x0 * H
    if tail := (W - x1) * H:
        if len(counts) % 2 == 1:
            counts[-1] += tail
        else:
            counts.append(tail)
    return {"size": [int(H), int(W)], "counts": [int(c) for c in counts]}


def _rle_fast(mask: np.ndarray) -> dict:
    return _rle_cols(mask, *mask.shape, 0, mask.shape[1])


def mask_rle(inst: np.ndarray, vid: int, bbox_visible=None) -> dict | None:
    """Encode object `vid` in `inst` as COCO uncompressed RLE, slicing to `bbox_visible` columns when known."""
    H, W = inst.shape
    if bbox_visible is not None:
        x0, x1 = max(0, min(W, int(bbox_visible[0]))), max(0, min(W, int(math.ceil(bbox_visible[2]))))
        if x1 <= x0:
            return None
        sub = inst[:, x0:x1] == vid
        return _rle_cols(sub, H, W, x0, x1) if sub.any() else None
    m = inst == vid
    return _rle_fast(m) if m.any() else None


_clip_box = lambda b, W, H: [max(0.0, min(W, b[0])), max(0.0, min(H, b[1])), max(0.0, min(W, b[2])), max(0.0, min(H, b[3]))]
xyxy_to_xywh = lambda b: [b[0], b[1], b[2] - b[0], b[3] - b[1]]
rounded = lambda v, n=2: [round(float(x), n) for x in v]
game_clock = lambda ms: f"1 - {int(ms // 1000) // 60:02d}:{int(ms // 1000) % 60:02d}"
_overlap = lambda a, b: min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
_covered = lambda box, rect: bool(rect and rect[0] <= box[0] and rect[1] <= box[1] and rect[2] >= box[2] and rect[3] >= box[3])


# --------------------------------------------------------------------------- Instance mask palette & store
_PALETTE_CACHE: dict = {}
_OFFSETS_L1_6: np.ndarray | None = None


def _instance_palette(colors: dict) -> np.ndarray:
    global _OFFSETS_L1_6
    cache_key = tuple(sorted((k, tuple(int(c) for c in v)) for k, v in colors.items()))
    if (cached := _PALETTE_CACHE.get(cache_key)) is not None:
        return cached
    if _OFFSETS_L1_6 is None:
        off = np.indices((13, 13, 13)).reshape(3, -1).T - 6
        _OFFSETS_L1_6 = off[np.abs(off).sum(axis=1) <= 6]
    palette = np.zeros(1 << 24, np.uint8)
    for key, color in colors.items():
        value = int(key.split("_")[1]) + 1 if key.startswith("person_") else INST_VALUES.get(key)
        if value is not None:
            rgb = _OFFSETS_L1_6 + color
            rgb = rgb[((rgb >= 0) & (rgb <= 255)).all(axis=1)]
            palette[(rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]] = value
    if len(_PALETTE_CACHE) >= 4:
        _PALETTE_CACHE.clear()
    _PALETTE_CACHE[cache_key] = palette
    return palette


def _decode_instance(rgba: np.ndarray, palette: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.uint32)
    mask = palette[(rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]]
    mask[rgba[..., 3] <= 128] = 0
    return mask


class FrameMasks(NamedTuple):
    """What the label records need from one decoded ID frame. Arrays and dicts are indexed by instance value."""

    support: np.ndarray | None  # people x joints: does the joint land on its owner's pixels?
    removed: np.ndarray | None  # pixel counts hidden by the scorebug
    counts: np.ndarray
    bboxes: dict[int, tuple[int, int, int, int]]
    samples: np.ndarray | None  # mask values at the court landmarks, -1 outside the image


class InstanceMaskStore:
    """Decodes ID-pass PNGs into `labels/masks/inst_*.png`.

    Memory stays O(1) in clip length: decoding keeps only per-frame summaries (pixel counts, visible boxes, COCO RLEs
    of the labelled objects, and mask values at requested sample points). Exporters that need a whole mask read the
    written PNG back (`get`). An explicit `cache` dict is still honoured for callers that pre-load masks."""

    def __init__(self, clip_dir: str, cache: dict | None = None):
        self.clip_dir = clip_dir
        self.masks_dir = os.path.join(clip_dir, "labels", "masks")
        self.cache = cache if cache is not None else {}
        self.rles: dict[int, dict[int, dict]] = {}  # img_id -> {instance value: COCO RLE of its visible pixels}

    def get(self, img_id: int) -> np.ndarray | None:
        if img_id in self.cache:
            return self.cache[img_id]
        mp = os.path.join(self.masks_dir, f"inst_{img_id:04d}.png")
        if os.path.exists(mp):
            with Image.open(mp) as mf:
                return np.array(mf)
        return None

    def rle(self, img_id: int, vid: int, bbox_visible=None) -> dict | None:
        """COCO RLE of instance `vid` in frame `img_id` (precomputed during decode when available)."""
        if img_id in self.rles:
            return self.rles[img_id].get(vid)
        inst = self.get(img_id)
        return mask_rle(inst, vid, bbox_visible) if inst is not None else None

    def decode_all(self, T: int, palette: np.ndarray, gt: dict, frame_rects: list, want_ids: list[int],
                   *, keep_in_cache: bool = False, sample_points=None, rle_ids=(),
                   sample_people=None) -> list[FrameMasks | None]:
        """Decode every ID frame; returns one `FrameMasks` per frame, or None where the ID image is missing.

        `support` is the optional per-person result of `sample_people(fi, inst)`.

        `sample_points(fi)` may return an `(N, 2)` float array of pixel positions whose mask values are returned in
        `samples` (-1 outside the image). RLEs for `rle_ids` are stored in `self.rles`. The full mask is only kept
        (in `self.cache`) when `keep_in_cache` is set."""
        os.makedirs(self.masks_dir, exist_ok=True)
        id_dir = os.path.join(self.clip_dir, "frames_id")
        rle_ids = set(rle_ids)

        def _decode_one(fi: int):
            idp = os.path.join(id_dir, f"id_{fi + 1:04d}.png")
            if not os.path.exists(idp):
                return fi, None, None, None, None, None, None, None
            with Image.open(idp) as im_f:
                im = np.array(im_f.convert("RGBA"))
            coeffs = gt["dist_coeffs"][fi] if "dist_coeffs" in gt and np.any(gt["dist_coeffs"][fi]) else None
            inst = warp_radial(_decode_instance(im, palette), gt["cam_K"][fi], coeffs, nearest=True)
            del im
            removed = None
            if fr_rect := frame_rects[fi]:
                x0, y0, x1, y1 = fr_rect
                covered = inst[y0:y1, x0:x1]
                removed = np.bincount(covered.ravel(), minlength=256)
                covered[:] = 0
            Image.fromarray(inst).save(os.path.join(self.masks_dir, f"inst_{fi + 1:04d}.png"), compress_level=1)
            counts = np.bincount(inst.ravel(), minlength=256)
            bboxes, rles = {}, {}
            for vid in want_ids:
                if counts[vid]:
                    m = inst == vid
                    ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
                    bboxes[vid] = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
                    if vid in rle_ids and (rle := mask_rle(inst, vid, bboxes[vid])) is not None:
                        rles[vid] = rle
            samples = None
            if sample_points is not None:
                pts = np.asarray(sample_points(fi), float).reshape(-1, 2)
                Hh, Ww = inst.shape
                ok = (pts[:, 0] >= 0) & (pts[:, 0] < Ww) & (pts[:, 1] >= 0) & (pts[:, 1] < Hh)
                samples = np.full(len(pts), -1, np.int16)
                samples[ok] = inst[pts[ok, 1].astype(int), pts[ok, 0].astype(int)]
            support = sample_people(fi, inst) if sample_people is not None else None
            return fi, (inst if keep_in_cache else None), removed, counts, bboxes, rles, samples, support

        decoded = [None] * T
        for fi, inst, removed, counts, bboxes, rles, samples, support in parallel_map(_decode_one, list(range(T))):
            if counts is None:
                continue
            decoded[fi] = FrameMasks(support, removed, counts, bboxes, samples)
            self.rles[fi + 1] = rles
            if inst is not None:
                self.cache[fi + 1] = inst
        return decoded


# --------------------------------------------------------------------------- Frame record builders
@dataclass(frozen=True)
class _FrameView:
    """One frame's camera, image size and measured visibility, shared by every record builder."""

    index: int
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    position: np.ndarray
    coeffs: np.ndarray | None
    width: int
    height: int
    scorebug: list | None = None
    rays: dict | None = None  # Blender's ray-cast label per object key
    masks: FrameMasks | None = None

    def project(self, points):
        return project(self.K, self.R, self.t, points, self.coeffs)

    def ray(self, key):
        return (self.rays or {}).get(key, {})

    def clip(self, box):
        return _clip_box(box, self.width, self.height)


@dataclass(frozen=True)
class _Footwork:
    """The ball holder's gather, pivot and step state."""

    holder: int = -1
    gather: int = -1
    pivot: int = -1
    steps: int = 0


def _ignore_regions(view, people, objects):
    rect = view.scorebug
    occupied = [o["bbox"] for o in objects if o["in_view"]] + ([rect] if rect else [])
    regions = []
    for person in people:
        uv, z = view.project(np.asarray(person["corners"]))
        uv = uv[z > 0.05]
        if len(uv):
            box = list(map(int, view.clip([*np.floor(uv.min(0)), *np.ceil(uv.max(0))])))
            if box[2] - box[0] >= 1 and box[3] - box[1] >= 1 and not any(_overlap(box, b) for b in occupied):
                regions.append(dict(category=person["category"], bbox=box))
    return regions


def _ball_outline(K, centre, radius, coeffs):
    if coeffs is None:
        return [*(centre - radius), *(centre + radius)], math.pi * radius ** 2
    angles = np.arange(128) * (2 * math.pi / 128)
    uv = distort_pixels(K, centre + radius * np.column_stack((np.cos(angles), np.sin(angles))), coeffs)
    xy = uv - uv.mean(0)
    return [*uv.min(0), *uv.max(0)], abs(xy[:, 0] @ np.roll(xy[:, 1], -1) - xy[:, 1] @ np.roll(xy[:, 0], -1)) / 2


def _interactions(frames, contest_targets, pass_targets, initial=None, opening=()):
    """Expand exchange events into their observed windup, flight, and contact frames."""
    edges = [set() for _ in frames]
    state = InteractionState(**(initial or {}))
    for fi, row in enumerate(frames):
        objects, game = {o["track_id"]: o for o in row["objects"]}, row["game"]
        holder = game["ball_holder"]
        if pass_targets is not None and pass_targets[fi] >= 0 and holder in objects:
            edges[fi].add(("passing", holder, int(pass_targets[fi])))
        for event in (*opening, *row["events"]) if fi == 0 else row["events"]:
            edge = state.observe(event, objects)
            if edge is None:
                continue
            edges[fi].add(edge)
            if edge[0] == "passing":
                _, src, dst = edge
                j = fi - 1
                while pass_targets is None and j >= 0 and frames[j]["game"]["ball_holder"] == src:
                    prev = next((o for o in frames[j]["objects"] if o["track_id"] == src), None)
                    action = prev["action_raw"] if prev is not None else ""
                    if not (action.startswith("pass_") or action == "inbound_pass"):
                        break
                    edges[j].add(("passing", src, dst))
                    j -= 1
        state.advance(holder, game["dead_ball"], game["ball_state"],
                      {pid: o["action_raw"] for pid, o in objects.items()})
        if state.passing:
            edges[fi].add(("passing", *state.passing))
        if state.screen:
            edges[fi].add(("screening", *state.screen))
        if state.trap:
            edges[fi].add(("double_teaming", *state.trap))
        for pid, o in objects.items():
            if (mark := o.get("guarding_pid")) is not None:
                edges[fi].add(("guarding", pid, mark))
            if game["dead_ball"] or o["action_raw"] not in ("contest", "closeout", "block"):
                continue
            target = int(contest_targets[fi, pid]) if contest_targets is not None else -1
            target = state.shooter if target < 0 else target
            if target in objects and objects[target]["team"] == 1 - o["team"]:
                edges[fi].add(("contesting", pid, target))
    for row, frame_edges in zip(frames, edges):
        # Earlier recordings may carry a referee exchange or a dead-ball
        # return to an opponent in the event log, pass targets or slice state.
        teams = {o["track_id"]: o.get("team", -1) for o in row["objects"]}
        row["interactions"] = [
            dict(kind=k, src=s, dst=d) for k, s, d in sorted(frame_edges)
            if k != "passing" or (s != d and teams.get(s, -1) >= 0 and teams[s] == teams.get(d))
        ]


def _joint_support(mask, uv, ids):
    """Look for each projected joint's owner within two pixels on either axis.

    A clear ray to a nominal landmark can miss the actual skin or shoe. A
    small neighborhood accommodates rasterization and lens resampling.
    """
    h, w = mask.shape
    nearest = np.floor(np.clip(uv, [0, 0], [w - 1, h - 1])).astype(int)
    dx, dy = np.mgrid[-2:3, -2:3].reshape(2, -1)
    x = np.clip(nearest[..., 0, None] + dx, 0, w - 1)
    y = np.clip(nearest[..., 1, None] + dy, 0, h - 1)
    return (mask[y, x] == np.asarray(ids)[:, None, None]).any(axis=-1)


def _person_joints(jts, record):
    """Use the same evaluated rig landmarks for ID checks and pose export."""
    if record.get("kp3d"):
        jts = jts.copy()
        for name, xyz in record["kp3d"].items():
            jts[J[name]] = xyz
    return jts


def _person_record(view, k, pm, gt, meta, footwork):
    fi, masks, rect = view.index, view.masks, view.scorebug
    r = view.ray(f"person_{pm['pid']}")
    jts = _person_joints(gt["joints"][fi, k], r)
    uv, z = view.project(jts)
    is_holder, action_raw = (footwork.holder == pm["pid"]), meta["action_labels"][fi][k]
    o = dict(
        track_id=pm["pid"], category="player" if pm["kind"] == "player" else "referee",
        team=pm["team"] if pm["team"] is not None else -1, jersey_number=pm["number"], role=pm["role"],
        height_m=round(pm["height"], 3), court_xy=rounded(gt["pos"][fi, k], 3), velocity_xy=rounded(gt["vel"][fi, k], 3),
        yaw=round(float(gt["yaw"][fi, k]), 4), airborne=bool(gt["airborne"][fi, k]),
        action_raw=action_raw, movement=meta["loco_labels"][fi][k], has_ball=int(gt["ball_holder"][fi]) == pm["pid"],
        gather_frame=footwork.gather if is_holder and footwork.gather >= 0 else None,
        pivot_foot=("l", "r")[footwork.pivot] if is_holder and footwork.pivot >= 0 else None,
        steps_since_gather=footwork.steps if is_holder else 0, action=ACTION_MAP.get(action_raw),
    )
    for key in ("build", "hand", "left_handed"):
        if key in pm:
            o[key] = pm[key]
    for key in ("foot_contact", "hand_contact"):
        if key in gt:
            o[key] = gt[key][fi, k].tolist()
    if "guarding_pid" in gt:
        mark = int(gt["guarding_pid"][fi, k])
        o["guarding_pid"] = mark if mark >= 0 else None
    on_screen = (z > 0) & (uv >= 0).all(1) & (uv < [view.width, view.height]).all(1)
    in_view = bool(r.get("in_view", False)) if r else bool(on_screen.any())
    bx = r["bbox_amodal"] if r.get("bbox_amodal") else [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
    o.update(in_view=in_view, bbox_amodal=rounded(bx), bbox=rounded(view.clip(bx)),
             truncation=round(float(r.get("truncation", 0.0)), 3),
             occlusion=round(float(r.get("occlusion", 0.0)), 3),
             depth_m=round(float(r.get("depth", float(np.median(z)))), 3))
    if masks is not None:
        vid = pm["pid"] + 1
        npx = int(masks.counts[vid])
        o["visible_pixels"] = npx
        if masks.removed is not None and masks.removed[vid]:
            o["occlusion"] = round(1.0 - (1.0 - o["occlusion"]) * (npx / (npx + masks.removed[vid])), 3)
        if npx:
            o["bbox_visible"] = [float(v) for v in masks.bboxes[vid]]
    vis = np.where(on_screen, r.get("kp_vis", 2), 0)
    if masks is not None and masks.support is not None:
        vis[(vis == 2) & ~masks.support[k]] = 1
    if rect:
        vis = [1 if v == 2 and rect[0] <= x < rect[2] and rect[1] <= y < rect[3] else v for v, (x, y) in zip(vis, uv)]
        if masks is None and _covered(o["bbox"], rect):
            o.update(occlusion=1.0, visible_pixels=0)
    o.update(keypoints_3d=jts.ravel().tolist(),
             keypoints_2d=uv.ravel().tolist(),
             keypoints_vis=[int(v) for v in vis])
    fwd = np.cross(jts[J["l_shoulder"]] - jts[J["r_shoulder"]], jts[J["neck"]] - jts[J["spine"]])
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    vdir = view.position - jts[J["chest"]]
    cosv = float(np.dot(fwd, vdir / max(float(np.linalg.norm(vdir)), 1e-9)))
    side = "front" if cosv > 0.35 else ("back" if cosv < -0.35 else "side")
    torso_vis = sum(1 for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip") if vis[J[n]] == 2)
    o["jersey_side"] = side
    o["jersey_visible"] = bool(pm["kind"] == "player" and in_view and side != "side" and torso_vis >= 3
                               and abs(uv[J["neck"], 1] - uv[J["pelvis"], 1]) >= 18 and o["occlusion"] < 0.5)
    return o


def _ball_record(view, gt, meta, court):
    fi, K, coeffs, W, H, rect = view.index, view.K, view.coeffs, view.width, view.height, view.scorebug
    bp = gt["ball_pos"][fi]
    pinball, bz = project(K, view.R, view.t, bp[None])
    buv = distort_pixels(K, pinball, coeffs)
    rpx = float(K[0, 0] * court.ball_radius / max(bz[0], 1e-6))
    r = view.ray("ball")
    box, expected = _ball_outline(K, pinball[0], rpx, coeffs if bz[0] > 0 else None)
    in_frame = bool(bz[0] > 0 and _overlap(box, [0, 0, W, H]))
    if coeffs is not None:
        rpx = math.sqrt(expected / math.pi)
    bvis_px = int(view.masks.counts[INST_VALUES["ball"]]) if view.masks is not None else None
    vis_frac = float(min(1.0, (bvis_px / max(expected, 1.0)) if bvis_px is not None else (1 - r.get("occlusion", 0.0))))
    if view.masks is None and rect and _overlap(box, rect):
        x0, y0, x1, y1 = box
        yy, xx = np.ogrid[max(rect[1], math.floor(y0)):min(rect[3], math.ceil(y1)),
                          max(rect[0], math.floor(x0)):min(rect[2], math.ceil(x1))]
        covered = (((xx + 0.5 - buv[0, 0]) / max((x1 - x0) / 2, 1e-9)) ** 2
                   + ((yy + 0.5 - buv[0, 1]) / max((y1 - y0) / 2, 1e-9)) ** 2 <= 1).sum()
        vis_frac *= 0.0 if _covered(box, rect) else max(0.0, 1.0 - covered / max(expected, 1.0))
    if fi > 0 and meta["render"].get("motion_blur"):
        puv, _ = view.project(gt["ball_pos"][fi - 1][None])
        blur_px = float(np.linalg.norm(buv[0] - puv[0])) * meta["render"].get("shutter", 0.35)
    else:
        blur_px = 0.0
    vc = 0 if not in_frame else (3 if vis_frac < 0.1 else (2 if vis_frac < 0.5 or blur_px > 2.5 * rpx or rpx < 2.0 else 1))
    ball = dict(
        category="ball", track_id=100, xyz=bp.tolist(), velocity=rounded(gt["ball_vel"][fi], 3),
        uv=buv[0].tolist(), radius_px=round(rpx, 2), depth_m=round(float(bz[0]), 3),
        in_frame=in_frame, visible_fraction=round(vis_frac, 3),
        visibility=int(vc in (1, 2) and 0 <= buv[0, 0] < W and 0 <= buv[0, 1] < H), tracknet_vc=vc,
        blur_px=round(blur_px, 2), state=meta["ball_state"][fi], holder=int(gt["ball_holder"][fi]),
        bbox=rounded(view.clip(box)), bbox_amodal=rounded(box),
    )
    if bvis_px is not None:
        ball["visible_pixels"] = bvis_px
        if bvis_px:
            ball["bbox_visible"] = list(view.masks.bboxes[INST_VALUES["ball"]])
    return ball


def _court_kp_set(view, xyz, samples):
    """Court landmark pixels + COCO visibility. `samples` = instance-mask values at the landmark pixels (or None).

    Floor landmarks (z = 0) are visible (2) only where the mask shows floor; anything else covering them (person,
    ball, hoop, unlabelled scenery) makes them occluded (1). Raised landmarks (rims, backboard corners) are
    occluded only by people and the ball."""
    uv, z = view.project(xyz)
    W, H, rect, vs = view.width, view.height, view.scorebug, []
    for i in range(len(xyz)):
        x, y = uv[i]
        if z[i] <= 0 or not (0 <= x < W and 0 <= y < H):
            vs.append(0)
        elif rect and rect[0] <= x < rect[2] and rect[1] <= y < rect[3]:
            vs.append(1)
        elif samples is not None:
            v = int(samples[i])
            if abs(float(xyz[i][2])) < 1e-6:
                vs.append(2 if v == INST_VALUES["floor"] else 1)
            else:
                vs.append(1 if (1 <= v <= 100) or v == INST_VALUES["ball"] else 2)
        else:
            vs.append(2)
    return uv, vs


def _hoop_records(view, measurable):
    """Rim and backboard boxes. `measurable` holds the parts that show in the clip's ID masks at all."""
    records = []
    for key in _HOOP_PARTS:
        if not (r := view.ray(key)) or not r.get("in_view"):
            continue
        category, side = key.split("_")
        record = dict(category=category, side=side, bbox=rounded(view.clip(r["bbox_amodal"])), bbox_amodal=rounded(r["bbox_amodal"]),
                      occlusion=round(float(r.get("occlusion", 0)), 3), truncation=round(float(r.get("truncation", 0)), 3))
        if view.masks is not None and key in measurable:
            record["visible_pixels"] = pixels = int(view.masks.counts[INST_VALUES[key]])
            if pixels:
                record["bbox_visible"] = [float(v) for v in view.masks.bboxes[INST_VALUES[key]]]
        records.append(record)
    return records


# --------------------------------------------------------------------------- Clip inputs
_HOOP_PARTS = ("rim_L", "rim_R", "backboard_L", "backboard_R")


def _load_ground_truth(clip_dir, meta, rendered):
    gt = read_world_view(clip_dir, meta, rendered=rendered)
    if gt is not None:
        return gt, rendered and "dist_coeffs" in gt
    # Legacy and manually edited simulation-only clips may provide only gt.npz.
    with np.load(os.path.join(clip_dir, "gt.npz")) as archive:
        required = [k for k in ARRAY_NAMES if FIELDS[k].since_v1]
        required += ["cam_K", "cam_R", "cam_t", "cam_pos", "cam_f", "cam_sensor", "cam_shot"]
        optional = [k for k in (*ARRAY_NAMES, "dist_coeffs") if k in archive]
        return {k: archive[k] for k in dict.fromkeys((*required, *optional))}, False


def _load_optional(path, enabled):
    return json.loads(Path(path).read_text()) if enabled and os.path.isfile(path) else None


def _scorebug_rects(post, frames, width, height):
    """The image area that the scorebug covers in each frame, or None where it is not drawn."""
    if rect := post.get("scorebug_rect"):
        last = int("scorebug_fields" not in post)
        rect = [int(v) for v in _clip_box([*rect[:2], rect[2] + last, rect[3] + last], width, height)]
    return [None if ("scorebug_fields" in post and str(fi) not in post["scorebug_fields"])
            else post.get("scorebug_rects", {}).get(str(fi), rect) for fi in range(frames)]


def _decode_masks(store, gt, people, landmarks, id_colors, rays, rects, keep):
    """Decode every ID frame, sampling the masks where the joints and court landmarks project."""
    def camera(fi):
        return gt["cam_K"][fi], gt["cam_R"][fi], gt["cam_t"][fi]

    def landmark_pixels(fi):
        coeffs = gt["dist_coeffs"][fi] if "dist_coeffs" in gt and np.any(gt["dist_coeffs"][fi]) else None
        return project(*camera(fi), landmarks, coeffs)[0]

    def joint_support(fi, mask):
        joints = np.stack([_person_joints(gt["joints"][fi, k], rays[fi].get(f"person_{pm['pid']}", {}))
                           for k, pm in enumerate(people)])
        coeffs = gt["dist_coeffs"][fi] if "dist_coeffs" in gt else None
        uv, _ = project(*camera(fi), joints.reshape(-1, 3), coeffs)
        return _joint_support(mask, uv.reshape(len(people), -1, 2), [pm["pid"] + 1 for pm in people])

    ids = [pm["pid"] + 1 for pm in people] + [INST_VALUES[k] for k in ("ball", *_HOOP_PARTS)]
    return store.decode_all(len(rects), _instance_palette(id_colors), gt, rects, ids, keep_in_cache=keep,
                            sample_points=landmark_pixels, sample_people=joint_support if people else None, rle_ids=ids)


def _footwork(gt, fi, holder, tracker):
    """The recorded footwork state, or the tracker's for clips saved before it was recorded."""
    if "held_footwork" in gt:
        return _Footwork(holder, *map(int, gt["held_footwork"][fi]))
    contacts = gt["foot_contact"][fi, holder] if holder >= 0 and "foot_contact" in gt else ()
    tracker.update(holder if holder >= 0 else None, contacts, fi)
    return _Footwork(holder, tracker.start, tracker.pivot, int(tracker.steps))


def _camera_record(view, gt, meta):
    fi = view.index
    return dict(
        dist_coeffs=view.coeffs.tolist() if view.coeffs is not None else [0.0] * 5,
        K=view.K.ravel().tolist(), R=view.R.ravel().tolist(), t=view.t.tolist(), position=view.position.tolist(),
        f_mm=round(float(gt["cam_f"][fi]), 3), sensor_w_mm=float(gt["cam_sensor"][fi]),
        H_floor_to_image=rounded(floor_homography(view.K, view.R, view.t).ravel(), 6),
        shot_id=int(gt["cam_shot"][fi]), kind=meta["camera_kind_per_frame"][fi],
    )


def _game_record(fi, gt, meta):
    game = dict(
        possession_team=int(gt["possession"][fi]), ball_holder=int(gt["ball_holder"][fi]),
        ball_state=meta["ball_state"][fi], dead_ball=bool(gt["dead"][fi]),
        camera_cut=bool(gt["cut"][fi] or (fi > 0 and gt["cam_shot"][fi] != gt["cam_shot"][fi - 1])),
        score=meta["score"][fi],
    )
    for field in ("game_clock", "shot_clock", "paused"):
        if field in gt:
            game[field] = gt[field][fi].item()
    if "buzzer_remaining" in meta:
        game["buzzer_remaining"] = meta["buzzer_remaining"][fi]
    return game


def _clip_record(clip_dir, meta, court, rf, ext, overscanned, last_time):
    """The `clip.json` header that every frame record relies on."""
    defense, config = meta["defense"], meta.get("clip_config", {})
    clip = dict(
        teams=meta.get("teams", []), clip_id=os.path.basename(os.path.normpath(clip_dir)),
        width=meta["width"], height=meta["height"], fps=meta["fps"], n_frames=meta["n_frames"], court=court.to_dict(),
        court_kp_roboflow33_names=[n for n, _ in rf], court_kp_extended_names=[n for n, _ in ext],
        court_kp_extended_xyz=rounded(np.stack([p for _, p in ext]).ravel(), 4),
        court_kp_roboflow33_xyz=rounded(np.stack([p for _, p in rf]).ravel(), 4),
        skeleton_joints=list(J.keys()), coco17_index=COCO17_IDX, halpe26_index=HALPE26_IDX,
        home_team=next((team["team"] for team in meta.get("teams", []) if team.get("home")), 0),
        people=meta["people_meta"], events=meta["events"], camera_type=meta["camera"], environment=meta["env"]["type"],
        scene=dict(env=meta["env"], hoop=meta["hoop"], ball=meta["ball"], court_style=meta["court_style"], render=meta["render"]),
        seed=meta["seed"], start=meta["start"], defense=defense,
        world_frame="origin centre court on the floor; +x toward right basket; +y toward far sideline; +z up; metres",
        camera_convention="OpenCV: X_cam = R @ X_world + t; K pinhole with optional OpenCV radial dist_coeffs; pixel (0,0) = top-left corner of the top-left pixel",
        instance_mask_values=dict(person="track_id + 1", **INST_VALUES),
        defense_scheme=meta.get("defense_scheme", "zone_23" if defense == "zone" else defense),
    )
    if overscanned:
        clip["lens_overscan"] = True
    if split := config.get("split"):
        clip["split"] = split
    if "world_version" in meta:
        clip["world_version"] = meta["world_version"]
    if len(config.get("cameras") or []) > 1:
        clip.update(clip_id=f"{Path(clip_dir).resolve().parent.parent.name}_{meta['camera']}",
                    synchronized_cameras=config["cameras"])
    if "selection" in meta and not after_last_sample(meta["selection"], meta.get("clock", {}), last_time):
        clip["selection"] = meta["selection"]
    return clip


def build_master(clip_dir, rendered: bool = True, *, inst_cache: dict | None = None,
                 mask_store: InstanceMaskStore | None = None, id_pass: bool = True):
    """Build the clip header and one record per frame, from which every export format is written."""
    meta = read_scene(clip_dir)
    gt, overscanned = _load_ground_truth(clip_dir, meta, rendered)
    render_labels = _load_optional(os.path.join(clip_dir, "render_labels.json"), rendered)
    post = _load_optional(os.path.join(clip_dir, "frames", ".post.json"), rendered) or {}
    court = get_court(meta["court"], meta.get("hoop", {}).get("board_shape", "rect"))
    W, H, T, people = meta["width"], meta["height"], meta["n_frames"], meta["people_meta"]
    # Earlier Rim scenes saved null for unnumbered officials. Normalize only
    # the in-memory labels, after validating the original world metadata.
    for person in people:
        if person["kind"] == "referee" and person["number"] is None:
            person["number"] = -1

    ext, rf = court.keypoints(), court.roboflow33()
    rf_xyz, ext_xyz = (np.stack([p for _, p in points]) for points in (rf, ext))
    last_time = (T - 1) / meta["fps"]
    events_by_frame = [[] for _ in range(T)]
    for event in meta["events"]:
        if after_last_sample(event, meta.get("clock", {}), last_time):
            event["observed"] = False
        if 0 <= event["frame"] < T:
            events_by_frame[event["frame"]].append(event)

    traced = {int(f.get("frame", i)): f for i, f in enumerate((render_labels or {}).get("frames", ()))}
    rays = [traced.get(fi, {}).get("objects", {}) for fi in range(T)]
    rects = _scorebug_rects(post, T, W, H)
    masks = [None] * T
    if render_labels is not None and id_pass:
        store = mask_store or InstanceMaskStore(clip_dir, cache=inst_cache)
        masks = _decode_masks(store, gt, people, np.concatenate([rf_xyz, ext_xyz]), render_labels["id_colors"],
                              rays, rects, inst_cache is not None)
    # Hoop parts that never show in the ID mask (glass backboards are excluded from the ID pass) cannot be measured:
    # they keep amodal boxes and get no `visible_pixels`, instead of reading as "fully hidden".
    measurable = {key for key in _HOOP_PARTS if any(m is not None and m.counts[INST_VALUES[key]] for m in masks)}

    tracker, out = GatherTracker(), []
    for fi in range(T):
        coeffs = gt["dist_coeffs"][fi] if "dist_coeffs" in gt and np.any(gt["dist_coeffs"][fi]) else None
        view = _FrameView(fi, gt["cam_K"][fi], gt["cam_R"][fi], gt["cam_t"][fi], gt["cam_pos"][fi], coeffs, W, H,
                          scorebug=rects[fi], rays=rays[fi], masks=masks[fi])
        rec = dict(frame=fi, image=f"frames/rgb_{fi + 1:04d}.jpg", time=fi / meta["fps"],
                   camera=_camera_record(view, gt, meta), game=_game_record(fi, gt, meta),
                   events=events_by_frame[fi], objects=[])
        if view.scorebug:
            rec["scorebug"] = dict(rect=view.scorebug, fields=post.get("scorebug_fields", {}).get(str(fi), []))
        holder = rec["game"]["ball_holder"] if rec["game"]["ball_state"] == "held" else -1
        footwork = _footwork(gt, fi, holder, tracker)
        rec["objects"] = [_person_record(view, k, pm, gt, meta, footwork) for k, pm in enumerate(people)]
        rec["ignore_regions"] = _ignore_regions(view, traced.get(fi, {}).get("sideline_people", []), rec["objects"])
        rec["ball"] = _ball_record(view, gt, meta, court)
        rec["hoops"] = _hoop_records(view, measurable)
        samples = (None, None) if view.masks is None else np.split(view.masks.samples, [len(rf_xyz)])
        for name, xyz, values in zip(("court_kp_roboflow33", "court_kp_extended"), (rf_xyz, ext_xyz), samples):
            uv, vs = _court_kp_set(view, xyz, values)
            rec[name] = dict(xy=rounded(uv.ravel(), 2), vis=vs)
        out.append(rec)

    replay = meta.get("replay_metadata", {})
    _interactions(out, gt.get("contest_targets"), gt.get("pass_target"),
                  replay.get("interaction_state"), replay.get("interaction_opening", ()))
    return _clip_record(clip_dir, meta, court, rf, ext, overscanned, last_time), out


def write_master(clip_dir, clip, frames) -> None:
    d = os.path.join(clip_dir, "labels")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "clip.json"), "w") as f:
        json.dump(clip, f)
    with open(os.path.join(d, "master.jsonl"), "w") as f:
        for r in frames:
            f.write(json.dumps(r) + "\n")
