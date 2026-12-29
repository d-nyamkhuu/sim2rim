"""Training-format exporters: COCO, YOLO, MOT, TrackNet, Events, AVA, court masks, crops, cameras."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..assets.gfx import parallel_map
from ..camera import overscan_margin, project, warp_radial
from ..core.court import ROBOFLOW33_FLIP, get_court
from ..core.skeleton import COCO17_FLIP, COCO17_IDX, COCO17_NAMES, COCO17_SKELETON
from ..sim.events import EVENT_LABELS
from .master import (
    AVA_ACTIONS, DET_CLASSES, INST_VALUES, InstanceMaskStore,
    game_clock, rounded, xyxy_to_xywh, build_master, write_master,
)
from .narration import write_play_by_play


def _dump_json(path, obj, **kw) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, **kw)


def _fmt_kps(xy, vis, idx=None, norm: tuple[float, float] | None = None):
    """Serialize `(x, y, v)` keypoint triplets for COCO (raw rounded numbers) or YOLO (normalized strings)."""
    idxs = range(len(vis)) if idx is None else idx
    out, nv = [], 0
    for i in idxs:
        if v := int(vis[i]):
            x, y = float(xy[2 * i]), float(xy[2 * i + 1])
            out += ([f"{x / norm[0]:.6f}", f"{y / norm[1]:.6f}", str(v)] if norm else [round(x, 2), round(y, 2), v])
            nv += 1
        else:
            out += (["0", "0", "0"] if norm else [0, 0, 0])
    return out, nv


def _iter_visible_people(frame: dict, min_size: float = 2.0):
    for o in frame["objects"]:
        if o["in_view"] and o.get("visible_pixels") != 0:
            x0, y0, x1, y1 = o.get("bbox_visible") or o["bbox"]
            if x1 - x0 >= min_size and y1 - y0 >= min_size:
                yield o, x0, y0, x1, y1


def write_coco(clip_dir, clip, frames, with_masks=True, *, inst_cache=None, mask_store: InstanceMaskStore | None = None):
    d = os.path.join(clip_dir, "labels", "coco")
    os.makedirs(d, exist_ok=True)
    W, H = clip["width"], clip["height"]
    cats = [
        dict(id=1, name="player", supercategory="person", keypoints=COCO17_NAMES, skeleton=COCO17_SKELETON),
        dict(id=2, name="referee", supercategory="person", keypoints=COCO17_NAMES, skeleton=COCO17_SKELETON),
        dict(id=3, name="ball", supercategory="object"),
        dict(id=4, name="rim", supercategory="object"),
        dict(id=5, name="backboard", supercategory="object"),
    ]
    store = mask_store or InstanceMaskStore(clip_dir, cache=inst_cache)
    images, anns, court_anns, aid = [], [], [], 1
    for r in frames:
        img_id = r["frame"] + 1
        images.append(dict(id=img_id, file_name=r["image"], width=W, height=H,
                           frame_index=r["frame"], video_id=clip["clip_id"], camera=r["camera"]))
        has_masks = with_masks and (img_id in store.rles or store.get(img_id) is not None)

        for o, x0, y0, x1, y1 in _iter_visible_people(r):
            w, h = x1 - x0, y1 - y0
            kp, nk = _fmt_kps(o["keypoints_2d"], o["keypoints_vis"], COCO17_IDX)
            a = dict(id=aid, image_id=img_id, category_id=1 if o["category"] == "player" else 2,
                     bbox=rounded([x0, y0, w, h]), area=float(o.get("visible_pixels", w * h)), iscrowd=0,
                     keypoints=kp, num_keypoints=nk, track_id=o["track_id"], team=o["team"],
                     jersey_number=o["jersey_number"], jersey_visible=o["jersey_visible"], occlusion=o["occlusion"],
                     truncation=o["truncation"], bbox_amodal=xyxy_to_xywh(o["bbox_amodal"]),
                     action=o["action"], movement=o["movement"], has_ball=o["has_ball"])
            if has_masks and (seg := store.rle(img_id, o["track_id"] + 1, o.get("bbox_visible"))) is not None:
                a["segmentation"] = seg
            anns.append(a)
            aid += 1

        b = r["ball"]
        if b["in_frame"] and b["visible_fraction"] > 0.02:
            x, y, w, h = xyxy_to_xywh(b.get("bbox_visible", b["bbox"]))
            if w > 0 and h > 0:
                a = dict(id=aid, image_id=img_id, category_id=3, bbox=rounded([x, y, w, h]), area=float(w * h),
                         iscrowd=0, track_id=100, visible_fraction=b["visible_fraction"], state=b["state"])
                if has_masks and (seg := store.rle(img_id, INST_VALUES["ball"], b.get("bbox_visible"))) is not None:
                    a["segmentation"] = seg
                anns.append(a)
                aid += 1

        for hp in r["hoops"]:
            if hp.get("visible_pixels") == 0:
                continue  # hidden behind a player / out of the visible raster: not detectable in this frame
            x, y, w, h = xyxy_to_xywh(hp.get("bbox_visible") or hp["bbox"])
            if w >= 2 and h >= 2:
                a = dict(id=aid, image_id=img_id, category_id=4 if hp["category"] == "rim" else 5,
                         bbox=rounded([x, y, w, h]), area=float(w * h), iscrowd=0, side=hp["side"], occlusion=hp["occlusion"])
                # Glass boards never reach the ID pass. They keep a box without a mask.
                if has_masks and hp.get("bbox_visible") and (seg := store.rle(
                        img_id, INST_VALUES[f"{hp['category']}_{hp['side']}"], hp["bbox_visible"])) is not None:
                    a.update(segmentation=seg, area=float(hp["visible_pixels"]))
                anns.append(a)
                aid += 1

        for region in r.get("ignore_regions", []):
            x, y, w, h = xyxy_to_xywh(region["bbox"])
            counts = [x * H + y, h] + [H - h, h] * (w - 1)
            if tail := (W - x - w) * H + H - y - h:
                counts.append(tail)
            anns.append(dict(id=aid, image_id=img_id, category_id=1, iscrowd=1, num_keypoints=0, keypoints=[0] * 51,
                             bbox=rounded([x, y, w, h]), area=w * h, segmentation=dict(size=[H, W], counts=counts),
                             ignore_category=region["category"]))
            aid += 1

        ck = r["court_kp_roboflow33"]
        kp, nv = _fmt_kps(ck["xy"], ck["vis"])
        if nv >= 1:
            pts, vis = np.asarray(ck["xy"]).reshape(-1, 2), np.asarray(ck["vis"])
            vv = pts[vis > 0]
            (x0, y0), (x1, y1) = vv.min(0), vv.max(0)
            court_anns.append(dict(id=len(court_anns) + 1, image_id=img_id, category_id=1,
                                   bbox=rounded([x0, y0, x1 - x0, y1 - y0]), area=float((x1 - x0) * (y1 - y0)),
                                   iscrowd=0, keypoints=kp, num_keypoints=nv))

    info = dict(description="sim2rim synthetic basketball", version="0.1", clip=clip["clip_id"])
    _dump_json(os.path.join(d, "instances_keypoints.json"), dict(info=info, images=images, annotations=anns, categories=cats))
    _dump_json(os.path.join(d, "court_keypoints.json"),
               dict(info=info, images=[dict(i, camera=None) for i in images], annotations=court_anns,
                    categories=[dict(id=1, name="court", supercategory="court",
                                     keypoints=clip["court_kp_roboflow33_names"], skeleton=[])]))


def write_yolo(clip_dir, clip, frames) -> None:
    W, H, base = clip["width"], clip["height"], os.path.join(clip_dir, "labels", "yolo")
    for sub in ("detect", "pose", "court"):
        os.makedirs(os.path.join(base, sub, "labels"), exist_ok=True)
        img_dir = os.path.join(base, sub, "images")
        if os.path.islink(img_dir):
            os.unlink(img_dir)  # older exports linked the whole folder
        os.makedirs(img_dir, exist_ok=True)
        for r in frames:
            link = os.path.join(img_dir, os.path.basename(r["image"]))
            if not os.path.lexists(link):
                os.symlink(os.path.relpath(os.path.join(clip_dir, r["image"]), img_dir), link)

    ybox = lambda c, x0, y0, x1, y1: f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
    for r in frames:
        name, det, pose = f"rgb_{r['frame'] + 1:04d}.txt", [], []
        for o, x0, y0, x1, y1 in _iter_visible_people(r):
            box_str = ybox(0 if o["category"] == "player" else 1, x0, y0, x1, y1)
            det.append(box_str)
            pose.append(box_str + " " + " ".join(_fmt_kps(o["keypoints_2d"], o["keypoints_vis"], COCO17_IDX, (W, H))[0]))
        b = r["ball"]
        if b["in_frame"] and b["visible_fraction"] > 0.05:
            x0, y0, x1, y1 = b.get("bbox_visible", b["bbox"])
            if x1 - x0 > 0.5 and y1 - y0 > 0.5:
                det.append(ybox(2, x0, y0, x1, y1))
        for hp in r["hoops"]:
            if hp.get("visible_pixels") == 0:
                continue
            x0, y0, x1, y1 = hp.get("bbox_visible") or hp["bbox"]
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                det.append(ybox(3 if hp["category"] == "rim" else 4, x0, y0, x1, y1))

        ck = r["court_kp_roboflow33"]
        ks, nv = _fmt_kps(ck["xy"], ck["vis"], norm=(W, H))
        court_txt = ""
        if nv >= 4:
            pts, vis = np.asarray(ck["xy"]).reshape(-1, 2), np.asarray(ck["vis"])
            vv = np.clip(pts[vis > 0], [0, 0], [W, H])
            court_txt = ybox(0, *vv.min(0), *vv.max(0)) + " " + " ".join(ks) + "\n"
        for sub, txt in (("detect", "\n".join(det) + ("\n" if det else "")),
                         ("pose", "\n".join(pose) + ("\n" if pose else "")), ("court", court_txt)):
            Path(base, sub, "labels", name).write_text(txt)

    Path(base, "detect", "data.yaml").write_text("train: images\nval: images\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(DET_CLASSES)))
    Path(base, "pose", "data.yaml").write_text(f"train: images\nval: images\nkpt_shape: [17, 3]\nflip_idx: {json.dumps(COCO17_FLIP)}\nnames:\n  0: player\n  1: referee\n")
    Path(base, "court", "data.yaml").write_text(f"train: images\nval: images\nkpt_shape: [33, 3]\nflip_idx: {json.dumps(ROBOFLOW33_FLIP)}\nnames:\n  0: court\n")


def write_mot(clip_dir, clip, frames) -> None:
    seq, base = clip["clip_id"], os.path.join(clip_dir, "labels", "mot", clip["clip_id"])
    os.makedirs(os.path.join(base, "gt"), exist_ok=True)
    link = os.path.join(base, "img1")
    if not os.path.exists(link):
        os.makedirs(link)
        for r in frames:
            os.symlink(os.path.relpath(os.path.join(clip_dir, r["image"]), link), os.path.join(link, f"{r['frame'] + 1:06d}.jpg"))
    lines, ball_lines = [], []
    for r in frames:
        f = r["frame"] + 1
        for o in r["objects"]:
            if o["in_view"]:
                x0, y0, x1, y1 = o["bbox"]
                if x1 - x0 >= 1 and y1 - y0 >= 1:
                    vis = max(0.0, 1.0 - o["occlusion"]) * (1.0 - o["truncation"])
                    lines.append(f"{f},{o['track_id'] + 1},{x0 + 1:.2f},{y0 + 1:.2f},{x1 - x0:.2f},{y1 - y0:.2f},1,{1 if o['category'] == 'player' else 2},{vis:.3f}")
        b = r["ball"]
        if b["in_frame"]:
            x0, y0, x1, y1 = b["bbox"]
            ball_lines.append(f"{f},1,{x0 + 1:.2f},{y0 + 1:.2f},{x1 - x0:.2f},{y1 - y0:.2f},1,3,{b['visible_fraction']:.3f}")
    Path(base, "gt", "gt.txt").write_text("\n".join(lines) + "\n")
    Path(base, "gt", "gt_ball.txt").write_text("\n".join(ball_lines) + "\n")
    Path(base, "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={int(round(clip['fps']))}\nseqLength={clip['n_frames']}\n"
        f"imWidth={clip['width']}\nimHeight={clip['height']}\nimExt=.jpg\n")


def write_tracknet(clip_dir, clip, frames) -> None:
    d = os.path.join(clip_dir, "labels", "tracknet")
    os.makedirs(d, exist_ok=True)
    rows = ["Frame,Visibility,X,Y"] + [
        f"{r['frame']},1,{r['ball']['uv'][0]:.2f},{r['ball']['uv'][1]:.2f}" if r["ball"]["visibility"] else f"{r['frame']},0,0,0"
        for r in frames]
    ext = ["Frame,Visibility,VC,X,Y,Radius,BlurPx,VisibleFraction,X3D,Y3D,Z3D,State,Holder"] + [
        f"{r['frame']},{b['visibility']},{b['tracknet_vc']},{b['uv'][0]:.2f},{b['uv'][1]:.2f},{b['radius_px']},{b['blur_px']},"
        f"{b['visible_fraction']},{b['xyz'][0]},{b['xyz'][1]},{b['xyz'][2]},{b['state']},{b['holder']}"
        for r in frames for b in (r["ball"],)]
    Path(d, "Label.csv").write_text("\n".join(rows) + "\n")
    Path(d, "ball_extended.csv").write_text("\n".join(ext) + "\n")


# ActivityNet names its subsets. A custom bulk split keeps its own name.
_SUBSETS = {"train": "training", "val": "validation", "valid": "validation", "test": "testing"}


def write_events(clip_dir, clip, frames) -> None:
    d = os.path.join(clip_dir, "labels", "events")
    os.makedirs(d, exist_ok=True)
    fps, vis_frames = clip["fps"], {r["frame"]: r for r in frames}
    home = clip.get("home_team", 0)
    team_name, ann = {home: "home", 1 - home: "away"}, []
    for e in clip["events"]:
        if e["type"] == "floor_bounce":
            continue
        fr = vis_frames.get(e["frame"])
        visible = "visible" if fr is not None and e.get("observed", True) else "not shown"
        if fr is not None and e.get("player") is not None:
            o = next((o for o in fr["objects"] if o["track_id"] == e["player"]), None)
            if o is not None and not o["in_view"]:
                visible = "not shown"
        ms = int(round(e["t"] * 1000))
        ann.append(dict(gameTime=game_clock(ms), label=e["type"], position=str(ms), frame=e["frame"],
                        team=team_name.get(e["team"], "not applicable"), visibility=visible, observed=e.get("observed", True),
                        player=e.get("player"), other=e.get("other"), xy=e.get("xy"), attributes=e.get("attrs", {})))
    _dump_json(os.path.join(d, "Labels-v2.json"), dict(UrlLocal=clip["clip_id"], annotations=ann, labels=EVENT_LABELS, fps=fps), indent=1)
    segs = []
    if frames:
        for k in range(len(frames[0]["objects"])):
            cur, start = None, 0
            for r in frames + [None]:
                lab, fi = (r["objects"][k]["action"], r["frame"]) if r is not None else (None, len(frames))
                if lab != cur:
                    if cur is not None:
                        segs.append(dict(label=cur, segment=[round(start / fps, 3), round(fi / fps, 3)],
                                         track_id=frames[0]["objects"][k]["track_id"], frames=[start, fi - 1]))
                    cur, start = lab, fi
    split = clip.get("split", "train")
    _dump_json(os.path.join(d, "action_segments_activitynet.json"),
               {"version": "sim2rim-0.1", "database": {clip["clip_id"]: dict(
                   duration=round(len(frames) / fps, 3), subset=_SUBSETS.get(split, split), annotations=segs, fps=fps)}})


def write_ava(clip_dir, clip, frames, stride=None) -> None:
    """AVA person-action boxes.

    `actions.csv` follows AVA v2.2 exactly: one keyframe per whole second with an integer timestamp (AVA loaders
    parse the timestamp with `int()`). The denser 5 Hz keyframes are kept in `actions_5hz.csv` (fractional seconds)."""
    d = os.path.join(clip_dir, "labels", "ava")
    os.makedirs(d, exist_ok=True)
    W, H, fps = clip["width"], clip["height"], clip["fps"]

    def rows_for(r, ts_fmt):
        out = []
        for o in r["objects"]:
            if o["in_view"] and o["bbox"][2] - o["bbox"][0] >= 2:
                x0, y0, x1, y1 = o["bbox"]
                for lab in [o["movement"]] + ([o["action"]] if o["action"] else []):
                    out.append(f"{clip['clip_id']},{ts_fmt},{x0 / W:.4f},{y0 / H:.4f},{x1 / W:.4f},{y1 / H:.4f},"
                               f"{AVA_ACTIONS.index(lab) + 1},{o['track_id']}")
        return out

    dense = [row for r in frames[::stride or max(1, int(round(fps / 5)))] for row in rows_for(r, f"{r['frame'] / fps:.3f}")]
    by_frame, per_second = {r["frame"]: r for r in frames}, []
    for sec in range(int(math.floor((len(frames) - 1) / fps)) + 1 if frames else 0):
        if (r := by_frame.get(int(round(sec * fps)))) is not None:
            per_second += rows_for(r, str(sec))
    Path(d, "actions.csv").write_text("\n".join(per_second) + "\n")
    Path(d, "actions_5hz.csv").write_text("\n".join(dense) + "\n")
    Path(d, "action_list.pbtxt").write_text("".join(
        f'label {{\n  name: "{n}"\n  label_id: {i + 1}\n  label_type: PERSON_MOVEMENT\n}}\n' for i, n in enumerate(AVA_ACTIONS)))


def write_court_masks(clip_dir, clip, frames, *, inst_cache=None, mask_store: InstanceMaskStore | None = None) -> None:
    """Court-line segmentation masks (line pixels on visible floor)."""
    d = os.path.join(clip_dir, "labels", "court_lines")
    os.makedirs(d, exist_ok=True)
    court, W, H, lines = get_court(clip["court"]["name"]), clip["width"], clip["height"], []
    for _, pts, closed, _ in court.line_polylines(arc_step_deg=1.0):
        P = np.c_[pts, np.zeros(len(pts))]
        if closed:
            P = np.vstack([P, P[:1]])
        lines.append(np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.25)))[:, None]
                                for a, b in zip(P[:-1], P[1:])]))
    all_pts = np.vstack(lines) if lines else np.zeros((0, 3))
    line_slices, off = [], 0
    for P in lines:
        line_slices.append((off, off + len(P)))
        off += len(P)
    store, floor_val = mask_store or InstanceMaskStore(clip_dir, cache=inst_cache), INST_VALUES["floor"]

    def _render_lines(cam):
        K, R, t = np.asarray(cam["K"], float).reshape(3, 3), np.asarray(cam["R"], float).reshape(3, 3), np.asarray(cam["t"], float)
        # Overscanned RGB and IDs may show lines outside the native pinhole crop.
        ox, oy = overscan_margin([K], [cam["dist_coeffs"]], W, H) if clip.get("lens_overscan") else (0, 0)
        img = np.zeros((H + 2 * oy, W + 2 * ox), np.uint8)
        if len(all_pts):
            uv_all, z_all = project(K, R, t, all_pts)
            ok_all, k00_lw = z_all > 0.3, K[0, 0] * court.line_width
            for s0, s1 in line_slices:
                ok = ok_all[s0:s1]
                if not np.any(ok):
                    continue
                uv = np.rint(uv_all[s0:s1] + [ox, oy]).astype(np.int32)
                lw = max(1, int(round(k00_lw / max(float(np.median(z_all[s0:s1][ok])), 1.0))))
                segs = [uv] if ok.all() else [uv[a:b] for a, b in zip([0, *(np.flatnonzero(~ok) + 1)], [*np.flatnonzero(~ok), s1 - s0]) if b - a > 1]
                if segs and len(segs[0]) > 1:
                    cv2.polylines(img, segs, False, 255, lw)
        return warp_radial(img, K, cam.get("dist_coeffs"), nearest=True)

    def _key(cam):
        dc = cam.get("dist_coeffs")
        return (np.asarray(cam["K"], np.float64).tobytes(), np.asarray(cam["R"], np.float64).tobytes(),
                np.asarray(cam["t"], np.float64).tobytes(), np.asarray(dc, np.float64).tobytes() if dc is not None else b"")

    def _one(pair):
        r, key = pair
        base = pose_cache[key]
        m = base.copy() if "scorebug" in r else base
        if "scorebug" in r:
            x0, y0, x1, y1 = r["scorebug"]["rect"]
            m[y0:y1, x0:x1] = 0
        img_id = r["frame"] + 1
        if (inst := store.get(img_id)) is not None:
            m = np.where(inst == floor_val, m, 0).astype(np.uint8)
        Image.fromarray(m).save(os.path.join(d, f"lines_{img_id:04d}.png"), compress_level=1)

    # Line rasters are cached per unique camera pose, but only within a bounded batch of frames: a moving camera has
    # a new pose every frame, and caching all of them would hold one full-resolution mask per frame in memory.
    batch = 64
    for b0 in range(0, len(frames), batch):
        chunk = frames[b0:b0 + batch]
        keys = [_key(r["camera"]) for r in chunk]
        uniq = {}
        for k, r in zip(keys, chunk):
            uniq.setdefault(k, r["camera"])
        pose_cache = dict(zip(uniq, parallel_map(_render_lines, list(uniq.values()))))
        parallel_map(_one, list(zip(chunk, keys)))



def write_crops(clip_dir, clip, frames, stride=5, min_h=40) -> None:
    """Player crops for re-ID / jersey-number recognition."""
    d, rows = os.path.join(clip_dir, "labels", "crops"), []
    os.makedirs(d, exist_ok=True)
    for r in frames[::stride]:
        ip = os.path.join(clip_dir, r["image"])
        if not os.path.exists(ip):
            continue
        im = None
        for o in r["objects"]:
            if o["category"] != "player" or not o["in_view"] or o["occlusion"] > 0.6 or o["truncation"] > 0.3:
                continue
            x0, y0, x1, y1 = o.get("bbox_visible") or o["bbox"]
            if y1 - y0 < min_h:
                continue
            im = im or Image.open(ip)
            name = f"{o['track_id']:04d}_c{r['camera']['shot_id']}_f{r['frame']:06d}.jpg"
            im.crop((int(x0), int(y0), int(math.ceil(x1)), int(math.ceil(y1)))).save(os.path.join(d, name), quality=92)
            rows.append(dict(file=name, track_id=o["track_id"], team=o["team"], jersey_number=o["jersey_number"],
                             jersey_visible=o["jersey_visible"], jersey_side=o["jersey_side"], frame=r["frame"], occlusion=o["occlusion"]))
    with open(os.path.join(d, "crops.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def write_cameras(clip_dir, clip, frames) -> None:
    d = os.path.join(clip_dir, "labels", "camera")
    os.makedirs(d, exist_ok=True)
    _dump_json(os.path.join(d, "cameras.json"),
               dict(convention=clip["camera_convention"], world_frame=clip["world_frame"],
                    cameras=[dict(frame=r["frame"], **r["camera"]) for r in frames]))


def export_all(clip_dir, formats=("coco", "yolo", "mot", "tracknet", "events", "ava", "court"),
               rendered=True, *, id_pass: bool = True):
    use_masks = rendered and id_pass
    store = InstanceMaskStore(clip_dir) if use_masks and ("coco" in formats or "court" in formats) else None
    clip, frames = build_master(clip_dir, rendered=rendered, mask_store=store, id_pass=id_pass)
    write_master(clip_dir, clip, frames)
    write_cameras(clip_dir, clip, frames)
    if "synchronized_cameras" in clip:
        for name, rel in (("master.jsonl", "labels/master.jsonl"), ("cameras.json", "labels/camera/cameras.json")):
            if not (link := Path(clip_dir) / name).is_symlink():
                link.symlink_to(rel)
    _write_formats(clip_dir, clip, frames, formats, rendered, use_masks, store)
    return clip, frames


def _write_formats(clip_dir, clip, frames, formats, rendered, use_masks, store):
    if "coco" in formats:
        write_coco(clip_dir, clip, frames, with_masks=use_masks, mask_store=store)
    for fmt, fn in (("yolo", write_yolo), ("mot", write_mot), ("tracknet", write_tracknet), ("events", write_events), ("ava", write_ava)):
        if fmt in formats:
            fn(clip_dir, clip, frames)
    if "events" in formats or "play_by_play" in formats:
        write_play_by_play(clip_dir, clip, frames)
    if use_masks and "court" in formats:
        write_court_masks(clip_dir, clip, frames, mask_store=store)
    if rendered and "crops" in formats:
        write_crops(clip_dir, clip, frames)


def export_from_master(clip_dir, formats, *, rendered=True, id_pass=True):
    """Add requested training formats to a completed clip, including after raw passes were pruned."""
    folder = Path(clip_dir)
    clip = json.loads((folder / "labels/clip.json").read_text())
    with (folder / "labels/master.jsonl").open() as source:
        frames = [json.loads(line) for line in source]
    if [f["frame"] for f in frames] != list(range(clip["n_frames"])):
        raise ValueError(f"Incomplete master records at {folder}")
    use_masks = rendered and id_pass and bool({"coco", "court"}.intersection(formats))
    for frame in frames:
        for actor in frame["objects"]:
            if actor["category"] == "referee" and actor["jersey_number"] is None:
                actor["jersey_number"] = -1
        if use_masks and not (mask := folder / "labels/masks" / f"inst_{frame['frame'] + 1:04d}.png").is_file():
            raise FileNotFoundError(f"Re-export requires the saved instance mask {mask}")
        if rendered and "crops" in formats and not (folder / frame["image"]).is_file():
            raise FileNotFoundError(f"Crop export requires the original RGB frame {folder / frame['image']}")
    _write_formats(folder, clip, frames, formats, rendered, use_masks, None)
