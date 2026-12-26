"""Range-of-motion check: flag body poses that a reference set of motion clips never reaches.

Each limb pose is two unit vectors in its parent's frame (mirrored to the right side, so one envelope covers both):
arm = upper arm + forearm in the chest frame; leg = thigh + shin in the pelvis frame; trunk = chest forward + up in
the pelvis frame; neck = head forward + up in the chest frame. A pose's distance to the nearest reference pose (chord
length over the 6 numbers, reported in degrees) says how far it lies outside what the reference ever does; the
coupled limits of the shoulder and hip (how far it can rotate depends on how high the arm is) come for free, which
independent per-axis limits get wrong both ways. Thresholds are calibrated on the reference itself: clips split by
variant group, each half queried against the other, p99.9 of those distances.

Readable angles (shoulder elevation / horizontal angle / humeral rotation, elbow and knee flexion, spine twist and
side bend, neck yaw) are printed beside each flag, with the nearest reference pose's values, so a flag says which
joint is off and by how much.

Build the reference envelope from local canonical joint tracks in an ignored output folder.
usage:
  python rom_check.py build <converted_dir> [--groups clip_groups.csv]       # envelope + thresholds
  python rom_check.py clip <clip_dir> [--pids 2] [--frames 150-200]          # one rendered clip (gt.npz)
  python rom_check.py sims [--seeds 4] [--dur 8]                             # scorecard jobs, worst flags per action"""

import argparse
import csv
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from sim2rim.core.skeleton import J

OUT = os.path.join("out", "_dev", "rom")
REF = os.path.join(OUT, "ref_s33.npz")
LIMBS = ("arm", "leg", "trunk", "neck")
MIRROR = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])


def _u(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _frame(left, up):
    """Orthonormal (fwd, left, up) [..., 3, 3] rows from a left-pointing and a roughly-up vector."""
    left = _u(left)
    up = _u(up - left * (up * left).sum(-1, keepdims=True))
    return np.stack([np.cross(left, up), left, up], -2)


def _in(F, v):
    return np.einsum("...ij,...j->...i", F, v)


def features(jt):
    """jt [..., 29, 3] -> {limb: [..., sides, 6]} (arm / leg: right, left mirrored; trunk / neck: 1 side)."""
    g = lambda n: jt[..., J[n], :]
    pel = _frame(g("l_hip") - g("r_hip"), g("spine") - g("pelvis"))
    che = _frame(g("l_shoulder") - g("r_shoulder"), g("neck") - g("chest"))
    hd = _frame(g("l_ear") - g("r_ear"), g("head_top") - g("neck"))
    out = {}
    arm, leg = [], []
    for s, m in (("r", 1.0), ("l", -1.0)):
        flip = np.array([1.0, m, 1.0])
        ua = _in(che, _u(g(f"{s}_elbow") - g(f"{s}_shoulder"))) * flip
        fa = _in(che, _u(g(f"{s}_wrist") - g(f"{s}_elbow"))) * flip
        arm.append(np.concatenate([ua, fa], -1))
        th = _in(pel, _u(g(f"{s}_knee") - g(f"{s}_hip"))) * flip
        sh = _in(pel, _u(g(f"{s}_ankle") - g(f"{s}_knee"))) * flip
        leg.append(np.concatenate([th, sh], -1))
    out["arm"], out["leg"] = np.stack(arm, -2), np.stack(leg, -2)
    out["trunk"] = np.concatenate([_in(pel, che[..., 0, :]), _in(pel, che[..., 2, :])], -1)[..., None, :]
    out["neck"] = np.concatenate([_in(che, hd[..., 0, :]), _in(che, hd[..., 2, :])], -1)[..., None, :]
    return out


def _twist(a, b, rest, ref):
    """Signed rotation (deg) of the distal bone b about the proximal bone a, measured from the axis `ref` carried by
    the shortest swing from `rest` onto a (singular where a points opposite `rest`)."""
    ax = np.cross(rest, a)
    s = np.linalg.norm(ax, axis=-1, keepdims=True)
    c = (a * rest).sum(-1, keepdims=True)
    k = ax / np.maximum(s, 1e-9)
    r = ref * c + np.cross(k, ref) * s + k * (k * ref).sum(-1, keepdims=True) * (1 - c)  # Rodrigues
    fp = _u(b - a * (a * b).sum(-1, keepdims=True))
    return -np.degrees(np.arctan2((np.cross(r, fp) * a).sum(-1), (r * fp).sum(-1)))


ROT_SPLIT = 100.0  # upper-arm elevation (deg) where the rotation is measured from overhead instead of hanging
DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
FWD, BACK = np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])


def readable(limb, f):
    """Named angles (deg) of feature rows f [..., 6]."""
    a, b = f[..., :3], f[..., 3:]
    d = np.degrees
    if limb == "arm":
        elev = d(np.arccos(np.clip(-a[..., 2], -1, 1)))  # 0 = hanging, 180 = straight up
        horiz = d(np.arctan2(-a[..., 1], a[..., 0]))  # 0 = forward, 90 = out to the side, >90 behind
        flex = d(np.arccos(np.clip((a * b).sum(-1), -1, 1)))  # elbow flexion
        # humeral rotation (+ = hand turned toward the belly / face), from the forearm while the elbow is bent;
        # swung from hanging below 100 deg elevation and from overhead above it, so neither singularity is used
        lo_, hi_ = _twist(a, b, DOWN, FWD), _twist(a, b, UP, BACK)
        bent = flex > 25
        return {
            "sh_elev": elev,
            "sh_horiz": horiz,
            "sh_rot": np.where(bent, np.where(elev < ROT_SPLIT, lo_, hi_), np.nan),
            "elbow": flex,
            "_rot_low": np.where(bent, lo_, np.nan),
            "_rot_high": np.where(bent, hi_, np.nan),
        }
    if limb == "leg":
        knee = d(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        rot = _twist(a, b, DOWN, BACK)
        return {
            "hip_flex": d(np.arctan2(a[..., 0], -a[..., 2])),
            "hip_abd": d(np.arctan2(-a[..., 1], np.hypot(a[..., 0], a[..., 2]))),
            "hip_rot": np.where(knee > 25, rot, np.nan),
            "knee": knee,
        }
    if limb == "trunk":
        return {
            "flex": d(np.arctan2(b[..., 0], b[..., 2])),
            "side": d(np.arctan2(-b[..., 1], b[..., 2])),
            "twist": d(np.arctan2(a[..., 1], a[..., 0])),
        }
    return {
        "pitch": d(np.arctan2(-a[..., 2], np.hypot(a[..., 0], a[..., 1]))),
        "roll": d(np.arctan2(-b[..., 1], b[..., 2])),
        "yaw": d(np.arctan2(a[..., 1], a[..., 0])),
    }


# joint limits conditioned on where the limb points: (limb, condition angles, window half-widths, checked angles).
# The arm's elevation 100 deg split (the rotation swing changes there) is a hard bin edge, not a window.
CONES = (
    ("arm", ("sh_elev", "sh_horiz"), (10.0, 15.0), ("sh_rot", "elbow")),
    ("leg", ("hip_flex", "hip_abd"), (10.0, 10.0), ("hip_rot", "knee")),
    ("trunk", ("flex", "side"), (8.0, 8.0), ("twist",)),
    ("neck", ("pitch", "roll"), (8.0, 8.0), ("yaw",)),
)
STEP = 5.0
CONE_MIN_N = 150  # fewer reference poses in the window: the direction itself is rare (the pose check covers it)
CONE_PCT = (0.1, 99.9)
CIRC = {"sh_rot", "hip_rot", "sh_horiz", "twist", "yaw"}


def _wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def _grid_axes(c):
    lo = {"sh_elev": 0, "sh_horiz": -180, "hip_flex": -90, "hip_abd": -90}.get(c, -90)
    hi = {"sh_elev": 180, "sh_horiz": 180, "hip_flex": 150, "hip_abd": 90}.get(c, 90)
    return np.arange(lo, hi + 0.1, STEP)


def build_cones(X):
    """{limb: {checked: (mu, lo, hi, n) grids over the two condition angles}} from reference features."""
    cones = {}
    for limb, conds, half, checks in CONES:
        if limb not in X:
            continue
        R = readable(limb, X[limb])
        c0, c1 = R[conds[0]], R[conds[1]]
        g0, g1 = _grid_axes(conds[0]), _grid_axes(conds[1])
        res = {}
        for ch in checks:
            v = R[ch]
            mu, lo, hi, n = (np.full((len(g0), len(g1)), np.nan) for _ in range(4))
            order = np.argsort(c0)
            c0s = c0[order]
            for i, x0 in enumerate(g0):
                a, b = np.searchsorted(c0s, [x0 - half[0], x0 + half[0]])
                idx = order[a:b]
                if limb == "arm":  # stay on one side of the swing switch
                    idx = idx[(c0[idx] < ROT_SPLIT) == (x0 < ROT_SPLIT)]
                if len(idx) < CONE_MIN_N:
                    continue
                for j, x1 in enumerate(g1):
                    dd = _wrap(c1[idx] - x1) if conds[1] in CIRC else c1[idx] - x1
                    w = v[idx[np.abs(dd) <= half[1]]]
                    w = w[np.isfinite(w)]
                    n[i, j] = len(w)
                    if len(w) < CONE_MIN_N:
                        continue
                    if ch in CIRC:
                        m = np.degrees(np.arctan2(np.sin(np.radians(w)).mean(), np.cos(np.radians(w)).mean()))
                        r = _wrap(w - m)
                    else:
                        m, r = 0.0, w
                    mu[i, j] = m
                    lo[i, j], hi[i, j] = np.percentile(r, CONE_PCT)
            res[ch] = (mu, lo, hi, n)
        cones[limb] = res
    return cones


def cone_excess(cones, limb, feat):
    """{checked angle: degrees outside the reference range at this limb direction (0 inside, nan unknown)} [...]."""
    conds = next(c for c in CONES if c[0] == limb)[1]
    R = readable(limb, feat)
    g0, g1 = _grid_axes(conds[0]), _grid_axes(conds[1])
    i = np.clip(np.round((R[conds[0]] - g0[0]) / STEP), 0, len(g0) - 1).astype(int)
    c1 = _wrap(R[conds[1]]) if conds[1] in CIRC else R[conds[1]]
    j = np.clip(np.round((c1 - g1[0]) / STEP), 0, len(g1) - 1).astype(int)
    out = {}
    for ch, (mu, lo, hi, n) in cones[limb].items():
        val = R[ch]
        if ch == "sh_rot":  # the cell's definition, not the query's
            val = np.where(g0[i] < ROT_SPLIT, R["_rot_low"], R["_rot_high"])
        v = val - mu[i, j]
        v = _wrap(v) if ch in CIRC else v
        out[ch] = np.where(np.isfinite(v) & np.isfinite(lo[i, j]), np.maximum(np.maximum(lo[i, j] - v, v - hi[i, j]), 0.0), np.nan)
    return out


def _deg(dist):
    return np.degrees(dist)


# ---------------------------------------------------------------- build
NECK_SAFE = (70.0, 45.0, 30.0)  # |yaw|, |pitch|, |roll| deg: conservative review thresholds
CONE_FLAG = 5.0  # degrees outside the reference range before a frame counts as flagged


def _save_cones(cones):
    return {f"cone|{limb}|{ch}": np.stack(v) for limb, d in cones.items() for ch, v in d.items()}


def build(converted, groups_csv=None, output=REF):
    import zlib

    grp = {}
    if groups_csv:
        with open(groups_csv, newline="") as table:
            for row in csv.DictReader(table):
                grp[row["clip"]] = row["variant_group"] or row["clip"]
    feats = {k: [] for k in LIMBS}
    fold = {k: [] for k in LIMBS}
    names = {k: [] for k in LIMBS}
    clips = []
    for fn in sorted(glob.glob(os.path.join(converted, "*.npz"))):
        clip = os.path.basename(fn)[:-4]
        with np.load(fn) as archive:
            jt = archive["joints"].astype(float)
        if jt.ndim != 3 or jt.shape[1:] != (len(J), 3) or not len(jt):
            raise ValueError(f"{clip} needs a nonempty [frames, 29, 3] joints array")
        if not np.isfinite(jt).all():
            raise ValueError(f"Nonfinite joints in {clip}")
        f = features(jt)
        h = zlib.crc32(str(grp.get(clip, clip)).encode()) & 1  # variant groups never split
        clips.append((jt, h))
        for k in LIMBS:
            x = f[k].reshape(-1, 6)
            if k in ("trunk", "neck"):  # one-sided: add the mirror image
                x = np.concatenate([x, x * MIRROR])  # (arms / legs are already mirrored to the right)
            feats[k].append(x)
            fold[k].append(np.full(len(x), h, np.int8))
            names[k] += [clip] * len(x)
    if len({h for _, h in clips}) != 2:
        raise ValueError("Need distinct reference groups in both held-out folds")
    ref, thr = {}, {"hip_abd": "sagittal_plane"}
    X, Fd = {}, {}
    for k in LIMBS:
        X[k], Fd[k] = np.concatenate(feats[k]), np.concatenate(fold[k])
        d = np.concatenate([cKDTree(X[k][Fd[k] != h]).query(X[k][Fd[k] == h])[0] for h in (0, 1)])
        thr[k] = {"p99": float(_deg(np.percentile(d, 99))), "p999": float(_deg(np.percentile(d, 99.9))), "max": float(_deg(d.max()))}
        if thr[k]["p999"] <= 1e-6:
            raise ValueError(f"Insufficient reference variation for {k}")
        ref[k] = X[k].astype(np.float32)
        ref[f"{k}_clip"] = np.array(names[k])
        print(
            f"{k:5s}: {len(X[k]):7d} reference poses, held-out NN distance p99 {thr[k]['p99']:.1f}  p99.9 "
            f"{thr[k]['p999']:.1f}  max {thr[k]['max']:.1f} deg"
        )
    # cone false-positive rate: limits from one half of the clips, flags counted on the other half
    for h in (0, 1):
        half = build_cones({k: X[k][Fd[k] != h] for k in LIMBS})
        for limb, *_ in CONES:
            ex = cone_excess(half, limb, X[limb][Fd[limb] == h])
            for ch, e in ex.items():
                known = np.isfinite(e)
                thr.setdefault("cone_fp", {}).setdefault(f"{limb}.{ch}", []).append(
                    [float((e[known] > CONE_FLAG).mean() * 100) if known.any() else None, float(known.mean() * 100)]
                )
    for key, v in thr["cone_fp"].items():
        if any(a is None for a, _ in v):
            continue
        print(f"cone {key:16s} held-out frames flagged {np.mean([a for a, _ in v]):.3f}%  (covered {np.mean([b for _, b in v]):.0f}%)")
    # per-frame false-alarm rate of the combined flags (any limb, any side, any check), same split
    rates = []
    for h in (0, 1):
        half = Envelope(
            data={"X": {k: X[k][Fd[k] != h] for k in LIMBS}, "thr": thr, "cones": build_cones({k: X[k][Fd[k] != h] for k in LIMBS})}
        )
        jts = [jt for jt, hh in clips if hh == h]
        fs = [frame_scores(half, jt) for jt in jts] + [frame_scores(half, mirror_joints(jt)) for jt in jts]
        j = np.concatenate([f["joint"] for f in fs])
        q = np.concatenate([f["pose"] for f in fs])
        rates.append([float((j > CONE_FLAG).mean()), float((q > 1).mean())])
    thr["frame_fp"] = {"joint": float(np.mean([r[0] for r in rates])), "pose": float(np.mean([r[1] for r in rates]))}
    print(
        f"held-out reference frames with any joint flag {thr['frame_fp']['joint'] * 100:.2f}%, any pose flag "
        f"{thr['frame_fp']['pose'] * 100:.2f}%"
    )
    cones = build_cones(X)
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    np.savez_compressed(output, **ref, **_save_cones(cones), _thr=np.array(json.dumps(thr)))
    print("wrote", output)


# ---------------------------------------------------------------- query
def mirror_joints(jt):
    """Left-right mirror of a joint array [..., 29, 3] (swap l_/r_ joints, flip y)."""
    from sim2rim.core.skeleton import JOINTS

    idx = [J[n.replace("l_", "#").replace("r_", "l_").replace("#", "r_")] if n[:2] in ("l_", "r_") else J[n] for n in JOINTS]
    return jt[..., idx, :] * np.array([1.0, -1.0, 1.0])


def available(path=REF):
    return os.path.exists(path)


class Envelope:
    def __init__(self, path=REF, data=None):
        if data is not None:
            self.X, self.thr, self.cones = data["X"], data["thr"], data["cones"]
            self.clip = {k: np.array([""] * len(v)) for k, v in self.X.items()}
            self.tree = {k: cKDTree(v) for k, v in self.X.items()}
            return
        with np.load(path) as z:
            self.X = {k: z[k].astype(float) for k in LIMBS}
            self.clip = {k: z[f"{k}_clip"] for k in LIMBS}
            self.thr = json.loads(str(z["_thr"]))
            self.tree = {k: cKDTree(self.X[k]) for k in LIMBS}
            self.cones = {}
            for key in z.files:
                if key.startswith("cone|"):
                    _, limb, ch = key.split("|")
                    self.cones.setdefault(limb, {})[ch] = tuple(z[key])

        # Legacy archives measured abduction against vertical alone. Re-bin the
        # saved reference features so high knee drives use matching limits.
        if self.thr.get("hip_abd") != "sagittal_plane":
            self.cones["leg"] = build_cones({"leg": self.X["leg"]})["leg"]

    def score(self, jt):
        """jt [T, 29, 3] -> {limb: dict(dist [T, sides] deg to the nearest reference pose, near [T, sides] index,
        feat [T, sides, 6], excess {angle: [T, sides] deg outside the reference range at this limb direction})}."""
        f = features(jt)
        out = {}
        for k in LIMBS:
            x = f[k]
            d, i = self.tree[k].query(x.reshape(-1, 6))
            out[k] = {
                "dist": _deg(d).reshape(x.shape[:-1]),
                "near": i.reshape(x.shape[:-1]),
                "feat": x,
                "excess": cone_excess(self.cones, k, x),
            }
        # Exempt ordinary head turns when the reference actors mostly face forward.
        n = readable("neck", out["neck"]["feat"])
        safe = (np.abs(n["yaw"]) <= NECK_SAFE[0]) & (np.abs(n["pitch"]) <= NECK_SAFE[1]) & (np.abs(n["roll"]) <= NECK_SAFE[2])
        out["neck"]["dist"] = np.where(safe, 0.0, out["neck"]["dist"])
        out["neck"]["excess"] = {c: np.where(safe, 0.0, e) for c, e in out["neck"]["excess"].items()}
        return out


def frame_scores(env, jt):
    """Worst flag per frame over all limbs, sides and checks, for jt [..., 29, 3]: joint = degrees outside the
    reference range (0 inside or unknown) and which "limb side angle"; pose = nearest-pose distance / p99.9 threshold."""
    sc = env.score(jt)
    lead = jt.shape[:-2]
    joint, jwhat = np.zeros(lead), np.full(lead, "", dtype=object)
    pose, pwhat = np.zeros(lead), np.full(lead, "", dtype=object)
    for k, r in sc.items():
        sides = r["dist"].shape[-1]
        for s in range(sides):
            side = ("right ", "left ")[s] if sides == 2 else ""
            for ch, e in r["excess"].items():
                e = np.nan_to_num(e[..., s])
                m = e > joint
                joint = np.where(m, e, joint)
                jwhat = np.where(m, f"{k} {side}{ch}", jwhat)
            q = r["dist"][..., s] / env.thr[k]["p999"]
            m = q > pose
            pose = np.where(m, q, pose)
            pwhat = np.where(m, f"{k} {side}pose", pwhat)
    return {"joint": joint, "joint_what": jwhat, "pose": pose, "pose_what": pwhat}


def _runs(mask, frames=None):
    t = 0
    while t < len(mask):
        if mask[t]:
            e = t
            while e + 1 < len(mask) and mask[e + 1] and (frames is None or frames[e + 1] == frames[e] + 1):
                e += 1
            yield t, e
            t = e + 1
        else:
            t += 1


def flags(env, jt, level="p999"):
    """Runs of frames flagged, worst frame per run: kind "joint" (an angle outside the reference range for where the
    limb points, > CONE_FLAG deg) or "pose" (whole limb pose farther than the p99.9 held-out distance from any)."""
    sc = env.score(jt)
    res = []
    for k, r in sc.items():
        sides = r["dist"].shape[1]
        for s in range(sides):
            side = ("right", "left")[s] if sides == 2 else ""
            base = {"limb": k, "side": side}
            for ch, e in r["excess"].items():
                ee = np.nan_to_num(e[:, s])
                for a, b in _runs(ee > CONE_FLAG):
                    w = a + int(np.argmax(ee[a : b + 1]))
                    res.append(
                        dict(
                            base,
                            kind="joint",
                            angle=ch,
                            start=a,
                            end=b,
                            frame=w,
                            score=float(ee[w]),
                            feat=r["feat"][w, s],
                            near=env.X[k][r["near"][w, s]],
                        )
                    )
            thr = env.thr[k][level]
            d = r["dist"][:, s]
            for a, b in _runs(d > thr):
                w = a + int(np.argmax(d[a : b + 1]))
                res.append(
                    dict(
                        base,
                        kind="pose",
                        angle="",
                        start=a,
                        end=b,
                        frame=w,
                        score=float(d[w] / thr),
                        feat=r["feat"][w, s],
                        near=env.X[k][r["near"][w, s]],
                        near_clip=str(env.clip[k][r["near"][w, s]]),
                    )
                )
    return res, sc


def describe(fl):
    a = readable(fl["limb"], fl["feat"][None])
    b = readable(fl["limb"], fl["near"][None])
    return "  ".join(
        f"{n} {float(a[n][0]):5.0f}" + ("" if fl["kind"] == "joint" else f" (near {float(b[n][0]):4.0f})")
        for n in a
        if not n.startswith("_")
    )


def _fmt(f, lo=0, pre=""):
    what = f"{f['angle']} {f['score']:4.0f} deg outside" if f["kind"] == "joint" else f"pose {f['score']:.1f}x thr"
    return f"{pre}{f['limb']:5s} {f['side']:5s} {what:26s} frames {lo + f['start']}-{lo + f['end']} worst f{lo + f['frame']}  {describe(f)}"


# ---------------------------------------------------------------- rig level (export_bodies.py dump)
TWIST_LIMIT = 90.0  # forearm turned from thumb-up neutral, deg (real pronation ~80, supination ~85)


def forearm_twist(bodies, clip=None):
    """{(pid, side): (frames [F], twist deg [F])} of the rendered rig: the hand's thumb side (pinky -> index knuckle)
    against the elbow's hinge plane, about the forearm; 0 = thumb toward the shoulder side of the elbow plane
    (thumb-up with the elbow bent), nan where the elbow is nearly straight and the hinge plane is undefined."""
    with np.load(bodies) as b:
        if clip is not None and (Path(clip) / "scene.json").exists():
            from tools.realism.rig_data import validate

            validate(clip, b)
        frames = [int(f) for f in b["frames"]]
        pids = sorted({int(k[1:].split("_")[0]) for k in b.files if k.startswith("p") and k.endswith("_posebones")})
        out = {}
        for pid in pids:
            pb = [str(x) for x in b[f"p{pid}_posebones"]]
            heads = np.stack([b[f"p{pid}_bonepos_f{f}"][:, 0] for f in frames])  # [F, bones, 3]
            for s, sg in (("r", 1.0), ("l", -1.0)):
                try:
                    sh, el, wr, ix, pk = (
                        heads[:, pb.index(n)] for n in (f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}", f"index_01_{s}", f"pinky_01_{s}")
                    )
                except ValueError:
                    continue
                up, fo = _u(el - sh), _u(wr - el)
                flex = np.degrees(np.arccos(np.clip((up * fo).sum(-1), -1, 1)))
                ref = _u(-up - fo * (-up * fo).sum(-1, keepdims=True))
                ac = ix - pk
                ac = _u(ac - fo * (ac * fo).sum(-1, keepdims=True))
                tw = np.degrees(np.arctan2((np.cross(ref, ac) * fo).sum(-1) * sg, (ref * ac).sum(-1)))
                out[(pid, ("right", "left")[s == "l"])] = (np.array(frames), np.where(flex > 25, tw, np.nan))
    return out


def rig_flags(bodies, clip=None, window=None):
    res = []
    for (pid, side), (frames, tw) in forearm_twist(bodies, clip).items():
        if window is not None:
            keep = (frames >= window[0]) & (frames <= window[1])
            frames, tw = frames[keep], tw[keep]
        ex = np.nan_to_num(np.abs(tw)) - TWIST_LIMIT
        for a, b in _runs(ex > 0, frames):
            w = a + int(np.argmax(ex[a : b + 1]))
            res.append(
                {
                    "pid": pid,
                    "kind": "rig",
                    "limb": "forearm",
                    "side": side,
                    "angle": "twist",
                    "start": int(frames[a]),
                    "end": int(frames[b]),
                    "frame": int(frames[w]),
                    "score": round(float(ex[w]), 1),
                    "text": f"p{pid} forearm {side:5s} twist {ex[w]:4.0f} deg past the {TWIST_LIMIT:.0f} deg limit  "
                    f"frames {frames[a]}-{frames[b]} worst f{frames[w]}  (turned {tw[w]:+.0f} from thumb-up)",
                }
            )
    return res


def clip_flags(clip, out_json=None, env=None):
    """Every flagged run in a prepared clip (gt.npz), all players, worst first; written to out_json if given."""
    env = env or Envelope()
    with np.load(os.path.join(clip, "gt.npz")) as g:
        jt = g["joints"].astype(float)
    res = []
    for pid in range(jt.shape[1]):
        fl, _ = flags(env, jt[:, pid])
        for f in fl:
            res.append(
                {
                    "pid": pid,
                    "kind": f["kind"],
                    "limb": f["limb"],
                    "side": f["side"],
                    "angle": f["angle"],
                    "start": f["start"],
                    "end": f["end"],
                    "frame": f["frame"],
                    "score": round(f["score"], 2),
                    "text": _fmt(f, 0, f"p{pid} "),
                }
            )
    bodies = os.path.join(clip, "bodies.npz")
    if os.path.exists(bodies):
        res += rig_flags(bodies, clip)
    res.sort(key=lambda f: ({"rig": 0, "joint": 1}.get(f["kind"], 2), -f["score"]))
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1))
    return res


def check_clip(clip, pids=None, frames=None, reference=REF):
    env = Envelope(reference)
    with np.load(os.path.join(clip, "gt.npz")) as g:
        jt = g["joints"].astype(float)
    lo, hi = frames if frames else (0, len(jt) - 1)
    if not 0 <= lo <= hi < len(jt):
        raise ValueError("Frame endpoints must fall within the clip")
    bodies = Path(clip) / "bodies.npz"
    rig = rig_flags(bodies, clip, (lo, hi)) if bodies.exists() else []
    for pid in pids if pids is not None else range(jt.shape[1]):
        if not 0 <= pid < jt.shape[1]:
            raise ValueError("Invalid player id")
        fl, _ = flags(env, jt[lo : hi + 1, pid])
        for f in sorted(rig, key=lambda f: -f["score"]):
            if f["pid"] == pid:
                print(f["text"])
        for f in sorted(fl, key=lambda f: (f["kind"], -f["score"])):
            print(_fmt(f, lo, f"p{pid} "))


# ---------------------------------------------------------------- sims
def _sim_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sim2rim.bridge import simulate
    from sim2rim.sim.events import EventNotFound

    start, seed, event, dur = job
    try:
        r = simulate(duration=dur, fps=30, seed=seed, start=start, required_event=event, max_event_attempts=3 if event else 1)
    except EventNotFound:
        return None
    fr = r["frames"]
    jt = np.stack([f["joints"] for f in fr]).astype(np.float32)
    acts = np.array([[str(a) for a in f["action"]] for f in fr])
    return {"job": job, "jt": jt, "acts": acts}


def flag_rate(counts, key):
    """Share of eligible side-frames for bilateral checks, player-frames otherwise."""
    sides = 2 if key.startswith(("arm.", "leg.")) else 1
    return counts.get(key, 0) / (sides * counts["_frames"])


def check_sims(seeds, dur, out_json, reference=REF, workers=4):
    from tools.realism.scorecard import default_jobs

    env = Envelope(reference)
    jobs = default_jobs(seeds, dur)
    per, top = {}, []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_sim_job, jobs, chunksize=1):
            if not r:
                continue
            jt, acts = r["jt"].astype(float), r["acts"]
            for pid in range(jt.shape[1]):
                fl, _ = flags(env, jt[:, pid])
                a_p = acts[:, pid]
                for a in np.unique(a_p):
                    per.setdefault(a, {}).setdefault("_frames", 0)
                    per[a]["_frames"] += int((a_p == a).sum())
                for f in fl:
                    key = f"{f['limb']}.{f['angle'] or 'pose'}"
                    for t in range(f["start"], f["end"] + 1):
                        per.setdefault(a_p[t], {}).setdefault(key, 0)
                        per[a_p[t]][key] += 1
                    top.append((f["kind"], f["score"], str(a_p[f["frame"]]), list(r["job"]), pid, f))
    keys = sorted({k for e in per.values() for k in e if k != "_frames"})
    print("\n% of an action's player-frames (per side) flagged, by joint check:\n")
    print("| action | frames | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    rows = sorted(per.items(), key=lambda kv: -sum(flag_rate(kv[1], key) for key in keys))
    for a, e in rows:
        n = max(e["_frames"], 1)
        print(f"| {a} | {n} | " + " | ".join(f"{100 * flag_rate(e, k):.1f}" if e.get(k) else "" for k in keys) + " |")
    for kind in ("joint", "pose"):
        sel = sorted((t for t in top if t[0] == kind), key=lambda t: -t[1])
        seen, n = set(), 0
        print(f"\nworst {kind} flags (one per action / joint / side):")
        for _, sc, a, job, pid, f in sel:
            key = (a, f["limb"], f["angle"], f["side"])
            if key in seen:
                continue
            seen.add(key)
            n += 1
            print(f"  {a:16s} job {job} p{pid}  " + _fmt(f))
            if n >= 30:
                break
    if out_json:
        Path(out_json).write_text(
            json.dumps(
                {
                    "per": per,
                    "top": [
                        [t[0], t[1], t[2], t[3], t[4], t[5]["limb"], t[5]["angle"], t[5]["side"], t[5]["start"], t[5]["end"], t[5]["frame"]]
                        for t in top
                    ],
                },
            )
        )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("converted")
    b.add_argument("--groups")
    c = sub.add_parser("clip")
    c.add_argument("clip")
    c.add_argument("--pids")
    c.add_argument("--frames")
    s = sub.add_parser("sims")
    s.add_argument("--seeds", type=int, default=4)
    s.add_argument("--dur", type=float, default=8.0)
    s.add_argument("--json")
    b.add_argument("--out", default=REF)
    c.add_argument("--reference", default=REF)
    s.add_argument("--reference", default=REF)
    s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.converted, a.groups, a.out)
    elif a.cmd == "clip":
        pids = [int(p) for p in a.pids.split(",")] if a.pids else None
        fr = tuple(int(x) for x in a.frames.split("-")) if a.frames else None
        check_clip(a.clip, pids, fr, a.reference)
    else:
        check_sims(a.seeds, a.dur, a.json, a.reference, a.workers)


if __name__ == "__main__":
    main()
