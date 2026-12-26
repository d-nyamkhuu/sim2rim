"""Replace a prepared clip's camera with a matched close camera: fixed position relative to the gather and drive
direction (ahead of the gather, off to one side), panning to follow the shooter, focal length keeping them the same
size. Same relative placement in every clip given, so before/after views line up. Picks the side with no occluders.

usage: python euro_camera.py <repo> <clip> [<clip> ...]   (backs up gt.npz to gt_orig.npz once)
"""
import json, os, shutil, sys
import numpy as np

repo, clips = sys.argv[1], sys.argv[2:]
sys.path.insert(0, repo)
from sim2rim.core.skeleton import J  # noqa: E402
from sim2rim.clip import Clip  # noqa: E402
from sim2rim.world import CAMERA_FIELDS  # noqa: E402
from sim2rim.core.court import get_court  # noqa: E402
from sim2rim.camera import intrinsics, look_rotation, opencv_extrinsics  # noqa: E402

AHEAD, SIDE, CAM_Z, FRAME_H = 2.6, 6.5, 1.35, 3.3


def info(clip):
    src = f"{clip}/gt_orig.npz" if os.path.exists(f"{clip}/gt_orig.npz") else f"{clip}/gt.npz"
    g = dict(np.load(src)); s = json.load(open(f"{clip}/scene.json"))
    st = next(e for e in s["events"] if e["type"] == "shot_start"); h, f0 = st["player"], st["frame"]
    pel = g["joints"][:, h, J["pelvis"]].astype(float)
    court = get_court(s["court"]); rim = min((court.rim_center(sd)[:2] for sd in (-1, 1)), key=lambda r: np.linalg.norm(r - pel[f0, :2]))
    fwd = (rim - pel[f0, :2]) / np.linalg.norm(rim - pel[f0, :2]); lat = np.array([-fwd[1], fwd[0]])
    return dict(g=g, s=s, h=h, f0=f0, pel=pel, fwd=fwd, lat=lat, src=src)


def cam_pos(c, pl):
    side, ahead, dist, z = pl
    o = c["pel"][c["f0"], :2]
    return np.r_[o + ahead * c["fwd"] + side * dist * c["lat"], z]


from sim2rim.core.skeleton import BONES  # noqa: E402


def occlusion(c, pl):
    """Mean fraction of the shooter's joints hidden behind nearer people's limbs (capsule r=0.14 m), and the closest
    approach of anyone to the camera."""
    cp = cam_pos(c, pl); jt = c["g"]["joints"].astype(float); fr = range(max(c["f0"] - 10, 0), min(c["f0"] + 38, len(jt)))
    hid, near = [], 9.0
    bi = np.array([[J[a] if isinstance(a, str) else a for a in bn[:2]] for bn in BONES])
    for f in fr:
        tgt = c["pel"][f]; fw = (tgt - cp) / np.linalg.norm(tgt - cp)
        r = np.cross(fw, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, fw)
        def proj(X):
            q = X - cp; z = q @ fw
            return np.stack([q @ r / z, q @ u / z], -1), z
        sh, zs = proj(jt[f, c["h"]]); occ = np.zeros(len(sh), bool)
        for p in range(jt.shape[1]):
            if p == c["h"]:
                continue
            near = min(near, float(np.linalg.norm(jt[f, p, J["pelvis"], :2] - cp[:2])))
            pp, zp = proj(jt[f, p])
            if (zp <= 0.2).any() or zp.mean() > zs.mean() - 0.2:
                continue
            a, b = pp[bi[:, 0]], pp[bi[:, 1]]; rad = 0.14 / np.minimum(zp[bi[:, 0]], zp[bi[:, 1]])
            ab = b - a; t = np.clip(((sh[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-9)[None], 0, 1)
            d = np.linalg.norm(sh[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1)
            occ |= (d < rad[None]).any(1)
        hid.append(occ.mean())
    return float(np.mean(hid)), float(np.max(hid)), near


def smooth(x, k=6):
    pad = np.pad(x, ((k, k), (0, 0)), mode="edge"); w = np.hanning(2 * k + 3)[1:-1]; w /= w.sum()
    return np.stack([np.convolve(pad[:, i], w, mode="valid") for i in range(x.shape[1])], 1)


cs = [info(c) for c in clips]
score = {}
for side in (1, -1):
    for ahead in (0.0, 2.5, 5.0):
        for dist in (5.5, 7.0):
            for z in (1.4, 2.6, 4.0):
                pl = (side, ahead, dist, z); res = [occlusion(c, pl) for c in cs]
                if min(r[2] for r in res) < 1.5:
                    continue
                score[pl] = sum(r[0] + 0.5 * r[1] for r in res) + 0.01 * abs(z - 2.6) + 0.002 * dist  # ties: slightly raised view shows the floor plants
                print(pl, "hidden mean/max", [f"{r[0]:.2f}/{r[1]:.2f}" for r in res], "closest", [round(r[2], 1) for r in res])
best = min(score, key=score.get)
print("using", best)

for clip, c in zip(clips, cs):
    if not os.path.exists(f"{clip}/gt_orig.npz"):
        shutil.copy(f"{clip}/gt.npz", f"{clip}/gt_orig.npz")
    g, s = c["g"], c["s"]; n = len(g["cam_pos"]); W, H = s["width"], s["height"]
    sensor = 36.0; cp = cam_pos(c, best)
    tgt = c["pel"].copy(); tgt[:, 2] = tgt[:, 2] * 0.55 + 0.05  # aim between pelvis and floor-ish so feet stay in frame
    tgt = smooth(tgt)
    K, R, t, Rb, F = [], [], [], [], []
    for f in range(n):
        r, u, fw = look_rotation(cp, tgt[f])
        dist = np.linalg.norm(tgt[f] - cp)
        fm = sensor * (H / W) * dist / FRAME_H
        Ro, to = opencv_extrinsics(cp, r, u, fw)
        K.append(intrinsics(fm, sensor, W, H)); R.append(Ro); t.append(to); Rb.append(np.stack([r, u, -fw], 1)); F.append(fm)
    g.update(cam_K=np.array(K), cam_R=np.array(R), cam_t=np.array(t), cam_pos=np.repeat(cp[None], n, 0),
             cam_R_blender=np.array(Rb), cam_f=np.array(F, np.float32), cam_sensor=np.full(n, sensor), cam_shot=np.zeros(n, g["cam_shot"].dtype))
    np.savez_compressed(f"{clip}/gt.npz", **g)
    view = Clip(clip)
    if view.world_path.is_file():
        world = view.load_world()
        for key in CAMERA_FIELDS:
            if key in g:
                world.arrays[f"{s['camera']}/{key}"] = g[key]
        world.save(view.world_path)
    print(clip, "camera at", np.round(cp, 2), "focal", round(min(F)), "-", round(max(F)), "mm")
