"""Realistic human bodies from MakeHuman CC0 data files (base mesh, macro targets, game-engine rig, weights).

Coordinate conversion: MakeHuman OBJ is y-up, decimetres, facing +z → Blender z-up, metres, facing -y:
`(x, y, z)_mh → (x, -z, y) * 0.1`. Pure numpy (no bpy/PIL).
"""
from __future__ import annotations

import gzip
import json
import os
from functools import lru_cache

import numpy as np

from ..core.paths import ASSETS_DIR, PKG_DIR

MH_DATA = os.path.join(ASSETS_DIR, "addons", "mpfb_src", "data")
LIB_DIR = os.path.join(ASSETS_DIR, "humans")
VERSION = 5
MH_ASSETS = os.path.join(ASSETS_DIR, "mh_data", "data")
BAKE_DIR = os.path.join(LIB_DIR, "_bake")


def has_base_data() -> bool:
    """Return True when the CC0 MakeHuman base mesh (`base.obj`) is unpacked locally."""
    return os.path.isfile(os.path.join(MH_DATA, "3dobjs", "base.obj"))

HAIR_STYLES = {"m": ["short02", "short04", "short01", "afro01", "cortu_short_messy_hair"],
               "f": ["ponytail01", "braid01", "rehmanpolanski_hair_bun_brown", "elvs_french_braid_variation", "afro01", "short02"]}
EYEBROWS = {"m": ["eyebrow001", "eyebrow006"], "f": ["eyebrow009", "eyebrow010"]}
EYELASHES = {"m": ["eyelashes01"], "f": ["eyelashes02"]}
SHOES = ["shoes05", "shoes06", "shoes02", "shoes04"]
EYE_COLORS = ["brown", "brown", "brownlight", "brownlight", "green", "blue", "grey", "bluegreen"]
EXTRA_GROUPS = {"helper-l-eye": 1, "helper-r-eye": 1}


def _uid():
    import uuid
    return uuid.uuid4().hex[:10]


def to_blender_axes(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * 0.1


@lru_cache(maxsize=1)
def load_base():
    """Parse base.obj → dict(verts, uvs, faces, groups)."""
    base_obj = os.path.join(MH_DATA, "3dobjs", "base.obj")
    if not os.path.isfile(base_obj):
        raise FileNotFoundError(
            f"Missing MakeHuman base mesh at {base_obj}. "
            "Run `tools/mpfb/setup.sh` to install the CC0 assets."
        )
    verts, uvs, faces, groups, group = [], [], [], {}, None
    with open(base_obj) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("g "):
                group = line.split(None, 1)[1].strip()
            elif line.startswith("f "):
                toks = [t.split("/") for t in line.split()[1:]]
                groups.setdefault(group, []).append(len(faces))
                faces.append(([int(a[0]) - 1 for a in toks], [int(a[1]) - 1 if len(a) > 1 and a[1] else -1 for a in toks]))
    return dict(verts=np.array(verts), uvs=np.array(uvs), faces=faces, groups=groups)


@lru_cache(maxsize=256)
def read_target(rel):
    p = os.path.join(MH_DATA, "targets", rel + ".target.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p) as gf:
        rows = [l.split() for l in gf.read().decode().splitlines() if l and not l.startswith("#")]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 3))
    return np.array([int(r[0]) for r in rows]), np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])


def _interp(macro_cfg, name, value):
    comps = []
    for part in macro_cfg["macrotargets"][name]["parts"]:
        lo, hi = part["lowest"], part["highest"]
        if lo < value < hi:
            pct = (value - lo) / (hi - lo)
            if part["low"]:
                comps.append((part["low"], 1 - pct))
            if part["high"]:
                comps.append((part["high"], pct))
    return comps


def target_stack(macro):
    """MakeHuman/MPFB macro target weighting scheme."""
    with open(os.path.join(MH_DATA, "targets", "macrodetails", "macro.json")) as f:
        cfg = json.load(f)
    C = {k: _interp(cfg, k, macro[k]) for k in ("gender", "age", "muscle", "weight", "proportions", "height")}
    out = [(f"macrodetails/{race}-{g}-{a}", rw * gw * aw)
           for race, rw in macro["race"].items() if rw > 1e-4 for a, aw in C["age"] for g, gw in C["gender"]]
    for g, gw in C["gender"]:
        for a, aw in C["age"]:
            for m, mw in C["muscle"]:
                for w, ww in C["weight"]:
                    base_w = gw * aw * mw * ww
                    out.append((f"macrodetails/universal-{g}-{a}-{m}-{w}", base_w))
                    out.extend((f"macrodetails/height/{g}-{a}-{m}-{w}-{h}", base_w * hw) for h, hw in C["height"])
                    out.extend((f"macrodetails/proportions/{g}-{a}-{m}-{w}-{p}", base_w * pw) for p, pw in C["proportions"])
    return [(n, w) for n, w in out if w > 0.01]


def build_body(macro):
    """Apply macro targets; return converted vertex array (metres, Blender frame) for ALL base vertices."""
    V = load_base()["verts"].copy()
    for name, w in target_stack(macro):
        if (t := read_target(name)) is not None and len(t[0]):
            V[t[0]] += w * t[1]
    return to_blender_axes(V)


def joint_positions(V):
    """Mean position of each joint-* vertex group (MakeHuman joint cubes)."""
    base = load_base()
    return {g: V[sorted({v for fi in fids for v in base["faces"][fi][0]})].mean(0)
            for g, fids in base["groups"].items() if g and g.startswith("joint-")}


def rig_bones(V):
    """Game-engine rig: bone head/tail (Blender frame), roll, parent — positioned from joint cubes."""
    with open(os.path.join(MH_DATA, "rigs", "standard", "rig.game_engine.json")) as f:
        rig = json.load(f)
    jp = joint_positions(V)
    pos = lambda s: jp[s["cube_name"]] if s.get("strategy") == "CUBE" and s.get("cube_name") in jp else np.array(s["default_position"])
    return {name: dict(head=pos(b["head"]), tail=pos(b["tail"]), roll=float(b.get("roll", 0.0)),
                       parent=b.get("parent") or None, connect=bool(b.get("use_connect", False))) for name, b in rig.items()}


def weights():
    with open(os.path.join(MH_DATA, "rigs", "standard", "weights.game_engine.json")) as f:
        return {k: np.array(v) for k, v in json.load(f)["weights"].items()}


def body_submesh():
    """Faces of the visible body (+ eyeballs). Returns (used vertex ids, faces, uv faces, material ids)."""
    base = load_base()
    fids = list(base["groups"]["body"])
    mats = [0] * len(fids)
    for g, m in EXTRA_GROUPS.items():
        extra = base["groups"].get(g, [])
        fids += extra
        mats += [m] * len(extra)
    used = sorted({v for fi in fids for v in base["faces"][fi][0]})
    remap = -np.ones(len(base["verts"]), int)
    remap[used] = np.arange(len(used))
    faces = [[int(remap[v]) for v in base["faces"][fi][0]] for fi in fids]
    return np.array(used), faces, [base["faces"][fi][1] for fi in fids], np.array(mats)


def mpfb_bake(macro, blender_cmd, name):
    """Run render/mpfb_bake.py in Blender: MPFB body + fitted hair/eyebrows/eyelashes."""
    import subprocess
    sex = "m" if macro["gender"] >= 0.5 else "f"
    assets = ([dict(kind="hair", name=h) for h in HAIR_STYLES[sex]] + [dict(kind="eyebrows", name=h) for h in EYEBROWS[sex]] +
              [dict(kind="eyelashes", name=h) for h in EYELASHES[sex]] + [dict(kind="eyes", name="low-poly")] +
              [dict(kind="clothes", name=h) for h in SHOES])
    os.makedirs(BAKE_DIR, exist_ok=True)
    spec_p, out_p = os.path.join(BAKE_DIR, f"{name}.{_uid()}.json"), os.path.join(BAKE_DIR, f"{name}.{_uid()}.npz")
    try:
        with open(spec_p, "w") as sf:
            json.dump(dict(macro=macro, data_dir=MH_ASSETS, assets=assets), sf)
        cmd = list(blender_cmd) + ["-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "-P",
                                   os.path.join(PKG_DIR, "render", "mpfb_bake.py"), "--", spec_p, out_p]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out_p):
            raise RuntimeError("MPFB bake failed:\n" + r.stdout[-3000:] + r.stderr[-2000:])
        with np.load(out_p) as z:
            return {k: z[k] for k in z.files}
    finally:
        for p in (out_p, spec_p):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def make_variant(name, gender=1.0, muscle=0.75, weight=0.5, height=0.9, proportions=0.8, race=None, out_dir=LIB_DIR,
                 age=0.5, cupsize=0.5, firmness=0.5, blender_cmd=None):
    """Create one body variant npz (mesh + uv + rig + weights [+ MPFB-fitted extras])."""
    macro = dict(gender=gender, age=age, muscle=muscle, weight=weight, proportions=proportions, height=height,
                 race=race or dict(african=0.34, caucasian=0.33, asian=0.33))
    baked = mpfb_bake(dict(macro, cupsize=cupsize, firmness=firmness), blender_cmd, name) if blender_cmd else None
    V = baked["V_all"].astype(float) if baked is not None else build_body(macro)
    used, faces, uvf, fmat = body_submesh()
    bones, W, base = rig_bones(V), weights(), load_base()
    remap = -np.ones(len(base["verts"]), int)
    remap[used] = np.arange(len(used))
    counts, fl, uvl = np.array([len(f) for f in faces]), np.concatenate([np.array(f) for f in faces]), np.concatenate([np.array(u) for u in uvf])
    bnames, wb, wv, ww = list(bones), [], [], []
    for bi, bn in enumerate(bnames):
        arr = W.get(bn)
        if arr is None or arr.ndim != 2 or len(arr) == 0:
            continue
        vi = remap[arr[:, 0].astype(int)]
        ok = vi >= 0
        wb.append(np.full(ok.sum(), bi))
        wv.append(vi[ok])
        ww.append(arr[ok, 1])
    Vb, wbo, wve, wva = V[used], np.concatenate(wb), np.concatenate(wv), np.concatenate(ww)
    dom = np.full(len(used), -1)
    dom[wve[np.argsort(wva, kind="stable")]] = wbo[np.argsort(wva, kind="stable")]
    domn = np.where(dom >= 0, np.array(bnames)[np.maximum(dom, 0)], "")
    hip_z, ankle_z = bones["pelvis"]["head"][2], 0.5 * (bones["foot_l"]["head"][2] + bones["foot_r"]["head"][2])
    neck_z, shoulder_x, z = bones["neck_01"]["head"][2], abs(bones["upperarm_l"]["head"][0]), Vb[:, 2]
    jersey_v = ((np.isin(domn, ["spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"]) | ((domn == "pelvis") & (z > hip_z + 0.02)))
                & (z < neck_z - 0.01) & ~np.isin(domn, ["upperarm_l", "upperarm_r"]) & (np.abs(Vb[:, 0]) < shoulder_x * 1.02))
    shoe_v = np.isin(domn, ["foot_l", "foot_r", "ball_l", "ball_r"]) | (np.isin(domn, ["calf_l", "calf_r"]) & (z < ankle_z + 0.07))
    sock_v = np.isin(domn, ["calf_l", "calf_r"]) & (z < ankle_z + 0.22)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    region = lambda vmask: np.flatnonzero((np.maximum.reduceat(vmask[fl].astype(np.int8), starts) > 0) & (fmat == 0))
    regions = dict(jersey=region(jersey_v), shoes=region(shoe_v), socks=region(sock_v))
    zmin = Vb[:, 2].min()
    Vb[:, 2] -= zmin
    heads = np.array([bones[b]["head"] for b in bnames]) - np.array([0, 0, zmin])
    tails = np.array([bones[b]["tail"] for b in bnames]) - np.array([0, 0, zmin])
    body_h = float(Vb[np.unique(np.concatenate([fl[st:st + c] for st, c, m in zip(starts, counts, fmat) if m == 0])), 2].max())
    extra = {}
    if baked is not None:
        ex = json.loads(str(baked["extras"]))
        for i in range(len(ex)):
            xv = baked[f"x{i}_verts"].astype(float)
            xv[:, 2] -= zmin
            extra[f"x{i}_verts"] = xv.astype(np.float32)
            for kk in ("counts", "faces", "uvs"):
                extra[f"x{i}_{kk}"] = baked[f"x{i}_{kk}"]
            ex[i]["tex"] = ("assets/" + os.path.relpath(ex[i]["tex"], ASSETS_DIR).replace(os.sep, "/")) if ex[i]["tex"] else ""
        extra["extras"] = json.dumps(ex)
    os.makedirs(out_dir, exist_ok=True)
    path, tmp = os.path.join(out_dir, f"{name}.npz"), os.path.join(out_dir, f".{name}.{_uid()}.tmp.npz")
    try:
        np.savez_compressed(
            tmp, **extra, verts=Vb.astype(np.float32), face_counts=counts, face_verts=fl, face_uvs=uvl,
            uvs=base["uvs"].astype(np.float32), bone_names=np.array(bnames), bone_heads=heads, bone_tails=tails,
            bone_rolls=np.array([bones[b]["roll"] for b in bnames]), bone_parents=np.array([bones[b]["parent"] or "" for b in bnames]),
            w_bone=wbo, w_vert=wve, w_val=wva, face_mat=fmat,
            reg_jersey=regions["jersey"], reg_shoes=regions["shoes"], reg_socks=regions["socks"],
            height=body_h, macro=json.dumps(macro),
        )
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    return path, body_h


RACE_MIX = {
    "african": dict(african=0.85, caucasian=0.1, asian=0.05), "caucasian": dict(african=0.05, caucasian=0.85, asian=0.1),
    "asian": dict(african=0.05, caucasian=0.15, asian=0.8), "mixed": dict(african=0.45, caucasian=0.4, asian=0.15),
}


def variant_name(tag, female, race, muscle, weight, height, age):
    """Library name of a quantized body. `tag` is `x` for MPFB bodies and `n` for NumPy ones."""
    return (f"v{VERSION}{tag}_{'f' if female else 'm'}_{race}"
            f"_mu{int(muscle * 100)}_w{int(weight * 100)}_h{int(height * 100)}_a{int(age * 100)}")


def make_athlete(name, female, race, muscle, weight, height, age, *, out_dir=LIB_DIR, blender_cmd=None):
    """Bake one library body with the proportions that all players and referees share."""
    return make_variant(name, gender=0.0 if female else 1.0, muscle=muscle, weight=weight, height=height, proportions=0.85,
                        race=RACE_MIX[race], age=age, cupsize=0.4, firmness=0.6, out_dir=out_dir, blender_cmd=blender_cmd)


def prebake_all_variants(blender_cmd=None, *, include_female: bool = True, out_dir: str = LIB_DIR, progress=print) -> list[str]:
    """Pre-bake the quantized MakeHuman body grid used by `pipeline.human_variant` so GPU workers never bake MPFB."""
    tag = "x" if blender_cmd else "n"
    specs = []
    for race in ("african", "caucasian", "asian", "mixed"):
        # Referees (male)
        for muscle in (0.5, 0.6):
            for weight in (0.5, 0.55):
                specs.append((False, race, muscle, weight, 0.6, 0.62))
        # Players (male, and female for WNBA)
        for female in ((False, True) if include_female else (False,)):
            for muscle in (0.55, 0.7, 0.9):
                for weight in (0.4, 0.45, 0.5):
                    for height in (0.75, 1.0):
                        specs.append((female, race, muscle, weight, height, 0.5))
    written, skipped = [], 0
    for idx, (female, race, muscle, weight, height, age) in enumerate(specs, 1):
        name = variant_name(tag, female, race, muscle, weight, height, age)
        path = os.path.join(out_dir, name + ".npz")
        if os.path.isfile(path):
            skipped += 1
            continue
        progress(f"[sim2rim/prebake] [{idx}/{len(specs)}] {name}")
        make_athlete(name, female, race, muscle, weight, height, age, out_dir=out_dir, blender_cmd=blender_cmd)
        written.append(path)
    progress(f"[sim2rim/prebake] ready: {len(written)} baked, {skipped} already cached ({len(specs)} total) → {out_dir}")
    return written
