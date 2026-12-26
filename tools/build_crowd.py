"""Blender + MPFB: build the spectator library (seated / standing clothed people as small static meshes).

    blender -b --factory-startup -P tools/build_crowd.py -- <assets_dir> [n_variants] [--preview out.png]

Each variant: MPFB body + CC0 casual clothes + shoes + hair, posed with the game-engine rig, textures baked to
corner colours, decimated. Written to <assets_dir>/crowd/c{VERSION}_{i:02d}.npz:
    V [n,3] float32   metres; origin = floor under the pelvis, +x = facing, +z = up
    F [m,3] int32     triangles
    C [m,3,3] uint8   sRGB corner colours
    M [m] uint8       1 = clothing (may be re-tinted per instance), 0 = skin / hair / shoes
    pose              "sit" | "sit_fwd" | "sit_arms" | "stand" | "stand_clap"
No textures or alpha at render time: spectators stay cheap (opaque, one material).
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix

VERSION = 1
argv = sys.argv[sys.argv.index("--") + 1:]
ASSETS = os.path.abspath(argv[0])
N = int(argv[1]) if len(argv) > 1 and not argv[1].startswith("--") else 60
PREVIEW = argv[argv.index("--preview") + 1] if "--preview" in argv else None
DATA = os.path.join(ASSETS, "mh_data", "data")
OUT = os.path.join(ASSETS, "crowd")
os.makedirs(OUT, exist_ok=True)

mod = "bl_ext.user_default.mpfb"
if mod not in bpy.context.preferences.addons:
    bpy.ops.preferences.addon_enable(module=mod)
from bl_ext.user_default.mpfb.services.humanservice import HumanService  # noqa: E402

SUITS_M = ["male_casualsuit01", "male_casualsuit02", "male_casualsuit03", "male_casualsuit04", "male_casualsuit05",
           "male_casualsuit06", "male_worksuit01", "male_elegantsuit01"]
SUITS_F = ["female_casualsuit01", "female_casualsuit02", "female_casualsuit01", "female_casualsuit02", "female_sportsuit01",
           "female_elegantsuit01"]
HAIR_M = ["short01", "short02", "short03", "short04", "afro01", None, None, "cortu_short_messy_hair", "culturalibre_hair_01"]
HAIR_F = ["bob01", "bob02", "long01", "ponytail01", "braid01", "afro01", "short03", "o4saken_long01", "toigo_blunt_bob",
          "rehmanpolanski_hair_bun_brown", "elvs_french_braid_variation", "toigo_curled_under_bob"]
SHOES = ["shoes01", "shoes02", "shoes03", "shoes04", "shoes05", "shoes06"]
SKINS = {("african", "m"): ["young_african_male", "middleage_african_male", "old_african_male"],
         ("african", "f"): ["young_african_female", "middleage_african_female", "old_african_female"],
         ("asian", "m"): ["young_asian_male", "middleage_asian_male", "old_asian_male"],
         ("asian", "f"): ["young_asian_female", "middleage_asian_female", "old_asian_female"],
         ("caucasian", "m"): ["young_caucasian_male", "middleage_caucasian_male", "old_caucasian_male"],
         ("caucasian", "f"): ["young_caucasian_female", "middleage_caucasian_female", "old_caucasian_female"]}
# pose: ordered (bone, armature-space axis, degrees), parents first. Armature frame: +x = left, -y = front, +z = up.
# thigh x-90 = hip flexion (knee forward); calf x+90 = knee bend; spine x+ = lean forward; upperarm_l y+ / _r y- =
# arm down; lowerarm x- = forearm forward.
def _legs(flex=86, knee=88, spread=6):
    return [("thigh_l", "x", -flex), ("thigh_l", "z", spread), ("thigh_r", "x", -flex), ("thigh_r", "z", -spread),
            ("calf_l", "x", knee), ("calf_r", "x", knee)]


def _arms(down=42, fwd=8, elbow=40, inward=0):
    return [("upperarm_l", "y", down), ("upperarm_l", "x", -fwd), ("upperarm_r", "y", -down), ("upperarm_r", "x", -fwd),
            ("lowerarm_l", "x", -elbow), ("lowerarm_l", "z", -inward), ("lowerarm_r", "x", -elbow), ("lowerarm_r", "z", inward)]


POSES = {
    "sit": [("spine_01", "x", -4)] + _legs() + _arms(),
    "sit_fwd": [("spine_01", "x", 16), ("spine_02", "x", 10), ("neck_01", "x", -20)] + _legs(80, 96, 10) + _arms(40, 42, 28, 12),
    "sit_arms": [("spine_01", "x", -8)] + _legs(88, 80, 4) + _arms(44, 12, 85, 50),
    "stand": _arms(45, 2, 8),
    "stand_clap": _arms(40, 35, 70, 30),
}
POSE_ORDER = ["sit", "sit", "sit_fwd", "sit", "sit_arms", "sit", "sit_fwd", "stand", "sit", "stand_clap"]


def srgb_px(path):
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4), w, h


def diffuse_of(folder):
    for f in sorted(os.listdir(folder)):
        if f.endswith(".mhmat"):
            for line in open(os.path.join(folder, f), encoding="utf-8", errors="ignore"):
                p = line.strip().split(None, 1)
                if len(p) == 2 and p[0] == "diffuseTexture":
                    c = os.path.join(folder, os.path.basename(p[1].strip()))
                    if os.path.exists(c):
                        return c
    pn = [f for f in sorted(os.listdir(folder)) if f.endswith(".png") and "diffuse" in f]
    return os.path.join(folder, pn[0]) if pn else None


def lin2srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def eval_tris(ob, tex, tint=(1, 1, 1), flat=None, alpha_cut=None):
    """Evaluated world-space triangles of ob with corner colours sampled from tex (sRGB uint8)."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    V = np.empty(nv * 3)
    me.vertices.foreach_get("co", V)
    M = np.array(ob.matrix_world)
    V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    tl = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tl)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    tri = lv[tl].reshape(-1, 3)
    if flat is not None or tex is None or me.uv_layers.active is None:
        col = np.tile(np.asarray(flat if flat is not None else (0.5, 0.5, 0.5), np.float32), (nt, 3, 1))
        alpha = np.ones((nt, 3))
    else:
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)[tl].reshape(-1, 3, 2)
        px, w, h = tex
        # sample at the corner and pulled 35 % towards the face centre (avoids seams bleeding in)
        uvc = uv * 0.65 + uv.mean(1, keepdims=True) * 0.35
        x = np.clip((uvc[..., 0] % 1.0) * w, 0, w - 1).astype(int)
        y = np.clip((uvc[..., 1] % 1.0) * h, 0, h - 1).astype(int)
        s = px[y, x]
        col = lin2srgb(s[..., :3]) if False else s[..., :3]      # Image.pixels of sRGB png are already display-referred
        alpha = s[..., 3]
    ev.to_mesh_clear()
    col = np.clip(col * np.asarray(tint), 0, 1)
    P = V[tri]
    if alpha_cut is not None:
        keep = alpha.mean(1) > alpha_cut
        P, col = P[keep], col[keep]
    return P.astype(np.float32), (col * 255).astype(np.uint8)


def build(i, rng):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    female = bool(rng.random() < 0.45)
    race = str(rng.choice(["african", "asian", "caucasian", "caucasian"]))
    age = float(rng.choice([0.19, 0.27, 0.36, 0.45, 0.5, 0.55, 0.6, 0.65, 0.75, 0.9]))      # 0.19 ~ 8 y, 0.5 ~ 25 y, 0.9 ~ 80 y
    macro = dict(gender=0.0 if female else 1.0, age=age, muscle=float(rng.uniform(0.2, 0.75)),
                 weight=float(np.clip(rng.normal(0.6, 0.22), 0.15, 1.0)), proportions=float(rng.uniform(0.3, 0.8)),
                 height=float(rng.uniform(0.2, 0.85)),
                 cupsize=0.5, firmness=0.5,
                 race={r: (1.0 if r == race else 0.0) for r in ("asian", "caucasian", "african")})
    bm = HumanService.create_human(feet_on_ground=True, macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(bm, "game_engine", import_weights=True)
    sex = "f" if female else "m"
    parts = []
    suit = str(rng.choice(SUITS_F if female else SUITS_M))
    hair = rng.choice(np.array(HAIR_F if female else HAIR_M, dtype=object))
    shoes = str(rng.choice(SHOES))
    for kind, name, typ in (("clothes", suit, "Clothes"), ("clothes", shoes, "Clothes"), ("hair", hair, "Hair")):
        if name is None:
            continue
        folder = os.path.join(DATA, kind, name)
        mh = [f for f in os.listdir(folder) if f.endswith(".mhclo")] if os.path.isdir(folder) else []
        if not mh:
            print("CROWD: missing", folder)
            continue
        ob = HumanService.add_mhclo_asset(os.path.join(folder, mh[0]), bm, asset_type=typ, subdiv_levels=0,
                                          set_up_rigging=True, interpolate_weights=True, import_subrig=False,
                                          import_weights=True)
        parts.append((ob, kind, name, diffuse_of(folder)))
    # pose
    pose = POSE_ORDER[i % len(POSE_ORDER)]
    AX = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
    for bn, ax, deg in POSES[pose]:
        pb = rig.pose.bones.get(bn)
        if pb is None:
            continue
        deg = deg + float(rng.normal(0, 3.0))
        h = pb.head.copy()
        pb.matrix = Matrix.Translation(h) @ Matrix.Rotation(math.radians(deg), 4, AX[ax]) @ Matrix.Translation(-h) @ pb.matrix
        bpy.context.view_layer.update()
    hb = rig.pose.bones.get("head")
    if hb is not None:
        h = hb.head.copy()
        hb.matrix = Matrix.Translation(h) @ Matrix.Rotation(math.radians(rng.normal(0, 14)), 4, "Z") @ \
            Matrix.Rotation(math.radians(rng.normal(-3, 6)), 4, "X") @ Matrix.Translation(-h) @ hb.matrix
    bpy.context.view_layer.update()
    # colours
    tone = {"african": rng.uniform(0.30, 0.55), "asian": rng.uniform(0.85, 1.0), "caucasian": rng.uniform(0.9, 1.05)}[race]
    skin_tint = float(rng.uniform(0.6, 1.15))
    agek = "young" if age < 0.52 else ("middleage" if age < 0.7 else "old")
    sk = [s for s in SKINS[(race, sex)] if s.startswith(agek)] or SKINS[(race, sex)]
    skin_folder = os.path.join(DATA, "skins", sk[0])
    skin_tex = diffuse_of(skin_folder) if os.path.isdir(skin_folder) else None
    P, C, Mk = [], [], []
    p, c = eval_tris(bm, srgb_px(skin_tex) if skin_tex else None, tint=(skin_tint,) * 3, flat=None if skin_tex else (0.7 * tone, 0.5 * tone, 0.4 * tone))
    P.append(p); C.append(c); Mk.append(np.zeros(len(p), np.uint8))
    hair_tint = np.array(rng.choice(np.array([(0.25, 0.2, 0.17), (0.5, 0.4, 0.3), (1.0, 0.9, 0.7), (0.6, 0.6, 0.62), (0.15, 0.13, 0.12)]))) * 1.6
    for ob, kind, name, tex in parts:
        is_hair = kind == "hair"
        is_shoe = name.startswith("shoes")
        p, c = eval_tris(ob, srgb_px(tex) if tex else None, tint=np.clip(hair_tint, 0, 1.4) if is_hair else (1, 1, 1),
                         alpha_cut=0.35 if is_hair else 0.05)
        P.append(p); C.append(c); Mk.append(np.full(len(p), 0 if (is_hair or is_shoe) else 1, np.uint8))
    P = np.concatenate(P); C = np.concatenate(C); Mk = np.concatenate(Mk)
    # frame: MakeHuman faces -Y in Blender -> rotate so +x is forward; origin on the floor under the pelvis
    pel = np.array(rig.matrix_world @ rig.pose.bones["pelvis"].head)
    zmin = P[..., 2].min()
    P = P - np.array([pel[0], pel[1], zmin])
    P = np.stack([-P[..., 1], P[..., 0], P[..., 2]], -1)
    seat_z = float(pel[2] - zmin)
    V, F, C2, M2 = decimate(P, C, Mk, 2600 if pose.startswith("sit") else 2600)
    np.savez_compressed(os.path.join(OUT, f"c{VERSION}_{i:02d}.npz"), V=V, F=F, C=C2, M=M2, pose=pose,
                        pelvis_z=seat_z, female=female)
    print(f"CROWD_OK {i} {pose} {suit} {hair} tris {len(F)} pelvis_z {seat_z:.2f} height {V[:, 2].max():.2f}")
    return V, F, C2, M2


def decimate(P, C, Mk, target):
    """Triangle soup -> welded mesh with corner colours -> collapse-decimate -> arrays."""
    nt = len(P)
    me = bpy.data.meshes.new("tmp")
    me.from_pydata(P.reshape(-1, 3).tolist(), [], np.arange(nt * 3).reshape(-1, 3).tolist())
    ca = me.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
    rgba = np.concatenate([C.reshape(-1, 3) / 255.0, np.repeat(Mk, 3)[:, None].astype(np.float32)], 1)
    ca.data.foreach_set("color_srgb", rgba.astype(np.float32).ravel())
    ob = bpy.data.objects.new("tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    w = ob.modifiers.new("weld", "WELD")
    w.merge_threshold = 0.0005
    d = ob.modifiers.new("dec", "DECIMATE")
    d.ratio = min(1.0, target / max(nt, 1))
    dg = bpy.context.evaluated_depsgraph_get()
    em = ob.evaluated_get(dg).to_mesh()
    em.calc_loop_triangles()
    V = np.empty(len(em.vertices) * 3, np.float32)
    em.vertices.foreach_get("co", V)
    tl = np.empty(len(em.loop_triangles) * 3, np.int32)
    em.loop_triangles.foreach_get("loops", tl)
    lv = np.empty(len(em.loops), np.int32)
    em.loops.foreach_get("vertex_index", lv)
    col = np.empty(len(em.loops) * 4, np.float32)
    em.color_attributes["Col"].data.foreach_get("color_srgb", col)
    col = col.reshape(-1, 4)[tl].reshape(-1, 3, 4)
    F = lv[tl].reshape(-1, 3)
    ob.evaluated_get(dg).to_mesh_clear()
    bpy.data.objects.remove(ob)
    return V.reshape(-1, 3), F.astype(np.int32), (col[..., :3] * 255).astype(np.uint8), (col[..., 3].mean(1) > 0.5).astype(np.uint8)


def preview(models, path):
    """Workbench line-up of the library (vertex colours)."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc = bpy.context.scene
    for k, (V, F, C, M) in enumerate(models):
        me = bpy.data.meshes.new(f"c{k}")
        me.from_pydata(V.tolist(), [], F.tolist())
        ca = me.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
        rgba = np.concatenate([C.reshape(-1, 3) / 255.0, np.ones((len(F) * 3, 1))], 1).astype(np.float32)
        ca.data.foreach_set("color_srgb", rgba.ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(f"c{k}", me)
        ob.location = (0, (k % 8) * 0.8 - 2.8, (k // 8) * 1.9)
        ob.rotation_euler = (0, 0, math.radians(25))
        sc.collection.objects.link(ob)
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 7.0
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    co.location = (10, 0, 1.8)
    co.rotation_euler = (math.radians(90), 0, math.radians(90))
    sc.camera = co
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "VERTEX"
    sc.render.resolution_x, sc.render.resolution_y = 1800, 1000
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    rng = np.random.default_rng(20261117)
    models = []
    for i in range(N):
        try:
            models.append(build(i, np.random.default_rng([20261117, i])))
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("CROWD_FAIL", i, e)
    if PREVIEW and models:
        preview(models, PREVIEW)
    print("CROWD_DONE", len(models))
