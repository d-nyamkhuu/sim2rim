"""Blender + MPFB: build the spectator library (seated / standing clothed people as small static meshes).

    blender -b --factory-startup -P tools/build_crowd.py -- <assets_dir> [n_variants] [--preview out.png]

Each variant: MPFB body + CC0 casual clothes + shoes + hair, posed with the game-engine rig, textures baked to
corner colours, decimated. Written to <assets_dir>/crowd/c{VERSION}_{i:02d}.npz:
    V [n,3] float32   metres; origin = floor under the pelvis, +x = facing, +z = up
    F [m,3] int32     triangles
    C [m,3,3] uint8   sRGB corner colours
    M [m] uint8       1 = upper garment (tinted per instance), 0 = other
    far_V/F/C/M       lower detail for distant rows, same shape conventions
    pose              one of the seated / standing names in POSES
No textures or alpha at render time: spectators stay cheap (opaque, one material).
"""
import math
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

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

SUITS_M = ["male_casualsuit02", "male_casualsuit03", "male_casualsuit04", "male_casualsuit05",
           "male_casualsuit06", "male_elegantsuit01"]
SUITS_F = ["female_casualsuit01", "female_casualsuit02"]
HAIR_M = ["short01", "short02", "short03", "short04", "cortu_short_messy_hair", None, "afro01"]
HAIR_F = ["braid01", "bob02", "long01", "ponytail01", "bob02", "afro01", "short03", "o4saken_long01", "toigo_blunt_bob",
          "rehmanpolanski_hair_bun_brown", "short04", "toigo_curled_under_bob"]
SHOES = ["shoes01", "shoes02", "shoes03", "shoes04", "shoes05", "shoes06"]
# Armature frame +X left, -Y forward, +Z up. Directions are in spectator
# coordinates (forward, outwards, up) and mirrored for the right arm.
REST = ((0.33, 0.08, -1), (1, -0.24, -0.43))
LAP = ((0.10, 0.08, -1), (1, -0.37, -0.33))
CLAP = ((0.68, 0.08, -1), (0.43, -0.49, 0.98))
RAISE = ((0.48, 0.25, 1), (0.20, -0.28, 1))
DOWN = ((0, 0.12, -1), (0.32, 0.12, -1))
LEAN = ((0.44, 0.07, -1), (1, -0.41, -0.29))

# Lean at the waist, then the two arm gestures. Staff draw only from stand.
POSES = {
    "sit": (2, LAP, REST),
    "sit_lean": (19, LEAN, LEAN),
    "sit_clap": (4, CLAP, CLAP),
    "sit_relax": (-7, REST, LAP),
    "sit_wave": (0, RAISE, LAP),
    "sit_lap": (9, LAP, LAP),
    "stand": (0, DOWN, DOWN),
    "stand_clap": (5, CLAP, CLAP),
    "stand_cheer": (-4, RAISE, RAISE),
}
POSE_ORDER = ["sit", "sit_lap", "sit_lean", "sit_relax", "sit_clap", "sit", "sit_lean", "stand",
              "sit_wave", "stand_clap", "sit_relax", "sit_lap", "sit_clap", "sit", "sit_lean",
              "sit_lap", "sit", "stand", "sit_relax", "stand_cheer"]


def pose_rig(rig, pose, rng):
    bones = rig.pose.bones

    def rotate(name, rotation):
        bone = bones[name]
        h = bone.head.copy()
        bone.matrix = Matrix.Translation(h) @ rotation @ Matrix.Translation(-h) @ bone.matrix
        bpy.context.view_layer.update()

    def turn(name, degrees, axis="X"):
        rotate(name, Matrix.Rotation(math.radians(degrees), 4, axis))

    def aim(name, direction):
        v = bones[name].vector.normalized()
        rotate(name, v.rotation_difference(Vector(direction).normalized()).to_matrix().to_4x4())

    lean, left, right = POSES[pose]
    if rng.random() < 0.5:
        left, right = right, left
    lean += rng.uniform(-3, 3)
    turn("spine_01", lean * 0.6)
    turn("spine_02", lean * 0.4)
    turn("neck_01", -lean + rng.uniform(-5, 6))
    turn("head", rng.uniform(-21, 21), "Z")
    for side, sign, arm in (("_l", 1, left), ("_r", -1, right)):
        if pose.startswith("sit"):
            foot = bones["foot" + side].vector.copy()
            aim("thigh" + side, (sign * rng.uniform(-0.05, 0.08), -1, -0.04))
            aim("calf" + side, (sign * rng.uniform(-0.06, 0.06), rng.uniform(0.02, 0.22), -1))
            aim("foot" + side, foot)
        # First bring the rest-pose arms alongside the body to keep natural
        # shoulder twist, then aim the elbow and wrist independently.
        turn("upperarm" + side, sign * 42, "Y")
        if arm == RAISE:
            turn("upperarm" + side, -155)
        for bone, (fwd, out, up) in zip(("upperarm", "lowerarm"), arm):
            aim(bone + side, (sign * out, -fwd + rng.uniform(-0.06, 0.06), up))
        if arm in (REST, LAP, LEAN):
            # Pronate the forearm so the palm lies on the lap, rather
            # than cupping empty space between the knees.
            axis = bones["lowerarm" + side].vector.normalized()
            turn("lowerarm" + side, sign * (75 if arm == REST else 48), axis)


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


def shirt_vertices(ob):
    """Classify connected garments in the rest pose, before bending the waist."""
    mesh = ob.data
    labels = np.arange(len(mesh.vertices))
    for edge in mesh.edges:
        a, b = edge.vertices
        if labels[a] != labels[b]:
            labels[labels == labels[b]] = labels[a]
    z = np.array([v.co.z for v in mesh.vertices])
    highest = np.full(len(labels), -np.inf)
    np.maximum.at(highest, labels, z)
    return highest[labels] > z.max() - 0.20 * np.ptp(z)


def eval_tris(ob, tex, alpha_cut=None, clothes=False):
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
    mask = shirt_vertices(ob)[tri[:, 0]] if clothes else np.zeros(nt, bool)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[tl].reshape(-1, 3, 2)
    px, w, h = tex
    # Pull samples inward to avoid bleeding through texture seams.
    uvc = uv * 0.65 + uv.mean(1, keepdims=True) * 0.35
    x = np.clip((uvc[..., 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((uvc[..., 1] % 1.0) * h, 0, h - 1).astype(int)
    rgba = px[y, x]
    ev.to_mesh_clear()
    keep = rgba[..., 3].mean(1) > alpha_cut if alpha_cut is not None else slice(None)
    return V[tri[keep]], (rgba[keep, :, :3] * 255).astype(np.uint8), mask[keep].astype(np.uint8)


def build(i, rng, destination):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    female = bool(rng.random() < 0.45)
    race = str(rng.choice(["african", "asian", "caucasian", "caucasian"]))
    age = float(rng.choice([0.46, 0.50, 0.56, 0.45, 0.5, 0.55, 0.6, 0.65, 0.75, 0.9]))
    macro = dict(gender=0.0 if female else 1.0, age=age, muscle=float(rng.uniform(0.2, 0.75)),
                 weight=float(np.clip(rng.normal(0.6, 0.22), 0.15, 1.0)), proportions=float(rng.uniform(0.3, 0.8)),
                 height=float(rng.uniform(0.35, 0.70)),
                 cupsize=0.5, firmness=0.5,
                 race={r: (1.0 if r == race else 0.0) for r in ("asian", "caucasian", "african")})
    bm = HumanService.create_human(feet_on_ground=True, macro_detail_dict=macro)
    height = float(rng.uniform(1.57, 1.78) if female else rng.uniform(1.67, 1.92))
    bpy.context.view_layer.update()
    stature = float(bm.dimensions.z)
    rig = HumanService.add_builtin_rig(bm, "game_engine", import_weights=True)
    sex = "female" if female else "male"
    parts = []
    suit = str(rng.choice(SUITS_F if female else SUITS_M))
    hair = rng.choice(np.array(HAIR_F if female else HAIR_M, dtype=object))
    shoes = str(rng.choice(SHOES))
    beard = "wdg_scruffy_beard" if not female and rng.random() < 0.28 else None
    for kind, name, typ in (("clothes", suit, "Clothes"), ("shoes", shoes, "Clothes"), ("hair", hair, "Hair"),
                            ("eyes", "low-poly", "Eyes"), ("eyebrows", f"eyebrow{rng.integers(1, 13):03d}", "Eyebrows"),
                            ("beard", beard, "Clothes")):
        if name is None:
            continue
        folder = os.path.join(DATA, "clothes" if kind in ("beard", "shoes") else kind, name)
        mh = [f for f in os.listdir(folder) if f.endswith(".mhclo")] if os.path.isdir(folder) else []
        if not mh:
            raise FileNotFoundError(folder)
        ob = HumanService.add_mhclo_asset(os.path.join(folder, mh[0]), bm, asset_type=typ, subdiv_levels=0,
                                          set_up_rigging=True, interpolate_weights=True, import_subrig=False,
                                          import_weights=True)
        parts.append((ob, kind, name, diffuse_of(folder)))
    pose = POSE_ORDER[i % len(POSE_ORDER)]
    pose_rig(rig, pose, rng)
    pel = np.array(rig.matrix_world @ rig.pose.bones["pelvis"].head)
    agek = "young" if age < 0.52 else ("middleage" if age < 0.7 else "old")
    skin_folder = os.path.join(DATA, "skins", f"{agek}_{race}_{sex}")
    skin_tint = rng.uniform(0.78, 1.02)
    # Tint the brows and facial hair along with the scalp.
    hair_color = rng.choice([(0.17, 0.12, 0.09), (0.32, 0.19, 0.12), (0.11, 0.08, 0.07),
                             (0.52, 0.35, 0.19), (0.16, 0.13, 0.11)])
    if age >= 0.70:
        hair_color = np.full(3, rng.uniform(0.38, 0.7))

    # Decimate each part separately so collapsed faces never weld through
    # clothes or consume the tiny eye and brow geometry. Both levels use
    # the same rig, baked colours and contact points.
    meshes = []
    for ob, kind, name, tex in [(bm, "skin", "", diffuse_of(skin_folder)), *parts]:
        if kind == "eyes":
            tex = os.path.join(DATA, "eyes", "materials", "brown_eye.png")
        if not tex:
            raise ValueError(f"Missing texture for {kind} {name}")
        p, c, mask = eval_tris(ob, srgb_px(tex), clothes=kind == "clothes", alpha_cut=0.22 if kind in ("hair", "eyebrows", "beard") else None)
        p = p - pel
        p = np.stack([-p[..., 1], p[..., 0], p[..., 2]], -1)
        if kind == "shoes" and suit == "female_casualsuit01":
            # Keep the high sock under the boot-cut jeans.
            above = p[..., 2].min(axis=1) > p[..., 2].min() + 0.12 * stature / 1.7
            p, c, mask = p[~above], c[~above], mask[~above]
        if kind == "clothes" and (female or suit == "male_casualsuit02"):
            # A tiny multicolour chest print aliases badly on distant fans.
            # Keep the cloth hue and restrict high contrast to the seams.
            shirt = mask.astype(bool)
            cloth = c[shirt].astype(float)
            base = np.median(cloth, axis=(0, 1))
            shade = np.clip(cloth.mean(2, keepdims=True) / base.mean(), 0.73, 1.12)
            c[shirt] = np.minimum(shade * base, 255).astype(np.uint8)
        if kind == "skin":
            c = np.clip(c * skin_tint, 0, 255).astype(np.uint8)
        elif kind in ("hair", "eyebrows", "beard"):
            value = c.mean(2, keepdims=True)
            color = hair_color if kind == "hair" else hair_color * 0.58
            c = np.clip((0.84 + 0.16 * value / max(1, value.mean())) * color * 255, 0, 255).astype(np.uint8)
        budget = {"skin": (5100, 1150), "clothes": (3200, 730), "hair": (1550, 460), "shoes": (880, 260),
                  "eyes": (400, 85), "eyebrows": (120, 36), "beard": (370, 110)}[kind]
        meshes.append((p, c, mask, budget))
    # Normalize to a plausible height before seating. Use the unposed
    # stature so raised hands and tall hair don't shrink the person.
    scale = height / stature
    arrays = {}
    for level, prefix in enumerate(("", "far_")):
        levels = [decimate(p, c, mask, budget[level]) for p, c, mask, budget in meshes]
        vs, fs, cs, ms = zip(*levels)
        offsets = np.cumsum([0] + [len(v) for v in vs[:-1]])
        V = np.concatenate(vs) * scale
        # Keep the torso and head at their natural width. Taper only
        # outlying limbs into a 60 cm row, leaving room for yaw and sway.
        side = np.abs(V[:, 1])
        half_width = side.max()
        if half_width > 0.267:
            reach = np.maximum(side - 0.16, 0)
            V[:, 1] -= np.sign(V[:, 1]) * reach * ((half_width - 0.267) / (half_width - 0.16))
        F = np.concatenate([f + off for f, off in zip(fs, offsets)]).astype(np.int32)
        V[:, 2] -= V[:, 2].min()
        if pose.startswith("sit"):
            # Adjust shin length to match the cushion, leaving the upper
            # body, lap, thighs and shoe soles rigid.
            seat = V[(V[:, 0] < 0.135) & (V[:, 0] > -0.18), 2].min()
            V[:, 2] += (0.439 - seat) * np.clip((V[:, 2] - 0.08) / (seat - 0.08), 0, 1)
        for key, data in zip(("V", "F", "C", "M"), (V, F, np.concatenate(cs), np.concatenate(ms))):
            arrays[prefix + key] = data
    np.savez_compressed(os.path.join(destination, f"c{VERSION}_{i:02d}.npz"), **arrays, pose=pose, female=female)
    print(f"CROWD_OK {i} {pose} {suit} {hair} tris {len(arrays['F'])} {len(F)} height {V[:, 2].max():.2f}")
    return tuple(arrays[key] for key in ("V", "F", "C", "M"))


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
    bpy.data.meshes.remove(me)
    # A collapsed triangle may span several texture samples. Reconcile
    # their colours at each shared vertex to avoid a patchwork of facets.
    rgb = np.zeros((len(V) // 3, 3), np.float64)
    np.add.at(rgb, F.ravel(), col[..., :3].reshape(-1, 3))
    rgb /= np.maximum(1, np.bincount(F.ravel(), minlength=len(rgb)))[:, None]
    return V.reshape(-1, 3), F, (rgb[F] * 255).astype(np.uint8), (col[..., 3].mean(1) > 0.5).astype(np.uint8)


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
    models = []
    # Preserve the previous set if MPFB fails midway. Refuse a partial
    # refresh over a larger stock set, leaving custom files untouched.
    if os.path.isfile(os.path.join(OUT, f"c{VERSION}_{N:02d}.npz")):
        raise ValueError("For a smaller preview bake, use a separate assets directory")
    with tempfile.TemporaryDirectory(dir=OUT) as staging:
        for i in range(N):
            models.append(build(i, np.random.default_rng([20261117, i]), staging))
            bpy.data.orphans_purge(do_recursive=True)
        for name in sorted(os.listdir(staging)):
            os.replace(os.path.join(staging, name), os.path.join(OUT, name))
    if PREVIEW and models:
        preview(models, PREVIEW)
    print("CROWD_DONE", len(models))
