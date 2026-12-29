"""Blender: build person K of a clip alone, report bone-vs-joint error, render close-ups (workbench).
blender -b --factory-startup -P tools/debug_human.py -- <clip_dir> <k> <frame> <out_png>"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim2rim.core.skeleton import J
from sim2rim.render import blender_main as bm
from sim2rim.render.context import RenderContext
from sim2rim.render.rig_pose import BONE_MAP, helper_joints

argv = sys.argv[sys.argv.index("--") + 1 :]
clip, K, F, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
bpy.ops.wm.read_factory_settings(use_empty=True)
ctx = RenderContext.from_dir(clip)
if not 1 <= F <= ctx.n_frames:
    raise ValueError(f"Choose a frame between 1 and {ctx.n_frames}")
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, ctx.n_frames
colp = bpy.data.collections.new("people")
sc.collection.children.link(colp)
ctx.cfg["people"] = [ctx.cfg["people"][K]]
data = {name: ctx.gt[name] for name in ("ball_pos", "cut", "ball_holder") if name in ctx.gt}
data["joints"] = ctx.gt["joints"][:, K : K + 1]
ctx.close()
ctx.gt = data
people = bm.build_people(ctx, colp)
MODE = os.environ.get("DBG_MODE", "")
arm0 = next(o for o in bpy.data.objects if o.type == "ARMATURE")
if "rest" in MODE:
    for pb in arm0.pose.bones:
        for c in pb.constraints:
            c.mute = True
    # move armature to the person so the camera sees it
    arm0.location = Vector(ctx.gt["joints"][F - 1, 0, J["pelvis"]] * np.array([1, 1, 0]))
if "nodq" in MODE:
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "ARMATURE":
                m.use_deform_preserve_volume = False
if "noshell" in MODE:
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.name.endswith("_body"):
            o.hide_render = True
names = [b.name for b in arm0.data.bones]
print("bones", len(names), names)
body = next(o for o in bpy.data.objects if o.name.endswith("_body"))
ws = np.zeros(len(body.data.vertices))
for v in body.data.vertices:
    ws[v.index] = sum(g.weight for g in v.groups)
print("weight sum: zero", int((ws < 1e-4).sum()), "min", ws.min(), "max", ws.max(), "n", len(ws))
sc.frame_set(F)
dg = bpy.context.evaluated_depsgraph_get()
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
Jt = ctx.gt["joints"][:, 0]
pts = {n: Jt[:, J[n]] for n in J}
pts.update(helper_joints(Jt, J))
ae = arm.evaluated_get(dg)
for bn, (h, t, _r) in BONE_MAP.items():
    pb = ae.pose.bones[bn]
    M = ae.matrix_world
    hd = np.array(M @ pb.head)
    tl = np.array(M @ pb.tail)
    print(f"{bn:12s} head err {np.linalg.norm(hd - pts[h][F - 1]):.3f} tail err {np.linalg.norm(tl - pts[t][F - 1]):.3f}")
# camera framing the person
c = Jt[F - 1, J[os.environ.get("DBG_FOCUS", "pelvis")]]
fwd = np.cross(np.array([0, 0, 1.0]), Jt[F - 1, J["l_hip"]] - Jt[F - 1, J["r_hip"]])
fwd /= np.linalg.norm(fwd)
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 900, 600
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = os.environ.get("DBG_COLOR", "MATERIAL")
if os.environ.get("DBG_MARK"):
    import bmesh as _bm

    for n in os.environ["DBG_MARK"].split(","):
        me_ = bpy.data.meshes.new("mk")
        bmm = _bm.new()
        _bm.ops.create_uvsphere(bmm, u_segments=8, v_segments=6, radius=0.012)
        bmm.to_mesh(me_)
        bmm.free()
        mk = bpy.data.objects.new("mk_" + n, me_)
        sc.collection.objects.link(mk)
        mk.location = Vector(Jt[F - 1, J[n]])
        mk.show_in_front = not os.environ.get("DBG_LM")
        if os.environ.get("DBG_LM"):
            bod = next(o for o in bpy.data.objects if o.name.endswith("_body"))
            lmk = json.loads(bod["landmarks"])
            if n in lmk:
                sc.frame_set(F)
                dg_ = bpy.context.evaluated_depsgraph_get()
                oe_ = bod.evaluated_get(dg_)
                m_ = oe_.to_mesh()
                mk.location = Vector(np.array([m_.vertices[i].co[:] for i in lmk[n]]).mean(0))
                oe_.to_mesh_clear()
        mk.color = (1, 0, 0, 1) if n.startswith("l_") else ((0, 0, 1, 1) if n.startswith("r_") else (0, 1, 0, 1))
    sc.display.shading.color_type = "OBJECT"
    sc.display.shading.show_xray = False
camd = bpy.data.cameras.new("c")
camd.lens = 35
cam = bpy.data.objects.new("c", camd)
sc.collection.objects.link(cam)
sc.camera = cam
imgs = []
for _i, ang in enumerate([int(x) for x in os.environ.get("DBG_ANGS", "0,90,180").split(",")]):
    a = math.radians(ang)
    d = np.array([fwd[0] * math.cos(a) - fwd[1] * math.sin(a), fwd[0] * math.sin(a) + fwd[1] * math.cos(a), 0])
    pos = c + d * float(os.environ.get("DBG_DIST", "3.2")) + np.array([0, 0, 0.1])
    cam.location = Vector(pos)
    cam.rotation_euler = (Vector(c) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = out.replace(".png", f"_{ang}.png")
    bpy.ops.render.render(write_still=True)
print("done")
# Textured eyes replace the built-in eye faces on some MPFB bodies.
eyes = next((obj for obj in bpy.data.objects if obj.get("sim2rim_card") == "eyes"), body)
if eyes == body:
    eye_v = sorted({v for face in body.data.polygons if face.material_index == 1 for v in face.vertices})
else:
    eye_v = range(len(eyes.data.vertices))
lv = [i for i in eye_v if eyes.data.vertices[i].co.x >= 0]
rv = [i for i in eye_v if eyes.data.vertices[i].co.x < 0]
if not lv or not rv:
    print("Eye mesh unavailable for", body.name)
else:
    for fr in sorted({1, F, 30, 60, 90, 120}):
        if fr > ctx.n_frames:
            continue
        sc.frame_set(fr)
        oe = eyes.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.array([(oe.matrix_world @ v.co)[:] for v in oe.data.vertices])
        le, re_ = co[lv].mean(0), co[rv].mean(0)
        print("frame", fr, "l_eye err", np.round(le - Jt[fr - 1, J["l_eye"]], 3), "r_eye err", np.round(re_ - Jt[fr - 1, J["r_eye"]], 3))

bod = next(o for o in bpy.data.objects if o.name.endswith("_body"))
lmk = json.loads(bod["landmarks"])
for fr in (1, 30, 60, 90):
    if fr > ctx.n_frames:
        continue
    sc.frame_set(fr)
    dg_ = bpy.context.evaluated_depsgraph_get()
    oe_ = bod.evaluated_get(dg_)
    m_ = oe_.to_mesh()
    P = {n: np.array([m_.vertices[i].co[:] for i in v]).mean(0) for n, v in lmk.items()}
    oe_.to_mesh_clear()

    def ang(u, v):
        return round(float(np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))), 1)

    up_m = P["head_top"] - 0.5 * (P["l_ear"] + P["r_ear"])
    up_e = Jt[fr - 1, J["head_top"]] - 0.5 * (Jt[fr - 1, J["l_ear"]] + Jt[fr - 1, J["r_ear"]])
    fw_m = P["nose"] - 0.5 * (P["l_ear"] + P["r_ear"])
    fw_e = Jt[fr - 1, J["nose"]] - 0.5 * (Jt[fr - 1, J["l_ear"]] + Jt[fr - 1, J["r_ear"]])
    print(
        "fr",
        fr,
        "up mesh vs world-z",
        ang(up_m, [0, 0, 1]),
        "engine",
        ang(up_e, [0, 0, 1]),
        "| nose dir mesh",
        np.round(fw_m / np.linalg.norm(fw_m), 2),
        "engine",
        np.round(fw_e / np.linalg.norm(fw_e), 2),
    )
