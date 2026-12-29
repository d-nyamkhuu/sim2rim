"""Pose gallery: every v3 catalog action on the real skinned body, as one contact sheet.

1) python -m tools.pose_gallery prep <template_clip> <out_dir> [person_index]
      builds <out_dir>/clip (scene.json + gt.npz with ONE person running through all actions, in catalog order) and <out_dir>/frames.json (which frames to shoot)
2) blender -b --factory-startup -P tools/pose_gallery.py -- render <out_dir>
      Workbench stills of those frames (front-3/4 and side) -> <out_dir>/shots/*.png
3) python -m tools.pose_gallery sheet <out_dir>      -> <out_dir>/gallery.jpg
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
mode = argv[0]

if mode == "prep":
    from sim2rim.core.paths import resolve_scene_paths
    from tools.motion_catalog import ACTIONS, BODY, FPS, sample

    tpl, out = map(Path, argv[1:3])
    k = int(argv[3]) if len(argv) > 3 else 0
    cfg = resolve_scene_paths(json.loads((tpl / "scene.json").read_text()), tpl.resolve())
    person = dict(cfg["people"][k], pid=0)
    scale = float(person["height"]) / BODY.height
    joints, shots, balls, masks = [], [], [], []
    for name in ACTIONS:
        data, events = sample(name)
        pose = data["joints"]
        key = next((events[e] for e in ("release", "catch", "contact", "plant") if e in events), len(pose) // 2)
        for tick in sorted({len(pose) // 4, key, 4 * len(pose) // 5}):
            # Still gallery with a hard cut per key pose. Retain the exact
            # event tick, even when it falls between ordinary video samples.
            joints.append(pose[tick] * scale)
            balls.append(data["ball_pos"][tick] * scale if "ball_pos" in data else [0.0, 0.0, -10.0])
            masks.append(data["hand_contact"][tick])
            shots.append((f"{name}@{tick / FPS:.2f}", len(joints)))
    Jt = np.stack(joints)[:, None].astype(np.float32)
    T = len(Jt)
    clip = out / "clip"
    clip.mkdir(parents=True, exist_ok=True)
    hands = np.stack(masks)
    np.savez_compressed(
        clip / "gt.npz",
        joints=Jt,
        ball_pos=np.stack(balls),
        ball_holder=np.where(hands.any(1), 0, -1),
        hand_contact=hands[:, None],
        ball_quat=np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)),
        cut=np.ones(T, bool),
        cam_shot=np.arange(T),
        cam_pos=np.tile([5.0, 0.0, 2.0], (T, 1)),
    )
    cfg.pop("world_version", None)
    cfg.pop("world_input_key", None)
    cfg.update(people=[person], n_frames=T, events=[], fps=FPS)
    (clip / "scene.json").write_text(json.dumps(cfg))
    (out / "frames.json").write_text(json.dumps(shots))
    print("frames", T, "shots", len(shots))
    # numeric hand checks
    from sim2rim.core.skeleton import J

    Bp = np.stack(balls)
    for nm, fr in shots:
        j = Jt[fr - 1, 0]
        if nm.startswith("hands_on_knees"):
            d = [float(np.linalg.norm(j[J[f"{q}_wrist"]] - j[J[f"{q}_knee"]])) for q in "lr"]
            print(f"  hands_on_knees wrist-knee {d[0]:.2f} / {d[1]:.2f} m")
        if Bp[fr - 1, 2] > 0 and not nm.startswith("dribble"):
            d = [float(np.linalg.norm(j[J[f"{q}_hand"]] - Bp[fr - 1])) - 0.12 for q in "lr"]
            print(f"  {nm:22s} hand-to-ball-surface {d[0]:+.2f} / {d[1]:+.2f} m")
        if nm.startswith("stand"):
            for q, _sg in (("l", 1), ("r", -1)):
                w = j[J[f"{q}_wrist"]] - j[J["pelvis"]]
                print(
                    f"  stand {q} wrist: lateral {abs(w[1]):.2f} m (hip half-width {abs(j[J[q + '_hip']][1] - j[J['pelvis']][1]):.2f}, shoulder {abs(j[J[q + '_shoulder']][1] - j[J['pelvis']][1]):.2f})"
                )

elif mode == "render":
    import bpy
    from mathutils import Vector

    out = os.path.abspath(argv[1])
    clip = os.path.join(out, "clip")
    from sim2rim.core.skeleton import J
    from sim2rim.render import blender_main as bm
    from sim2rim.render.context import RenderContext

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = RenderContext.from_dir(clip)
    ctx.cuts = ctx.game_cuts
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, ctx.n_frames
    col = bpy.data.collections.new("people")
    sc.collection.children.link(col)
    bm.build_people(ctx, col)
    bm.build_ball(ctx, sc.collection)
    cam = bpy.data.cameras.new("c")
    cam.type = "ORTHO"
    cam.ortho_scale = 2.9
    co = bpy.data.objects.new("c", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_shadows = False
    sc.render.resolution_x, sc.render.resolution_y = 300, 420
    sc.render.film_transparent = False
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0.5, 0.5, 0.52)
    os.makedirs(os.path.join(out, "shots"), exist_ok=True)
    only = [x for x in os.environ.get("GALLERY_ONLY", "").split(",") if x]
    if only:
        sc.render.resolution_x, sc.render.resolution_y = 600, 840
    for i, (name, fr) in enumerate(json.loads((Path(out) / "frames.json").read_text())):
        if only and not any(name.startswith(o) for o in only):
            continue
        sc.frame_set(int(fr))
        p = ctx.gt["joints"][int(fr) - 1, 0, J["pelvis"]]
        for tag, ang in (("f", math.radians(-55)), ("s", math.radians(-90 + 180))):
            d = Vector((math.cos(ang), math.sin(ang), 0.12))
            tgt = Vector((float(p[0]), float(p[1]), float(p[2]) + 0.15))
            co.location = tgt + d * 8
            co.rotation_euler = (tgt - co.location).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(out, "shots", f"{i:03d}_{tag}.png")
            bpy.ops.render.render(write_still=True)
    ctx.close()
    print("GALLERY_DONE")

elif mode == "sheet":
    from PIL import Image, ImageDraw

    out = argv[1]
    shots = json.loads((Path(out) / "frames.json").read_text())
    cols = 12
    w, h = 300, 420
    only = [x for x in os.environ.get("GALLERY_ONLY", "").split(",") if x]
    sel = [i for i in range(len(shots)) if not only or any(shots[i][0].startswith(o) for o in only)]
    if only:
        w, h = 600, 840
    sheet = Image.new("RGB", (cols * w // 2, ((len(sel) * 2 + cols - 1) // cols) * h // 2 + 4))
    k = 0
    for i in sel:
        for tag in ("f", "s"):
            im = Image.open(os.path.join(out, "shots", f"{i:03d}_{tag}.png")).convert("RGB").resize((w // 2, h // 2))
            ImageDraw.Draw(im).text((3, 3), shots[i][0][:22], fill=(255, 255, 0))
            sheet.paste(im, ((k % cols) * w // 2, (k // cols) * h // 2))
            k += 1
    sheet.save(os.path.join(out, "gallery.jpg"), quality=88)
    print("sheet", os.path.join(out, "gallery.jpg"), sheet.size)
