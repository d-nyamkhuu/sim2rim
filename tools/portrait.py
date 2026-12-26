"""Blender (Cycles): render close-up inspection portraits for people in a clip.

Replaces the duplicate `tools/kit_portrait.py` and `tools/mpfb/portrait.py` scripts.

Usage:
    blender -b --factory-startup -P tools/portrait.py -- <clip_dir> <frame> <out_dir> <k1,k2,...> [--mode kit|face] [--fit 1.0]
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim2rim.core.skeleton import J
from sim2rim.render import blender_main as bm
from sim2rim.render.context import RenderContext


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("frame", type=int)
    ap.add_argument("out_dir")
    ap.add_argument("indices")
    ap.add_argument("--mode", choices=("kit", "face"), default="kit")
    ap.add_argument("--fit", type=float, default=None)
    return ap.parse_args(argv)


def _views(mode: str, Jt: np.ndarray):
    head = 0.5 * (Jt[J["l_ear"]] + Jt[J["r_ear"]])
    if mode == "face":
        fwd = Jt[J["nose"]] - head
        fwd[2] = 0.0
        fwd /= np.linalg.norm(fwd)
        specs = (
            ("face", head, 0.75, 70, 20),
            ("face_side", head, 0.75, 70, 100),
            ("body", Jt[J["pelvis"]] + np.array([0, 0, 0.1]), 3.6, 45, 30),
        )
        out = []
        for tag, tgt, dist, lens, deg in specs:
            a = math.radians(deg)
            d = np.array([fwd[0] * math.cos(a) - fwd[1] * math.sin(a), fwd[0] * math.sin(a) + fwd[1] * math.cos(a), 0.0])
            out.append((tag, tgt, tgt + d * dist + np.array([0, 0, 0.05]), lens))
        return out

    sh = Jt[J["l_shoulder"]] - Jt[J["r_shoulder"]]
    up = 0.5 * (Jt[J["l_shoulder"]] + Jt[J["r_shoulder"]]) - Jt[J["pelvis"]]
    fwd = np.cross(up, sh)
    fwd /= np.linalg.norm(fwd)
    if np.dot(fwd, Jt[J["nose"]] - head) < 0:
        fwd = -fwd
    side = sh / np.linalg.norm(sh)
    chest = Jt[J["pelvis"]] + 0.6 * up
    knee = 0.5 * (Jt[J["l_knee"]] + Jt[J["r_knee"]])
    legs = 0.5 * (Jt[J["pelvis"]] + knee)
    lfwd = np.cross(Jt[J["pelvis"]] - knee, sh)
    lfwd /= np.linalg.norm(lfwd)
    if np.dot(lfwd, fwd) < 0:
        lfwd = -lfwd
    out = []
    for tag, tgt, d, dist, lens in (
        ("front", chest, fwd, 1.5, 50),
        ("back", chest, -fwd, 1.5, 50),
        ("side", chest, 0.25 * fwd + side, 1.5, 50),
        ("legs", legs, lfwd, 1.7, 50),
    ):
        d = d / np.linalg.norm(d)
        out.append((tag, tgt, tgt + d * dist, lens))
    return out


def main():
    args = _parse_args()
    ks = [int(x) for x in args.indices.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    ctx = RenderContext.from_dir(args.clip)
    all_people = list(ctx.cfg["people"])
    ctx.gt = dict(ctx.gt)
    all_j = ctx.gt["joints"]
    is_face = args.mode == "face"
    for k in ks:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end = 1, ctx.n_frames
        colp = bpy.data.collections.new("people")
        sc.collection.children.link(colp)
        person = dict(all_people[k])
        if args.fit is not None:
            person["kit_fit"] = args.fit
        ctx.cfg["people"] = [person]
        ctx.gt["joints"] = all_j[:, k : k + 1]
        bm.build_people(ctx, colp)
        sc.frame_set(args.frame)
        Jt = all_j[args.frame - 1, k]
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 48 if is_face else 32
        sc.cycles.use_denoising = True
        sc.render.resolution_x, sc.render.resolution_y = (420, 520) if is_face else (440, 440)
        w = bpy.data.worlds.new("w")
        sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.45, 0.45, 0.47, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.6 if is_face else 1.0
        suns = (
            (((math.radians(50), 0, math.radians(30)), 3.0), ((math.radians(70), 0, math.radians(-150)), 1.2))
            if is_face
            else (((math.radians(50), 0, math.radians(30)), 2.5), ((math.radians(60), 0, math.radians(-150)), 2.5))
        )
        for rot, en in suns:
            ld = bpy.data.lights.new("sun", "SUN")
            ld.energy = en
            lo = bpy.data.objects.new("sun", ld)
            lo.rotation_euler = rot
            sc.collection.objects.link(lo)
        sc.view_settings.view_transform = "AgX"
        camd = bpy.data.cameras.new("c")
        cam = bpy.data.objects.new("c", camd)
        sc.collection.objects.link(cam)
        sc.camera = cam
        for tag, tgt, pos, lens in _views(args.mode, Jt):
            camd.lens = lens
            cam.location = Vector(pos)
            cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = os.path.join(args.out_dir, f"p{k:02d}_{tag}.png")
            bpy.ops.render.render(write_still=True)
    ctx.close()
    print("PORTRAITS_DONE")


if __name__ == "__main__":
    main()
