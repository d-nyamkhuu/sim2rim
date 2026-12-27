"""Blender: upper-arm / forearm stretch of the skinned rig over a whole clip (no rendering).
blender -b --factory-startup -P tools/arm_stretch.py -- <clip_dir>
Prints max / p99 of bone length over rest length. The upper arm should stay <= ~1.28."""

import os
import sys

import bpy
import numpy as np

clip = sys.argv[sys.argv.index("--") + 1]
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim2rim.render import blender_main as bm
from sim2rim.render import rig_pose as rp
from sim2rim.render.context import RenderContext

REC = {}
_orig = rp.solve_pose


def _solve(rest, joints, J, head_rest=None):
    sol = _orig(rest, joints, J, head_rest=head_rest)
    for b in sol:
        _, head, tail = sol[b]
        REC.setdefault(b.rsplit("_", 1)[0] if b[-2:] in ("_l", "_r") else b, []).append(np.linalg.norm(tail - head, axis=-1) / rest[b][2])
    # widths: posed shoulder / hip line against the rest pose
    for nm, (a_, b_) in (("shoulder_width", ("upperarm_l", "upperarm_r")), ("hip_width", ("thigh_l", "thigh_r"))):
        if a_ in sol and b_ in sol:
            REC.setdefault(nm, []).append(np.linalg.norm(sol[a_][1] - sol[b_][1], axis=-1) / np.linalg.norm(rest[a_][1] - rest[b_][1]))
    return sol


rp.solve_pose = _solve
bpy.ops.wm.read_factory_settings(use_empty=True)
ctx = RenderContext.from_dir(clip)
ctx.cuts = []
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, ctx.n_frames
col = bpy.data.collections.new("people")
sc.collection.children.link(col)
bm.build_people(ctx, col)
ctx.close()
for k, v in REC.items():
    a = np.concatenate(v)
    print(
        f"STRETCH {k:15s}: median {np.median(a):.3f} max {a.max():.3f} p99 {np.percentile(a, 99):.3f} min {a.min():.3f} "
        f"frac>1.28 {float((a > 1.28).mean()):.4f} n={a.size}"
    )
