"""Blender-side: let MPFB build one body variant and fit hair / eyebrows / eyelashes to it.

    blender -b --factory-startup -P mpfb_bake.py -- spec.json out.npz

spec.json: {"macro": {...MPFB macro dict...}, "data_dir": ".../assets/mh_data/data",
            "assets": [{"kind": "hair", "name": "short02"}, {"kind": "eyebrows", "name": "eyebrow001"}, ...]}

Writes out.npz with
    V_all            [19158, 3]  base-mesh vertices (Blender frame, metres, NOT shifted to the floor)
    extras           json list of {kind, name, tex}  (tex: absolute path of the diffuse texture, alpha = coverage)
    x{i}_verts       fitted vertices (same frame as V_all)
    x{i}_counts / x{i}_faces / x{i}_uvs   polygon sizes, flat loop vertex ids, per-loop uv
Needs the MPFB extension (installed into the "user_default" extension repo).
"""
import json
import os
import sys

import bpy
import numpy as np


def _enable_mpfb():
    mod = "bl_ext.user_default.mpfb"
    if mod not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module=mod)
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    return HumanService


def _world_verts(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    V = V @ M[:3, :3].T + M[:3, 3]
    counts = np.array([len(p.vertices) for p in me.polygons], np.int32)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    uv = np.zeros((len(me.loops), 2), np.float32)
    if me.uv_layers.active is not None:
        uv_flat = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv_flat)
        uv = uv_flat.reshape(-1, 2)
    ev.to_mesh_clear()
    return V, counts, lv, uv


def _diffuse_texture(mhmat):
    d = os.path.dirname(mhmat)
    with open(mhmat, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0] == "diffuseTexture":
                p = parts[1].strip()
                cand = [os.path.join(d, p), os.path.join(d, os.path.basename(p))]
                for c in cand:
                    if os.path.exists(c):
                        return os.path.abspath(c)
    return ""


def bake(spec, out):
    HumanService = _enable_mpfb()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bm = HumanService.create_human(feet_on_ground=False, macro_detail_dict=spec["macro"])
    for m in bm.modifiers:
        m.show_viewport = False
    V_all, _, _, _ = _world_verts(bm)
    res = dict(V_all=V_all.astype(np.float32))
    extras = []
    data = spec["data_dir"]
    for a in spec.get("assets", []):
        folder = os.path.join(data, a["kind"], a["name"])
        mhclo = [f for f in os.listdir(folder) if f.endswith(".mhclo")]
        if not mhclo:
            print("MPFB_BAKE: no mhclo in", folder)
            continue
        ob = HumanService.add_mhclo_asset(os.path.join(folder, mhclo[0]), bm, asset_type=a["kind"].capitalize(),
                                          subdiv_levels=0, set_up_rigging=False, interpolate_weights=False,
                                          import_subrig=False, import_weights=False)
        for m in ob.modifiers:
            m.show_viewport = False
        V, counts, lv, uv = _world_verts(ob)
        mhmat = [f for f in os.listdir(folder) if f.endswith(".mhmat")]
        tex = _diffuse_texture(os.path.join(folder, mhmat[0])) if mhmat else ""
        i = len(extras)
        res[f"x{i}_verts"] = V.astype(np.float32)
        res[f"x{i}_counts"] = counts
        res[f"x{i}_faces"] = lv
        res[f"x{i}_uvs"] = uv.astype(np.float32)
        extras.append(dict(kind=a["kind"], name=a["name"], tex=tex))
        bpy.data.objects.remove(ob)
    res["extras"] = json.dumps(extras)
    np.savez_compressed(out, **res)
    print("MPFB_BAKE_OK", out, len(extras))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    bake(json.load(open(argv[0])), argv[1])
