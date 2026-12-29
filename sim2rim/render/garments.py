"""Blender-side clothing shells, cloth folds, procedural kit shading, MPFB extras/shoes, headbands, and decals."""
from __future__ import annotations

import json
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from sim2rim.core.paths import resolve_asset_tex
from sim2rim.render.bl_dsl import (
    ShaderGraph, add_batched_weights, bind_vertex_weights, fill_mesh, get_verts, link_shape_key_action,
)
from sim2rim.core.geom import normalized
from sim2rim.render.garment_geom import binding_distance, cloth_lag, compact_vertices, leg_swing_mask, shoe_weights, shorts_relaxation, sock_cuff_faces

CAP_UNDER = ("short01", "short02", "short04", "cortu_short_messy_hair")
_CARD_ROUGH = {"hair": 0.55, "eyebrows": 0.7, "eyelashes": 0.6}


def flat_mat(name: str, color, rough: float = 0.75):
    sg = ShaderGraph.new(name)
    sg.bsdf.inputs["Base Color"].default_value = (*color[:3], 1.0)
    sg.bsdf.inputs["Roughness"].default_value, sg.bsdf.inputs["Specular IOR Level"].default_value = rough, 0.3
    return sg.mat


def shoe_material(name: str, tex: str, tint):
    sg = ShaderGraph.new(name)
    b = sg.bsdf
    upper_col = (*tint[:3], 1.0)
    if tex and os.path.exists(tex):
        upper_col = sg.mix_rgba(1.0, sg.image(tex).outputs["Color"], (*tint[:3], 1.0), blend_type="MULTIPLY")
    # Multi-panel sneaker contrast: crisp foam midsole below ~3 cm rest Z, glossy/knit upper above.
    att = sg.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="rest_co")
    sep = sg.node("ShaderNodeSeparateXYZ")
    sg.link(att.outputs["Vector"], sep.inputs[0])
    is_upper = sg.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    is_upper.inputs["From Min"].default_value, is_upper.inputs["From Max"].default_value = 0.024, 0.036
    sg.link(sep.outputs["Z"], is_upper.inputs["Value"])
    sole_col = (0.14, 0.14, 0.15, 1.0) if float(np.mean(tint[:3])) > 0.72 else (0.90, 0.90, 0.88, 1.0)
    sg.link(sg.mix_rgba(is_upper.outputs[0], sole_col, upper_col), b.inputs["Base Color"])
    rough = sg.node("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.56, 0.34
    sg.link(is_upper.outputs[0], rough.inputs["Value"])
    sg.link(rough.outputs[0], b.inputs["Roughness"])
    b.inputs["Specular IOR Level"].default_value = 0.55
    if "Coat Weight" in b.inputs:
        coat = sg.node("ShaderNodeMapRange")
        coat.inputs["To Min"].default_value, coat.inputs["To Max"].default_value = 0.0, 0.20
        sg.link(is_upper.outputs[0], coat.inputs["Value"])
        sg.link(coat.outputs[0], b.inputs["Coat Weight"])
        b.inputs["Coat Roughness"].default_value = 0.22
    knit = sg.node("ShaderNodeTexNoise")
    knit.inputs["Scale"].default_value, knit.inputs["Detail"].default_value = 260.0, 2.0
    sg.link(att.outputs["Vector"], knit.inputs["Vector"])
    sg.link(sg.bump(knit.outputs["Fac"], distance=0.00035, strength=0.20), b.inputs["Normal"])
    return sg.mat


def merge_skinned(name, obs, arm, col, *, tag_decal=False):
    if len(obs) <= 1:
        return list(obs)
    has_sk = all(o.data.shape_keys is not None for o in obs)
    sk_names = [kb.name for kb in obs[0].data.shape_keys.key_blocks] if has_sk else []
    if has_sk and not all([kb.name for kb in o.data.shape_keys.key_blocks] == sk_names for o in obs[1:]):
        return list(obs)
    verts_l, counts_l, lv_l, uv_l, mi_l, mats, mat_map, vg_w, v_off = [], [], [], [], [], [], {}, {}, 0
    sk_co = {sn: [] for sn in sk_names}
    for ob in obs:
        me = ob.data
        nv, nl, np_ = len(me.vertices), len(me.loops), len(me.polygons)
        if nv == 0 or np_ == 0:
            continue
        lv, pc, mi = np.empty(nl, np.int32), np.empty(np_, np.int32), np.empty(np_, np.int32)
        me.loops.foreach_get("vertex_index", lv)
        me.polygons.foreach_get("loop_total", pc)
        me.polygons.foreach_get("material_index", mi)
        # Loose (face-less) vertices are not carried over: they would sit unskinned at the rest pose.
        used = np.zeros(nv, bool)
        used[lv] = True
        keep = np.flatnonzero(used)
        remap = np.full(nv, -1, np.int32)
        remap[keep] = np.arange(len(keep), dtype=np.int32)
        verts_l.append(get_verts(me)[keep])
        if has_sk:
            for kb in me.shape_keys.key_blocks:
                sko = np.empty(nv * 3, np.float32)
                kb.data.foreach_get("co", sko)
                sk_co[kb.name].append(sko.reshape(-1, 3)[keep])
        lv_l.append(remap[lv] + v_off)
        counts_l.append(pc)
        if me.uv_layers:
            uv = np.empty(nl * 2, np.float32)
            me.uv_layers[0].data.foreach_get("uv", uv)
            uv_l.append(uv)
        else:
            uv_l.append(np.zeros(nl * 2, np.float32))
        slot_map = []
        for m in me.materials:
            key = m.as_pointer() if m is not None else 0
            if key not in mat_map:
                mat_map[key] = len(mats)
                mats.append(m)
            slot_map.append(mat_map[key])
        mi_l.append(np.asarray(slot_map, np.int32)[np.clip(mi, 0, len(slot_map) - 1)] if slot_map else mi)
        gnames = {g.index: g.name for g in ob.vertex_groups}
        for vi, v in enumerate(me.vertices):
            if not used[vi]:
                continue
            for g in v.groups:
                if (gn := gnames.get(g.group)) is not None and g.weight > 0.0:
                    vg_w.setdefault(gn, []).append((v_off + int(remap[vi]), float(g.weight)))
        v_off += len(keep)
    if not verts_l:
        return list(obs)
    me = bpy.data.meshes.new(name)
    merged_v = np.vstack(verts_l)
    fill_mesh(me, merged_v, counts=np.concatenate(counts_l), loop_verts=np.concatenate(lv_l))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(uv_l))
    me.attributes.new("rest_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", merged_v.astype(np.float32).ravel())
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.concatenate(mi_l))
    me.shade_smooth()
    new_ob = bpy.data.objects.new(name, me)
    col.objects.link(new_ob)
    for gn, pairs in vg_w.items():
        add_batched_weights(new_ob.vertex_groups.new(name=gn),
                            np.fromiter((p[0] for p in pairs), np.int32, count=len(pairs)),
                            np.fromiter((p[1] for p in pairs), np.float32, count=len(pairs)))
    if has_sk:
        src_sk = obs[0].data.shape_keys
        new_ob.shape_key_add(name=sk_names[0])
        for sn in sk_names[1:]:
            dst = new_ob.shape_key_add(name=sn, from_mix=False)
            dst.slider_min = src_sk.key_blocks[sn].slider_min
            dst.data.foreach_set("co", np.vstack(sk_co[sn]).astype(np.float32).ravel())
        link_shape_key_action(src_sk, me)
    mod = new_ob.modifiers.new("arm", "ARMATURE")
    mod.object, mod.use_deform_preserve_volume = arm, False
    if tag_decal:
        new_ob["sim2rim_decal"] = True
    for ob in obs:
        old_me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if old_me.users == 0:
            bpy.data.meshes.remove(old_me)
    return [new_ob]


def skinned_shell(name, geometry, names, mat, col):
    verts, weights, seam_ease, polys, fu = geometry
    me = bpy.data.meshes.new(name)
    fill_mesh(me, verts, polys)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(fu).astype(np.float32).ravel())
    me.shade_smooth()
    me.materials.append(mat)
    me.attributes.new("rest_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", verts.astype(np.float32).ravel())
    if name.endswith(("_jersey", "_shorts")):
        edge_dist = binding_distance(verts, polys)
        me.attributes.new("binding", "FLOAT", "POINT").data.foreach_set("value", edge_dist.astype(np.float32))
    if seam_ease is not None:
        me.attributes.new("seam_ease", "FLOAT", "POINT").data.foreach_set("value", seam_ease.astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    bind_vertex_weights(ob, names, shoe_weights(verts, names, weights) if name.endswith("_shoes") else weights)
    return ob


def cloth_folds(ob, kind, joints, J, R, H, fit, animate, fps, cuts):
    rest = get_verts(ob.data, np.float64)
    normals = np.array([v.normal[:] for v in ob.data.vertices])
    ease = np.empty(len(rest), np.float32)
    ob.data.attributes["seam_ease"].data.foreach_get("value", ease)
    hip, lateral = R.heads["pelvis"][2], rest[:, 0] / H
    height, up, curves = (rest[:, 2] - hip) / H, normalized(joints[:, J["neck"]] - joints[:, J["pelvis"]]), {}
    ob.shape_key_add(name="Basis")

    def fold(name, profile, drive):
        key = ob.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", (rest + normals * (profile * H * fit * ease)[:, None]).astype(np.float32).ravel())
        curves[(key.path_from_id("value"), 0)] = np.clip(drive, 0, 1)

    for side, sign in (("l", 1), ("r", -1)):
        x = lateral * sign
        flank = np.clip((x - 0.024) / 0.052, 0, 1)
        upper = normalized(joints[:, J[side + "_elbow"]] - joints[:, J[side + "_shoulder"]])
        thigh = normalized(joints[:, J[side + "_knee"]] - joints[:, J[side + "_hip"]])
        comp = (1 + (thigh * up).sum(1)) * 2
        if kind == "jersey":
            slope = height - ((R.heads["upperarm_" + side][2] - hip) / H - 0.07) - 0.50 * (x - 0.08)
            fold("Arm raise " + side, 0.007 * flank * np.exp(-(slope / 0.057) ** 2) * np.cos(95 * slope), (1 + (upper * up).sum(1)) * 0.6)
            waist = height - 0.038 + 0.30 * (x - 0.08)
            fold("Waist " + side, 0.003 * flank * np.exp(-(waist / 0.043) ** 2) * np.cos(110 * waist), comp)
        else:
            # A lifted thigh draws the side panel taut. Save the diagonal
            # compression folds for the front, away from the loaded seat.
            crease = height + 0.055 - 0.55 * (x - 0.07)
            front = np.clip(-rest[:, 1] / (0.06 * H), 0, 1)
            fold("Hip flex " + side, 0.0025 * flank * front * np.exp(-(crease / 0.059) ** 2) * np.cos(94 * crease), comp)
            side_pull = np.clip((x - 0.056) / 0.037, 0, 1) * np.exp(-((height + 0.035) / 0.04) ** 2)
            fold("Hip tension " + side, 0.008 * side_pull * np.clip(-height / 0.022, 0, 1), comp)
            shin = normalized(joints[:, J[side + "_ankle"]] - joints[:, J[side + "_knee"]])
            knee, leg = R.heads["calf_" + side], rest[:, 0] * sign > 0
            hem_z = rest[leg, 2].min()
            travel = (leg * np.clip((hip - rest[:, 2]) / (hip - hem_z), 0, 1) ** 2
                      * np.clip(0.65 + (rest[:, 1] - knee[1]) / (0.16 * H), 0.28, 1) * max(0.0, 0.10 * H - (hem_z - knee[2])))
            lifted, axis = rest.copy(), R.heads["thigh_" + side] - knee
            lifted[:, 2] += travel
            center = knee[:2] + (rest[:, 2:3] - knee[2]) * axis[:2] / axis[2]
            lifted[:, :2] += travel[:, None] * (axis[:2] / axis[2] + 0.23 * normalized(rest[:, :2] - center))
            key = ob.shape_key_add(name="Knee flex " + side, from_mix=False)
            key.data.foreach_set("co", lifted.astype(np.float32).ravel())
            curves[(key.path_from_id("value"), 0)] = np.clip((1 - (thigh * shin).sum(1) - 0.40) / 0.85, 0, 1)

    pelvis = joints[:, J["pelvis"]]
    lag = cloth_lag(pelvis, fps, cuts)
    left = normalized(joints[:, J["l_shoulder"]] - joints[:, J["r_shoulder"]])
    hem = np.clip((height.max() - height) / max(np.ptp(height), 1e-6), 0, 1) ** 2
    # The waistband stays anchored while slack rolls up on takeoff and
    # settles on landing. Shorts respond to the swing of each leg as well.
    if kind == "jersey":
        # Anchor the seam, then allow the loose panel to respond to motion.
        hem *= np.clip((height - 0.020) / 0.045, 0, 1)
        lag += 0.40 * cloth_lag(joints[:, J["neck"]] - pelvis, fps, cuts)
    amp = (0.010 if kind == "jersey" else 0.012) * H * fit

    def shift(label, mask, direction, drive):
        key = ob.shape_key_add(name=label, from_mix=False)
        key.slider_min = -1
        delta = (amp * mask * ease)[:, None] * np.asarray(direction)
        key.data.foreach_set("co", (rest + delta).astype(np.float32).ravel())
        curves[(key.path_from_id("value"), 0)] = np.tanh(drive)

    forward = normalized(np.cross(left, up))
    shift("Lateral hem motion", hem, [1, 0, 0], (lag * left).sum(1) / 1.7)
    shift("Forward hem motion", hem, [0, -1, 0], (lag * forward).sum(1) / 1.7)
    if kind == "jersey":
        roll = np.sin(120 * height + 14 * lateral)
        shift("Waist roll", hem, normals * (0.47 * roll[:, None]) + [0, 0, 0.8], (lag * up).sum(1) / 1.25)
    else:
        for side, sign in (("l", 1), ("r", -1)):
            swing = cloth_lag(joints[:, J[side + "_knee"]] - pelvis, fps, cuts)
            shift("Leg swing " + side, hem * leg_swing_mask(lateral, sign), [0, -0.72, 0.33], (swing * forward).sum(1) / 1.5)
    animate(ob.data.shape_keys, extra=curves)


def relax_shorts(ob, hip_z, scale):
    """Redistribute compression after the thighs rotate away from the pelvis."""
    depth = (hip_z - get_verts(ob.data)[:, 2]) / scale
    group = ob.vertex_groups.new(name="Upper shorts")
    add_batched_weights(group, np.arange(len(depth)), shorts_relaxation(depth))
    mod = ob.modifiers.new("Seat drape", "SMOOTH")
    mod.vertex_group, mod.factor, mod.iterations = group.name, 0.65, 12


def garment_shading(p, shells, s, micro_bump=True):
    trim = p.get("trim_color") or [0.9, 0.9, 0.9]
    for ob in shells:
        kind = ob.name.rsplit("_", 1)[-1]
        if kind not in ("jersey", "shorts"):
            continue
        V = get_verts(ob.data)
        if kind == "jersey" and len(ob.data.materials) > 1:
            V = V[np.unique(np.concatenate([f.vertices[:] for f in ob.data.polygons if f.material_index == 0]))]
        sg = ShaderGraph(ob.data.materials[0])
        base, att = tuple(sg.bsdf.inputs["Base Color"].default_value), sg.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="rest_co")
        sg.bsdf.inputs["Sheen Weight"].default_value = 0.16
        if "Sheen Roughness" in sg.bsdf.inputs:
            sg.bsdf.inputs["Sheen Roughness"].default_value = 0.45
        if micro_bump:
            folds = sg.node("ShaderNodeTexNoise")
            # Warp broad ridges along the grain. The height field is
            # attached to the moving panels, including the animated hem.
            warp = sg.node("ShaderNodeVectorMath", operation="MULTIPLY")
            sg.link(att.outputs["Vector"], warp.inputs[0])
            warp.inputs[1].default_value = (1.2, 1.2, 0.42)
            folds.inputs["Scale"].default_value, folds.inputs["Detail"].default_value = 17.0 / s, 1.5
            sg.link(warp.outputs[0], folds.inputs["Vector"])
            fold_nrm = sg.bump(folds.outputs["Fac"], distance=0.0085, strength=0.82)
            weave = sg.node("ShaderNodeTexNoise")
            weave.inputs["Scale"].default_value, weave.inputs["Detail"].default_value = 680 / s, 1.0
            sg.link(att.outputs["Vector"], weave.inputs["Vector"])
            sg.link(sg.bump(weave.outputs["Fac"], distance=0.00028, strength=0.34, normal=fold_nrm), sg.bsdf.inputs["Normal"])
            rmap = sg.node("ShaderNodeMapRange")
            rmap.inputs["To Min"].default_value, rmap.inputs["To Max"].default_value = 0.52, 0.72
            sg.link(weave.outputs["Fac"], rmap.inputs["Value"])
            sg.link(rmap.outputs[0], sg.bsdf.inputs["Roughness"])
        sep = sg.node("ShaderNodeSeparateXYZ")
        sg.link(att.outputs["Vector"], sep.inputs[0])
        binding = sg.node("ShaderNodeAttribute", attribute_name="binding").outputs["Fac"]
        if p.get("kind") == "referee":
            fac, accent = sg.math("GREATER_THAN", sg.math("FRACT", sg.math("DIVIDE", sep.outputs["X"], 0.075 * s)), 0.5), (0.008, 0.008, 0.008, 1.0)
        else:
            accent, ax, zz = (*trim[:3], 1.0), sg.math("ABSOLUTE", sep.outputs["X"]), sep.outputs["Z"]
            style, z0, z1 = (p.get("kit_style") or {}).get(kind, "side"), float(V[:, 2].min()), float(V[:, 2].max())
            if kind == "jersey":
                band = V[np.abs(V[:, 2] - np.percentile(V[:, 2], 60)) < 0.06]
                side_x = float(np.abs(band[:, 0]).max()) * 0.86 if len(band) else 0.2
                trim_edges = sg.math("LESS_THAN", binding, 0.012 * s)
                if style == "plain":
                    fac = trim_edges
                elif style == "pinstripe":
                    fac = sg.math("MAXIMUM", sg.math("LESS_THAN", sg.math("FRACT", sg.math("DIVIDE", sep.outputs["X"], 0.042 * s)), 0.14), trim_edges)
                elif style == "chest_band":
                    fac = sg.math("MAXIMUM", sg.math("MULTIPLY", sg.math("GREATER_THAN", zz, z0 + 0.10 * (z1 - z0)), sg.math("LESS_THAN", zz, z0 + 0.24 * (z1 - z0))), trim_edges)
                elif style == "yoke":
                    fac = sg.math("GREATER_THAN", zz, z1 - 0.13 * s)
                elif style == "gradient":
                    fac = sg.math("MAXIMUM", sg.math("MINIMUM", sg.math("MULTIPLY", sg.math("SUBTRACT", z1, zz), 0.75 / max(z1 - z0, 1e-3)), 1.0), trim_edges)
                else:
                    fac = sg.math("MAXIMUM", sg.math("GREATER_THAN", ax, side_x), trim_edges)
            else:
                side_x = float(np.abs(V[:, 0]).max()) * 0.88
                fac = (sg.math("GREATER_THAN", zz, 1e6) if style == "plain" else sg.math("LESS_THAN", zz, z0 + 0.035 * s) if style == "hem"
                       else sg.math("GREATER_THAN", zz, z1 - 0.05 * s) if style == "waist" else sg.math("GREATER_THAN", ax, side_x))
        dye = sg.mix_rgba(fac, base, accent)
        if micro_bump:
            nap = sg.math("MULTIPLY_ADD", folds.outputs["Fac"], 0.38, 0.81)
            dye = sg.mix_rgba(1.0, dye, nap, blend_type="MULTIPLY")
        edge = sg.math("LESS_THAN", binding, 0.017 * s)
        stitch = sg.math("LESS_THAN", sg.math("ABSOLUTE", sg.math("SUBTRACT", binding, 0.013 * s)), 0.0014 * s)
        shade = sg.math("SUBTRACT", sg.math("MULTIPLY_ADD", edge, -0.21, 1), sg.math("MULTIPLY", stitch, 0.26))
        if kind == "shorts":
            # The open hem exposes the reverse of the same panel. Attenuate
            # the lining's dye and sheen while retaining the knit and trim.
            inside = sg.node("ShaderNodeNewGeometry").outputs["Backfacing"]
            lining = sg.math("MULTIPLY_ADD", inside, -0.87, 1.0)
            shade = sg.math("MULTIPLY", shade, lining)
            sg.link(sg.math("MULTIPLY", lining, 0.16), sg.bsdf.inputs["Sheen Weight"])
        sg.link(sg.mix_rgba(1.0, dye, shade, blend_type="MULTIPLY"), sg.bsdf.inputs["Base Color"])


def mpfb_extras(p, d, s, materials, col):
    if "extras" not in d.files or "card" not in materials:
        return []
    want = {"hair": p.get("hair_style"), "eyebrows": p.get("eyebrows"), "eyelashes": p.get("eyelashes"),
            "eyes": p.get("eyes") if p.get("eye_texture") and "eye_tex" in materials else None}
    hc, out = np.array(p.get("hair_color", (0.01, 0.008, 0.006)), float), []
    for i, e in enumerate(json.loads(str(d["extras"]))):
        if not want.get(e["kind"]) or want[e["kind"]] != e["name"]:
            continue
        V, counts, lv, uv = d[f"x{i}_verts"] * s, d[f"x{i}_counts"], d[f"x{i}_faces"], d[f"x{i}_uvs"]
        nm = f"p{p['pid']}_{e['kind']}"
        me = bpy.data.meshes.new(nm)
        fill_mesh(me, V, counts=counts, loop_verts=lv)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
        me.shade_smooth()
        me.materials.append(materials["eye_tex"](f"{nm}_mat", p["eye_texture"]) if e["kind"] == "eyes" else
                            materials["card"](f"{nm}_mat", resolve_asset_tex(e.get("tex")),
                                              tuple(hc if e["kind"] == "hair" else hc * 0.6), _CARD_ROUGH.get(e["kind"], 0.6), strands=e["kind"] == "hair"))
        ob = bpy.data.objects.new(nm, me)
        col.objects.link(ob)
        if e["kind"] in ("hair", "eyebrows"):
            ob["sim2rim_rigid_bone"] = "head"
        else:
            ob.vertex_groups.new(name="head").add(list(range(len(V))), 1.0, "REPLACE")
        ob["sim2rim_card"] = e["kind"]
        out.append(ob)
    return out


def mpfb_shoes(p, d, s, R, materials, col, skin_weights):
    if "extras" not in d.files or not p.get("shoe_style"):
        return None
    ex = json.loads(str(d["extras"]))
    idx = [i for i, e in enumerate(ex) if e["kind"] == "clothes" and e["name"] == p["shoe_style"]]
    if not idx:
        return None
    i = idx[0]
    V, counts, lv, uv = d[f"x{i}_verts"].astype(float) * s, d[f"x{i}_counts"], d[f"x{i}_faces"], d[f"x{i}_uvs"]
    st, ankle_z, zmin = np.r_[0, np.cumsum(counts)[:-1]], float(min(R.heads["foot_l"][2], R.heads["foot_r"][2])), float(V[:, 2].min())
    low = V[:, 2] < ankle_z
    V[low, 2] = (V[low, 2] - zmin) * ankle_z / max(ankle_z - zmin, 1e-6) + 0.001
    nm = f"p{p['pid']}_shoes"
    me = bpy.data.meshes.new(nm)
    fill_mesh(me, V, counts=counts, loop_verts=lv)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.attributes.new("rest_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", V.astype(np.float32).ravel())
    me.shade_smooth()
    tint = np.clip(np.array(p.get("shoe_color", (0.8, 0.8, 0.8)))[:3] * 0.85 + 0.15, 0, 1)
    me.materials.append(shoe_material(nm + "_mat", resolve_asset_tex(ex[i].get("tex")), tuple(tint)))
    me.materials.append(materials["sock"])
    cuff = sock_cuff_faces(V, [list(lv[a:a + c]) for a, c in zip(st, counts)], ankle_z)
    me.polygons.foreach_set("material_index", cuff.astype(np.int32))
    ob = bpy.data.objects.new(nm, me)
    if cuff.any():
        R.fit_sock_limits(V[lv[np.repeat(cuff, counts)]])
    col.objects.link(ob)
    cand = np.flatnonzero(np.isin(R.dom, ["foot_l", "foot_r", "ball_l", "ball_r", "calf_l", "calf_r"]))
    tree = KDTree(len(cand))
    for k in cand:
        tree.insert(R.V[k], int(k))
    tree.balance()
    bind_vertex_weights(ob, R.names, shoe_weights(V, R.names, skin_weights[[tree.find(v)[1] for v in V]]))
    return ob


def headband(name, V, faces, lm, color, col, short_hair):
    tree = BVHTree.FromPolygons(V, faces)
    hair_tree = (BVHTree.FromPolygons([v.co for v in short_hair.data.vertices], [pl.vertices[:] for pl in short_hair.data.polygons])
                 if short_hair is not None else None)
    ears, eyes = V[lm["l_ear"] + lm["r_ear"]].mean(0), V[lm["l_eye"] + lm["r_eye"]].mean(0)
    crown, verts, quads, steps = V[lm["head_top"], 2].mean() - eyes[2], [], [], 72
    for j, (height, offset) in enumerate(((0, 0.002), (0.07, 0.0035), (0.93, 0.0035), (1, 0.002))):
        for i in range(steps):
            angle = 2 * math.pi * i / steps
            direction = Vector((math.sin(angle), -math.cos(angle), 0))
            center = Vector((0, ears[1], eyes[2] + crown * (0.24 + 0.09 * math.cos(angle) + 0.19 * height)))
            hit, _, _, _ = tree.ray_cast(center + direction * 0.4, -direction, 0.45)
            if hit is None:
                return None
            if hair_tree is not None and (outer := hair_tree.ray_cast(center + direction * 0.4, -direction, 0.45)[0]) is not None:
                hit += direction * np.clip((outer - hit).dot(direction), 0, 0.018)
            verts.append(hit + direction * offset)
            if j:
                a, b = (j - 1) * steps + i, (j - 1) * steps + (i + 1) % steps
                quads.append((a, b, b + steps, a + steps))
    me = bpy.data.meshes.new(name)
    fill_mesh(me, verts, quads)
    me.shade_smooth()
    me.materials.append(flat_mat(name, color, rough=0.85))
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob["sim2rim_rigid_bone"] = "head"
    return ob


def _decal_patch(name, shell, cx, cz, w, h, facing, mat, arm, col, eps=0.004, nx=10, nz=10, bvh_cache=None):
    sme = shell.data
    if bvh_cache is not None and shell.name in bvh_cache:
        sv_arr, sv, polys, bvh = bvh_cache[shell.name]
    else:
        sv_arr = get_verts(sme, np.float64)
        sv = [Vector(p) for p in sv_arr]
        polys = [tuple(pl.vertices) for pl in sme.polygons]
        if not polys:
            return None
        bvh = BVHTree.FromPolygons(sv, polys)
        if bvh_cache is not None:
            bvh_cache[shell.name] = (sv_arr, sv, polys, bvh)
    gnames, dirv = {g.index: g.name for g in shell.vertex_groups}, Vector((0.0, -float(facing), 0.0))
    verts, uvs, wts, ok, samples = [], [], [], [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            fx, fz = i / nx, j / nz
            x, z = cx + (fx - 0.5) * w * (-facing), cz + (fz - 0.5) * h
            loc, nrm, idx, _ = bvh.ray_cast(Vector((x, 10.0 * facing, z)), dirv)
            uvs.append((fx, fz))
            if loc is None:
                verts.append((x, 0.0, z))
                wts.append({})
                samples.append([])
                ok.append(False)
                continue
            nrm = -nrm if nrm.dot(dirv) > 0 else nrm
            verts.append(tuple(loc + (nrm * 0.5 - dirv * 0.5).normalized() * eps))
            acc, tot, sample = {}, 0.0, []
            for vi in polys[idx]:
                k = 1.0 / max((sv[vi] - loc).length, 1e-4)
                tot += k
                sample.append((vi, k))
                for g in sme.vertices[vi].groups:
                    acc[g.group] = acc.get(g.group, 0.0) + k * g.weight
            samples.append([(vi, w_ / tot) for vi, w_ in sample])
            wts.append({gnames[g]: v / tot for g, v in acc.items() if g in gnames})
            ok.append(True)
    faces = [q for j in range(nz) for i in range(nx)
             for q in ((j * (nx + 1) + i, j * (nx + 1) + i + 1, j * (nx + 1) + i + nx + 2, j * (nx + 1) + i + nx + 1),)
             if all(ok[v] for v in q)]
    if len(faces) < nx * nz:
        print(f"[sim2rim] decal {name}: {nx * nz - len(faces)}/{nx * nz} cells off the cloth"
              + (" -> skipped" if len(faces) < 0.3 * nx * nz else ""))
    if len(faces) < 0.3 * nx * nz:
        return None
    # Keep only vertices used by a face: rays that missed the cloth leave unweighted stand-ins at the rest pose.
    keep, faces = compact_vertices(len(verts), faces)
    verts, uvs, wts, samples = [[seq[i] for i in keep] for seq in (verts, uvs, wts, samples)]
    me = bpy.data.meshes.new(name)
    fill_mesh(me, verts, faces)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array([uvs[v] for q in faces for v in q], np.float32).ravel())
    if me.polygons[0].normal.dot(dirv) > 0:
        me.flip_normals()
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    groups = {}
    for vi, wd in enumerate(wts):
        for gn, wv_ in wd.items():
            if wv_ > 1e-4:
                groups.setdefault(gn, ob.vertex_groups.new(name=gn)).add([vi], float(wv_), "REPLACE")
    if sme.shape_keys:
        ob.shape_key_add(name="Basis")
        base_xyz = np.asarray(verts, np.float32)
        sk_buf = np.empty(len(sv_arr) * 3, np.float32)
        for src in list(sme.shape_keys.key_blocks)[1:]:
            src.data.foreach_get("co", sk_buf)
            delta = sk_buf.reshape(-1, 3) - sv_arr
            xyz = base_xyz.copy()
            for i, sample in enumerate(samples):
                for vi, weight in sample:
                    xyz[i] += weight * delta[vi]
            dst = ob.shape_key_add(name=src.name, from_mix=False)
            dst.slider_min = src.slider_min
            dst.data.foreach_set("co", xyz.ravel())
        link_shape_key_action(sme.shape_keys, me)
    ob.modifiers.new("arm", "ARMATURE").object = arm
    ob["sim2rim_decal"] = True
    return ob


def number_decals(p, arm, heads, s, decal_mat_fn, col, front=None, back=None, shorts=None, shells=None):
    by_name = {o.name: o for o in (shells or [])}
    jersey, shorts_sh, lay = by_name.get(f"p{p['pid']}_jersey"), by_name.get(f"p{p['pid']}_shorts"), p.get("kit_decal") or {}
    zs, width = float(heads["upperarm_l"][2]), 2.0 * abs(float(heads["upperarm_l"][0]))
    torso, out, mats, bvh_cache = zs - float(heads["pelvis"][2]), [], {}, {}
    mat_for = lambda path: mats.setdefault(path, decal_mat_fn(path))
    if jersey is not None:
        for side, facing, path in (("front", -1, front), ("back", 1, back)):
            if path and os.path.exists(path):
                L = lay.get(side) or {}
                w, h = float(L.get("w", 0.6)) * width, float(L.get("h", 0.6)) * width
                n = max(4, min(12, int(round(max(w, h) / 0.025))))
                ob = _decal_patch(f"p{p['pid']}_num_{side}", jersey, float(L.get("dx", 0.0)) * width,
                                  zs - ((0.29 if side == "front" else 0.38) - float(L.get("dz", 0.0))) * torso,
                                  w, h, facing, mat_for(path), arm, col, nx=n, nz=n, bvh_cache=bvh_cache)
                if ob is not None:
                    out.append(ob)
    if shorts_sh is not None and shorts and os.path.exists(shorts):
        L = lay.get("shorts") or {}
        sgn = 1.0 if L.get("leg", "l") == "l" else -1.0
        co = get_verts(shorts_sh.data)
        if len(leg := co[co[:, 0] * sgn > 0.02 * s]):
            w, h = float(L.get("w", 0.19)) * width, float(L.get("h", 0.19)) * width
            ob = _decal_patch(f"p{p['pid']}_shorts_mark", shorts_sh, sgn * abs(float(heads["thigh_l"][0])) * 1.08,
                              float(np.percentile(leg[:, 2], 2)) + 0.5 * h + 0.07 * width, w, h, -1, mat_for(shorts), arm, col, nx=5, nz=5)
            if ob is not None:
                out.append(ob)
    return out
