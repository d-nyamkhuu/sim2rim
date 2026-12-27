"""Blender-side human rig orchestrator: build skinned MakeHuman body + clothes + decals and drive from joints."""
from __future__ import annotations

import json

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from sim2rim.render import faces as facial
from sim2rim.render.body_profile import fit_build
from sim2rim.render.bl_dsl import ShaderGraph, bind_vertex_weights, fill_mesh
from sim2rim.render.garment_geom import (
    _Regions, _body_geometry, _boundary_edges, _face_landmarks,
    _jersey_offset, _sew_uniform, _shell_geometry, _triangulate, _vertex_normals,
)
from sim2rim.render.garments import (
    _CAP_UNDER, _cloth_folds, _flat_mat, _garment_shading, _headband,
    _merge_skinned, _mpfb_extras, _mpfb_shoes, _number_decals, _relax_shorts, _shell,
)
from sim2rim.render.rig_pose import BONE_MAP, helper_joints, pose_bones, solve_pose

_ACC_OFF = {"wristband": 0.006, "elbow_pad": 0.008, "knee_sleeve": 0.006}
_ACC_LIMB = {"arm_sleeve": ("upperarm", "lowerarm"), "elbow_pad": ("upperarm", "lowerarm"), "wristband": ("lowerarm",),
             "leg_sleeve": ("thigh", "calf"), "knee_sleeve": ("thigh", "calf"), "tights": ("thigh", "calf")}
_HUMAN_NPZ_CACHE: dict[str, dict] = {}


class _CachedNpz(dict):
    @property
    def files(self):
        return list(self.keys())


def _load_human_npz(path: str):
    if (cached := _HUMAN_NPZ_CACHE.get(path)) is not None:
        return cached
    with np.load(path) as f:
        data = _CachedNpz({k: f[k] for k in f.files})
    if len(_HUMAN_NPZ_CACHE) >= 32:
        _HUMAN_NPZ_CACHE.pop(next(iter(_HUMAN_NPZ_CACHE)))
    _HUMAN_NPZ_CACHE[path] = data
    return data


def build_human(p, J, joints, materials, col, animate_fn, decal_mat_fn=None, seed=0, fps=30,
                ball=None, cuts=None, releases=(), ball_radius=0.1194, possession=None, micro_bump=True, court=None):
    """Create body, clothes, rig, and decals for person `p` (`joints: [T, NJ, 3]`). Returns `(objs, arm)`."""
    d, H = _load_human_npz(p["human_npz"]), float(p["height"])
    d = fit_build(d, float(p.get("build", 1.0)))
    s = H / float(d["height"])
    V = d["verts"] * s
    face_rng = np.random.default_rng([seed, p["pid"], 4807])
    facial.identity(V, face_rng, s)

    counts, fv, fuv, uvs = d["face_counts"], d["face_verts"], d["face_uvs"], d["uvs"]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    faces, names = [list(fv[a:a + c]) for a, c in zip(starts, counts)], [str(n) for n in d["bone_names"]]
    wb, wv, ww = d["w_bone"], d["w_vert"], d["w_val"]
    triangles = _triangulate(counts, fv)
    N = _vertex_normals(V, triangles)

    shells, R, lm = [], _Regions(d, V, s), _face_landmarks(V, d, names)
    extras = _mpfb_extras(p, d, s, materials, col)
    parts = {ob["sim2rim_card"]: ob for ob in extras}
    skin_weights = np.zeros((len(V), len(names)))
    skin_weights[wv, wb] = ww

    shorts_f = R.shorts(float(p["shorts_len"]) if p.get("shorts_len") is not None else 0.065)
    covered = np.union1d(d["reg_jersey"], shorts_f)
    ease = _sew_uniform(V, N, skin_weights, faces, covered, s, R.heads["spine_03"][2])
    N = _vertex_normals(V, triangles)
    shoes_ob = sole_mesh = _mpfb_shoes(p, d, s, R, materials, col, skin_weights)

    zv, hip_z, chest_z = V[:, 2], float(R.heads["pelvis"][2]), float(R.heads["spine_03"][2])
    knee_z = 0.5 * float(R.heads["calf_l"][2] + R.heads["calf_r"][2])
    fit = float(p.get("kit_fit", 1.0))
    shorts_fit = fit * np.random.default_rng([seed, p["pid"], 704]).uniform(0.83, 1.17)
    reg = {"jersey": (d["reg_jersey"], _jersey_offset(V, hip_z, chest_z, s, fit), materials["jersey"]),
           "shorts": (shorts_f, (0.013 + 0.014 * np.clip((hip_z - zv) / (0.10 * s), 0, 1)) * s, materials["shorts"])}
    if shoes_ob is None:
        reg["shoes"] = (d["reg_shoes"], 0.010 * s, materials["shoe"])
    cuff_bones = {"socks": ["calf_l", "calf_r"]}
    if p.get("long_socks") and not R.sock_limit:
        reg["socks"] = (d["reg_socks"], 0.004 * s, materials["sock"])
        if len(d["reg_socks"]):
            R.fit_sock_limits(V[np.concatenate([faces[f] for f in d["reg_socks"]])])
    undershirt = None
    for ai, a in enumerate(p.get("acc") or ()):
        if a["t"] == "undershirt":
            undershirt = a
            continue
        if a["t"] == "headband":
            sh = parts.get("hair") if p.get("hair_style") in ("short01", "short02", "short04") else None
            if (band := _headband(f"p{p['pid']}_headband", V, faces, lm, a["color"], col, sh)) is not None:
                shells.append(band)
        elif len(fids := R.accessory(a)):
            sides = ("l", "r") if a["t"] == "tights" else (a.get("side", "l"),)
            cuff_bones[f"acc{ai}"] = [b + "_" + sd for sd in sides for b in _ACC_LIMB.get(a["t"], ())]
            reg[f"acc{ai}"] = (fids, _ACC_OFF.get(a["t"], 0.004) * s, _flat_mat(f"p{p['pid']}_acc{ai}", a.get("color", (0.02, 0.02, 0.02))))

    surface = BVHTree.FromPolygons(V, triangles, all_triangles=True), triangles
    j_edges = _boundary_edges([faces[i] for i in d["reg_jersey"]])
    shoulder = np.unique(j_edges[np.all(V[j_edges, 2] > chest_z, axis=1)])
    strip_ids = np.setdiff1d(R.faces(np.isin(np.arange(len(V)), shoulder)), covered)
    skin_patch = None
    for nm, (fids, off, mat) in reg.items():
        if not len(fids):
            continue
        geom, patch = _shell_geometry(
            V, N, counts, fv, fuv, uvs, fids, off, surface, skin_weights, names,
            [(R.heads[b], R.tails[b]) for b in cuff_bones.get(nm, ())],
            ease if nm in ("jersey", "shorts") else None, (hip_z, knee_z, s, shorts_fit) if nm == "shorts" else None,
            (hip_z, chest_z, s) if nm == "jersey" else None, strip_ids if nm == "jersey" else (),
        )
        if nm == "jersey":
            skin_patch = patch
        shells.append(_shell(f"p{p['pid']}_{nm}", geom, names, mat, col))
        if nm == "shoes":
            sole_mesh = shells[-1]
        if nm in ("jersey", "shorts"):
            _cloth_folds(shells[-1], nm, joints, J, R, H, 0.55 + 0.45 * fit, animate_fn, fps, cuts)
    _garment_shading(p, shells, s, micro_bump=micro_bump)

    drop_eyes = any(o.get("sim2rim_card") == "eyes" for o in extras)
    hide = set(d["reg_jersey"]) | set(strip_ids) | {i for i in shorts_f if V[faces[i], 2].min() > knee_z + 0.42 * (hip_z - knee_z)}
    if shoes_ob is not None:
        hide.update(d["reg_shoes"])
    kept = [i for i, mi in enumerate(d["face_mat"]) if i not in hide and not (drop_eyes and mi == 1)]
    verts, weights, body_faces, body_uv, body_mats = _body_geometry(
        V, skin_weights, faces, np.split(uvs[fuv], starts[1:]), d["face_mat"], kept, skin_patch)
    me = bpy.data.meshes.new(f"p{p['pid']}_body")
    fill_mesh(me, verts, body_faces)
    # Texture coordinates must travel with the tissue, even across cuts
    # and rig deformation. Local object space here is the court frame.
    me.attributes.new("rest_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", verts.astype(np.float32).ravel())
    warmth = np.zeros(len(verts))
    for side in ("l", "r"):
        for joint, radius in (("lowerarm", 0.117), ("hand", 0.111), ("calf", 0.14)):
            delta = (verts - R.heads[joint + "_" + side]) / (s * radius)
            warmth = np.maximum(warmth, np.exp(-(delta * delta).sum(1)))
    me.attributes.new("skin_warmth", "FLOAT", "POINT").data.foreach_set("value", warmth.astype(np.float32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(body_uv).astype(np.float32).ravel())
    for m in (materials["skin"], materials["eye"]):
        me.materials.append(m)
    if undershirt:
        # The compression tee meets the exact cut of the two jersey
        # armholes. An offset shell here would poke through the binding.
        coverage = np.full(len(verts), -1.0)
        for side, sign in (("l", 1), ("r", -1)):
            bone = "upperarm_" + side
            head, axis = R.heads[bone], R.tails[bone] - R.heads[bone]
            t = (verts - head) @ axis / max(axis @ axis, 1e-12)
            upper = np.minimum(verts[:, 0] * sign - abs(head[0]) * 0.51, verts[:, 2] - chest_z)
            upper = np.minimum(upper, head[2] + 0.135 * s - verts[:, 2])
            coverage = np.maximum(coverage, np.minimum(upper, (undershirt.get("to", 0.5) - t) * np.linalg.norm(axis)))
        me.attributes.new("sleeve", "FLOAT", "POINT").data.foreach_set("value", coverage.astype(np.float32))
        sg = ShaderGraph(materials["skin"])
        tee = sg.node("ShaderNodeBsdfDiffuse")
        tee.inputs["Color"].default_value = (*undershirt.get("color", (0.02, 0.02, 0.02))[:3], 1.0)
        mix = sg.node("ShaderNodeMixShader")
        sg.link(sg.math("GREATER_THAN", sg.node("ShaderNodeAttribute", attribute_name="sleeve").outputs["Fac"], 0), mix.inputs[0])
        sg.link(sg.bsdf.outputs[0], mix.inputs[1])
        sg.link(tee.outputs[0], mix.inputs[2])
        sg.link(mix.outputs[0], sg.output.inputs["Surface"])
    me.polygons.foreach_set("material_index", body_mats.astype(np.int32))
    me.shade_smooth()
    body = bpy.data.objects.new(f"p{p['pid']}_body", me)
    col.objects.link(body)
    bind_vertex_weights(body, names, weights)
    if p.get("hair", True) and p.get("hair_style") in (None, *_CAP_UNDER):
        me.attributes.new("scalp_distance", "FLOAT", "POINT").data.foreach_set(
            "value", facial.scalp_field(verts, np.r_[R.dom == "head", np.zeros(len(verts) - len(V), bool)], lm))

    shells += extras
    cuts = np.zeros(len(joints), dtype=bool) if cuts is None else cuts
    facial.expressions(body, parts.get("eyelashes"), p.get("eyelashes"), s, json.loads(str(d["macro"]))["race"],
                       fps, joints[:, J["pelvis"]], cuts, face_rng, len(V), animate=animate_fn)
    if "eyes" in parts and ball is not None:
        facial.gaze(parts["eyes"], joints, J, ball, fps, cuts, animate_fn)
    if shoes_ob is not None:
        shells.append(shoes_ob)

    arm_d = bpy.data.armatures.new(f"p{p['pid']}_rig")
    arm = bpy.data.objects.new(f"p{p['pid']}_rig", arm_d)
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for i, n in enumerate(names):
        b, head, tl = arm_d.edit_bones.new(n), R.heads[n], R.tails[n]
        b.head, b.tail = Vector(head), Vector(head + [0, 0, 0.02] if np.linalg.norm(tl - head) < 1e-4 else tl)
        b.roll, b.use_deform, eb[n] = float(d["bone_rolls"][i]), True, b
    for i, n in enumerate(names):
        par = str(d["bone_parents"][i])
        if n in BONE_MAP:
            eb[n].parent = None
        elif par and par in eb:
            eb[n].parent, eb[n].use_connect = eb[par], False
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in arm_d.bones:
        b.inherit_scale = "NONE"

    for ob in [body] + shells:
        if (bn := ob.get("sim2rim_rigid_bone")) and bn in arm_d.bones:
            b = arm_d.bones[bn]
            ob.parent, ob.parent_type, ob.parent_bone = arm, "BONE", bn
            ob.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0.0, float(b.length), 0.0))).inverted()
        else:
            mod = ob.modifiers.new("arm", "ARMATURE")
            mod.object, mod.use_deform_preserve_volume = arm, False
            if ob.name.endswith("_shorts"):
                _relax_shorts(ob, hip_z, s)

    c_lm = lambda n: V[lm[n]].mean(0)
    s_r = c_lm("l_ear") - c_lm("r_ear")
    kp_override = pose_bones(
        arm, joints, J, animate_fn, head_rest=(np.cross(c_lm("nose") - 0.5 * (c_lm("l_ear") + c_lm("r_ear")), s_r), s_r),
        ball=ball, releases=releases, fps=fps, cuts=cuts, shoes=sole_mesh, height=H, ball_radius=ball_radius,
        hand_mesh=(V, names, wb, wv, ww), possession=possession, court=court,
    )
    body["landmarks"], body["kp_override"] = json.dumps(lm), json.dumps(kp_override)

    kit_tex = {kk: p.get(f"kit_{kk}_texture") for kk in ("front", "back", "shorts")}
    decals = _number_decals(p, arm, R.heads, s, decal_mat_fn, col, shells=shells, **kit_tex) if any(kit_tex.values()) and decal_mat_fn else []
    gear_obs = [o for o in shells if o.data.shape_keys is None and not o.get("sim2rim_rigid_bone")
                and not o.get("sim2rim_card") and not o.name.endswith(("_jersey", "_shorts"))]
    keep_shells = [o for o in shells if o not in gear_obs]
    if len(gear_obs) > 1:
        gear_obs = _merge_skinned(f"p{p['pid']}_gear", gear_obs, arm, col)
    j_decals = [o for o in decals if o.name.endswith(("_num_front", "_num_back"))]
    other_decals = [o for o in decals if o not in j_decals]
    if len(j_decals) > 1:
        j_decals = _merge_skinned(f"p{p['pid']}_num_decals", j_decals, arm, col, tag_decal=True)
    return [body] + keep_shells + gear_obs + j_decals + other_decals, arm


__all__ = ["BONE_MAP", "_CAP_UNDER", "build_human", "helper_joints", "pose_bones", "solve_pose"]
