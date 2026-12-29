"""Blender-side human rig orchestrator: build skinned MakeHuman body + clothes + decals and drive from joints."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class _Figure:
    """One person's rest-pose body, as every construction step sees it."""

    person: dict
    data: dict  # the baked MakeHuman arrays
    scale: float
    verts: np.ndarray
    normals: np.ndarray
    faces: list
    triangles: np.ndarray
    bones: list[str]
    weights: np.ndarray  # vertices x bones
    regions: _Regions
    landmarks: dict
    materials: dict
    collection: object

    @property
    def tag(self):
        return f"p{self.person['pid']}"

    @property
    def hip_z(self):
        return float(self.regions.heads["pelvis"][2])

    @property
    def chest_z(self):
        return float(self.regions.heads["spine_03"][2])

    @property
    def knee_z(self):
        return 0.5 * float(self.regions.heads["calf_l"][2] + self.regions.heads["calf_r"][2])

    def centre(self, landmark):
        return self.verts[self.landmarks[landmark]].mean(0)


def _load_figure(p, materials, col, face_rng):
    d = fit_build(_load_human_npz(p["human_npz"]), float(p.get("build", 1.0)))
    s = float(p["height"]) / float(d["height"])
    V = d["verts"] * s
    facial.identity(V, face_rng, s)
    counts, fv = d["face_counts"], d["face_verts"]
    starts, names = np.r_[0, np.cumsum(counts)[:-1]], [str(n) for n in d["bone_names"]]
    triangles = _triangulate(counts, fv)
    weights = np.zeros((len(V), len(names)))
    weights[d["w_vert"], d["w_bone"]] = d["w_val"]
    return _Figure(p, d, s, V, _vertex_normals(V, triangles), [list(fv[a:a + c]) for a, c in zip(starts, counts)],
                   triangles, names, weights, _Regions(d, V, s), _face_landmarks(V, d, names), materials, col)


def _accessories(fig, regions, cuff_bones, hair):
    """Add worn accessories to `regions`. Return the headband meshes and the undershirt, which are not body shells."""
    p, s, bands, undershirt = fig.person, fig.scale, [], None
    for i, a in enumerate(p.get("acc") or ()):
        if a["t"] == "undershirt":
            undershirt = a
        elif a["t"] == "headband":
            under = hair if p.get("hair_style") in ("short01", "short02", "short04") else None
            band = _headband(f"{fig.tag}_headband", fig.verts, fig.faces, fig.landmarks, a["color"], fig.collection, under)
            if band is not None:
                bands.append(band)
        elif len(fids := fig.regions.accessory(a)):
            sides = ("l", "r") if a["t"] == "tights" else (a.get("side", "l"),)
            cuff_bones[f"acc{i}"] = [b + "_" + side for side in sides for b in _ACC_LIMB.get(a["t"], ())]
            regions[f"acc{i}"] = (fids, _ACC_OFF.get(a["t"], 0.004) * s,
                                  _flat_mat(f"{fig.tag}_acc{i}", a.get("color", (0.02, 0.02, 0.02))))
    return bands, undershirt


def _dress(fig, shorts, ease, seed, has_shoes, hair, add_folds):
    """Build every garment that is offset from the skin.

    Returns the meshes, the undershirt, the shoe shell when there is no modelled shoe, the shoulder strip
    under the jersey binding, and the skin patch that closes it."""
    p, d, s, V, R = fig.person, fig.data, fig.scale, fig.verts, fig.regions
    hip_z, chest_z, materials = fig.hip_z, fig.chest_z, fig.materials
    fit = float(p.get("kit_fit", 1.0))
    shorts_fit = fit * np.random.default_rng([seed, p["pid"], 704]).uniform(0.83, 1.17)
    # Region: (faces, offset from the skin, material).
    regions = {"jersey": (d["reg_jersey"], _jersey_offset(V, hip_z, chest_z, s, fit), materials["jersey"]),
               "shorts": (shorts, (0.013 + 0.014 * np.clip((hip_z - V[:, 2]) / (0.10 * s), 0, 1)) * s, materials["shorts"])}
    if not has_shoes:
        regions["shoes"] = (d["reg_shoes"], 0.010 * s, materials["shoe"])
    cuff_bones = {"socks": ["calf_l", "calf_r"]}
    if p.get("long_socks") and not R.sock_limit:
        regions["socks"] = (d["reg_socks"], 0.004 * s, materials["sock"])
        if len(d["reg_socks"]):
            R.fit_sock_limits(V[np.concatenate([fig.faces[f] for f in d["reg_socks"]])])
    shells, undershirt = _accessories(fig, regions, cuff_bones, hair)

    surface = BVHTree.FromPolygons(V, fig.triangles, all_triangles=True), fig.triangles
    edges = _boundary_edges([fig.faces[i] for i in d["reg_jersey"]])
    shoulder = np.unique(edges[np.all(V[edges, 2] > chest_z, axis=1)])
    strip = np.setdiff1d(R.faces(np.isin(np.arange(len(V)), shoulder)), np.union1d(d["reg_jersey"], shorts))
    skin_patch = shoe_shell = None
    for name, (fids, offset, material) in regions.items():
        if not len(fids):
            continue
        jersey, short = name == "jersey", name == "shorts"
        geometry, patch = _shell_geometry(
            V, fig.normals, d["face_counts"], d["face_verts"], d["face_uvs"], d["uvs"], fids, offset, surface,
            fig.weights, fig.bones, [(R.heads[b], R.tails[b]) for b in cuff_bones.get(name, ())],
            ease if jersey or short else None, (hip_z, fig.knee_z, s, shorts_fit) if short else None,
            (hip_z, chest_z, s) if jersey else None, strip if jersey else (),
        )
        shells.append(_shell(f"{fig.tag}_{name}", geometry, fig.bones, material, fig.collection))
        if jersey:
            skin_patch = patch
        if name == "shoes":
            shoe_shell = shells[-1]
        if jersey or short:
            add_folds(shells[-1], name, 0.55 + 0.45 * fit)
    return shells, undershirt, shoe_shell, strip, skin_patch


def _undershirt(fig, mesh, verts, undershirt):
    """Paint a compression tee onto the skin.

    The tee meets the exact cut of the two jersey armholes. An offset shell here would poke through the binding."""
    s, R = fig.scale, fig.regions
    coverage = np.full(len(verts), -1.0)
    for side, sign in (("l", 1), ("r", -1)):
        bone = "upperarm_" + side
        head, axis = R.heads[bone], R.tails[bone] - R.heads[bone]
        t = (verts - head) @ axis / max(axis @ axis, 1e-12)
        upper = np.minimum(verts[:, 0] * sign - abs(head[0]) * 0.51, verts[:, 2] - fig.chest_z)
        upper = np.minimum(upper, head[2] + 0.135 * s - verts[:, 2])
        coverage = np.maximum(coverage, np.minimum(upper, (undershirt.get("to", 0.5) - t) * np.linalg.norm(axis)))
    mesh.attributes.new("sleeve", "FLOAT", "POINT").data.foreach_set("value", coverage.astype(np.float32))
    sg = ShaderGraph(fig.materials["skin"])
    tee = sg.node("ShaderNodeBsdfDiffuse")
    tee.inputs["Color"].default_value = (*undershirt.get("color", (0.02, 0.02, 0.02))[:3], 1.0)
    mix = sg.node("ShaderNodeMixShader")
    sg.link(sg.math("GREATER_THAN", sg.node("ShaderNodeAttribute", attribute_name="sleeve").outputs["Fac"], 0), mix.inputs[0])
    sg.link(sg.bsdf.outputs[0], mix.inputs[1])
    sg.link(tee.outputs[0], mix.inputs[2])
    sg.link(mix.outputs[0], sg.output.inputs["Surface"])


def _body_object(fig, hidden, skin_patch, undershirt):
    """Create the skin mesh from the faces that no garment covers."""
    p, d, s, V, R, me_name = fig.person, fig.data, fig.scale, fig.verts, fig.regions, f"{fig.tag}_body"
    starts = np.cumsum(d["face_counts"])[:-1]
    kept = [i for i in range(len(d["face_mat"])) if i not in hidden]
    verts, weights, faces, uv, material_ids = _body_geometry(
        V, fig.weights, fig.faces, np.split(d["uvs"][d["face_uvs"]], starts), d["face_mat"], kept, skin_patch)
    me = bpy.data.meshes.new(me_name)
    fill_mesh(me, verts, faces)
    # Texture coordinates must travel with the tissue, even across cuts
    # and rig deformation. Local object space here is the court frame.
    me.attributes.new("rest_co", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", verts.astype(np.float32).ravel())
    warmth = np.zeros(len(verts))
    for side in ("l", "r"):
        for joint, radius in (("lowerarm", 0.117), ("hand", 0.111), ("calf", 0.14)):
            delta = (verts - R.heads[joint + "_" + side]) / (s * radius)
            warmth = np.maximum(warmth, np.exp(-(delta * delta).sum(1)))
    me.attributes.new("skin_warmth", "FLOAT", "POINT").data.foreach_set("value", warmth.astype(np.float32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(uv).astype(np.float32).ravel())
    for name in ("skin", "eye"):
        me.materials.append(fig.materials[name])
    if undershirt:
        _undershirt(fig, me, verts, undershirt)
    me.polygons.foreach_set("material_index", material_ids.astype(np.int32))
    me.shade_smooth()
    body = bpy.data.objects.new(me_name, me)
    fig.collection.objects.link(body)
    bind_vertex_weights(body, fig.bones, weights)
    if p.get("hair", True) and p.get("hair_style") in (None, *_CAP_UNDER):
        head = np.r_[R.dom == "head", np.zeros(len(verts) - len(V), bool)]
        me.attributes.new("scalp_distance", "FLOAT", "POINT").data.foreach_set(
            "value", facial.scalp_field(verts, head, fig.landmarks))
    return body


def _armature(fig):
    """Create the rest skeleton. Driven bones are unparented, because their poses are solved in world space."""
    d, R, names = fig.data, fig.regions, fig.bones
    data = bpy.data.armatures.new(f"{fig.tag}_rig")
    arm = bpy.data.objects.new(f"{fig.tag}_rig", data)
    fig.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    edit = {}
    for name, roll in zip(names, d["bone_rolls"]):
        bone, head, tail = data.edit_bones.new(name), R.heads[name], R.tails[name]
        bone.head = Vector(head)
        bone.tail = Vector(head + [0, 0, 0.02] if np.linalg.norm(tail - head) < 1e-4 else tail)
        bone.roll, bone.use_deform, edit[name] = float(roll), True, bone
    for name, parent in zip(names, map(str, d["bone_parents"])):
        if name in BONE_MAP:
            edit[name].parent = None
        elif parent in edit:
            edit[name].parent, edit[name].use_connect = edit[parent], False
    bpy.ops.object.mode_set(mode="OBJECT")
    for bone in data.bones:
        bone.inherit_scale = "NONE"
    return arm


def _attach(fig, arm, objects):
    """Parent rigid gear to its bone and skin everything else to the armature."""
    for ob in objects:
        if (name := ob.get("sim2rim_rigid_bone")) and name in arm.data.bones:
            bone = arm.data.bones[name]
            ob.parent, ob.parent_type, ob.parent_bone = arm, "BONE", name
            ob.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0.0, float(bone.length), 0.0))).inverted()
        else:
            mod = ob.modifiers.new("arm", "ARMATURE")
            mod.object, mod.use_deform_preserve_volume = arm, False
            if ob.name.endswith("_shorts"):
                _relax_shorts(ob, fig.hip_z, fig.scale)


def _merge_layers(fig, arm, shells, decals):
    """Merge the plain gear and the jersey numbers, which need no object of their own."""
    gear = [o for o in shells if o.data.shape_keys is None and not o.get("sim2rim_rigid_bone")
            and not o.get("sim2rim_card") and not o.name.endswith(("_jersey", "_shorts"))]
    separate = [o for o in shells if o not in gear]
    if len(gear) > 1:
        gear = _merge_skinned(f"{fig.tag}_gear", gear, arm, fig.collection)
    numbers = [o for o in decals if o.name.endswith(("_num_front", "_num_back"))]
    others = [o for o in decals if o not in numbers]
    if len(numbers) > 1:
        numbers = _merge_skinned(f"{fig.tag}_num_decals", numbers, arm, fig.collection, tag_decal=True)
    return separate + gear + numbers + others


def build_human(p, J, joints, materials, col, animate_fn, decal_mat_fn=None, seed=0, fps=30,
                ball=None, cuts=None, releases=(), ball_radius=0.1194, possession=None, micro_bump=True, court=None):
    """Create body, clothes, rig, and decals for person `p` (`joints: [T, NJ, 3]`). Returns `(objs, arm)`."""
    face_rng = np.random.default_rng([seed, p["pid"], 4807])
    fig = _load_figure(p, materials, col, face_rng)
    d, s, V, R, H = fig.data, fig.scale, fig.verts, fig.regions, float(p["height"])
    extras = _mpfb_extras(p, d, s, materials, col)
    parts = {ob["sim2rim_card"]: ob for ob in extras}

    shorts = R.shorts(float(p["shorts_len"]) if p.get("shorts_len") is not None else 0.065)
    ease = _sew_uniform(V, fig.normals, fig.weights, fig.faces, np.union1d(d["reg_jersey"], shorts), s, R.heads["spine_03"][2])
    fig.normals = _vertex_normals(V, fig.triangles)
    shoes = _mpfb_shoes(p, d, s, R, materials, col, fig.weights)

    def add_folds(garment, name, strength):
        _cloth_folds(garment, name, joints, J, R, H, strength, animate_fn, fps, cuts)

    shells, undershirt, shoe_shell, strip, skin_patch = _dress(
        fig, shorts, ease, seed, shoes is not None, parts.get("hair"), add_folds)
    _garment_shading(p, shells, s, micro_bump=micro_bump)

    cut = fig.knee_z + 0.42 * (fig.hip_z - fig.knee_z)
    hidden = {*d["reg_jersey"], *strip, *(i for i in shorts if V[fig.faces[i], 2].min() > cut)}
    if shoes is not None:
        hidden.update(d["reg_shoes"])
    if "eyes" in parts:
        hidden.update(np.flatnonzero(np.asarray(d["face_mat"]) == 1))
    body = _body_object(fig, hidden, skin_patch, undershirt)

    shells += extras
    cuts = np.zeros(len(joints), dtype=bool) if cuts is None else cuts
    facial.expressions(body, parts.get("eyelashes"), p.get("eyelashes"), s, json.loads(str(d["macro"]))["race"],
                       fps, joints[:, J["pelvis"]], cuts, face_rng, len(V), animate=animate_fn)
    if "eyes" in parts and ball is not None:
        facial.gaze(parts["eyes"], joints, J, ball, fps, cuts, animate_fn)
    if shoes is not None:
        shells.append(shoes)

    arm = _armature(fig)
    _attach(fig, arm, [body] + shells)
    across = fig.centre("l_ear") - fig.centre("r_ear")
    facing = np.cross(fig.centre("nose") - 0.5 * (fig.centre("l_ear") + fig.centre("r_ear")), across)
    kp_override = pose_bones(
        arm, joints, J, animate_fn, head_rest=(facing, across), ball=ball, releases=releases, fps=fps, cuts=cuts,
        shoes=shoes if shoes is not None else shoe_shell, height=H, ball_radius=ball_radius,
        hand_mesh=(V, fig.bones, d["w_bone"], d["w_vert"], d["w_val"]), possession=possession, court=court,
    )
    body["landmarks"], body["kp_override"] = json.dumps(fig.landmarks), json.dumps(kp_override)

    textures = {name: p.get(f"kit_{name}_texture") for name in ("front", "back", "shorts")}
    decals = []
    if any(textures.values()) and decal_mat_fn:
        decals = _number_decals(p, arm, R.heads, s, decal_mat_fn, col, shells=shells, **textures)
    return [body] + _merge_layers(fig, arm, shells, decals), arm


__all__ = ["BONE_MAP", "_CAP_UNDER", "build_human", "helper_joints", "pose_bones", "solve_pose"]
