"""Instanced spectator meshes, appearance and animation for Blender venues."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import bpy
import numpy as np

from sim2rim.core.paths import spectator_files
from sim2rim.render.bl_dsl import ShaderGraph, animate, fill_mesh, set_ray_visibility


def crowd_material(team_cols, dim: float = 1.0, team_share: float = 0.14):
    sg = ShaderGraph.new("crowd_people")
    sg.bsdf.inputs["Roughness"].default_value, sg.bsdf.inputs["Specular IOR Level"].default_value = 0.85, 0.2
    at, r = sg.node("ShaderNodeAttribute", attribute_name="Col"), sg.node("ShaderNodeObjectInfo").outputs["Random"]
    r2, r3, r4 = (sg.math("FRACT", sg.math("MULTIPLY", r, k)) for k in (7.31, 13.73, 29.17))
    hsv = sg.node("ShaderNodeHueSaturation")
    sg.link(at.outputs["Color"], hsv.inputs["Color"])
    sg.link(r, hsv.inputs["Hue"])
    sg.link(sg.math("ADD", sg.math("MULTIPLY", sg.math("POWER", r2, 2.0), 1.0), 0.15), hsv.inputs["Saturation"])
    sg.link(sg.math("ADD", sg.math("MULTIPLY", sg.math("POWER", r3, 1.6), 0.95), 0.38), hsv.inputs["Value"])
    c0 = team_cols[0] if team_cols else (0.6, 0.1, 0.1)
    c1 = team_cols[1] if len(team_cols) > 1 else c0
    tc = sg.mix_rgba(sg.math("GREATER_THAN", r4, 0.75), (*c0[:3], 1.0), (*c1[:3], 1.0))
    # Modulate even team shirts by baked brightness to retain seams,
    # folds and collar contrast. The mask excludes trousers and shoes.
    luma = sg.node("ShaderNodeRGBToBW")
    sg.link(at.outputs["Color"], luma.inputs["Color"])
    shade = sg.math("ADD", sg.math("SQRT", luma.outputs[0]), 0.26)
    tc = sg.mix_rgba(1.0, tc, sg.math("MINIMUM", shade, 1.0), blend_type="MULTIPLY")
    fan = sg.mix_rgba(sg.math("LESS_THAN", sg.math("FRACT", sg.math("MULTIPLY", r, 3.77)), team_share), hsv.outputs["Color"], tc)
    out = sg.mix_rgba(at.outputs["Alpha"], at.outputs["Color"], fan)
    if dim != 1.0:
        out = sg.mix_rgba(1.0, out, (dim, dim, dim, 1.0), blend_type="MULTIPLY")
    cap = sg.node("ShaderNodeVectorMath", operation="MINIMUM")
    sg.link(out, cap.inputs[0])
    cap.inputs[1].default_value = (0.9, 0.9, 0.9)
    sg.link(cap.outputs[0], sg.bsdf.inputs["Base Color"])
    return sg.mat


def _fit_spectator(vertices, pose: str) -> np.ndarray:
    v = np.array(vertices, dtype=float)
    v[:, 2] -= v[:, 2].min()
    seated = pose.startswith("sit")
    v *= (1.28 if seated else 1.75) / v[:, 2].max()
    if seated:
        x, y, z = v.T.copy()
        lat = np.abs(y) - 0.095
        b = np.clip((0.80 - z) / 0.16, 0, 1) * np.clip((x + 0.03) / 0.16, 0, 1) * np.clip(np.abs(y) / 0.10, 0, 1)
        b = b ** 2 * (3 - 2 * b)
        for sign in (-1, 1):
            leg = (y * sign > 0) & (z < 0.62) & (x > 0.10)
            if leg.any():
                ang = np.arctan2(lat[leg], x[leg]) - np.arcsin(np.clip(0.145 / np.hypot(x[leg], lat[leg]), 0, 1))
                side = y * sign > 0
                turn = np.clip(ang.max(), 0, math.radians(35)) * b[side]
                v[side, 0] = x[side] * np.cos(turn) + lat[side] * np.sin(turn)
                v[side, 1] = sign * (0.095 + lat[side] * np.cos(turn) - x[side] * np.sin(turn))
    return v


def _fits_seat(vertices) -> bool:
    lo = vertices[vertices[:, 2] < 0.62]
    return float(np.max(np.abs(lo[:, 1]) + 0.035 * np.abs(lo[:, 0]))) * 1.05 + 0.027 < 0.30


@lru_cache(maxsize=1)
def _cached_proto_specs(archives) -> list[dict]:
    specs = []
    for p, _mtime, _size in archives:
        with np.load(p) as d:
            pose = str(d["pose"])
            # Earlier external asset roots used unscaled, single-level people.
            legacy = "far_V" not in d
            for prefix in (("",) if legacy else ("", "far_")):
                v, f, c, mask = (d[prefix + key] for key in ("V", "F", "C", "M"))
                if legacy:
                    v = _fit_spectator(v, pose)
                    if pose.startswith("sit") and not _fits_seat(v):
                        continue
                rgba = np.ones((len(f), 3, 4), np.float32)
                rgba[..., :3] = c / np.float32(255)
                rgba[..., 3] = mask[:, None]
                band = v[(v[:, 2] > 0.62) & (v[:, 2] < 0.91)]
                specs.append({
                    "name": "crowd_" + prefix + p.stem,
                    "V": np.ascontiguousarray(v, np.float32),
                    "counts": np.full(len(f), 3, np.int32),
                    "lv": f.astype(np.int32).reshape(-1),
                    "rgba": rgba.reshape(-1),
                    "pose": pose,
                    "sole_z": float(v[:, 2].min()),
                    "desk_clear": bool(len(band) and np.linalg.norm(band[:, :2], axis=1).max() * 1.05 < 0.45),
                    "far": bool(prefix),
                    "legacy": legacy,
                })
    return specs


def load_protos(root: str, mat) -> dict:
    out = {"sit": [], "stand": [], "far": {"sit": [], "stand": []}}
    files = spectator_files(root)
    archives = []
    for path in files:
        stat = path.stat()
        archives.append((path, stat.st_mtime_ns, stat.st_size))
    for sp in _cached_proto_specs(tuple(archives)):
        me = bpy.data.meshes.new(sp["name"])
        fill_mesh(me, sp["V"], counts=sp["counts"], loop_verts=sp["lv"])
        me.color_attributes.new("Col", "BYTE_COLOR", "CORNER").data.foreach_set("color_srgb", sp["rgba"])
        me.polygons.foreach_set("use_smooth", np.ones(len(sp["counts"]), bool))
        me.materials.append(mat)
        me["crowd_pose"], me["sole_z"], me["desk_clear"] = sp["pose"], sp["sole_z"], sp["desk_clear"]
        pool = "stand" if sp["pose"].startswith("stand") else "sit"
        if not sp["far"]:
            out[pool].append(me)
        if sp["far"] or sp["legacy"]:
            out["far"][pool].append(me)
    return out


def _gn_crowd_tree(protos: dict[str, list]):
    """Build or reuse a Geometry Nodes instancer tree for static stand spectators."""
    if "_gn" in protos:
        return protos["_gn"]
    all_meshes = list(protos["sit"]) + list(protos["stand"])
    if not all_meshes or not hasattr(bpy.data, "node_groups") or not hasattr(bpy.data, "collections"):
        return None, {}
    if not hasattr(all_meshes[0], "vertices"):
        return None, {}
    ng_name = "Sim2RimCrowdInstancer"
    col_name = "_sim2rim_crowd_protos"
    id_map = {me.as_pointer(): i for i, me in enumerate(all_meshes)}
    pcol = bpy.data.collections.new(col_name)
    for i, me in enumerate(all_meshes):
        pob = bpy.data.objects.new(f"crowd_proto_{i:03d}", me)
        set_ray_visibility(pob, camera_cull=True)
        pcol.objects.link(pob)
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    ci = ng.nodes.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = pcol
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    a_idx = ng.nodes.new("GeometryNodeInputNamedAttribute")
    a_idx.data_type, a_idx.inputs["Name"].default_value = "INT", "proto_idx"
    a_rot = ng.nodes.new("GeometryNodeInputNamedAttribute")
    a_rot.data_type, a_rot.inputs["Name"].default_value = "FLOAT_VECTOR", "inst_rot"
    a_scl = ng.nodes.new("GeometryNodeInputNamedAttribute")
    a_scl.data_type, a_scl.inputs["Name"].default_value = "FLOAT_VECTOR", "inst_scale"
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True
    ng.links.new(gi.outputs["Geometry"], iop.inputs["Points"])
    ng.links.new(ci.outputs["Instances"], iop.inputs["Instance"])
    ng.links.new(a_idx.outputs["Attribute"], iop.inputs["Instance Index"])
    ng.links.new(a_rot.outputs["Attribute"], iop.inputs["Rotation"])
    ng.links.new(a_scl.outputs["Attribute"], iop.inputs["Scale"])
    ng.links.new(iop.outputs["Instances"], go.inputs["Geometry"])
    protos["_gn"] = ng, id_map
    return ng, id_map


def _placement(me, pos, yaw, rng, *, in_row):
    seated = me["crowd_pose"].startswith("sit")
    turn = rng.normal(0, 0.12)
    if seated:
        turn = np.clip(turn, -0.035, 0.035)
    s = float(rng.uniform(0.94, 1.05))
    # Anchor hips to the cushion and both soles to the tread. Standing
    # spectators in a seated row step into the space in front of the chair.
    scale = (s, s, 1.0 if seated else s)
    offset = 0.32 if in_row and not seated else 0.0
    center = (pos[0] + offset * math.cos(yaw), pos[1] + offset * math.sin(yaw), pos[2] - me["sole_z"] * scale[2])
    return center, float(yaw + turn), scale


def _seated_pool(protos, stand_frac, tag):
    if tag == "sp_table":
        return [me for me in protos["sit"] if me["desk_clear"] and me["crowd_pose"] not in ("sit_wave", "sit_clap")]
    if stand_frac == 0:
        # Keep arms out of protected camera sightlines.
        return [me for me in protos["sit"] if me["crowd_pose"] != "sit_wave"]
    return protos["sit"]


def _choose_person(seated, standing, kind, stand_frac, previous, rng):
    pool = standing if standing and (kind in ("stand", "coach") or rng.random() < stand_frac) else seated
    if previous in pool and len(pool) > 1:
        different_pose = [mesh for mesh in pool if mesh["crowd_pose"] != previous["crowd_pose"]]
        pool = different_pose or [mesh for mesh in pool if mesh != previous]
    return pool[int(rng.integers(len(pool)))]


def _spawn_gn_instances(col, protos, pos, yaw, rng, *, kind="sit", stand_frac=0.03, tag="sp",
                        cast_shadow=False, glossy=False):
    ng, id_map = _gn_crowd_tree(protos)
    if ng is None:
        return None
    n, seated, standing = len(pos), _seated_pool(protos, stand_frac, tag), protos["stand"]
    pts = np.empty((n, 3), np.float32)
    rots = np.zeros((n, 3), np.float32)
    scales = np.empty((n, 3), np.float32)
    pidx = np.empty(n, np.int32)
    previous = None
    for k in range(n):
        me = previous = _choose_person(seated, standing, kind, stand_frac, previous, rng)
        pts[k], rots[k, 2], scales[k] = _placement(me, pos[k], yaw[k], rng, in_row=kind == "sit")
        pidx[k] = id_map[me.as_pointer()]
    me = bpy.data.meshes.new(f"{tag}_pts")
    me.vertices.add(n)
    me.vertices.foreach_set("co", pts.ravel())
    me.attributes.new("proto_idx", "INT", "POINT").data.foreach_set("value", pidx)
    me.attributes.new("inst_rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rots.ravel())
    me.attributes.new("inst_scale", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", scales.ravel())
    ob = bpy.data.objects.new(f"{tag}_gn", me)
    ob["sim2rim_far"] = True
    set_ray_visibility(ob, shadow=cast_shadow, diffuse=False, glossy=glossy, motion_blur=False, camera_cull=True)
    col.objects.link(ob)
    mod = ob.modifiers.new("CrowdInstancer", "NODES")
    mod.node_group = ng
    return n


@dataclass
class CrowdController:
    cuts: list[int] = field(default_factory=list)
    groups: list = field(default_factory=list)
    budget: int = 0
    labels_only: bool = False
    t: np.ndarray | None = None
    reactions: np.ndarray | None = None
    team_mats: list | None = None
    coach_mat: object = None

    def setup_motion(self, ctx, col, rng, *, n_groups: int = 28, budget: int = 300) -> None:
        T, fps = ctx.n_frames, float(ctx.cfg["fps"])
        t, groups = np.arange(T) / fps, []
        for g in range(n_groups):
            e = bpy.data.objects.new(f"crowd_grp_{g}", None)
            col.objects.link(e)
            f, ph, amp = rng.uniform(0.12, 0.55, 3), rng.uniform(0, 6.28, 3), np.array([0.012, 0.012, 0.0]) * rng.uniform(0.5, 1.6)
            loc = np.stack([amp[i] * (np.sin(2 * np.pi * f[i] * t + ph[i]) + 0.4 * np.sin(2 * np.pi * 2.7 * f[i] * t + 2 * ph[i]))
                            for i in range(3)], -1)
            animate(e, loc=loc, cuts=ctx.cuts)
            groups.append(e)
        reactions = np.zeros((2, T))
        for ev in ctx.cfg.get("events", []):
            if ev["team"] in (0, 1) and ev["type"] in ("shot_start", "made"):
                made = ev["type"] == "made"
                phase = np.clip((t - ev["frame"] / fps) / (1.1 if made else 0.65), 0, 1)
                reactions[ev["team"]] += (0.14 if made else 0.08) * np.sin(np.pi * phase) ** 2
        self.cuts, self.groups, self.budget, self.t, self.reactions = ctx.cuts, groups, budget, t, reactions


def spawn(col, protos, pos, yaw, rng, kind="sit", stand_frac=0.03, tag="sp",
          lively=False, far=False, cast_shadow=True, glossy=True, crowd: CrowdController | None = None):
    n = len(pos)
    if n == 0:
        return 0
    rng, ctrl = np.random.default_rng(int(rng.integers(1 << 30))), (crowd or CrowdController())
    if far and ctrl.labels_only:
        if lively and ctrl.groups:
            ctrl.budget = max(0, ctrl.budget - n)
        return n
    if far and not lively:
        protos = protos.get("far", protos)
    seated = _seated_pool(protos, stand_frac, tag)
    standing = [me for me in protos["stand"] if me["crowd_pose"] == "stand"] if kind == "coach" else protos["stand"]
    if not (standing if kind in ("stand", "coach") else seated):
        warnings.warn(f"No compatible spectator in the active crowd for {tag} ({kind})", stacklevel=2)
        return 0
    mat_ov = (ctrl.team_mats[0] if tag in ("sp_bench-1", "sp_bench2-1") and ctrl.team_mats else
              ctrl.team_mats[-1] if tag in ("sp_bench1", "sp_bench21") and ctrl.team_mats else
              ctrl.coach_mat if tag.startswith("sp_staff") else None)
    if far and not lively and mat_ov is None and not tag.startswith(("sp_bench", "sp_staff")):
        if (gn_n := _spawn_gn_instances(col, protos, pos, yaw, rng, kind=kind, stand_frac=stand_frac,
                                        tag=tag, cast_shadow=cast_shadow, glossy=glossy)) is not None:
            return gn_n
    previous = None
    for k in range(n):
        me = previous = _choose_person(seated, standing, kind, stand_frac, previous, rng)
        ob = bpy.data.objects.new(f"{tag}_{k}", me)
        if mat_ov is not None and hasattr(ob, "material_slots") and len(ob.material_slots) > 0:
            ob.material_slots[0].link, ob.material_slots[0].material = "OBJECT", mat_ov
        center, angle, scale = _placement(me, pos[k], yaw[k], rng, in_row=far and kind == "sit")
        ob.rotation_euler, ob.scale, ob.location = (0, 0, angle), scale, center
        if tag.startswith(("sp_bench", "sp_staff")):
            ob["ignore_category"] = "coach" if tag.startswith("sp_staff") else "bench_player"
        if far:
            ob["sim2rim_far"] = True
        set_ray_visibility(ob, shadow=cast_shadow, diffuse=(not far), glossy=(glossy if far else None),
                           motion_blur=False, camera_cull=far)
        col.objects.link(ob)
        if lively and ctrl.groups and ctrl.budget > 0:
            ctrl.budget -= 1
            ob.parent = ctrl.groups[int(rng.integers(len(ctrl.groups)))]
            rock = None
            if not far and tag != "sp_table" and rng.random() < 0.05:
                f, ph = rng.uniform(0.08, 0.3), rng.uniform(0, 6.28)
                rock = 0.07 * np.clip(np.sin(2 * np.pi * f * ctrl.t + ph) * 1.5, -1, 1)
            if tag.startswith(("sp_bench", "sp_staff", "sp_cs")) and ctrl.reactions is not None:
                rx = ctrl.reactions.max(axis=0) * 0.6 if tag.startswith("sp_cs") else ctrl.reactions[int(pos[k, 0] >= 0)]
                if rx.any():
                    resp = np.interp(ctrl.t - (0.10 + 0.25 * abs(math.sin(float(pos[k, 0]) * 13.7))), ctrl.t, rx, left=0)
                    rock = resp if rock is None else rock + resp
            if rock is not None:
                ob.rotation_mode = "XYZ"
                if me["crowd_pose"].startswith("sit"):
                    # Pitch around the origin under the pelvis would drive
                    # the shoes through the tread. Swivel within the row's
                    # original yaw allowance, preserving both contact planes.
                    turn = angle - yaw[k]
                    swivel = np.clip(turn - math.copysign(0.16, turn) * rock, -0.035, 0.035)
                    animate(ob, extra={("rotation_euler", 2): yaw[k] + swivel}, cuts=ctrl.cuts)
                else:
                    animate(ob, extra={("rotation_euler", 1): rock}, cuts=ctrl.cuts)
    return n
