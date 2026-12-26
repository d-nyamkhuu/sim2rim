"""Instanced spectator meshes, appearance and animation for Blender venues."""
from __future__ import annotations

import math
import warnings
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import bpy
import numpy as np

from sim2rim.core.paths import spectator_files
from sim2rim.render.bl_dsl import ShaderGraph, animate, fill_mesh, get_verts, set_ray_visibility
from sim2rim.render.crowd_motion import gestures, responses, sight_angles
from sim2rim.render.seating import choose_spectator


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
    for p, _version in archives:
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
        archives.append((path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)))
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


def _gn_crowd_tree(protos: dict[str, list], crowd):
    """Build or reuse a Geometry Nodes instancer tree for distant spectators."""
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
        # Share a reaction per distant gesture prototype so spectators
        # with raised arms do not remain frozen through a made basket.
        if crowd.t is not None and me["crowd_pose"].endswith(("_wave", "_cheer", "_clap")):
            crowd.animate_person(pob, "tier", np.random.default_rng([i, 6042]))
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


def _spawn_gn_instances(col, protos, pos, yaw, rng, crowd, *, kind="sit", stand_frac=0.03, tag="sp",
                        cast_shadow=False, glossy=False):
    ng, id_map = _gn_crowd_tree(protos, crowd)
    if ng is None:
        return None
    n, seated, standing = len(pos), _seated_pool(protos, stand_frac, tag), protos["stand"]
    pts = np.empty((n, 3), np.float32)
    rots = np.zeros((n, 3), np.float32)
    scales = np.empty((n, 3), np.float32)
    pidx = np.empty(n, np.int32)
    recent = deque(maxlen=4)
    for k in range(n):
        me = choose_spectator(seated, standing, kind, stand_frac, recent, rng)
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
    budget: int = 0
    attack_sign: int = 1
    labels_only: bool = False
    t: np.ndarray | None = None
    reactions: np.ndarray | None = None
    ball: np.ndarray | None = None
    team_mats: list | None = None
    coach_mat: object = None

    def setup_motion(self, ctx, *, budget: int = 380) -> None:
        fps = float(ctx.cfg["fps"])
        self.cuts, self.budget = ctx.cuts, budget
        self.attack_sign = (ctx.cfg.get("replay_metadata") or {}).get("attack_sign", 1)
        self.t = np.arange(ctx.n_frames) / fps
        self.ball = ctx.gt["ball_pos"] if "ball_pos" in ctx.gt else None
        self.reactions = responses(ctx.n_frames, fps, ctx.cfg.get("events", ()), ctx.cuts)

    def animate_person(self, ob, tag, rng):
        # Private shape keys for the front rows only. No shared mesh or
        # world transform is changed, even with a one-model library.
        ob.data = ob.data.copy()
        v = get_verts(ob.data, np.float64)
        if tag.startswith(("sp_bench", "sp_staff")):
            team = int(ob.location.x * self.attack_sign >= 0)
            rx = self.reactions[team]
        else:
            team = int(rng.integers(2))
            rx = np.maximum(self.reactions[team], 0.28 * self.reactions[1 - team])
        delay = rng.uniform(0.08, 0.38)
        tracked = np.zeros_like(self.ball) if self.ball is not None and tag != "tier" else None
        reaction = np.zeros_like(self.t)
        for start, end in zip([0, *self.cuts], [*self.cuts, len(self.t)]):
            t = self.t[start:end]
            if len(t):
                reaction[start:end] = np.interp(t - delay, t, rx[start:end], left=0)
                if tracked is not None:
                    for axis in range(3):
                        tracked[start:end, axis] = np.interp(t - delay * 0.55, t, self.ball[start:end, axis])
        pose = ob.data["crowd_pose"]
        gaze = None if tracked is None else sight_angles(tracked, ob.location, ob.rotation_euler.z, pose.startswith("sit"))
        reaction *= rng.uniform(0.77, 1.16)
        ob.shape_key_add(name="Basis")
        curves = {}
        for name, delta, drive in gestures(v, pose, self.t, reaction, rng, desk=tag == "sp_table", gaze=gaze):
            key = ob.shape_key_add(name=name, from_mix=False)
            key.slider_min = -1
            key.data.foreach_set("co", (v + delta).astype(np.float32).ravel())
            curves[(key.path_from_id("value"), 0)] = drive
        animate(ob.data.shape_keys, extra=curves, cuts=self.cuts)


def spawn(col, protos, pos, yaw, rng, kind="sit", stand_frac=0.03, tag="sp",
          lively=False, far=False, cast_shadow=True, glossy=True, crowd: CrowdController | None = None):
    n = len(pos)
    if n == 0:
        return 0
    seed = int(rng.integers(1 << 30))
    rng, ctrl = np.random.default_rng(seed), (crowd or CrowdController())
    if far and ctrl.labels_only:
        return n
    if far and not lively:
        protos = protos.get("far", protos)
    seated = _seated_pool(protos, stand_frac, tag)
    standing = [me for me in protos["stand"] if me["crowd_pose"] == "stand"] if kind == "coach" else protos["stand"]
    if not (standing if kind in ("stand", "coach") else seated):
        warnings.warn(f"No compatible spectator in the active crowd for {tag} ({kind})", stacklevel=2)
        return 0
    if lively and tag != "sp_table" and len(seated) > 5:
        # Give the front rows more applause gestures while keeping recent
        # neighbours unique, including with a sparse external library.
        seated = seated + [me for me in seated if me["crowd_pose"] == "sit_clap"]
    mat_ov = (ctrl.team_mats[0] if tag in ("sp_bench-1", "sp_bench2-1") and ctrl.team_mats else
              ctrl.team_mats[-1] if tag in ("sp_bench1", "sp_bench21") and ctrl.team_mats else
              ctrl.coach_mat if tag.startswith("sp_staff") else None)
    if far and not lively and mat_ov is None and not tag.startswith(("sp_bench", "sp_staff")):
        if (gn_n := _spawn_gn_instances(col, protos, pos, yaw, rng, ctrl, kind=kind, stand_frac=stand_frac,
                                        tag=tag, cast_shadow=cast_shadow, glossy=glossy)) is not None:
            return gn_n
    recent = deque(maxlen=4)
    for k in range(n):
        me = choose_spectator(seated, standing, kind, stand_frac, recent, rng)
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
        if lively and ctrl.t is not None and (not far or ctrl.budget > 0):
            # Keep courtside people independent of bowl attendance and
            # labels-only pruning. Do not consume any seat selection draws.
            motion = np.random.default_rng([seed, k, 826])
            if not far or me["crowd_pose"].endswith(("_wave", "_clap", "_cheer")) or motion.random() < 0.75:
                if far:
                    ctrl.budget -= 1
                ctrl.animate_person(ob, tag, motion)
    return n
