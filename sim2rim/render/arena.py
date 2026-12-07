"""Venue surroundings: arena bowls, instanced 3D crowd, jumbotron, gym bleachers, and outdoor fencing."""
from __future__ import annotations

from dataclasses import dataclass, field
import glob
import math
import os

import bpy
import numpy as np

from sim2rim.core.paths import ASSETS_DIR, ROOT
from sim2rim.render.bl_dsl import (
    ShaderGraph, add_box, animate, box, boxes_mesh, fill_mesh,
    material, mesh_object, no_emit_sampling, quad, set_ray_visibility, tag_far_bg,
)

_Z = np.array([0.0, 0.0, 1.0])
_PROTO_DATA_CACHE: dict[str, list[dict]] = {}


def stand_frame(nm: str, L: float, W: float):
    """Origin on court edge, `u` along the stand, `v` away from the court."""
    o, u, v = {"far": ((0, W, 0), (1, 0, 0), (0, 1, 0)), "near": ((0, -W, 0), (-1, 0, 0), (0, -1, 0)),
               "left": ((-L, 0, 0), (0, 1, 0), (-1, 0, 0))}.get(nm, ((L, 0, 0), (0, -1, 0), (1, 0, 0)))
    return np.array(o, float), np.array(u, float), np.array(v, float)


def _yaw_of(vec) -> float:
    return math.atan2(float(vec[1]), float(vec[0]))


def _team_colors(cfg: dict) -> list[tuple]:
    return [tuple(ks[0]) for t in (0, 1) if (ks := [p["jersey_color"] for p in cfg["people"] if p.get("team") == t])]


def _subtract_intervals(lo: float, hi: float, holes: list[tuple[float, float]], *, min_len: float = 0.25) -> list[tuple[float, float]]:
    """Subtract forbidden `(a, b)` intervals from `[lo, hi]`, returning surviving spans of length >= `min_len`."""
    if not holes:
        return [(lo, hi)] if hi - lo >= min_len else []
    merged: list[tuple[float, float]] = []
    for a, b in sorted(holes):
        a, b = max(lo, float(a)), min(hi, float(b))
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    segs, cur = [], lo
    for a, b in merged:
        if a - cur >= min_len:
            segs.append((cur, a))
        cur = max(cur, b)
    if hi - cur >= min_len:
        segs.append((cur, hi))
    return segs


def stand_camera_holes(nm: str, cp: np.ndarray, L: float, W: float, d: float, z_top: float, *,
                       side_margin: float = 2.5, fov_tan: float = 1.15) -> list[tuple[float, float]]:
    """Horizontal stand-local `s` intervals to clear at depth `d` and height `z_top` so cameras on side `nm` have an unobstructed view."""
    if cp is None or len(cp) == 0:
        return []
    o, u, v = stand_frame(nm, L, W)
    pts = np.unique(np.round(np.asarray(cp, float).reshape(-1, 3), 2), axis=0)
    rel = pts - o
    cam_s, cam_d, cam_z = rel @ u, rel @ v, pts[:, 2]
    holes: list[tuple[float, float]] = []
    for cs, cd, cz in zip(cam_s, cam_d, cam_z):
        if cd <= side_margin or d > cd + 1.5:
            continue
        z_clear = cz * max(0.0, (d + 2.0) / (cd + 2.0)) - 0.35
        if z_top >= z_clear:
            half_w = 2.2 + fov_tan * max(0.0, cd - d)
            holes.append((float(cs - half_w), float(cs + half_w)))
    return holes


def outdoor_fence_sides(cp: np.ndarray, W: float, *, margin: float = 3.5) -> list[str]:
    """Perimeter sides that get an outdoor chain-link fence without obstructing any camera."""
    pts = np.asarray(cp, float).reshape(-1, 3) if cp is not None and len(cp) else np.zeros((0, 3))
    cam_far = bool(len(pts) and np.any(pts[:, 1] > W + margin))
    cam_near = bool(len(pts) and np.any(pts[:, 1] < -(W + margin)))
    sides = ["left", "right"]
    if not cam_far:
        sides.insert(0, "far")
    elif not cam_near:
        sides.insert(0, "near")
    return sides


def compute_skip_stands(env: dict, cp: np.ndarray, L: float, W: float, *, side_margin: float,
                        base_margin: float | None = None, max_side_z: float | None = None,
                        keep_both_sides: bool = False) -> set[str]:
    skip = set(env.get("skip_stands", []))
    low = np.ones(len(cp), bool) if max_side_z is None else (cp[:, 2] < max_side_z)
    near_hit = bool(np.any((cp[:, 1] < -W - side_margin) & low))
    far_hit = bool(np.any((cp[:, 1] > W + side_margin) & low))
    if not (keep_both_sides and near_hit and far_hit):
        if near_hit:
            skip.add("near")
        if far_hit:
            skip.add("far")
    if base_margin is not None:
        if np.any(cp[:, 0] < -L - base_margin):
            skip.add("left")
        if np.any(cp[:, 0] > L + base_margin):
            skip.add("right")
    env["skip_stands"] = sorted(skip)
    return skip


def _row_boxes(name, xs, ys, zs, size, mat, col, *, far: bool = True):
    xs, ys, zs = np.broadcast_arrays(np.asarray(xs, float), np.asarray(ys, float), np.asarray(zs, float))
    ob = boxes_mesh(name, np.stack([xs, ys, zs], -1), np.tile(size, (len(xs), 1)), mat, col)
    return tag_far_bg(ob) if far else ob


def build_hall_shell(col, Lw: float, Ww: float, Hw: float, m_wall, m_ceil, *, wall_thick: float = 0.5) -> None:
    for nm, size, cen in (("wall_far", (2 * Lw, wall_thick, Hw), (0, Ww, Hw / 2)),
                          ("wall_near", (2 * Lw, wall_thick, Hw), (0, -Ww, Hw / 2)),
                          ("wall_left", (wall_thick, 2 * Ww, Hw), (-Lw, 0, Hw / 2)),
                          ("wall_right", (wall_thick, 2 * Ww, Hw), (Lw, 0, Hw / 2))):
        tag_far_bg(add_box(nm, size, cen, m_wall, col))
    tag_far_bg(add_box("ceiling", (2 * Lw, 2 * Ww, 0.3), (0, 0, Hw), m_ceil, col))


class Stand:
    """Stepped tier: rows of treads, optional individual seats, and crowd seat spots."""

    def __init__(self, nm, L, W, length, d0, z0, rows, depth, riser, seats=True, pitch=0.60,
                 aisle_every=8.5, aisle_w=1.1, center_gap=0.0, front_apron=0.0):
        self.nm, self.L, self.W = nm, L, W
        self.length, self.d0, self.z0, self.front_apron = length, d0 + front_apron, z0, front_apron
        self.rows, self.depth, self.riser, self.seats, self.pitch = rows, depth, riser, seats, pitch
        self.o, self.u, self.v = stand_frame(nm, L, W)
        self.yaw_u = _yaw_of(self.u)
        s = np.arange(-length / 2 + 0.5, length / 2 - 0.5, pitch)
        keep = np.abs(((s + aisle_every / 2) % aisle_every) - aisle_every / 2) > aisle_w / 2
        if center_gap > 0:
            keep &= np.abs(s) > center_gap / 2
        self.s = s[keep]

    def P(self, s, d, z):
        s, d, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(d, float), np.asarray(z, float))
        return self.o + s[..., None] * self.u + d[..., None] * self.v + z[..., None] * _Z

    def tread_z(self, i):
        return self.z0 + i * self.riser

    def top(self):
        return self.d0 + self.rows * self.depth, self.z0 + self.rows * self.riser

    def _seat_mask(self, S, I, cam_pos, *, head_margin: float) -> np.ndarray:
        if cam_pos is None:
            return np.ones(len(S), bool)
        keep = np.ones(len(S), bool)
        for ri in range(self.rows):
            d_row = self.d0 + (ri + 0.5) * self.depth
            holes = stand_camera_holes(self.nm, cam_pos, self.L, self.W, d_row, self.tread_z(ri) + head_margin)
            if not holes:
                continue
            rmask = I == ri
            for a, b in holes:
                keep &= ~(rmask & (S >= a) & (S <= b))
        return keep

    def build(self, col, m_step, m_seat, m_front=None, *, cam_pos=None):
        i = np.arange(self.rows)
        h = self.tread_z(i)
        if cam_pos is None:
            cen = self.P(0.0, self.d0 + (i + 0.5) * self.depth, h / 2)
            cen[0] -= 0.5 * self.front_apron * self.v
            size_l = np.stack([np.full(self.rows, self.length), np.full(self.rows, self.depth), h], -1)
            size_l[0, 1] += self.front_apron
            tag_far_bg(boxes_mesh(f"tier_{self.nm}_{id(self) % 9973}", cen, size_l, m_step, col, yaw=self.yaw_u))
        else:
            tier_cen, tier_siz = [], []
            for ri in range(self.rows):
                d_front = self.d0 - (self.front_apron if ri == 0 else 0.0) + ri * self.depth
                d_mid = self.d0 + (ri + 0.5) * self.depth - (0.5 * self.front_apron if ri == 0 else 0.0)
                dep = self.depth + (self.front_apron if ri == 0 else 0.0)
                hr = float(h[ri])
                holes = stand_camera_holes(self.nm, cam_pos, self.L, self.W, d_front, hr + 0.35)
                for a, b in _subtract_intervals(-self.length / 2, self.length / 2, holes):
                    tier_cen.append(self.P(0.5 * (a + b), d_mid, hr / 2))
                    tier_siz.append([b - a, dep, hr])
            if tier_cen:
                tag_far_bg(boxes_mesh(f"tier_{self.nm}_{id(self) % 9973}", np.asarray(tier_cen), np.asarray(tier_siz), m_step, col, yaw=self.yaw_u))
        if m_front is not None and self.z0 > 0.2:
            fr = self.d0 - self.front_apron - 0.01
            f_holes = stand_camera_holes(self.nm, cam_pos, self.L, self.W, fr, self.z0 + 0.25) if cam_pos is not None else []
            for seg_i, (a, b) in enumerate(_subtract_intervals(-self.length / 2, self.length / 2, f_holes)):
                pts = [self.P(a, fr, 0.0), self.P(b, fr, 0.0), self.P(b, fr, self.z0 + 0.25), self.P(a, fr, self.z0 + 0.25)]
                u0, u1 = (a + self.length / 2) / 12.0, (b + self.length / 2) / 12.0
                sfx = "" if seg_i == 0 and not f_holes else f"_{seg_i}"
                tag_far_bg(quad(f"front_{self.nm}{sfx}", pts, m_front, col, uv=((u0, 0), (u1, 0), (u1, 1), (u0, 1))))
        if self.seats:
            S, I = (a.ravel() for a in np.meshgrid(self.s, i))
            if cam_pos is not None:
                m = self._seat_mask(S, I, cam_pos, head_margin=1.0)
                S, I = S[m], I[m]
            if len(S):
                z, dback, n = self.tread_z(I), self.d0 + (I + 1) * self.depth - 0.08, len(S)
                cen = np.concatenate([self.P(S, dback - 0.24, z + 0.42), self.P(S, dback, z + 0.66)])
                siz = np.concatenate([np.tile([self.pitch - 0.07, 0.42, 0.06], (n, 1)),
                                      np.tile([self.pitch - 0.07, 0.05, 0.46], (n, 1))])
                seats_ob = tag_far_bg(boxes_mesh(f"seats_{self.nm}_{id(self) % 9973}", cen, siz, m_seat, col, yaw=self.yaw_u))
                set_ray_visibility(seats_ob, shadow=False, diffuse=False, motion_blur=False, camera_cull=True)

    def spots(self, *, cam_pos=None):
        S, I = (a.ravel() for a in np.meshgrid(self.s, np.arange(self.rows)))
        z = self.tread_z(I)
        d = self.d0 + (I + 1) * self.depth + (-0.36 if self.seats else 0.06)
        m = np.ones(len(S), bool)
        if not self.seats:
            m &= I < self.rows - 1
        if cam_pos is not None:
            m &= self._seat_mask(S, I, cam_pos, head_margin=1.55)
        S, I, z, d = S[m], I[m], z[m], d[m]
        return self.P(S, d, z), np.full(len(S), _yaw_of(-self.v)), I, S


def crowd_material(team_cols, dim: float = 1.0, team_share: float = 0.14):
    sg = ShaderGraph.new("crowd_people")
    sg.bsdf.inputs["Roughness"].default_value, sg.bsdf.inputs["Specular IOR Level"].default_value = 0.85, 0.2
    at, r = sg.node("ShaderNodeAttribute", attribute_name="Col"), sg.node("ShaderNodeObjectInfo").outputs["Random"]
    r2, r3, r4 = (sg.math("FRACT", sg.math("MULTIPLY", r, k)) for k in (7.31, 13.73, 29.17))
    hsv = sg.node("ShaderNodeHueSaturation")
    sg.link(at.outputs["Color"], hsv.inputs["Color"])
    sg.link(r, hsv.inputs["Hue"])
    sg.link(sg.math("ADD", sg.math("MULTIPLY", sg.math("POWER", r2, 2.0), 1.0), 0.15), hsv.inputs["Saturation"])
    sg.link(sg.math("ADD", sg.math("MULTIPLY", sg.math("POWER", r3, 1.6), 0.95), 0.12), hsv.inputs["Value"])
    c0 = team_cols[0] if team_cols else (0.6, 0.1, 0.1)
    c1 = team_cols[1] if len(team_cols) > 1 else c0
    tc = sg.mix_rgba(sg.math("GREATER_THAN", r4, 0.75), (*c0[:3], 1.0), (*c1[:3], 1.0))
    fan = sg.mix_rgba(sg.math("LESS_THAN", sg.math("FRACT", sg.math("MULTIPLY", r, 3.77)), team_share), hsv.outputs["Color"], tc)
    out = sg.mix_rgba(at.outputs["Alpha"], at.outputs["Color"], fan)
    if dim != 1.0:
        out = sg.mix_rgba(1.0, out, (dim, dim, dim, 1.0), blend_type="MULTIPLY")
    sg.link(out, sg.bsdf.inputs["Base Color"])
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


def _cached_proto_specs(root: str) -> list[dict]:
    if root not in _PROTO_DATA_CACHE:
        crowd_dir = os.path.join(ASSETS_DIR, "crowd") if root == ROOT else os.path.join(root, "assets", "crowd")
        if not os.path.isdir(crowd_dir):
            crowd_dir = os.path.join(root, "assets", "crowd")
        specs = []
        for p in sorted(glob.glob(os.path.join(crowd_dir, "c*.npz"))):
            d = np.load(p)
            V, F, C, M, pose = d["V"], d["F"], d["C"], d["M"], str(d["pose"])
            V = _fit_spectator(V, pose)
            if pose.startswith("sit") and not _fits_seat(V):
                continue
            rgba = np.concatenate([C.reshape(-1, 3) / 255.0, np.repeat(M, 3)[:, None]], 1).astype(np.float32)
            band = V[(V[:, 2] > 0.62) & (V[:, 2] < 0.91)]
            specs.append(dict(
                name="crowd_" + os.path.basename(p)[:-4],
                V=np.ascontiguousarray(V, np.float32),
                counts=np.full(len(F), 3, np.int32),
                lv=F.astype(np.int32).reshape(-1),
                rgba=rgba.reshape(-1),
                n_faces=len(F),
                pose=pose,
                sole_z=float(V[:, 2].min()),
                desk_clear=bool(len(band) and np.linalg.norm(band[:, :2], axis=1).max() * 1.05 < 0.45),
            ))
        _PROTO_DATA_CACHE[root] = specs
    return _PROTO_DATA_CACHE[root]


def load_protos(root: str, mat) -> dict[str, list]:
    out = {"sit": [], "stand": []}
    for sp in _cached_proto_specs(root):
        me = bpy.data.meshes.new(sp["name"])
        fill_mesh(me, sp["V"], counts=sp["counts"], loop_verts=sp["lv"])
        me.color_attributes.new("Col", "BYTE_COLOR", "CORNER").data.foreach_set("color_srgb", sp["rgba"])
        me.polygons.foreach_set("use_smooth", np.ones(sp["n_faces"], bool))
        me.materials.append(mat)
        me["crowd_pose"], me["sole_z"], me["desk_clear"] = sp["pose"], sp["sole_z"], sp["desk_clear"]
        out["stand" if sp["pose"].startswith("stand") else "sit"].append(me)
    return out


def _gn_crowd_tree(protos: dict[str, list]):
    """Build or reuse a Geometry Nodes instancer tree for static stand spectators."""
    all_meshes = list(protos["sit"]) + list(protos["stand"])
    if not all_meshes or not hasattr(bpy.data, "node_groups") or not hasattr(bpy.data, "collections"):
        return None, {}
    if not hasattr(all_meshes[0], "vertices"):
        return None, {}
    ng_name = "Sim2RimCrowdInstancer"
    col_name = "_sim2rim_crowd_protos"
    id_map = {me.as_pointer(): i for i, me in enumerate(all_meshes)}
    if (ng := bpy.data.node_groups.get(ng_name)) is not None and bpy.data.collections.get(col_name) is not None:
        return ng, id_map
    pcol = bpy.data.collections.new(col_name)
    for i, me in enumerate(all_meshes):
        pob = bpy.data.objects.new(f"crowd_proto_{i:03d}", me)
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
    return ng, id_map


def _spawn_gn_instances(col, protos, pos, yaw, rng, *, kind="sit", stand_frac=0.03, tag="sp",
                        cast_shadow=False, glossy=False):
    ng, id_map = _gn_crowd_tree(protos)
    if ng is None:
        return None
    n, seated, standing = len(pos), protos["sit"], protos["stand"]
    pts = np.empty((n, 3), np.float32)
    rots = np.zeros((n, 3), np.float32)
    scales = np.empty((n, 3), np.float32)
    pidx = np.empty(n, np.int32)
    previous = None
    for k in range(n):
        pool = standing if standing and (kind in ("stand", "coach") or rng.random() < stand_frac) else seated
        if previous in pool and len(pool) > 1:
            pool = [mesh for mesh in pool if mesh != previous]
        me = previous = pool[int(rng.integers(len(pool)))]
        turn = float(rng.normal(0, 0.12))
        if me["crowd_pose"].startswith("sit"):
            turn = float(np.clip(turn, -0.035, 0.035))
        s = float(rng.uniform(0.94, 1.05))
        pts[k] = (pos[k, 0], pos[k, 1], pos[k, 2] - me["sole_z"] * s)
        rots[k, 2] = float(yaw[k] + turn)
        scales[k] = (s, s, s)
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
    if n == 0 or not protos["sit"]:
        return 0
    rng, ctrl = np.random.default_rng(int(rng.integers(1 << 30))), (crowd or CrowdController())
    if far and ctrl.labels_only:
        if lively and ctrl.groups:
            ctrl.budget = max(0, ctrl.budget - n)
        return n
    seated = [me for me in protos["sit"] if me["desk_clear"]] if tag == "sp_table" else protos["sit"]
    standing = [me for me in protos["stand"] if me["crowd_pose"] == "stand"] if kind == "coach" else protos["stand"]
    if (kind == "coach" and not standing) or (tag == "sp_table" and not seated):
        return 0
    mat_ov = (ctrl.team_mats[0] if tag == "sp_bench-1" and ctrl.team_mats else
              ctrl.team_mats[-1] if tag == "sp_bench1" and ctrl.team_mats else
              ctrl.coach_mat if tag.startswith("sp_staff") else None)
    if far and not lively and mat_ov is None and not tag.startswith(("sp_bench", "sp_staff")):
        if (gn_n := _spawn_gn_instances(col, protos, pos, yaw, rng, kind=kind, stand_frac=stand_frac,
                                        tag=tag, cast_shadow=cast_shadow, glossy=glossy)) is not None:
            return gn_n
    previous = None
    for k in range(n):
        pool = standing if standing and (kind in ("stand", "coach") or rng.random() < stand_frac) else seated
        if previous in pool and len(pool) > 1:
            pool = [mesh for mesh in pool if mesh != previous]
        me = previous = pool[int(rng.integers(len(pool)))]
        ob = bpy.data.objects.new(f"{tag}_{k}", me)
        if mat_ov is not None and hasattr(ob, "material_slots") and len(ob.material_slots) > 0:
            ob.material_slots[0].link, ob.material_slots[0].material = "OBJECT", mat_ov
        turn = rng.normal(0, 0.12)
        if me["crowd_pose"].startswith("sit"):
            turn = np.clip(turn, -0.035, 0.035)
        s = float(rng.uniform(0.94, 1.05))
        ob.rotation_euler, ob.scale = (0, 0, float(yaw[k] + turn)), (s, s, s)
        ob.location = pos[k] - np.array([0.0, 0.0, me["sole_z"] * s])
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
                animate(ob, extra={("rotation_euler", 1): rock}, cuts=ctrl.cuts)
    return n


def occupancy(S, I, fill: float, rng, scale: float = 6.0):
    ph = rng.uniform(0, 6.28, 6)
    f = (np.sin(S / scale + ph[0]) + np.sin(S / (scale * 0.37) + ph[1]) * 0.6
         + np.sin(I * 0.9 + ph[2]) * 0.5 + np.sin(S / (scale * 2.3) + I * 0.35 + ph[3]) * 0.8)
    f = (f - f.min()) / max(f.max() - f.min(), 1e-6)
    return rng.random(len(S)) < np.clip(fill + (f - 0.5) * 0.7 * (1 - abs(2 * fill - 1)) * 2, 0, 1)


def _scorers_table(col, width, depth, height, y, mat):
    add_box("scorers_table", (width, depth, 0.055), (0, y, height - 0.0275), mat, col)
    add_box("scorers_fascia", (width, 0.05, height - 0.055), (0, y - depth / 2 + 0.025, (height - 0.055) / 2), mat, col)


def _chairs_people(col, pos, yaw, m_chair, protos, rng, fill, tag, crowd: CrowdController | None = None):
    fw, k = np.array([math.cos(yaw), math.sin(yaw), 0.0]), len(pos)
    boxes_mesh(f"chairs_{tag}", np.concatenate([pos + [0, 0, 0.42], pos - fw * 0.24 + [0, 0, 0.68]]),
               np.concatenate([np.tile([0.46, 0.46, 0.07], (k, 1)), np.tile([0.05, 0.46, 0.5], (k, 1))]), m_chair, col, yaw=yaw)
    occ = rng.random(k) < fill
    return spawn(col, protos, pos[occ] + fw * 0.02, np.full(int(occ.sum()), yaw), rng, stand_frac=0.0, tag=f"sp_{tag}", lively=True, crowd=crowd)


def bench_staff(col, protos, rng, c, y_front, x_sides=(-1, 1), x0=5.0, x1=11.5, sgn=1, crowd=None):
    n = 0
    for side in x_sides:
        k = min(int(rng.integers(1, 3)), max(1, int((x1 - x0) / 1.1)))
        xs = side * (x0 + (np.arange(k) + rng.uniform(0.25, 0.75, k)) * (x1 - x0) / k)
        pos = np.stack([xs, np.full(k, y_front) + sgn * rng.uniform(-0.04, 0.04, k), np.zeros(k)], -1)
        n += spawn(col, protos, pos, np.full(k, -sgn * math.pi / 2) + rng.normal(0, 0.25, k), rng,
                   kind="coach", tag=f"sp_staff{side}", lively=True, crowd=crowd)
    return n


def courtside(col, env, c, protos, rng, cp, team_cols, crowd: CrowdController):
    L, W, n = c.half_length, c.half_width, 0
    m_table = material("table", color=env.get("table_color", (0.03, 0.03, 0.05)), rough=0.4)
    m_chair = material("chairs", color=env.get("chair_color", (0.02, 0.02, 0.025)), rough=0.5)
    m_tfront = (no_emit_sampling(material("table_led", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                          emit_strength=env.get("board_emit", 1.2), uv_scale=(1, 1)))
                if env.get("board_texture") else m_table)
    for nm, sgn in (("far", 1), ("near", -1)):
        if np.any((cp[:, 1] * sgn > W) & (cp[:, 2] < 4.0)):
            continue
        y_t, yaw_face = sgn * (W + 1.9), -sgn * math.pi / 2
        if nm == "far":
            _scorers_table(col, 9, 0.75, 0.78, y_t, m_table)
            quad("table_front", [(-4.5, y_t - sgn * 0.38, 0.02), (4.5, y_t - sgn * 0.38, 0.02),
                                 (4.5, y_t - sgn * 0.38, 0.76), (-4.5, y_t - sgn * 0.38, 0.76)], m_tfront, col)
            xs = np.arange(-4.0, 4.01, 0.62)
            n += _chairs_people(col, np.stack([xs, np.full(len(xs), y_t + sgn * 0.88), np.zeros(len(xs))], -1),
                                yaw_face, m_chair, protos, rng, 0.9, "table", crowd)
            crowd.team_mats = [crowd_material([rgb], team_share=0.90) for rgb in team_cols] if team_cols else None
            crowd.coach_mat = crowd_material(team_cols, dim=0.35, team_share=0.22) if team_cols else None
            for side in (-1, 1):
                xs = side * (5.6 + np.arange(13) * 0.6)
                pos = np.stack([xs, np.full(len(xs), y_t + sgn * 0.75), np.zeros(len(xs))], -1)
                n += _chairs_people(col, pos, yaw_face, m_chair, protos, rng, 0.58, f"bench{side}", crowd)
                n += _chairs_people(col, pos + [0, sgn * 0.95, 0], yaw_face, m_chair, protos, rng, 0.9, f"bench2{side}", crowd)
            n += bench_staff(col, protos, rng, c, y_t - sgn * 0.45, sgn=sgn, crowd=crowd)
        else:
            xs = np.arange(-L + 1.0, L - 0.9, 0.6)
            for r in range(2):
                n += _chairs_people(col, np.stack([xs, np.full(len(xs), sgn * (W + 2.3 + r * 0.95)), np.zeros(len(xs))], -1),
                                    yaw_face, m_chair, protos, rng, 0.92, f"cs{r}", crowd)
    for sgn in (1, -1):
        if np.any((cp[:, 0] * sgn > L) & (cp[:, 2] < 4.0)):
            continue
        ys = np.concatenate([np.arange(-W + 0.8, -2.6, 0.6), np.arange(2.6, W - 0.7, 0.6)])
        n += _chairs_people(col, np.stack([np.full(len(ys), sgn * (L + 3.85)), ys, np.zeros(len(ys))], -1),
                            math.pi if sgn > 0 else 0.0, m_chair, protos, rng, 0.9, f"bl{sgn}", crowd)
    return n


def scoreboard(ctx, col, Hw: float) -> None:
    env = ctx.cfg["env"]
    z, w, h = min(Hw - 7.0, 17.0), 7.5, 4.2
    if not env.get("scoreboard_texture") or float(ctx.rig_positions[:, 2].max()) > z - h / 2 - 2.0:
        return
    m_scr = no_emit_sampling(material("jumbotron", image=env["scoreboard_texture"], rough=0.4, emission=(1, 1, 1),
                                      emit_strength=env.get("scoreboard_emit", 2.2), display_cfgs=ctx.display_cfgs()))
    m_body = material("jumbo_body", color=(0.015, 0.015, 0.018), rough=0.5, metal=0.4)
    tag_far_bg(add_box("jumbo_core", (w - 0.2, w - 0.2, h + 0.6), (0, 0, z), m_body, col))
    for k in range(4):
        a = k * math.pi / 2
        n, t = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        cen = n * (w / 2) + [0.0, 0.0, z]
        pts = [cen + st * t * (w * 0.48) + sz * _Z * (h / 2) - n * (0.25 if sz < 0 else 0.0)
               for st, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        tag_far_bg(quad(f"jumbo_screen_{k}", pts, m_scr, col))
    set_ray_visibility(tag_far_bg(boxes_mesh("jumbo_cables", [(sx * 2.5, sy * 2.5, (Hw + z + h / 2) / 2) for sx in (-1, 1) for sy in (-1, 1)],
                                             np.tile([0.06, 0.06, Hw - z - h / 2], (4, 1)), m_body, col)),
                       shadow=False, diffuse=False, motion_blur=False)


# --------------------------------------------------------------------------- venues
def build_arena(ctx, col) -> None:
    env, c, cfg, cp = ctx.cfg["env"], ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 17)
    m_wall = material("wall", color=tuple(np.array(env.get("wall_color", (0.03, 0.03, 0.035))) * 0.6), rough=0.9)
    m_step = material("concrete", color=(0.035, 0.035, 0.04), rough=0.9)
    seat_cols = [(0.02, 0.03, 0.10), (0.10, 0.012, 0.012), (0.03, 0.03, 0.035), (0.012, 0.06, 0.03), (0.05, 0.05, 0.06)]
    m_seat = material("seats", color=seat_cols[int(rng.integers(len(seat_cols)))], rough=0.55)
    team_cols = _team_colors(cfg)
    protos = load_protos(ctx.root, crowd_material(team_cols, team_share=float(rng.choice([0.05, 0.12, 0.2, 0.35]))))
    fill = float(np.clip(env.get("crowd_fill", rng.uniform(0.55, 0.97)), 0, 1))

    d_side, d_base, z0, front_apron, gap = 4.2, 5.0, 0.95, 0.58, 1.6
    lo_rows, lo_depth, lo_rise = int(rng.integers(13, 18)), 0.85, 0.40
    up_rows, up_depth, up_rise = int(rng.integers(9, 14)), 0.80, 0.55
    lo_d = lo_rows * lo_depth + front_apron
    Lw = max(L + d_base + lo_d + gap + up_rows * up_depth + 1.0, float(np.abs(cp[:, 0]).max()) + 4.0)
    Ww = max(W + d_side + lo_d + gap + up_rows * up_depth + 1.0, float(np.abs(cp[:, 1]).max()) + 4.0)
    z_up0 = z0 + lo_rows * lo_rise + 1.5
    Hw = max(env.get("ceiling", 24), z_up0 + up_rows * up_rise + 6, float(cp[:, 2].max()) + 4)
    env["_Hw"] = float(Hw)

    skip = compute_skip_stands(env, cp, L, W, side_margin=2.5, base_margin=1.5, keep_both_sides=True)
    both_sides = bool(np.any(cp[:, 1] < -W - 2.5) and np.any(cp[:, 1] > W + 2.5))
    build_hall_shell(col, Lw, Ww, Hw, m_wall, material("ceiling", color=env.get("ceiling_color", (0.012, 0.012, 0.014)), rough=0.95))
    m_truss = material("truss", color=(0.05, 0.05, 0.055), rough=0.6, metal=0.6)
    set_ray_visibility(_row_boxes("truss_x", np.linspace(-Lw + 4, Lw - 4, 9), 0.0, Hw - 1.2, (0.35, 2 * Ww, 0.9), m_truss, col),
                       shadow=False, diffuse=False, motion_blur=False)
    set_ray_visibility(_row_boxes("truss_y", 0.0, np.linspace(-Ww + 5, Ww - 5, 5), Hw - 2.0, (2 * Lw, 0.3, 0.5), m_truss, col),
                       shadow=False, diffuse=False, motion_blur=False)

    m_led = (no_emit_sampling(material("ribbon", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                       emit_strength=env.get("board_emit", 1.2) * 0.8)) if env.get("board_texture") else None)
    crowd = CrowdController(cuts=ctx.cuts, labels_only=ctx.stage in ("cpu", "labels", "id"))
    if env.get("crowd_motion", True) and ctx.n_frames > 1:
        crowd.setup_motion(ctx, col, rng)

    n_crowd = 0
    for nm in ("far", "near", "left", "right"):
        if nm in skip:
            continue
        side = nm in ("far", "near")
        stand_cp = cp if (both_sides and side) else None
        length, d0 = (2 * Lw - 1.0 if side else 2 * (W + d_side) - 0.4), (d_side if side else d_base)
        lo = Stand(nm, L, W, length, d0, z0, lo_rows, lo_depth, lo_rise, front_apron=front_apron)
        lo.build(col, m_step, m_seat, m_front=m_wall, cam_pos=stand_cp)
        d1, z1 = lo.top()
        up = Stand(nm, L, W, length, d1 + gap, z_up0, up_rows, up_depth, up_rise, aisle_every=7.0)
        up.build(col, m_step, m_seat, cam_pos=stand_cp)
        c_holes = stand_camera_holes(nm, stand_cp, L, W, d1 + gap / 2, z1 + 0.2) if stand_cp is not None else []
        c_segs = _subtract_intervals(-length / 2, length / 2, c_holes)
        if c_segs:
            tag_far_bg(boxes_mesh(
                f"concourse_{nm}",
                [lo.P(0.5 * (a + b), d1 + gap / 2, z1 - 0.15) for a, b in c_segs],
                [[b - a, gap, 0.3] for a, b in c_segs], m_step, col, yaw=lo.yaw_u,
            ))
        rep = max(1, round(length / 30))
        f_holes = stand_camera_holes(nm, stand_cp, L, W, d1 + gap - 0.02, z_up0 + 0.9) if stand_cp is not None else []
        for seg_i, (a, b) in enumerate(_subtract_intervals(-length / 2, length / 2, f_holes)):
            u0, u1 = rep * (a + length / 2) / length, rep * (b + length / 2) / length
            sfx = "" if seg_i == 0 and not f_holes else f"_{seg_i}"
            tag_far_bg(quad(f"fascia_{nm}{sfx}", [lo.P(a, d1 + gap - 0.02, z1 + 0.1), lo.P(b, d1 + gap - 0.02, z1 + 0.1),
                                                  lo.P(b, d1 + gap - 0.02, z_up0 + 0.9), lo.P(a, d1 + gap - 0.02, z_up0 + 0.9)],
                            m_led or m_wall, col, uv=((u0, 0), (u1, 0), (u1, 1), (u0, 1))))
        for st, f_mul, tag in ((lo, 1.0, "lo"), (up, 0.85, "up")):
            pos, yaw, I, S = st.spots(cam_pos=stand_cp)
            occ = occupancy(S, I, min(fill * f_mul, 0.99), rng)
            near = occ & (I < 2) & (tag == "lo")
            n_crowd += spawn(col, protos, pos[near], yaw[near], rng, tag=f"sp_{nm}_{tag}n", lively=True, far=True,
                             cast_shadow=False, glossy=(tag == "lo"), crowd=crowd)
            n_crowd += spawn(col, protos, pos[occ & ~near], yaw[occ & ~near], rng, tag=f"sp_{nm}_{tag}", far=True,
                             cast_shadow=False, glossy=(tag == "lo"), crowd=crowd)

    if m_led is not None:
        hb = 0.9
        m_board = no_emit_sampling(material("boards", image=env["board_texture"], rough=0.5, emission=(1, 1, 1),
                                            emit_strength=env.get("board_emit", 1.2), uv_scale=(3, 1)))
        for nm, (cx, cy, sx, sy) in {"far": (0, W + d_side - 0.12, 2 * L, 0.15), "left": (-(L + d_base - 0.12), 0, 0.15, 2 * W),
                                     "right": (L + d_base - 0.12, 0, 0.15, 2 * W)}.items():
            if nm == "far" and "far" in skip:
                continue
            v, f, _ = box(sx, sy, hb, (cx, cy, hb / 2))
            me = tag_far_bg(mesh_object(f"board_{nm}", v, f, None, m_board, col, smooth=False)).data
            loop_uv = [(((co.x + L) / (2 * L) if cy > 0 else 1.0 - (co.x + L) / (2 * L)) if sx > sy else
                        ((co.y + W) / (2 * W) if cx < 0 else 1.0 - (co.y + W) / (2 * W)), co.z / hb)
                       for poly in me.polygons for li in poly.loop_indices for co in (me.vertices[me.loops[li].vertex_index].co,)]
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(loop_uv, np.float32).ravel())

    n_crowd += courtside(col, env, c, protos, rng, cp, team_cols, crowd)
    scoreboard(ctx, col, Hw)
    ctx.log("arena: spectators", n_crowd, "fill", round(fill, 2), "skip", sorted(skip))


def build_gym(ctx, col) -> None:
    env, c, cfg, cp = ctx.cfg["env"], ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng, kind = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 23), env["type"]
    wall_c = np.array(env.get("wall_color", (0.5, 0.5, 0.48)))
    Lw = max(L + 3.0, L + env.get("wall_gap_x", 4), float(np.abs(cp[:, 0]).max()) + 3)
    Ww = max(W + 6.4, W + env.get("wall_gap_y", 5) + 3.0, float(np.abs(cp[:, 1]).max()) + 3)
    Hw = ctx.room_height()

    build_hall_shell(col, Lw, Ww, Hw, material("wall", color=tuple(wall_c), rough=0.85),
                     material("ceiling", color=env.get("ceiling_color", (0.55, 0.55, 0.52)), rough=0.9), wall_thick=0.4)
    accent = np.array(cfg["people"][0]["jersey_color"][:3]) if rng.random() < 0.5 else wall_c * 0.45
    hd = float(rng.uniform(1.6, 2.4))
    tag_far_bg(boxes_mesh("dado", [(0, Ww - 0.22, hd / 2), (0, -Ww + 0.22, hd / 2), (-Lw + 0.22, 0, hd / 2), (Lw - 0.22, 0, hd / 2)],
                          [(2 * Lw, 0.04, hd), (2 * Lw, 0.04, hd), (0.04, 2 * Ww, hd), (0.04, 2 * Ww, hd)],
                          material("wall_accent", color=tuple(np.clip(accent * 0.8 + 0.02, 0, 1)), rough=0.7), col))
    tag_far_bg(boxes_mesh("wall_pads", [(-Lw + 0.3, 0, 1.0), (Lw - 0.3, 0, 1.0)], [(0.12, 7.0, 1.9)] * 2,
                          material("wall_pad", color=tuple(np.clip(np.array(cfg["hoop"].get("pad_color", (0.05, 0.08, 0.3))), 0, 1)), rough=0.6), col))
    nx = int(2 * Lw / 3.2)
    _row_boxes("joists", np.linspace(-Lw + 1.5, Lw - 1.5, nx), 0.0, Hw - 0.55, (0.18, 2 * Ww, 0.8),
               material("joist", color=tuple(np.array(env.get("ceiling_color", (0.5, 0.5, 0.5))) * 0.55), rough=0.6, metal=0.3), col)
    dx = rng.uniform(-Lw + 3, Lw - 5, 3)
    tag_far_bg(boxes_mesh("doors", [(x, Ww - 0.19, 1.05) for x in dx] + [(-Lw + 0.19, rng.uniform(-Ww + 2, -W), 1.05)],
                          [(1.8, 0.05, 2.1)] * 3 + [(0.05, 1.8, 2.1)], material("door", color=(0.12, 0.08, 0.05), rough=0.5), col))
    _row_boxes("door_frames", dx, Ww - 0.2, 2.15, (2.0, 0.06, 0.1), material("door_frame", color=(0.25, 0.25, 0.26), rough=0.4, metal=0.5), col)
    if Hw > 7.5 and rng.random() < 0.8:
        nwin, side = int(2 * Lw / 4.0), (1 if "far" not in env.get("skip_stands", []) else -1)
        _row_boxes("windows", np.linspace(-Lw + 2.5, Lw - 2.5, nwin), side * (Ww - 0.19), Hw - 2.0, (2.6, 0.04, 1.5),
                   material("windows", color=(0.8, 0.85, 0.9), rough=0.2, emission=(0.85, 0.92, 1.0), emit_strength=float(rng.uniform(1.5, 5.0))), col)
    if env.get("scoreboard_texture"):
        x = Lw - 0.25
        tag_far_bg(quad("wall_sb", [(x, 2.2, Hw * 0.55), (x, -2.2, Hw * 0.55), (x, -2.2, Hw * 0.55 + 2.2), (x, 2.2, Hw * 0.55 + 2.2)],
                        no_emit_sampling(material("wall_scoreboard", image=env["scoreboard_texture"], rough=0.4,
                                                  emission=(1, 1, 1), emit_strength=1.2, display_cfgs=ctx.display_cfgs())), col))
    if env.get("banner_texture"):
        m_ban, nb = material("banners", image=env["banner_texture"], rough=0.8), int(env.get("banner_count") or int(rng.integers(3, 8)))
        y, z0b = Ww - 0.22, min(Hw - 3.6, 5.5)
        for k, x in enumerate(np.linspace(-Lw * 0.7, Lw * 0.7, nb)):
            tag_far_bg(quad(f"banner_{k}", [(x - 0.6, y, z0b), (x + 0.6, y, z0b), (x + 0.6, y, z0b + 1.8), (x - 0.6, y, z0b + 1.8)],
                            m_ban, col, uv=((k / nb, 0), ((k + 1) / nb, 0), ((k + 1) / nb, 1), (k / nb, 1))))

    skip, team_cols = compute_skip_stands(env, cp, L, W, side_margin=2.0, max_side_z=4.6), _team_colors(cfg)
    protos = load_protos(ctx.root, crowd_material(team_cols))
    m_wood = material("bleacher", color=tuple(np.array((0.42, 0.27, 0.13)) * rng.uniform(0.6, 1.2)), rough=0.5)
    m_bfront = material("bleacher_front", color=(0.07, 0.07, 0.08), rough=0.6)
    fill = float(env.get("crowd_fill", rng.uniform(0.05, 0.75) if kind == "gym" else rng.uniform(0.0, 0.08)))
    crowd = CrowdController(cuts=ctx.cuts, labels_only=ctx.stage in ("cpu", "labels", "id"),
                            team_mats=[crowd_material([rgb], team_share=0.90) for rgb in team_cols] if team_cols else None,
                            coach_mat=crowd_material(team_cols, dim=0.35, team_share=0.22) if team_cols else None)
    if env.get("crowd_motion", True) and ctx.n_frames > 1:
        crowd.setup_motion(ctx, col, rng, n_groups=16, budget=200)
    n_crowd = 0
    for nm in ("far", "near"):
        if nm in skip:
            continue
        d0 = float(rng.uniform(3.45, 3.75) if nm == "far" else rng.uniform(2.2, 3.2))
        st = Stand(nm, L, W, 2 * Lw - 6.0, d0, 0.36, int(np.clip((Ww - W - d0 - 0.4) / 0.78, 3, 9)),
                   0.78, 0.34, seats=False, pitch=0.60, aisle_every=9.0, aisle_w=1.2)
        st.build(col, m_wood, None, m_front=m_bfront)
        pos, yaw, I, S = st.spots()
        occ = occupancy(S, I, fill, rng, scale=4.0)
        n_crowd += spawn(col, protos, pos[occ], yaw[occ], rng, stand_frac=0.0, tag=f"sp_{nm}", lively=True, far=True, crowd=crowd)
    m_chair = material("chairs", color=env.get("chair_color", (0.3, 0.04, 0.04)), rough=0.6)
    if not np.any((cp[:, 1] > W) & (cp[:, 2] < 3.0)):
        for side in (-1, 1):
            xs = side * (3.5 + np.arange(9) * 0.6)
            n_crowd += _chairs_people(col, np.stack([xs, np.full(len(xs), W + 2.05), np.zeros(len(xs))], -1), -math.pi / 2,
                                      m_chair, protos, rng, 0.55 if kind == "gym" else 0.25, f"bench{side}", crowd)
        _scorers_table(col, 3.0, 0.7, 0.76, W + 2.05, material("table", color=(0.05, 0.05, 0.07), rough=0.5))
        n_crowd += bench_staff(col, protos, rng, c, W + 1.85, x0=8.6, x1=9.5, crowd=crowd)
        n_crowd += _chairs_people(col, np.stack([np.array([-0.9, 0.0, 0.9]), np.full(3, W + 2.93), np.zeros(3)], -1),
                                  -math.pi / 2, m_chair, protos, rng, 0.9, "table", crowd)
    ctx.log("gym: spectators", n_crowd, "fill", round(fill, 2))


def build_outdoor(ctx, col) -> None:
    c, cfg, cp = ctx.court, ctx.cfg, ctx.rig_positions
    L, W, rng = c.half_length, c.half_width, np.random.default_rng(cfg.get("seed", 0) * 7919 + 29)
    m_fence = material("fence", color=(0.35, 0.37, 0.38), rough=0.4, metal=0.7)
    Lw, Ww = L + 4, W + 4
    fence_sides = set(outdoor_fence_sides(cp, W))
    fence_specs = [
        ("far", 2 * Lw, (-Lw, Ww, 0), (1, 0, 0)),
        ("near", 2 * Lw, (-Lw, -Ww, 0), (1, 0, 0)),
        ("left", 2 * Ww, (-Lw, -Ww, 0), (0, 1, 0)),
        ("right", 2 * Ww, (Lw, -Ww, 0), (0, 1, 0)),
    ]
    for name, length, origin, axis in fence_specs:
        if name not in fence_sides:
            continue
        verts, faces, o_a, a_a, h = [], [], np.array(origin, float), np.array(axis, float), 3.6
        for slope in (-1, 1):
            for ic in np.arange(-h, length + h, 0.11):
                z0, z1 = sorted((-ic / slope, (length - ic) / slope))
                bot, top = max(0.0, z0), min(h, z1)
                if bot < top:
                    first = len(verts)
                    verts.extend(o_a + a_a * (ic + slope * z + off) + [0, 0, z] for z, off in ((bot, -0.002), (bot, 0.002), (top, 0.002), (top, -0.002)))
                    faces.append(tuple(range(first, first + 4)))
        mesh_object(f"fence_{name}", verts, faces, None, m_fence, col, smooth=False)

    px, py = np.arange(-Lw, Lw + 0.1, 3.0), np.arange(-Ww, Ww + 0.1, 3.0)
    posts = (([(x, Ww, 1.84) for x in px] if "far" in fence_sides else [])
             + ([(x, -Ww, 1.84) for x in px] if "near" in fence_sides else [])
             + ([( -Lw, y, 1.84) for y in py] if "left" in fence_sides else [])
             + ([(Lw, y, 1.84) for y in py] if "right" in fence_sides else []))
    boxes_mesh("fence_posts", posts, np.tile([0.07, 0.07, 3.74], (len(posts), 1)), m_fence, col)
    rail_defs = [
        ("far", (0, Ww), (2 * Lw, 0.05, 0.05), (2 * Lw + 0.2, 0.18, 0.08)),
        ("near", (0, -Ww), (2 * Lw, 0.05, 0.05), (2 * Lw + 0.2, 0.18, 0.08)),
        ("left", (-Lw, 0), (0.05, 2 * Ww, 0.05), (0.18, 2 * Ww + 0.2, 0.08)),
        ("right", (Lw, 0), (0.05, 2 * Ww, 0.05), (0.18, 2 * Ww + 0.2, 0.08)),
    ]
    active_rails = [r for r in rail_defs if r[0] in fence_sides]
    boxes_mesh("fence_rails", [(xy[0], xy[1], rz) for rz in (0.04, 1.82, 3.62) for _, xy, _, _ in active_rails],
               [sz for _ in range(3) for _, _, sz, _ in active_rails], m_fence, col)
    boxes_mesh("fence_curb", [(xy[0], xy[1], 0.03) for _, xy, _, _ in active_rails],
               [csz for _, _, _, csz in active_rails],
               material("curb", color=(0.24, 0.24, 0.25), rough=0.85), col)
    add_box("grass", (240, 240, 0.01), (0, 0, -0.009), material("grass", color=(0.12, 0.22, 0.06), rough=0.9), col)

    m_bench, protos = material("park_bench", color=(0.25, 0.16, 0.08), rough=0.6), load_protos(ctx.root, crowd_material([]))
    if not np.any((cp[:, 1] > W) & (cp[:, 2] < 3.0)):
        bx = np.array([-6.0, 0.0, 6.0])
        _row_boxes("benches", bx, W + 2.4, 0.42, (2.4, 0.45, 0.07), m_bench, col, far=False)
        boxes_mesh("bench_legs", [(x + s, W + 2.4, 0.2) for x in bx for s in (-1.0, 1.0)], np.tile([0.08, 0.4, 0.4], (6, 1)), m_bench, col)
        k = int(rng.integers(0, 8))
        xs = rng.choice(np.concatenate([b + np.array([-0.90, -0.30, 0.30, 0.90]) for b in bx]), k, replace=False)
        spawn(col, protos, np.stack([xs, np.full(k, W + 2.45), np.zeros(k)], -1), np.full(k, -math.pi / 2), rng, stand_frac=0.0, tag="sp_bench")
        k = int(rng.integers(0, 8))
        sx, sy, keep_st = rng.uniform(-Lw + 1.2, Lw - 1.2, k), rng.uniform(W + 3.1, Ww - 0.7, k), np.ones(k, bool)
        for ia in range(k):
            if any(keep_st[ib] and math.hypot(sx[ia] - sx[ib], sy[ia] - sy[ib]) < 0.85 for ib in range(ia)):
                keep_st[ia] = False
        spawn(col, protos, np.stack([sx[keep_st], sy[keep_st], np.zeros(int(keep_st.sum()))], -1),
              rng.uniform(-2.2, -0.9, int(keep_st.sum())), rng, kind="stand", tag="sp_stand")
