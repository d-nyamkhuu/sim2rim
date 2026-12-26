"""Blender scene-construction DSL: shader graphs, vectorized meshes, keyframes, and temporary overrides."""
from __future__ import annotations

from contextlib import contextmanager
import math

import bpy
import numpy as np

_BOX_V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32) * 0.5
_BOX_FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
_BOX_F = np.array(_BOX_FACES, np.int32)


def no_emit_sampling(mat):
    """Exclude decorative emissive meshes from Cycles light-tree sampling."""
    if mat is not None and hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        try:
            mat.cycles.emission_sampling = "NONE"
        except (TypeError, AttributeError):
            pass
    return mat


def tag_far_bg(ob):
    if ob is not None:
        try:
            ob["sim2rim_far_bg"] = True
        except TypeError:
            pass
    return ob


def set_ray_visibility(ob, *, shadow: bool | None = None, diffuse: bool | None = None,
                       glossy: bool | None = None, transmission: bool | None = None,
                       motion_blur: bool | None = None, motion_steps: int | None = None,
                       camera_cull: bool | None = None):
    """Configure Cycles object-level ray visibility, motion blur, and camera culling safely."""
    if ob is None:
        return ob
    for attr, val in (("visible_shadow", shadow), ("visible_diffuse", diffuse),
                      ("visible_glossy", glossy), ("visible_transmission", transmission)):
        if val is not None and hasattr(ob, attr):
            setattr(ob, attr, bool(val))
    cy = getattr(ob, "cycles", None)
    if cy is not None:
        if motion_blur is not None and hasattr(cy, "use_motion_blur"):
            cy.use_motion_blur = bool(motion_blur)
        if motion_steps is not None and hasattr(cy, "motion_steps"):
            cy.motion_steps = int(motion_steps)
        if camera_cull is not None and hasattr(cy, "use_camera_cull"):
            cy.use_camera_cull = bool(camera_cull)
    return ob


def is_occluder_excluded(ob, glass: set[str] | frozenset[str] = frozenset()) -> bool:
    return (ob.type == "MESH" and (
        ob.name in glass or ob.name.startswith("net_")
        or bool(ob.get("sim2rim_far")) or bool(ob.get("sim2rim_far_bg")) or bool(ob.get("sim2rim_decal"))
    ))


class ShaderGraph:
    """Ergonomic builder around a Blender material's node tree."""

    def __init__(self, mat):
        self.mat = mat
        mat.use_nodes = True
        self.nt, self.nodes = mat.node_tree, mat.node_tree.nodes
        self.links = getattr(mat.node_tree, "links", None)
        self.bsdf = next((n for n in self.nodes if n.type == "BSDF_PRINCIPLED"), None)
        self.output = next((n for n in self.nodes if n.type == "OUTPUT_MATERIAL"), None)

    @classmethod
    def new(cls, name: str) -> "ShaderGraph":
        return cls(bpy.data.materials.new(name))

    def link(self, src, dst):
        self.links.new(src, dst)
        return dst

    def node(self, bl_type: str, **attrs):
        n = self.nodes.new(bl_type)
        for k, v in attrs.items():
            setattr(n, k, v)
        return n

    def _set_or_link(self, sock, val):
        if hasattr(val, "node"):
            self.links.new(val, sock)
        else:
            sock.default_value = val

    def math(self, op: str, a, b=None, c=None):
        n = self.node("ShaderNodeMath", operation=op)
        for idx, val in enumerate((a, b, c)):
            if val is not None:
                self._set_or_link(n.inputs[idx], float(val) if isinstance(val, (int, float)) else val)
        return n.outputs[0]

    def mix_rgba(self, fac, a, b, *, blend_type: str = "MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend_type)
        for name, val in (("Factor", fac), ("A", a), ("B", b)):
            if val is not None:
                self._set_or_link(n.inputs[name], val)
        return n.outputs["Result"]

    def image(self, path: str, *, non_color: bool = False, uv_scale=None, display_cfgs=()):
        tex = self.node("ShaderNodeTexImage", image=bpy.data.images.load(path, check_existing=True))
        if non_color:
            try:
                tex.image.colorspace_settings.name = "Non-Color"
            except TypeError:
                pass
        for cfg_path, display_frames in display_cfgs:
            if path == cfg_path and display_frames:
                tex.image.source = "SEQUENCE"
                user = tex.image_user
                user.frame_duration, user.use_auto_refresh = 1, True
                prev = None
                for frame, index in enumerate(display_frames, 1):
                    if prev != index:
                        if prev is not None:
                            user.keyframe_insert(data_path="frame_offset", frame=frame - 1)
                        user.frame_offset = index - 1
                        user.keyframe_insert(data_path="frame_offset", frame=frame)
                        prev = index
        if uv_scale is not None:
            mp, tc = self.node("ShaderNodeMapping"), self.node("ShaderNodeTexCoord")
            mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1)
            self.link(tc.outputs["UV"], mp.inputs["Vector"])
            self.link(mp.outputs["Vector"], tex.inputs["Vector"])
        return tex

    def bump(self, height, *, distance: float, strength=None, normal=None, invert: bool = False):
        b = self.node("ShaderNodeBump", invert=invert)
        b.inputs["Distance"].default_value = distance
        if strength is not None:
            self._set_or_link(b.inputs["Strength"], strength if hasattr(strength, "node") else float(strength))
        self.link(height, b.inputs["Height"])
        if normal is not None:
            self.link(normal, b.inputs["Normal"])
        return b.outputs["Normal"]

    def shadow_transparent(self, *, tint=None, alpha_socket=None, primary_shader=None):
        if self.output is None:
            return self
        trans = self.node("ShaderNodeBsdfTransparent")
        if tint is not None:
            trans.inputs["Color"].default_value = (*tint[:3], 1.0)
        shadow_out = trans.outputs["BSDF"]
        if alpha_socket is not None:
            amix = self.node("ShaderNodeMixShader")
            self.link(alpha_socket, amix.inputs[0])
            self.link(shadow_out, amix.inputs[1])
            self.link(self.node("ShaderNodeBsdfDiffuse").outputs["BSDF"], amix.inputs[2])
            shadow_out = amix.outputs["Shader"]
        mix = self.node("ShaderNodeMixShader")
        self.link(self.node("ShaderNodeLightPath").outputs["Is Shadow Ray"], mix.inputs[0])
        self.link(primary_shader or self.bsdf.outputs["BSDF"], mix.inputs[1])
        self.link(shadow_out, mix.inputs[2])
        self.link(mix.outputs["Shader"], self.output.inputs["Surface"])
        return self

    def no_emit_sampling(self):
        return no_emit_sampling(self.mat) and self


def material(
    name: str, color=(0.8, 0.8, 0.8), rough: float = 0.5, metal: float = 0.0, coat: float = 0.0,
    sss: float = 0.0, emission=None, emit_strength: float = 0.0, image: str | None = None,
    transmission: float = 0.0, alpha: float = 1.0, spec: float = 0.5, uv_scale=None,
    shadow_transparent: bool = False, display_cfgs=(),
):
    sg = ShaderGraph.new(name)
    b = sg.bsdf
    for k, v in (("Base Color", (*color[:3], 1.0)), ("Roughness", rough), ("Metallic", metal),
                 ("Coat Weight", coat), ("Coat Roughness", 0.08), ("Subsurface Weight", sss),
                 ("Specular IOR Level", spec), ("Transmission Weight", transmission), ("Alpha", alpha)):
        b.inputs[k].default_value = v
    if emission is not None:
        b.inputs["Emission Color"].default_value = (*emission[:3], 1.0)
        b.inputs["Emission Strength"].default_value = emit_strength
    if image is not None:
        tex = sg.image(image, uv_scale=uv_scale, display_cfgs=display_cfgs)
        sg.link(tex.outputs["Color"], b.inputs["Base Color"])
        if emission is not None:
            sg.link(tex.outputs["Color"], b.inputs["Emission Color"])
    if shadow_transparent:
        t = max(0.5, min(0.98, float(transmission)))
        sg.shadow_transparent(tint=(0.92 * t + 0.05, 0.96 * t + 0.03, 0.97 * t + 0.03))
    return sg.mat


def eevee_glass_material(name: str, transmission: float = 0.92):
    """Architectural tempered-glass shader for EEVEE (transparent + Fresnel specular/sheen)."""
    sg = ShaderGraph.new(name)
    sg.nodes.clear()
    sg.output = sg.node("ShaderNodeOutputMaterial")
    t = max(0.5, min(0.98, float(transmission)))
    tint = (0.90 * t + 0.06, 0.96 * t + 0.03, 0.97 * t + 0.03)
    trans = sg.node("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (*tint, 1.0)
    pane = sg.node("ShaderNodeBsdfPrincipled")
    for k, v in (("Base Color", (0.76, 0.84, 0.88, 1.0)), ("Roughness", 0.14),
                 ("Specular IOR Level", 0.85), ("Coat Weight", 1.0), ("Coat Roughness", 0.03)):
        pane.inputs[k].default_value = v
    lw = sg.node("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    mr = sg.node("ShaderNodeMapRange", clamp=True)
    for k, v in (("From Min", 0.0), ("From Max", 1.0), ("To Min", 0.11), ("To Max", 0.30)):
        mr.inputs[k].default_value = v
    mix = sg.node("ShaderNodeMixShader")
    sg.link(lw.outputs["Facing"], mr.inputs["Value"])
    sg.link(mr.outputs["Result"], mix.inputs[0])
    sg.link(trans.outputs["BSDF"], mix.inputs[1])
    sg.link(pane.outputs["BSDF"], mix.inputs[2])
    sg.shadow_transparent(tint=tint, primary_shader=mix.outputs["Shader"])
    for attr, val in (("surface_render_method", "BLENDED"), ("use_transparency_overlap", False),
                      ("use_transparent_shadow", True), ("use_backface_culling", True)):
        if hasattr(sg.mat, attr):
            setattr(sg.mat, attr, val)
    return sg.mat


# --------------------------------------------------------------------------- Mesh helpers
def get_verts(me, dtype=np.float32) -> np.ndarray:
    if hasattr(me.vertices, "foreach_get"):
        buf = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", buf)
        out = buf.reshape(-1, 3)
        return out if dtype == np.float32 else out.astype(dtype)
    return np.array([v.co[:] for v in me.vertices], dtype=dtype)


def fill_mesh(me, verts, faces=None, counts=None, loop_verts=None) -> None:
    v = np.asarray(verts, np.float32)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    if counts is not None and loop_verts is not None:
        c, lv = np.asarray(counts, np.int32), np.asarray(loop_verts, np.int32)
    else:
        c = np.fromiter((len(f) for f in faces), np.int32, count=len(faces))
        lv = np.fromiter((vi for f in faces for vi in f), np.int32, count=int(c.sum()))
    if len(c):
        starts = np.empty(len(c), np.int32)
        starts[0] = 0
        if len(c) > 1:
            np.cumsum(c[:-1], out=starts[1:])
        me.loops.add(len(lv))
        me.loops.foreach_set("vertex_index", lv)
        me.polygons.add(len(c))
        me.polygons.foreach_set("loop_start", starts)
        me.polygons.foreach_set("loop_total", c)
    me.update()


def mesh_object(name: str, verts, faces, uvs=None, mat=None, collection=None, smooth: bool = True):
    me = bpy.data.meshes.new(name)
    fill_mesh(me, verts, faces)
    if uvs is not None:
        lv = np.fromiter((vi for f in faces for vi in f), np.int32)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, np.float32)[lv].ravel())
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    return ob


def boxes_mesh(name: str, centers, sizes, mat, col, yaw=None):
    centers = np.asarray(centers, np.float32).reshape(-1, 3)
    sizes = np.asarray(sizes, np.float32).reshape(-1, 3)
    if (n := len(centers)) == 0:
        return None
    v = _BOX_V[None] * sizes[:, None]
    if yaw is not None:
        yaw = np.broadcast_to(np.asarray(yaw, np.float32), (n,))
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        v = np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c, v[..., 2]], -1)
    v = v + centers[:, None]
    f = (_BOX_F[None] + (np.arange(n, dtype=np.int32) * 8)[:, None, None]).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    fill_mesh(me, v.reshape(-1, 3), counts=np.full(len(f), 4, np.int32), loop_verts=f.reshape(-1))
    me.validate()
    if mat is not None:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


def box(sx, sy, sz, center=(0, 0, 0)):
    cx, cy, cz = center
    v = [(cx + x * sx / 2, cy + y * sy / 2, cz + z * sz / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    return v, list(_BOX_FACES), [(0, 0)] * 8


def add_box(name: str, size, center, mat, col=None):
    v, f, _ = box(*size, center)
    return mesh_object(name, v, f, None, mat, col, smooth=False)


def quad(name: str, pts, mat, col, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    return mesh_object(name, pts, [(0, 1, 2, 3)], list(uv), mat, col, smooth=False)


def beam(name: str, p0, p1, w: float, h: float, mat, col):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
    a = np.cross(n, [0.0, 0.0, 1.0])
    a = np.array([0.0, 1.0, 0.0]) if np.linalg.norm(a) < 1e-6 else a / np.linalg.norm(a)
    b2 = np.cross(n, a)
    v = [p + sa * a * w / 2 + sb * b2 * h / 2 for p in (p0, p1) for sa in (-1, 1) for sb in (-1, 1)]
    return mesh_object(name, v, list(_BOX_FACES), None, mat, col, smooth=False)


def tube(rx0, ry0, rx1, ry1, length, segs=20, rings=6, cap0=True, cap1=True, z0=0.0, u_offset=0.0):
    prof = ([(math.cos(k / rings * math.pi / 2), -math.sin(k / rings * math.pi / 2) * min(rx0, ry0))
             for k in range(rings, 0, -1)] if cap0 else []) + [(1.0, 0.0), (1.0, length)] + (
           [(math.cos(k / rings * math.pi / 2), length + math.sin(k / rings * math.pi / 2) * min(rx1, ry1))
            for k in range(1, rings + 1)] if cap1 else [])
    verts, uvs = [], []
    denom = length + min(rx0, ry0) + min(rx1, ry1)
    for sc, z in prof:
        t = min(max(z / max(length, 1e-6), 0.0), 1.0)
        rx, ry = rx0 + (rx1 - rx0) * t, ry0 + (ry1 - ry0) * t
        for j in range(segs + 1):
            phi = 2 * math.pi * j / segs
            verts.append((math.cos(phi) * rx * sc, -math.sin(phi) * ry * sc, z + z0))
            uvs.append(((j / segs + u_offset) % 1.0001, (z + min(rx0, ry0)) / denom))
    faces = [(i * (segs + 1) + j, i * (segs + 1) + j + 1, (i + 1) * (segs + 1) + j + 1, (i + 1) * (segs + 1) + j)
             for i in range(len(prof) - 1) for j in range(segs)]
    return verts, faces, uvs


def sphere(r: float, segs: int = 24, rings: int = 12, center=(0, 0, 0)):
    cx, cy, cz = center
    verts = [(cx + r * math.sin(math.pi * i / rings) * math.cos(2 * math.pi * j / segs),
              cy + r * math.sin(math.pi * i / rings) * math.sin(2 * math.pi * j / segs),
              cz + r * math.cos(math.pi * i / rings))
             for i in range(rings + 1) for j in range(segs + 1)]
    uvs = [(j / segs, 1.0 - i / rings) for i in range(rings + 1) for j in range(segs + 1)]
    faces = [(i * (segs + 1) + j, (i + 1) * (segs + 1) + j, (i + 1) * (segs + 1) + j + 1, i * (segs + 1) + j + 1)
             for i in range(rings) for j in range(segs)]
    return verts, faces, uvs


def add_batched_weights(group, indices: np.ndarray, values: np.ndarray) -> None:
    ones = indices[values >= 0.9999]
    if len(ones):
        group.add(ones.tolist(), 1.0, "REPLACE")
    if np.any(rest := values < 0.9999):
        ri, rv = indices[rest], np.round(values[rest], 4)
        order = np.argsort(rv, kind="mergesort")
        ri, rv = ri[order], rv[order]
        splits = np.flatnonzero(np.diff(rv) != 0) + 1
        for s0, s1 in zip(np.r_[0, splits], np.r_[splits, len(rv)]):
            if (w := float(rv[s0])) > 0.0:
                group.add(ri[s0:s1].tolist(), w, "REPLACE")


def bind_vertex_weights(ob, names: list[str], weights: np.ndarray) -> None:
    for bi in np.flatnonzero(weights.any(axis=0)):
        nz = np.flatnonzero(weights[:, bi] > 0)
        add_batched_weights(ob.vertex_groups.new(name=names[bi]), nz, weights[nz, bi])


def link_shape_key_action(src_sk, dst_me) -> None:
    if src_sk.animation_data and src_sk.animation_data.action:
        dest_ad = dst_me.shape_keys.animation_data_create()
        dest_ad.action = src_sk.animation_data.action
        if hasattr(src_sk.animation_data, "action_slot"):
            dest_ad.action_slot = src_sk.animation_data.action_slot


# --------------------------------------------------------------------------- Keyframe & override helpers
def keys_with_cuts(vals, cuts=()):
    vals = np.asarray(vals, np.float32)
    T = len(vals)
    ch = np.flatnonzero(vals[1:] != vals[:-1])
    keep = np.unique(np.r_[0, ch, ch + 1, T - 1])
    frames, values, interp = (keep + 1).astype(np.float32), vals[keep], np.ones(len(keep), np.int32)
    for cut in reversed(cuts):
        if 0 < cut < T and vals[cut - 1] != vals[cut]:
            i = np.searchsorted(frames, cut + 1)
            interp[i - 1] = 0
            frames, values, interp = np.insert(frames, i, cut + 0.5), np.insert(values, i, vals[cut]), np.insert(interp, i, 1)
    return frames, values, interp


def write_fcurve(act, datablock, path: str, idx: int, vals, cuts=()) -> None:
    fc = act.fcurve_ensure_for_datablock(datablock, path, index=idx)
    fr, vv, ip = keys_with_cuts(vals, cuts)
    fc.keyframe_points.add(len(fr))
    co = np.empty(2 * len(fr), np.float32)
    co[0::2], co[1::2] = fr, vv
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", ip)
    fc.update()


def animate(ob, loc=None, quat=None, extra=None, cuts=(), *, action_name: str | None = None) -> None:
    ob.animation_data_create()
    act = bpy.data.actions.new(action_name or (ob.name + "_act"))
    ob.animation_data.action = act
    if loc is not None:
        for i in range(3):
            write_fcurve(act, ob, "location", i, loc[:, i], cuts)
    if quat is not None:
        ob.rotation_mode = "QUATERNION"
        for i in range(4):
            write_fcurve(act, ob, "rotation_quaternion", i, quat[:, i], cuts)
    for (path, idx), vals in (extra or {}).items():
        write_fcurve(act, ob, path, idx, vals, cuts)


@contextmanager
def temp_scene_overrides(settings: list[tuple[object, dict]], hide=()):
    original = [(obj, {k: getattr(obj, k) for k in vals}) for obj, vals in settings]
    visibility = [(obj, obj.hide_render) for obj in hide]
    try:
        for obj, vals in settings:
            for k, v in vals.items():
                setattr(obj, k, v)
        for obj, _ in visibility:
            obj.hide_render = True
        yield
    finally:
        for obj, hidden in visibility:
            obj.hide_render = hidden
        for obj, vals in original:
            for k, v in vals.items():
                setattr(obj, k, v)
