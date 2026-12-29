"""Render passes: BVH ray-cast visibility/amodal labels, Workbench ID pass, and auto-exposure metering."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
try:
    from mathutils import Vector as _Vector
    from mathutils.bvhtree import BVHTree as _BVHTree
except ImportError:  # pragma: no cover - outside Blender
    _Vector = None
    _BVHTree = None

from sim2rim.camera import project
from sim2rim.core.geom import srgb_to_linear
from sim2rim.core.skeleton import J
from sim2rim.world import WORLD_FILE, WorldTimeline, read_world_view
from sim2rim.render.bl_dsl import get_verts, is_occluder_excluded, temp_scene_overrides
from sim2rim.render.occlusion import surface_indices
from sim2rim.render.card_alpha import ALPHA_CUT, face_alpha_coverage, polygon_uv_at, sample_alpha

KP_TOL = np.full(len(J), 0.12)
for _n in ("pelvis", "spine", "chest", "neck", "l_hip", "r_hip", "l_shoulder", "r_shoulder"):
    KP_TOL[J[_n]] = 0.32
for _n in ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe"):
    KP_TOL[J[_n]] = 0.10


ALPHA_CARD_KINDS = ("hair", "eyebrows", "eyelashes")  # card_material(): texture alpha cuts the quads in RGB
_ID_CUT_ATTR, _ID_CUT_GROUP = "sim2rim_id_cut", "Sim2RimIdAlphaCut"


def _cast_ray_to_point(scene, deps, origin: tuple[float, float, float], point, dist_bias: float = 0.0, cards=None, *,
                       raycaster=None):
    """First hit towards `point`; with `cards`, hits on transparent texels of alpha-cut cards are passed through."""
    cx, cy, cz = origin
    dx, dy, dz = float(point[0]) - cx, float(point[1]) - cy, float(point[2]) - cz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    inv = 1.0 / dist if dist > 1e-9 else 0.0
    d = (dx * inv, dy * inv, dz * inv)
    if raycaster is not None:
        hit, loc, _nrm, idx, hob = raycaster.ray_cast(origin, d, dist + dist_bias)
    else:
        hit, loc, _nrm, idx, hob, _mat = scene.ray_cast(deps, origin, d, distance=dist + dist_bias)
    if cards is not None:
        o, travelled = origin, 0.0
        for _ in range(16):
            if not (hit and cards.transparent(hob, idx, loc)):
                break
            travelled += math.sqrt(sum((float(loc[i]) - o[i]) ** 2 for i in range(3))) + 1e-4
            remaining = dist + dist_bias - travelled
            if remaining <= 0:
                hit = False
                break
            o = tuple(float(loc[i]) + d[i] * 1e-4 for i in range(3))
            if raycaster is not None:
                hit, loc, _nrm, idx, hob = raycaster.ray_cast(o, d, remaining)
            else:
                hit, loc, _nrm, idx, hob, _mat = scene.ray_cast(deps, o, d, distance=remaining)
    return hit, loc, hob, dist


_DEFORM_MODS = frozenset({
    "ARMATURE", "CLOTH", "SOFT_BODY", "NODES", "DISPLACE",
    "LATTICE", "MESH_DEFORM", "SURFACE_DEFORM", "SIMPLE_DEFORM",
})


def _world_aabb(ob, M_np: np.ndarray, pad: float = 1e-3) -> tuple[float, float, float, float, float, float]:
    bb = np.asarray(ob.bound_box, dtype=np.float64)
    wc = bb @ M_np[:3, :3].T + M_np[:3, 3]
    lo = wc.min(0) - pad
    hi = wc.max(0) + pad
    return float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])


class _SceneRayBVH:
    """Fast AABB-culled per-object BVHTree raycaster replacing slow `scene.ray_cast` across 300+ scene objects.

    Static objects build their `BVHTree` once per clip; moving rigid objects build once and update only their
    world matrix/AABB per frame; deforming (skinned) meshes rebuild once per frame (shared across all multiview
    cameras). Falls back cleanly to `scene.ray_cast` when `BVHTree.FromObject` is unavailable."""

    def __init__(self, deps, *, skinned: set[str], moving_names: set[str], card_tri_map: dict[str, np.ndarray]):
        self._static: list[tuple] = []
        self._rigid_dyn: list[tuple] = []   # (ob, bvh, tri_to_poly)
        self._deform_obs: list[tuple] = []  # (ob, tri_to_poly)
        self._active: list[tuple] = []
        self.ok = False
        if _BVHTree is None or _Vector is None or not hasattr(_BVHTree, "FromObject"):
            return
        try:
            for ob in bpy.context.scene.objects:
                if ob.type != "MESH" or ob.hide_viewport or not len(ob.data.polygons):
                    continue
                t2p = card_tri_map.get(ob.name)
                deforming = (
                    ob.name in skinned
                    or any(m.type in _DEFORM_MODS for m in ob.modifiers)
                    or (ob.data.shape_keys is not None and ob.data.shape_keys.animation_data is not None)
                )
                if deforming:
                    self._deform_obs.append((ob, t2p))
                    continue
                oe = ob.evaluated_get(deps)
                bvh = _BVHTree.FromObject(oe, deps)
                moving = (ob.name in moving_names or ob.animation_data is not None or ob.parent is not None)
                if moving:
                    self._rigid_dyn.append((ob, bvh, t2p))
                else:
                    M = oe.matrix_world.copy()
                    inv_M = M.inverted()
                    inv_R = inv_M.to_3x3()
                    x0, y0, z0, x1, y1, z1 = _world_aabb(oe, np.asarray(M, dtype=np.float64))
                    self._static.append((x0, y0, z0, x1, y1, z1, bvh, M, inv_M, inv_R, ob, t2p))
            self.ok = True
        except Exception as exc:  # pragma: no cover - defensive fallback inside Blender
            print(f"[sim2rim] BVH raycaster unavailable ({exc!r}); using scene.ray_cast", flush=True)
            self.ok = False

    def update_frame(self, deps) -> None:
        if not self.ok:
            return
        entries = list(self._static)
        for ob, bvh, t2p in self._rigid_dyn:
            oe = ob.evaluated_get(deps)
            M = oe.matrix_world.copy()
            inv_M = M.inverted()
            inv_R = inv_M.to_3x3()
            x0, y0, z0, x1, y1, z1 = _world_aabb(oe, np.asarray(M, dtype=np.float64))
            entries.append((x0, y0, z0, x1, y1, z1, bvh, M, inv_M, inv_R, ob, t2p))
        for ob, t2p in self._deform_obs:
            oe = ob.evaluated_get(deps)
            bvh = _BVHTree.FromObject(oe, deps)
            M = oe.matrix_world.copy()
            inv_M = M.inverted()
            inv_R = inv_M.to_3x3()
            x0, y0, z0, x1, y1, z1 = _world_aabb(oe, np.asarray(M, dtype=np.float64))
            entries.append((x0, y0, z0, x1, y1, z1, bvh, M, inv_M, inv_R, ob, t2p))
        self._active = entries

    def ray_cast(self, origin: tuple[float, float, float], direction: tuple[float, float, float], distance: float):
        ox, oy, oz = origin
        dx, dy, dz = direction
        inv_dx = 1.0 / dx if abs(dx) > 1e-12 else 1e18
        inv_dy = 1.0 / dy if abs(dy) > 1e-12 else 1e18
        inv_dz = 1.0 / dz if abs(dz) > 1e-12 else 1e18
        o_vec, d_vec = _Vector(origin), _Vector(direction)
        best_d = float(distance)
        best_loc = best_nrm = best_ob = None
        best_idx = -1
        for x0, y0, z0, x1, y1, z1, bvh, M, inv_M, inv_R, ob, t2p in self._active:
            tx1 = (x0 - ox) * inv_dx
            tx2 = (x1 - ox) * inv_dx
            if tx1 > tx2:
                tx1, tx2 = tx2, tx1
            ty1 = (y0 - oy) * inv_dy
            ty2 = (y1 - oy) * inv_dy
            if ty1 > ty2:
                ty1, ty2 = ty2, ty1
            tmin = tx1 if tx1 > ty1 else ty1
            tmax = tx2 if tx2 < ty2 else ty2
            if tmax < 0.0 or tmin > tmax or tmin > best_d:
                continue
            tz1 = (z0 - oz) * inv_dz
            tz2 = (z1 - oz) * inv_dz
            if tz1 > tz2:
                tz1, tz2 = tz2, tz1
            if tz1 > tmin:
                tmin = tz1
            if tz2 < tmax:
                tmax = tz2
            if tmax < 0.0 or tmin > tmax or tmin > best_d:
                continue
            d_l = inv_R @ d_vec
            scale = d_l.length
            if scale <= 1e-12:
                continue
            loc_l, nrm_l, tri_idx, d_hit = bvh.ray_cast(inv_M @ o_vec, d_l / scale, best_d * scale)
            if loc_l is not None:
                d_w = d_hit / scale
                if d_w < best_d:
                    best_d = d_w
                    best_loc = M @ loc_l
                    best_nrm = nrm_l
                    best_ob = ob
                    best_idx = int(t2p[tri_idx]) if (t2p is not None and 0 <= tri_idx < len(t2p)) else tri_idx
        if best_ob is None:
            return False, None, None, -1, None
        return True, best_loc, best_nrm, best_idx, best_ob


def _alpha_image(ob):
    """Image whose Alpha output drives the material's Alpha (card_material / decal_material), if any."""
    for slot in ob.material_slots:
        nt = getattr(slot.material, "node_tree", None)
        if nt is None:
            continue
        for link in nt.links:
            if (link.from_node.type == "TEX_IMAGE" and link.from_socket.name == "Alpha" and link.to_socket.name == "Alpha"
                    and link.from_node.image is not None):
                return link.from_node.image
    return None


def card_alpha_sources(objs, kinds=ALPHA_CARD_KINDS) -> dict[str, dict]:
    """Per alpha-cut card object: texture alpha (Blender row order) and loop topology/UVs of its mesh.

    Optional refinement: on any API surprise it logs and returns {} (cards then act as solid quads, as before)."""
    try:
        return _card_alpha_sources(objs, kinds)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        print(f"[sim2rim] card alpha unavailable ({exc!r}); treating hair/brow/lash cards as solid", flush=True)
        return {}


def _card_alpha_sources(objs, kinds) -> dict[str, dict]:
    out, images = {}, {}
    for ob in objs:
        if ob.type != "MESH" or ob.get("sim2rim_card") not in kinds or (img := _alpha_image(ob)) is None:
            continue
        key = img.as_pointer()
        if key not in images:
            images[key] = None
            n_px = len(img.pixels) if getattr(img, "alpha_mode", "STRAIGHT") != "NONE" else 0  # len() loads the buffer
            w, h = img.size
            if n_px and w * h and n_px // (w * h) == 4:
                px = np.empty(n_px, np.float32)
                img.pixels.foreach_get(px)
                alpha = px.reshape(h, w, 4)[..., 3].copy()
                images[key] = alpha if float(alpha.min()) < ALPHA_CUT else None
        me = ob.data
        if images[key] is None or not me.uv_layers or not len(me.polygons):
            continue
        nl, npoly = len(me.loops), len(me.polygons)
        uv, lv = np.empty(nl * 2, np.float32), np.empty(nl, np.int32)
        ls, lt = np.empty(npoly, np.int32), np.empty(npoly, np.int32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        me.loops.foreach_get("vertex_index", lv)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        tri_to_poly = None
        if hasattr(me, "calc_loop_triangles"):
            me.calc_loop_triangles()
            if ntri := len(me.loop_triangles):
                tri_to_poly = np.empty(ntri, np.int32)
                me.loop_triangles.foreach_get("polygon_index", tri_to_poly)
        out[ob.name] = dict(ob=ob, alpha=images[key], loop_start=ls, loop_total=lt, loop_vert=lv,
                            loop_uv=uv.reshape(-1, 2), n_verts=len(me.vertices), tri_to_poly=tri_to_poly)
    return out


class CardAlphaTest:
    """Decides whether a ray hit on an alpha-cut card lands on a transparent texel (evaluated mesh, cached per frame)."""

    def __init__(self, cards: dict[str, dict], deps):
        self.cards, self.deps, self._world = cards, deps, {}

    def new_frame(self) -> None:
        self._world.clear()

    def _positions(self, name: str, info: dict) -> np.ndarray:
        if (P := self._world.get(name)) is None:
            oe = info["ob"].evaluated_get(self.deps)
            me = oe.to_mesh()
            try:
                P = get_verts(me, np.float64) if len(me.vertices) == info["n_verts"] else np.zeros((0, 3))
            finally:
                oe.to_mesh_clear()
            M = np.array(oe.matrix_world)
            P = self._world[name] = P @ M[:3, :3].T + M[:3, 3]
        return P

    def transparent(self, hob, idx, loc) -> bool:
        info = self.cards.get(hob.name) if hob is not None else None
        if info is None or not 0 <= idx < len(info["loop_start"]):
            return False
        P = self._positions(hob.name, info)
        if not len(P):
            return False
        s, n = int(info["loop_start"][idx]), int(info["loop_total"][idx])
        uv = polygon_uv_at(P[info["loop_vert"][s:s + n]], info["loop_uv"][s:s + n], tuple(loc))
        return float(sample_alpha(info["alpha"], uv)) < ALPHA_CUT


def id_alpha_cuts(objs) -> tuple[list, list]:
    """ID-pass handling of alpha-cut cards: (objects to hide, [(hair object, faces to drop)]).

    Workbench's flat OBJECT colour cannot alpha-test, so the full quads would be drawn. Eyebrows/eyelashes lie on the
    face (same ID) and are hidden; hair drops faces whose mean texture alpha is below 50%."""
    cards = card_alpha_sources(objs)
    hide = [info["ob"] for info in cards.values() if info["ob"].get("sim2rim_card") != "hair"]
    cuts = []
    for info in cards.values():
        if info["ob"].get("sim2rim_card") == "hair":
            drop = face_alpha_coverage(info["alpha"], info["loop_total"], info["loop_uv"]) < ALPHA_CUT
            if drop.any():
                cuts.append((info["ob"], drop))
    return hide, cuts


def label_frame_range(ctx) -> tuple[int, int]:
    """0-based, half-open range of frames `label_pass` records (matches each record's "frame")."""
    T = ctx.n_frames
    return (ctx.frame_start - 1 if ctx.frame_start else 0), (min(ctx.frame_end, T) if ctx.frame_end else T)


def id_colors(people, ball, hoops, floor) -> dict[str, tuple[int, int, int]]:
    table: dict[str, tuple[int, int, int]] = {}
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.color = (0.0, 0.0, 0.0, 1.0)
    vals = [(r, g, b) for r in range(20, 256, 47) for g in range(20, 256, 47) for b in range(20, 256, 47)]
    np.random.default_rng(3).shuffle(vals)
    idx = 0

    def assign(ob, key: str) -> None:
        nonlocal idx
        if key not in table:
            table[key], idx = vals[idx], idx + 1
        c = srgb_to_linear(np.array(table[key]) / 255.0)
        ob.color = (float(c[0]), float(c[1]), float(c[2]), 1.0)

    for pe in people:
        for ob in pe["objs"]:
            assign(ob, f"person_{pe['pid']}")
    assign(ball, "ball")
    for key, ob in hoops.items():
        assign(ob, key)
    assign(floor, "floor")
    return table


def _load_view_camera(ctx, view_dir: str) -> dict:
    if os.path.abspath(view_dir) == os.path.abspath(ctx.clip_dir):
        cfg, gt = ctx.cfg, ctx.gt
    else:
        with open(os.path.join(view_dir, "scene.json")) as fh:
            cfg = json.load(fh)
        gt = read_world_view(view_dir, cfg) or np.load(os.path.join(view_dir, "gt.npz"))
    return dict(
        Wpx=cfg["width"], Hpx=cfg["height"],
        K=gt["cam_K"], R=gt["cam_R"], t=gt["cam_t"], cam_pos=gt["cam_pos"],
        lenses=(gt["dist_coeffs"] if "dist_coeffs" in gt else None),
        rng=np.random.default_rng(1),
    )


class _LabelGeometry:
    """World-space geometry of every labelled object, evaluated once per frame and shared by all views."""

    def __init__(self, deps, people, ball, hoops, joints, publisher=None):
        self.deps, self.people, self.ball, self.joints, self.publisher = deps, people, ball, joints, publisher
        self.groups = {ob.name: f"person_{pe['pid']}" for pe in people for ob in pe["objs"]}
        self.groups[ball.name] = "ball"
        self.groups.update({ob.name: k for k, ob in hoops.items()})
        self.skinned = {n for n in self.groups if any(m.type == "ARMATURE" for m in bpy.data.objects[n].modifiers)}
        self._local = {n: get_verts(bpy.data.objects[n].data) for n in self.groups if n not in self.skinned}
        self._bbox_objs = [[ob for i, ob in enumerate(pe["objs"]) if i == 0 or (
            not ob.get("sim2rim_decal") and ob.get("sim2rim_card") not in ("eyes", "eyelashes", "eyebrows"))] for pe in people]
        self._landmarks = [self._body_json(pe, "landmarks") for pe in people]
        self._overrides = [self._body_json(pe, "kp_override") for pe in people]
        self._tolerances = []
        for landmarks in self._landmarks:
            tol = KP_TOL.copy()
            for name in landmarks:
                tol[J[name]] = 0.04
            self._tolerances.append(tol)
        self._hoops = [(key, ob) for key, ob in hoops.items() if key.startswith(("rim", "backboard"))]
        self._bench = [ob for ob in bpy.data.objects if ob.get("ignore_category")]
        self._bench_samples = {}
        for ob in self._bench:
            if ob.data.shape_keys is None and ob.data.name not in self._bench_samples:
                self._bench_samples[ob.data.name] = self._sample_mesh(ob.data)
        self._static_bench, self._static_hoops = {}, {}

    @staticmethod
    def _body_json(person, name):
        body = person["objs"][0] if person["objs"] else {}
        return (json.loads(body[name]) or {}) if name in body else {}

    @staticmethod
    def _sample_mesh(mesh):
        verts = mesh.vertices
        return np.array([tuple(verts[int(i)].co) for i in np.linspace(0, len(verts) - 1, 16, dtype=int)])

    def freeze_static(self):
        """Keep the world geometry of hoops and bench figures that cannot move during a clip."""
        for ob in self._bench:
            if ob.animation_data is None and ob.parent is None and ob.data.shape_keys is None:
                self._static_bench[ob.name] = self._bench_world(ob)
        for key, ob in self._hoops:
            if ob.animation_data is None and ob.parent is None:
                self._static_hoops[key] = self._world_verts(ob)

    def _bench_world(self, ob):
        evaluated = ob.evaluated_get(self.deps)
        M = np.asarray(evaluated.matrix_world)
        local = self._bench_samples[ob.data.name] if ob.data.shape_keys is None else self._sample_mesh(evaluated.data)
        return tuple(P @ M[:3, :3].T + M[:3, 3] for P in (np.asarray(evaluated.bound_box), local))

    def _world_verts(self, ob):
        evaluated = ob.evaluated_get(self.deps)
        M = np.array(evaluated.matrix_world)
        if ob.name in self.skinned:
            P = get_verts(evaluated.to_mesh())
            evaluated.to_mesh_clear()
        else:
            P = self._local[ob.name]
        return P @ M[:3, :3].T + M[:3, 3]

    def _person(self, fi, k):
        parts = [self._world_verts(ob) for ob in self._bbox_objs[k]]
        joints, landmarks, overrides = self.joints[fi, k].copy(), self._landmarks[k], self._overrides[k]
        for name, vertices in landmarks.items():
            joints[J[name]] = parts[0][vertices].mean(0)
        for name, track in overrides.items():
            joints[J[name]] = np.asarray(track[fi])
        moved = {}
        if self.publisher is not None:
            self.publisher.record(fi, k, joints, self.deps)
        else:
            moved = {name: joints[J[name]].tolist() for name in (*landmarks, *overrides)}
        return np.concatenate(parts), joints, moved, self._tolerances[k]

    def evaluate(self, fi):
        return SimpleNamespace(
            people=[self._person(fi, k) for k in range(len(self.people))],
            ball=self._world_verts(self.ball),
            hoops=[(key, self._static_hoops[key] if key in self._static_hoops else self._world_verts(ob))
                   for key, ob in self._hoops],
            bench=[(ob, *(self._static_bench.get(ob.name) or self._bench_world(ob))) for ob in self._bench],
        )


class _PosePublisher:
    """Collects the rendered pose, so the saved world matches the labels."""

    def __init__(self, path, people, joints):
        self.path, self.joints = path, joints.copy()
        self.arms = [pe["objs"][0].find_armature() for pe in people]
        self.rigs = [dict(pid=pe["pid"], bones=list(arm.pose.bones.keys())) for pe, arm in zip(people, self.arms)]
        self.offsets = np.cumsum([0, *(len(rig["bones"]) for rig in self.rigs)])
        self.matrices = np.empty((len(joints), self.offsets[-1], 3, 4), np.float32)

    def record(self, fi, k, joints, deps):
        arm = self.arms[k].evaluated_get(deps)
        # Blender's foreach_get exposes the column-major storage of Matrix.
        pose = np.empty((len(arm.pose.bones), 4, 4), np.float32)
        arm.pose.bones.foreach_get("matrix", pose.ravel())
        self.matrices[fi, self.offsets[k]:self.offsets[k + 1]] = np.asarray(arm.matrix_world)[:3] @ pose.transpose(0, 2, 1)
        self.joints[fi, k] = joints

    def save(self):
        world = WorldTimeline.load(self.path)
        world.set_rendered_pose(self.joints, self.rigs, self.matrices)
        world.save(self.path)


class _ViewLabeler:
    """Projects one frame's geometry into one camera and ray-casts its visibility."""

    def __init__(self, camera, groups, cast):
        self.camera, self.groups, self._cast_ray = camera, groups, cast
        self.size, self.rng = [camera["Wpx"], camera["Hpx"]], camera["rng"]

    def label(self, fi, people, geometry):
        cam = self.camera
        self.fi, self.objects = fi, {}
        self.K, self.R, self.t = cam["K"][fi], cam["R"][fi], cam["t"][fi]
        self.lens = cam["lenses"][fi] if cam["lenses"] is not None else None
        self.origin = tuple(float(x) for x in cam["cam_pos"][fi])
        sideline = [dict(category=ob["ignore_category"], corners=corners.tolist())
                    for ob, corners, surface in geometry.bench if self._bench_visible(ob, corners, surface)]
        for person, (verts, joints, moved, tolerances) in zip(people, geometry.people, strict=True):
            key = f"person_{person['pid']}"
            self._record(key, verts, 40, joints, tolerances, person["pid"])
            if moved:
                self.objects[key]["kp3d"] = moved
        self._record("ball", geometry.ball, 24)
        for key, verts in geometry.hoops:
            self._record(key, verts, 16)
        return {"frame": fi, "objects": self.objects, "sideline_people": sideline}

    def _project(self, X):
        # The pinhole render is overscanned. Clip in the delivered image.
        uv, z = project(self.K, self.R, self.t, X, self.lens)
        return uv, z, (z > 0.05) & (uv >= 0).all(1) & (uv < self.size).all(1)

    def _cast(self, point, bias=0.0):
        return self._cast_ray(self.origin, point, bias)

    def _bench_visible(self, ob, corners, surface):
        uv, z, _ = self._project(corners)
        if z.max() <= 0.05 or (uv.max(0) < 0).any() or (uv.min(0) >= self.size).any():
            return False
        for point in surface[self._project(surface)[2]]:
            hit, _, first, _ = self._cast(point, 0.02)
            if hit and first.name == ob.name:
                return True
        return False

    def _record(self, key, P, n_samples, joints=None, tolerances=None, actor=0):
        uv, z, visible = self._project(P)
        front = z > 0.05
        if not np.any(front):
            self.objects[key] = dict(in_view=False)
            return
        uvf, inside = uv[front], visible[front]
        x0, y0 = uvf.min(0)
        x1, y1 = uvf.max(0)
        record = dict(in_view=bool(np.any(inside)), bbox_amodal=[float(x0), float(y0), float(x1), float(y1)],
                      truncation=float(1 - inside.mean()), depth=float(np.median(z[front])))
        refine = False
        if joints is not None:
            record["kp_vis"], blocked = self._joint_visibility(key, joints, tolerances)
            refine = blocked and 2 in record["kp_vis"]
        if np.any(inside):
            candidates = np.flatnonzero(visible)
            probes = surface_indices(len(candidates), n_samples, self.rng, refine=refine, frame=self.fi, actor=actor)
            record["occlusion"], record["n_samples"] = self._occlusion(key, P[candidates[probes]])
        self.objects[key] = record

    def _joint_visibility(self, key, joints, tolerances):
        """COCO visibility per joint, and whether a different object covers any of them."""
        _, _, inside = self._project(joints)
        cx, cy, cz = self.origin
        visibility, blocked = [], False
        for i, point in enumerate(joints):
            if not inside[i]:
                visibility.append(0)
                continue
            hit, loc, ob, dist = self._cast(point)
            if not hit:
                visibility.append(2)
                continue
            group = self.groups.get(ob.name)
            depth = dist - math.sqrt((float(loc[0]) - cx) ** 2 + (float(loc[1]) - cy) ** 2 + (float(loc[2]) - cz) ** 2)
            own = group == key and (depth < tolerances[i] or (i == J["head_top"] and ob.get("sim2rim_card") == "hair"))
            seen = own or (group is None and depth < 0.05)
            visibility.append(2 if seen else 1)
            # Do not interpret self-occlusion (a turned head, for example)
            # as evidence that a different object covers this player.
            blocked |= group != key and not seen
        return visibility, blocked

    def _occlusion(self, key, points):
        """Share of surface points hidden by other objects, and how many points gave an answer."""
        visible = occluded = 0
        for point in points:
            hit, loc, ob, _ = self._cast(point, -0.01)
            if not hit:
                visible += 1
            elif self.groups.get(ob.name) != key:
                occluded += 1
            elif sum((float(loc[i]) - float(point[i])) ** 2 for i in range(3)) < 0.0009:
                visible += 1
        return float(occluded / max(visible + occluded, 1)), int(visible + occluded)


def label_pass_views(ctx, people, ball, hoops, view_dirs: list[str] | tuple[str, ...]) -> list[list[dict]]:
    """Compute per-frame 2D/3D visibility & amodal labels across one or more synchronized views.

    Evaluates `frame_set`, skinned vertices, and per-frame `BVHTree`s ONCE per frame and projects/raycasts
    across all views, avoiding 4x redundant depsgraph/skinning/BVH work in multiview clips."""
    s, deps = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    cameras = [_load_view_camera(ctx, vd) for vd in view_dirs]
    joints, T, (f0, f1) = ctx.gt["joints"], ctx.n_frames, label_frame_range(ctx)
    # A full label pass evaluates each armature only once. Partial/legacy passes
    # keep sparse overrides in their own labels and never replace a complete world.
    publisher = None
    if "world_version" in ctx.cfg and (f0, f1) == (0, T) and (world := Path(ctx.clip_root) / WORLD_FILE).is_file():
        publisher = _PosePublisher(world, people, joints)
    geometry = _LabelGeometry(deps, people, ball, hoops, joints, publisher)

    hidden = [(ob, ob.hide_viewport) for ob in bpy.data.objects if is_occluder_excluded(ob, ctx.glass)]
    for ob, _ in hidden:
        ob.hide_viewport = True
    sources = card_alpha_sources([ob for pe in people for ob in pe["objs"]])
    cards = CardAlphaTest(sources, deps) if sources else None
    card_tris = {n: info["tri_to_poly"] for n, info in sources.items() if info.get("tri_to_poly") is not None}
    records: list[list[dict]] = [[] for _ in cameras]
    try:
        s.frame_set(f0 + 1)
        bvh = _SceneRayBVH(deps, skinned=geometry.skinned, moving_names={ball.name}, card_tri_map=card_tris)
        raycaster = bvh if bvh.ok else None

        def cast(origin, point, bias):
            return _cast_ray_to_point(s, deps, origin, point, bias, cards, raycaster=raycaster)

        geometry.freeze_static()
        labelers = [_ViewLabeler(camera, geometry.groups, cast) for camera in cameras]
        for fi in range(f0, f1):
            s.frame_set(fi + 1)
            if cards is not None:
                cards.new_frame()
            if raycaster is not None:
                bvh.update_frame(deps)
            frame = geometry.evaluate(fi)
            for labeler, out in zip(labelers, records):
                out.append(labeler.label(fi, people, frame))
            if fi % 50 == 0:
                ctx.log(f"labels frame {fi}/{T}")
    finally:
        for ob, previous in hidden:
            ob.hide_viewport = previous
    if publisher is not None:
        publisher.save()
    return records


def label_pass(ctx, people, ball, hoops) -> list[dict]:
    return label_pass_views(ctx, people, ball, hoops, [ctx.clip_dir])[0]


def _settable(obj, vals: dict) -> dict:
    """Drop (and log) settings this Blender build does not have; values are not probed (setting view_transform
    can reset `look`, so a probe-and-restore would not be side-effect free)."""
    missing = [k for k in vals if not hasattr(obj, k)]
    if missing:
        print(f"[sim2rim] ID pass: {type(obj).__name__} has no {', '.join(missing)}; left as is", flush=True)
    return {k: v for k, v in vals.items() if k not in missing}


def _id_cut_group():
    ng = bpy.data.node_groups.get(_ID_CUT_GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(_ID_CUT_GROUP, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    sel = ng.nodes.new("GeometryNodeInputNamedAttribute")
    sel.data_type, sel.inputs["Name"].default_value = "BOOLEAN", _ID_CUT_ATTR
    cut = ng.nodes.new("GeometryNodeDeleteGeometry")
    cut.domain = "FACE"
    ng.links.new(gi.outputs["Geometry"], cut.inputs["Geometry"])
    ng.links.new(sel.outputs["Attribute"], cut.inputs["Selection"])
    ng.links.new(cut.outputs["Geometry"], go.inputs["Geometry"])
    return ng


def _add_id_cut(ob, drop) -> object | None:
    """Render-only Geometry Nodes modifier deleting `drop` faces (viewport/ray casts keep the full mesh)."""
    mod = None
    try:
        attr = ob.data.attributes.get(_ID_CUT_ATTR) or ob.data.attributes.new(_ID_CUT_ATTR, "BOOLEAN", "FACE")
        attr.data.foreach_set("value", np.asarray(drop, bool))
        mod = ob.modifiers.new("sim2rim_id_alpha_cut", "NODES")
        mod.node_group = _id_cut_group()
        mod.show_viewport, mod.show_render = False, True
        return mod
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[sim2rim] ID pass: alpha cut unavailable for {ob.name} ({exc!r}); drawing full cards", flush=True)
        if mod is not None:
            ob.modifiers.remove(mod)
        return None


def render_id_pass(frames_dir: str, hide, alpha_cuts=()) -> None:
    """Workbench flat-colour instance pass. `alpha_cuts`: [(object, faces to drop)] from `id_alpha_cuts`."""
    s = bpy.context.scene
    render = dict(engine="BLENDER_WORKBENCH", dither_intensity=0, use_motion_blur=False, film_transparent=True,
                  filepath=os.path.join(frames_dir, "id_"), resolution_percentage=100, use_compositing=False, use_sequencer=False)
    shading = dict(light="FLAT", color_type="OBJECT", show_object_outline=False, show_cavity=False, show_shadows=False,
                   show_specular_highlight=False, show_xray=False, use_dof=False)
    settings = [
        (s.render, render),
        (s.display.shading, shading),
        (s.display, dict(render_aa="OFF")),
        (s.view_settings, dict(view_transform="Standard", look="None", exposure=0, gamma=1, use_curve_mapping=False)),
        (s.render.image_settings, dict(file_format="PNG", color_mode="RGBA", color_depth="8", compression=15,
                                       color_management="FOLLOW_SCENE")),
    ]
    if getattr(s.display_settings, "display_device", "sRGB") != "sRGB":  # factory default; only touched if changed
        settings.insert(0, (s.display_settings, dict(display_device="sRGB")))
    settings = [(obj, _settable(obj, vals)) for obj, vals in settings]
    mods = []
    try:
        for ob, drop in alpha_cuts:
            if (mod := _add_id_cut(ob, drop)) is not None:
                mods.append((ob, mod))
        with temp_scene_overrides(settings, hide=hide):
            bpy.ops.render.render(animation=True)
    finally:
        for ob, mod in mods:
            ob.modifiers.remove(mod)
            if (attr := ob.data.attributes.get(_ID_CUT_ATTR)) is not None:
                ob.data.attributes.remove(attr)


def auto_exposure(ctx, s) -> None:
    rc = ctx.cfg["render"]
    if not rc.get("auto_exposure", True):
        return
    base = {"arena": 0.43, "gym": 0.41, "practice": 0.41, "outdoor": 0.43}.get(ctx.cfg["env"]["type"], 0.42)
    target = rc.get("exposure_target", base) * 2 ** (0.35 * rc.get("exposure", 0.0))
    tmp = os.path.join(ctx.clip_dir, f"_meter_{os.getpid()}.png")  # unique: label/RGB processes may share clip_dir
    ox, oy = getattr(ctx, "overscan", None) or (0, 0)
    sample_t = (
        (s.eevee, {"taa_render_samples": min(s.eevee.taa_render_samples, 6)})
        if s.render.engine == "BLENDER_EEVEE"
        else (s.cycles, {"samples": 6, "use_denoising": False})
    )
    settings = [(s.render, dict(resolution_percentage=20, use_motion_blur=False, filepath=tmp)),
                (s.render.image_settings, dict(file_format="PNG")), sample_t]
    s.frame_set(max(1, ctx.n_frames // 2))
    try:
        with temp_scene_overrides(settings):
            slope, prev = 0.10, None
            for it in range(5):
                if it == 0:
                    bpy.ops.render.render(write_still=True)
                else:
                    bpy.data.images["Render Result"].save_render(tmp, scene=s)
                img = bpy.data.images.load(tmp, check_existing=False)
                px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                img.pixels.foreach_get(px)
                ww, hh = int(img.size[0]), int(img.size[1])
                bpy.data.images.remove(img)
                lum = np.clip(px.reshape(hh, ww, 4)[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0, 1)
                if ox or oy:  # meter the W x H frame only, not the lens-distortion overscan border
                    x0 = int(round(ox * ww / (ctx.cfg["width"] + 2 * ox)))
                    y0 = int(round(oy * hh / (ctx.cfg["height"] + 2 * oy)))
                    lum = lum[y0:hh - y0, x0:ww - x0]
                    hh, ww = lum.shape
                m = float(0.5 * lum.mean() + 0.5 * lum[hh // 4: hh - hh // 4, ww // 4: ww - ww // 4].mean())
                if ctx.cfg["env"]["type"] == "outdoor":
                    c, fi = ctx.court, s.frame_current - 1
                    x, y = np.meshgrid(np.linspace(-c.half_length, c.half_length, 45), np.linspace(-c.half_width, c.half_width, 25))
                    uv, z = project(ctx.gt["cam_K"][fi], ctx.gt["cam_R"][fi], ctx.gt["cam_t"][fi], np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))))
                    uv *= [ww / ctx.cfg["width"], hh / ctx.cfg["height"]]
                    if (ok := (z > 0) & ((uv >= 0) & (uv < [ww, hh])).all(axis=1)).any():
                        xx, yy = uv[ok].astype(int).T
                        m = float(0.85 * lum[hh - 1 - yy, xx].mean() + 0.15 * m)
                if prev is not None and abs(prev[1]) > 0.05:
                    slope = float(np.clip((m - prev[0]) / prev[1], 0.03, 0.25))
                ctx.log(f"auto exposure: mean {m:.3f} target {target:.3f} exposure {s.view_settings.exposure:+.2f}")
                if abs(m - target) < 0.015:
                    break
                ev = float(np.clip((target - m) / slope, -2.0, 2.0))
                prev = (m, ev)
                s.view_settings.exposure += ev
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
