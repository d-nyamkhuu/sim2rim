"""Local compression where two animated basketball jerseys meet."""
from __future__ import annotations

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from scipy.spatial.distance import cdist

from sim2rim.core.skeleton import J
from sim2rim.render.bl_dsl import get_verts, write_fcurve
from sim2rim.render.garment_geom import _edge_graph


def _panel(objects, deps):
    # The shirt and its printed number share a rig and a fold action.
    # Both meshes are skinned directly into court coordinates.
    verts, faces, offset = [], [], 0
    for ob in objects:
        me = ob.evaluated_get(deps).data
        verts.append(get_verts(me, np.float64))
        me.calc_loop_triangles()
        tri = np.empty((len(me.loop_triangles), 3), np.int32)
        me.loop_triangles.foreach_get("vertices", tri.ravel())
        faces.append(tri + offset)
        offset += len(me.vertices)
    return np.vstack(verts), np.vstack(faces)


def _samples(panel, other, bvh, axis):
    """Probe the two facing shells along the line of pressure, including long decal edges."""
    v, t = panel
    # Start behind the contact patch and cast out to the opposing face.
    # Leave a millimetre between the outside surfaces at full pressure.
    near = v @ axis < (other[0] @ axis).max() + 0.001
    _, edges = _edge_graph(len(v), t[near[t].any(axis=1)])
    for p in np.vstack((v[near], v[edges].mean(axis=1))):
        hit, _, _, depth = bvh.ray_cast(p + 0.08 * axis, -axis, 0.081)
        if hit is not None:
            yield (p + hit) * 0.5, 0.081 - depth


def _compression(a, b, axis):
    # The broad phase uses chest positions. Confirm actual intersections
    # before loading the fabric, especially for players passing side by side.
    trees = [BVHTree.FromPolygons(v.tolist(), t.tolist(), all_triangles=True) for v, t in (a, b)]
    if not trees[0].overlap(trees[1]):
        return None
    contacts = [*_samples(a, b, trees[1], axis), *_samples(b, a, trees[0], -axis)]
    if not contacts:
        return None
    points, depth = map(np.asarray, zip(*contacts))

    def dent(v):
        # Share the load. Spread it over a palm-sized patch with zero
        # slope at the rim. Overlapping samples must not add their depths.
        amount = np.zeros(len(v))
        for i in range(0, len(depth), 128):
            group = slice(i, i + 128)
            d2 = cdist(v, points[group], "sqeuclidean")
            influence = np.maximum(0, 1 - d2 / 0.12**2)**2
            amount = np.maximum(amount, (influence * depth[group]).max(axis=1))
        return 0.5 * amount[:, None]

    return dent(a[0]) * axis, -dent(b[0]) * axis


def _bind_offset(ob, delta, deps):
    """Undo linear skinning on the displacement only, retaining animated folds."""
    arm = ob.modifiers["arm"].object.evaluated_get(deps)
    transforms = []
    for group in ob.vertex_groups:
        bone = arm.pose.bones[group.name]
        transforms.append(np.array(bone.matrix @ bone.bone.matrix_local.inverted())[:3, :3])
    # The skin and jersey share a cut edge at the armholes and neck.
    if "seam_ease" in ob.data.attributes:
        ease = np.empty(len(delta), np.float32)
        ob.data.attributes["seam_ease"].data.foreach_get("value", ease)
        delta = delta * ease[:, None]
    ids = np.flatnonzero(delta.any(axis=1))
    weights = np.zeros((len(ids), len(transforms)))
    for row, i in enumerate(ids):
        for g in ob.data.vertices[int(i)].groups:
            weights[row, g.group] = g.weight
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    blend = np.einsum("ij,jkl->ikl", weights, transforms)
    rest = get_verts(ob.data)
    rest[ids] += np.einsum("ijk,ik->ij", np.linalg.pinv(blend, rcond=1e-3), delta[ids])
    return rest


def compress_jerseys(people, joints, cuts):
    """Bake only contact frames so rendering, masks and saved scenes use identical surfaces."""
    shirts = [[ob for ob in p["objs"] if ob.name.endswith("_jersey") or "_num_" in ob.name] for p in people]
    # Work from pose, including crops without the start of the box-out.
    pairs = {}
    for i, a in enumerate(shirts):
        for j in range(i):
            if not a or not shirts[j]:
                continue
            chest = joints[:, i, J["chest"]] - joints[:, j, J["chest"]]
            for f in np.flatnonzero(np.linalg.norm(chest, axis=1) < 0.46):
                axis = joints[f, i, J["pelvis"]].astype(float) - joints[f, j, J["pelvis"]]
                axis[2] = 0
                if (length := np.linalg.norm(axis)) > 1e-5:
                    pairs.setdefault(int(f), []).append((i, j, axis / length))
    scene = bpy.context.scene
    original = scene.frame_current
    for f, matches in pairs.items():
        scene.frame_set(f + 1)
        deps = bpy.context.evaluated_depsgraph_get()
        offsets = {}
        for i, j, axis in matches:
            panels = _panel(shirts[i], deps), _panel(shirts[j], deps)
            moves = _compression(*panels, axis)
            if moves is not None:
                for k, move in zip((i, j), moves):
                    if k in offsets:
                        offsets[k] += move
                    else:
                        offsets[k] = move
        for k, delta in offsets.items():
            # A single action drives the shirt and any attached print.
            name = f"Pressure {f + 1}"
            for ob in shirts[k]:
                n = len(ob.data.vertices)
                rest = _bind_offset(ob, delta[:n], deps)
                delta = delta[n:]
                key = ob.shape_key_add(name=name, from_mix=False)
                key.data.foreach_set("co", rest.ravel())
            keys = shirts[k][0].data.shape_keys
            drive = np.zeros(len(joints))
            drive[f] = 1
            write_fcurve(keys.animation_data.action, keys, keys.key_blocks[name].path_from_id("value"), 0, drive, cuts)
    if pairs:
        scene.frame_set(original)
