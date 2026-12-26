"""Pose the standard uniform and shoes for the offline Blender motion audit.

Use the renderer's default garment patterns and fit. Build once per body,
then scale the rest shapes to each player's height. No cosmetic cloth folds.
"""

from dataclasses import dataclass

import numpy as np

from sim2rim.core.skeleton import ANKLE_H_FRAC, SOLE_CLEARANCE_FRAC, J
from sim2rim.render import garment_geom as gg
from sim2rim.render import rig_pose as rp


@dataclass
class Surface:
    vertices: np.ndarray
    weights: dict
    faces: list

    def pose(self, sol, rest, scale):
        v = self.vertices * scale
        points = np.zeros((len(sol["pelvis"][0]), len(v), 3))
        for bone, (ids, weights) in self.weights.items():
            rotation, head, tail = sol[bone]
            basis, origin, length = rest[bone]
            transform = rotation.copy()
            if bone not in rp._NO_STRETCH:
                transform[:, :, 1] *= (np.linalg.norm(tail - head, axis=1) / length)[:, None]
            local = (v[ids] - origin) @ basis
            posed = local @ transform.transpose(0, 2, 1) + head[:, None]
            points[:, ids] += posed * weights[None, :, None]
        return points


def _surface(vertices, weights, names, faces):
    columns = [i for i, n in enumerate(names) if n in rp.BONE_MAP]
    total = weights[:, columns].sum(1)
    if np.any(total <= 0):
        raise ValueError("unbound garment vertices")
    groups = {}
    for i in columns:
        ids = np.flatnonzero(weights[:, i])
        if len(ids):
            groups[names[i]] = (ids, weights[ids, i] / total[ids])
    return Surface(vertices, groups, [list(map(int, face)) for face in faces])


def prepare(path):
    """Use the fitted shell shoe variant, without optional shoe assets."""
    from mathutils.bvhtree import BVHTree

    with np.load(path) as data:
        d = {k: data[k] for k in data.files if not k.startswith("x")}
    v = d["verts"].astype(float)
    count, fv = d["face_counts"], d["face_verts"]
    faces = [fv[i : i + n] for i, n in zip(np.r_[0, np.cumsum(count)[:-1]], count)]
    region = gg._Regions(d, v, 1.0)
    names = region.names
    weights = np.zeros((len(v), len(names)))
    weights[d["w_vert"], d["w_bone"]] = d["w_val"]
    tri = gg._triangulate(count, fv)
    hip, chest = (region.heads[k][2] for k in ("pelvis", "spine_03"))
    knee = (region.heads["calf_l"][2] + region.heads["calf_r"][2]) / 2
    shorts, jersey = region.shorts(0.065), d["reg_jersey"]
    covered = np.union1d(jersey, shorts)
    ease = gg._sew_uniform(v, gg._vertex_normals(v, tri), weights, faces, covered, 1.0, chest)
    normals = gg._vertex_normals(v, tri)
    surface = BVHTree.FromPolygons(v, tri, all_triangles=True), tri
    edges = gg._boundary_edges([faces[f] for f in jersey])
    shoulder = np.unique(edges[(v[edges, 2] > chest).all(1)])
    strip = np.setdiff1d(region.faces(np.isin(np.arange(len(v)), shoulder)), covered)

    def shell(ids, offset, **kwargs):
        geometry, _ = gg._shell_geometry(
            v,
            normals,
            count,
            fv,
            d["face_uvs"],
            d["uvs"],
            ids,
            offset,
            surface,
            weights,
            names,
            **kwargs,
        )
        xyz, w, _, polygons, _ = geometry
        return _surface(xyz, w, names, polygons)

    torso = shell(
        jersey,
        gg._jersey_offset(v[:, 2], normals, hip, chest, 1.0, 1.0),
        uniform_ease=ease,
        jersey_torso=(hip, chest),
        strip_ids=strip,
    )
    legs = shell(
        shorts,
        0.005 + 0.010 * np.clip((hip - v[:, 2]) / 0.12, 0, 1),
        uniform_ease=ease,
        shorts_hem=(hip, knee, 1.0, 1.0),
    )
    shoe = shell(d["reg_shoes"], 0.010)
    return float(d["height"]), shoe, torso, legs


def seat_shoes(surfaces, height, sol, rest, joints, *, cuts=None, fps=30):
    """Apply the same per-frame sole seating as rig_pose._seat_soles."""
    ref, shoe, _, _ = surfaces
    scale = height / ref
    points = shoe.pose(sol, rest, scale)
    result = {}
    for side, sign in (("l", 1), ("r", -1)):
        foot = "foot_" + side
        use = (shoe.vertices[:, 0] * sign > 0) & (shoe.vertices[:, 2] * scale < rest[foot][1][2])
        sole = points[:, use]
        target = np.minimum(joints[:, J[side + "_toe"], 2], joints[:, J[side + "_heel"], 2])
        dz = (
            np.maximum(0.0, target - SOLE_CLEARANCE_FRAC * ANKLE_H_FRAC * height)
            + 0.001
            - sole[:, :, 2].min(1)
        )
        offset = np.zeros((len(joints), 3))
        offset[:, 2] = dz
        result[side] = sole + offset[:, None]
        rot, hip, knee = sol["thigh_" + side]
        sol["thigh_" + side] = rp._swing(knee - hip, knee + offset - hip) @ rot, hip, knee + offset
        for part in ("calf_", "foot_", "ball_"):
            rot, head, tail = sol[part + side]
            sol[part + side] = rot, head + offset, tail + offset
    for side, lift in rp._lift_steps(sol, joints, J, height, cuts, fps).items():
        result[side][:, :, 2] += lift[:, None]
    return result


def uniform_hits(surfaces, height, sol, rest, hands, faces):
    """Count overlapping hand and uniform polygon pairs after a bounds test."""
    from mathutils.bvhtree import BVHTree

    ref, _, jersey, shorts = surfaces
    results = {}
    trees = {}
    for key, garment in (("hand_jersey", jersey), ("hand_shorts", shorts)):
        cloth = garment.pose(sol, rest, height / ref)
        low, high = cloth.min(1), cloth.max(1)
        hits = np.zeros((len(cloth), 2))
        clip = {}
        for col, side in enumerate("lr"):
            skin = hands[side][1]
            candidates = (skin.max(1) >= low).all(1) & (skin.min(1) <= high).all(1)
            for t in np.flatnonzero(candidates):
                if t not in clip:
                    clip[t] = BVHTree.FromPolygons(cloth[t].tolist(), garment.faces)
                if (side, t) not in trees:
                    trees[side, t] = BVHTree.FromPolygons(skin[t].tolist(), faces[side])
                hits[t, col] = len(trees[side, t].overlap(clip[t]))
        results[key] = hits
    return results
