"""Pose finger joints and evaluate the skinned hand relative to the wrist.

Finger curves use Blender's (data path, channel) keys. Skin transforms
hold a rotation delta, displaced origin and rest head for each bone."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from sim2rim.core.geom import normalized

FINGERS = ("thumb_", "index_", "middle_", "ring_", "pinky_")


def pose_fingers(arm, side, palm, across, radius, contact, open_hand, curves, surface):
    """Add grip and relaxation to the rig's existing curved phalanges."""
    name, bones = "hand_" + side, arm.data.bones
    # Let the ulnar fingers close more than the index while running.
    # At release the index and middle extend through the wrist snap.
    rest = {"thumb": .025, "index": .035, "middle": .068, "ring": .108, "pinky": .14}
    for finger, splay in (("thumb", 0.0), ("index", 0.04), ("middle", 0.0), ("ring", -0.025), ("pinky", -0.055)):
        p_delta, origin, p_rest = surface[name]
        for joint in range(1, 4):
            b = bones[f"{finger}_{joint:02d}_{side}"]
            basis, rest_h = np.asarray(b.matrix_local)[:3, :3], np.asarray(b.head_local)
            # The tangent turns by arc length / radius. At the knuckle
            # the first phalanx follows the tangent at its midpoint.
            wrap = float(b.length) / (radius + 0.012) * (0.5 if joint == 1 else 1.)
            if finger == "thumb":
                # The rig already abducts the thumb and curls it towards
                # the palm. Open the web but leave the distal pad opposed.
                wrap *= (-.98, -.69, -.23)[joint-1]
            relaxed = rest[finger] * (.62, 1., .54)[joint-1]
            extension = -.09 if finger in ("index", "middle") else -.035
            angle = relaxed + (wrap - relaxed)*contact
            angle += (extension-angle)*open_hand
            hinge = normalized(np.cross(basis[:, 1], palm))
            rotvec = angle[:, None] * (basis.T @ hinge)
            if joint == 1 and splay:
                rotvec += (splay * contact)[:, None] * (basis.T @ normalized(np.cross(basis[:, 1], across)))
            r = Rotation.from_rotvec(rotvec)
            origin = origin + p_delta @ (rest_h - p_rest)
            p_delta, p_rest = p_delta @ basis @ r.as_matrix() @ basis.T, rest_h
            surface[b.name] = (p_delta, origin, p_rest)
            arm.pose.bones[b.name].rotation_mode = "QUATERNION"
            q = r.as_quat(scalar_first=True)
            for i in range(4):
                curves[(f'pose.bones["{b.name}"].rotation_quaternion', i)] = q[:, i]


def smooth_finger_curves(curves, segment, fps):
    """Remove 1-2 frame spikes from finger rotation tracks (median), then soften (zero-phase Gaussian), per camera
    segment. Each frame's curl was solved on its own, so the contact fit could flick a finger 30-50 deg for a frame."""
    bones = sorted({k[0].split('"')[1] for k in curves if k[0].endswith("rotation_quaternion") and k[0].split('"')[1].startswith(FINGERS)})
    width = max(3, int(round(0.15 * fps)) | 1)
    for b in bones:
        key = f'pose.bones["{b}"].rotation_quaternion'
        if not all((key, i) in curves for i in range(4)):
            continue
        q = np.stack([np.asarray(curves[(key, i)], float) for i in range(4)], 1)
        for t in range(1, len(q)):
            if q[t] @ q[t - 1] < 0:
                q[t] = -q[t]
        for seg in np.unique(segment):
            m = np.flatnonzero(segment == seg)
            if len(m) >= width:
                q[m] = gaussian_filter1d(median_filter(q[m], size=(width, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        for i in range(4):
            curves[(key, i)] = q[:, i]


def hand_transforms(R, rest, side, bones, curves, idx):
    """Posed hand + finger bone transforms relative to the wrist on frames idx, from the final hand rotation and the
    final (smoothed) finger curves: exactly what the armature shows."""
    name = "hand_" + side
    Rr, hr, _ = rest[name]
    base = R[idx] @ Rr.T
    out = {name: (base, np.zeros((len(idx), 3)), hr)}
    for finger in FINGERS:
        p_delta, origin, p_rest = base, np.zeros((len(idx), 3)), hr
        for joint in (1, 2, 3):
            bn = f"{finger}{joint:02d}_{side}"
            if bn not in bones:
                break
            b = bones[bn]
            basis, rest_h = np.asarray(b.matrix_local)[:3, :3], np.asarray(b.head_local)
            key = f'pose.bones["{bn}"].rotation_quaternion'
            if all((key, i) in curves for i in range(4)):
                q = np.stack([np.asarray(curves[(key, i)], float)[idx] for i in range(4)], 1)
                Rq = Rotation.from_quat(q, scalar_first=True).as_matrix()
            else:
                Rq = np.broadcast_to(np.eye(3), (len(idx), 3, 3))
            head = origin + p_delta @ (rest_h - p_rest)
            p_delta, origin, p_rest = p_delta @ basis @ Rq @ basis.T, head, rest_h
            out[bn] = (p_delta, head, rest_h)
    return out


def _prep_hand_skin(hand_mesh, bone_names):
    """Precompute compact per-bone vertex slices and normalized weights for fast hand skinning."""
    verts, names, bone_ids, vertex_ids, weights = hand_mesh
    name_to_idx = {n: i for i, n in enumerate(names)}
    known = [name_to_idx[n] for n in bone_names if n in name_to_idx]
    if not known:
        return 0, []
    sel = np.isin(bone_ids, known)
    total = np.bincount(vertex_ids[sel], weights=weights[sel], minlength=len(verts))
    use = total > 0.5
    n_used = int(use.sum())
    if n_used == 0:
        return 0, []
    idx = np.cumsum(use) - 1
    slices = []
    for n in bone_names:
        bi = name_to_idx.get(n)
        if bi is None:
            continue
        m = (bone_ids == bi) & use[vertex_ids]
        if not m.any():
            continue
        ids = vertex_ids[m]
        v_sub = np.ascontiguousarray(verts[ids])
        w_sub = np.ascontiguousarray(weights[m] / total[ids])
        cols = np.ascontiguousarray(idx[ids], np.intp)
        unique = len(np.unique(cols)) == len(cols)
        slices.append((n, v_sub, w_sub, cols, unique))
    return n_used, slices


def skin_hand(hand_mesh, transforms, _table=None):
    n_used, slices = _prep_hand_skin(hand_mesh, list(transforms.keys())) if _table is None else _table
    T = len(next(iter(transforms.values()))[0])
    skin = np.zeros((T, n_used, 3))
    for n, v_sub, w_sub, cols, unique in slices:
        if n not in transforms:
            continue
        delta, head, rh = transforms[n]
        contrib = ((delta @ (v_sub - rh).T).transpose(0, 2, 1) + head[:, None]) * w_sub[None, :, None]
        if unique:
            skin[:, cols] += contrib
        else:
            np.add.at(skin, (slice(None), cols), contrib)
    return skin


def closest_skin(offset, origin):
    points = offset + origin[:, None]
    square = np.einsum("tvi,tvi->tv", points, points)
    nearest = points[np.arange(len(points)), square.argmin(1)]
    return normalized(nearest), np.linalg.norm(nearest, axis=1)
