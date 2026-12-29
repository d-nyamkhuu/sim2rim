"""MakeHuman facial identity, fitted eyelid motion and gaze on the existing player rig."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim2rim.assets import humans

_IDENTITY_FEATURES = ("chin/chin-width", "chin/chin-prominent", "nose/nose-scale-depth",
                      "nose/nose-nostrils-width", "mouth/mouth-scale-horiz", "mouth/mouth-upperlip-height")


@lru_cache(maxsize=1)
def _body_ids():
    return humans.body_submesh()[0]


@lru_cache(maxsize=96)
def _target(path):
    if (target := humans.read_target(path)) is None:
        return None
    result = np.zeros_like(humans.load_base()["verts"], dtype=np.float32)
    result[target[0]] = humans.to_blender_axes(target[1])
    return result


def identity(vertices, rng, scale):
    if not Path(humans.MH_DATA, "3dobjs", "base.obj").is_file() or len(vertices) != len(ids := _body_ids()):
        return
    for feature in _IDENTITY_FEATURES:
        weight = rng.uniform(-0.60, 0.60)
        if (delta := _target(f"{feature}-{'incr' if weight > 0 else 'decr'}")) is not None:
            vertices += delta[ids] * (abs(weight) * scale)


def scalp_field(vertices, head, lm):
    eye, ears = vertices[lm["l_eye"] + lm["r_eye"]].mean(0), vertices[lm["l_ear"] + lm["r_ear"]].mean(0)
    crown = vertices[lm["head_top"], 2].mean() - eye[2]
    front = (ears[1] - vertices[:, 1]) / max(ears[1] - eye[1], 0.01)
    height = np.interp(front, [-1.0, -0.48, -0.12, 0.13, 0.37, 0.62, 0.88, 1.1],
                       [-0.55, -0.25, 0.21, 0.24, 0.04, 0.34, 0.52, 0.56])
    return np.where(head, vertices[:, 2] - eye[2] - crown * height, -1).astype(np.float32)


@lru_cache(maxsize=4)
def _lash_ids(style):
    path = Path(humans.MH_ASSETS, "eyelashes", style, f"{style}.mhclo")
    if path.is_file():
        rows = [r.strip() for r in path.read_text().partition("\nverts 0\n")[2].splitlines() if r.strip()]
        if rows and all(r.isdigit() for r in rows):
            return np.array([int(r) for r in rows])


def _shape(ob, name, offset):
    if ob.data.shape_keys is None:
        ob.shape_key_add(name="Basis")
    rest = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", rest)
    key = ob.shape_key_add(name=name, from_mix=False)
    rest.reshape(-1, 3)[:len(offset)] += offset
    key.data.foreach_set("co", rest)
    return key


def _expression(race, names, scale):
    delta = np.zeros_like(humans.load_base()["verts"], dtype=np.float32)
    for family, weight in race.items():
        for name in names:
            if (target := _target(f"expression/units/{family}/{name}")) is not None:
                delta += weight * scale * target
    return delta


def expressions(body, lashes, style, scale, race, fps, pelvis, cuts, rng, source_count, animate=None):
    frames = len(pelvis)
    if frames < 2 or not Path(humans.MH_DATA, "3dobjs", "base.obj").is_file() or len(ids := _body_ids()) != source_count:
        return
    times, start, weights = np.arange(frames) / fps, rng.uniform(0.30, 3.4), np.zeros(frames)
    while start < times[-1]:
        weights = np.maximum(weights, np.interp(times - start, [0, 0.075, 0.105, 0.23], [0, 1, 1, 0], left=0, right=0))
        start += rng.uniform(2.5, 5.8)
    effort = np.clip(np.linalg.norm(np.diff(pelvis[:, :2], axis=0, prepend=pelvis[:1, :2]), axis=1) * fps / 5, 0, 1)
    phase, decay = rng.uniform(0, 2 * np.pi), 1 - np.exp(-2 / fps)
    for i in range(1, frames):
        effort[i] = effort[i - 1] if cuts[i] else effort[i - 1] + decay * (effort[i] - effort[i - 1])
    breath = (0.025 + 0.15 * effort) * (0.5 + 0.5 * np.sin(phase + np.cumsum((0.28 + 0.32 * effort) * (2 * np.pi / fps))))
    body_curves = {}
    if (mouth := _expression(race, ("mouth-open",), scale)).any():
        body_curves[(_shape(body, "Breathing", mouth[ids]).path_from_id("value"), 0)] = breath
    if weights.any() and (delta := _expression(race, ("eye-left-closure", "eye-right-closure"), scale)).any():
        body_curves[(_shape(body, "Blink", delta[ids]).path_from_id("value"), 0)] = weights
        if lashes is not None and (binding := _lash_ids(style)) is not None and len(binding) == len(lashes.data.vertices):
            lash_key = _shape(lashes, "Blink", delta[binding])
            animate(lashes.data.shape_keys, extra={(lash_key.path_from_id("value"), 0): weights})
    if body_curves:
        animate(body.data.shape_keys, extra=body_curves)


def gaze_angles(joints, J, ball, fps, cuts):
    origin = 0.5 * (joints[:, J["l_eye"]] + joints[:, J["r_eye"]])
    side = joints[:, J["l_ear"]] - joints[:, J["r_ear"]]
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-8)
    up = np.cross(joints[:, J["nose"]] - 0.5 * (joints[:, J["l_ear"]] + joints[:, J["r_ear"]]), side)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-8)
    to_ball = ball - origin
    depth, lateral = np.maximum(np.sum(to_ball * np.cross(side, up), axis=1), 0.35), np.sum(to_ball * side, axis=1)
    angles = np.stack((np.clip(np.arctan2(lateral, depth), -0.24, 0.24),
                       np.clip(np.arctan2(np.sum(to_ball * up, axis=1), np.hypot(depth, lateral)), -0.16, 0.14)), axis=1)
    blend = 1 - np.exp(-18 / fps)
    for i in range(1, len(angles)):
        if not cuts[i]:
            angles[i] = angles[i - 1] + blend * (angles[i] - angles[i - 1])
    return angles


def gaze(eyes, joints, J, ball, fps, cuts, animate):
    angles = gaze_angles(joints, J, ball, fps, cuts)
    if hasattr(eyes.data.vertices, "foreach_get"):
        buf = np.empty(len(eyes.data.vertices) * 3, np.float32)
        eyes.data.vertices.foreach_get("co", buf)
        rest = buf.reshape(-1, 3).astype(np.float64)
    else:
        rest = np.array([v.co[:] for v in eyes.data.vertices])
    local = rest.copy()
    for mask in (rest[:, 0] < 0, rest[:, 0] >= 0):
        local[mask] -= 0.5 * (rest[mask].max(0) + rest[mask].min(0))
    curves = {}
    for i, (name, axis) in enumerate((("Look sideways", [0, 0, 1]), ("Look up", [-1, 0, 0]))):
        key = _shape(eyes, name, 0.25 * np.cross(axis, local))
        key.slider_min = -1
        curves[(key.path_from_id("value"), 0)] = angles[:, i] / 0.25
    animate(eyes.data.shape_keys, extra=curves)
