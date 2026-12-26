"""Event-aligned whole-body matching for fixed-clock shots and their defenders.

The game owns the trajectory, contact schedule and ball. A match supplies a pose
prior in that moving frame. The downstream contact solver can refine it further.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.geom import unit
from ..core.skeleton import JOINTS, J, arm_ik, two_bone_ik
from .diagnostics import planted_speed
from .motion import DUNKS, LAYUPS

GAITS = ("stand", "walk", "jog", "run", "sprint", "backpedal", "shuffle")
FINISHES = (*DUNKS, *LAYUPS, "floater", "hook_shot", "jump_shot", "set_shot", "free_throw")
JUMPERS = ("jump_shot", "classic", "quick_one_motion", "high_two_motion", "set_push")
WRISTS = [J["l_wrist"], J["r_wrist"]]
HANDS = [J["l_hand"], J["r_hand"]]


@dataclass
class Clip:
    file: str
    action: str
    mirrored: bool
    events: dict
    joints: np.ndarray
    feet: np.ndarray
    hands: np.ndarray
    ball: np.ndarray | None

    @property
    def root(self):
        return self.joints[:, J["pelvis"]]

    @property
    def release_hand(self):
        if "release" in self.events:
            which = np.flatnonzero(self.hands[self.events["release"]])
            if len(which) == 1:
                return int(which[0])
        return None


def _manifest(path):
    path = Path(path)
    path = path / "manifest.json" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(f"No v3 catalog at {path}. Build it with python -m tools.motion_catalog")
    raw = path.read_bytes()
    data = json.loads(raw)
    if (data.get("version"), data.get("source"), data.get("fps"), data.get("units")) != (3, "synthetic", 120, "m"):
        raise ValueError("Expected a synthetic motion v3 catalog in metres at 120 Hz")
    for entry in data["clips"]:
        name = entry["file"]
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError(f"Invalid clip filename {name}")
    return path.parent, raw, data


def catalog_digest(catalog_path):
    """Include clip bytes so substituting an animation invalidates cached results."""
    root, raw, data = _manifest(catalog_path)
    digest = hashlib.sha256(raw)
    for entry in data["clips"]:
        digest.update(hashlib.sha256((root / entry["file"]).read_bytes()).digest())
    return digest.hexdigest()


@lru_cache(maxsize=2)
def _index(path, digest):
    root, _, data = _manifest(path)
    actions = {}
    for entry in data["clips"]:
        name, n = entry["file"], entry["frames"]
        with np.load(root / name, allow_pickle=False) as z:
            clip = Clip(
                name,
                str(z["action"]),
                bool(z["mirrored"]),
                entry["events"],
                z["joints"],
                z["foot_contact"],
                z["hand_contact"],
                z.get("ball_pos"),
            )
            if (
                str(z["source"]) != "synthetic"
                or float(z["fps"]) != 120
                or z["joint_names"].tolist() != JOINTS
                or clip.action != entry["action"]
                or clip.mirrored != entry["mirrored"]
                or clip.joints.shape != (n, len(JOINTS), 3)
                or not np.isfinite(clip.joints).all()
                or clip.feet.shape != (n, 2)
                or clip.hands.shape != (n, 2)
                or any(not 0 <= t < n for t in clip.events.values())
                or (clip.ball is not None and (clip.ball.shape != (n, 3) or not np.isfinite(clip.ball).all()))
                or (clip.hands.any() and clip.ball is None)
            ):
                raise ValueError(f"Inconsistent v3 motion data in {name}")
        actions.setdefault(clip.action, []).append(clip)
    return actions, data["height_m"]


def _rotate(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = np.moveaxis(v, -1, 0)
    return np.stack((c * x - s * y, s * x + c * y, z), axis=-1)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _sample(x, times):
    i = times.astype(int)
    a = (times - i).reshape((len(i),) + (1,) * (x.ndim - 1))
    return x[i] + a * (x[np.minimum(i + 1, len(x) - 1)] - x[i])


def _hand_distance(joints, ball):
    wrist, hand = joints[..., WRISTS, :], joints[..., HANDS, :]
    pads = np.stack((wrist, hand, (wrist + hand) / 2), axis=-2)
    return np.linalg.norm(pads - ball[..., None, None, :], axis=-1).min(-1)


@dataclass
class Track:
    joints: np.ndarray
    yaw: np.ndarray
    feet: np.ndarray
    air: np.ndarray
    held: np.ndarray
    ball: np.ndarray
    scale: float
    radius: float

    def cost(self, clip, ticks, times):
        """Score one or many candidate time maps against local travel and contacts."""
        source = np.rint(times).astype(int)
        root = self.joints[ticks, 0]
        delta = _rotate(np.diff(root, axis=0), -self.yaw[ticks[:-1]])
        path = np.cumsum(delta[:, :2], axis=0)
        travel = clip.root[source[..., 1:], :2] - clip.root[source[..., :1], :2]
        error = np.linalg.norm(path - self.scale * travel, axis=-1).mean(-1)
        plants = np.mean(clip.feet[source] != self.feet[ticks], axis=(-2, -1))
        hands = _hand_distance(self.joints[ticks], self.ball[ticks]) < self.radius + 0.035
        contact = np.mean(clip.hands[source] != (hands & self.held[ticks, None]), axis=(-2, -1))
        return error + 0.65 * plants + 0.5 * contact


def _approach(track, actions, ticks):
    """Search gait, reflection, playback rate and initial stride phase jointly."""
    best = None
    for name in GAITS:
        for clip in actions.get(name, ()):
            maps = []
            for speed in (0.8, 1.0, 1.2, 1.4):
                t = (ticks - ticks[0]) * speed
                starts = np.arange(0, len(clip.root) - np.ceil(t[-1]), 3)
                maps.extend(starts[:, None] + t)
            if not maps:
                continue
            scores = track.cost(clip, ticks, np.asarray(maps))
            i = scores.argmin()
            if best is None or scores[i] < best[0]:
                best = float(scores[i]), clip, maps[i]
    return best


def _last_plant(feet, takeoff):
    """Onset of the stance immediately preceding the airborne interval."""
    first = takeoff
    while first > 0 and (feet[first - 1] & feet[takeoff]).any():
        first -= 1
    return first


def _finish(track, candidates, start, release, end, left_handed):
    """Construct strictly increasing source and destination knots per candidate."""
    best = None
    air = np.flatnonzero(track.air[start : end + 1]) + start
    hand = int(not left_handed)
    if release is not None:
        d = _hand_distance(track.joints[release - 1], track.ball[release - 1])
        if abs(d[0] - d[1]) > 0.06:
            hand = int(d.argmin())  # e.g. a reverse finish across the body
    for clip in candidates:
        ev = clip.events
        if release is not None and ("release" not in ev or clip.release_hand not in (None, hand)):
            continue
        knots = {}
        if len(air) and air[0] > start and "takeoff" in ev:
            takeoff = int(air[0]) - 1
            knots["takeoff"] = takeoff, ev["takeoff"]
            plant = _last_plant(track.feet, takeoff)
            src = _last_plant(clip.feet, ev["takeoff"])
            if src > 0 and start < plant < takeoff:
                knots["plant"] = plant, src
            if air[-1] < end:
                knots["landing"] = int(air[-1]) + 1, ev["landing"]
        if release is not None:
            knots["release"] = release, ev["release"]
            if "guide_off" in ev:
                d = _hand_distance(track.joints[start:release], track.ball[start:release])[:, 1 - hand]
                support = np.flatnonzero((d < track.radius + 0.025) & track.held[start:release])
                if len(support):
                    guide = start + int(support[-1])
                    if guide > start and all((guide - t) * (ev["guide_off"] - s) > 0 for t, s in knots.values()):
                        knots["guide_off"] = guide, ev["guide_off"]
        if not knots:
            continue
        first, last = min(knots.values()), max(knots.values())
        # Trim the clip's run-up to an existing plant, even when it predates the gather.
        src_start = max(0, first[1] - (first[0] - start))
        if "takeoff" in knots and "plant" not in knots:
            src_start = _last_plant(clip.feet, ev["takeoff"])
            if src_start == ev["takeoff"]:
                src_start = 0
        initial = "start"
        if "takeoff" in knots and plant == start and src == src_start:
            initial = "plant"
        knots[initial] = start, src_start
        if end > last[0]:
            knots["end"] = end, min(len(clip.root) - 1, last[1] + end - last[0])
        x, y = map(np.asarray, zip(*sorted(knots.values())))
        if (np.diff(x) <= 0).any() or (np.diff(y) <= 0).any():
            continue
        ticks = np.arange(start, end + 1)
        times = np.interp(ticks, x, y)
        cost = float(track.cost(clip, ticks, times) + 0.12 * np.mean(abs(np.diff(y) / np.diff(x) - 1)))
        if best is None or cost < best[0]:
            best = cost, clip, times, knots
    return best


def _warp(track, clip, ticks, times):
    """Transport the local skeleton along the exact game pelvis and heading."""
    source = _sample(clip.joints, times)
    posed = track.joints[ticks, :1] + track.scale * _rotate(source - source[:, :1], track.yaw[ticks, None])
    if clip.ball is None:
        return posed
    # Transfer grip normals to the actual ball. Extend the correction briefly on
    # either side so a hand never jumps at the boundary of a contact interval.
    ball = _sample(clip.ball, times)
    # The release event's frame already reports free flight. Align the last
    # authored contact there, then let the hand peel away without moving the ball.
    support = track.held[ticks] | (times == clip.events.get("release", -1))
    for side, (wrist, hand) in enumerate(zip(WRISTS, HANDS)):
        contacts = np.flatnonzero(clip.hands[np.rint(times).astype(int), side] & support)
        if not len(contacts):
            continue
        normals = _rotate(unit(source[:, hand] - ball), track.yaw[ticks])
        correction = track.ball[ticks] + normals * track.radius - posed[:, hand]
        # An end-on hand touches only at the tip. Swing the wrist around
        # the contact toward the ball tangent, keeping some inward tilt.
        # At near-radial release poses the tangent becomes ill-conditioned.
        axis = posed[:, hand] - posed[:, wrist]
        inward = -np.sum(unit(axis) * normals, axis=-1, keepdims=True)
        tangent = unit(unit(axis) + inward * normals)
        tilt = np.minimum(inward, 0.30)
        target = np.sqrt(np.maximum(0.0, 1 - tilt**2)) * tangent - tilt * normals
        turn = _smooth((0.985 - inward) / 0.075)
        wrist_offset = axis - unit((1 - turn) * unit(axis) + turn * target) * np.linalg.norm(axis, axis=-1, keepdims=True)
        nearest = contacts[abs(np.arange(len(ticks))[:, None] - contacts).argmin(1)]
        # The guide hand separates sooner than the shooting hand.
        recovery = 12 if clip.release_hand is not None and side != clip.release_hand else 16
        fade = _smooth(1 - abs(nearest - np.arange(len(ticks))) / recovery)
        posed[:, [wrist, hand]] += (correction[nearest] * fade[:, None])[:, None]
        posed[:, wrist] += wrist_offset[nearest] * fade[:, None]
        elbow = J[f"{'lr'[side]}_elbow"]
        posed[:, elbow] += 0.55 * correction[nearest] * fade[:, None]
        if "release" in clip.events:
            # Let the original elbow plane guide the arm near full reach.
            phase = times - clip.events["release"]
            guide = _smooth((phase + 26) / 16) * _smooth((18 - phase) / 18)
            posed[:, elbow] += (track.joints[ticks, elbow] - posed[:, elbow]) * (0.25 * guide[:, None])
            # Restore a relaxed elbow bend in the follow-through instead of
            # forcing the clavicle up to sustain a full-extension reach.
            shoulder = J[f"{'lr'[side]}_shoulder"]
            actor = track.joints[ticks]
            lengths = np.linalg.norm(actor[:, elbow] - actor[:, shoulder], axis=-1)
            lengths += np.linalg.norm(actor[:, wrist] - actor[:, elbow], axis=-1)
            arm = posed[:, wrist] - posed[:, shoulder]
            extra = np.maximum(0, np.linalg.norm(arm, axis=-1) - 0.88 * lengths)
            ease = 1 - np.clip(1 - (np.arange(len(ticks)) - contacts[-1]) / 8, 0, 1) ** 2
            posed[:, [wrist, hand]] -= (unit(arm) * (extra * ease)[:, None])[:, None]
    return posed


def _retarget(base, posed, feet):
    """Preserve the actor's measured bone lengths and protect stance anchors."""
    result = base.copy()

    def length(a, b):
        return np.linalg.norm(base[:, b] - base[:, a], axis=-1)

    def bone(a, b):
        result[:, b] = result[:, a] + unit(posed[:, b] - posed[:, a]) * length(a, b)[:, None]

    for a, b in (("pelvis", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head")):
        bone(J[a], J[b])
    for part in ("head_top", "nose", "l_eye", "r_eye", "l_ear", "r_ear"):
        bone(J["head"], J[part])

    for k, side in enumerate("lr"):
        sh, el, wr, hand, hip, knee, ankle, heel, toe = (
            J[f"{side}_{part}"] for part in ("shoulder", "elbow", "wrist", "hand", "hip", "knee", "ankle", "heel", "toe")
        )
        # Retain the actor's clavicle drop and breadth in the new chest frame.
        up = unit(result[:, J["neck"]] - result[:, J["chest"]])
        shoulder = posed[:, sh] - posed[:, J["neck"]]
        across = unit(shoulder - np.sum(shoulder * up, axis=-1, keepdims=True) * up)
        old = base[:, sh] - base[:, J["neck"]]
        old_up = unit(base[:, J["neck"]] - base[:, J["chest"]])
        vertical = np.sum(old * old_up, axis=-1, keepdims=True)
        width = np.linalg.norm(old - vertical * old_up, axis=-1, keepdims=True)
        result[:, sh] = result[:, J["neck"]] + vertical * up + width * across
        upper, lower = length(sh, el), length(el, wr)
        thigh, shank = length(hip, knee), length(knee, ankle)
        # Fade the swing leg into the exact recorded stance pose before the
        # next plant. Hip axis stays aligned to the player's planted base.
        free = np.full(len(base), 3.0)
        for i in np.flatnonzero(feet[:, k]):
            free = np.minimum(free, abs(np.arange(len(base)) - i) / 12)
        # Full stride transfer on long airborne swings. Short steps stay
        # closer to the directed gait to avoid skating between distant anchors.
        blend = (0.24 * _smooth(free) + 0.76 * _smooth((free - 1) / 1.6))[:, None, None]
        parts = [knee, ankle, heel, toe]
        posed[:, parts] = base[:, parts] + blend * (posed[:, parts] - base[:, parts])
        for i, j in enumerate(result):
            target = posed[i]
            j[el], j[wr] = arm_ik(j[sh], target[wr], upper[i], lower[i], target[el] - j[sh])
            if free[i]:
                j[knee], j[ankle] = two_bone_ik(j[hip], target[ankle], thigh[i], shank[i], target[knee] - j[hip])
        bone(wr, hand)
        for part in (heel, toe):
            bone(ankle, part)
            # Keep the sole above the court when the actor has a lower hip
            # height than the source performer. Preserve ankle-to-tip length.
            result[feet[:, k], part] = base[feet[:, k], part]
            low = (result[:, part, 2] < 0.01) & ~feet[:, k]
            offset = result[low, part] - result[low, ankle]
            dz = 0.01 - result[low, ankle, 2]
            xy = np.sqrt(np.maximum(0, length(ankle, part)[low] ** 2 - dz**2))
            result[low, part, :2] = result[low, ankle, :2] + unit(offset[:, :2]) * xy[:, None]
            result[low, part, 2] = 0.01
    return result


def _sequence(track, actions, labels, start, release, end, left_handed, fadeaway):
    """Blend gait into the authored catch or closeout, then into the finish."""
    name = labels[start]
    names = ("fadeaway",) if fadeaway else JUMPERS if name == "jump_shot" else (name,)
    candidates = [c for action in names for c in actions.get(action, ())]
    transition = start
    while transition > 0 and start - transition < 42 and labels[transition - 1] in ("catch", "running_catch", "closeout"):
        transition -= 1
    # When the cutter plants before the catch, align the first support pose
    # of the finish to that plant. The incoming clip still controls the hands.
    begin = start
    air = np.flatnonzero(track.air[start : end + 1])
    if release and len(air) and air[0]:
        begin = min(start, max(transition, _last_plant(track.feet, start + int(air[0]) - 1)))
    finish = _finish(track, candidates, begin, release, end, left_handed)
    if finish is None:
        return None
    first = transition
    while first > 0 and transition - first < 114 and labels[first - 1] in ("idle", "ready", "defense", "deny"):
        first -= 1
    ticks = np.arange(first, end + 1)
    base = track.joints[ticks]
    poses = base.copy()
    chosen = []

    def blend(role, indices, match, weight, anchors=None):
        score, clip, times = match
        indices = np.asarray(indices)
        destination = indices - first
        target = _warp(track, clip, indices, times)
        poses[destination] += (target - poses[destination]) * weight[:, None, None]
        chosen.append(
            {
                "role": role,
                "file": clip.file,
                "action": clip.action,
                "mirrored": clip.mirrored,
                "score": score,
                "first": int(indices[0]),
                "last": int(indices[-1]),
                "source": [float(times[0]), float(times[-1])],
                "anchors": {k: list(v) for k, v in (anchors or {}).items()},
            }
        )

    if transition - first >= 20:
        # Two overlapping windows let a runner decelerate into a lateral step.
        mid = (first + transition) // 2
        windows = [(first, mid + 10), (mid - 10, transition + 15)] if transition - first >= 75 else [(first, transition + 15)]
        for a, b in windows:
            t = np.arange(a, min(end, b) + 1)
            match = _approach(track, actions, t)
            if match:
                blend("approach", t, match, _smooth((t - a) / 20))
    if transition < start:
        t = np.arange(transition, min(end, start + 12) + 1)
        options = ("catch", "running_catch") if release else ("closeout",)
        moves = []
        for action in options:
            for clip in actions.get(action, ()):
                pivot = clip.events.get("catch", clip.events.get("plant"))
                if pivot is None:
                    continue
                times = np.clip(pivot + t - start, 0, len(clip.root) - 1)
                moves.append((float(track.cost(clip, t, times)), clip, times))
        if moves:
            blend("transition", t, min(moves, key=lambda v: v[0]), _smooth((t - transition) / 15))
    score, clip, times, knots = finish
    t = np.arange(begin, end + 1)
    blend("finish" if release else "contest", t, (score, clip, times), _smooth((t - begin) / 12), knots)
    recovery = min(42, max(1, end - release)) if release is not None else 22
    envelope = _smooth((ticks - first) / 16) * _smooth((end - ticks) / recovery)
    # Preserve exact endpoints, including frames at cuts and interruptions.
    result = base.copy()
    posed = base + envelope[:, None, None] * (poses - base)
    result[1:-1] = _retarget(base[1:-1], posed[1:-1], track.feet[ticks[1:-1]])
    return ticks, result, chosen


def apply_matching(frames, events, people, catalog_path, fps=120, *, radius=0.1194):
    """Replace matched poses in place and return an archive-safe selection report."""
    if fps != 120:
        raise ValueError("Motion matching requires the fixed 120 Hz timeline")
    digest = catalog_digest(catalog_path)
    actions, height = _index(Path(catalog_path).resolve(), digest)
    shots = {(e["player"], e["tick"]): e for e in events if e["type"] == "shot"}
    selections = []
    gaps = {"procedural": [], "matched": []}
    steps = {"procedural": [], "matched": []}
    slides = {"procedural": [], "matched": []}
    displacement = []
    ball = np.array([f["ball_pos"] for f in frames], float)
    held = [(t, f["ball_holder"]) for t, f in enumerate(frames) if f["ball_state"] == "held" and f["ball_holder"] >= 0]

    def whole_play_error():
        if not held:
            return 0.0
        poses = np.array([frames[i]["joints"][p] for i, p in held], float)
        distance = _hand_distance(poses, ball[[t for t, _ in held]]).min(-1)
        return float(abs(distance - radius).max())

    before = whole_play_error()
    for p, person in enumerate(people):
        labels = [f["action"][p] for f in frames]
        track = None
        start = 0
        while start < len(frames):
            end = start
            while end + 1 < len(frames) and labels[end + 1] == labels[start] and not frames[end + 1]["cut"]:
                end += 1
            name, a = labels[start], start
            start = end + 1
            if end - a < 16 or name not in (*FINISHES, "contest"):
                continue
            release = next((i for i in range(a + 1, end + 1) if (p, i) in shots), None)
            if name != "contest" and (release is None or frames[release - 1]["ball_holder"] != p):
                continue  # interrupted windup, missing shot or possession loss
            if track is None:
                track = Track(
                    np.array([f["joints"][p] for f in frames], float),
                    np.array([f["yaw"][p] for f in frames]),
                    np.array([f["foot_contact"][p] for f in frames]),
                    np.array([f["airborne"][p] for f in frames]),
                    np.array([f["ball_holder"] == p and f["ball_state"] == "held" for f in frames]),
                    ball,
                    person["height"] / height,
                    radius,
                )
            # Treat cuts and other actions as hard boundaries for the approach.
            first = a
            while first > 0 and a - first < 156 and not frames[first]["cut"]:
                first -= 1
            segment = labels.copy()
            if first:
                segment[first - 1] = None
            fade = shots.get((p, release), {}).get("attrs", {}).get("fadeaway", False)
            sequence = _sequence(track, actions, segment, a, release, end, person["left_handed"], fade)
            if sequence is None:
                continue
            ticks, matched, chosen = sequence
            original = track.joints[ticks]
            for i, j in zip(ticks, matched):
                frames[i]["joints"][p] = j
            matched = np.array([frames[i]["joints"][p] for i in ticks], float)
            displacement.extend(np.linalg.norm(matched - original, axis=-1).mean(-1))
            for mode, poses in (("procedural", original), ("matched", matched)):
                distances = _hand_distance(poses, ball[ticks]).min(-1)
                gaps[mode].extend(abs(distances[track.held[ticks]] - radius))
                speed = planted_speed(
                    poses[:, None], track.feet[ticks, None], track.air[ticks, None], np.zeros(len(ticks), dtype=bool), fps
                )
                slides[mode].append(np.nan_to_num(speed).max())
                steps[mode].append(np.linalg.norm(np.diff(poses, axis=0), axis=-1).max())
            selections.append({"player": p, "action": name, "start": a, "release": release, "end": end, "clips": chosen})
    comparison = {
        key: {
            "max_joint_step_m": float(max(steps[key], default=0)),
            "max_foot_slide_mps": float(max(slides[key], default=0)),
            "max_hand_error_m": float(max(gaps[key], default=0)),
        }
        for key in steps
    }
    comparison.update(
        actor_ticks=len(displacement),
        held_ticks=len(gaps["matched"]),
        mean_joint_change_m=float(np.mean(displacement)) if displacement else 0.0,
        whole_play={"held_ticks": len(held), "procedural_max_hand_error_m": before, "matched_max_hand_error_m": whole_play_error()},
    )
    return {
        "version": 1,
        "catalog_sha256": digest,
        "clips_indexed": sum(map(len, actions.values())),
        "selections": selections,
        "comparison": comparison,
    }
