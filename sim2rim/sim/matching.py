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
from .constraints import wrist_direction
from .diagnostics import planted_speed

DUNKS = ("dunk", "dunk_onehand")
LAYUPS = ("layup", "finger_roll", "reverse_layup", "euro_step")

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
        raise FileNotFoundError(f"No v3 catalog at {path}. Build it in a checkout with python -m tools.motion_catalog")
    raw = path.read_bytes()
    data = json.loads(raw)
    if (data.get("version"), data.get("source"), data.get("fps"), data.get("units")) != (3, "synthetic", 120, "m"):
        raise ValueError("Expected a synthetic motion v3 catalog in metres at 120 Hz")
    if not data["clips"] or not 0 < data["height_m"] < np.inf:
        raise ValueError("Expected clips and positive performer height")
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
                or clip.feet.dtype.kind != "b"
                or clip.hands.dtype.kind != "b"
                or n < 2
                or any(type(t) is not int or not 0 <= t < n for t in clip.events.values())
                or ("takeoff" in clip.events and "landing" not in clip.events)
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
    contacts: np.ndarray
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
        contact = np.mean(clip.hands[source] != self.contacts[ticks], axis=(-2, -1))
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


def _jump(track, start, release, end):
    """Ignore short airborne strides before the actual jump."""
    air = np.flatnonzero(track.air[start : end + 1]) + start
    runs = np.split(air, np.flatnonzero(np.diff(air) > 1) + 1)
    if release is not None:
        return next((r for r in runs if release in r), np.empty(0, int))
    return max(runs, key=len)


def _finish(track, candidates, start, release, end, left_handed):
    """Construct strictly increasing source and destination knots per candidate."""
    best = None
    air = _jump(track, start, release, end)
    hand = int(not left_handed)
    if release is not None:
        d = _hand_distance(track.joints[release], track.ball[release])
        if track.contacts[release].sum() == 1:
            hand = int(track.contacts[release].argmax())
        elif abs(d[0] - d[1]) > 0.06:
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
                landing = int(air[-1]) + 1
                # Both feet can briefly leave the floor during a running
                # contest. Keep the native reach if fitting a catalog leap
                # into that stride would more than double its playback rate.
                if clip.action == "contest" and ev["landing"] - ev["takeoff"] > 2 * (landing - takeoff):
                    continue
                knots["landing"] = landing, ev["landing"]
        if release is not None:
            knots["release"] = release, ev["release"]
            if "guide_off" in ev:
                support = np.flatnonzero(track.contacts[start:release, 1 - hand])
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
    # The release frame reports free flight while preserving the final touch.
    support = track.contacts[ticks].any(axis=1)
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
        axis = wrist_direction(unit(result[:, wr] - result[:, el]), unit(posed[:, hand] - posed[:, wr]))
        result[:, hand] = result[:, wr] + axis*length(wr, hand)[:, None]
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


def _sequence(track, actions, labels, start, release, end, left_handed, fadeaway, catch_ticks):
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
    air = _jump(track, start, release, end)
    if release and len(air) and air[0] > start:
        begin = min(start, max(transition, _last_plant(track.feet, int(air[0]) - 1)))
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
                align = next((k for k in catch_ticks if transition <= k <= start), transition) if release else start
                times = np.clip(pivot + t - align, 0, len(clip.root) - 1)
                moves.append((float(track.cost(clip, t, times)), clip, times))
        if moves:
            move = min(moves, key=lambda v: v[0])
            key = "catch" if release else "plant"
            blend("transition", t, move, _smooth((t - transition) / 15), {key: (align, move[1].events[key])})
    score, clip, times, knots = finish
    t = np.arange(begin, end + 1)
    blend("finish" if release else "contest", t, (score, clip, times), _smooth((t - begin) / 12), knots)
    recovery = min(42, max(1, end - release)) if release is not None else 22
    envelope = _smooth((ticks - first) / 16) * _smooth((end - ticks) / recovery)
    # Preserve exact endpoints, including frames at cuts and interruptions.
    result = base.copy()
    posed = base + envelope[:, None, None] * (poses - base)
    # The simulation authored exact left/right contacts, including the free
    # ball's launch tick. Hold the upper chain through those anchors and ease
    # back into the catalog's follow-through, retaining its swing-leg motion.
    contacts = track.contacts[ticks].any(axis=1)
    # The exchange starts with the native reach, before contact is recorded.
    # Preserve that trajectory and its hand-to-ball proximity labels while
    # allowing the catalog to steer the legs through the catch.
    for catch in catch_ticks:
        if first <= catch <= end:
            contacts |= (ticks >= catch - 18) & (ticks <= catch + 16)
    if contacts.any():
        nearest = np.flatnonzero(contacts)
        distance = abs(ticks[:, None] - ticks[nearest]).min(axis=1)
        upper = slice(0, J["l_hip"])
        posed[:, upper] = base[:, upper] + _smooth(distance / 24)[:, None, None] * (posed[:, upper] - base[:, upper])
    result[1:-1] = _retarget(base[1:-1], posed[1:-1], track.feet[ticks[1:-1]])
    result[contacts, :J["l_hip"]] = base[contacts, :J["l_hip"]]
    return ticks, result, chosen


def _motion_labels(frames, p):
    """Extend sparse launch and contest labels into recovery for matching only."""
    labels = [f["action"][p] for f in frames]
    for i, name in enumerate(labels.copy()):
        if name not in (*FINISHES, "contest"):
            continue
        if i and labels[i - 1] != name and name in FINISHES:
            # Bridge reports a catch on its event tick only. Extend it across
            # a continuous two-handed gather, stopping at dribble or cut.
            for j in range(i - 1, max(-1, i - 43), -1):
                if frames[j + 1]["cut"] or not frames[j]["hand_contact"][p].any():
                    break
                if labels[j] == "catch":
                    labels[j:i] = ["catch"] * (i - j)
                    break
                if labels[j] not in ("hold", "dribble"):
                    break
        if name == "contest" and (i == 0 or labels[i - 1] != name):
            # Contest events mark the challenge. Include the preparation.
            for j in range(i - 1, max(-1, i - 34), -1):
                if frames[j + 1]["cut"] or labels[j] not in ("defense", "idle"):
                    break
                labels[j] = name
        if i + 1 < len(frames) and labels[i + 1] == name:
            continue
        landing = None
        for j in range(i + 1, min(len(frames), i + 100)):
            if frames[j]["cut"] or labels[j] not in ("idle", "defense"):
                break
            if landing is None and not frames[j]["airborne"][p]:
                landing = j
            if landing is not None and j - landing > 16:
                break
            labels[j] = name
    return labels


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
        active = np.array([frames[i]["hand_contact"][p] for i, p in held])
        distance = np.linalg.norm(poses[:, HANDS] - ball[[t for t, _ in held], None], axis=-1)
        return float(abs(distance[active] - radius).max(initial=0.))

    before = whole_play_error()
    for p, person in enumerate(people):
        labels = _motion_labels(frames, p)
        catch_ticks = [e["tick"] for e in events if e["type"] == "catch" and e["player"] == p]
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
                    np.stack([f["hand_contact"][p] for f in frames]),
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
            sequence = _sequence(track, actions, segment, a, release, end, person["left_handed"], fade, catch_ticks)
            if sequence is None:
                continue
            ticks, matched, chosen = sequence
            original = track.joints[ticks]
            for i, j in zip(ticks, matched):
                frames[i]["joints"][p] = j
            matched = np.array([frames[i]["joints"][p] for i in ticks], float)
            displacement.extend(np.linalg.norm(matched - original, axis=-1).mean(-1))
            for mode, poses in (("procedural", original), ("matched", matched)):
                distances = np.linalg.norm(poses[:, HANDS] - ball[ticks, None], axis=-1)
                active = track.contacts[ticks]
                gaps[mode].extend(np.max(np.where(active, abs(distances - radius), 0.), axis=-1)[track.held[ticks]])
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
