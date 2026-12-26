"""Procedural character animation: foot-planted locomotion + keyframed basketball actions.

Body-frame convention for action keyframes: origin at the pelvis, x = facing direction, y = left,
z = up, units = fraction of body height. Right-handed actions; mirrored for left-handers.
"""
from __future__ import annotations

import math
import os
import zlib
from dataclasses import dataclass, replace

import numpy as np

from . import mocap as _mocap
from ..core.geom import G, wrap_angle
from ..core.skeleton import Body, J, PoseParams, ankle_pivot_offset, arm_ik, assemble, rot_z, unit

USE_MOCAP = os.environ.get("SIM2RIM_MOCAP", "1") != "0"
MOCAP_ARMS = MOCAP_TRUNK = MOCAP_LEGS = True
CATCH_ARM_OM, FOOT_YAW_LIMIT = 40.0, math.radians(44.99)
_Z, _SIDES = np.array([0.0, 0.0, 1.0]), (("l", 1), ("r", -1))

_clamp = lambda x, lo, hi: lo if x < lo else (hi if x > hi else x)
_clamp3 = lambda v, lim: np.array([_clamp(float(v[0]), -lim, lim), _clamp(float(v[1]), -lim, lim), _clamp(float(v[2]), -lim, lim)])
_norm2 = lambda v: math.hypot(float(v[0]), float(v[1]))
_norm3 = lambda v: math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
_clamp_foot_yaw = lambda yaw, foot_yaw: yaw + _clamp(wrap_angle(foot_yaw - yaw), -FOOT_YAW_LIMIT, FOOT_YAW_LIMIT)
_num = lambda v: v is not None and not isinstance(v, str)
smooth = lambda x: (x := 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)) * x * (3.0 - 2.0 * x)
lerp = lambda a, b, t: a + (b - a) * t


def _pl_interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for i in range(len(xs) - 1):
        if x <= xs[i + 1]:
            return ys[i] + (ys[i + 1] - ys[i]) * ((x - xs[i]) / (xs[i + 1] - xs[i]))
    return ys[-1]


# ----------------------------------------------------------------------------- action library
HANG_R, HANG_L = (0.03, -0.122, -0.04), (0.03, 0.122, -0.04)
# HIP_BALL: the triple-threat hold, low in front and only a little to the strong side, about an arm's length below the
# shoulders and clear of the thighs, as in Studio33's jab-step clips (ball ~0.15 H ahead of the pelvis, ~0.03 H to the
# side). At the hip proper (0.12 H to the side) the off hand sat behind the ball at the belly and its palm faced the
# ball only with a ~180 deg forearm twist.
CHEST_BALL, HIP_BALL = (0.17, 0.0, 0.17), (0.15, -0.04, -0.02)
SET_BALL, OVERHEAD_BALL = (0.255, -0.085, 0.44), (0.11, 0.0, 0.58)
DUNKS = ("dunk", "dunk_onehand")
LAYUPS = ("layup", "finger_roll", "reverse_layup", "euro_step")
DRIBBLES = ("dribble", "dribble_protect", "behind_back", "hesitation", "spin_move")
_SHOT_ROLL = frozenset(("jump_shot", "set_shot", "free_throw", "floater", "hook_shot", *LAYUPS))
_PALM_ROLL = frozenset(("jump_shot", "finger_roll", "reverse_layup"))
# one-hand grips with the palm behind the ball, not under it: name -> how far below the centre the palm sits
# (euro step finish ~37 deg; one-hand push pass ~17 deg, palm toward the target)
_OVERHAND_FINISH = {"euro_step": 0.60, "pass_onehand": 0.30}
# one-hand finishes whose palm moves from under the ball to behind it, fingers straight up, as the ball rises above
# the shoulders: the wrist stays extended ~30-40 deg off a forearm reaching up (the palm-under grip with the fingers
# forward bent it into its 85 deg limit around the release)
_FINGERS_UP = frozenset(("layup", "floater", "hook_shot"))
# two-hand holds that take the low, fingers-down grip (the triple-threat ball and the moves made from it). Hand pads
# feed catches, steals and releases, so the grip stays out of catches, pickups and finishes.
_LOW_GRIP = frozenset(("triple_threat", "pump_fake", "pass_handoff"))
PUSH_OFF_T = 0.12   # s: stance-leg extension before a scripted one-foot takeoff
TAKEOFF_SWING = 0.6   # at a one-foot takeoff the drive foot is this far through its swing (the takeoff foot late in stance)
_SLIDE_MAX = 4.5   # m/s: above this, sideways travel blends from the slide step into a running step
_CATCHUP = 1.8
FOOT_DRAG_LIMIT = 0.67   # fraction of leg length that triggers a recovery step
_POCKET_IK = frozenset(("jump_shot", "set_shot", "free_throw"))
_CATCH_IK = frozenset(("catch", "running_catch", "rebound"))
_RECEIVING = _CATCH_IK | {"pickup"}


@dataclass
class ActionDef:
    name: str
    duration: float
    keys: list
    jump: tuple | None = None
    release: float | None = None
    catch: float | None = None
    holds_ball: tuple = (0.0, 0.0)
    stance: str = "normal"
    loop: bool = False


A: dict[str, ActionDef] = {}
_def = lambda name, duration, keys, **kw: A.__setitem__(name, ActionDef(name, duration, keys, **kw))
_b = lambda ball, rw="ball", lw="ball", **kw: {"ball": ball, "rw": rw, "lw": lw, **kw}
_sig = lambda name, dur, pose, t0=0.2, t1=0.9: _def(name, dur, [(0, {}), (t0, pose), (t1, pose), (1, {})])

for _n, _pose, _kw in [
    ("idle", {}, {}),
    ("ready", dict(crouch=0.022, lean=0.065, rw=(0.084, -0.135, -0.024), lw=(0.084, 0.135, -0.024)), dict(stance="ready")),
    ("defense", dict(crouch=0.095, lean=0.22, rw=(0.17, -0.21, 0.04), lw=(0.16, 0.21, 0.09)), dict(stance="wide")),
    ("deny", dict(crouch=0.085, lean=0.23, rw=(0.20, -0.19, 0.11), lw=(0.13, 0.18, 0.05)), dict(stance="wide")),
    ("hands_on_knees", dict(crouch=0.07, lean=0.75, rw=(0.22, -0.09, -0.12), lw=(0.22, 0.09, -0.12)), {}),
    ("dribble", dict(rw="dribble", lw=(0.17, 0.20, 0.22), crouch=0.06, lean=0.22), {}),
    ("dribble_protect", dict(rw="dribble", lw=(0.20, 0.26, 0.26), crouch=0.10, lean=0.32, twist=-0.35), dict(stance="wide")),
    ("behind_back", dict(rw="dribble", lw=(0.06, 0.21, 0.10), crouch=0.085, lean=0.22, twist=-0.52), {}),
    ("hesitation", dict(rw="dribble", lw=(0.20, 0.25, 0.20), crouch=0.018, lean=0.02), {}),
    ("spin_move", dict(rw="dribble", lw=(0.16, 0.25, 0.18), crouch=0.085, lean=0.16, twist=0.30), {}),
    ("hold", _b((0.205, 0.0, 0.17), crouch=0.03, lean=0.12), dict(holds_ball=(0, 1))),
    ("triple_threat", _b(HIP_BALL, crouch=0.08, lean=0.35), dict(holds_ball=(0, 1), stance="wide")),
    # (Studio33 screens hold the hands in front of the belly, one each side, braced ~10 deg back; that pose shifts the
    # seeded putback showcase into a catch whose hand steps 0.41 m in a frame -- kept crossed until that is fixed)
    ("screen", dict(crouch=0.04, lean=0.08, rw=(0.12, 0.03, 0.10), lw=(0.12, -0.03, 0.12)), dict(stance="wide")),
    ("box_out", dict(crouch=0.09, lean=0.19, rw=(0.12, -0.17, 0.08), lw=(0.15, 0.20, 0.14)), dict(stance="wide")),
    ("post_up", dict(crouch=0.10, lean=0.25, rw=(0.05, -0.30, 0.30), lw=(0.10, 0.25, 0.20)), dict(stance="wide")),
    ("call_for_ball", dict(rw=(0.12, -0.12, 0.42), lw=HANG_L), {}),
]:
    _def(_n, 1.0, [(0, _pose)], loop=True, **_kw)

_def("charge_fall", 2.65, [
    (0.00, dict(lean=0.12, rw=(0.13, -0.15, 0.16), lw=(0.13, 0.15, 0.16))),
    (0.12, dict(lean=-0.32, rw=(0.10, -0.22, 0.24), lw=(0.10, 0.22, 0.24))),
    (0.34, dict(lean=-1.15, rw=(-0.10, -0.28, -0.02), lw=(-0.08, 0.28, -0.02))),
    (0.50, dict(lean=-1.04, rw=(-0.10, -0.28, -0.02), lw=(-0.08, 0.28, -0.02))),
    (0.65, dict(lean=-0.22, rw=(-0.04, -0.24, -0.02), lw=(0.19, 0.18, 0.12))),
    (0.80, dict(lean=0.46, rw=(0.16, -0.15, -0.04), lw=(0.19, 0.14, 0.02))),
    (1.00, dict(lean=0.07, rw=(0.09, -0.12, 0.02), lw=(0.09, 0.12, 0.02))),
], stance="planted")
_def("celebrate", 0.95, [
    (0.00, dict(crouch=0.05, lean=0.12, rw=(0.10, -0.14, 0.06), lw=(0.10, 0.14, 0.06))),
    (0.34, dict(rw=(0.24, -0.16, 0.44), lw=(0.12, 0.16, 0.09), twist=-0.12)),
    (0.58, dict(rw=(0.20, -0.17, 0.22), lw=(0.13, 0.16, 0.10), lean=0.10)),
    (1.00, dict(rw=(0.11, -0.14, 0.09), lw=(0.10, 0.14, 0.06)))])
_def("fist_pump", 0.9, [(0, {}), (0.35, dict(rw=(0.22, -0.14, 0.44))), (0.6, dict(rw=(0.18, -0.16, 0.18))), (1.0, {})])
_def("clap", 0.8, [(0.00, dict(rw=(0.18, -0.08, 0.20), lw=(0.18, 0.08, 0.20))), (0.25, dict(rw=(0.20, -0.005, 0.21), lw=(0.20, 0.005, 0.21))),
                   (0.50, dict(rw=(0.18, -0.09, 0.20), lw=(0.18, 0.09, 0.20))), (0.75, dict(rw=(0.20, -0.005, 0.21), lw=(0.20, 0.005, 0.21))), (1.0, {})])
_def("handshake", 1.05, [
    (0.00, dict(lean=0.04, rw=(0.14, -0.11, 0.06), lw=HANG_L)), (0.28, dict(lean=0.09, rw=(0.33, -0.02, 0.14), lw=HANG_L, twist=0.08)),
    (0.46, dict(lean=0.09, rw=(0.33, -0.02, 0.10), lw=HANG_L, twist=0.08)), (0.64, dict(lean=0.08, rw=(0.33, -0.02, 0.15), lw=HANG_L, twist=0.08)),
    (1.00, dict(lean=0.03, rw=(0.12, -0.12, 0.04), lw=HANG_L))])

_def("jump_shot", 1.05, [
    (0.00, _b(CHEST_BALL, crouch=0.03)), (0.22, _b((0.16, -0.02, 0.12), crouch=0.10, lean=0.10)),
    (0.42, _b(SET_BALL, "ball1", crouch=0.0, lean=-0.02)), (0.52, _b((0.245, -0.085, 0.58), "ball1", (0.10, 0.17, 0.44), lean=-0.03)),
    (0.60, dict(rw=(0.25, -0.085, 0.61), lw=(0.14, 0.15, 0.44), lean=-0.03, rw_dir=(1, 0, -0.9))),
    (0.85, dict(rw=(0.22, -0.10, 0.50), lw=(0.18, 0.18, 0.24), rw_dir=(1, 0, -1.2), crouch=0.06)), (1.00, dict(crouch=0.02)),
], jump=(0.30, 0.42), release=0.53, holds_ball=(0, 0.53), stance="planted")
_def("set_shot", 1.0, [
    (0.00, _b(CHEST_BALL)), (0.30, _b((0.16, -0.02, 0.14), crouch=0.07)), (0.55, _b(SET_BALL, "ball1", crouch=0.0)),
    (0.63, _b((0.245, -0.085, 0.56), "ball1", (0.10, 0.17, 0.43))), (0.72, dict(rw=(0.25, -0.085, 0.58), lw=(0.14, 0.15, 0.44), rw_dir=(1, 0, -1.0))),
    (1.00, dict(rw=(0.15, -0.06, 0.52), lw=HANG_L, rw_dir=(1, 0, -1.2))),
], release=0.64, holds_ball=(0, 0.64), stance="planted")
_def("free_throw", 1.6, [
    (0.00, _b(CHEST_BALL)), (0.45, _b((0.16, -0.02, 0.12), crouch=0.08, lean=0.12)), (0.70, _b(SET_BALL, "ball1", crouch=0.0)),
    (0.76, _b((0.245, -0.085, 0.56), "ball1", (0.10, 0.17, 0.43))), (0.83, dict(rw=(0.25, -0.085, 0.58), lw=(0.14, 0.15, 0.44), rw_dir=(1, 0, -1.0))),
    (1.00, dict(rw=(0.16, -0.06, 0.55), lw=HANG_L, rw_dir=(1, 0, -1.2))),
], jump=(0.70, 0.06), release=0.765, holds_ball=(0, 0.765), stance="planted")
_def("layup", 1.0, [
    # Carry the ball out in front (elbows ~100-110 deg, not folded to the chin), then reach up and toward the rim with
    # a nearly straight arm, elbow under the ball (Studio33 layups: elbow 80 deg in the carry, wrist ~0.5 m ahead of
    # the head at release; the old keys folded the elbows to 140-160 deg and released straight overhead). The ball
    # stays near the chest for the first frames after the pickup (ball-speed limit at the gather) and moves out after.
    # game.BLOCK_LEAD moves the block choreography with the release spot.
    (0.00, _b(CHEST_BALL, crouch=0.05, lean=0.15)), (0.15, _b((0.17, -0.02, 0.18), crouch=0.08, lean=0.15)),
    (0.30, _b((0.31, -0.07, 0.24), crouch=0.09, lean=0.15)),
    (0.48, _b((0.30, -0.08, 0.60), "ball1", (0.20, 0.16, 0.40), lean=0.0)),
    (0.60, dict(rw=(0.31, -0.08, 0.64), lw=(0.18, 0.18, 0.28), rw_dir=(1, 0, 0.3))),
    (0.82, dict(rw=(0.24, -0.16, 0.28), lw=(0.16, 0.18, 0.16))), (1.00, dict(crouch=0.05, lean=0.1)),
], jump=(0.32, 0.55), release=0.50, holds_ball=(0, 0.50), stance="one_foot")
_def("floater", 0.95, [
    (0.00, _b(CHEST_BALL, crouch=0.05, lean=0.1)), (0.16, _b((0.185, -0.02, 0.185), crouch=0.06, lean=0.14)),
    (0.32, _b((0.25, -0.05, 0.31), crouch=0.08, lean=0.0)),
    # one-hand push released high with the arm extended up (was a ~97 deg elbow at head height);
    # off-arm (lw) stays outside the left shoulder at chest height like Studio33 floaters instead of crossing the face
    (0.48, _b((0.16, -0.07, 0.64), "ball1", (0.24, 0.25, 0.24))),
    (0.62, dict(rw=(0.18, -0.07, 0.67), lw=(0.14, 0.22, 0.18), rw_dir=(1, 0, 0.3))),
    (0.82, dict(rw=(0.22, -0.16, 0.28), lw=(0.14, 0.20, 0.12))), (1.00, dict(crouch=0.04)),
], jump=(0.32, 0.30), release=0.49, holds_ball=(0, 0.49), stance="one_foot")
_def("hook_shot", 1.0, [
    # side hold a little forward so the elbow sits under the ball (it winged up above the wrist, wrist bent 85 deg);
    # softer follow-through flick (the hand snapped forward-down into the wrist limit)
    # shot side-on (game.py faces the hips ~90 deg off the rim, the rim on the left): Studio33 hooks wind up toward the
    # ball side, the ball rises steadily from the gather, the guard arm comes out toward the rim at shoulder height,
    # the hand flicks over the head toward the rim (the clips' full sweep across the head breaks the jersey's shoulder
    # seam: test_closeup_geometry) and the chest opens ~25 deg by the release
    # (the off hand lets go next to the ball at 0.20: a hand switching off the ball jumps to its next target)
    (0.00, _b(CHEST_BALL, crouch=0.06, lean=0.15)), (0.20, _b((0.17, -0.22, 0.38), "ball1", (0.20, -0.09, 0.34), crouch=0.07, twist=-0.15)),
    (0.30, _b((0.10, -0.27, 0.50), "ball1", (0.18, 0.05, 0.42), crouch=0.08, twist=-0.2)),
    (0.50, _b((0.02, -0.17, 0.68), "ball1", (0.11, 0.28, 0.34), twist=0.45)),
    (0.62, dict(rw=(0.06, -0.04, 0.66), lw=(0.02, 0.38, 0.14), twist=0.5, rw_dir=(0, 0.6, 0.8))),
    (0.82, dict(rw=(0.18, -0.16, 0.38), lw=(0.08, 0.24, 0.10), twist=0.2)), (1.00, dict(crouch=0.04)),
], jump=(0.32, 0.30), release=0.52, holds_ball=(0, 0.52), stance="one_foot")
_def("dunk", 1.1, [
    (0.00, _b(CHEST_BALL, crouch=0.06, lean=0.2)), (0.28, _b((0.265, 0.0, 0.25), crouch=0.12, lean=0.2)),
    (0.36, _b((0.283, -0.015, 0.435), crouch=0.08, lean=0.16)), (0.48, _b((0.18, -0.03, 0.72), lean=0.10)),
    (0.64, _b("aim", lean=0.22)), (0.74, dict(rw=(0.12, -0.12, 0.62), lw=(0.12, 0.12, 0.62), lean=0.14)),
    (0.86, dict(rw=(0.24, -0.16, 0.38), lw=(0.24, 0.16, 0.38), crouch=0.0)), (1.00, dict(crouch=0.07, lean=0.15)),
], jump=(0.30, 0.95), release=0.69, holds_ball=(0, 0.69), stance="normal")
_def("dunk_onehand", 1.14, [
    # Off-arm (lw) stays forward-left for balance like Studio33 one-hand dunks (x < 0 behind the ribs forced
    # steady_elbows / clear_torso to flip the left elbow overhead, 110+ deg outside shoulder ROM).
    (0.00, _b((0.20, -0.05, 0.12), crouch=0.07)), (0.25, _b((0.22, -0.10, 0.26), crouch=0.12, lean=0.18)),
    (0.40, _b((0.04, -0.23, 0.49), "ball", (0.14, 0.24, 0.28), twist=-0.23)),
    (0.50, _b((-0.09, -0.17, 0.60), "ball", (0.12, 0.27, 0.24), lean=-0.10)),
    (0.65, _b("aim", "ball", (0.10, 0.26, 0.16), lean=0.20)), (0.75, dict(rw=(0.16, -0.14, 0.54), lw=(0.08, 0.20, 0.08), lean=0.17)),
    (0.86, dict(rw=(0.18, -0.20, 0.30), lw=HANG_L)), (1.00, dict(crouch=0.065)),
], jump=(0.30, 0.97), release=0.67, holds_ball=(0, 0.67))
_def("finger_roll", 1.04, [
    (0.00, _b((0.21, -0.08, 0.05), lean=0.18)), (0.25, _b((0.20, -0.16, 0.08), "ball1", (0.14, 0.16, 0.12), crouch=0.09)),
    (0.42, _b((0.36, -0.14, 0.29), "ball1", (0.08, 0.20, 0.16))), (0.58, _b((0.38, -0.10, 0.48), "ball1", (0.06, 0.22, 0.14))),
    (0.72, dict(rw=(0.34, -0.10, 0.50), rw_dir=(0.6, 0, 0.85), lw=HANG_L)), (1.00, dict(crouch=0.05)),
], jump=(0.32, 0.49), release=0.58, holds_ball=(0, 0.58), stance="one_foot")
_def("reverse_layup", 1.12, [
    (0.00, _b(HIP_BALL, lean=0.15)), (0.27, _b((0.15, -0.16, 0.13), crouch=0.09, twist=-0.35)),
    (0.45, _b((0.12, -0.26, 0.37), "ball1", (0.20, 0.14, 0.20), twist=-0.58)),
    # released up under the rim with the arm extended (was a ~65 deg elbow at head height)
    (0.63, _b((0.08, -0.25, 0.62), "ball1", (0.18, 0.22, 0.22), twist=-0.70)),
    (0.76, dict(rw=(0.09, -0.22, 0.65), lw=(0.16, 0.22, 0.14), rw_dir=(0.4, -0.55, 0.7), twist=-0.48)),
    (0.88, dict(rw=(0.20, -0.20, 0.30), lw=(0.14, 0.20, 0.10), twist=-0.20)), (1.00, dict(crouch=0.05)),
], jump=(0.33, 0.50), release=0.63, holds_ball=(0, 0.63), stance="one_foot")
_def("euro_step", 1.30, [
    # Carry the ball out in front at chest / shoulder height (arms extended, elbows ~90 deg, as in the captured
    # euro step) rather than pulled in at the chin, then raise it for the finish.
    (0.00, _b((0.16, -0.15, 0.13), crouch=0.06, twist=-0.24)), (0.24, _b((0.25, 0.10, 0.20), crouch=0.105, twist=0.34)),
    (0.46, _b((0.26, -0.12, 0.27), crouch=0.075, twist=-0.22)), (0.65, _b((0.29, -0.17, 0.55), "ball1", (0.06, 0.23, 0.23))),
    (0.78, dict(rw=(0.28, -0.14, 0.58), rw_dir=(0.8, 0, -0.35))), (1.00, dict(crouch=0.06)),
], jump=(0.47, 0.52), release=0.65, holds_ball=(0, 0.65), stance="one_foot")
_def("pump_fake", 0.76, [
    (0.00, _b((0.22, -0.02, 0.06), crouch=0.08, lean=0.22)), (0.16, _b((0.22, -0.06, 0.10), crouch=0.11)),
    (0.45, _b(SET_BALL, "ball1", crouch=0.018)), (0.55, _b(SET_BALL, "ball1", lean=-0.04)),
    (1.00, _b((0.22, -0.02, 0.06), crouch=0.08, lean=0.22)),
], holds_ball=(0, 1), stance="planted")
_def("tip_in", 0.8, [(0.0, dict(crouch=0.10, rw=(0.15, -0.08, 0.40), lw=(0.15, 0.08, 0.40))),
                     (0.45, dict(rw=(0.12, -0.04, 0.66), lw=(0.12, 0.10, 0.55))), (1.0, dict(crouch=0.05))],
     jump=(0.15, 0.55), catch=0.45, release=0.47, holds_ball=(0.45, 0.47))

# follow-through at chest height with the arms straight out and the trunk in (Studio33 chest passes: wrists 0.42-0.50
# x H ahead at 0.25-0.36 above the pelvis, trunk 6-17 deg forward; the arms pointed down to the stomach before;
# targets past the reach straighten the arms). The release key is unchanged: moving the ball's release point shifts
# seeded plays (alley_oop / pindown showcases)
_def("pass_chest", 0.45, [(0.00, _b(CHEST_BALL)), (0.35, _b((0.13, 0.0, 0.18), crouch=0.03)), (0.62, _b((0.36, 0.0, 0.19), lean=0.12)),
                          (0.80, dict(rw=(0.43, -0.06, 0.26), lw=(0.43, 0.06, 0.26), rw_dir=(1, 0, -0.6), lw_dir=(1, 0, -0.6), lean=0.24)), (1.00, {})],
     release=0.62, holds_ball=(0, 0.62))
_def("pass_handoff", 0.62, [(0.00, _b(HIP_BALL, crouch=0.075)), (0.32, _b((0.18, -0.12, 0.13), twist=-0.25)),
                            (0.68, _b((0.28, -0.06, 0.15), lean=0.12)), (0.84, dict(rw=(0.26, -0.10, 0.16), lw=(0.25, 0.10, 0.16))),
                            (1.00, dict(crouch=0.06))], release=0.68, holds_ball=(0, 0.68))
_def("pass_skip", 0.76, [(0.00, _b(CHEST_BALL, crouch=0.05)), (0.22, _b((0.20, -0.12, 0.36), twist=-0.24)),
                         (0.42, _b((0.07, -0.13, 0.55), twist=-0.40, lean=-0.12)), (0.64, _b((0.28, -0.02, 0.48), twist=0.22, lean=0.16)),
                         (0.81, dict(rw=(0.32, 0.02, 0.38), lw=(0.30, 0.10, 0.37), twist=0.29)), (1.00, {})],
     release=0.64, holds_ball=(0, 0.64))
_def("pass_bounce", 0.45, [(0.00, _b(CHEST_BALL)), (0.35, _b((0.14, 0.0, 0.14), crouch=0.05)), (0.62, _b((0.33, 0.0, 0.04), lean=0.25, crouch=0.07)),
                           (0.82, dict(rw=(0.34, -0.06, 0.02), lw=(0.34, 0.06, 0.02), lean=0.25, crouch=0.05)), (1.00, {})],
     release=0.62, holds_ball=(0, 0.62))
_def("pass_overhead", 0.55, [(0.00, _b(CHEST_BALL)), (0.19, _b((0.215, 0.0, 0.40))), (0.35, _b(OVERHEAD_BALL, lean=-0.12)),
                             (0.62, _b((0.22, 0.0, 0.50), lean=0.12)), (0.82, dict(rw=(0.28, -0.07, 0.40), lw=(0.28, 0.07, 0.40), lean=0.12)), (1.00, {})],
     release=0.62, holds_ball=(0, 0.62))
_def("pass_onehand", 0.4, [(0.00, _b((0.16, -0.10, 0.17), "ball1", (0.16, 0.18, 0.16))),
                           (0.40, _b((0.10, -0.22, 0.22), "ball1", (0.16, 0.22, 0.18), twist=-0.35)),
                           (0.65, _b((0.30, -0.10, 0.22), "ball1", (0.14, 0.22, 0.14), twist=0.15)),
                           (0.85, dict(rw=(0.34, -0.06, 0.18), lw=HANG_L, rw_dir=(1, 0, -0.5))), (1.00, {})],
     release=0.65, holds_ball=(0, 0.65))
_def("inbound_pass", 0.55, [(0.00, _b(OVERHEAD_BALL)), (0.35, _b(OVERHEAD_BALL, lean=-0.12)), (0.62, _b((0.22, 0.0, 0.50), lean=0.12)),
                            (0.85, dict(rw=(0.28, -0.07, 0.40), lw=(0.28, 0.07, 0.40), lean=0.12)), (1.0, {})],
     release=0.62, holds_ball=(0, 0.62))
_def("catch", 0.45, [(0.00, dict(rw="aim", lw="aim")), (0.45, _b("aim")), (1.00, _b((0.21, 0.0, 0.17), crouch=0.03))], catch=0.45, holds_ball=(0.45, 1.0))
_def("running_catch", 0.75, [(0.00, dict(rw="aim", lw="aim")), (0.27, _b("aim")), (0.45, _b((0.305, 0.0, 0.28), lean=0.08)),
                             (1.00, _b((0.22, 0.0, 0.17), crouch=0.03))], catch=0.27, holds_ball=(0.27, 1.0))
_def("pickup", 0.7, [(0.0, dict(crouch=0.05, lean=0.25)), (0.28, _b("aim", crouch=0.15, lean=0.48)),
                     (0.55, _b("aim", crouch=0.15, lean=0.48)), (1.0, _b((0.21, 0.0, 0.17), crouch=0.03))],
     catch=0.45, holds_ball=(0.45, 1.0), stance="wide")
_def("rebound", 1.1, [(0.00, dict(crouch=0.06, rw=(0.22, -0.13, 0.36), lw=(0.22, 0.13, 0.36))),
                      (0.25, dict(crouch=0.12, rw=(0.20, -0.13, 0.38), lw=(0.20, 0.13, 0.38))),
                      (0.48, dict(rw="aim", lw="aim")), (0.52, _b("aim")),
                      (0.80, _b((0.22, 0.0, 0.24), crouch=0.08, lean=0.22)), (1.00, _b((0.21, 0.0, 0.22), crouch=0.06, lean=0.18))],
     jump=(0.30, 0.55), catch=0.52, holds_ball=(0.52, 1.0), stance="wide")

_def("block", 1.0, [(0.00, dict(crouch=0.07, rw=(0.20, -0.15, 0.26), lw=(0.20, 0.15, 0.26))),
                    (0.25, dict(crouch=0.12, rw=(0.22, -0.15, 0.34), lw=(0.18, 0.18, 0.26))),
                    (0.50, dict(rw="aim", lw=(0.16, 0.22, 0.38))),
                    (0.59, dict(rw="aim", lw=(0.16, 0.22, 0.38))),
                    (0.70, dict(rw=(0.24, -0.14, 0.56), lw=(0.16, 0.20, 0.28))),
                    (0.86, dict(rw=(0.22, -0.16, 0.24), lw=(0.16, 0.18, 0.14))),
                    (1.00, dict(crouch=0.06))], jump=(0.18, 0.65), catch=0.5)
_def("rim_swat", 1.05, A["block"].keys, jump=(0.18, 0.83), catch=0.50)
_def("closeout", 0.65, [(0.0, dict(crouch=0.06, lean=0.16, rw=(0.16, -0.18, 0.16), lw=(0.12, 0.19, 0.12))),
                        (0.35, dict(crouch=0.09, rw=(0.20, -0.15, 0.42), lw=(0.14, 0.19, 0.14))),
                        (1.0, dict(crouch=0.06, rw=(0.20, -0.14, 0.44), lw=(0.14, 0.19, 0.14)))])
_def("contest", 0.8, [(0.0, dict(crouch=0.06, rw=(0.16, -0.13, 0.36), lw=(0.12, 0.19, 0.12))),
                      (0.35, dict(rw=(0.18, -0.06, 0.66), lw=(0.10, 0.18, 0.15))),
                      (0.75, dict(rw=(0.18, -0.06, 0.64), lw=(0.10, 0.18, 0.15))), (1.0, {})], jump=(0.25, 0.22))
_def("steal_reach", 0.55, [(0.0, dict(crouch=0.08, lean=0.25)), (0.45, dict(crouch=0.12, lean=0.55, rw="aim", lw=(0.14, 0.25, 0.10))),
                           (1.0, dict(crouch=0.08, lean=0.25))], catch=0.45, stance="normal")
_def("deflect", 0.5, [(0.0, dict(crouch=0.06, lw=(0.12, 0.20, 0.14))), (0.4, dict(rw="aim", lw=(0.12, 0.22, 0.14), lean=0.2)), (1.0, {})], catch=0.4)
_def("jump_ball", 1.0, [(0.0, dict(crouch=0.12, rw=(0.14, -0.10, 0.34))),
                        (0.25, dict(crouch=0.10, rw=(0.14, -0.10, 0.46))),
                        (0.55, dict(rw="aim", lw=(0.0, 0.15, 0.0))),
                        (1.0, dict(crouch=0.05))], jump=(0.25, 0.65), catch=0.55)

_def("ref_whistle", 0.8, [(0, dict(rw=(0.12, -0.08, 0.40))), (1, dict(rw=(0.12, -0.08, 0.40)))])
_sig("ref_point", 1.2, dict(rw=(0.05, -0.55, 0.30)), t0=0.25)
_sig("ref_three", 1.5, dict(rw=(0.1, -0.12, 0.62), lw=(0.1, 0.12, 0.62)))
_sig("ref_foul", 1.2, dict(rw=(0.12, -0.14, 0.62)))
_def("ref_charge", 1.3, [(0.00, {}), (0.10, dict(rw=(0.16, -0.14, 0.18), lw=(0.16, 0.19, 0.30))),
                         (0.20, dict(rw=(0.16, -0.14, 0.26), lw=(0.02, 0.16, 0.56), twist=-0.15)),
                         (0.42, dict(rw=(0.38, -0.04, 0.26), lw=(0.02, 0.16, 0.56), lean=0.08, twist=0.12)),
                         (0.86, dict(rw=(0.38, -0.04, 0.26), lw=(0.02, 0.16, 0.56), lean=0.08, twist=0.12)),
                         (0.94, dict(rw=(0.20, -0.14, 0.18), lw=(0.14, 0.18, 0.30))), (1.00, {})])
_def("ref_travel", 1.4, [(i / 8, dict(rw=(0.20 + 0.05 * math.cos(i * 1.6), -0.03, 0.20 + 0.05 * math.sin(i * 1.6)),
                                      lw=(0.20 - 0.05 * math.cos(i * 1.6), 0.03, 0.20 - 0.05 * math.sin(i * 1.6)))) for i in range(9)])
_def("ref_count", 1.0, [(0, dict(rw=(0.05, -0.45, 0.25))), (0.5, dict(rw=(0.05, -0.45, 0.10))), (1, dict(rw=(0.05, -0.45, 0.25)))], loop=True)


def _keys_at(adef: ActionDef, tn: float):
    keys = adef.keys
    if adef.loop or len(keys) == 1:
        return 0, 0.0
    tn = _clamp(tn, 0.0, 1.0)
    for i in range(len(keys) - 1):
        t0, t1 = keys[i][0], keys[i + 1][0]
        if t0 <= tn <= t1:
            return i, (tn - t0) / max(t1 - t0, 1e-6)
    return len(keys) - 1, 0.0


def _key_value(adef: ActionDef, i: int, u: float, key: str, default):
    """Fritsch-Carlson monotone cubic for numeric channels; midpoint switch for strings/None."""
    keys, n = adef.keys, len(adef.keys)
    j = min(i + 1, n - 1)
    a = keys[i][1].get(key, default)
    if j == i or adef.loop:
        return a
    c = keys[j][1].get(key, default)
    if not (_num(a) and _num(c)):
        return c if smooth(u) > 0.5 else a
    a, c, h = np.asarray(a, float), np.asarray(c, float), keys[j][0] - keys[i][0]
    if h < 1e-6:
        return c
    d = (c - a) / h

    def tangent(k_mid, k_other, v_mid, before):
        if not (0 <= k_other < n) or not _num(o := keys[k_other][1].get(key, default)):
            return np.zeros_like(d)
        if (ho := abs(keys[k_other][0] - keys[k_mid][0])) < 1e-6:
            return np.zeros_like(d)
        d_o = (v_mid - np.asarray(o, float)) / ho if before else (np.asarray(o, float) - v_mid) / ho
        lim = 3.0 * np.minimum(np.abs(d), np.abs(d_o))
        return np.where(d * d_o > 0, np.clip((d * ho + d_o * h) / (h + ho), -lim, lim), 0.0)

    m0, m1, u2, u3 = tangent(i, i - 1, a, True), tangent(j, j + 1, c, False), u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * a + (u3 - 2 * u2 + u) * h * m0 + (-2 * u3 + 3 * u2) * c + (u3 - u2) * h * m1


class _Inert:
    """Inertialised body-frame target: smooths sudden jumps while hitting exact deadlines."""

    def __init__(self):
        self.binding = self.tl = self.out = None
        self.tv, self.off, self.ov = np.zeros(3), np.zeros(3), np.zeros(3)
        self.last, self.t0, self.TB = -9.0, -9.0, 0.1

    _w = lambda self, t: 1.0 - smooth((t - self.t0) / self.TB)

    def step(self, tl, t, dt, prior=None, prior_v=None, thr=0.08, maxd=0.9, deadline=None, cap=None, binding=None):
        fresh = self.tl is None or t - self.last > 1.5 * dt + 1e-9 or self.binding != binding
        self.binding, trig, jumped = binding, None, False
        if fresh:
            self.off = np.zeros(3)
            if prior is not None:
                trig = prior + (prior_v * (dt * 0.5) if prior_v is not None else 0.0) - tl
        elif _norm3(tl - (self.tl + self.tv * dt)) > thr:
            jumped, trig = True, (self.out + self.ov * (dt * 0.5)) - tl
        if trig is not None:
            if 0.02 < (n := _norm3(trig)) < maxd:
                if cap is not None and n > cap:
                    trig, n = trig * (cap / n), cap
                self.off, self.t0, self.TB = trig, t - dt, _clamp(n / 3.0, 0.10, 0.22)
                if deadline is not None:
                    self.TB = min(self.TB, max(deadline - self.t0, 2 * dt))
            else:
                self.off = np.zeros(3)
        self.tv = np.zeros(3) if fresh else (self.tv if jumped else (tl - self.tl) / max(dt, 1e-6))
        self.tl, self.last = tl, t
        out = tl + self.off * self._w(t)
        self.ov = np.zeros(3) if (fresh or self.out is None) else _clamp3((out - self.out) / max(dt, 1e-6), 8.0)
        self.out = out
        return out


# ----------------------------------------------------------------------------- animator
@dataclass
class ActionState:
    name: str = "idle"
    t0: float = 0.0
    speed: float = 1.0
    aim: np.ndarray | None = None
    mirror: bool = False
    look_at: np.ndarray | None = None
    fadeaway: bool = False
    catch_impact: tuple[float, np.ndarray] | None = None
    contest_target: int | None = None
    flyby_offset: np.ndarray | None = None
    lob_target: np.ndarray | None = None
    transfer_grip: tuple[float, int, float, np.ndarray] | None = None
    shot: ActionDef | None = None
    pass_target: int | None = None

    definition = property(lambda self: self.shot or A[self.name])
    tn = lambda self, t: (t - self.t0) / (self.definition.duration / self.speed)
    takeoff = property(lambda self: self.t0 + self.definition.jump[0] * self.definition.duration / self.speed)
    landing = property(lambda self: self.takeoff + 2 * math.sqrt(2 * self.definition.jump[1] / G))
    done = lambda self, t: not self.definition.loop and self.tn(t) >= 1.0 and (self.definition.jump is None or t >= self.landing)


class Animator:
    """Turns kinematic state + action into joints for one person."""

    def __init__(self, body: Body, rng: np.random.Generator, left_handed: bool = False, *, procedural_only=False):
        self.procedural_only = procedural_only
        self.b, self.rng, self.left_handed = body, rng, left_handed
        self.phase = rng.random()
        self.mocap_phase = self.phase - 0.38
        self.feet = self.catch_anchor = self.flight = self.head_bearing = self.prev_yaw = self._bw_prev = self._prev_pos = None
        self.crouch = self.lean = self.twist = self.head_yaw = self.head_pitch = 0.0
        self.side_lean = self.lat_acc = self.latf = self.backf = self._air_peak = self._land_h = self._mw = self._latdir = self._push_dz = self._push_comp = self._prev_air = 0.0
        self._to_plan = None
        self._land_speed = 0.0
        self._pivot = 0
        self._dribble_flex = 0.
        self._last_settle_foot, self._settle_cooldown_t, self._accel_spd = -1, -math.inf, 0.0
        self._maw, self._was_air, self.fade_release_t, self._ball_new_t, self._land_t = 1.0, False, -math.inf, -9.0, -9.0
        self.pelvis_z, self.prev_vel, self.support_shift = body.hip_h, np.zeros(2), np.zeros(2)
        self.wr, self.wri, self.bli = {}, {"l": _Inert(), "r": _Inert()}, _Inert()
        self.style = dict(arm_swing=rng.uniform(0.8, 1.2), crouch_bias=rng.uniform(-0.004, 0.012),
                          lean_bias=rng.uniform(-0.03, 0.05), sway=rng.uniform(0.6, 1.4))
        nrng = np.random.default_rng(int(self.phase * 2 ** 32) + int(body.height * 1e6))
        self._nf, self._np = nrng.uniform(0.12, 0.45, (12, 2)), nrng.uniform(0, 2 * math.pi, (12, 2))
        self.breath_f, self.tuck_asym = nrng.uniform(0.25, 0.40), float(nrng.uniform(-0.04, 0.04))
        self.mstyle = dict(arm_asym=float(nrng.uniform(-0.10, 0.10)), arm_ph=float(nrng.uniform(-0.015, 0.015)),
                           twist=float(nrng.uniform(0.85, 1.15)), bob=float(nrng.uniform(0.70, 0.95)),
                           head=float(nrng.uniform(0.7, 1.15)), kick=float(nrng.uniform(0.9, 1.1)))
        self.style.update(ready_width=nrng.uniform(-0.008, 0.025), ready_crouch=nrng.uniform(-0.003, 0.003),
                          ready_hands=nrng.uniform(0.033, 0.055) * nrng.choice((-1, 1)),
                          rest_stagger=nrng.uniform(0.08, 0.14) * nrng.choice((-1, 1)))
        forms = {"high_two_motion": (0.040, 0.112, 1.09, 0.90), "quick_one_motion": (-0.026, 0.071, 0.87, 0.80),
                 "classic": (0.005, 0.095, 1.00, 0.85), "set_push": (-0.040, 0.080, 1.03, 0.77)}
        self.shot_form = str(nrng.choice(list(forms)))
        height, dip, cadence, hold = forms[self.shot_form]
        height, lateral = height + nrng.uniform(-0.009, 0.009), nrng.uniform(-0.025, 0.025)
        base = A["jump_shot"]
        keys = [(phase, key.copy()) for phase, key in base.keys]
        keys[1][1]["crouch"] = dip + nrng.uniform(-0.009, 0.009)
        for i, ch in ((2, "ball"), (3, "ball"), (4, "rw"), (5, "rw")):
            x, y, z = keys[i][1][ch]
            keys[i][1][ch] = (x, y + lateral, z + height * (1 if i == 2 else 0.4))
        keys[2] = (0.37 if self.shot_form == "high_two_motion" else 0.42, keys[2][1])
        keys[5] = (hold + nrng.uniform(-0.015, 0.015), keys[5][1])
        self.shot = replace(base, keys=keys, duration=base.duration * cadence,
                            jump=(base.jump[0], base.jump[1] * nrng.uniform(0.82, 1.18)))
        self.move_rng = nrng
        # Per-player CMU gait variant & NBA-calibrated style variation (independent RNG so seeded game / shot streams stay unchanged).
        self._vseed = (int(self.phase * 2 ** 32) ^ 0x51A7E) + int(body.height * 1e6)
        vrng = np.random.default_rng(self._vseed)
        lib0 = _mocap.get_library() if USE_MOCAP and not self.procedural_only else None
        self.loco_variants = lib0.pick_variants(vrng) if lib0 is not None else None
        self.vstyle = dict(
            arm_relax=float(vrng.uniform(0.75, 1.25)),
            lean_mul=float(vrng.uniform(0.85, 1.18)),
            cadence_mul=float(vrng.uniform(0.94, 1.06)),
            hoh_prob=float(vrng.uniform(0.12, 0.26)),
            hip_shift=float(vrng.choice((-1.0, 1.0)) * vrng.uniform(0.008, 0.018)),
        )
        self._act_var_cache: tuple | None = None
        self._hoh_w = np.zeros(2, float)
        self._help_w = 0.0

    def _action_var(self, act: ActionState):
        """Per-instance micro-variation (deterministic per clip seed + player + action start time, independent of game RNG)
        so repeated instances of the same action never produce identical rigid skeletons for CV training."""
        key = (act.name, round(float(act.t0), 3))
        if self._act_var_cache is not None and self._act_var_cache[0] == key:
            return self._act_var_cache[1]
        h = (self._vseed ^ zlib.crc32(f"{key[0]}:{key[1]:.3f}".encode())) & 0xFFFFFFFF
        r = np.random.default_rng(h)
        # Skip crouch/lean jitter on actions with tight unit-tested bounds or calibrated shot/finish release geometry
        # (non-contact off-arm wrist variation still applies to finishes for CV diversity).
        no_body = act.name in ("idle", "ready", "pickup", "charge_fall", "hands_on_knees", "free_throw",
                               "jump_shot", "set_shot", "layup", "floater", "hook_shot", "finger_roll",
                               "reverse_layup", "euro_step", "dunk", "dunk_onehand",
                               "spin_move", "behind_back", "hesitation",
                               "steal_reach", "deflect", "catch", "running_catch", "rebound")
        crouch_d = 0.0 if no_body else float(r.uniform(-0.009, 0.009))
        lean_d = 0.0 if no_body else float(r.uniform(-0.032, 0.032))
        twist_d = 0.0 if no_body else float(r.uniform(-0.04, 0.04))
        # Subtle independent per-hand offsets for non-contact keyframes (clamped tighter on compact defensive stances).
        compact = act.name in ("defense", "deny", "box_out", "screen", "clap", "hands_on_knees")
        sx, sy, sz = (0.008, 0.006, 0.012) if compact else (0.015, 0.016, 0.020)
        rw_d = np.array([r.uniform(-sx, sx), r.uniform(-sy, sy), r.uniform(-sz, sz)], float)
        lw_d = np.array([r.uniform(-sx, sx), r.uniform(-sy, sy), r.uniform(-sz, sz)], float)
        if compact:
            # Keep compact defensive stances within arm-width and elbow-bend invariants (vary inward/upward freely).
            rw_d[1], lw_d[1] = abs(rw_d[1]), -abs(lw_d[1])
            rw_d[2], lw_d[2] = abs(rw_d[2]), abs(lw_d[2])
        if act.name in ("ready", "idle", "free_throw", "charge_fall", "hands_on_knees",
                        "spin_move", "behind_back", "hesitation", "floater", "layup",
                        "hook_shot", "finger_roll", "reverse_layup", "euro_step", "dunk", "dunk_onehand"):
            rw_d[:] = lw_d[:] = 0.0
        # Standing idle sub-posture (0: relaxed hang, 1: left hand on hip, 2: right hand on hip, 3: both hands on hips)
        hoh_mode = 0
        if act.name == "idle" and act.t0 > 0.25 and r.random() < self.vstyle["hoh_prob"]:
            hoh_mode = int(r.choice((1, 2, 3), p=(0.25, 0.25, 0.50)))
        val = (crouch_d, lean_d, twist_d, rw_d, lw_d, hoh_mode)
        self._act_var_cache = (key, val)
        return val

    def _noise(self, ch, t):
        f, p = self._nf[ch], self._np[ch]
        return 0.6 * math.sin(2 * math.pi * f[0] * t + p[0]) + 0.4 * math.sin(2 * math.pi * 2.3 * f[1] * t + p[1])

    def _body_to_world(self, origin, yaw, v, mirror):
        x, y, z = v
        H = self.b.height
        return origin + rot_z(yaw) @ np.array([x * H, (-y if mirror else y) * H, z * H])

    def _interp_aim(self, v0, v1, w, aim_world, origin, yaw, mirror):
        """Interpolate between a body-frame keyframe and a world-space `aim` target when endpoints mix both."""
        a0, a1 = (isinstance(v0, str) and v0 == "aim"), (isinstance(v1, str) and v1 == "aim")
        if (_num(v0) and a1) or (a0 and _num(v1)):
            pb = self._body_to_world(origin, yaw, np.asarray(v0 if _num(v0) else v1, float), mirror)
            return lerp(pb, aim_world, w) if _num(v0) else lerp(aim_world, pb, w)
        return None

    def _neutral_offset(self, stance, sgn, speed):
        b = self.b
        if stance == "wide":
            return sgn * b.height * lerp(0.17, 0.115, self.latf * _clamp((speed - 1.2) * 0.5, 0.0, 1.0))
        stand_w = b.height * _clamp(0.094 + self.style["ready_width"], 0.086, 0.105)
        if stance in ("ready", "handling", "planted"):
            return sgn * (stand_w if stance == "ready"
                          else b.hip_half + (0.035 if stance == "handling" else 0.06))
        w = max(b.hip_half + 0.035 - min(speed, 6.0) * 0.006, b.hip_half * 0.6)
        width = lerp(w, b.height * lerp(0.15, 0.115, _clamp((speed - 1.2) * 0.5, 0.0, 1.0)), self.latf)
        return sgn * (lerp(stand_w, width, smooth(speed / 0.65)) if stance == "normal" and speed < 0.65 else width)

    def _ankle_out(self, f):
        l = f["lift"]
        wgt = 0.0 if (l > 0 and f.get("air")) else (max(1.0 - smooth(f.get("s", 0.0) / 0.3), smooth((f.get("s", 0.0) - 0.7) / 0.3)) if (l > 0 and f["swing"]) else 1.0)
        if abs(l) < 1e-4 or wgt <= 0:
            return f["pos"]
        dx, dz = ankle_pivot_offset(self.b, l)
        return f["pos"] + wgt * np.array([math.cos(f["yaw"]) * dx, math.sin(f["yaw"]) * dx, dz])

    def _foot_pose(self, f):
        clear = max(0.035 * f.get("sw_scale", 1.0) * math.sin(math.pi * min(f.get("s", 0.0), 1.0)), f.get("clr", 0.0)) if f["swing"] else 0.0
        ankle, b, lift = self._ankle_out(f), self.b, f["lift"]
        cl, sl = math.cos(lift), math.sin(lift)
        low = ankle[2] + min(-b.foot_fwd * sl - 0.8 * b.ankle_h * cl, b.foot_back * sl - 0.85 * b.ankle_h * cl)
        if low < (floor := 0.15 * b.ankle_h + clear):
            ankle = ankle.copy()
            ankle[2] += floor - low
        return ankle

    def _mocap_arms(self, lib, mweights, mfree, joints, root, R, t, dt, speed, v_top, stance_blend, action):
        b, C_ = self.b, _mocap.CH
        mw = self._mw * (1.0 - 0.55 * self.latf) * self._maw * stance_blend
        d_ = lib.sample(mweights, self.mocap_phase + self.mstyle["arm_ph"] - 0.10 * smooth(speed / 3) * (1 - self.latf), self.loco_variants)
        m_ = lib.sample_mean(mweights, self.loco_variants)
        X, Y, Z = _mocap.chest_frame(joints[J["l_shoulder"]], joints[J["r_shoulder"]])
        Mc, amp_fast = np.stack([X, Y, Z], 1), 1.0 + _clamp(0.08 * (speed - v_top), 0.0, 0.35)
        for side, sgn in _SIDES:
            if side not in mfree:
                continue
            k, i_u, i_f = self.style["arm_swing"] * (1.0 + sgn * self.mstyle["arm_asym"]) * amp_fast, C_[f"{side}_ua_x"], C_[f"{side}_fa_x"]
            ua, fa = unit(m_[i_u:i_u + 3] + k * (d_[i_u:i_u + 3] - m_[i_u:i_u + 3])), unit(m_[i_f:i_f + 3] + k * (d_[i_f:i_f + 3] - m_[i_f:i_f + 3]))
            # NBA walk/jog arms hang looser than CMU run curves (27 deg slow, 36 deg jog vs 61+ deg sprint).
            relax = smooth((4.2 - speed) / 2.6) * (1.0 - 0.5 * self.latf) * self.vstyle["arm_relax"]
            fa = unit(lerp(fa, ua, _clamp(0.46 * relax, 0.0, 0.62)))
            sh = joints[J[f"{side}_shoulder"]]
            tgt_l = R.T @ (lerp(root + R @ mfree[side], sh + Mc @ (ua * b.upper_arm + fa * b.forearm), mw) - root)
            if (st := self.wr.get(side)) is not None:
                tgt_l = self.wri[side].step(tgt_l, t, dt, prior=st["p"], prior_v=st["v"], maxd=1.6, binding=("gait", action), thr=np.inf)
            joints[J[f"{side}_elbow"]], joints[J[f"{side}_wrist"]] = arm_ik(sh, root + R @ tgt_l, b.upper_arm, b.forearm, lerp(-X * 0.95 + Y * sgn * 0.12, Mc @ ua, mw))

    # ------------------------------------------------------------------ update stages
    def _update_torso(self, t, dt, vel, speed, fwd, left, act, adef, tn, kv, mirror, crossover, initial_pose):
        b, H = self.b, self.b.height
        air, airborne, hgt, ta, t_air = 0.0, False, 0.0, 0.0, 0.0
        if initial_pose:
            self.flight = None
        if adef.jump and t >= act.takeoff and (self.flight is None or act.takeoff >= self.flight.landing):
            self.flight = act
        if self.flight is not None and t < self.flight.landing:
            hgt, ta, t_air = self.flight.definition.jump[1], t - self.flight.takeoff, self.flight.landing - self.flight.takeoff
            air = 0.5 * G * ta * (t_air - ta)
            airborne = air > 0.01

        crouch_d, lean_d, twist_d, _, _, _ = self._action_var(act)
        crouch_t, lean_t, twist_t, scoop = float(kv("crouch", 0.0)) + crouch_d, float(kv("lean", 0.0)) + lean_d, float(kv("twist", 0.0)) + twist_d, 0.0
        if act.name == "ready":
            crouch_t += self.style["ready_crouch"] + 0.001 * self._noise(0, t) - self.style["crouch_bias"]
            lean_t -= 0.65 * self.style["lean_bias"]
        self._help_w = lerp(self._help_w, 1.0 if (act.name == "defense" and getattr(self, "_help_side", False)) else 0.0, min(dt * 5.0, 1.0))
        if act.name == "defense" and self._help_w > 0.01:
            # NBA help-side defenders (>2.3m off-ball) stand taller & looser than on-ball defenders.
            crouch_t *= lerp(1.0, 0.48, self._help_w)
            lean_t *= lerp(1.0, 0.45, self._help_w)
        if act.name == "pickup" and act.aim is not None:
            scoop = smooth((0.55 - act.aim[2]) / 0.35) * smooth(tn / 0.24) * smooth((0.84 - tn) / 0.28)
            lean_t += 0.68 * scoop
            crouch_t = max(crouch_t, scoop * (0.985 * b.hip_h - (max(0.63, 0.34 * H) + max(0.0, act.aim[2] - 0.12))) / H)
        if act.fadeaway:
            twist_t -= 0.26 * smooth((tn - 0.23) / 0.22) * smooth((1 - tn) / 0.26)
            self.fade_release_t = act.t0 + adef.duration * adef.release / act.speed
        elif act.name not in ("idle", "ready"):
            self.fade_release_t = -math.inf
        if (sr := t - self.fade_release_t) < 1.42:
            lean_t -= (0.20 * smooth((sr + 0.30) / 0.16) + 0.34 * smooth((sr - 0.18) / 0.17) * (1.0 - 0.51 * smooth((sr - 0.36) / 0.33))) * smooth((1.42 - sr) / 0.49)

        acc, self.prev_vel = (vel - self.prev_vel) / max(dt, 1e-6), vel.copy()
        self._step_acc = np.clip(acc, -8., 8.) if not initial_pose else np.zeros(2)
        self._accel_spd = float(acc[0] * vel[0] + acc[1] * vel[1]) / max(speed, 1e-4) if speed > 1e-3 else 0.0
        if speed > 0.3:
            vdir = vel / speed
            vd_fwd, vd_left = float(vdir[0] * fwd[0] + vdir[1] * fwd[1]), float(vdir[0] * left[0] + vdir[1] * left[1])
            fwd_speed, lat_t, back_t = vd_fwd * speed, _clamp((abs(vd_left) - 0.55) / 0.25, 0.0, 1.0), _clamp((-vd_fwd - 0.6) / 0.25, 0.0, 1.0)
            # a defensive slide tops out near 4 m/s; faster sideways travel is a run (slide steps at 5+ m/s
            # snapped the feet ~50 cm per frame)
            lat_t *= 1.0 - _clamp((speed - _SLIDE_MAX) / 0.8, 0.0, 1.0)
        else:
            vdir, vd_left, fwd_speed, lat_t, back_t = None, 0.0, 0.0, 0.0, 0.0
        self.latf, self.backf = lerp(self.latf, lat_t, min(dt * 8, 1.0)), lerp(self.backf, back_t, min(dt * 8, 1.0))
        latf, backf = self.latf, self.backf

        lib, mweights, v_walk, v_top = (_mocap.get_library() if USE_MOCAP and not self.procedural_only else None), None, None, None
        if lib is not None:
            vscale = math.sqrt(G * b.leg_len)
            v_walk, v_top = float(lib.speed[lib.i_walk]) * vscale, float(lib.speed[lib.fwd[-1]]) * vscale
            w_lat, w_back = (latf if lib.i_lat is not None else 0.0), (backf * (1.0 - (latf if lib.i_lat is not None else 0.0)) if lib.i_back is not None else 0.0)
            w_fwd, fw_w = 1.0 - w_lat - w_back, lib.forward_weights(speed / vscale)
            mweights = [(g_, w_ * w_fwd, False) for g_, w_ in fw_w if w_ * w_fwd > 1e-4]
            if speed > 0.3:
                self._latdir = lerp(self._latdir, 1.0 if vd_left > 0 else -1.0, min(dt * 10, 1.0))
            if w_lat > 1e-4:
                mweights.extend([(lib.i_lat, w_lat * 0.5 * (1 + self._latdir), False), (lib.i_lat, w_lat * 0.5 * (1 - self._latdir), True)])
            if w_back > 1e-4:
                mweights.append((lib.i_back, w_back, False))

        if lib is None or not MOCAP_TRUNK:
            loco_lean = 0.035 * max(fwd_speed, 0) + 0.015 * max(-fwd_speed, 0)
        else:
            fs_ = max(fwd_speed, 0.0)
            loco_lean = 0.035 * min(fs_, v_walk) + 0.012 * max(fs_ - v_top, 0.0) + 0.015 * max(-fwd_speed, 0)
            if speed > v_walk:
                loco_lean += w_fwd * sum(w_ * lib.lean_rel_of(g_, self.loco_variants) for g_, w_ in fw_w) * min((speed - v_walk) / 0.5, 1.0)
        acc_fwd = float(acc[0] * fwd[0] + acc[1] * fwd[1])
        if act.name in ("idle", "ready", "dribble", "dribble_protect", "defense", "deny"):
            fs_l = max(fwd_speed, 0.0)
            # Match real NBA forward torso lean (walk ~6.3 deg, jog ~8.8 deg, sprint ~12 deg, accel ~10+ deg)
            loco_lean += (0.048 * smooth(fs_l / 1.5) + 0.062 * smooth((fs_l - 1.5) / 3.5)) * self.vstyle["lean_mul"] * (1.0 - 0.5 * latf)
            loco_lean = _clamp(loco_lean + 0.028 * acc_fwd, -0.15, 0.42)
        else:
            loco_lean = _clamp(loco_lean + 0.02 * acc_fwd, -0.15, 0.35)
        rc_scale = smooth((speed - 0.8) / 1.1) if act.name in ("idle", "ready") else 1.0
        run_crouch = 0.012 * min(speed, 8) * rc_scale * (1.0 - 0.6 * latf) + (0.025 * latf + 0.02 * backf) * min(speed / 2.0, 1.0)
        crouch_t *= 1.0 - 0.75 * _clamp((speed - 2.0) / 3.0, 0.0, 1.0) * (1.0 - latf * (1.0 - _clamp((speed - 2.5) * 0.5, 0.0, 1.0)))

        brake = (min(speed / 3.0, 1.0) * max(0.0, 1.0 - abs(tn - (adef.catch or 0.5)) / 0.35)
                 if act.name in _RECEIVING and not airborne else 0.0)
        if not airborne and speed > 0.4 and act.name in ("idle", "ready", "defense", "deny", "closeout"):
            along = float(acc[0] * vdir[0] + acc[1] * vdir[1])
            across = math.hypot(float(acc[0]) - along * float(vdir[0]), float(acc[1]) - along * float(vdir[1]))
            brake = max(brake, smooth((max(-along, 0.65 * across) - 1.0) / 6.0) * smooth(speed / 2.4))
        if act.catch_impact is not None:
            contact, incoming = act.catch_impact
            age = max(0., t - contact)
            lean_t += 0.055 * float(incoming @ fwd) * (age / 0.08) * math.exp(1 - age / 0.08)
        response = 10 + 10 * scoop
        if act.name in ("defense", "deny"):
            response *= self.vstyle["cadence_mul"]
            crouch_t += 0.005 * self._noise(2, t) * (1 - smooth(speed / 1.5))
        a_s = min(dt * response, 1.0)
        self.crouch = lerp(self.crouch, crouch_t + 0.027 * brake + 0.030 * abs(crossover) + run_crouch + self.style["crouch_bias"], a_s)
        lean_step = (lean_t + loco_lean + self.style["lean_bias"] - self.lean) * a_s
        self.lean += _clamp(lean_step, -3.0 * dt, 3.0 * dt) if (act.name == "pickup" or self.lean > 0.45) else lean_step
        self.twist = lerp(self.twist, twist_t * (-1 if mirror else 1), a_s)
        self.lat_acc = lerp(self.lat_acc, _clamp(float(acc[0] * left[0] + acc[1] * left[1]), -8.0, 8.0), min(dt * 6, 1.0))
        still = 1.0 - _clamp(speed / 1.5, 0.0, 1.0)
        self.side_lean = lerp(self.side_lean, 0.022 * self.lat_acc * _clamp(speed * 0.5, 0.0, 1.0)
                              + still * 0.022 * self.style["sway"] * self._noise(0, t) + (0.35 if mirror else -0.35) * scoop, min(dt * 8, 1.0))
        if airborne:
            self._air_peak = max(self._air_peak, air) if self._was_air else air
        elif self._was_air:
            self._land_t, self._land_h, self._land_speed = t, self._air_peak, speed
        self._was_air = airborne
        impact = min(math.sqrt(self._land_h / 0.5), 1.5)
        carry = min(self._land_speed / 5.0, 1.0)
        xl = (t - self._land_t) / (0.075 + 0.020 * impact + 0.020 * carry)
        land_dip = (0.05 + 0.012 * carry) * impact * xl * math.exp(1 - xl) if 0 <= xl < 8 else 0.0
        return (air, airborne, hgt, ta, t_air, scoop, fwd_speed, lat_t, still, brake, a_s, land_dip, lib, mweights, v_walk, v_top)

    def _update_feet(self, t, dt, pos, vel, yaw, yaw_rate, speed, fwd, left, act, adef, tn, stance, controlled_steps, crossover, set_feet,
                     air, airborne, hgt, ta, t_air, lat_t, still, brake, land_dip, lib, mweights, v_walk, v_top):
        b, H, latf, backf = self.b, self.b.height, self.latf, self.backf
        stagger = 0.5 * self.style["rest_stagger"] * (1 - smooth(speed / 0.6)) if act.name in ("idle", "ready") else 0.0
        if self.feet is None:
            self._prev_pos, self._prev_air = None, 0.0
            self.feet = [dict(pos=(p0 := np.array([pos[0], pos[1], b.ankle_h]) + left * self._neutral_offset(stance, sgn, 0) + sgn * stagger * fwd),
                              yaw=yaw + sgn * 0.12, swing=False, start=p0.copy(), syaw=yaw, s=0.0, lift=0.0) for sgn in (1, -1)]

        step_freq = lerp(_pl_interp(speed, (0.0, 2.0, 4.0, 6.0, 8.0), (1.75, 2.6, 3.25, 3.85, 4.15)) * lerp(1.0, self.vstyle["cadence_mul"], smooth((speed - 5.5) / 1.5)), _clamp(2.4 + 0.75 * speed, 2.4, 5.0), latf) * (1.0 + 0.15 * backf)
        duty = lerp(_pl_interp(speed, (1.2, 3.8, 5.5, 7.5), (0.62, 0.50, 0.45, 0.42)), 0.54, latf)
        if controlled_steps:
            duty, step_freq = max(duty, 0.51 + 0.05 * abs(crossover)), step_freq + 0.36 * smooth(speed / 4.0) + 0.30 * abs(crossover)
        # Budget the planted half-stride from the available knee extension. A
        # fixed fraction of leg length overstrides badly in an upright jog.
        reach = b.leg_len * _clamp(math.sqrt(max(0.0, 2 * self.crouch + 0.045)), 0.40, 0.60)
        reach *= 1 - 0.15 * latf
        step_freq = max(step_freq, speed * duty / reach) + latf * min(1.5, 0.35 * speed)
        base_lift = _pl_interp(speed, (0.0, 2.0, 4.0, 6.0, 8.0), (0.05, 0.09, 0.16, 0.26, 0.34))
        lift_h = lerp(base_lift, min(base_lift, 0.07), latf) * (1.0 - 0.35 * backf)
        runf = _clamp((speed - 2.0) * 0.25, 0.0, 1.0) * (1.0 - latf) * (1.0 - backf)
        kick_pitch, strike = (0.30 + 0.55 * runf) * (1.0 - latf) * (1.0 - backf), lerp(lerp(-0.16 * _clamp(speed / 1.5, 0.0, 1.0), 0.0, latf), 0.22, backf)

        if speed > 1.0 and not airborne:
            travel, nominal_freq = vel / speed, step_freq
            for i, foot in enumerate(self.feet):
                local = (self.phase - 0.5 * i) % 1.0
                if not foot["swing"] and local >= 1 - duty:
                    offset = foot["pos"][:2] - pos - (1 - 2 * i) * b.hip_half * left[:2]
                    along, cross = offset @ travel, travel[0] * offset[1] - travel[1] * offset[0]
                    trail = math.sqrt(max((reach + 0.075) ** 2 - cross ** 2, 0))
                    step_freq = max(step_freq, min(_CATCHUP * nominal_freq, 2 * (1 - local) / max(dt, (along + trail) / speed)))

        # Do not run through a full recovery swing in a handful of ticks
        # while an initially upright runner is still loading the first step.
        if controlled_steps and speed <= 4.0:
            step_freq = min(step_freq, 7.5)
        stride_T = 2.0 / step_freq
        gathering = (adef.jump is not None and adef.stance == "one_foot" and not airborne
                     and act.t0 <= t < act.takeoff)
        if gathering:
            # one-foot finishes leave the floor from the foot opposite the finishing hand (the hand-side knee drives):
            # through the gather the cadence is steered so that at takeoff that foot is late in its stance and the
            # other one swinging (left to the gait rhythm, ~70% took off from the same-side foot or from both feet)
            # A takeoff foot that has just planted cannot stay down until a late takeoff (the leg runs out of reach and
            # the stride catch-up lifts it), so the plan may fit in one more quick step instead.
            i_to = int(bool(self.left_handed) ^ bool(act.mirror))
            n = max((act.takeoff - t) / stride_T, 1e-3)
            goal = 0.5 + TAKEOFF_SWING * (1.0 - duty)   # takeoff foot's phase with the drive foot that far into its swing
            d = (0.5 * i_to + goal - self.phase) % 1.0
            lo, hi = 0.5, lerp(2.6, 2.0, smooth(speed / 3.0))   # standing still, quick steps are easy
            if self._to_plan is None or self._to_plan[0] != act.t0:
                # first frame: the step count whose clamped rate lands the takeoff foot nearest the target phase
                def miss(c):
                    end = (self.phase + _clamp(c / n, lo, hi) * n - 0.5 * i_to) % 1.0
                    return abs(end - goal) + 0.04 * abs(_clamp(c / n, lo, hi) - 1.0)
                plan = min((d, d + 1.0), key=miss)
            else:
                plan = self._to_plan[1]
            d = min((d - 1.0, d, d + 1.0), key=lambda c: abs(c - plan))   # the same step count as last frame
            rate = lerp(1.0, _clamp(d / n, lo, hi), smooth((t - act.t0) / 0.08))
            stride_T /= rate
            self._to_plan = (act.t0, d - dt / stride_T)
        swing_T = (1 - duty) * stride_T
        any_swing = any(f["swing"] for f in self.feet)
        help_def = act.name == "defense" and getattr(self, "_help_side", False)
        relaxed_stand = ((stance in ("normal", "ready") and act.name in ("idle", "ready"))
                         or (help_def and speed < 0.34)) and self._accel_spd <= 0.15
        need = speed > (0.34 if (relaxed_stand and not any_swing) else 0.12) or any_swing or gathering
        settle = not airborne and not gathering and speed < 0.35 and stance in ("normal", "ready")
        cur_stagger = float((self.feet[0]["pos"][0] - self.feet[1]["pos"][0]) * fwd[0] +
                            (self.feet[0]["pos"][1] - self.feet[1]["pos"][1]) * fwd[1])
        # Only use tight settle threshold while establishing initial standing stagger (e.g. from parallel hold);
        # once staggered, keep a comfortable deadzone so small ball-tracking turns don't trigger standing chatter.
        stagger_off = bool(stagger) and abs(cur_stagger - 2.0 * stagger) > 0.025
        settle_thr = (0.022 if stagger_off else 0.080) if stagger else 0.045 * H
        largest_error, settle_foot = settle_thr, None
        for i, sgn in enumerate((1, -1)):
            off_lat = self._neutral_offset(stance, sgn, speed)
            fp = self.feet[i]["pos"]
            error = math.hypot(float(fp[0]) - float(pos[0] + left[0] * off_lat + sgn * stagger * fwd[0]),
                               float(fp[1]) - float(pos[1] + left[1] * off_lat + sgn * stagger * fwd[1]))
            if settle and error > largest_error and not (i == self._last_settle_foot and t < self._settle_cooldown_t):
                largest_error, settle_foot, need = error, i, True
            if error > (0.13 if relaxed_stand else 0.10) + (0.05 if stance == "wide" else 0) or abs(wrap_angle(self.feet[i]["yaw"] - yaw - sgn * 0.12)) > (0.60 if relaxed_stand else 0.50):
                need = True
        if act.name == "pump_fake" and speed < 0.12:
            need = any(f["swing"] for f in self.feet)
        if not airborne and any(f.get("air") for f in self.feet):
            self.phase = min(range(2), key=lambda i: float(self.feet[i]["pos"][:2] @ vel)) * 0.5
            for f in self.feet:
                f["s"] = 0.0
        pivot_step = None
        if need and not airborne:
            no_swing = not any(f["swing"] for f in self.feet)
            if set_feet and speed < 0.35 and not gathering and act.name != "pump_fake":
                # A stationary passer may step around the pivot without
                # lifting it. Start before the turning hips cross the shoes.
                turn = yaw + _clamp(yaw_rate * 0.15, -0.70, 0.70)
                span = self.feet[0]["pos"][:2] - self.feet[1]["pos"][:2]
                if no_swing and span @ (-math.sin(turn), math.cos(turn)) < 0.09:
                    pivot_step = 1 - self._pivot
                    self.phase = 0.5 * pivot_step
                    settle_foot = None
            if settle_foot is not None and no_swing:
                self.phase = settle_foot * 0.5
            if speed > 1.0 and lat_t > 0.5 and abs(yaw_rate) > 1.0 and no_swing:
                turn = yaw + _clamp(yaw_rate * 0.10, -0.5, 0.5)
                fd = self.feet[0]["pos"][:2] - self.feet[1]["pos"][:2]
                if float(fd[0]) * (-math.sin(turn)) + float(fd[1]) * math.cos(turn) < 0.045 * H:
                    self.phase = int(float(vel[0] * left[0] + vel[1] * left[1]) < 0) * 0.5
            self.phase = (self.phase + dt / stride_T) % 1.0
            if not gathering:
                for i, sgn in enumerate((1, -1)):
                    if self.feet[i]["swing"]:
                        continue
                    fp = self.feet[i]["pos"]
                    ox, oy = float(fp[0] - pos[0] - left[0] * sgn * b.hip_half), float(fp[1] - pos[1] - left[1] * sgn * b.hip_half)
                    trailing = float(vel[0]) * ox + float(vel[1]) * oy < -0.4
                    limit = min(0.58, FOOT_DRAG_LIMIT) if controlled_steps else FOOT_DRAG_LIMIT
                    distance = math.hypot(ox, oy)
                    if trailing and distance > min(limit * b.leg_len, reach + 0.095):
                        # Normally wait for the other shoe to pass mid-swing.
                        # In a sprint across the hips that can exhaust the
                        # stance leg first. Still give the shoe time to clear
                        # the floor so the legs cannot swap every substep.
                        other = self.feet[1 - i]
                        if other["swing"] and other["s"] < 0.55:
                            if t - other["lift_time"] < 0.03 or distance < 0.56 * b.leg_len:
                                continue
                        self.phase = i * 0.5 + dt / stride_T
                        break

        mo = None
        if lib is not None:
            if need and not airborne:
                adv = dt / stride_T
                error = (self.phase - (1.0 - duty) - (self.mocap_phase + adv) + 0.5) % 1.0 - 0.5
                self.mocap_phase += min(3.5 * dt, adv + _clamp(error, -0.7 * adv, 0.7 * adv))
            self._mw = lerp(self._mw, _clamp(speed / v_walk, 0.0, 1.0) if (need and not airborne) else 0.0, min(dt * 10, 1.0))
            if MOCAP_TRUNK:
                mo = lib.sample(mweights, self.mocap_phase, self.loco_variants) - lib.sample_mean(mweights, self.loco_variants)
            self._maw = lerp(self._maw, 1.0 if adef.loop else 0.0, min(dt * 20, 1.0))

        for i, sgn in enumerate((1, -1)):
            f, local = self.feet[i], (self.phase - 0.5 * i) % 1.0
            f["just_planted"] = False
            locked = set_feet and speed < 0.35 and not gathering and i != pivot_step
            in_swing = need and not airborne and local < (1 - duty) and not (not f["swing"] and (local >= 0.5 or (settle and self.feet[1 - i]["swing"]) or locked))
            if in_swing and not f["swing"]:
                f.update(swing=True, lift_time=t, start=f["pos"].copy(), syaw=f["yaw"], l0=f["lift"], s=0.0)
            if f["swing"] and not airborne:
                s = min(local / max(1 - duty, 1e-3), 1.0) if in_swing else 1.0
                rem, stance_lead = (1 - s) * swing_T, min(duty * stride_T * 0.5, reach / max(speed, 1e-6))
                plant_yaw = yaw + _clamp(yaw_rate * rem, -0.7, 0.7)
                plant_left = np.array([-math.sin(plant_yaw), math.cos(plant_yaw), 0.0])
                tgt = (np.array([pos[0], pos[1], b.ankle_h]) + np.array([vel[0], vel[1], 0.0]) * (rem + stance_lead * (1.0 - 0.2 * latf - 0.3 * brake))
                       + plant_left * self._neutral_offset(stance, sgn, speed)
                       + (sgn * stagger * np.array([plant_left[1], -plant_left[0], 0.0]) if stagger else 0.0))
                tgt[:2] += 0.5 * self._step_acc * min(rem + stance_lead, 0.14) ** 2 * smooth(speed / 1.5)
                if f.get("s", 0) > 0.74 and s >= f["s"] and "tgt" in f:
                    tgt, plant_yaw = f["tgt"], f["plant_yaw"]
                f["plant_yaw"] = plant_yaw
                of = self.feet[1 - i]
                other = of.get("tgt", of["pos"]) if of["swing"] else of["pos"]
                if (d_lat := sgn * float((tgt - other) @ plant_left)) < 0.075 * H:
                    tgt = tgt + plant_left * sgn * (0.075 * H - d_lat)
                f["tgt"], move_yaw, l0 = tgt, plant_yaw + sgn * 0.12, f.get("l0", 0.0)
                d_sw = math.hypot(float(tgt[0] - f["start"][0]), float(tgt[1] - f["start"][1]))
                sw_scale = _clamp(d_sw / 0.38, 0.15, 1.0) if speed < 1.2 else 1.0
                speed_lift = _clamp(0.18 + 0.82 * speed / max(v_walk or 1.35, 0.5), 0.18, 1.0)
                lift_scale = speed_lift * sw_scale
                f["sw_scale"] = lift_scale
                if lib is None or not MOCAP_LEGS:
                    ss, pz_sw = smooth(s ** (1.0 + 0.2 * runf)), b.ankle_h + lift_h * lift_scale * math.sin(math.pi * s ** lerp(1.0, 0.66, runf))
                    f["lift"] = (lerp(l0, kick_pitch, smooth(s / 0.3)) if s < 0.3 else lerp(kick_pitch, strike, smooth((s - 0.3) / 0.5))) * lift_scale
                else:
                    m_h, m_x, m_p = lib.swing(mweights, s, self.loco_variants)
                    e_ = smooth(min(s, 1.0 - s) / 0.15)
                    ss = m_x * e_ + (1.0 - e_) * (1.0 if s > 0.5 else 0.0)
                    pz_sw = b.ankle_h + max(m_h * b.leg_len * lift_scale * self.mstyle["kick"], 0.0)
                    f["lift"] = (m_p * lift_scale + (l0 - lib.swing(mweights, 0.0, self.loco_variants)[2] * lift_scale) * (1.0 - smooth(s / 0.25))
                                 + (strike * lift_scale - lib.swing(mweights, 1.0, self.loco_variants)[2] * lift_scale) * smooth((s - 0.7) / 0.3))
                p = f["start"] + (tgt - f["start"]) * ss
                width = sgn * float((p - of["pos"]) @ left)
                p[:2] += left[:2] * (sgn * max(0.0, 0.065 * H - width) * smooth(s / 0.20))
                if controlled_steps:
                    pz_sw = b.ankle_h + (pz_sw - b.ankle_h) * (0.82 - 0.22 * abs(crossover))
                p[2] = b.ankle_h + (pz_sw - b.ankle_h) * lerp(1.0, smooth((1.0 - s) / 0.28), runf)
                if lib is not None and MOCAP_LEGS:
                    f["clr"] = max(min(0.05, 0.45 * d_sw * min(ss, 1.0 - ss)),
                                   _clamp((speed - 1.5) * 0.5, 0.0, 1.0) * (0.045 * smooth(s / 0.12) if s < 0.5 else 0.02 + 0.03 * smooth((1.0 - s) / 0.12)))
                if self._prev_pos is not None and dt > 0:
                    dpel = np.array([pos[0] - self._prev_pos[0], pos[1] - self._prev_pos[1], 0.0])
                    dr = (p - f["pos"]) - dpel
                    if (dn := float(np.linalg.norm(dr))) > (lim := 9.5 * dt):
                        p = f["pos"] + dpel + dr * (lim / dn)
                nyaw = _clamp_foot_yaw(yaw, f["syaw"] + wrap_angle(move_yaw - f["syaw"]) * ss)
                if self._prev_pos is not None and dt > 0:
                    nyaw = _clamp_foot_yaw(yaw, f["yaw"] + _clamp(wrap_angle(nyaw - f["yaw"]), -8.5 * dt, 8.5 * dt))
                f["pos"], f["s"], f["yaw"] = p, s, nyaw
                if s >= 1.0 or not in_swing:
                    f["swing"], f["pos"][2], f["strike"] = False, b.ankle_h, f["lift"]
                    f["just_planted"] = True
                    if settle:
                        self._last_settle_foot, self._settle_cooldown_t = i, t + 0.40
            elif need and not airborne:
                st_prog = (local - (1 - duty)) / max(duty, 1e-3)
                f["strike"] = f.get("strike", 0.0) * max(1.0 - dt * 14, 0.0)
                f["lift"] = 0.39 * smooth((st_prog - 0.55) / 0.45) * min(speed / 3, 1) * (1.0 - 0.6 * max(latf, backf)) + f["strike"]
                turn = wrap_angle(yaw + sgn * 0.12 - f["yaw"])
                if abs(wrap_angle(yaw - f["yaw"])) > 0.55 or (speed < 0.65 and abs(turn) > 0.20 and self.feet[1 - i]["swing"]):
                    old = f["yaw"]
                    f["yaw"] = _clamp_foot_yaw(yaw, old + turn * min(1.0, 8.0 * dt))
                    f["pos"][:2] += b.foot_fwd * np.array([math.cos(old) - math.cos(f["yaw"]), math.sin(old) - math.sin(f["yaw"])])
                    f["lift"] = max(f["lift"], min(abs(turn), 0.18))
            else:
                f["strike"], f["lift"] = 0.0, f["lift"] * 0.8

        if airborne:
            for i, sgn in enumerate((1, -1)):
                f, landing = self.feet[i], smooth((t_air - ta) / 0.12)
                hang = np.array([pos[0], pos[1], 0]) + left * sgn * (b.hip_half + 0.02) + fwd * sgn * self.tuck_asym
                hang[2] = air + b.ankle_h + (0.10 + 0.05 * math.sin(math.pi * min(air / hgt, 1))) * 0.3 * landing
                drive = (sgn < 0) != (self.left_handed ^ self.flight.mirror)
                if A[self.flight.name].stance == "one_foot" or self.flight.flyby_offset is not None:
                    k_air = math.sin(math.pi * min(air / hgt, 1.0) * 0.5)
                    hang = hang + (fwd * 0.16 * H * k_air + _Z * (0.13 * H * k_air) if drive else -fwd * 0.05 * H * k_air)
                elif hgt >= 0.50:
                    fold, stride = math.sin(math.pi * ta / t_air) ** 2, (1.0 if self.flight.name in DUNKS else 0.55)
                    hang += fwd * H * fold * stride * (0.10 if drive else -0.16)
                    hang[2] += H * fold * (0.17 if drive else 0.12) * (0.55 + 0.45 * stride)
                elif self.flight.fadeaway and drive:
                    split = smooth(ta / (0.62 * t_air))
                    hang += split * H * 0.17 * fwd
                    hang[2] += split * H * 0.075 * landing
                f["yaw"] = _clamp_foot_yaw(yaw, f["yaw"] + wrap_angle(yaw + 0.12 * sgn - f["yaw"]) * min(dt * 9, 1))
                old_p = f["pos"]
                dpel = np.array([pos[0] - self._prev_pos[0], pos[1] - self._prev_pos[1], air - self._prev_air]) if self._prev_pos is not None else np.zeros(3)
                base_p = old_p + dpel
                new_p = lerp(base_p, hang, min(dt * 16, 1))
                new_p[2] = lerp(hang[2], new_p[2], landing)
                if self._prev_pos is not None and dt > 0:
                    dr = new_p - base_p
                    lim = (6.5 if not f.get("air") else 11.5) * dt
                    if (dn := float(np.linalg.norm(dr))) > lim:
                        new_p = base_p + dr * (lim / dn)
                f["pos"], f["lift"], f["swing"], f["air"] = new_p, lerp(f["lift"], 0.5 * landing, min(dt * 10, 1)), False, True
        else:
            for f in self.feet:
                if f.get("air"):
                    f["pos"][2], f["air"] = b.ankle_h, False

        breath = math.sin(2 * math.pi * self.breath_f * t + self._np[1][0])
        stand_ext = lerp(0.985, 0.996, smooth((1.5 - speed) / 0.9)) if (act.name in ("idle", "ready") and not airborne) else 0.985
        base_h = b.hip_h * stand_ext - (self.crouch + land_dip) * H + 0.003 * breath
        bob = (float(mo[_mocap.CH["bob"]]) * b.leg_len * self._mw * self.mstyle["bob"] * (1.0 - 0.5 * _clamp((speed - v_top) / 2.5, 0.0, 1.0)) if mo is not None
               else (-0.018 * min(speed, 7) / 7 * 2 * (0.5 + 0.5 * math.cos(4 * math.pi * self.phase)) if need and not airborne else 0.0))
        pz = max(base_h + bob + air, 0.62) if act.name == "pickup" else base_h + bob + air
        # Extend through the last planted frame, then fold the knees as the
        # airborne pose takes over. Leave the ballistic apex and release alone.
        push_time = PUSH_OFF_T if adef.stance == "one_foot" else 0.16
        pushing = adef.jump is not None and not airborne and act.takeoff - push_time <= t <= act.takeoff + 0.02
        pz_pre, self._push_comp = pz, 0.0
        if pushing:
            push = smooth((t - act.takeoff + push_time) / push_time)
            pz += self.crouch * H * push
            if adef.stance != "one_foot":
                for foot in self.feet:
                    if not foot["swing"]:
                        foot["lift"] = max(foot["lift"], 0.18 * push * push)
                pz += 0.032 * push * push
        elif airborne and self.flight is act:
            off = self._push_dz * (1.0 - smooth(ta / (0.5 * t_air)))
            pz += off
            if adef.release is not None:
                # the arms take up what is left of the extra height by the release, so the ball leaves from the same
                # spot as without the push-off (pinning the hips there instead stalled them in mid-air)
                self._push_comp = off * smooth(ta / max(act.t0 + adef.release * adef.duration / act.speed - act.takeoff, 0.04))
        load = np.zeros(2)
        for i, foot in enumerate(self.feet):
            support = self.feet[1 - i]
            if foot["swing"] and not support["swing"] and not airborne:
                mul = (0.24 if controlled_steps else 0.11) * math.sin(math.pi * foot["s"]) * max(latf, still, float(controlled_steps))
                load[:] = _clamp(float(support["pos"][0] - pos[0]), -0.18, 0.18) * mul, _clamp(float(support["pos"][1] - pos[1]), -0.18, 0.18) * mul
        if act.name == "ready":
            load += left[:2] * (0.012 * H * still * self._noise(0, t) + self.vstyle["hip_shift"] * H * still * 0.5)
        elif act.name in ("defense", "deny") and not airborne:
            load += left[:2] * still * H * (0.012 * self._noise(0, t) + 0.002 * self.lat_acc)
        elif act.name == "idle" and not airborne and speed < 0.35:
            load += left[:2] * (self.vstyle["hip_shift"] * H * smooth((0.35 - speed) / 0.25))
        self.support_shift += (load - self.support_shift) * min(1.0, 12 * dt)
        hip_center = pos[:2] + self.support_shift
        if not airborne:
            maxlen_sq = (b.leg_len * stand_ext) ** 2
            for i, sgn in enumerate((1, -1)):
                foot = self.feet[i]
                ankle = self._foot_pose(foot)
                delta = ankle[:2] - (hip_center + left[:2] * sgn * b.hip_half)
                dist = _norm2(delta)
                # Shorten the free leg's reach before it can pull the whole
                # torso down. Once the sole is loaded, keep its pivot fixed.
                if foot["swing"] or foot.get("just_planted"):
                    limit = math.sqrt(max(0.04, maxlen_sq - max(0., pz - ankle[2] - 0.015) ** 2))
                    if dist > limit:
                        foot["pos"][:2] -= delta * (1.0 - limit / dist)
                        dist = limit
                pz = min(pz, ankle[2] + math.sqrt(max(0.04, maxlen_sq - dist * dist)))
            self._push_dz = max(pz - pz_pre, 0.0) if pushing else 0.0
        seated = smooth(tn / 0.34) * (1 - smooth((tn - 0.58) / 0.42)) if act.name == "charge_fall" else 0.0
        self._prev_pos, self._prev_air = np.array([pos[0], pos[1]], float), air
        return np.array([hip_center[0], hip_center[1], lerp(pz, 0.18, seated) if seated else pz]), stride_T, need, mo, breath, seated

    def _update_arms(self, t, dt, pos, vel, yaw, R, fwd, left, root, act, adef, tn, k0, k1, w, kv,
                     mirror, speed, fwd_speed, still, scoop, stride_T, need, ball_world, neighbors, lib):
        b, H, ball, out_ball = self.b, self.b.height, None, None
        previous = self._bw_prev
        if ball_world is None:
            self._dribble_flex = 0.
        bspec, b0, b1, aim = kv("ball", None), k0.get("ball"), k1.get("ball"), act.aim
        if act.name == "running_catch" and aim is not None and tn < adef.catch:
            rem = max(0., (adef.catch - tn) * adef.duration / act.speed - dt)
            aim = aim - np.r_[vel * rem * smooth(rem / 0.10), 0.]
        if act.name in _RECEIVING and aim is not None and tn >= adef.catch:
            if self.catch_anchor is None or self.catch_anchor[0] != act.t0:
                self.catch_anchor = (act.t0, R.T @ (aim - root))
            aim = root + R @ self.catch_anchor[1]
        if aim is not None and (bi := self._interp_aim(b0, b1, w, np.asarray(aim, float), root, yaw, mirror)) is not None:
            ball = bi
        elif isinstance(bspec, str) and bspec == "aim" and aim is not None:
            ball = np.asarray(aim, float)
        elif _num(bspec):
            if adef.loop:
                bspec = np.asarray(bspec, float) + 0.008 * np.array([self._noise(2, t), self._noise(3, t), self._noise(4, t)])
            ball = self._body_to_world(root, yaw, bspec, mirror)
        if act.lob_target is not None and ball is not None:
            ball = lerp(ball, act.lob_target, smooth((tn - 0.28) / 0.20) * (1 - smooth((tn - 0.58) / 0.10)))

        dur_a, gather = adef.duration / act.speed, None
        deadline = next((act.t0 + ev * dur_a for ev in (adef.catch, adef.release) if ev is not None and not adef.loop and t < act.t0 + ev * dur_a - 1e-6), None)
        if ball is not None:
            if self._bw_prev is not None:
                last_t, last_ball, hand, settle = self._bw_prev
                if 0 < (age := t - last_t) < settle:
                    ball, gather = lerp(root + R @ last_ball, ball, smooth(age / settle)), (hand, smooth(age / 0.12))
            if act.catch_impact is not None:
                age = max(0.0, t - act.catch_impact[0])
                ball = ball + act.catch_impact[1] * age * math.exp(-age / 0.075)
            prior = self._bw_prev[1] if (self._bw_prev is not None and t - self._bw_prev[0] < 1.5 * dt + 1e-9) else None
            if prior is None and (self.bli.tl is None or t - self.bli.last > 1.5 * dt + 1e-9):
                self._ball_new_t = t
            ball = root + R @ self.bli.step(R.T @ (ball - root), t, dt, prior=prior, thr=0.10, maxd=1.2, deadline=deadline)
        if ball_world is not None:
            self._bw_prev = (t, R.T @ (np.asarray(ball_world, float) - root), "l" if mirror else "r", 0.12 + 0.14 * min(1., speed / 5))
        holding = adef.holds_ball[0] <= tn < adef.holds_ball[1] or (adef.loop and adef.holds_ball[1] > 0)
        if holding and ball is not None:
            out_ball = ball
        if ball_world is not None and ball is None:
            ball = np.asarray(ball_world, float)

        _, _, _, rw_d, lw_d, hoh_mode = self._action_var(act)
        wrists, hand_dirs, spec_kind, grip_offset, soft, r_ball = {}, {}, {}, {}, {}, 0.12
        roll_off = smooth(np.clip(1 - (adef.release - tn) * dur_a / 0.11, 0, 1)) if act.name in _SHOT_ROLL else 0.0
        under_ball = np.array([0, 0, r_ball + 0.01]) + fwd * (0.10 + roll_off * b.hand)
        for side, key, sgn in (("r", "rw", -1), ("l", "lw", 1)):
            hand_key = key if not mirror else ("lw" if key == "rw" else "rw")
            spec, h0, h1 = kv(hand_key, None), k0.get(hand_key), k1.get(hand_key)
            if act.aim is not None and (wi := self._interp_aim(h0, h1, w, aim - fwd * 0.05 + left * sgn * 0.08, root, yaw, mirror)) is not None:
                wrists[side], spec_kind[side] = wi, "aim"
                if (w > 0.5) == (isinstance(h1, str) and h1 == "aim"):
                    hand_dirs[side] = unit(aim - root)
                continue
            if isinstance(spec, str):
                spec_kind[side] = spec
                if spec in ("ball", "ball1") and ball is not None:
                    under = w if (h0 == "ball" and h1 == "ball1") else (1 - w if (h0 == "ball1" and h1 == "ball") else float(spec == "ball1"))
                    flank = left * sgn * (r_ball + 0.014) - fwd * 0.11 - _Z * 0.03
                    if act.name in DUNKS:
                        push = left * sgn * (0.10 if act.lob_target is not None else 0.105) - fwd * (0.11 if act.lob_target is not None else 0.18) - _Z * (0.11 if act.lob_target is not None else 0.045)
                        flank = lerp(flank, push, smooth((tn - 0.48) / 0.16))
                    cupped = fwd * 0.74 - left * sgn * 0.20 + _Z * 0.57
                    raised = smooth(((float(ball[2]) - float(root[2])) / H - 0.30) / 0.20)   # ball above the shoulders
                    # A two-hand hold below the chest has the palms on the sides of the ball and the fingers down
                    # (Studio33 jab-step / triple-threat clips; the forearms stay within ~30 deg of thumb-up). The
                    # fingers-forward-up grip there put the wrists under and behind the ball.
                    low = smooth((0.08 - (float(ball[2]) - float(root[2])) / H) / 0.12) if act.name in _LOW_GRIP else 0.0
                    if low > 0:
                        low_d = unit(fwd * 0.35 - left * sgn * 0.25 - _Z * 0.90)
                        flank = lerp(flank, left * sgn * (r_ball + 0.014) - low_d * (0.45 * b.hand), low)
                        cupped = lerp(unit(cupped), low_d, low)
                    if scoop:
                        down = unit(fwd * 0.20 - left * sgn * 0.38 - _Z)
                        flank, cupped = lerp(flank, left * sgn * 0.055 + _Z * 0.105 - down * b.hand, scoop), lerp(cupped, down, scoop)
                    if act.name in _OVERHAND_FINISH:
                        # Shooting hand behind and a little under the ball (~37 deg below its centre), fingers up,
                        # palm toward the rim; the waiter-tray grip (palm straight under) is for finger rolls.
                        low = _OVERHAND_FINISH[act.name]
                        d_one = unit(_Z * 0.9 + fwd * 0.45)
                        one = unit(-fwd * 0.80 - _Z * low) * (r_ball + 0.022) - d_one * (0.45 * b.hand)
                    else:
                        d_one, one = fwd + _Z * 0.12, -under_ball
                        if act.name in _FINGERS_UP:
                            up_d = unit(_Z * 0.9 - fwd * 0.05)
                            up_one = unit(-fwd * 0.80 - _Z * 0.60) * (r_ball + 0.022) - up_d * (0.45 * b.hand)
                            d_one, one = lerp(unit(d_one), up_d, raised), lerp(one, up_one, raised)
                    grip_offset[side], direction = lerp(flank, one, under), unit(lerp(cupped, d_one, under))
                    if act.name in _PALM_ROLL:
                        grip_offset[side] = lerp(grip_offset[side], unit(-_Z - fwd * (0.32 * roll_off)) * r_ball - direction * b.hand, under)
                    if gather is not None and side == gather[0]:
                        palm = grip_offset[side] + direction * b.hand
                        direction = unit(lerp(unit(fwd - 0.18 * _Z), direction, gather[1]))
                        grip_offset[side] = unit(lerp(_Z, unit(palm), gather[1])) * lerp(r_ball, np.linalg.norm(palm), gather[1]) - direction * b.hand
                    wrists[side], hand_dirs[side] = ball + grip_offset[side], direction
                elif spec == "dribble" and ball_world is not None:
                    bw, low_drib = np.asarray(ball_world, float), act.name in ("dribble_protect", "spin_move")
                    rest_z, band = (0.33 if low_drib else 0.38) * H, 0.035 * H
                    dz = bw[2] + r_ball - rest_z
                    hz = rest_z + (max(dz, 0) if abs(dz) >= band else (dz + band) ** 2 / (4 * band))
                    xy = lerp(pos[:2] + 0.26 * fwd[:2] + sgn * 0.21 * left[:2], bw[:2], smooth((bw[2] / H - 0.20) / ((0.32 if low_drib else 0.47) - 0.20)))
                    # Flex on the downward push and open the wrist again for
                    # the returning ball. The palm stays on its contact path.
                    descending = previous is not None and t - previous[0] < 1.5 * dt and bw[2] - root[2] < previous[1][2]
                    follow = smooth((0.47 - bw[2] / H) / 0.16) if descending else 0.
                    self._dribble_flex = lerp(self._dribble_flex, follow, min(1., dt * 18))
                    hand_dirs[side] = unit(fwd - _Z * (0.42 + 0.44 * self._dribble_flex))
                    wrists[side] = np.r_[xy, hz] - hand_dirs[side] * b.hand
                elif spec == "aim" and act.aim is not None:
                    wrists[side], hand_dirs[side] = aim - fwd * 0.05 + left * sgn * 0.08, unit(aim - root)
                continue
            if spec is not None:
                spec = np.asarray(spec, float)
                if adef.loop:
                    c0 = 5 if side == "r" else 8
                    spec = spec + 0.012 * np.array([self._noise(c0, t), self._noise(c0 + 1, t), self._noise(c0 + 2, t)])
                if act.name == "ready":
                    spec = spec + sgn * self.style["ready_hands"] * np.array([0.55, 0., 1.])
                else:
                    spec = spec + (lw_d if side == "l" else rw_d)
                    if act.name == "defense" and self._help_w > 0.01:
                        spec = spec + self._help_w * np.array([-0.03, 0.0, -0.055])
                wrists[side] = self._body_to_world(root, yaw, spec, mirror)
                if neighbors is not None and len(neighbors) and act.name in ("defense", "deny", "dribble"):
                    gap = np.linalg.norm(neighbors - wrists[side][:2], axis=1).min()
                    tuck = (0.15, sgn * 0.13, 0.15) if act.name == "dribble" else (0.10, sgn * 0.12, 0.12)
                    wrists[side] = lerp(wrists[side], self._body_to_world(root, yaw, tuck, False), smooth(np.clip((0.99 - gap) / 0.46, 0, 1)))
                if adef.catch is None or act.name == "rebound":
                    soft[side] = 30.0
                if (d := k1.get(hand_key + "_dir") if w > 0.5 else k0.get(hand_key + "_dir")) is not None:
                    dv = np.asarray(d, float)
                    hand_dirs[side] = R @ (dv * np.array([1, -1, 1]) if mirror else dv)

        swing_amp = _clamp(speed / 6.0, 0.0, 1.0) * 0.22 * self.style["arm_swing"] * (1.0 - 0.7 * self.latf)
        free, mfree = [], {}
        free_om = CATCH_ARM_OM if (CATCH_ARM_OM and adef.catch is not None and not adef.loop) else 16.0
        use_m = lib is not None and MOCAP_ARMS and self._mw * self._maw > 0.02
        run_arms = smooth((fwd_speed - 1.6) / 1.2) * (1.0 - self.latf) if act.name in ("ready", "defense") else 0.0
        omega = 2 * math.pi / stride_T
        spring_lead = math.atan2(1.7 * free_om * omega, free_om ** 2 - omega ** 2)
        hoh_on = act.name == "idle" and speed < 0.25 and not run_arms and hoh_mode > 0
        for idx_s, (side, sgn, ph0) in enumerate((("l", 1, 0.0), ("r", -1, 0.5))):
            tgt_hoh = 1.0 if (hoh_on and ((hoh_mode & (1 << idx_s)) != 0)) else 0.0
            self._hoh_w[idx_s] = lerp(self._hoh_w[idx_s], tgt_hoh, min(dt * 3.5, 1.0))
            if side in wrists and not run_arms:
                continue
            sw = (math.cos(2 * math.pi * (self.phase - ph0 - 0.04) + spring_lead) if need else 0.0) * (1.0 - self._maw if use_m else 1.0)
            bend = _clamp((speed - 1.0) * 0.22, 0.0, 1.0) * (1.0 - self._maw if use_m else 1.0)
            fw_, bk_, c0 = max(sw, 0.0), max(-sw, 0.0), (5 if side == "r" else 8)
            rest_x = 0.03 + 0.022 * (abs(self.mstyle["arm_asym"]) + max(0.0, sgn * self.style["ready_hands"]))
            rest_z = -0.055 + 0.28 * sgn * self.style["ready_hands"]
            v = np.array([rest_x + swing_amp * sw + 0.09 * bend, sgn * (0.95 * b.shoulder_half / H - 0.015 * bend - 0.20 * swing_amp * fw_ + 0.06 * swing_amp * bk_),
                          rest_z + 0.15 * bend + swing_amp * (0.55 * fw_ + 0.25 * bk_)]) + still * 0.010 * np.array([self._noise(c0, t), self._noise(c0 + 1, t), 0.5 * self._noise(c0 + 2, t)])
            if self._hoh_w[idx_s] > 0.01:
                hoh_v = np.array([0.055, sgn * (b.hip_half / H + 0.055), 0.015])
                v = lerp(v, hoh_v, smooth(self._hoh_w[idx_s]))
            if side in wrists:
                stance_wrist = R.T @ (wrists.pop(side) - root) / H
                v = stance_wrist if use_m else lerp(stance_wrist, v, run_arms)
                soft.pop(side, None)
            free.append((side, sgn))
            if use_m:
                mfree[side] = v * H
            else:
                wrists[side], soft[side] = self._body_to_world(root, yaw, v, False), free_om

        for side in ("l", "r"):
            if (st := self.wr.get(side)) is None:
                continue
            if side in wrists and side not in soft:
                on_held, is_drib = holding and spec_kind.get(side) in ("ball", "ball1") and t - self._ball_new_t < 0.3, spec_kind.get(side) == "dribble"
                wl = self.wri[side].step(R.T @ (wrists[side] - root), t, dt, prior=st["p"], prior_v=st["v"], maxd=1.6, deadline=deadline,
                                         cap=0.16 if on_held else None, binding="dribble" if is_drib else None, thr=np.inf if is_drib else 0.08)
                wrists[side] = root + R @ wl
            elif side in soft:
                tgt_l = R.T @ (wrists[side] - root)
                if _norm3(tgt_l - st["p"]) < 3.0:
                    om = soft[side]
                    st["v"] = (st["v"] + om * om * dt * (tgt_l - st["p"])) / (1 + 2 * 0.85 * om * dt + om * om * dt * dt)
                    if (vn := _norm3(st["v"])) > 7.0:
                        st["v"] *= 7.0 / vn
                    st["p"] = st["p"] + st["v"] * dt
                    wrists[side] = root + R @ st["p"]
        return out_ball, wrists, hand_dirs, spec_kind, grip_offset, soft, free, mfree, run_arms, gather

    # ------------------------------------------------------------------ main update
    def update(self, t, dt, pos, vel, yaw, act: ActionState, ball_world=None, neighbors=None, crossover=0.0, set_feet=False):
        """Returns (joints[NJ,3], ball_in_hands_world or None, info dict)."""
        b, H = self.b, self.b.height
        pos = pos if isinstance(pos, np.ndarray) and pos.dtype == np.float64 else np.asarray(pos, float)
        vel = vel if isinstance(vel, np.ndarray) and vel.dtype == np.float64 else np.asarray(vel, float)
        speed = _norm2(vel)
        if act.name == "jump_shot":
            act.shot = self.shot
        adef, tn, mirror = act.definition, act.tn(t), bool(self.left_handed) ^ bool(act.mirror)
        controlled_steps = act.name in DRIBBLES or act.name in ("running_catch", "euro_step")
        stance = "handling" if act.name in ("dribble", "running_catch") else adef.stance
        R = rot_z(yaw)
        fwd, left, initial_pose = R[:, 0], R[:, 1], self.feet is None
        yaw_rate = wrap_angle(yaw - self.prev_yaw) / max(dt, 1e-6) if (self.prev_yaw is not None and not initial_pose) else 0.0
        self.prev_yaw = yaw

        ki, ku = _keys_at(adef, tn)
        k0, k1, w = adef.keys[ki][1], adef.keys[min(ki + 1, len(adef.keys) - 1)][1], smooth(ku)
        kv = lambda key, default: _key_value(adef, ki, ku, key, default)

        (air, airborne, hgt, ta, t_air, scoop, fwd_speed, lat_t, still, brake, a_s, land_dip, lib, mweights, v_walk, v_top) = (
            self._update_torso(t, dt, vel, speed, fwd, left, act, adef, tn, kv, mirror, crossover, initial_pose))
        root, stride_T, need, mo, breath, seated = self._update_feet(
            t, dt, pos, vel, yaw, yaw_rate, speed, fwd, left, act, adef, tn, stance, controlled_steps, crossover, set_feet,
            air, airborne, hgt, ta, t_air, lat_t, still, brake, land_dip, lib, mweights, v_walk, v_top)
        out_ball, wrists, hand_dirs, spec_kind, grip_offset, soft, free, mfree, run_arms, gather = self._update_arms(
            t, dt, pos, vel, yaw, R, fwd, left, root - _Z * self._push_comp, act, adef, tn, k0, k1, w, kv, mirror, speed, fwd_speed,
            still, scoop, stride_T, need, ball_world, neighbors, lib)

        if act.look_at is not None:
            dx, dy, dz = float(act.look_at[0] - root[0]), float(act.look_at[1] - root[1]), float(act.look_at[2] - (root[2] + 0.45 * H))
            relative = wrap_angle(math.atan2(dy, dx) - (yaw + self.twist))
            head_yaw, head_pitch = _clamp(relative, -1.2, 1.2), _clamp(math.atan2(dz, math.hypot(dx, dy)), -0.6, 0.40)
            if not any("twist" in key for _, key in adef.keys):
                self.twist = lerp(self.twist, _clamp(head_yaw * 0.35, -0.5, 0.5), a_s * 0.5)
            head_yaw *= 0.75 * smooth((math.pi - abs(relative)) / (math.pi - 2.4))
        else:
            head_yaw, head_pitch = 0.07 * self._noise(11, t), 0.04 * self._noise(10, t)

        if mo is not None:
            C_, mw = _mocap.CH, self._mw
            g_vec = np.array([float(mo[C_["pelvis_rot"]]) * mw, float(mo[C_["twist"]]) * mw * self.mstyle["twist"], float(mo[C_["side_lean"]]) * mw * self.style["sway"]])
        else:
            g_amp = math.radians(_pl_interp(speed, (0.0, 2.0, 7.0), (0.0, 3.5, 6.5))) * (1.0 - self.latf) if need and not airborne else 0.0
            g_roll = -math.radians(_pl_interp(speed, (0.0, 2.0, 7.0), (0.0, 2.0, 3.5))) * self.style["sway"] * math.sin(2 * math.pi * self.phase) if need and not airborne else 0.0
            g_vec = np.array([g_amp * math.cos(2 * math.pi * self.phase), -1.7 * g_amp * math.cos(2 * math.pi * (self.phase - 0.03)), g_roll])
        self._g = lerp(getattr(self, "_g", np.zeros(3)), g_vec, min(dt * 18, 1.0))
        pelvis_rot, gait_twist, gait_roll = self._g + np.array([-0.10, 0.18, 0.055]) * crossover
        lean_out = self.lean + 0.006 * breath + (float(mo[C_["lean"]]) * mw if mo is not None else 0.0)
        if mo is not None:
            if act.look_at is None:
                head_yaw += float(mo[C_["head_yaw"]]) * mw * self.mstyle["head"]
            head_pitch += float(mo[C_["head_pitch"]]) * mw * self.mstyle["head"]
        head_pitch = _clamp(head_pitch + 0.8 * self.lean, -0.7, 0.50)
        if initial_pose:
            self.head_yaw, self.head_pitch = head_yaw, head_pitch
        else:
            follow, h_lim = 1 - math.exp(-12 * dt), 6.5 * dt
            self.head_yaw += _clamp((head_yaw - self.head_yaw) * follow, -h_lim, h_lim)
            self.head_pitch += _clamp((head_pitch - self.head_pitch) * follow, -h_lim, h_lim)

        chest_twist, roll = self.twist + gait_twist + still * 0.035 * self._noise(1, t), self.side_lean + gait_roll
        cl, cr, tilt, a = math.cos(lean_out), math.cos(roll), math.sin(lean_out) * math.sin(roll), chest_twist + self.head_yaw
        bearing = yaw + math.atan2(cl * math.sin(a) + tilt * math.cos(a), cr * math.cos(a))
        if not initial_pose and self.head_bearing is not None and abs(step := wrap_angle(bearing - self.head_bearing)) > 9.8 * dt:
            bearing = self.head_bearing + math.copysign(9.8 * dt, step)
            rel = bearing - yaw
            self.head_yaw = wrap_angle(math.atan2(cr * math.sin(rel) - tilt * math.cos(rel), cl * math.cos(rel)) - chest_twist)
        self.head_bearing = bearing

        pp = PoseParams(root=root, yaw=yaw, lean=lean_out, twist=chest_twist, pelvis_rot=float(pelvis_rot),
                        head_yaw=self.head_yaw, head_pitch=self.head_pitch, side_lean=roll,
                        l_ankle=self._foot_pose(self.feet[0]), r_ankle=self._foot_pose(self.feet[1]),
                        l_foot_yaw=self.feet[0]["yaw"], r_foot_yaw=self.feet[1]["yaw"],
                        l_heel_lift=self.feet[0]["lift"], r_heel_lift=self.feet[1]["lift"],
                        l_wrist=wrists.get("l"), r_wrist=wrists.get("r"), l_hand_dir=hand_dirs.get("l"), r_hand_dir=hand_dirs.get("r"))
        if act.name == "charge_fall":
            pp.seated = seated
            for sd, sign in _SIDES:
                setattr(pp, f"{sd}_ankle", lerp(getattr(pp, f"{sd}_ankle"), np.r_[pos, b.ankle_h] + fwd * (0.32 * H) + left * sign * (b.hip_half + 0.035), seated))
                setattr(pp, f"{sd}_heel_lift", (1 - seated) * getattr(pp, f"{sd}_heel_lift"))
        joints = assemble(b, pp)

        if act.name in _POCKET_IK or act.name in _CATCH_IK:
            for sd, sign in _SIDES:
                sh, el, wr = (J[f"{sd}_{p}"] for p in ("shoulder", "elbow", "wrist"))
                pole = fwd * 0.40 + left * sign * (0.14 if (act.name in _POCKET_IK and (sd == "l") == mirror) else 0.42) - _Z
                joints[el], _ = arm_ik(joints[sh], joints[wr], b.upper_arm, b.forearm, pole)
        if act.name == "hands_on_knees":
            for sd in ("l", "r"):
                kn = joints[J[f"{sd}_knee"]]
                wt = kn + unit(joints[J[f"{sd}_hip"]] - kn) * (0.75 * b.hand) + _Z * 0.045
                setattr(pp, f"{sd}_wrist", wt)
                setattr(pp, f"{sd}_hand_dir", unit(kn + _Z * 0.03 - wt))
            joints = assemble(b, pp)
        if act.name == "idle" and (self._hoh_w[0] > 0.05 or self._hoh_w[1] > 0.05):
            for idx_s, (sd, sign) in enumerate(_SIDES):
                hw = smooth(self._hoh_w[idx_s])
                if hw > 0.05:
                    sh, el, wr = (J[f"{sd}_{p}"] for p in ("shoulder", "elbow", "wrist"))
                    cur_pole = unit(joints[el] - joints[sh])
                    hoh_pole = unit(left * sign * 0.55 - fwd * 0.35 - _Z * 0.75)
                    joints[el], _ = arm_ik(joints[sh], joints[wr], b.upper_arm, b.forearm, unit(lerp(cur_pole, hoh_pole, hw)))
        if mfree:
            self._mocap_arms(lib, mweights, mfree, joints, root, R, t, dt, speed, v_top, run_arms if act.name in ("ready", "defense") else 1.0, act.name)
        for side, sgn in free:
            wr, elb = joints[J[f"{side}_wrist"]], joints[J[f"{side}_elbow"]]
            joints[J[f"{side}_hand"]] = wr + unit(unit(wr - elb) + 0.35 * (fwd * 0.5 - left * sgn * 0.5)) * b.hand

        # Prevent non-contact wrists from collapsing into the shoulder (elbow flexion > ~129 deg)
        min_sw = 0.43 * (b.upper_arm + b.forearm)
        bref = out_ball if out_ball is not None else ball_world
        for side in ("l", "r"):
            sh, el, wr, hd = (J[f"{side}_{k}"] for k in ("shoulder", "elbow", "wrist", "hand"))
            if spec_kind.get(side) in ("dribble", "aim"):
                continue
            if bref is not None and _norm3(joints[hd] - bref) < 0.25:
                continue
            dv = joints[wr] - joints[sh]
            dsw = _norm3(dv)
            if dsw < min_sw:
                dir_w = dv / dsw if dsw > 1e-4 else fwd
                new_wr = joints[sh] + dir_w * min_sw
                old_hand = joints[hd] - joints[wr]
                joints[el], joints[wr] = arm_ik(joints[sh], new_wr, b.upper_arm, b.forearm, joints[el] - joints[sh])
                joints[hd] = joints[wr] + old_hand

        for side in ("l", "r"):
            wrist, palm = J[f"{side}_wrist"], J[f"{side}_hand"]
            pl, st, fingers = R.T @ (joints[wrist] - root), self.wr.get(side), R.T @ (joints[palm] - joints[wrist])
            reaching = adef.catch is not None or act.name == "free_throw" or spec_kind.get(side) == "aim"
            if st is not None and not initial_pose:
                w_step, f_step = pl - st["actual"], fingers - st["fingers"]
                travel = max(_norm3(w_step), _norm3(w_step + f_step))
                limit = (6.5 if reaching else 8.0 if side in mfree else 12.0) * dt
                if travel > limit:
                    wt, sh, el = limit / travel, J[f"{side}_shoulder"], J[f"{side}_elbow"]
                    joints[el], joints[wrist] = arm_ik(joints[sh], root + R @ (st["actual"] + wt * w_step), b.upper_arm, b.forearm, joints[el] - joints[sh])
                    fingers = b.hand * unit(st["fingers"] + wt * f_step)
                    joints[palm], pl = joints[wrist] + R @ fingers, R.T @ (joints[wrist] - root)
            if st is None:
                self.wr[side] = dict(p=pl, v=np.zeros(3))
            elif side in soft:
                st["p"] = pl if _norm3(pl - st["p"]) > 0.05 else st["p"]
            else:
                st["v"], st["p"] = _clamp3((pl - st["p"]) / max(dt, 1e-6), 6.0), pl
            self.wr[side]["actual"], self.wr[side]["fingers"] = pl, fingers

        if out_ball is not None:
            ball_hands = [sd for sd, sp in spec_kind.items() if sp in ("ball", "ball1")]
            two = [sd for sd in ball_hands if spec_kind[sd] == "ball"]
            if gather is not None and gather[0] in ball_hands:
                out_ball = joints[J[f"{gather[0]}_wrist"]] - grip_offset[gather[0]]
            elif len(two) == 2:
                est = [joints[J[f"{sd}_wrist"]] - grip_offset[sd] for sd in two]
                wts = [1.0 / ((float(np.linalg.norm(self.wri[sd].off)) * self.wri[sd]._w(t) if abs(self.wri[sd].last - t) < 1e-9 else 0.0) + 0.01) ** 2 for sd in two]
                out_ball = (est[0] * wts[0] + est[1] * wts[1]) / (wts[0] + wts[1])
            elif ball_hands:
                sd = ([x for x in ball_hands if spec_kind[x] == "ball1"] or ball_hands)[0]
                out_ball = joints[J[f"{sd}_wrist"]] - grip_offset[sd]
        return joints, out_ball, dict(airborne=airborne, air=air, gait_phase=self.phase, stepping=need, tn=tn, yaw_rate=yaw_rate)
