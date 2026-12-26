"""Upper-body posture, gaze, arm swing and defensive reach targets."""

import numpy as np

from .anatomy import UP, norm, smooth, unit
from .gait import blur, rate, runs
from .timeline import HZ, J


def _torso(rig, p, f, left, gait, hands, focus, defender, ready, sway, shots=(), ball=None):
    h = rig.height
    speed = norm(gait.velocity)
    # Cap the transient acceleration before filtering. A reversal in the
    # path can otherwise flip the capped lean between ticks at a gather.
    accel = blur(np.clip(rate(gait.velocity), -6., 6.), 36)
    yaw = -.108*np.sin(2*np.pi*gait.cycle)*gait.drive
    yaw *= 1-.85*blur(hands.any(axis=1).astype(float), 32)
    ahead = np.cos(yaw[:, None])*f + np.sin(yaw[:, None])*left
    lean = .05 + .05*ready + defender*(.3-.2*ready)
    lean += .018*np.minimum(speed, 6.) + .13*gait.load
    tilt = lean[:, None]*ahead + .024*accel
    tilt += .031*sway[:, None]*left
    up = unit(UP + tilt)
    across = unit(np.cross(up, ahead))
    pelvis = p[:, J["pelvis"]]
    spine = pelvis + .105*h*unit(UP + .8*tilt)
    chest = spine + .165*h*up
    shoulders = chest + .016*h*up
    neck = chest + .071*h*unit(UP + .6*tilt)
    head = neck + .064*h*unit(UP + .2*tilt)
    view = focus-head
    lateral, along = (view*left).sum(1), (view*f).sum(1)
    # Behind the shoulders a target ceases to guide gaze. Fade the turn
    # to neutral instead of flipping between opposite yaw limits at ±pi.
    angle = np.arctan2(lateral, along)
    yaw = np.clip(angle, -1.1, 1.1)*smooth((np.pi-abs(angle))/.9)
    pitch = np.clip(np.arctan2(view[:, 2], np.hypot(lateral, along)), -.62, .54)
    # Filter angles, not distances. One distant rim sample must not pull
    # attention faster than a nearby ball. The window bounds a complete
    # 2.2 radian neck turn to <450 degrees per second at 120 Hz.
    angles = np.column_stack((yaw, pitch))
    width = 35
    pad = np.pad(angles, ((width//2, width//2), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, width, axis=0)
    turn, pitch = np.hsplit(blur(windows.mean(axis=-1), 12), 2)
    gaze = np.cos(turn)*f + np.sin(turn)*left
    ear = np.cross(UP, gaze)
    nose = np.cos(pitch)*gaze + np.sin(pitch)*UP
    crown = np.cross(nose, ear)
    for name, point in (("spine", spine), ("chest", chest), ("neck", neck),
                        ("head", head), ("head_top", head + .062*h*crown),
                        ("nose", head + .061*h*nose)):
        p[:, J[name]] = point
    for prefix, sign in (("l_", 1), ("r_", -1)):
        p[:, J[prefix+"shoulder"]] = shoulders + .108*h*sign*across
        p[:, J[prefix+"ear"]] = head + .043*h*sign*ear
        p[:, J[prefix+"eye"]] = head + h*(.048*nose + .013*crown + sign*.017*ear)


def _arm_intent(rig, p, f, left, gait, ball, hands, jump, defender, shots=()):
    """Yield each free palm target before the approach and contact solve."""
    contest = np.zeros(len(p))
    if defender.any():
        # Smooth the perceived ball position and delay the response. Track
        # a fast bounce with the arm instead of mirroring each collision.
        seen = blur(ball, 54)[np.maximum(0, np.arange(len(p))-8)]
        relative = seen-p[:, J["chest"]]
        distance = norm(relative[:, :2])
        nearby = smooth((4.5-distance)/3.4)
        front = smooth(((relative*f).sum(1)+.15)/.6)
        threat = nearby*front
        lift = smooth((relative[:, 2]+.4)/.95)
        for a, b in runs(jump > 0):
            # Anticipate the contest from the last plant, then bring both
            # arms back into the defensive stance during the landing.
            ticks = np.arange(len(p))
            contest = np.maximum(contest, smooth((ticks-a+23)/40)*smooth((b+24-ticks)/40))
    h = rig.height
    for i, prefix in enumerate(("l_", "r_")):
        sign = 1-2*i
        outward = sign*left
        shoulder = p[:, J[prefix+"shoulder"]]
        swing = sign*np.sin(2*np.pi*gait.cycle)*gait.drive
        stride = gait.drive[:, None]
        free = (.09+.054*stride+.13*swing[:, None])*f + .043*outward
        free -= (.305-.105*stride-.056*swing[:, None])*UP
        if defender.any():
            # The ball-side hand follows the gathering dribble. Keep the
            # far hand wider to deny the passing lane. Recover both arms
            # toward a relaxed running position when the ball moves away.
            near_hand = smooth(.5 + (relative*outward).sum(1)/1.4)
            # Integrate the reach cue over the last tenth of a second.
            # A fast pass can cross the forward reach boundary in three
            # ticks, but the defender still has to lower the whole arm.
            cue = threat*near_hand
            window = HZ//10
            pressure = np.convolve(np.pad(cue, (window-1, 0), mode="edge"),
                                   np.full(window, 1./window), mode="valid")
            lateral = .152 + .075*nearby - .098*pressure
            stretch = .124 + .074*pressure + .04*swing
            height = -.196 + .066*nearby + .205*pressure*lift + .03*swing
            guard = stretch[:, None]*f + lateral[:, None]*outward + height[:, None]*UP
            # Reach up into the passing lane. A ball already behind the
            # defender should not rotate either arm through its socket.
            aim = unit(ball-shoulder)
            front = np.maximum(0., (aim*f).sum(axis=1, keepdims=True))
            high = unit(.88*UP + (.19+.58*front)*f + .25*outward + .09*aim)
            guard += contest[:, None]*(.36*high-guard)
            free += defender[:, None]*(guard-free)
        yield prefix, outward, swing, shoulder + h*free
