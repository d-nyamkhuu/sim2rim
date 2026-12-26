"""Fit one player's preview skeleton over a candidate route and contact schedule."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .anatomy import UP, Rig, axes, limb, norm, smooth, unit, xyz
from .gait import blur, rate, runs, steps
from .timeline import HZ, J, JOINTS


@dataclass
class Motion:
    joints: np.ndarray
    feet: np.ndarray
    reach: np.ndarray
    stretch: np.ndarray
    support: np.ndarray


def _swing_reach(hip, ankle, ground, span):
    """Ease a free leg into extension before solving its knee angle.

    A target passing out of reach during a cut can drive the knee into
    hard extension for several ticks. Leave room for flexion on the free
    leg and taper that reserve to zero at each ground contact.
    """
    delta = ankle - hip
    ticks = np.arange(len(ground))
    duration = .075*HZ
    previous = np.maximum.accumulate(np.where(ground, ticks, -duration))
    following = np.minimum.accumulate(np.where(ground, ticks, len(ticks)+duration)[::-1])[::-1]
    swing = smooth(np.minimum(ticks-previous, following-ticks)/duration)
    # Equal leg segments at 6 to 26 degrees of flexion give this reach.
    # A quadratic transition matches both velocity and position at the
    # two joins, leaving already-bent legs and all planted targets intact.
    excess = norm(delta)/span - np.cos(np.deg2rad(3.+10.*swing))
    margin = .035*swing
    ramp = np.clip(.5*(excess+margin), 0., margin)
    shorten = ramp**2/np.maximum(margin, 1.e-9) + np.maximum(0., excess-margin)
    shorten[ground] = 0.
    return ankle - unit(delta, -UP)*(shorten*span)[:, None]


def _lower(rig, p, root, f, left, jump, gait, defender, ready, breath):
    h = rig.height
    bob = np.cos(4*np.pi*gait.cycle)*gait.drive
    # Keep officials and inactive players upright. Ball handlers settle
    # into a ready stance, while defenders sit lower over a wider base.
    depth = .009 + .023*ready + .011*bob + .0015*breath
    depth += defender*(.102-.075*ready)
    depth += (.072-.026*defender)*gait.load
    pelvis = root.copy()
    pelvis[:, 2] = rig.hip + jump - h*depth
    # Interpolate between the loaded stance and the airborne arc. At the
    # floor boundary match the vertical speed of the first/last flight
    # interval, without moving any airborne samples or changing takeoff time.
    for start, stop in runs(jump > 0):
        pelvis[start:stop, 2] = rig.hip + jump[start:stop]
        for k, sign in ((start-1, -1), (stop, 1)):
            if not 0 <= k < len(p):
                continue
            distance = np.arange(15)
            ix = k+sign*distance
            ix = ix[(ix >= 0) & (ix < len(p))]
            ix = ix[jump[ix] == 0]
            u = abs(ix-k)/14
            tangent = jump[k-sign]*14
            loaded = max(h*depth[ix[-1]], tangent/3)
            pelvis[ix, 2] = rig.hip - loaded*smooth(u) - tangent*u*(1-u)**2
    offset = .053*h*left[:, None]*np.array([1., -1.])[None, :, None]
    # The lower of the two feasible hip heights bounds the pelvis. Smooth
    # the adjustment in both directions without crossing the stance limit.
    lateral = norm((pelvis[:, None]+offset-gait.ankle)[:, :, :2])
    bound = gait.ankle[:, :, 2] + np.sqrt(np.maximum(0, (.487*h)**2-lateral**2))
    ceiling = np.min(np.where(gait.feet, bound, np.inf), axis=1)
    nominal = pelvis[:, 2].copy()
    capped = np.minimum(nominal, np.maximum(.36*h, ceiling))
    # A long final step may require lowering the root before touchdown
    # and taking time to extend again after the toe leaves the floor.
    drop = nominal-capped
    envelope = np.pad(drop, 16)
    ramps = smooth(1-abs(np.arange(-16, 17))/16)
    anticipate = (np.lib.stride_tricks.sliding_window_view(envelope, 33)*ramps).max(1)
    pelvis[:, 2] = np.where(jump > 0, nominal, np.minimum(capped, nominal-blur(anticipate, 6)))
    p[:, J["pelvis"]] = pelvis
    stretch = np.empty((len(p), 2))
    for i, prefix in enumerate(("l_", "r_")):
        hip = pelvis + offset[:, i]
        pole = f + (1-2*i)*(.14 + .18*defender[:, None])*left
        target = _swing_reach(hip, gait.ankle[:, i], gait.feet[:, i], sum(rig.leg))
        knee, ankle, error = limb(hip, target, pole, *rig.leg, (6, 146))
        # A free shoe follows the solved ankle. Report any failure to put
        # a supporting shoe at its prescribed contact instead of stretching.
        shift = ankle - gait.ankle[:, i]
        stretch[:, i] = error*gait.feet[:, i]
        for name, point in (("hip", hip), ("knee", knee), ("ankle", ankle),
                            ("heel", gait.heel[:, i]+shift), ("toe", gait.toe[:, i]+shift)):
            p[:, J[prefix+name]] = point
    return stretch


def _torso(rig, p, f, left, gait, hands, focus, defender, ready, sway):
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


def _cue(palm, shoulder, goal, active, ball, h):
    """Approach a moving catch and follow a release before the arm settles."""
    if not active.any():
        return
    rest = palm.copy()
    palm[active] = goal[active]
    for a, b in runs(~active):
        # Each free interval can only see its two adjacent contacts. Short
        # gaps use complementary Hermite weights in shoulder-relative space.
        gap = b-a+1 if a and b < len(palm) else np.inf
        for k, direction, duration in ((a-1, 1, .36), (b, -1, .26)):
            if k < 0 or k == len(palm):
                continue
            window = min(gap, HZ*duration)
            steps = np.arange(1, min(b-a, int(window))+1)
            ticks = k + direction*steps
            offset = goal[k]-shoulder[k]
            if direction > 0:
                launch = ball[min(k+4, b, len(ball)-1)] - ball[k]
                if norm(launch) > .025:
                    follow = .108*h*unit(launch)*smooth(gap/(HZ*.26))
                    offset = offset + follow*smooth(steps[:, None]/(HZ*.09))
            weight = 1-smooth(steps[:, None]/window)
            palm[ticks] += weight*(shoulder[ticks]+offset-rest[ticks])


def _wrist_flexion(active, ball, palm, shoulder, swing, defender, rig):
    """Load the wrist under a shot and flex into the release, in degrees."""
    neutral = 5. + 4.*swing + 4.*defender
    if not active.any():
        return neutral
    # A high supporting hand cocks back. A hand on top of a bounce pushes
    # through the ball. Smooth the load across entry to each grip.
    radial = np.clip((palm[:, 2]-ball[:, 2])/.12, -1, 1)
    load = blur(active*(25.*radial-4.), 24)
    snap = np.zeros(len(active))
    for _, end in runs(active):
        if end == len(active):
            continue
        delta = ball[min(end+3, len(ball)-1)] - ball[end-1]
        if norm(delta) < .035:
            continue
        ticks = np.arange(end, min(end+30, len(ball)))
        dt = ticks-end+1
        amount = 42. if delta[2] > .05 else 20.
        snap[ticks] = amount*smooth(dt/12)*smooth((30-dt)/15)
    # Let an extended arm straighten its wrist to make a distant catch.
    distance = norm(palm-shoulder)
    spare = smooth((.369*rig.height-distance)/(.045*rig.height))
    desired = (neutral+load)*spare + snap

    # At a compact gather the wrist must fold before the elbow can hit
    # its flexion limit. With the elbow at 146 degrees, the wrist lies
    # on a sphere about the shoulder. The hand completes a triangle with
    # that radius and the requested palm distance.
    upper, lower, hand = rig.arm
    limit = np.radians(146.)
    wrist = np.sqrt(upper**2 + lower**2 + 2*upper*lower*np.cos(limit))
    base = np.arctan2(upper*np.sin(limit), lower+upper*np.cos(limit))
    cosine = (distance**2-wrist**2-hand**2)/(2*wrist*hand)
    bound = np.maximum(-54., np.degrees(base-np.arccos(np.clip(cosine, -1., 1.))))
    # Start the fold before contact and unwind into the release, limiting
    # the additional wrist rotation to six degrees per tick.
    fold = np.where(active, np.maximum(0., desired-bound), 0.)
    if np.any(fold):
        ticks = np.arange(len(fold))*6.
        before = np.maximum.accumulate(fold+ticks)-ticks
        after = np.maximum.accumulate((fold-ticks)[::-1])[::-1]+ticks
        desired -= np.maximum(before, after)
    return np.maximum(-54., desired)


def _articulated_arm(shoulder, palm, pole, lengths, flexion):
    """Reduce the wrist and forearm to a single chord, then recover the
    wrist on the bend plane. Compensate elbow limits for the chord angle.
    """
    upper, lower, hand = lengths
    angle = np.deg2rad(flexion)
    chord = np.sqrt(lower**2 + hand**2 + 2*lower*hand*np.cos(angle))
    delta = np.arcsin(hand*np.sin(angle)/chord)
    offset = np.degrees(delta)
    limits = (np.maximum(3., 7.-offset), 146.-offset)
    elbow, palm, error = limb(shoulder, palm, pole, upper, chord, limits)
    axis = unit(palm-elbow)
    bend = unit(np.cross(axis, np.cross(shoulder-elbow, axis)))
    wrist = elbow + lower*(np.cos(delta[:, None])*axis + np.sin(delta[:, None])*bend)
    return elbow, wrist, palm, error


def _clear_ball(desired, palm, wrist, ball, radius, active, outward, height):
    """Move a palm target around the ball and report whether to refit the arm."""
    # A palm is a surface point. The wrist is a joint centre inside the skin.
    dp = np.where(active, 0., radius-norm(palm-ball))
    dw = radius+.016*height-norm(wrist-ball)
    # Only surface grips may slide. Arbitrary fixed targets keep their
    # original reach errors even if another tick needs an adjustment.
    fixed = active & (abs(norm(desired-ball)-radius) > 1.e-5)
    depth = np.where(fixed, 0., np.maximum(dp, dw))
    if depth.max() <= .0005:
        return False
    # Use one separating normal per crossing. Steering away from the ball
    # independently at each tick can flip direction as it passes the hand.
    for a, b in runs(depth > .0005):
        t = a + depth[a:b].argmax()
        point = wrist[t] if dw[t] >= dp[t] else palm[t]
        shift = unit(point-ball[t], outward[t])*depth[t]
        ticks = np.arange(max(0, a-10), min(len(palm), b+10))
        weight = smooth(1.-abs(ticks-np.clip(ticks, a, b-1))/11.)
        desired[ticks] += (weight*~fixed[ticks])[:, None]*shift
    # Slide a supporting hand along the sphere, preserving the grip.
    grip = active & ~fixed
    surface = ball[grip] + radius*unit(desired[grip]-ball[grip], outward[grip])
    # A brief swat has to meet the ball without a one-tick lunge.
    # Carry the surface correction into the approach and follow-through.
    correction = np.zeros_like(desired)
    correction[grip] = surface-desired[grip]
    desired[grip] = surface
    isolated = grip & ~np.r_[False, active[:-1]] & ~np.r_[active[1:], False]
    for t in np.flatnonzero(isolated & (norm(correction) > .001)):
        for step in (-1, 1):
            ticks = t + step*np.arange(1, 11)
            ticks = ticks[(ticks >= 0) & (ticks < len(active))]
            ticks = ticks[~np.maximum.accumulate(active[ticks])]
            desired[ticks] += smooth(1.-abs(ticks-t)/11.)[:, None]*correction[t]
            ray = desired[ticks]-ball[ticks]
            desired[ticks] += np.maximum(0., radius-norm(ray))[:, None]*unit(ray, outward[ticks])
    return True


def _reach_arm(rig, shoulder, palm, f, left, outward, ball, active, swing, defender, ball_radius):
    h = rig.height
    desired = palm.copy()
    for attempt in range(5):
        direction = unit(desired-shoulder)
        # The elbow moves backward as the hand drops and forward on a
        # high finish. Keep lateral space between elbow and rib cage.
        pole = np.cross(left, direction) + .48*outward
        # A rearward reach passes outside the rib cage. Continuing the
        # forward bend plane behind the hip lifts the elbow above the
        # shoulder, even with the hand dribbling below the waist.
        back = smooth(-((desired-shoulder)*f).sum(1)/(.31*h)) * smooth(-direction[:, 2]/.28)
        pole += back[:, None]*(1.2*outward - 1.3*UP)
        flex = _wrist_flexion(active, ball, desired, shoulder, swing, defender, rig)
        elbow, wrist, palm, error = _articulated_arm(shoulder, desired, pole, rig.arm, flex)

        if ball_radius is None or attempt == 4:
            break
        if not _clear_ball(desired, palm, wrist, ball, ball_radius, active, outward, h):
            break
    return elbow, wrist, palm, error


def _arms(rig, p, f, left, gait, ball, hands, targets, jump, defender, ball_radius):
    reach = np.empty((len(p), 2))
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
        palm = shoulder + h*free
        goal = ball + (ball_radius or .12)*unit(outward - .53*f - .25*UP) if targets is None else targets[:, i]
        active = hands[:, i]
        _cue(palm, shoulder, goal, active, ball, h)
        elbow, wrist, palm, error = _reach_arm(rig, shoulder, palm, f, left, outward, ball, active,
                                               swing, defender, ball_radius)
        for name, point in (("elbow", elbow), ("wrist", wrist), ("hand", palm)):
            p[:, J[prefix+name]] = point
        reach[:, i] = error*active
    return reach


def _balance(p, feet):
    """Horizontal COM proxy distance outside the two-shoe support capsule.

    This is a ranking cost, not a static-balance constraint on running.
    """
    com = .52*p[:, J["pelvis"]] + .34*p[:, J["chest"]] + .14*p[:, J["head"]]
    shoes = .65*p[:, [J["l_heel"], J["r_heel"]]] + .35*p[:, [J["l_toe"], J["r_toe"]]]
    a = np.where(feet[:, :1], shoes[:, 0], shoes[:, 1])[:, :2]
    b = np.where(feet[:, 1:], shoes[:, 1], shoes[:, 0])[:, :2]
    ab, ac = b-a, com[:, :2]-a
    fraction = np.clip((ac*ab).sum(1)/np.maximum((ab*ab).sum(1), 1e-9), 0, 1)
    return np.maximum(0, norm(ac-ab*fraction[:, None])-.09)*feet.any(axis=1)


def solve(height, xy, facing, ball, hands, *, jump=None, phase=0., cadence=1.,
          defender=False, feet=None, targets=None, side=1, focus=None, ball_radius=None):
    """Solve a T-tick candidate. All arrays use metres and left/right order.

    XY is the pelvis path, facing is a horizontal forward vector, jump is
    positive airborne height above standing. Optional targets are world-space
    palm points [T,2,3]. With ball_radius given, an active target may slide
    on the ball to give the wrist room. Reach and stretch are residuals
    in metres after fitting those contacts.
    Defender is a scalar or a [T] blend between attacking and guarding.
    The caller owns acceptance and the ball. No motion inputs are modified.
    """
    rig = Rig(height)
    if ball_radius is not None and (not isinstance(ball_radius, Real) or isinstance(ball_radius, bool)
                                    or not np.isfinite(ball_radius) or ball_radius <= 0.):
        raise ValueError("Expected positive finite ball radius")
    n = len(xy)
    for name, value in (("phase", phase), ("cadence", cadence)):
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(float(value)):
            raise ValueError(f"Expected a finite scalar for {name}")
    if n == 0 or side not in (-1, 1) or cadence <= 0:
        raise ValueError("Expected at least one tick, side ±1 and positive cadence")
    def track(value, shape, dtype=float):
        value = np.asarray(value, dtype=dtype)
        if value.shape != (n, *shape) or not np.isfinite(value).all():
            raise ValueError(f"Expected a finite {(n, *shape)} track")
        return value

    if np.ndim(defender) == 0:
        defender = np.full(n, float(defender))
    defender = track(defender, ())
    if np.any((defender < 0) | (defender > 1)):
        raise ValueError("Defensive stance strength must be in [0, 1]")
    root = xyz(track(xy, (2,)))
    f, left = axes(track(facing, (2,)))
    ball = track(ball, (3,))
    hands = track(hands, (2,), bool)
    focus = ball if focus is None else track(focus, (3,))
    jump = np.zeros(n) if jump is None else track(jump, ())
    if feet is not None:
        feet = track(feet, (2,), bool)
    if targets is not None:
        targets = track(targets, (2, 3))
    gait = steps(rig, root, f, left, jump, phase, cadence, defender, feet, side, ball)
    p = np.empty((n, len(JOINTS), 3))
    # Anticipate short hand contacts and keep a stable stance across
    # dribble gaps. Breathing and weight shifts fade out during movement.
    active = np.pad(hands.any(1) | (jump > 0), 44)
    nearby = np.lib.stride_tricks.sliding_window_view(active, 89).any(1)
    ready = np.maximum(gait.drive, blur(nearby.astype(float), 48))
    rhythm = 2*np.pi*(phase + np.arange(n)*cadence/HZ*.34)
    breath = (1-ready)*np.sin(rhythm)
    sway = (1-ready)*np.sin(.76*rhythm+phase)
    stretch = _lower(rig, p, root, f, left, jump, gait, defender, ready, breath)
    _torso(rig, p, f, left, gait, hands, focus, defender, ready, sway)
    reach = _arms(rig, p, f, left, gait, ball, hands, targets, jump, defender, ball_radius)
    return Motion(p, gait.feet, reach, stretch, _balance(p, gait.feet))
