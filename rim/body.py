"""Fit one player's preview skeleton over a candidate route and contact schedule."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import shooting
from .anatomy import UP, Rig, axes, limb, norm, smooth, unit, xyz
from .impulse import elevation
from .gait import blur, relocate, runs, steps
from .timeline import HZ, J, JOINTS
from .upper import RECEIVE_TICKS, _arm_intent, _marking, _torso, receptions


FOLD_TICKS = RECEIVE_TICKS+16
# Radians per second about the shoulder-to-palm line. A half turn takes a
# seventh of a second and adds under 8 m/s at the elbow of a tall player.
SWIVEL_RATE = 22.


@dataclass
class Motion:
    joints: np.ndarray
    feet: np.ndarray
    reach: np.ndarray
    stretch: np.ndarray
    support: np.ndarray


def _swing_reach(hip, ankle, ground, span, flight=0.):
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
    # A ballistic jump already has a prescribed knee angle. Leave the
    # extension reserve for ground strides and their recovery.
    swing *= 1. - flight
    # Equal leg segments at 6 to 26 degrees of flexion give this reach.
    # A quadratic transition matches both velocity and position at the
    # two joins, leaving already-bent legs and all planted targets intact.
    excess = norm(delta)/span - np.cos(np.deg2rad(3.+10.*swing))
    margin = .035*swing
    ramp = np.clip(.5*(excess+margin), 0., margin)
    shorten = ramp**2/np.maximum(margin, 1.e-9) + np.maximum(0., excess-margin)
    shorten[ground] = 0.
    return ankle - unit(delta, -UP)*(shorten*span)[:, None]


def _lower(rig, p, root, f, left, jump, gait, defender, ready, breath, shots=()):
    h = rig.height
    bob = np.cos(4*np.pi*gait.cycle)*gait.drive
    # Keep officials and inactive players upright. Ball handlers settle
    # into a ready stance, while defenders sit lower over a wider base.
    depth = .009 + .023*ready + .011*bob + .0015*breath
    depth += defender*(.102-.075*ready)
    # Absorb the slide over a bent support leg. A small lateral step
    # should not pop the hips upward as the feet draw together.
    depth += gait.slide*(.036-.014*defender-.008*bob)
    # A stationary wing can sit into a catch or stand taller to watch a
    # shot. Keep the existing press stance for a defender on the ball.
    depth += gait.free*(1.-defender)*(.011+.012*gait.settle)*(1.-.7*ready)
    depth += .023*abs(gait.split)
    pelvis = root.copy()
    pelvis[:, 2] = elevation(rig, jump, depth, gait, shots)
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
    flight = np.maximum.reduce((gait.in_flight, gait.push, gait.landing))
    for i, prefix in enumerate(("l_", "r_")):
        hip = pelvis + offset[:, i]
        pole = f + (1-2*i)*(.14 + .18*defender[:, None])*left
        target = _swing_reach(hip, gait.ankle[:, i], gait.feet[:, i], sum(rig.leg), flight)
        knee, ankle, error = limb(hip, target, pole, *rig.leg, (6, 146))
        # A free shoe follows the solved ankle. Report any failure to put
        # a supporting shoe at its prescribed contact instead of stretching.
        shift = ankle - gait.ankle[:, i]
        stretch[:, i] = error*gait.feet[:, i]
        for name, point in (("hip", hip), ("knee", knee), ("ankle", ankle),
                            ("heel", gait.heel[:, i]+shift), ("toe", gait.toe[:, i]+shift)):
            p[:, J[prefix+name]] = point
    return stretch


def _cue(palm, shoulder, goal, active, ball, h, receive, outward, forward):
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
            prepare = direction < 0 and receive[k]
            window = min(gap, RECEIVE_TICKS if prepare else HZ*duration)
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
            if prepare:
                # Present open hands early, then travel down with a
                # descending pass before the palms settle onto the ball.
                drop = ball[max(0, k-10), 2]-ball[k, 2]
                lift = .11*smooth(drop/(.19*h))
                # An overhead catch may already require full reach.
                # Taper the extra arc before the elbow straightens.
                lift *= smooth((.15*h-offset[2])/(.15*h))
                spare = .35*h-norm(palm[ticks]-shoulder[ticks])
                ready = smooth(steps/20)*smooth((window-steps)/36)
                ready *= smooth(spare/(.16*h))
                # Sweep the far palm around the chest to the opposite
                # side of the ball.
                arc = .11*smooth((-offset @ outward[k]/h-.13)/.12)
                palm[ticks] += ready[:, None]*h*(.044*outward[ticks]+lift*UP+arc*forward[ticks])


def _wrist_flexion(active, ball, palm, shoulder, swing, defender, rig, finish):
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
    if finish is not None:
        angle, weight, _ = finish
        desired += weight*(angle-desired)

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


def _steady_pole(direction, pole):
    """Bound how fast an elbow can swing around the line from shoulder to palm.

    When an arm sweeps past its own pole the bend plane turns over, throwing
    the elbow across the shoulder in one or two ticks. Measure the swivel in a
    frame carried along with the arm, then spread an excessive turn over the
    ticks on both sides. The palm keeps its exact path, and so does the elbow
    wherever it already moves slowly enough.
    """
    radial = pole - direction*(pole*direction).sum(1)[:, None]
    fallback = np.cross(direction, np.eye(3)[abs(direction).argmin(1)])
    radial = unit(radial, unit(fallback))
    # Carry each bend direction to the next tick by the smallest rotation
    # between the two arm directions, and read the remaining twist.
    before, after, bend = direction[:-1], direction[1:], radial[:-1]
    axis = np.cross(before, after)
    dot = np.maximum(-1+1.e-6, (before*after).sum(1))[:, None]
    carried = dot*bend + np.cross(axis, bend) + axis*(axis*bend).sum(1)[:, None]/(1+dot)
    side = np.cross(after, carried)
    twist = np.arctan2((radial[1:]*side).sum(1), (radial[1:]*carried).sum(1))
    limit = SWIVEL_RATE/HZ
    if not len(twist) or abs(twist).max() <= limit:
        return pole
    angle = np.r_[0., np.cumsum(twist)]
    ramp = limit*np.arange(len(angle))
    # The closest rate-limited curves below and above the requested swivel.
    # Their mean keeps the limit and splits a sudden turn evenly.
    below = np.minimum.accumulate(angle-ramp)+ramp
    below = np.minimum.accumulate((below+ramp)[::-1])[::-1]-ramp
    above = np.maximum.accumulate(angle+ramp)-ramp
    above = np.maximum.accumulate((above-ramp)[::-1])[::-1]+ramp
    change = (.5*(below+above)-angle)[:, None]
    turned = np.cos(change)*radial + np.sin(change)*np.cross(direction, radial)
    return np.where(abs(change) > 1.e-9, turned, pole)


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
    # Propagate each surface correction across the adjacent free interval.
    # Otherwise the last approach tick can follow the wrong side of a catch.
    correction = np.zeros_like(desired)
    correction[grip] = surface-desired[grip]
    desired[grip] = surface
    edge = grip & ~(np.r_[False, active[:-1]] & np.r_[active[1:], False])
    for t in np.flatnonzero(edge & (norm(correction) > .001)):
        for step in (-1, 1):
            ticks = t + step*np.arange(1, 11)
            ticks = ticks[(ticks >= 0) & (ticks < len(active))]
            ticks = ticks[~np.maximum.accumulate(active[ticks])]
            desired[ticks] += smooth(1.-abs(ticks-t)/11.)[:, None]*correction[t]
            ray = desired[ticks]-ball[ticks]
            desired[ticks] += np.maximum(0., radius-norm(ray))[:, None]*unit(ray, outward[ticks])
    return True


def _reach_arm(rig, shoulder, palm, f, left, outward, ball, active, swing, defender,
               ball_radius, finish, catching, tuck, wrist_angle):
    h = rig.height
    desired = palm.copy()
    for attempt in range(5):
        direction = unit(desired-shoulder)
        # The elbow moves backward as the hand drops and forward on a
        # high finish. Keep lateral space between elbow and rib cage.
        pole = np.cross(left, direction) + (.48-tuck[:, None])*outward
        if finish is not None:
            pole -= .39*finish[2, :, None]*outward
        # A rearward reach passes outside the rib cage. Continuing the
        # forward bend plane behind the hip lifts the elbow above the
        # shoulder, even with the hand dribbling below the waist.
        back = smooth(-((desired-shoulder)*f).sum(1)/(.31*h)) * smooth(-direction[:, 2]/.28)
        pole += back[:, None]*(1.2*outward - 1.3*UP)
        # The far hand of a lateral catch travels across the front
        # of the chest. Keep its elbow in front of the ribs, below the
        # wrist, as the reach crosses the midline.
        across = -((desired-shoulder)*outward).sum(1)/h
        cross = catching*smooth((across-.085)/.105)*smooth((.16-direction[:, 2])/.36)
        if cross.any():
            # Anticipate the bend change, and let the forearm return
            # around the ribs as the catch rolls into the next dribble.
            margin = round(.055*HZ)
            envelope = np.lib.stride_tricks.sliding_window_view(np.pad(cross, (0, margin)), margin+1)
            cross = blur(envelope.max(1), 18)*(1.-back)
            pole += cross[:, None]*(.8*f + .48*outward - .9*UP - pole)
        pole = _steady_pole(direction, pole)
        flex = _wrist_flexion(active, ball, desired, shoulder, swing, defender, rig, finish)
        elbow, wrist, palm, error = _articulated_arm(shoulder, desired, pole, rig.arm, flex+wrist_angle)

        if ball_radius is None or attempt == 4:
            break
        if not _clear_ball(desired, palm, wrist, ball, ball_radius, active, outward, h):
            break
    return elbow, wrist, palm, error


def _arms(rig, p, f, left, gait, ball, hands, targets, jump, defender, ball_radius, shots, side, guarding):
    reach = np.empty((len(p), 2))
    h = rig.height
    receive = receptions(hands)
    # At a two-handed gather the guide may also have to cross in
    # front of the chest. Prepare it nearer the ball than a free catch.
    ticks = np.arange(len(p))
    catching = np.zeros(len(p))
    falling = np.zeros(len(p))
    touched = np.maximum.accumulate(np.where(hands.any(1), ticks, -HZ))
    for k in np.flatnonzero(receive):
        dt = ticks-k
        window = smooth((dt+RECEIVE_TICKS)/24)*smooth((24-dt)/14)
        catching = np.maximum(catching, window)
        # When a ball drops steeply, stop the trailing arm on its way
        # back. Leave time to open both palms before meeting the ball.
        drop = ball[k-10, 2]-ball[k, 2]
        lead = smooth((dt+FOLD_TICKS)/26)*smooth((-dt-22)/18)
        # Anchor this catch to its own preceding touch. A short tip
        # must not cut off the opposite forearm's preparation mid-swing.
        lead *= smooth((ticks-touched[k-1]-42)/24)
        falling = np.maximum(falling, lead*smooth(drop/(.19*h)))
    for a, b in runs(hands.all(1)):
        window = smooth((ticks-a+20)/16)*smooth((b+8-ticks)/12)
        catching = np.maximum(catching, window)
    intent = _arm_intent(rig, p, f, left, gait, ball, hands, jump, defender, side, guarding)
    for i, (prefix, outward, swing, palm, tuck, wrist_angle) in enumerate(intent):
        shoulder = p[:, J[prefix+"shoulder"]]
        goal = ball + (ball_radius or .12)*unit(outward - .53*f - .25*UP) if targets is None else targets[:, i]
        active = hands[:, i]
        if falling.any():
            # Tuck the elbow as a low hand comes up in front of the
            # stomach. A hand already presented can continue its reach.
            arm = (palm-shoulder)/h
            fold = falling*smooth((-arm[:, 2]-.11)/.075)*smooth((.18-(arm*f).sum(1))/.11)
            palm += (h*fold)[:, None]*(.158*f+.038*outward-.14*UP-arm)
            tuck = tuck + fold*(.31-tuck)
        _cue(palm, shoulder, goal, active, ball, h, receive, outward, f)
        finish = (shooting.follow(shots, i, h, palm, shoulder, f, outward, ball, active)
                  if shots else None)
        elbow, wrist, palm, error = _reach_arm(rig, shoulder, palm, f, left, outward, ball, active,
                                               swing, defender, ball_radius, finish, catching, tuck, wrist_angle)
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
          defender=False, feet=None, targets=None, side=1, focus=None, ball_radius=None,
          shots=(), reversals=(), off_ball=False, opponents=None):
    """Solve a T-tick candidate. All arrays use metres and left/right order.

    XY is the pelvis path, facing is a horizontal forward vector, jump is
    positive airborne height above standing. Optional targets are world-space
    palm points [T,2,3]. With ball_radius given, an active target may slide
    on the ball to give the wrist room. Reach and stretch are residuals
    in metres after fitting those contacts.
    Shots are (release tick, kind, shooting hand index) triples.
    Reversals are ticks of maximum forward travel on a stepback.
    Defender is a scalar or a [T] blend between attacking and guarding.
    off_ball lets free players slide and turn into cuts between touches.
    opponents gives optional [T, players, 2] court positions to guard space.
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
    if opponents is not None:
        if np.ndim(opponents) != 3 or not np.shape(opponents)[1]:
            raise ValueError("Expected a nonempty group of opponent tracks")
        opponents = track(opponents, (np.shape(opponents)[1], 2))
    free, facing = None, f
    if off_ball:
        f, free = relocate(root, f, left, hands, jump, defender, ball)
        left = np.cross(UP, f)
    gait = steps(rig, root, f, left, jump, phase, cadence, defender, feet, side,
                 ball, shots, reversals, free, facing)
    p = np.empty((n, len(JOINTS), 3))
    # Anticipate short hand contacts and keep a stable stance across
    # dribble gaps. Breathing and weight shifts fade out during movement.
    active = np.pad(hands.any(1) | (jump > 0), 44)
    nearby = np.lib.stride_tricks.sliding_window_view(active, 89).any(1)
    ready = np.maximum(gait.drive, blur(nearby.astype(float), 48))
    rhythm = 2*np.pi*(phase + np.arange(n)*cadence/HZ*.34)
    breath = (1-ready)*np.sin(rhythm)
    sway = (1-ready)*np.sin(.76*rhythm+phase)
    stretch = _lower(rig, p, root, f, left, jump, gait, defender, ready, breath, shots)
    guarding = _marking(root, f, left, gait, opponents, side)
    _torso(rig, p, f, left, gait, hands, focus, defender, ready, sway, guarding, shots=shots, ball=ball)
    reach = _arms(rig, p, f, left, gait, ball, hands, targets, jump, defender, ball_radius, shots, side, guarding)
    return Motion(p, gait.feet, reach, stretch, _balance(p, gait.feet))
