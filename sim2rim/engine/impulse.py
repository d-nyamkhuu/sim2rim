"""Timing and lower-limb kinematics for jumping and planted shot releases."""

from dataclasses import dataclass

import numpy as np

from .anatomy import smooth
from .timeline import HZ


@dataclass(frozen=True)
class Flight:
    first: int             # first unsupported tick above the floor
    land: int              # first tick on the ground
    kind: str
    hand: int
    running: bool

    def stagger(self, foot):
        """Fraction of body height fore/aft in a staggered jump stance."""
        if self.running:
            return 0.
        return .031 if self.hand == foot else -.031


def flights(intervals, speed, shots, side):
    """Recognize the plant from the action and approach, before scheduling."""
    for first, land in intervals:
        kind, hand = next(((kind, hand) for release, kind, hand in shots
                           if first <= release < land), ("", int(side > 0)))
        running = kind in ("layup", "alley_oop_layup", "floater", "finger_roll",
                           "reverse_layup", "running_bank")
        if not kind or kind in ("dunk", "alley_oop"):
            approach = speed[max(0, first-25):first+1]
            running = max(approach.mean(), speed[first]) >= 1.6
        yield Flight(first, land, kind, hand, running)


def phases(jump, arcs, shots):
    """Compression and extension cues shared by feet, pelvis and torso."""
    t = np.arange(len(jump))
    compression, push, landing, running = np.zeros((4, len(t)))
    for arc in arcs:
        takeoff = arc.first-1
        before, after = takeoff-t, t-arc.land
        if arc.running:
            running = np.maximum(running, smooth((36-before)/23)*smooth((36-after)/23))
        push = np.maximum(push, smooth((20-before)/20)*smooth((before+13)/13))
        landing = np.maximum(landing, smooth((after+9)/9)*smooth((18-after)/18))
        # Decelerate before the load, extend into flight, then absorb
        # the impulse over the first part of the recovery.
        for distance, peak, end in ((before, 16 if arc.running else 19, 49),
                                    (after, 16, 50)):
            depth = smooth(distance/peak)*smooth((end-distance)/(end-peak))
            compression = np.maximum(compression, depth)
    for tick, kind, _hand in shots:
        if kind in ("set_shot", "free_throw"):
            dt = tick-t
            push = np.maximum(push, smooth((30-dt)/28)*smooth((dt+26)/18))
            compression = np.maximum(compression, smooth((61-dt)/29)*smooth((dt-3)/29))
    compression[jump > 0] = 0.
    return compression, push, landing, running, (jump > 0).astype(float)


def retreat_load(velocity, forward, arcs):
    """A hard reverse before a pull-up needs a wider, lower first plant.

    The ball handler's speed vanishes at the reversal. Use the approach
    and exit either side of that instant to keep the load through the
    push, then transfer it to the foot receiving the back step.
    """
    t = np.arange(len(velocity))
    retreat = np.zeros(len(t))
    along = (velocity*forward).sum(1)
    for arc in arcs:
        if arc.kind not in ("jumper", "three"):
            continue
        # Detect a forward-to-backward crossing and require substantial
        # travel on both sides. Ignore stationary pivots and small drifts.
        candidates = np.flatnonzero((along[:-1] >= 0) & (along[1:] < 0)) + 1
        for k in candidates:
            if not 0 < arc.first-k < 1.35*HZ:
                continue
            approach = along[max(0, k-30):k].max()
            exit_speed = -along[k:min(k+34, arc.first)].min()
            force = smooth((approach-.45)/.84)*smooth((exit_speed-1.25)/1.86)
            push = smooth((t-k+31)/27)*smooth((k+41-t)/33)
            retreat = np.maximum(retreat, force*push)
    return retreat


def braking_load(velocity):
    """Anticipate the loss of forward momentum over one weight transfer.

    Compare the arrival velocity with how much of it remains along that
    axis a fraction of a stride later. A lateral cut also has to arrest
    the original motion. Pure acceleration along a straight lane does not.
    """
    t = np.arange(len(velocity))
    incoming = velocity[np.maximum(t-7, 0)]
    outgoing = velocity[np.minimum(t+15, len(t)-1)]
    speed = np.linalg.norm(incoming, axis=1)
    retained = (incoming*outgoing).sum(1)/np.maximum(speed, .1)
    loss = smooth((speed-retained-.22)/1.22)*smooth((speed-.36)/1.24)
    # Distribute the load over the entire support rather than allowing
    # individual changes of direction to jerk the hip up and down.
    window = np.hanning(33)
    return np.convolve(np.pad(loss, 16, mode="edge"), window/window.sum(), mode="valid")


def elevation(rig, jump, depth, gait, shots):
    """Hip height for the ground reaction and the authored free flight."""
    h = rig.height
    # Flex the hip and knee before a braking plant. The explicit launch
    # and landing profiles take over for the jump itself.
    brake = np.maximum(.024*braking_load(gait.velocity), .057*gait.retreat)
    # Keep the hips low as weight shifts onto the retreating foot.
    # Stride bob otherwise lifts the pelvis in the middle of the push.
    base = ((depth+brake)*(1.-gait.reversal)+.131*gait.reversal)*h
    lowered = base.copy()
    t = np.arange(len(base))

    def contact_profile(arc, direction, ticks):
        edge = arc.first if direction < 0 else arc.land-1
        # Extrapolate the first complete flight interval from the next
        # two. On a fractional crossing the first height alone would
        # underestimate launch speed and cause a one-tick hesitation.
        slope = jump[edge]
        if arc.land-arc.first >= 3:
            slope = max(slope, 3*jump[edge-direction]-2*slope-jump[edge-2*direction])
        fraction = jump[edge]/slope
        peak = (16 if arc.running else 19) if direction < 0 else 16
        rest = .076 if arc.running and direction < 0 else .093
        dip = max(rest*h, np.clip(.5*slope*peak, .066*h, .125*h))
        d = (ticks-edge)*direction - fraction
        u = np.clip(d/peak, 0., 1.)
        load = smooth(u)*dip + slope*peak*u*(1-u)**2
        restore = smooth((d-peak)/(50-peak))
        return load*(1.-restore)+base[ticks]*restore

    # A rebound may start during the first landing. Share that stance
    # continuously, preserving both contact tangents without switching
    # between two partially loaded profiles at the middle sample.
    arcs = gait.arcs
    for before, after in zip((None, *arcs), (*arcs, None)):
        a = before.land if before else 0
        b = after.first if after else len(t)
        if b <= a:
            continue
        ticks = t[a:b]
        if before:
            lowered[ticks] = contact_profile(before, 1, ticks)
        if after:
            push = contact_profile(after, -1, ticks)
            if before:
                # Limit blending to overlapping profiles so distant
                # jumps keep their full load and unmodified recovery.
                start, end = max(a, b-51), min(b-1, a+50)
                blend = smooth((ticks-start)/max(1, end-start))
                push = lowered[ticks]+blend*(push-lowered[ticks])
            lowered[ticks] = push
    for tick, kind, _hand in shots:
        if kind not in ("set_shot", "free_throw"):
            continue
        dt = t-tick
        sink = smooth((dt+61)/29)*smooth((-dt-3)/29)
        tall = smooth((dt+32)/29)*smooth((29-dt)/21)
        lowered = lowered*(1.-sink-tall) + .090*h*sink + .003*h*tall
    return rig.hip + np.where(jump > 0, jump, -lowered)


def flight_leg(rig, arc, i, ticks, lo, hi, root, forward, left):
    """Foot path relative to the ballistic pelvis, in metres.

    A jump shooter leaves both legs long with a small counter-swing.
    A runner takes off the opposite foot and drives the shooting-side
    thigh up while the extended leg trails the flight path.
    """
    sign = 1-2*i
    lead = i == arc.hand
    begin = arc.first-1
    duration = max(1, arc.land-begin)
    phase = np.clip((ticks-begin)/duration, 0., 1.)
    blend_ticks = np.clip(.18*duration, 5., 14.)
    enter = smooth((ticks-lo)/(max(0, begin-lo)+blend_ticks))
    exit = smooth((hi-ticks)/(max(0, hi-arc.land)+blend_ticks))
    blend = enter*exit
    if arc.running:
        # Bring the driving foot under the knee before peak height,
        # then reach back toward the ground ahead of the pelvis.
        drive = smooth((ticks-begin+19)/36.)*smooth((arc.land-ticks-1)/(.62*duration))
        if lead:
            along = .054 + .124*drive
            rise = .055 + .174*drive
            toe_down = .21 - .12*drive
        else:
            trail = smooth(phase/.23)*smooth((1.-phase)/.69)
            along = -.082-.095*trail
            rise = .061+.032*trail
            toe_down = .24+.29*trail
        width = .067
    else:
        # The shot is released during extension. A small forward
        # counter-swing and stagger balance the torso during descent.
        glide = smooth((phase-.14)/.58)
        along = -.065 + .134*glide + arc.stagger(i)
        width = .071
        flex = np.deg2rad(14. + 12.*smooth((phase-.5)/.45)+(0. if lead else 3.))
        radius = .49*np.cos(.5*flex)
        rise = .533 - np.sqrt(radius**2-along**2-(width-.053)**2)
        toe_down = .19+(.10 if lead else .18)*np.sin(np.pi*phase)**2
    target = root[ticks]+rig.height*(along[:, None]*forward[ticks]+sign*width*left[ticks])
    target[:, 2] = rig.height*rise
    return target, toe_down, blend


def plant_throw(feet, root, jump, height, release, hand):
    """Separate the stationary shooting stance from the first recovery step.

    A long interval of double support can include not only an entire set
    shot but the retreat that follows. A shoe under the hip at release
    cannot support a distant future step. Transfer weight and step sooner,
    using the opposite foot to carry the load through that short swing.
    """
    if not 0 <= release < len(feet) or not feet[release].all():
        return
    for direction in (1, -1):
        ticks = np.arange(release, len(feet) if direction == 1 else -1, direction)
        delta = root[ticks]-root[release]
        distance = np.linalg.norm(delta, axis=1)
        if direction == 1:
            # Velocity smoothing anticipates departure a few ticks before
            # the actual move. Retain the set until the first weight shift.
            still = np.logical_and.accumulate((distance < .001) & (jump[ticks] == 0))
            feet[ticks[still]] = True
        distant = np.flatnonzero(distance > .19*height)
        if not len(distant):
            continue
        stop = distant[0]
        if stop < 24 or (jump[ticks[:stop+1]] > 0).any():
            continue
        # Keep the original cadence when both shoes already had a chance
        # to leave the floor. Otherwise start the first swing in time for
        # the second foot to release before it pulls the pelvis down.
        pinned = feet[ticks[:stop+1]].all(0)
        if not pinned.any():
            continue
        late = 1-hand if pinned.all() else int(pinned[1])
        transfer = ticks[stop-16:stop]
        feet[transfer, 1-late] = False
        feet[transfer, late] = True
        depart = ticks[stop:stop+15]
        depart = depart[np.logical_and.accumulate(jump[depart] == 0)]
        feet[depart, 1-late] = True
        feet[depart, late] = False
