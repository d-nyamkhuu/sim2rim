"""Footfall scheduling and shoe trajectories on the court."""
from dataclasses import dataclass

import numpy as np

from .anatomy import norm, smooth, unit
from .timeline import HZ


def runs(mask):
    """Half-open intervals of true samples, including partial edge intervals."""
    values = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return zip(np.flatnonzero(values > 0), np.flatnonzero(values < 0))


def blur(v, radius):
    """Binomial filter, replicating endpoints of short clips."""
    result = v
    for _ in range(radius):
        pad = np.pad(result, [(1, 1)] + [(0, 0)]*(v.ndim-1), mode="edge")
        result = .25*(pad[2:] + pad[:-2]) + .5*result
    return result


def rate(v):
    return np.gradient(v, axis=0)*HZ if len(v) > 1 else np.zeros_like(v)


@dataclass
class Steps:
    feet: np.ndarray
    cycle: np.ndarray
    velocity: np.ndarray
    drive: np.ndarray
    load: np.ndarray
    ankle: np.ndarray
    heel: np.ndarray
    toe: np.ndarray


def _schedule(speed, turn_rate, shuffle, jump, phase, cadence, height, side):
    # Keep a shorter stance as speed rises. A short double-support walk
    # transitions into running with brief unsupported intervals.
    scale = speed * 1.94/height
    drive = smooth((scale-.035)/.65)
    freq = np.minimum(2.55, (.88 + .238*scale)*cadence) * drive
    # Slow shuffles still need steps. Accumulate distance toward the next
    # footfall even below walking speed. Shorten swing as a fraction of the
    # cycle so the foot never hangs in the air during a long, slow stance.
    freq = np.maximum(freq, np.minimum(scale/.27, .68))
    # During a pivot, limit stance travel to roughly .94 radians (at
    # .64 duty). The stance heading is fixed near the middle of the turn.
    freq = np.maximum(freq, np.minimum(2.55, .68*turn_rate))
    # A defensive slide needs quicker, shorter steps than a forward
    # stride. Let the trailing shoe catch up before the lead foot opens.
    freq = np.maximum(freq, np.minimum(2.55, (1.02+.59*scale)*cadence)*shuffle)
    cycle = np.cumsum(freq)/HZ + phase
    duty = np.minimum(.64 - .28*smooth((scale-1.)/3.5),
                      .43*height*freq/np.maximum(speed, .05))
    duty = np.maximum(duty, np.maximum(.21, 1-.41*freq))
    duty = np.minimum(duty, 1.-.53*shuffle)
    left = abs((cycle + .5) % 1 - .5)
    feet = np.column_stack((left, .5 - left)) <= .5*duty[:, None]
    feet[freq < 1.e-7] = True
    feet[jump > 0] = False
    load = np.zeros_like(jump)
    t = np.arange(len(jump))
    push = int(side < 0)
    for start, stop in runs(jump > 0):
        # One-foot push for a running takeoff, two for a set jump. Reserve
        # a swing before the plant to keep the previous step independent.
        for contact, direction in ((start-1, -1), (stop, 1)):
            if contact < 0 or contact >= len(t):
                continue
            distance = (t-contact)*direction
            # A stop at takeoff does not imply a stationary gather. Include
            # the approach speed so the last two steps stay within reach
            # even for a hard brake or a burst immediately after landing.
            window = (distance >= 0) & (distance < 30) & (jump == 0)
            speed_at_plant = max(speed[contact], speed[window].mean())
            hold = int(np.clip(.32*height*HZ/max(.1, speed_at_plant), 9, 18))
            ground = (distance >= 0) & (jump == 0)
            plant = ground & (distance < hold)
            lead = push if direction < 0 else 1-push
            if speed_at_plant < 1.6:
                # A set jump requires no extra gathering steps from rest.
                # When moving, transfer weight to the opposite foot before
                # moving either shoe into its final two-foot stance.
                if speed_at_plant > .25 or turn_rate[contact] > .4:
                    for foot, offset in ((lead, hold), (1-lead, hold+12)):
                        swing = ground & (distance >= offset) & (distance < offset+12)
                        feet[swing, foot] = False
                        feet[swing, 1-foot] = True
            else:
                feet[ground & (distance >= hold) & (distance < hold+9), lead] = False
            feet[plant, lead] = True
            feet[plant, 1-lead] = speed_at_plant < 1.6
            # Maximum load shortly before push-off and after impact.
            load += np.where(ground, smooth(distance/13)*smooth((40-distance)/27), 0.)
    # Landing can interrupt the cadence, leaving a one-tick gap between
    # planted steps. Borrow time from neighboring plants before allowing a
    # shoe to move. Keep double support through slow changes in direction.
    minimum = HZ//10
    for i in (0, 1):
        for a, b in runs(~feet[:, i]):
            if a == 0 or b == len(feet) or b-a >= minimum or (jump[a:b] > 0).any():
                continue
            while b-a < minimum:
                before = a > 1 and feet[a-2, i] and (feet[a-1, 1-i] or speed[a-1] > 2.)
                after = b+1 < len(feet) and feet[b+1, i] and (feet[b, 1-i] or speed[b] > 2.)
                if not (before or after):
                    break
                if before:
                    a -= 1
                    feet[a, i] = False
                if after and b-a < minimum:
                    feet[b, i] = False
                    b += 1
            if b-a < minimum//2:
                # No time to pick up this foot during a slow pivot. Hold
                # the existing contact through a brief phase interruption.
                feet[a:b, i] = True
    return feet, cycle, blur(drive, 36), load, freq


def _shoe(rig, i, ground, root, forward, left, jump, velocity, drive, side, width):
    h = rig.height
    sign = 1 - 2*i
    # A modest toe-out and yaw towards travel for cutting and shuffling.
    travel = unit(velocity, forward)
    approach = (velocity*forward).sum(axis=-1)
    heading = unit(forward + sign*.105*left + .34*drive[:, None]*travel)
    placement = root + sign*h*width[:, None]*left
    base = placement.copy()
    # Interpolate unwrapped angles. Blending vectors near a half turn
    # passes through zero and can spin the shoe almost 180° in one tick.
    facing = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    yaw = facing + np.arctan2((heading*left).sum(1), (heading*forward).sum(1))
    pitch = np.zeros(len(root))
    for a, b in runs(ground):
        k = (a+b-1)//2
        # Centre the plant over distance rather than time. A player
        # accelerating from rest can spend most of the step near one end.
        track = root[a:b]
        center = .5*(track.min(0) + track.max(0))
        anchor = center + placement[k] - root[k]
        if b < len(jump) and jump[b] > 0:
            anchor = .75*placement[b-1] + .25*anchor
        if a > 0 and jump[a-1] > 0:
            anchor = .75*placement[a] + .25*anchor
        base[a:b] = anchor
        # During a pivot, aim along the middle of the hip excursion so
        # internal and external rotation share the turn. Leave the usual
        # toe-out and approach angle unchanged for a straight stride.
        lo, hi = facing[a:b].min(), facing[a:b].max()
        twist = max(abs(yaw[k]-lo), abs(yaw[k]-hi))
        yaw[a:b] = yaw[k] + (.5*(lo+hi)-yaw[k])*smooth((twist-.53)/.38)
        progress = np.linspace(0, 1, b-a) if b-a > 1 else np.array([.5])
        # Landing heel, full sole and toe pivot at push-off. Reverse the
        # sequence for backpedalling. Taper the roll in a lateral shuffle.
        along = np.clip(approach[k]/2., -1, 1)
        if along < 0:
            progress = 1-progress
        # A cut or jump can interrupt a stride after only a few ticks.
        # There is then too little time to roll through a full stride.
        roll = smooth((b-a-1)/(.12*HZ))
        pitch[a:b] = roll*abs(along)*(.38*smooth((progress-.61)/.39)
                                       - .105*smooth(1-progress/.27))
        # A clipped push-off or another jump immediately after landing
        # can also leave too little time for the usual toe rise.
        push = smooth((b-a-1)/(.06*HZ))
        if b < len(jump) and jump[b] > 0:
            pitch[a:b] += .3*push*smooth(np.linspace(-1, 1, b-a))
        if a > 0 and jump[a-1] > 0:
            pitch[a:b] += .3*push*smooth(np.linspace(1, -1, b-a))
        # Always pass through a flat sole when changing the pivot.
        angles = pitch[a:b]
        for k in np.flatnonzero(angles[1:]*angles[:-1] < 0):
            angles[k+int(abs(angles[k+1]) < abs(angles[k]))] = 0.
    for a, b in runs(~ground):
        lo, hi = max(a-1, 0), min(b, len(root)-1)
        # In an incomplete first/last step the unseen end of the stride
        # must not force the shoe to traverse half a stride in one tick.
        edge_turn = 2*np.pi*(hi-lo)/HZ
        if a == 0 and b < len(root):
            base[lo] = base[hi] + root[lo] - root[hi]
            pitch[lo] = pitch[hi]
            yaw[lo] = yaw[hi] + np.clip(yaw[lo]-yaw[hi], -edge_turn, edge_turn)
        if b == len(root) and a > 0:
            base[hi] = base[lo] + root[hi] - root[lo]
            pitch[hi] = pitch[lo]
            yaw[hi] = yaw[lo] + np.clip(yaw[hi]-yaw[lo], -edge_turn, edge_turn)
        u = (np.arange(a, b) - lo)/max(1, hi-lo)
        weight = smooth(u)
        arc = np.sin(np.pi*u)**2
        duration = (hi-lo)/HZ
        swing = slice(a, b)
        # Rotating the shoe around the ankle makes its toes clear the
        # floor until the next heel strike. Arc has zero endpoint velocity.
        yaw[swing] = yaw[lo] + (yaw[hi]-yaw[lo])*weight
        base[swing] = base[lo] + (base[hi]-base[lo])*weight[:, None]
        pitch[swing] = pitch[lo] + (pitch[hi]-pitch[lo])*weight
        intensity = min(1, duration/.18)
        base[swing] += (intensity*.018*h*sign*arc[:, None])*left[swing]
        base[swing, 2] += intensity*h*arc*(.024 + .034*drive[swing])
        pitch[swing] += intensity*.44*drive[swing]*arc*(1-u)
        if np.any(jump[swing] > 0):
            # Carry the airborne feet with the root along its curved path.
            # The driving knee rises higher than the trailing knee.
            lead = (side == -sign)
            offset = (.128 if lead else -.09)*h*forward[swing]
            relative = placement[swing, :2] + offset[:, :2]
            base[swing, :2] += (relative-base[swing, :2])*arc[:, None]
            base[swing, 2] += jump[swing] + (.102 if lead else .03)*h*arc
            pitch[swing] += (.12 if lead else .34)*arc
    direction = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
    return rig.foot(base, direction, pitch)


def _separate(shoes, feet, left, height, ball):
    """Reserve room for both shoes before committing the next plant.

    A crossover stride can be clear when one shoe passes in front of or
    above the other. Only widen the step when the two soles share space.
    Carry each adjusted foothold through its entire stance, including rolls.
    """
    _, heel, toe = shoes
    # Approximate each sole by a capsule from heel to toe box. Compute
    # lateral clearance at the same fore-aft position and elevation.
    axis = toe - heel
    points = heel[:, :, None] + axis[:, :, None]*np.linspace(.08, .92, 5)[:, None]
    relative = points[:, 0, :, None] - points[:, 1, None]
    across = (relative*left[:, None, None]).sum(-1)
    separation_sq = (relative**2).sum(-1)-across**2
    radius = .069*height
    danger = smooth(1.-separation_sq/(radius*1.5)**2)
    short = np.maximum(0., radius-across)*danger
    # Both feet share the load. A high-speed crossing outside the shoe
    # capsule should not draw the legs into an artificial wide split.
    need = np.minimum(.072*height, .5*short.max((1, 2)))
    if not need.any():
        return
    for i, sign in enumerate((1., -1.)):
        ground = feet[:, i]
        if not ground.any():
            continue
        ticks = np.arange(len(ground))
        previous = np.maximum.accumulate(np.where(ground, ticks, 0))
        following = np.minimum.accumulate(np.where(ground, ticks, len(ticks)-1)[::-1])[::-1]
        u = smooth((ticks-previous)/np.maximum(1, following-previous))
        pressure = np.zeros(len(ticks))
        np.maximum.at(pressure, previous, need*smooth((1-u)/.58))
        np.maximum.at(pressure, following, need*smooth(u/.58))
        # Reserve space for a low bounce. A swing inherits the offset
        # of both adjacent footholds, so check both before widening.
        reserve = np.zeros(len(ticks))
        if ball is not None:
            distance = norm((ball[:, None] - points[:, i])[..., :2]).min(-1)
            near = smooth((.29*height-distance)/(.10*height))
            near *= smooth((.39*height-ball[:, 2])/(.09*height))
            np.maximum.at(reserve, previous, near)
            np.maximum.at(reserve, following, near)
        shifts = pressure[:, None]*left
        for a, b in runs(ground):
            if pressure[a:b].any():
                k = a+pressure[a:b].argmax()
                shifts[a:b] = shifts[k]*(1.-reserve[a:b].max())
        # An unfinished edge swing has only one observed contact.
        # Translate its unseen anchor with the visible one.
        if not ground[0]:
            shifts[0] = shifts[following[0]]
        if not ground[-1]:
            shifts[-1] = shifts[previous[-1]]
        delta = (1.-u[:, None])*shifts[previous] + u[:, None]*shifts[following]
        for point in shoes:
            point[:, i] += sign*delta


def steps(rig, root, forward, left, jump, phase, cadence, defender, feet, side, ball=None):
    velocity = blur(rate(root), 8)
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    turn_rate = blur(abs(rate(yaw)), 8)
    speed = norm(velocity)
    across = abs((velocity*left).sum(axis=1))
    lateral = smooth((across/np.maximum(speed, .05)-.38)/.44)
    shuffle = lateral*smooth((speed-.25)/.75)
    scheduled, cycle, drive, load, freq = _schedule(speed, turn_rate, shuffle, jump, phase,
                                                   cadence, rig.height, side)
    width = .087 + .078*defender - (.023+.04*defender)*drive
    # Step length is speed divided by twice the cycle frequency. Leave
    # space between the ankles even when the nearer foot leads the stride.
    travel = across / np.maximum(freq, .5)
    opening = np.minimum(.167, .042+.25*travel/rig.height)
    width += shuffle*np.maximum(0., opening-width)
    if feet is None:
        feet = scheduled
    shoes = [_shoe(rig, i, feet[:, i], root, forward, left, jump,
                   velocity, drive, side, width) for i in (0, 1)]
    tracks = tuple(np.stack(pair, axis=1) for pair in zip(*shoes))
    _separate(tracks, feet, left, rig.height, ball)
    return Steps(feet, cycle, velocity, drive, load, *tracks)
