"""Footfall scheduling and shoe trajectories on the court."""
from dataclasses import dataclass

import numpy as np

from .anatomy import norm, smooth, unit
from .timeline import HZ
from .impulse import flight_leg, flights, phases, plant_throw, retreat_load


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
    arcs: tuple
    compression: np.ndarray
    push: np.ndarray
    landing: np.ndarray
    running_jump: np.ndarray
    in_flight: np.ndarray
    retreat: np.ndarray
    reversal: np.ndarray
    free: np.ndarray
    slide: np.ndarray
    settle: np.ndarray
    delay: int
    split: np.ndarray


def relocate(root, forward, left, hands, jump, defender, ball):
    """Open the hips into a sustained cut while the chest can still see play."""
    # Preserve the gather, dribble gaps, contest and recovery. Ease back
    # into off-ball movement once the last follow-through has cleared.
    t = np.arange(len(root))
    busy = hands.any(1) | (jump > 0.)
    since = t - np.maximum.accumulate(np.where(busy, t, -HZ))
    until = np.minimum.accumulate(np.where(busy, t, len(t)+HZ)[::-1])[::-1] - t
    free = smooth((since-44)/33)*smooth((until-58)/33)
    # A close defender stays square through the initial drive.
    near = smooth((3.1-norm(ball[:, :2]-root[:, :2]))/1.55)
    free *= 1.-blur(near*defender, 60)
    # Read the direction of the next step over a third of a second.
    # A brief lateral adjustment stays a slide. A runner opens toward
    # travel without whipping around when a cut starts as a backpedal.
    radius = HZ//6
    lo, hi = np.maximum(t-radius, 0), np.minimum(t+radius, len(t)-1)
    velocity = (root[hi]-root[lo])*(HZ/np.maximum(hi-lo, 1))[:, None]
    across = (velocity*left).sum(1)
    along = (velocity*forward).sum(1)
    angle = np.arctan2(across, np.maximum(.62, along))
    angle *= smooth((norm(velocity)-1.15)/1.6)*smooth((along+2.4)/1.9)
    window = 2*radius+1
    turn = np.convolve(np.pad(angle, radius, mode="edge"), np.full(window, 1/window), "valid")
    # The route itself may already be turning. Share the remaining
    # rotation budget over the turn and the return to a square stance.
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    change = np.diff(heading, prepend=heading[0])
    opened = np.zeros_like(turn)
    for sign in (1., -1.):
        wanted = np.maximum(sign*turn, 0.)*.92*free
        enter = np.cumsum(np.maximum(0., 6.4/HZ-sign*change))
        leave = np.cumsum(np.maximum(0., 6.4/HZ+sign*change))
        allowed = np.minimum.accumulate(wanted-enter)+enter
        opened += sign*(np.minimum.accumulate((allowed+leave)[::-1])[::-1]-leave)
    yaw = np.where(free > 0., opened, 0.)[:, None]
    return np.cos(yaw)*forward + np.sin(yaw)*left, free


def _schedule(speed, turn_rate, shuffle, jump, phase, cadence, height, arcs, slide):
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
    # A sliding defender transfers support to the other shoe before
    # drawing the trailing leg in. Reserve flight for the running stride.
    duty = np.maximum(duty, .54*slide)
    left = abs((cycle + .5) % 1 - .5)
    feet = np.column_stack((left, .5 - left)) <= .5*duty[:, None]
    feet[freq < 1.e-7] = True
    feet[jump > 0] = False
    load = np.zeros_like(jump)
    t = np.arange(len(jump))
    for arc in arcs:
        start, stop = arc.first, arc.land
        push = 1-arc.hand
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
            if not arc.running:
                # A set jump requires no extra gathering steps from rest.
                # When moving, transfer weight to the opposite foot before
                # moving either shoe into its final two-foot stance.
                if speed_at_plant > .25 or turn_rate[contact] > .4:
                    # A fast retreat needs time for the first shoe to
                    # cover almost a metre. Release it during absorption
                    # while the other leg still supports the full load.
                    transfer = hold+12
                    if direction > 0 and arc.kind:
                        burst = speed[ground & (distance < 48)].max()
                        advance = round(9*smooth((burst-1.1)/1.6))
                        hold = max(9, hold-advance)
                        plant = ground & (distance < hold)
                    for foot, start_step, end_step in ((lead, hold, transfer),
                                                       (1-lead, transfer, transfer+12)):
                        swing = ground & (distance >= start_step) & (distance < end_step)
                        feet[swing, foot] = False
                        feet[swing, 1-foot] = True
            else:
                feet[ground & (distance >= hold) & (distance < hold+9), lead] = False
            feet[plant, lead] = True
            feet[plant, 1-lead] = not arc.running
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
    # The next cadence can still be out of phase after a running landing.
    # Extend the receiving support until the first recovery foot is down.
    for arc in arcs:
        if arc.running and arc.land < len(t):
            recovery = slice(arc.land, arc.land+30)
            free = ~feet[recovery].any(1) & (jump[recovery] == 0)
            feet[recovery, 1-arc.hand] |= free
    return feet, cycle, blur(drive, 36), load, freq


def _stepback(feet, root, forward, jump, hand, height, pivot, anchors):
    """Brake on the outside leg, drive back and gather in two supports.

    Fix each contact in the court frame. The trunk opens obliquely on
    entry, so the line of travel gives a more stable axis than yaw.
    """
    if not 34 <= pivot < len(root) or jump[pivot-34:pivot].any():
        return False
    approach = root[pivot]-root[pivot-31]
    axis = unit(approach, forward[pivot])
    left = np.cross([0., 0., 1.], axis)
    front, rear = 1-hand, hand
    # The last two supports are determined by the actual retreat, which
    # varies with the arc and approach. The retiring foot catches the
    # body, then the front foot steps into the final shooting stance.
    launch = np.flatnonzero(jump[pivot:] > 0)
    if not len(launch) or launch[0] < 81:
        return False
    end = pivot+launch[0]
    travel = (root[pivot]-root[pivot:end]) @ axis
    receive = pivot+int(np.searchsorted(np.maximum.accumulate(travel), .58*height))
    # Allow 23 ticks for the rear step and at least 13 more to
    # settle on both feet before initiating the vertical push.
    receive = min(end-36, max(receive, pivot+45))
    reach = pivot-34
    plant = pivot-12
    catch = pivot+19
    leave = catch+3
    feet[max(0, reach-8):end] = True
    feet[max(0, reach):max(0, plant), front] = False
    feet[pivot+3:catch, rear] = False
    feet[leave:receive, front] = False
    feet[receive+2:receive+23, rear] = False

    def pin(i, tick, along, width, push=False):
        center = root[pivot]+height*(along*axis + (1-2*i)*width*left)
        anchors[i].append((tick, center, push))

    pin(front, pivot, .134, .10, True)
    pin(rear, pivot, -.23, .096)
    return True


def _shoe(rig, i, ground, root, forward, left, jump, velocity, drive, arcs, width, throws, anchors, slide, split):
    h = rig.height
    sign = 1 - 2*i
    # A modest toe-out and yaw towards travel for cutting and shuffling.
    travel = unit(velocity, forward)
    approach = (velocity*forward).sum(axis=-1)
    heading = unit(forward + sign*.105*left + .34*drive[:, None]*travel)
    placement = root + sign*h*(width[:, None]*left + .037*split[:, None]*forward)
    base = placement.copy()
    # Interpolate unwrapped angles. Blending vectors near a half turn
    # passes through zero and can spin the shoe almost 180° in one tick.
    facing = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    yaw = facing + np.arctan2((heading*left).sum(1), (heading*forward).sum(1))
    pitch = np.zeros(len(root))
    launches = {arc.first: arc for arc in arcs if arc.kind}
    landings = {arc.land: arc for arc in arcs if arc.kind}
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
        for release, hand in throws:
            if a <= release < b:
                # Keep the hips over the planted feet through extension.
                # A small split favours the shooting side.
                stagger = .018 if hand == i else -.018
                anchor = placement[release]+stagger*h*forward[release]
        if b in launches:
            # The front toe defines the addressed line for a set shot.
            # Keep it fixed and stagger the other shoe behind it.
            flight = launches[b]
            setback = -.042 if flight.running else flight.stagger(i)-.031
            anchor += setback*h*forward[b-1]
        if a in landings:
            anchor += (.036+landings[a].stagger(i))*h*forward[a]
        push_off = False
        for tick, center, push in anchors:
            if a <= tick < b:
                anchor, push_off = center, push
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
        if push_off:
            # Brake heel first and press the forefoot into the court as
            # the loaded knee straightens to drive the hips backwards.
            u = np.arange(b-a)
            pitch[a:b] = -.125*smooth(1-u/8)+.18*smooth((u-(b-a-15))/14)
        # A clipped push-off or another jump immediately after landing
        # can also leave too little time for the usual toe rise.
        push = smooth((b-a-1)/(.06*HZ))
        if b < len(jump) and jump[b] > 0:
            lift = push*smooth(np.linspace(-1, 1, b-a))
            roll = .118-.23*launches[b].stagger(i)-pitch[a:b] if b in launches else .3
            pitch[a:b] += roll*lift
        if a > 0 and jump[a-1] > 0:
            touch = push*smooth(np.linspace(1, -1, b-a))
            roll = .155-.5*landings[a].stagger(i)-pitch[a:b] if a in landings else .3
            pitch[a:b] += roll*touch
        # Always pass through a flat sole when changing the pivot.
        angles = pitch[a:b]
        for k in np.flatnonzero(angles[1:]*angles[:-1] < 0):
            angles[k+int(abs(angles[k+1]) < abs(angles[k]))] = 0.
    target = np.zeros_like(base)
    blend = np.zeros(len(root))
    clearance = np.zeros(len(root))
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
        if np.any(jump[swing] > 0):
            # The free leg can leave the floor before takeoff or return
            # after the initial landing. Keep the flight clock common.
            ticks = np.arange(a, b)
            base[swing, 2] += jump[swing]
            # When the free shoe leaves early or steps through the
            # landing, raise it clear until its own scheduled touchdown.
            clearance[swing] = .041*h*smooth((ticks-lo)/16)*smooth((hi-ticks)/16)
            crossing = [f for f in arcs if f.first < b and f.land > a]
            for n, flight in enumerate(crossing):
                leg = flight_leg(rig, flight, i, ticks, lo, hi, root, forward, left)
                if n == 0:
                    point, angle, weight = leg
                    continue
                # One foot may remain free through consecutive jumps.
                # Pass the target continuously from landing to launch.
                land, begin = crossing[n-1].land, flight.first-1
                mix = smooth(.5+(ticks-.5*(land+begin))/max(16, begin-land))
                point += mix[:, None]*(leg[0]-point)
                angle += mix*(leg[1]-angle)
                weight += mix*(leg[2]-weight)
            target[swing], blend[swing] = point, weight
            pitch[swing] += (angle-pitch[swing])*weight
        else:
            # Skim the trailing shoe along the floor during a slide.
            intensity = intensity*(1.-.58*slide[swing])
            base[swing, 2] += intensity*h*arc*(.024 + .034*drive[swing])
            pitch[swing] += intensity*.44*drive[swing]*arc*(1-u)
    direction = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
    shoe = rig.foot(base, direction, pitch)
    target[:, 2] += jump
    shift = blend[:, None]*(target-shoe[0])
    shift[:, 2] = np.maximum(shift[:, 2], clearance-np.minimum(shoe[1][:, 2], shoe[2][:, 2]))
    return tuple(point + shift for point in shoe)


def _separate(shoes, feet, left, height, ball, root=None):
    """Reserve room for both shoes before committing the next plant.

    A crossover stride can be clear when one shoe passes in front of or
    above the other. Only widen the step when the two soles share space.
    Carry each adjusted foothold through its entire stance, including rolls.
    """
    ankle, heel, toe = shoes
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
    need = short.max((1, 2))
    if not need.any():
        return
    room = np.zeros((len(feet), 2))
    ticks = np.arange(len(feet))
    contacts = []
    for i, sign in enumerate((1., -1.)):
        ground = feet[:, i]
        if not ground.any():
            continue
        room[:, i] = 1.
        previous = np.maximum.accumulate(np.where(ground, ticks, 0))
        following = np.minimum.accumulate(np.where(ground, ticks, len(ticks)-1)[::-1])[::-1]
        # At a clip edge only the visible plant can steer the swing.
        # Assign both the separation and the bounce lane to this anchor.
        if not ground[0]:
            previous[:following[0]] = following[0]
        if not ground[-1]:
            following[previous[-1]+1:] = previous[-1]
        u = smooth((ticks-previous)/np.maximum(1, following-previous))
        # Reserve space for a low bounce. A swing inherits the offset
        # of both adjacent footholds, so check both before widening.
        reserve = np.zeros(len(ticks))
        if ball is not None:
            distance = norm((ball[:, None] - points[:, i])[..., :2]).min(-1)
            near = smooth((.29*height-distance)/(.10*height))
            near *= smooth((.39*height-ball[:, 2])/(.09*height))
            # Reserve the bounce side only. Steps widening away from a low
            # ball are the safest way to make room for the other shoe.
            toward = (sign*left[:, None]*(ball[:, None]-points[:, i])).sum(-1).max(1)
            near *= smooth((toward+.04)/.09)
            np.maximum.at(reserve, previous, near*smooth((1.-u)/.45))
            np.maximum.at(reserve, following, near*smooth(u/.45))
            for a, b in runs(ground):
                reserve[a:b] = reserve[a:b].max()
            room[:, i] = 1.-(reserve[previous]*(1.-u)+reserve[following]*u)
        contacts.append((i, sign, ground, previous, following, u, reserve))
    # Share the transfer with the available shoe when its partner
    # must hold a bounce lane. Stay within a lateral half-step even
    # if the two shoes have little room to move.
    required = np.minimum(.16*height, need/np.maximum(.25, room.sum(1)))
    plans = []
    delivered = np.zeros(len(ticks))
    constrained = np.zeros(len(ticks))
    spare = np.zeros_like(room)
    for i, sign, ground, previous, following, u, reserve in contacts:
        pressure = np.zeros(len(ticks))
        np.maximum.at(pressure, previous, required*smooth((1-u)/.58))
        np.maximum.at(pressure, following, required*smooth(u/.58))
        shifts = pressure[:, None]*left
        extra = np.zeros_like(shifts)
        deficit = np.zeros(len(ticks))
        for a, b in runs(ground):
            if pressure[a:b].any():
                k = a+pressure[a:b].argmax()
                distance = pressure[k]*(1.-reserve[k])
                capacity = .16*height*(1.-reserve[k])
                if root is not None:
                    # One anchor must be reachable through the entire
                    # stance. Intersect the proposed step with each hip's
                    # reach disk at the bottom of an athletic crouch.
                    hip = root[a:b]+sign*.053*height*left[a:b]
                    hip[:, 2] = .38*height
                    offset = ankle[a:b, i]-hip
                    along = offset @ (sign*left[k])
                    leg_room = (.487*height)**2-(offset**2).sum(1)
                    limit = np.sqrt(np.maximum(0., along**2+leg_room))-along
                    # The shoe also has to accept the body weight. Keep
                    # its pressure center within one loaded half-stride
                    # of the pelvis even as the hip rotates over the foot.
                    center = .65*heel[a:b, i]+.35*toe[a:b, i]-root[a:b]
                    center[:, 2] = 0.
                    advance = center @ (sign*left[k])
                    room_sq = (.34*height)**2-(center**2).sum(1)
                    support = np.sqrt(np.maximum(0., advance**2+room_sq))-advance
                    capacity = min(capacity, max(0., min(limit.min(), support.min())))
                take = min(distance, capacity)
                deficit[a:b] = distance-take
                shifts[a:b] = take*left[k]
                extra[a:b] = (capacity-take)*left[k]
        blends = (1.-u[:, None], u[:, None])
        constrained += (1.-u)*deficit[previous]+u*deficit[following]
        delivered += ((blends[0]*shifts[previous]+blends[1]*shifts[following])*left).sum(1)
        spare[:, i] = np.maximum(0., ((blends[0]*extra[previous]+blends[1]*extra[following])*left).sum(1))
        plans.append((i, sign, ground, previous, following, u, shifts, extra))
    # A fully loaded foot cannot accept a wider step. Transfer any
    # remaining deficit to the other leg within its own available range.
    residual = np.minimum(constrained, np.maximum(0., need-delivered))
    fraction = np.minimum(1., residual/np.maximum(1.e-9, spare.sum(1)))
    # During a fast turn a lead shoe can point into the departing shoe
    # even with both ankles on the correct side. Open its toe box at
    # landing when the sideways step has exhausted its available reach.
    gap = np.maximum(0., need-delivered-spare.sum(1))
    for i, sign, ground, previous, following, u, shifts, extra in plans:
        request = np.zeros_like(need)
        np.maximum.at(request, previous, fraction*smooth((1.-u)/.45))
        np.maximum.at(request, following, fraction*smooth(u/.45))
        for a, b in runs(ground):
            shifts[a:b] += request[a:b].max()*extra[a:b]
        delta = (1.-u[:, None])*shifts[previous] + u[:, None]*shifts[following]
        for point in shoes:
            point[:, i] += sign*delta
        if (gap > .02).any():
            _open_landing(tuple(p[:, i] for p in shoes), ground, previous, following,
                          u, sign, gap, room[:, 1-i], left, height, root, feet[:, 1-i])


def _open_landing(shoe, ground, previous, following, weight, sign, gap, room,
                  left, height, root, other_ground):
    """Clear the other foot on entry, then turn on the loaded heel."""
    ankle, heel, toe = shoe
    axis = toe-heel
    axis[:, 2] = 0.
    heading = np.arctan2(axis[:, 1], axis[:, 0])
    facing = np.arctan2(-left[:, 0], left[:, 1])
    inward = sign*np.angle(np.exp(1j*(facing-heading)))
    direction = unit(axis)
    pivot = np.where((heel[:, 2] > toe[:, 2])[:, None],
                     toe-.15*height*direction, heel).copy()
    landing = np.zeros(len(ground))
    rock = np.zeros_like(landing)
    for a, b in runs(ground):
        if not a:
            continue
        window = slice(max(0, a-8), min(a+5, b))
        k = window.start+gap[window].argmax()
        if gap[k] <= .02 or room[k] >= .85 or inward[a] <= .16:
            continue
        # The approach determines the space needed. The actual plant
        # heading determines how far the incoming shoe must open.
        turn = min(.86, inward[a]+.20*smooth((gap[k]-.07)/.08))
        turn *= smooth((gap[k]-.02)/.07)
        # Hold the angle until the heel accepts weight. Lift the forefoot
        # through the pivot, settling it before the next toe push.
        # In double support keep the toe box clear until the departing
        # shoe lifts. An interrupted contact can run out of time to turn.
        clear = ~other_ground[a:b]
        holds = runs((heel[a:b, 2] < 1.e-8) & clear)
        first, stop = max(holds, key=lambda span: span[1]-span[0], default=(0, 0))
        span = min(stop-first-1, round(.12*HZ))
        # Unwind toward the departing hip as the body moves over
        # the foot. A long final stride leaves little room to transfer
        # weight if the forefoot stays pointed outside the hip.
        unwind = 0.
        if root is not None:
            center = .65*heel[b-1]+.35*toe[b-1]-root[b-1]
            load = smooth((norm(center[:2])-.30*height)/(.04*height))
            unwind = load*np.clip(-inward[b-1], 0., .25)
        if span < 2:
            landing[a:b] = turn
        else:
            # Land with the requested opening even on a brief contact.
            # Carry any remaining angle into the following swing.
            unwind = min(unwind, 12.*span/HZ-turn)
            progress = smooth((np.arange(b-a)-first)/span)
            landing[a:b] = turn*(1.-progress)-unwind*progress
            rock[a:b] = .08*(turn+unwind)*4.*progress*(1.-progress)
        if root is not None:
            _fit_turn(tuple(point[a:b] for point in shoe), pivot[a:b], direction[a:b],
                      landing[a:b], rock[a:b], sign, inward[a:b], root[a:b], left[a:b], height)
    if not landing.any():
        return
    yaw = sign*((1.-weight)*landing[previous]+weight*landing[following])
    _turn_shoe(shoe, pivot, direction, yaw, rock)


def _fit_turn(shoe, pivot, direction, landing, rock, sign, inward, root, left, height):
    """Find the feasible fraction of a pivot over the entire loaded step."""
    hip = root+sign*.053*height*left
    hip[:, 2] = .38*height

    def feasible(fraction):
        if np.any(abs(fraction*landing-inward) > np.maximum(abs(inward), np.deg2rad(36.))):
            return False
        moved = tuple(point.copy() for point in shoe)
        _turn_shoe(moved, pivot, direction, fraction*sign*landing, fraction*rock)
        ankle, heel, toe = moved
        support = .65*heel+.35*toe-root
        return (np.all(norm(ankle-hip) <= .487*height+1.e-10)
                and np.all(norm(support[:, :2]) <= .34*height+1.e-10))

    if feasible(1.):
        return
    # Keep one smooth gesture across the stance. Correcting individual
    # ticks would move the loaded heel or change the shoe's yaw abruptly.
    low, high = 0., 1.
    for _ in range(12):
        mid = .5*(low+high)
        if feasible(mid):
            low = mid
        else:
            high = mid
    landing *= low
    rock *= low


def _turn_shoe(shoe, pivot, direction, yaw, rock):
    # Rotate the rigid shoe in its longitudinal plane around the heel,
    # then turn around the vertical through the same fixed heel point.
    ankle, heel, toe = shoe
    c, s = np.cos(rock), np.sin(rock)
    for point in (ankle, toe):
        delta = point-heel
        along = (delta*direction).sum(1)
        point += ((c-1)*along-s*delta[:, 2])[:, None]*direction
        point[:, 2] += s*along+(c-1)*delta[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    for point in shoe:
        x, y = (point[:, :2]-pivot[:, :2]).T
        point[:, 0] += (c-1)*x-s*y
        point[:, 1] += s*x+(c-1)*y


def steps(rig, root, forward, left, jump, phase, cadence, defender, feet, side, ball=None,
          shots=(), reversals=(), free=None, facing=None):
    velocity = blur(rate(root), 8)
    # Keep the cadence clock on the planned route. Opening the hips
    # now must not change which shoe is down on a later dribble.
    facing = forward if facing is None else facing
    yaw = np.unwrap(np.arctan2(facing[:, 1], facing[:, 0]))
    turn_rate = blur(abs(rate(yaw)), 8)
    speed = norm(velocity)
    across = abs((velocity*left).sum(axis=1))
    cadence_across = abs(velocity[:, 1]*facing[:, 0]-velocity[:, 0]*facing[:, 1])
    def sliding(lateral):
        return smooth((lateral/np.maximum(speed, .05)-.38)/.44)*smooth((speed-.25)/.75)
    shuffle = sliding(across)
    if free is None:
        free = slide = np.zeros(len(root))
    else:
        slide = free*blur(shuffle, 40)
    arcs = tuple(flights(runs(jump > 0), speed, shots, side))
    scheduled, cycle, drive, load, freq = _schedule(speed, turn_rate, sliding(cadence_across), jump, phase,
                                                   cadence, rig.height, arcs, slide)
    # Delay perception by a player-specific fraction of a step. A
    # high pass or shot takes the player out of a deep ready position.
    delay = round((.065+.108*(phase%1.))*HZ)
    settle = np.zeros(len(root))
    if free.any() and ball is not None:
        seen = ball[np.maximum(0, np.arange(len(root))-delay)]
        height = smooth((seen[:, 2]-.78*rig.height)/(.60*rig.height))
        settle = blur(1.-height, 72)
    # Plant a staggered base while waiting on the wing. The player's
    # natural leading leg comes from their stride phase. Widen the
    # stance at footfall, never by dragging a planted foot.
    split = free*(1.-defender)*(1.-slide)*np.cos(2*np.pi*phase)*blur(smooth((1.7-speed)/1.3), 40)
    width = .087 + .078*defender - (.023+.04*defender)*drive
    width += .038*abs(split)
    # Step length is speed divided by twice the cycle frequency. Leave
    # space between the ankles even when the nearer foot leads the stride.
    travel = across / np.maximum(freq, .5)
    opening = np.minimum(.167, .042+.25*travel/rig.height)
    width += shuffle*np.maximum(0., opening-width)
    # Give a small adjustment room to finish with the feet apart.
    width += slide*np.maximum(0., .122-width)
    retreat = retreat_load(velocity, forward, arcs)
    width += .048*retreat
    throws = [(tick, hand) for tick, kind, hand in shots if kind in ("free_throw", "set_shot")]
    anchors = ([], [])
    reversal = np.zeros(len(jump))
    if feet is None:
        feet = scheduled
        for pivot in reversals:
            if not _stepback(feet, root, forward, jump, int(side > 0), rig.height, pivot, anchors):
                continue
            dt = np.arange(len(jump))-pivot
            reversal = np.maximum(reversal, smooth((dt+32)/28)*smooth((82-dt)/75))
        for tick, hand in throws:
            plant_throw(feet, root, jump, rig.height, tick, hand)
    shoes = [_shoe(rig, i, feet[:, i], root, forward, left, jump,
                   velocity, drive, arcs, width, throws, anchors[i], slide, split) for i in (0, 1)]
    tracks = tuple(np.stack(pair, axis=1) for pair in zip(*shoes))
    _separate(tracks, feet, left, rig.height, ball, root)
    return Steps(feet, cycle, velocity, drive, load, *tracks, arcs, *phases(jump, arcs, shots),
                 retreat, reversal, free, slide, settle, delay, split)
