"""Directed finishes for the ten-player game. Geometry faces the active rim."""

import itertools

import numpy as np

from . import shooting
from .physics import GRAVITY, NBA, aim, bounce_aim, flight, shot
from .routes import curve, headings, right, unit
from .vocabulary import MOVES, Infeasible
from .strategy import sides
from .timeline import HZ

_DEFAULT = {
    "onehand_dunk": "dunk", "finger_roll": "make_layup",
    "reverse_layup": "make_layup", "euro_step": "make_layup",
    "pump_fake_drive": "make_floater", "spin_move": "make_layup",
    "behind_back_drive": "make_layup", "stepback_three": "make_three",
    "running_bank": "make_layup", "outlet_break": "make_layup",
}


def bank_velocity(start, rim, court=NBA):
    """Aim via the glass. Account for different tangential and normal losses."""
    dx = rim[0] + np.copysign(court.setback-court.ball_radius, rim[0]) - start[0]
    ratio = (court.setback-court.ball_radius)/(.76*abs(dx))
    for seconds in np.arange(.43, .98, .025):
        vy = (rim[1]-start[1])/(seconds*(1+.95*ratio))
        vz = ((rim[2]-start[2]) + GRAVITY*seconds**2*(1+1.9*ratio+ratio**2)/2)
        v = np.array([dx/seconds, vy, vz/(seconds*(1+.95*ratio))])
        path = shot(start, v, 188, rim, court=court)
        types = [e["type"] for e in path.events]
        if types[:2] == ["board_hit", "score"]:
            return v
    raise Infeasible("No scoring bank angle at this release")


def _event_trace(game, trace, start, actor):
    for event in trace.events:
        payload = event.copy()
        if "contact_tick" in payload:
            payload["contact_tick"] += start
        game.event(payload.pop("type"), actor, start+payload.pop("tick"), **payload)


def _lock(game, actor, start, xy, facing, jump=None):
    floor = game.floor
    end = start+len(xy)
    if end > len(floor.xy):
        raise Infeasible("Insufficient simulation time for finish")
    floor.locked[actor] = end-1
    floor.xy[start:end, actor] = xy
    floor.facing[start:end, actor] = facing
    if jump is not None:
        floor.jump[start:end, actor] = jump


def _rise(game, actor, takeoff, release, center, velocity, height, facing):
    """Set airborne momentum and choose the duration for a desired contact height."""
    before = (release-takeoff)/HZ
    after = int(np.ceil(HZ*2*height/(GRAVITY*before)))
    t = np.arange(takeoff, release+after+1)
    jump = .5*GRAVITY*(t-takeoff)*(release+after-t)/HZ**2
    xy = center + velocity*(t-release)[:, None]/HZ
    _lock(game, actor, takeoff, xy, facing, jump)
    game.event("takeoff", actor, takeoff)
    game.event("land", actor, release+after)
    return xy[0]


def _move(game, move, destination, side, exit_velocity):
    """Separate with a lateral cut, retreat, pivot or across-body floor pass."""
    actor, floor = game.handler, game.floor
    a = floor.t
    x = floor.xy[a, actor]
    f = unit(np.asarray(game.rim()[:2])-x)
    r = side*right(f)
    if move == "pump_fake_drive":
        game.hold(48)
        u = np.linspace(0., np.pi, 49)
        game.ball[a:a+49, 2] += .44*np.sin(u)**2
        game.event("pump_fake", actor, a+24)
        game.drive(destination, cycles=2)
        return game.t
    if move not in ("euro_step", "spin_move", "behind_back_drive", "stepback_three"):
        count = max(1, round(np.linalg.norm(x-destination)/1.75))
        game.drive(destination, cycles=count)
        return game.t
    length = int(max(98, np.linalg.norm(x-destination)*HZ/2.9))
    plant = length//2
    middle = (x+destination)*.5
    if move == "stepback_three":
        middle = x + .39*f
        # A cubic retreat starting and ending at rest peaks at 1.5
        # times its mean speed. Reserve enough time for the push and
        # brake, measuring from the actual forward plant.
        retreat = np.linalg.norm(destination-middle)
        length = plant + max(49, int(np.ceil(1.5*retreat*HZ/3.75)))
    else:
        middle += (.72 if move == "euro_step" else .49)*r
    t = np.arange(length+1)
    # Leave the defender at the change of direction. Keep driving through
    # the cut and into the two-step gather on a running finish.
    approach = [(0, x, floor.velocity[actor])]
    cut = (destination-x)*HZ/length
    gather = length
    yaw = np.full(len(t), np.arctan2(f[1], f[0]))
    if move == "stepback_three":
        # Sell the drive, then stop over the lead foot. The second
        # bounce comes back while the shooter still has ground to cover.
        approach.append((plant-19, middle-.14*f, 1.8*f))
        cut = np.zeros(2)
        gather = length-min(36, (length-plant)//2)
        yaw -= side*curve(t, [(0, [0.], [0.]), (plant, [.32], [0.]),
                              (gather, [0.], [0.])])[:, 0]
    xy = curve(t, [*approach, (plant, middle, cut), (length, destination, exit_velocity)])
    if move == "behind_back_drive":
        # Sell the outside lane before turning the shoulders back into
        # the seam as the bounce crosses behind the hips.
        yaw += side*curve(t, [(0, [0.], [0.]), (round(.26*length), [-.51], [0.]),
                              (round(.62*length), [.21], [0.]), (length, [0.], [0.])])[:, 0]
    if move == "spin_move":
        u = t/length
        yaw += side*2*np.pi*u*u*(3.-2*u)
    facing = np.column_stack((np.cos(yaw), np.sin(yaw)))
    _lock(game, actor, a, xy, facing)
    game.advance(a+gather, destination, "drive")
    if gather < length:
        game.advance(a+length, destination, "shoot")
    game.event("move", actor, a+plant, kind=move)
    if move == "stepback_three":
        game.event("stepback", actor, a+plant)
    # Controlled bounces use the same impulses and floor as every other pass.
    primary = int(side > 0)
    count = max(1, round(gather/57))
    edges = np.linspace(0, gather, count+1).astype(int).tolist()
    for i, (start, stop) in enumerate(itertools.pairwise(edges)):
        switch = move == "behind_back_drive" and i == 0
        k = start+12
        end_hand = 1-primary if switch else primary
        lateral = right(facing[k])*(2*primary-1)
        if move == "spin_move":
            # Reach across the turn, then receive outside the hips. Shorten
            # the last return to leave room for the gather.
            ahead, across = .60, .10 if i == 0 else .26
            catch, wide = (.40, .62) if i == 0 else (.04, .50)
        elif switch:
            # Cross behind the trailing foot, keeping both wrists out of
            # the spine as the other hand takes over.
            ahead, across, catch, wide = -.50, .38, -.49, .31
        elif move == "behind_back_drive":
            ahead, across, catch, wide = .01, .59, .29, .48
            if i == 1:
                # Bounce beside the trailing hip, away from the
                # defender stepping across the driving lane.
                ahead, across = -.15, .53
            if i == count-1:
                # The other hand joins at the gather. Aim the final bounce
                # outside the advancing shin and back in front of the chest
                # so the joining arm can reach around the ribcage.
                catch, wide = .58, .27
        else:
            ahead, across, catch, wide = .36, .38, .33, .32
            if move == "stepback_three":
                # Keep the returning bounce clear of the lowered shoulder.
                catch, wide = .49, .38
        launch = xy[k]+ahead*facing[k]+across*lateral
        contact = xy[stop]+catch*facing[stop]+wide*(2*end_hand-1)*right(facing[stop])
        # Keep the handoff behind the waist. The receiving hand rides
        # the upward velocity of the first bounce before pushing down.
        # A chest-high return during that sweep flips the elbow over
        # the shoulder as the ball rounds the hip.
        stature = game.actors[actor]["height"]
        low_push = move == "behind_back_drive" and i == 1
        push_height = .41 if low_push else .56
        if move == "stepback_three" and abs(start-plant) <= 19:
            # The shoulder drops over the ball on the braking plant.
            # Push from waist height to leave room for the bent elbow.
            push_height = .50
        point = np.r_[launch, push_height*stature]
        target = np.r_[contact, (.45 if switch else .57)*stature]
        velocity = bounce_aim(point, target, stop-k, court=game.court)
        ball = flight(point, velocity, stop-k, court=game.court)
        # An opening behind-the-back dribble starts beside the lead hip.
        # Pulling the ball from a two-hand chest hold to the far side of
        # the hip in the first 100 ms forced an immediate elbow reversal.
        incoming = [0., 0., 1.]
        if switch and not a:
            game.ball[0] = game.grip(actor, 0, ahead=-.04, across=.53, height=.535)
            game.targets[0, actor, primary] = game.ball[0] + game.court.ball_radius*np.array([0., 0., 1.])
            incoming = np.r_[-2.*f, -1.5]
        game.ball[a+start:a+k] = curve(t[start:k], [
            (start, game.ball[a+start], incoming), (k, point, velocity)])
        if switch and a:
            u = np.linspace(0., 1., k-start+1)
            # Sweep down and out around the hip, keeping the wrist far
            # enough below the shoulder for the elbow to stay folded.
            game.ball[a+start:a+k] += np.sin(np.pi*u[:-1, None])**2*np.r_[.25*lateral, -.19]
        game.ball[a+k:a+stop+1] = ball.positions
        game.owner[a+start:a+stop+1] = actor
        game.hands[a+start:a+stop+1, actor] = False
        game.hands[a+start:a+k+1, actor, primary] = True
        game.hands[a+stop, actor, end_hand] = True
        offset = game.court.ball_radius*(np.r_[.6*f, .8] if switch else np.array([0., 0., 1.]))
        tuck = slice(a+start+1, a+k+1)
        game.targets[tuck, actor, primary] = game.ball[tuck]+offset
        game.targets[a+stop, actor, end_hand] = game.ball[a+stop]+offset
        release = game.event("dribble", actor, a+k, velocity=velocity.tolist())
        _event_trace(game, ball, a+k, actor)
        if len(ball.events) == 1 and ball.events[0]["type"] == "bounce":
            game.dribbles.append((a+start, a+k, a+stop, release, game.events[-1]))
        game.event("receive", actor, a+stop)
        primary = end_hand
    return a+gather


def _prepare(game, start, outcome):
    """Place the initial attack and trail defender before the first tick."""
    rim = game.rim()
    f = np.array([1., 0.])
    r = game.side*right(f)
    if game.t:
        return
    xy = game.xy.copy()
    if start == "outlet_break":
        xy[:4] = [[-9.8, .5], [-7., -.5], [2.4, 2.1], [1., 3.5]]
        xy[:4, 1] *= game.side
    elif outcome in ("alley_oop", "alley_oop_layup", "putback"):
        xy[0] = rim[:2]-f*3.2+r*2.3
        xy[1] = xy[0]+f*1.1+r*.98
        xy[2] = rim[:2]-f*3.25-r*1.4
        xy[3] = xy[2]+f*.12-r*1.
    else:
        depth = game.court.arc-.81 if start == "stepback_three" else 4.9
        if start == "reverse_layup":
            depth = 1.75
        lateral = 3.85 if start == "reverse_layup" else 1.32
        xy[0] = rim[:2]-f*depth+r*lateral
        xy[1] = xy[0]+f*1.22-r*.89
    game.set_start(xy, 0)


def _transfer(game, outcome):
    """Meet a lob or a live offensive rebound above the floor."""
    shooter = game.handler
    rim = game.rim()
    f = unit(rim[:2]-game.xy[shooter])
    target = next(int(i) for i in sides(shooter)[0] if i != shooter)
    if game.t:
        # Subsequent requests can begin just after an inbound at the other
        # end. Let both players cover that ground before asking for a lob.
        options = [int(i) for i in sides(shooter)[0] if i != shooter]
        target = min(options, key=lambda i: np.linalg.norm(rim[:2]-game.xy[i]))
        wing = rim[:2] - f*3.5 + right(f)*1.8
        lane = rim[:2] - f*3. + right(f)*(-1.2)
        distance = max(np.linalg.norm(wing-game.xy[shooter]),
                       np.linalg.norm(lane-game.xy[target]))
        cycles = max(1, int(np.ceil(distance/1.6)))
        steps = cycles*(15 + round(47./np.sqrt(game.pace)))
        path = curve(np.arange(steps+1), [
            (0, game.xy[target], game.floor.velocity[target]),
            (steps, lane, f*1.8)])
        _lock(game, target, game.t, path, unit(rim[:2]-path))
        game.drive(wing, cycles)
        f = unit(rim[:2]-game.xy[shooter])
    initial = game.t
    send = initial+55
    putback = outcome == "putback"
    layup = outcome == "alley_oop_layup"
    game.advance(send, game.xy[shooter], "shoot" if putback else "pass", target=target)
    if putback:
        game.event("gather", tick=initial)
        shooting.gather(game, initial, send, "set_shot")
    else:
        game.carry(initial, .5, .06, .81)
    launch = game.ball[send]
    if putback:
        v = aim(launch, rim-np.r_[.25*f, 0.], 103)
        shooting.push(game.ball, send, v, game.targets[:, shooter])
        path = shot(launch, v, 205, rim, court=game.court)
        hit = next((e["tick"] for e in path.events if e["type"] == "rim_hit"), None)
        if not hit:
            raise Infeasible("First attempt did not draw iron")
        catch = next((k for k in range(hit+1, len(path.positions)) if path.positions[k, 2] <= 2.58), None)
        if catch is None or any(e["type"] == "score" and e["tick"] <= catch for e in path.events):
            raise Infeasible("No live offensive rebound")
        game.event("release", velocity=v.tolist(), kind="jumper")
        game.event("miss", tick=send+hit, kind="jumper", outcome="miss_jumper")
    else:
        catch = max(94, round(HZ*np.linalg.norm(launch[:2]-rim[:2])/7.5))
        # Meet the lower lob farther from the rim. The receiver needs
        # clearance for an upward release rather than a downward dunk.
        gap = np.r_[1.35*f, .48] if layup else np.r_[.36*f, .19]
        v = aim(launch, rim-gap, catch)
        path = flight(launch, v, catch, court=game.court)
        game.event("pass", target=target, velocity=v.tolist(), kind="lob")
    contact = path.positions[catch]
    receive = send+catch
    release = receive+16
    actor_height = game.actors[target]["height"]
    reach = (rim[2]+.21-shooting.dunk_level(actor_height, game.court.ball_radius)*actor_height if not putback else .63)
    center = contact[:2]-.32*f
    speed = 1.08*f
    if not putback:
        # Lead with the shooting shoulder, leaving the falling ball a clear
        # column alongside the head during the descent.
        lateral = (-1 if game.actors[target]["left_handed"] else 1)*right(f)
        center = rim[:2]-.39*f-.28*lateral
        speed = .93*f-.42*lateral
        if layup:
            reach = float(np.clip(2.76-1.04*actor_height, .48, .77))
            center = rim[:2]-1.56*f-.23*lateral
            speed = 1.32*f
    takeoff = receive-(26 if not putback else 20)
    plant = _rise(game, target, takeoff, release, center, speed, reach, f)
    xy = curve(np.arange(send, takeoff), [(send, game.xy[target], game.floor.velocity[target]),
                                          (takeoff, plant, speed)])
    # Keep the jump lock while extending its approach backward to the pass.
    game.floor.xy[send:takeoff, target] = xy
    game.floor.facing[send:takeoff, target] = headings(
        np.arange(send, takeoff), [(send, game.floor.facing[send, target]), (takeoff, f)])
    game.advance(receive, game.xy[shooter], "pass", target=target)
    game._trace(path, send, receive)
    game.owner[send:receive] = -1
    game.give(target)
    game.event("catch", kind="offensive" if putback else "lob")
    game.event("gather")
    if not putback:
        game.hands[receive, target, 1-game.primary] = False
    if putback:
        game.shot_clock = game.court.shot_clock_reset
        game.drives = game.passes = 0
        game.event("rebound", kind="offensive", offensive=True)
    game.advance(release, center, "shoot")
    if layup or putback:
        level, ahead = 1.18, .211
        if layup:
            # With the flight already committed, pitch the reach toward
            # the hoop to keep the lob finish below the rim. Preserve the
            # distance from the raised shoulder to the ball.
            ceiling = rim[2]-.5*game.court.ball_radius-game.floor.jump[release, target]
            level = min(level, ceiling/actor_height)
            reach_sq = (.211-.025)**2 + (1.18-.825)**2
            ahead = .025 + np.sqrt(reach_sq-(level-.825)**2)
        game.carry(receive, ahead*actor_height, .139*actor_height, level, one=True)
    else:
        level = (rim[2]+.21-game.floor.jump[release, target])/actor_height
        game.carry(receive, .39, .28, level, one=True)
    ticks = np.arange(receive, release+1)
    radial = np.tile(-np.r_[f*.6, .8], (len(ticks), 1))
    if not (layup or putback):
        radial = shooting.dunk_grip(radial, np.r_[f, 0.], np.r_[lateral, 0.], ticks-release)
    game.targets[ticks, target, game.primary] = game.ball[ticks]+game.court.ball_radius*radial
    return outcome


def _finish(game, move, outcome):
    actor = game.handler
    side = game.side
    rim = game.rim()
    front = np.array([np.sign(rim[0]), 0.])
    across = right(front)*side
    kind = outcome.split("_", 1)[-1]
    if outcome == "block":
        kind = "jumper"
    depth = {"three": game.court.arc+.59, "floater": 3.57, "hook": 2.36,
             "jumper": 3.09, "dunk": .39}.get(kind, 1.6)
    lateral = .85
    if move == "reverse_layup":
        depth, lateral = .12, -1.18
    elif kind == "dunk":
        lateral = -.28
    elif move == "running_bank":
        depth, lateral = 2.75, 1.8
    goal = rim[:2] - depth*front + lateral*across
    f = unit(rim[:2]-goal)
    release_facing = f if kind != "hook" else unit(f*.33 + right(f)*side)
    if kind == "dunk":
        release_facing = front
    dunk = kind == "dunk"
    height = game.actors[actor]["height"]
    lift = rim[2]+.21-shooting.dunk_level(height, game.court.ball_radius)*height if dunk else .37
    rise = round(HZ*np.sqrt(2*lift/GRAVITY)) if dunk else 24
    speed = f*(1.41 if kind not in ("three", "hook", "jumper") else -.16)
    if kind == "layup":
        speed = 2.15*front - .28*across
    if dunk:
        speed = .76*front - .4*across
    if move == "reverse_layup":
        speed = -2.41*across
    # Set the end of the drive at the final plant, allowing forward momentum
    # to carry a runner to the desired release without an airborne turn.
    plant = goal-speed*rise/HZ
    # Receive the last bounce a stride before the plant instead of
    # stopping at takeoff and backing up to create forward velocity.
    stride = speed if kind == "layup" else np.zeros(2)
    gather = _move(game, move, plant-stride*21/HZ, side, stride)
    begin = game.t
    settle = max(21, round(HZ*np.linalg.norm(game.xy[actor]-plant)/2.4))
    if outcome == "block":
        settle = max(settle, 68)
    takeoff, release = begin+settle, begin+settle+rise
    _rise(game, actor, takeoff, release, goal, speed, lift, release_facing)
    initial = game.xy[actor]
    ticks = np.arange(begin, takeoff)
    approach = curve(ticks, [(begin, initial, game.floor.velocity[actor]), (takeoff, plant, speed)])
    game.floor.xy[begin:takeoff, actor] = approach
    weight = np.linspace(0., 1., len(ticks))[:, None]
    game.floor.facing[begin:takeoff, actor] = unit(
        game.floor.facing[begin, actor]*(1-weight) + weight*release_facing)
    pose = move if move in ("finger_roll", "reverse_layup") else kind
    launch = shooting.gather(game, gather, release, pose)
    contest = None
    if outcome == "block":
        v = _arc(launch, rim, kind, True, court=game.court)
        contest = _plan_block(game, launch, v, release, f)
    game.event("gather", actor, gather)
    game.advance(takeoff, plant, "shoot")
    if contest is None:
        game.contest(release, goal)
    game.advance(release, goal, "shoot")
    return kind, contest


def _plan_block(game, launch, velocity, release, f):
    """Schedule the contest against the proposed release before advancing."""
    defense = sides(game.handler)[1]
    opponent = int(defense[np.linalg.norm(game.xy[defense]-launch[:2], axis=1).argmin()])
    touch = release+9
    intercept = flight(launch, velocity, touch-release, court=game.court).positions[-1]
    guard = intercept[:2]+.44*f
    h = game.actors[opponent]["height"]
    elevation = max(.27, intercept[2]-h*1.05)
    # The contest begins during the shooter's gather.
    takeoff = touch-33
    setup = game.t
    start = game.floor.xy[setup, opponent].copy()
    approach = curve(np.arange(setup, takeoff), [
        (setup, start, game.floor.velocity[opponent]), (takeoff, guard, np.zeros(2))])
    game.floor.xy[setup:takeoff, opponent] = approach
    blend = np.linspace(0., 1., takeoff-setup)[:, None]
    game.floor.facing[setup:takeoff, opponent] = unit(
        game.floor.facing[setup, opponent]*(1-blend) - blend*f)
    _rise(game, opponent, takeoff, touch, guard, np.zeros(2), elevation, -f)
    return opponent, touch, guard, f


def _block(game, velocity, contest):
    """Swat the rising ball, then collect the deflection."""
    opponent, touch, guard, f = contest
    actor, release = game.handler, game.t
    initial = flight(game.ball[release], velocity, touch-release, court=game.court)
    intercept = initial.positions[-1]
    game.event("release", actor, release, velocity=velocity.tolist(), kind="jumper")
    game.advance(touch, game.xy[actor], "shoot")
    game._trace(initial, release, touch)
    game.hands[touch, opponent, game.primary] = True
    game.targets[touch, opponent, game.primary] = intercept + game.court.ball_radius*np.r_[.8*f, .6]
    recover = touch+85
    game.advance(recover, game.xy[actor], "rebound", focus=guard, chase=opponent)
    target = game.grip(opponent, recover, .4, 0., .65)
    redirected = bounce_aim(intercept, target, recover-touch, court=game.court)
    game.event("block", opponent, touch, outcome="block", velocity=redirected.tolist())
    game._trace(flight(intercept, redirected, recover-touch, court=game.court), touch, recover)
    game.owner[release:recover] = -1
    game.give(opponent)
    game.event("catch")
    game.event("rebound", kind="defensive")


def _arc(launch, rim, kind, make, court):
    distance = np.linalg.norm(launch[:2]-rim[:2])
    extra = .55 if kind == "floater" else 0.
    hang = round(HZ*np.sqrt(2*(max(.15, rim[2]-launch[2])+1.12*distance+extra)/GRAVITY))
    if make:
        return aim(launch, rim, max(78, hang))
    for miss in (.21, -.24, .27, -.29):
        target = rim.copy()
        target[:2] += miss*right(unit(rim[:2]-launch[:2]))
        velocity = aim(launch, target, max(78, hang))
        trace = shot(launch, velocity, HZ*6, rim, court=court)
        contacts = {e["type"] for e in trace.events}
        if "rim_hit" in contacts and "score" not in contacts:
            return velocity
    raise Infeasible("Could not find a miss off the rim")


def compatible(start, outcome):
    """Whether the opening's movement can end in the requested finish."""
    default = _DEFAULT[start]
    return outcome in (default, default.replace("make_", "miss_"))


def opening(game, start, outcome=None):
    """Play a specialty opening and commit the result only after realized contact."""
    if start not in MOVES and start != "halfcourt":
        raise ValueError(f"Unsupported signature opening {start}")
    if start in MOVES:
        default = _DEFAULT[start]
        if outcome and not compatible(start, outcome):
            raise ValueError(f"{start} is incompatible with {outcome}")
        outcome = outcome or default
    elif outcome not in ("dunk", "alley_oop", "putback", "block", "make_hook", "miss_hook", "alley_oop_layup", "make_floater", "miss_floater"):
        raise ValueError("Expected a signature finish")
    _prepare(game, start, outcome)
    game.event("action", kind=start)
    if start == "outlet_break":
        receiver = int(next(i for i in sides(game.handler)[0] if i != game.handler))
        game.pass_to(receiver)
    if outcome in ("putback", "alley_oop", "alley_oop_layup"):
        kind = _transfer(game, outcome)
    else:
        kind, contest = _finish(game, start, outcome)
    release = game.t
    launch = game.ball[release]
    rim = game.rim()
    make = not outcome.startswith("miss_")
    if kind in ("dunk", "alley_oop"):
        velocity = aim(launch, rim, 10)
    elif start == "running_bank" and make:
        velocity = bank_velocity(launch, rim, court=game.court)
    else:
        velocity = _arc(launch, rim, kind, make, game.court)
    shooting.push(game.ball, release, velocity, game.targets[:, game.handler])
    if outcome == "block":
        _block(game, velocity, contest)
        return
    game.finish_shot(release, velocity, kind, make)
    result = next((e for e in game.events if e["tick"] >= release and
                   e["type"] == ("score" if make else "miss")), None)
    if result is not None:
        result["outcome"] = outcome
