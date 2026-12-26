"""Propose grip points, then connect them with independently simulated flights."""
from dataclasses import dataclass
import numpy as np

from .dimensions import court_for
from .physics import GRAVITY, aim, bounce_aim, flight, shot as simulate_shot
from .routes import curve, right, unit
from .timeline import HZ


@dataclass
class Ball:
    path: np.ndarray
    owner: np.ndarray
    hands: np.ndarray
    targets: np.ndarray
    events: list


def propose(req, choice, tracks, compact=0.):
    court = court_for(req.get("court", "nba"), req.get("board_shape", "rect"), req.get("environment"))
    t = np.arange(req["ticks"])
    n = len(t)
    timing = choice["times"]
    scenario = req["scenario"]
    side = 1 if req["hand"] == "right" else -1
    primary = int(side > 0)
    owner = np.full(n, req["owner"])
    hands = np.zeros((n, len(tracks), 2), bool)
    ball = np.zeros((n, 3))
    events = []
    zero = np.zeros(3)
    targets = np.zeros((n, len(tracks), 2, 3))
    for i, a in enumerate(tracks):
        for hand in range(2):
            radial = (2*hand-1)*right(a.facing) - .65*a.facing
            targets[:, i, hand] = unit(np.c_[radial, np.full(n, -.26)])

    def grip(i, k, ahead, across, height):
        actor = tracks[i]
        xy = actor.xy[k] + actor.facing[k]*(ahead-compact) + side*right(actor.facing[k])*across
        return np.r_[xy, req["actors"][i]["height"]*height + actor.jump[k]]

    def connect(kind, actor, a, b, destination, bounce=False):
        velocity = (bounce_aim(ball[a], destination, b-a, court=court) if bounce
                    else aim(ball[a], destination, b-a))
        shot = kind == "release"
        if np.linalg.norm(velocity) > (24 if kind == "pass" else 16):
            raise ValueError(f"Excessive {kind} speed")
        end = n-1 if shot else b
        trace = (simulate_shot(ball[a], velocity, max(end, b+18)-a, req["rim"], court=court)
                 if shot else flight(ball[a], velocity, b-a, court=court))
        if shot and not any(e["type"] == "score" for e in trace.events):
            raise ValueError("Requested clean shot missed")
        if not shot and np.linalg.norm(trace.positions[-1]-destination) > 1e-6:
            raise ValueError("Missed catch")
        ball[a:end+1] = trace.positions[:end+1-a]
        events.append(dict(type=kind, tick=a, actor=actor, velocity=velocity.tolist()))
        for event in trace.events:
            event.update(actor=actor, tick=event["tick"]+a)
            if "contact_tick" in event:
                event["contact_tick"] += a
            if event["tick"] < n:
                events.append(event)
        return velocity

    if scenario == "stepback":
        gather = timing["gather"]
        ball[0] = req["ball"]
        hands[:gather, 0, primary] = True
        # Short hand controls alternate with detached floor bounces. Possession
        # remains with the shooter throughout the approach and separation.
        cycle = np.linspace(0, gather, max(2, round(gather/61)+1)).astype(int)
        for a, b in zip(cycle.tolist(), cycle[1:].tolist()):
            start = a+13
            ball[start] = grip(0, start, .38, .31, .56)
            catch = grip(0, b, .42, .22, .55)
            v = connect("dribble", 0, start, b, catch, True)
            initial = req.get("ball_velocity", zero) if a == 0 else [0., 0., 1.9]
            ball[a:start] = curve(t[a:start], [(a, ball[a], initial), (start, ball[start], v)])
            hands[start+1:b, 0] = False
            events.append(dict(type="receive", actor=0, tick=b))
            last = b + 13
        mix = np.clip((t-gather)/13., 0, 1)[:, None]
        palm = targets[:, 0, primary]
        palm[:] = unit((1-mix)*[0., 0., 1.] + mix*palm)
        begin = [(gather, ball[gather], np.array([0., 0., 2.]))]
    else:
        send, catch = timing["pass"], timing["catch"]
        if send+12 >= catch:
            raise ValueError("Pass window too short")
        owner[send:catch] = -1
        owner[catch:] = 0
        hands[:send+1, 2] = True
        hands[catch:, 0] = True
        outlet = scenario == "outlet"
        ball[send] = grip(2, send, .71, 0, .84 if outlet else .69)
        destination = grip(0, catch, .59, .16 if outlet else -.14, .84 if outlet else .65)
        v = connect("pass", 2, send, catch, destination, bounce=not outlet)
        wind = send-13
        ball[:send] = curve(t[:send], [
            (0, req["ball"], req.get("ball_velocity", zero)),
            (wind, grip(2, wind, .36, .04, .77), zero),
            (send, ball[send], .62*v)])
        events.append(dict(type="catch", tick=catch, actor=0))
        gather = catch+12
        receive_v = (ball[catch]-ball[catch-1])*HZ
        begin = [(catch, ball[catch], .38*receive_v),
                 (gather, grip(0, gather, .39, .04, .67), np.r_[tracks[0].xy[gather+1]-tracks[0].xy[gather], 0]*HZ)]

    events.append(dict(type="gather", tick=gather, actor=0))
    if scenario == "outlet":
        # Secure into the running pocket, then put the ball on the floor.
        last = min(n-1, gather+18)
        ball[gather] = begin[-1][1]
        goal = grip(0, last, .4, .22, .54)
        stride = tracks[0].xy[last] - tracks[0].xy[last-1]
        pocket = (last, goal, np.r_[stride*HZ, 0.])
        ball[begin[0][0]:last+1] = curve(t[begin[0][0]:last+1], begin + [pocket])
        hands[gather+6:, 0, 1-primary] = False
        mix = np.clip((t-gather)/15., 0, 1)[:, None]
        palm = targets[:, 0, primary]
        palm[:] = unit((1-mix)*palm + mix*[0, 0, 1])
        for k in range(last+1, n):
            ball[k] = grip(0, k, .4, .22, .54)
        while last+12 < n:
            b = min(last+55, n-1)
            target = grip(0, b, .4, .22, .54)
            # Keep aiming at the next hand control even when the clip ends
            # while the ball is detached and the receiver is still running.
            target[:2] += (last + 55 - b) * stride
            v = bounce_aim(ball[last], target, 55, court=court)
            trace = flight(ball[last], v, n-last-1, court=court)
            events.append(dict(type="dribble", tick=last, actor=0, velocity=v.tolist()))
            for e in trace.events:
                if e["tick"] <= 55:
                    e.update(actor=0, tick=e["tick"]+last, contact_tick=e["contact_tick"]+last)
                    events.append(e)
            hands[last+1:last+55, 0] = False
            ball[last:b+1] = trace.positions[:b-last+1]
            if last+55 < n:
                events.append(dict(type="receive", actor=0, tick=b))
            last = b + 13
    else:
        release = timing["release"]
        if release - gather < 23:
            raise ValueError("Insufficient time to gather")
        owner[release:] = -1
        hands[gather:release+1, 0] = True
        hands[release+1:, 0] = False
        hands[release-10:, 0, 1-primary] = False
        # Rotate the shooting palm underneath the ball as the guide hand
        # leaves. Constrain the palm surface, not the wrist or fingertips.
        shoot = np.c_[-.56*tracks[0].facing, -np.ones(n)]
        u = np.clip((t-gather)/max(1, release-gather-9), 0, 1)[:, None]
        offset = targets[:, 0, primary]
        offset[gather:] = unit(offset*(1-u) + unit(shoot)*u)[gather:]
        ball[release] = grip(0, release, .43, .16, 1.076)
        arc = np.linalg.norm(ball[release, :2] - req["rim"][:2])
        rise = req["rim"][2] - ball[release, 2]
        hang = round(HZ*np.sqrt(2*(rise + 1.1*arc)/GRAVITY))
        v = connect("release", 0, release, release+hang, req["rim"])
        set_tick = release-16
        ball[begin[0][0]:release] = curve(t[begin[0][0]:release], begin + [
            (set_tick, grip(0, set_tick, .4, .13, .90), [0., 0., 3.]),
            (release, ball[release], .7*v)])
    return Ball(ball, owner, hands, ball[:, None, None] + court.ball_radius*targets, events)
