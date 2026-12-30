"""Seeded full-court simulation with optional directed opening possessions."""
from __future__ import annotations

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np

from . import offball, physics, shooting
from .body import FOLD_TICKS, solve
from .dimensions import COURTS, court_for
from .dribble import clear_dribbles
from .gait import blur, runs
from .play import plan, request
from .possession import propose
from .official import out_bounce, shot_points
from .vocabulary import Infeasible
from .routes import SCENARIOS, right, routes, unit
from .strategy import DEFENSES, distance, evaluate, pass_timing, shot_ticks, sides
from .team import CONTEST_GAP, Floor, lineup, opening as formation
from .timeline import HZ, JOINTS, Replay, rng
from .tracks import BallTrack


def _ease(t):
    return t*t*(3.-2.*t)


def _roll_grip(ball, active, targets, radius=physics.RADIUS):
    """Turn the supporting palm around the sphere without changing ball flight.

    Switching between a two-hand catch and the top of a dribble can instantly
    change the requested surface normal. Interpolate over a tenth of a second
    within the same uninterrupted contact. Leave all isolated touches alone.
    """
    offsets = targets-ball[:, None]
    for hand in range(2):
        for start, stop in runs(active[:, hand]):
            radial = offsets[start:stop, hand]
            jumps = np.flatnonzero(np.linalg.norm(np.diff(radial, axis=0), axis=1) > .055)
            for change in jumps:
                a = max(0, min(change-5, len(radial)-13))
                b = min(len(radial)-1, a+12)
                u = _ease(np.linspace(0., 1., b-a+1))[:, None]
                radial[a:b+1] = radius*unit((1.-u)*radial[a] + u*radial[b])
    return ball[:, None] + offsets


class Game(BallTrack):
    """Mutable planning window, published as a single sampled Replay.

    Plays call these methods instead of writing to the state. Only the modules that
    define `Game`, `BallTrack` and `Floor` assign to it.
    """

    def __init__(self, scenario, seed, duration, pace, hand, defense, court, *, warmup=0.,
                 board_shape="rect", environment=None):
        if not np.isfinite(warmup) or warmup < 0:
            raise ValueError('Expected finite nonnegative warmup seconds')
        self.preroll = round(warmup*HZ)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a positive finite duration")
        if scenario not in (*SCENARIOS, "live"):
            raise ValueError(f"Unknown opening {scenario}")
        if hand == "random":
            hand = "left" if rng(seed, "hand:0").random() < .18 else "right"
        if not np.isfinite(pace) or pace <= 0 or hand not in ("left", "right"):
            raise ValueError("Expected positive finite pace and a valid shooting hand")
        requested_pace = float(pace)
        # Keep enough time for a plant, a single floor bounce and recovery.
        pace = float(np.clip(pace, .6, 1.8))
        defense = "zone_23" if defense == "zone" else defense
        court = "nba" if court == "pro" else court
        if defense not in DEFENSES or court not in COURTS:
            raise ValueError("Unknown coverage or court")
        self.end = max(0, round(duration*HZ)-1)
        self.seed, self.pace, self.court = seed, pace, court_for(court, board_shape, environment)
        self.side = 1 if hand == "right" else -1
        self.primary = int(self.side > 0)
        self.handler = self.possession = self.drives = self.passes = 0
        self.previous = -1
        self.reset_clock = self.court.shot_clock
        self.game_clock = {"nba": 720., "ncaa": 1200.}.get(court, 600.)
        self.shot_clock = self.reset_clock
        self.score = [0, 0]
        self.events, self.decisions, self.clocks = [], [], []
        self.dribbles = []
        self.reads, self.aims = rng(seed, "reads"), rng(seed, "aims")
        self.moves = rng(seed, "ball_handling")
        self.hold_rng = rng(seed, "triple_threat")
        self._held_since_touch = False
        self._touch_dribbled = False
        self.meta = dict(scenario=scenario, source="game", seed=seed, court=court,
                         rim=list(self.court.rim), defense=defense, hand=hand, pace=requested_pace,
                         effective_pace=pace, warmup_ticks=self.preroll, board_shape=board_shape,
                         environment=environment, ball_radius=self.court.ball_radius)
        self.style = rng(seed, "strides").uniform([0., .95], [1., 1.06], (13, 2))
        n = self.end + 1 + 20*HZ  # finish the last planned action before cropping
        super().__init__(n)
        self.actors = lineup(seed, hand=hand)
        self.floor = Floor(n, self.court, seed, defense, pace, formation(seed, self.court, scenario, hand))
        if scenario == "live":
            self.set_start(self.floor.xy[0], 0)
        else:
            self._directed(scenario, hand)

    def _directed(self, scenario, hand):
        req = request(scenario, self.seed, 1., hand)
        # Directed windows also have a fixed landing horizon and starting
        # velocity. Rescale the requested event intervals, never gravity.
        rate = float(np.clip(self.pace, .91, 1.5))
        req["pace"] = rate
        req["windows"] = {name: [round(t/rate) for t in bounds]
                          for name, bounds in req["windows"].items()}
        req.update({k: self.meta[k] for k in ("rim", "court", "board_shape", "environment")})
        result = plan(req)
        choices = result.meta["attempts"]
        best = next(x for x in choices if x.get("committed"))
        group, _ = routes(req, best)
        ball = propose(req, best, group, best["compact"])
        self.meta.update(request=req, attempts=choices)
        self.actors = lineup(self.seed, req["actors"], hand)
        for i in range(len(group)):
            self.style[i] = best["phase"]+.23*i+.5*(self.side < 0), best["cadence"]
        self.floor = Floor(len(self.owner), self.court, self.seed, self.floor.defense, self.pace,
                           self.floor.xy[0].copy(), group)
        release = next(e for e in result.events if e["type"] in ("release", "dribble")
                       and (scenario == "outlet" or e["type"] == "release"))
        stop = release["tick"]
        self.handler = req["owner"]
        self.event("possession", team=0, number=0)
        self.events.extend(e for e in result.events if e["tick"] < stop or e["type"] == "land")
        self.ball[:stop+1] = ball.path[:stop+1]
        self.owner[:stop+1] = ball.owner[:stop+1]
        self.hands[:stop+1, :len(group)] = ball.hands[:stop+1]
        self.targets[:stop+1, :len(group)] = ball.targets[:stop+1]
        if self.handler:
            self.advance(best["times"]["catch"], self.floor.xy[0, self.handler], "pass", target=0)
            self.handler = 0
        self.advance(stop, self.floor.xy[stop, 0], "drive")
        # Release unused recovery tracks. Preserve ballistic horizontal travel
        # until the first grounded tick for players still aloft.
        for i, track in enumerate(group):
            ground = np.flatnonzero(track.jump[stop:] == 0.)
            self.floor.locked[i] = stop+int(ground[0]) if len(ground) else len(track.xy)-1
        if scenario == "outlet":
            self.drive(self.rim()[:2], 2)
        else:
            self.finish_shot(stop, release["velocity"], "layup" if scenario == "layup" else "three")

    @property
    def t(self):
        return self.floor.t

    @property
    def xy(self):
        return self.floor.xy[self.t]

    def rim(self):
        return np.r_[self.floor.hoop(self.handler), self.court.rim[2]]

    def _control(self, actor):
        self.handler = int(actor)
        self.primary = int(not self.actors[actor]["left_handed"])
        self.side = 2*self.primary-1

    def set_start(self, xy, handler):
        if self.t:
            raise ValueError("Opening has already been committed")
        self.floor.xy[0, :len(xy)] = xy
        self._control(handler)
        self.floor.facing[0] = unit(self.xy[handler]-self.xy)
        self.floor.facing[0, handler] = unit(self.rim()[:2]-self.xy[handler])
        self._held_since_touch = False
        self._touch_dribbled = False
        self.ball[0] = self.grip(handler, 0)
        self.owner[0] = handler
        self.hands[0] = False
        self.hands[0, handler] = True
        self.events[:] = [e for e in self.events if e["type"] != "possession"]
        self.event("possession", team=handler%2, number=self.possession)

    def start_moving(self, actor, velocity):
        """Open with a player already in motion."""
        self.floor.velocity[actor] = velocity
        self.actors[actor]["velocity"] = velocity.tolist()

    def event(self, type, actor=None, tick=None, **kw):
        event = dict(type=type, actor=int(self.handler if actor is None else actor),
                     tick=int(self.t if tick is None else tick), **kw)
        self.events.append(event)
        return event

    def advance(self, stop, goal, action, paused=False, **kwargs):
        if not self.t <= stop < len(self.owner):
            raise ValueError("Action outside simulation window")
        dt = 0. if paused else (stop-self.t)/HZ
        self.clocks.append(dict(tick=self.t, shot=self.shot_clock, game=self.game_clock,
                                paused=bool(paused), action=action, handler=int(self.handler),
                                target=int(kwargs.get("target", -1)),
                                marks=list(map(int, self.floor.marks))))
        self.floor.move(stop, self.handler, goal, action, **kwargs)
        self.shot_clock = max(0., self.shot_clock-dt)
        self.game_clock = max(0., self.game_clock-dt)

    def grip(self, actor, ticks, ahead=.39, across=0., height=.68):
        forward = self.floor.facing[ticks, actor]
        pos = self.floor.xy[ticks, actor] + ahead*forward + self.side*across*right(forward)
        z = self.actors[actor]["height"]*height + self.floor.jump[ticks, actor]
        return np.concatenate((pos, np.asarray(z)[..., None]), axis=-1)

    def carry(self, start, ahead=.39, across=0., height=.68, *, one=False):
        actor = self.handler
        ticks = np.arange(start+1, self.t+1)
        u = _ease(np.minimum(1., (ticks-start)/min(19, max(1, self.t-start))))[:, None]
        grip = self.grip(actor, ticks, ahead, across, height)
        residual = self.ball[start]-self.grip(actor, start, ahead, across, height)
        self.ball[ticks] = grip + residual*(1.-u)
        self.owner[ticks] = actor
        self.hands[ticks, actor, self.primary] = True
        self.hands[ticks, actor, 1-self.primary] = not one

    def _clear_shoulders(self, ticks):
        """Keep a ball raised from, or lowered into, a dribble off the shoulder.

        A folded arm cannot hold the ball any closer. Moving it straight
        past the joint would whip the forearm over in a couple of ticks.
        """
        actor, height = self.handler, self.actors[self.handler]["height"]
        forward = self.floor.facing[ticks, actor]
        gap = self.ball[ticks, :2] - self.floor.xy[ticks, actor]
        ahead = (gap*forward).sum(1) - .075*height
        side = abs((gap*right(forward)).sum(1)) - .1*height
        rise = self.ball[ticks, 2] - self.floor.jump[ticks, actor] - .815*height
        room = np.sqrt(np.maximum(0., (.2*height)**2 - side**2 - rise**2))
        push = np.where(room > 0., np.maximum(0., room-ahead), 0.)
        if not push.any():
            return
        # Swing out early and settle back, reaching the last tick unchanged.
        reach = 6
        padded = np.pad(push, reach)
        push = np.lib.stride_tricks.sliding_window_view(padded, 2*reach+1).max(1)
        edge = np.minimum(ticks-ticks[0]+1, ticks[-1]-ticks)/8
        push = (blur(push, 15)*_ease(np.minimum(1., edge)))[:, None]*forward
        # Do not swing the ball into a defender who is already up close.
        heads = np.delete(self._heads(ticks), actor, axis=1)
        path = self.ball[ticks]
        space = np.linalg.norm(path[:, None]-heads, axis=2).min()
        for share in (1., .8, .6, .4, .2):
            trial = path.copy()
            trial[:, :2] += share*push
            if np.linalg.norm(trial[:, None]-heads, axis=2).min() >= min(space, .32):
                self.ball[ticks] = trial
                break

    def hold(self, ticks, goal=None, paused=False, *, ahead=.39, across=0., height=.68):
        start = self.t
        dest = self.xy[self.handler] if goal is None else goal
        self.advance(start+ticks, dest, "hold", paused)
        self.carry(start, ahead=ahead, across=across, height=height)

    def give(self, actor):
        previous = self.handler
        self._control(actor)
        self._held_since_touch = False
        self._touch_dribbled = False
        self.owner[self.t] = actor
        self.hands[self.t] = False
        self.hands[self.t, actor] = True
        if actor%2 != previous%2:
            self.shot_clock = self.reset_clock
            self.floor.marks = np.argsort(self.floor.marks)
            self.possession += 1
            self.reset_touches()
            self.event("possession", team=actor%2, number=self.possession)
        else:
            self.previous = previous

    def reset_touches(self):
        """Forget the drives and passes that shape the next read."""
        self.drives = self.passes = 0
        self.previous = -1

    def second_chance(self, shot):
        """Keep the possession after an offensive rebound with a fresh shot clock."""
        self.shot_clock = shot
        self.drives = self.passes = 0

    def set_clock(self, *, game=None, shot=None):
        self.game_clock = self.game_clock if game is None else game
        self.shot_clock = self.shot_clock if shot is None else shot

    def freeze_clock(self, first):
        """Charge no time to the actions from index first onward."""
        for entry in self.clocks[first:]:
            entry.update(game=self.game_clock, shot=self.shot_clock, paused=True)

    def stop_clock(self, tick):
        """Split the action at the whistle without losing its lineup or target."""
        i = max(i for i, c in enumerate(self.clocks) if c["tick"] <= tick)
        state = self.clocks[i].copy()
        elapsed = 0 if state["paused"] else (tick - state["tick"]) / HZ
        self.set_clock(game=max(0.0, state["game"] - elapsed), shot=max(0.0, state["shot"] - elapsed))
        if tick > state["tick"]:
            i += 1
            state["tick"] = tick
            self.clocks.insert(i, state)
        self.freeze_clock(i)

    def relabel_action(self, action):
        """Correct what the current action turned out to be."""
        self.clocks[-1]["action"] = action

    def cut(self):
        """Mark an edit in the footage at the current tick."""
        self.meta.setdefault("cuts", []).append(self.t)

    def add_points(self, team, points):
        self.score[team] += points
        return self.score.copy()

    def void_scores(self):
        """Count the baskets so far as practice."""
        for e in self.events:
            if e["type"] == "score":
                e.update(type="practice_basket")
                for key in ("score", "outcome", "points"):
                    e.pop(key, None)
        self.score = [0, 0]

    def follow(self, trace, start, stop):
        """Commit a simulated flight and its contacts, attributed to the handler."""
        self.ball[start:stop+1] = trace.positions[:stop+1-start]
        for raw in trace.events:
            e = dict(raw, tick=int(raw["tick"]+start), actor=self.handler)
            if "contact_tick" in e:
                e["contact_tick"] += start
            if e["tick"] <= stop and e["type"] != "score":
                self.events.append(e)

    def _protect_return(self, send, end, target, hip):
        """Estimate space along the rising half of a pivot dribble."""
        ticks = np.arange((send+end)//2, end+1)
        fraction = ((ticks-send)/(end-send))[:, None]
        start = self.ball[send, :2]
        front = start + fraction*(target[:2]-start)
        wide = start + fraction*(hip[:2]-start)
        players = self.floor.xy[ticks]
        guards = players[:, sides(self.handler)[1]]
        space = distance(front[:, None], guards).min()
        gain = distance(wide[:, None], guards).min()-space
        # Bring it beside the hip only if it clears the defender and
        # leaves the handler room to stride through the turn.
        room = distance(wide, players[:, self.handler]).min()
        protect = _ease(np.clip(min(.5-space, gain, room-.38)/.08, 0., 1.))
        return target + protect*(hip-target)

    def drive(self, goal, cycles=2, *, crossover=False):
        actor = self.handler
        for _ in range(cycles):
            start = self.t
            send = start + 15
            end = send + round(47./np.sqrt(self.pace))
            self.advance(end, goal, "drive")
            # Stay outside the knee on a regular dribble. Leave room
            # ahead of both legs when the ball changes hands.
            height = self.actors[actor]["height"]
            ahead = .255 if crossover else .18
            across = .205
            first, last = self.floor.facing[[send, end], actor]
            turn = _ease(np.clip((.7-first @ last)/.85, 0., 1.))
            outside = (first[0]*last[1]-first[1]*last[0])*self.side > 0
            # When the handling arm leads the turn, keep the return in
            # front of the new facing. On the outside of a turn, instead
            # bring the release across the front of the pivoting knee.
            forward, wide = .275, .04
            if outside:
                ahead += turn*(.285-ahead)
                across += turn*(-.075-across)
                forward, wide = (.26, -.08) if crossover else (.142, .222)
            self.tuck(start, send, ahead*height, across*height)
            pivot = turn and not outside and not crossover
            if crossover:
                self.side *= -1
                self.primary = 1-self.primary
                self.event("crossover", tick=send, receive=end,
                           hand="right" if self.primary else "left")
                crossover = False
            target = self.grip(actor, end, (.18+turn*(forward-.18))*height,
                               (.17+turn*(wide-.17))*height, .56)
            if pivot:
                hip = self.grip(actor, end, (.18+turn*(.25-.18))*height,
                                (.17+turn*(.155-.17))*height, .56)
                target = self._protect_return(send, end, target, hip)
            v = physics.bounce_aim(self.ball[send], target, end-send, court=self.court)
            trace = physics.flight(self.ball[send], v, end-send, court=self.court)
            self.follow(trace, send, end)
            self.owner[start:end+1] = actor
            self.hands[end, actor, self.primary] = True
            self.targets[end, actor, self.primary] = target+[0., 0., self.court.ball_radius]
            bounce = self.events[-1]
            release = self.event("dribble", tick=send, velocity=v.tolist())
            if len(trace.events) == 1 and bounce["type"] == "bounce":
                self.dribbles.append((start, send, end, release, bounce))
            self.event("receive", tick=end)
        self.drives += 1
        self._touch_dribbled = True

    def bounce(self, start, send, stop, trace, velocity, hand, receiver, offset):
        """Commit one planned dribble, from the push at send to the return at stop."""
        actor = self.handler
        self.place(send, trace.positions)
        self.possess(start, stop+1, actor)
        self.withdraw(start, stop+1, actor)
        self.touch(slice(start, send+1), actor, hand)
        self.touch(stop, actor, receiver)
        self.press(slice(start+1, send+1), actor, hand, offset)
        self.press(stop, actor, receiver, offset)
        release = self.event("dribble", actor, send, velocity=velocity.tolist())
        for event in trace.events:
            payload = event.copy()
            if "contact_tick" in payload:
                payload["contact_tick"] += send
            self.event(payload.pop("type"), actor, send+payload.pop("tick"), **payload)
        if len(trace.events) == 1 and trace.events[0]["type"] == "bounce":
            self.dribbles.append((start, send, stop, release, self.events[-1]))
        self.event("receive", actor, stop)

    def tuck(self, start, send, ahead, across):
        actor = self.handler
        ticks = np.arange(start+1, send+1)
        u = (ticks-start)/(send-start)
        pocket = self.grip(actor, ticks, ahead, across, .55)
        pocket[:, 2] += .073*np.sin(np.pi*u)
        pocket += (1.-_ease(u[:, None])) * (self.ball[start]-self.grip(actor, start, ahead, across, .55))
        self.ball[ticks] = pocket
        if self.ball[start, 2] > .8*self.actors[actor]["height"]:
            self._clear_shoulders(ticks)
        self.hands[ticks, actor, self.primary] = True
        self.targets[ticks, actor, self.primary] = self.ball[ticks] + [0., 0., self.court.ball_radius]

    def _meet(self, positions, ticks, guards):
        """Forward room and squared miss distance from an outstretched catch."""
        gap = positions[:, None, :2] - self.floor.xy[ticks[:, None], guards]
        facing = self.floor.facing[ticks[:, None], guards]
        forward = (gap*facing).sum(axis=2)
        lateral = (gap*right(facing)).sum(axis=2)
        heights = np.array([self.actors[g]["height"] for g in guards])
        vertical = positions[:, None, 2] - heights*.74
        return forward, (forward-.41)**2 + lateral**2 + vertical**2

    def _interception(self, send, end, trace):
        """First defender with forward reach after the pass leaves the hand."""
        guards = sides(self.handler)[1]
        elapsed = np.arange(12, end-send-2, 4)
        forward, miss = self._meet(trace.positions[elapsed], send+elapsed, guards)
        valid = (forward > .17) & (miss < .30**2)
        if valid.any():
            row, col = np.argwhere(valid)[0]
            # The search strides over several ticks of a fast pass. Close the
            # hands on the first of them within reach, not at the chest.
            near = np.arange(elapsed[row]-3, elapsed[row]+1)
            miss = self._meet(trace.positions[near], send+near, guards[col:col+1])[1]
            return int(guards[col]), int(send + near[(miss[:, 0] < .30**2).argmax()])
        return None

    def _heads(self, ticks):
        """Approximate head centres before the poses are solved."""
        floor = self.floor
        stance = floor.defend[ticks]
        heights = np.array([person["height"] for person in self.actors])
        xy = floor.xy[ticks] + (.08+.12*stance)[..., None]*floor.facing[ticks]
        z = (.91-.05*stance)*heights + floor.jump[ticks]
        return np.concatenate((xy, z[..., None]), axis=2)

    def _pass_path(self, target, send, end, bounce, skip, contested, onehand):
        """Try a higher pass when a player crosses the flight path.

        Anticipate the forward lean of a crouched defender. Pose solving
        comes later, so reserve extra space for stride, turn and head motion.
        A legal interception truncates the path before scoring clearance.
        """
        span = slice(send, end+1)
        heads = self._heads(span)
        options = [((.48, 0., .89) if skip else (.53, 0., .72), (.48, 0., .71))]
        if onehand:
            # A push pass goes from the last dribble pocket past the
            # shoulder on the same side. Lift it when the lane is occupied.
            options = [((.52, .245, z), (.48, 0., z-.035)) for z in (.705, .81, .90)]
            options.extend([((.52, .245, .90), (.43, 0., .99)),
                            ((.52, .245, .9), (.37, 0., 1.06))])
        elif not bounce:
            options.extend([((.46, 0., .93), (.47, 0., .81)),
                            ((.41, 0., 1.01), (.43, 0., .93)),
                            ((.39, .17, 1.01), (.42, -.13, .93)),
                            ((.39, -.17, 1.01), (.42, .13, .93)),
                            ((.35, 0., 1.08), (.37, 0., 1.06))])
        best = -1.
        for release, receive in options:
            launch = self.grip(self.handler, send, *release)
            catch = self.grip(target, end, *receive)
            v = (physics.bounce_aim(launch, catch, end-send, court=self.court)
                 if bounce else physics.aim(launch, catch, end-send))
            trace = physics.flight(launch, v, end-send, court=self.court)
            steal = self._interception(send, end, trace) if contested else None
            n = (steal[1] if steal else end) - send + 1
            # A low throw through the chest must not outrank a playable
            # overhead pass just because it misses the head by more.
            delta = trace.positions[:n, None] - heads[:n]
            delta[..., 2] = np.maximum(delta[..., 2], 0.)
            gap = np.linalg.norm(delta, axis=2)
            # Exempt only the reach window of each intended contact.
            gap[:8, self.handler] = np.inf
            gap[-8:, steal[0] if steal else target] = np.inf
            gap = gap.min()
            if gap > best:
                best, path = gap, (release, v, trace, steal)
            if best >= self.court.ball_radius + .22:
                break
        return path

    def pass_to(self, target, bounce=False, *, inbound=False, contested=False, skip=False,
                onehand=False):
        actor, start = self.handler, self.t
        prep, flight, skip = pass_timing(self.xy[actor], self.xy[target], self.pace,
                                         contested=contested, bounce=bounce, skip=skip)
        send = start + prep
        end = send + flight
        origin = self.xy[actor].copy()
        throw_in = inbound and np.any(np.abs(origin) > self.floor.half)
        self.advance(send, origin, "throw_in" if throw_in else "pass", paused=inbound, target=target)
        # Preview writes only uncommitted motion. Isolate the steering
        # state so the actual step can end at an interception instead.
        probe = copy(self.floor)
        probe.marks = self.floor.marks.copy()
        probe.velocity = self.floor.velocity.copy()
        probe.switches = []
        probe.move(end, actor, origin, "pass", target=target)
        release, v, trace, steal = self._pass_path(target, send, end, bounce, skip, contested, onehand)
        self.carry(start, *release, one=onehand)
        if onehand:
            # Rotate the active palm behind the throw while the guide arm
            # remains free. The center still follows the planned pass arc.
            turn = np.arange(start+1, send+1)
            u = ((turn-start)/(send-start))[:, None]
            # Keep the ball tucked beside the ribs while a closing defender
            # crowds the pickup. Extend only when the passer turns to the wing.
            pocket = self.floor.xy[turn, actor]-self.ball[turn, :2]
            self.ball[turn, :2] += .32*np.sin(np.pi*np.minimum(1., u*1.67))**2*pocket
            rear = unit(-unit(v)-np.array([0., 0., .46]))
            self.targets[turn, actor, self.primary] = self.ball[turn] + (
                self.court.ball_radius*unit((1.-u)*[0., 0., 1.] + u*rear))
        if release[2] > .9 and self.hands[start, actor].sum() == 1:
            # Draw the ball toward the chest during the lift from a
            # wide dribble, then extend again into the overhead throw.
            lift = min(19, send-start)
            ticks = np.arange(start+1, start+lift)
            toward = self.floor.xy[ticks, actor] - self.ball[ticks, :2]
            weight = np.sin(np.pi*(ticks-start)/lift)**2
            self.ball[ticks, :2] += .12*weight[:, None]*toward
        if not onehand and self.hands[start, actor].sum() == 1:
            self._clear_shoulders(np.arange(start+1, send+1))
        if steal:
            end = steal[1]
        self.advance(end, origin, "pass", paused=inbound, target=target)
        self.follow(trace, send, end)
        self.owner[send:end] = -1
        self.event("pass", tick=send, target=int(target), velocity=v.tolist(), bounce=bounce,
                   kind="onehand" if onehand else "bounce" if bounce else "skip" if skip else "lob" if release[2] > .9 else "chest",
                   inbound=bool(throw_in))
        if steal:
            self.give(steal[0])
            self.event("steal", kind="pass", from_actor=actor, outcome="steal_pass")
            self.event("turnover", actor, kind="steal_pass")
        else:
            self.give(target)
            self.passes += 1
        self.event("catch")

    def inbound(self, team=None, sideline=False):
        """Walk behind the line, then play a real pass to restart the clock."""
        if team is not None and team != self.handler%2:
            mates = np.arange(team, 10, 2)
            nearest = mates[distance(self.xy[mates], self.xy[self.handler]).argmin()]
            self.pass_to(int(nearest), inbound=True)
        actor = self.handler
        spot = self.xy[actor].copy()
        sign = 1 if actor%2 else -1
        if sideline:
            spot[1] = np.copysign(self.court.width/2+.44, spot[1])
        else:
            spot = np.array([sign*(self.court.length/2+.46), np.copysign(1.36, spot[1])])
        start = self.t
        ticks = round(HZ*(.78+distance(spot, self.xy[actor])/4.3))
        self.advance(start+ticks, spot, "inbound", paused=True)
        axis = int(sideline)
        for _ in range(8):
            if abs(self.xy[actor, axis]) >= self.floor.half[axis]+.32:
                break
            self.advance(self.t+15, spot, "inbound", paused=True)
        self.carry(start)
        receivers = np.arange(actor%2, 10, 2)
        receivers = receivers[receivers != actor]
        target = int(receivers[distance(self.xy[receivers], self.xy[actor]).argmin()])
        self.event("inbound", target=target, sideline=bool(sideline))
        self.pass_to(target, inbound=True)

    def _jump(self, actor, end, against=None):
        """Carry takeoff velocity through landing. Stay grounded on a collision course."""
        floor, start = self.floor, self.t
        ticks = np.arange(start, end+1)
        proposed = self.xy[actor]+(ticks-start)[:, None]*floor.velocity[actor]/HZ
        if floor.locked[actor] > start:
            if against is not None:
                return False
            # A directed set may reserve the shooter on a stationary spot.
            # Preserve that route and layer on the vertical impulse.
            floor.jump[ticks, actor] = .5*physics.GRAVITY*(ticks-start)*(end-ticks)/HZ**2
            return True
        if against is not None:
            # A sprinting closeout needs a braking step before takeoff.
            if np.linalg.norm(floor.velocity[actor]) > 2.8:
                return False
            # Keep a landing lane even when the shooter touches down
            # first. Continue the last known velocity beyond their lock.
            through = np.clip(floor.locked[against], start, end)
            occupied = floor.xy[np.minimum(ticks, through), against]
            if through < end:
                v = (floor.velocity[against] if through == start else
                     HZ*(occupied[through-start]-occupied[through-start-1]))
                occupied += np.maximum(0, ticks-through)[:, None]*v/HZ
            if distance(proposed, occupied).min() < CONTEST_GAP:
                return False
            if np.any(abs(proposed) > floor.half-.22):
                return False
        floor.xy[ticks, actor] = proposed
        floor.facing[ticks, actor] = floor.facing[start, actor]
        floor.jump[ticks, actor] = .5*physics.GRAVITY*(ticks-start)*(end-ticks)/HZ**2
        floor.locked[actor] = end
        return True

    def contest(self, release, target):
        """Read the last plant. Only a balanced defender leaves the floor."""
        floor, actor = self.floor, self.handler
        opponents = sides(actor)[1]
        gap = distance(self.xy[opponents], self.xy[actor])
        guard = int(opponents[gap.argmin()])
        space = gap.min()
        if space >= 2.25:
            return
        # A squared-up marker sees the gather. A helper arriving from
        # the side needs another step to turn and locate the release.
        square = floor.facing[self.t, guard] @ unit(self.xy[actor]-self.xy[guard])
        read = np.clip((square-.1)/.75, 0., 1.) * np.clip(2.7-space, 0., 1.)
        # On a directed foul the committed approach is itself the
        # contest. Leave its timing and ground contacts intact.
        if floor.locked[guard] > self.t:
            read = 0.
        delay = max(2, int(round(floor.delay[guard//2]-20*read)))
        self.advance(min(release, self.t+delay), target, "shoot")
        separation = self.xy[actor]-self.xy[guard]
        aligned = floor.facing[self.t, guard] @ unit(separation) > .1
        balanced = aligned and np.linalg.norm(separation) < 2.25 and self.t < release
        airborne = balanced and self._jump(guard, self.t+53, against=actor)
        self.event("contest", guard, airborne=bool(airborne))

    def shot(self, kind="jumper", make=None, restart=True, *, period_end=False):
        actor = self.handler
        start = self.t
        release = start + shot_ticks(self.pace)
        paused = kind == "free_throw"
        if not paused and (release-start)/HZ >= min(self.game_clock, self.shot_clock):
            if self.game_clock <= self.shot_clock:
                self.hold(round(self.game_clock*HZ))
                self.event("buzzer", actor=-1, kind="period_end")
                if self.end > self.t:
                    self.hold(self.end-self.t, paused=True)
            else:
                self.hold(round(self.shot_clock*HZ))
                self.event("buzzer", actor=-1, kind="shot_clock")
                self.event("violation", kind="shot_clock_violation")
                self.event("turnover", kind="shot_clock_violation")
                self.inbound(team=1-actor%2, sideline=True)
            return
        takeoff, land = release-23, release+38
        hoop = self.rim()
        target = self.xy[actor].copy()
        # A set shooter must finish the last step and square up before
        # gathering. A moving player keeps the normal jump-shot release.
        if kind == "set_shot":
            aligned = self.floor.facing[start, actor] @ unit(hoop[:2]-target)
            if aligned < np.cos(.25) or np.linalg.norm(self.floor.velocity[actor]) > .5:
                kind = "jumper"
            else:
                plant = slice(start, release+14)
                self.floor.xy[plant, actor] = target
                self.floor.facing[plant, actor] = self.floor.facing[start, actor]
                self.floor.locked[actor] = release+13
        self.event("gather")
        self.advance(takeoff, target, "shoot", paused=paused)
        # A player dribbling with the weak hand now has a two-hand gather.
        self._control(actor)
        if not paused:
            if kind != "set_shot" and self._jump(actor, land):
                self.event("takeoff", tick=takeoff)
                self.event("land", tick=land)
            self.contest(release, target)
        self.advance(release, target, "shoot", paused=paused)
        launch = shooting.gather(self, start, release, kind)
        length = distance(launch[:2], hoop[:2])
        rise = max(.1, hoop[2]-launch[2])
        hang = round(HZ*np.sqrt(2*(rise+1.12*length)/physics.GRAVITY))
        hang = max(78, hang)
        space = distance(self.xy[actor], self.xy[sides(actor)[1]]).min()
        required = make
        if make is None:
            accuracy = np.clip(.78-.046*length+.14*(space-1.5)-.14*self.floor.fatigue[actor], .24, .89)
            make = self.aims.random() < accuracy
        # Sample the aim before commitment. Prefer a rebound off the iron over
        # a long airball. The flight solver alone determines the result.
        feasible = fallback = None
        for attempt in range(20):
            aim = hoop.copy()
            if not make:
                angle = self.aims.uniform(-1.3, 1.3)
                aim[:2] += self.aims.uniform(.14, .27)*np.array([-np.sign(hoop[0])*np.cos(angle), np.sin(angle)])
            elif attempt == 0:
                aim[:2] += self.aims.normal(0., .018, 2)
            v = physics.aim(launch, aim, hang + attempt*2)
            try:
                arc = physics.shot(launch, v, 6*HZ, hoop, court=self.court)
            except ValueError as error:
                if "Too many repeated contacts" not in str(error):
                    raise
                continue
            fallback = v
            if any(e["type"] == "score" for e in arc.events) != make:
                continue
            feasible = v
            if np.all(np.abs(arc.positions[:hang+145, :2]) <= self.floor.half-.22):
                break
        # A sampled preference is never a guarantee. For example a player
        # behind the backboard may have no possible scoring trajectory.
        if feasible is None:
            if required is not None or fallback is None:
                raise Infeasible("No admissible launch within 20 shot attempts")
            feasible = fallback
        self.push(actor, release, feasible)
        self.finish_shot(release, feasible, kind, required, restart=restart, period_end=period_end)

    def finish_shot(self, release, velocity, kind, make=None, restart=True, *, period_end=False):
        """Commit a flight through the cylinder or off the iron and recover it."""
        shooter = self.handler
        hoop = self.rim()
        self.owner[release] = -1
        trace = physics.shot(self.ball[release], velocity, 6*HZ, hoop, court=self.court)
        score = next((e for e in trace.events if e["type"] == "score"), None)
        if make is not None and (score is not None) != make:
            raise Infeasible("Shot failed to realize the requested result")
        points = 1 if kind == "free_throw" else shot_points(self, release, shooter, kind, trace.positions)
        if kind in ("three", "jumper"):
            kind = "three" if points == 3 else "jumper"
        outcome = ("three" if points == 3 else "jumper") if kind == "set_shot" else kind
        self.event("release", tick=release, kind=kind, points=points, planned_make=make,
                   velocity=np.asarray(velocity).tolist())
        contact = next((e["tick"] for e in trace.events if e["type"] in ("rim_hit", "board_hit", "bounce")), 0)
        result = score["tick"] if score else contact
        if score:
            self.event("score", tick=release+result, kind=kind, points=points,
                       team=shooter%2, score=self.add_points(shooter%2, points), outcome="make_"+outcome)
        else:
            self.event("miss", tick=release+result, kind=kind, outcome="miss_"+outcome)
        # Predict an attainable intercept after a bounce if necessary. Only
        # the current tick's realized reach can authorize the touch.
        # Once a period has expired there is no live restart and no need
        # to send the shooter back across the court for a dead ball.
        expired = period_end and not restart and score is not None and self.game_clock <= result/HZ
        eligible = (np.array([shooter]) if not restart and not expired else
                    sides(shooter)[1] if score else np.arange(10))
        path = trace.positions
        out = out_bounce(trace.events, self.court) if not score and restart else None
        dead = False
        # Step clear of the drop and the first bounce. Later bounces only
        # travel away, and a chaser has to be free to close on the ball.
        floor = [e["tick"] for e in trace.events if e["type"] == "bounce"]
        loose = path[:floor[1]] if len(floor) > 1 else path
        samples = np.flatnonzero((np.arange(len(path)) > result) &
                                  (path[:, 2] > .83) & (path[:, 2] < 1.89))
        catch = None
        for _ in range(12):
            available = samples[samples > self.t-release]
            if out is not None and not dead:
                # An airborne ball may still be saved. A bounce on or beyond
                # the line ends the live rebound and awards the other team.
                available = available[available < out]
                if not len(available):
                    dead = True
                    eligible = sides(shooter)[1]
                    focus = path[out, :2]
                    self.advance(release+out, self.xy[shooter], "rebound", focus=focus,
                                 shot_tick=release, loose=loose)
                    self.event("out_of_bounds")
                    self.event("whistle", actor=10, kind="out_of_bounds")
                    continue
            if not len(available):
                break
            p = self.xy[eligible]
            reach = distance(path[available, None, :2], p)
            time = (release + available[:, None] - self.t)/HZ
            # A chaser already running at the loose ball needs less time to
            # accelerate. Look for a rising catch before it clears the hands.
            delay = .29
            if self.t > release:
                direction = unit(path[available, None, :2]-p)
                closing = np.sum(direction*self.floor.velocity[eligible], axis=2)
                delay -= .055*np.clip(closing, 0., 4.5)
            cost = np.maximum(0., reach - 3.5*np.maximum(0., time-delay) - .38)
            cost += .42*abs(path[available, None, 2]-1.36)+.95*time+.17*reach
            k, r = np.unravel_index(cost.argmin(), cost.shape)
            who = int(eligible[r])
            horizon = int(available[k])
            focus = path[horizon, :2]
            until = release+horizon
            action = "retrieve" if score or dead or not restart else "rebound"
            crossing = path[max(0, horizon-8)]
            # A second pursuit starts after the result. A replaced chaser
            # must not be sent back to their position at release.
            self.advance(until, self.xy[shooter], action, focus=focus, chase=who, shot_tick=release,
                         flight=path[:result+1, :2] if restart and self.t == release else None,
                         crossing=crossing[:2] if crossing[2] > 1.5 else None,
                         loose=loose if action == "retrieve" else None,
                         paused=dead or kind == "free_throw")
            pos = path[horizon]
            offsets = pos[:2]-self.xy[eligible]
            gaps = np.linalg.norm(offsets, axis=1)
            forward = np.sum(offsets*self.floor.facing[until, eligible], axis=1)
            cost = abs(gaps-.39)+.65*np.maximum(0., .22-forward)
            best = cost.argmin()
            in_play = score or dead or np.all(np.abs(self.xy[eligible[best]]) < self.floor.half)
            if in_play and gaps[best] < .69 and forward[best] > -.06:
                catch = int(eligible[best])
                break
            samples = samples[samples > horizon+12]
        if catch is None:
            # No supported hand contact. Never teleport the loose ball to a
            # player or report a rebound that was not actually secured.
            raise Infeasible("Loose ball could not be recovered within the pursuit window")
        self.follow(trace, release, self.t)
        if expired:
            self._control(catch)  # Dead-ball handling does not start a new possession.
        self.give(catch)
        self.event("catch")
        if not restart:
            self.shot_clock = self.reset_clock
            return
        if score or dead:
            sideline = dead and abs(path[out, 1]) >= self.floor.half[1]
            self.inbound(sideline=bool(sideline))
        else:
            self.event("rebound", offensive=catch%2 == shooter%2)
            rim_contact = any(e["type"] == "rim_hit" and e["tick"] <= self.t-release
                              for e in trace.events)
            if catch%2 == shooter%2 and rim_contact:
                self.second_chance(self.court.offensive_rebound_clock(self.xy[catch, 0] * hoop[0] >= 0.))

    def play(self, opening=None):
        last_called = -1
        while self.t < self.end:
            if opening and self.possession != last_called:
                last_called = self.possession
                before = self.t
                opening(self)
                if self.t > before:
                    continue
            i = self.handler
            here = self.xy[i]
            hoop = self.rim()[:2]
            options = evaluate(self.xy, self.floor.velocity, i, hoop,
                               min(self.game_clock, self.shot_clock),
                               self.floor.fatigue, self.reads,
                               passes=self.passes, previous=self.previous, drives=self.drives,
                               pace=self.pace)
            read = options[0]
            record = dict(tick=self.t, actor=i, choices=[v.record() for v in options],
                          executed=read.action)
            self.decisions.append(record)
            if (read.action in ("drive", "pass") and self.passes >= 1
                    and not self._touch_dribbled and not self._held_since_touch
                    and self.floor.locked[i] <= self.t
                    and distance(hoop, here) > max(5.5, self.court.arc - 1.2)
                    and self.hold_rng.random() < 0.38):
                # Stationary perimeter triple-threat hold (1.0-2.3s) after catching a pass,
                # with ball tucked near waist/hip while teammates run off-ball spacing/screens.
                hold_s = float(self.hold_rng.uniform(1.0, 2.3))
                hold_ticks = int(round(hold_s * HZ))
                if (self.end - self.t > hold_ticks + int(0.5 * HZ)
                        and min(self.shot_clock, self.game_clock) > hold_s + 4.0):
                    across = float(self.hold_rng.uniform(0.05, 0.14) * self.hold_rng.choice([-1.0, 1.0]))
                    ahead = float(self.hold_rng.uniform(0.33, 0.39))
                    height = float(self.hold_rng.uniform(0.56, 0.67))
                    self._held_since_touch = True
                    record.update(executed="hold", hold_ticks=hold_ticks)
                    self.hold(hold_ticks, ahead=ahead, across=across, height=height)
                    continue
            if read.action == "drive":
                self._touch_dribbled = True
                offset = np.asarray(read.goal)-here
                lateral = self.side*(offset @ right(unit(hoop-here)))
                attack = self.drives == 0 and min(self.shot_clock, self.game_clock) > 3.
                if attack and lateral < -.6 and read.space < 2.9:
                    self.drive(read.goal, cycles=2, crossover=True)
                elif attack and read.space < 2.3 and self.moves.random() < .42:
                    start = self.t
                    self.drive(here+.04*offset, cycles=1)
                    if np.linalg.norm(self.floor.velocity[i]) < 1.5:
                        self.event("hesitation", tick=start, end=self.t)
                    self.drive(read.goal, cycles=2)
                else:
                    self.drive(read.goal, cycles=2)
            elif read.action == "pass":
                self.pass_to(read.target, contested=True)
            else:
                near = distance(hoop, here)
                three = near > self.court.arc or abs(here[1]) > self.court.corner
                self.shot("three" if three else "layup" if near < 2.4 else "jumper")
        return self.replay()

    def replay(self):
        n = self.end+1
        floor = self.floor
        # A visible tuck needs the complete bounce, including subsequent
        # footfalls. Cropping in mid-flight must not change its launch.
        # Fit both sides of a seal through separation, even if only
        # the preceding plant is visible. That plant already depends
        # on whether the upcoming pressure route gets rejected.
        through = max([n]+[end+1 for start, end, _, _ in floor.boxouts
                           if start < n+FOLD_TICKS])
        preview = max([through]+[end+1 for start, _, end, _, _ in self.dribbles if start < n])
        margin = HZ if through > n else POSE_MARGIN
        # Include a two-hand catch if the trailing arm already starts
        # to fold in the last visible frames.
        if self.hands[preview+margin:preview+FOLD_TICKS].all(2).any():
            margin = FOLD_TICKS
        context = min(len(self.owner), self.t+1, preview+margin)
        joints = np.empty((preview, 13, len(JOINTS), 3), np.float32)
        feet = np.empty((preview, 13, 2), bool)
        events = sorted([e for e in (*self.events, *floor.switches) if 0 <= e["tick"] < n],
                        key=lambda e: e["tick"])
        # A stepback plant starts before the change of direction and
        # ends in the shooting stance. Plan the complete move even if
        # the visible clip ends during the entry, retreat or gather.
        future = []
        for turn in self.events:
            if turn["type"] != "stepback" or turn["tick"] >= n+POSE_MARGIN:
                continue
            release = next((e for e in self.events if e["type"] == "release"
                            and e["actor"] == turn["actor"] and e["tick"] > turn["tick"]), None)
            if release is not None and release["tick"] >= n:
                if turn["tick"] >= n:
                    future.append(turn)
                future.append(release)
                context = min(len(self.owner), self.t+1, max(context, release["tick"]+HZ))
        self._pose(context, events+future, joints, feet)
        candidate, changes = clear_dribbles(self, joints)
        joints, feet = joints[:through], feet[:through]
        if changes:
            events = [changes.get(id(event), event) for event in events]
            candidate._pose(context, events+future, joints, feet)
        score = [0, 0]
        for event in events:
            if event["type"] == "score":
                score[event["actor"]%2] += event["points"]
        meta = dict(self.meta, score=score, decisions=[d for d in self.decisions if d["tick"] < n],
                    clocks=[c for c in self.clocks if c["tick"] < n],
                    cuts=[i for i in self.meta.get("cuts", []) if i < n])
        record = Replay(joints, candidate.ball[:through], self.owner[:through], feet, self.hands[:through],
                        events, self.actors, meta)
        rejected = []
        for box in floor.boxouts:
            if box[0] < through and not offball.box_out(record, self, box, n) and box[0] in floor.braces:
                rejected.append(box)
        if rejected:
            # Each retry removes at least one pressure route. Recompute
            # footfalls and neighboring players' arm clearance too.
            fallback = copy(self)
            fallback.floor = floor.without_pressure(rejected)
            return fallback.replay()
        return offball.apply(record, n)

    def _tracks(self, context, future=None):
        """Shared pose inputs through context. Future supplies a planned ball flight."""
        floor = self.floor
        # Continue the declared approach into tick zero. Stationary starts
        # hold still. The preroll is cropped before publishing replay time.
        indices = np.maximum(np.arange(-self.preroll, context), 0)
        prior = np.arange(-self.preroll, 0)[:, None]/HZ
        velocity = np.asarray([a.get("velocity", [0., 0.]) for a in self.actors])
        initial = self.owner[0]
        offset = prior*velocity[initial] if initial >= 0 else np.zeros((self.preroll, 2))
        ball = self.ball[:context]
        if future is not None:
            ball = ball.copy()
            planned = ball[self.t+1:]
            planned[:] = future[1:len(planned)+1]
        extended_ball = ball[indices]
        extended_ball[:self.preroll, :2] += offset
        stance = blur(floor.defend[indices], 56)
        return indices, prior, velocity, offset, ball, extended_ball, stance

    def _solve(self, i, tracks, events):
        """Fit one player, including the preroll, exactly as the replay does."""
        indices, prior, velocity, offset, ball, extended_ball, stance = tracks
        floor, person, context = self.floor, self.actors[i], len(ball)
        face = floor.facing[:context, i]
        palms = self.targets[:context, i]
        radial = right(face)[:, None]*np.array([-1., 1.])[None, :, None]-.58*face[:, None]
        support = unit(np.concatenate((radial, np.full((*radial.shape[:2], 1), -.25)), axis=2))
        targets = np.where(np.isnan(palms), ball[:, None]+self.court.ball_radius*support, palms)
        targets = _roll_grip(ball, self.hands[:context, i], targets, self.court.ball_radius)
        look = ball.copy()
        shots = []
        reversals = []
        for e in events:
            if e["actor"] == i and e["type"] == "stepback":
                reversals.append(e["tick"]+self.preroll)
            if e["actor"] == i and e["type"] == "release":
                tick, kind = e["tick"], e["kind"]
                if kind == "jumper" and floor.jump[tick, i] == 0:
                    kind = "set_shot"
                shots.append((tick+self.preroll, kind, int(not person["left_handed"])))
                hoop = np.array(self.court.rim) * [1-2*(i%2), 1, 1]
                look[max(0, e["tick"]-45):e["tick"]+7] = hoop
        path = floor.xy[indices, i]
        path[:self.preroll] += prior*velocity[i]
        targets = targets[indices]
        targets[:self.preroll, :, :2] += offset[:, None, :]
        focus = look[indices]
        focus[:self.preroll, :2] += offset
        # Use the same approach for markers as for the player.
        opponents = None
        if i < 10:
            team = slice(1-i%2, 10, 2)
            opponents = floor.xy[indices, team]
            opponents[:self.preroll] += prior[:, None]*velocity[team]
        return solve(person["height"], path, face[indices], extended_ball,
                     self.hands[indices, i], jump=floor.jump[indices, i],
                     phase=self.style[i, 0], cadence=self.style[i, 1],
                     defender=stance[:, i], side=-1 if person["left_handed"] else 1,
                     targets=targets, focus=focus, ball_radius=self.court.ball_radius,
                     shots=shots, reversals=reversals, off_ball=i < 10, opponents=opponents)

    def footwork(self, actor, events=(), flight=None):
        """One player's joints and plants so far, from the published pose solve.

        A shooter is already committed through landing. Pass the planned
        flight to include that descent, which also shapes the takeoff stance.
        """
        context = self.t+1
        if flight is not None:
            context = min(len(self.owner), self.t+len(flight), max(context, self.floor.locked[actor]+1))
        motion = self._solve(actor, self._tracks(context, flight), [*self.events, *events])
        visible = slice(self.preroll, self.preroll+self.t+1)
        return motion.joints[visible], motion.feet[visible]

    def _pose(self, context, events, joints, feet):
        tracks = self._tracks(context)
        visible = slice(self.preroll, self.preroll+len(joints))
        for i in range(len(self.actors)):
            motion = self._solve(i, tracks, events)
            joints[:, i] = motion.joints[visible]
            feet[:, i] = motion.feet[visible]


POSE_MARGIN = HZ//2


def _reverse_end(replay):
    """Turn the entire court 180 degrees about Z, preserving hand dominance."""
    replay.joints[..., :2] *= -1
    replay.ball[..., :2] *= -1

    def rotate(record, *fields):
        for field in fields:
            value = record.get(field)
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                record[field] = [-value[0], -value[1], *value[2:]]

    for e in replay.events:
        rotate(e, "position", "velocity", "goal", "xy", "point", "direction", "spin_delta")
    for actor in replay.actors:
        rotate(actor, "xy", "facing", "velocity")
    for decision in replay.meta["decisions"]:
        for read in decision["choices"]:
            rotate(read, "goal")
    rotate(replay.meta, "rim")
    req = replay.meta.get("request", {})
    rotate(req, "rim", "ball", "ball_velocity")
    for actor in req.get("actors", []):
        rotate(actor, "xy", "facing", "velocity")


def simulate(scenario="layup", seed=1, duration=6., *, pace=1., hand="right",
             defense="man", court="nba", opening=None, warmup=0., attack_sign=1,
             board_shape="rect", environment=None):
    """Run at 120 Hz. Attack sign is team zero's offensive end in court X."""
    if attack_sign is None:
        attack_sign = int(rng(seed, "orientation").choice([-1, 1]))
    if attack_sign not in (-1, 1):
        raise ValueError("Attack sign must be +1 or -1")
    game = Game(scenario, seed, duration, pace, hand, defense, court, warmup=warmup,
                board_shape=board_shape, environment=environment)
    game.meta["attack_sign"] = int(attack_sign)
    replay = game.play(opening)
    replay.meta["attack_sign"] = int(attack_sign)
    if attack_sign < 0:
        _reverse_end(replay)
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "live"), default="layup")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=6.)
    parser.add_argument("--warmup", type=float, default=0.)
    parser.add_argument("--attack-sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--pace", type=float, default=1.)
    parser.add_argument("--hand", choices=["left", "right", "random"], default="right")
    parser.add_argument("--court", choices=(*COURTS, "pro"), default="nba")
    parser.add_argument("--defense", choices=(*DEFENSES, "zone"), default="man")
    parser.add_argument("--board-shape", choices=("rect", "fan"), default="rect")
    parser.add_argument("--environment", choices=("arena", "gym", "practice", "outdoor"))
    parser.add_argument("--out", type=Path, required=True)
    options = vars(parser.parse_args())
    out = options.pop("out")
    replay = simulate(**options)
    replay.save(out)
    print(json.dumps(dict(out=str(out), ticks=len(replay), score=replay.meta["score"],
                          events=len(replay.events))))


if __name__ == "__main__":
    main()
