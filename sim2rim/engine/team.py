"""Coordinated footwork goals and continuous court motion for two lineups."""
from copy import copy
from dataclasses import dataclass

import numpy as np

from .anatomy import smooth
from .routes import right, unit
from .strategy import distance, sides
from .timeline import HZ, rng

CONTEST_GAP = .86
MAX_ACCELERATION = 10.8
# Horizontal room for the chest and a forward lean beside a falling ball.
DROP_SPACE = .55


def lineup(seed, core=(), hand="right"):
    """Create stable athletes, drawing apparel and physical traits independently."""
    numbers = [rng(seed, f"jersey:{team}").choice(100, 5, replace=False)
               for team in range(2)]
    roster = []
    positions = ("PG", "SG", "SF", "PF", "C")
    for i in range(13):
        if i < 10:
            height = float(rng(seed, f"height-{i}").uniform(1.82, 2.1))
            person = dict(id=i, team=i%2, height=height, role="player",
                          position=positions[i//2], number=int(numbers[i%2][i//2]))
        else:
            height = float(rng(seed, f"height-{i}").uniform(1.73, 1.92))
            person = dict(id=i, team=-1, height=height, role="official",
                          position=("lead", "trail", "center")[i-10])
        if i < len(core):
            person.update(core[i])
        left = hand == "left" if i == 0 else bool(rng(seed, f"hand:{i}").random() < .18)
        person.update(left_handed=left, hand="left" if left else "right",
                      build=float(rng(seed, f"build:{i}").uniform(.93, 1.08)))
        roster.append(person)
    return roster


def opening(seed, court, kind, hand):
    """Start with a spaced floor and goal-side marks. Coordinates face +X."""
    if kind == "outlet":
        attack = [[-4, 3], [-13, 1], [-2.5, -4.8], [-7, -1.7], [-9, 4.8]]
        guard = [[-6, 2], [-10.5, .5], [0, -4.2], [-5, -1.6], [-6, 5.3]]
    else:
        attack = [[4.4, -.4], [7, 4.8], [11.3, -6.6], [4., -4.5], [11., 5.9]]
        guard = [[5.9, -.2], [9.4, 3.2], [11.5, -4.8], [5.4, -3.6], [11.6, 4.2]]
    xy = np.empty((13, 2))
    xy[:10:2], xy[1:10:2] = attack, guard
    xy[:10] += rng(seed, "formation").uniform(-.28, .28, (10, 2))
    xy[:10, 1] *= 1 if hand == "right" else -1
    x, y = court.length/2, court.width/2
    xy[10:] = [[x+.58, 3.4], [1., y+.47], [7., -y-.42]]
    if kind == "outlet":
        xy[10:] = [[-x-.58, -3.4], [-3., y+.47], [-8., -y-.42]]
    return xy


def cap(vector, limit):
    norm = np.linalg.norm(vector, axis=-1)
    return vector * np.minimum(1., limit/np.maximum(norm, 1e-7))[:, None]


@dataclass(frozen=True)
class Moment:
    """The action in progress and the floor at one steering step."""
    handler: int
    goal: np.ndarray
    action: str
    target: int  # pass receiver
    focus: np.ndarray | None  # where the ball will be caught
    chase: int  # player going to get it, or -1
    crossing: np.ndarray | None  # XY of a falling ball shortly before the catch
    shot_tick: int | None
    watching: tuple | None  # players still braking after a shot, their spots and reactions
    attack: np.ndarray
    defense: np.ndarray
    now: np.ndarray
    hoop: np.ndarray

    @property
    def ball(self):
        return self.now[self.handler]


class Floor:
    """Integrate steering at up to four ticks per step, interpolating each tick.

    Known directed tracks are immovable through their contact window. The
    surrounding players still account for them during avoidance and coverage.
    """
    def __init__(self, ticks, court, seed, defense, pace, xy, tracks=()):
        self.xy = np.zeros((ticks, 13, 2))
        self.facing = np.zeros_like(self.xy)
        self.jump = np.zeros((ticks, 13))
        self.defend = np.zeros_like(self.jump)
        self.xy[0] = xy
        self.facing[0] = unit(xy[0]-xy)
        self.facing[0, 0] = [1., 0.]
        self.locked = np.zeros(13, int)
        for i, a in enumerate(tracks):
            n = len(a.xy)
            self.locked[i] = n-1
            self.xy[:n, i] = a.xy
            self.facing[:n, i] = a.facing
            self.jump[:n, i] = a.jump
        self.velocity = np.zeros_like(xy)
        self.fatigue = np.zeros(13)
        self.court, self.defense, self.pace = court, defense, pace
        self.t = 0
        style = rng(seed, "defense")
        self.delay = style.integers(14, 32, 5)
        self.anticipation = style.uniform(.12, .36, (5, 1))
        self.speeds = style.uniform(4.6, 5.55, 13)
        self.marks = np.arange(5)
        self.phase = style.random(5)
        tight = rng(seed, "tight_defense")
        self.tight_defense = bool(tight.random() < 0.40)
        self.onball_gap = float(tight.uniform(.92, 1.04)) if self.tight_defense else 1.1
        self.offball_gap = float(tight.uniform(1.06, 1.28)) if self.tight_defense else 1.55
        screens = rng(seed, "offball_screens")
        self.offball_screen = bool(screens.random() < 0.40)
        self.screen_gap = float(screens.uniform(1.18, 1.48)) if self.offball_screen else 1.75
        self.screen_lat = float(screens.uniform(.76, .92)) if self.offball_screen else .88
        self.screen_reach = 6.2 if self.offball_screen else 4.5
        self.hold_screen = None
        self.half = np.array([court.length, court.width])/2
        self.switches = []
        self.boxouts = []
        self.braces = {}
        self.pursuit_end = {}
        self.next_switch_tick = 0
        self.closeout = None
        self.helper = None

    def place(self, actor, xy):
        """Move one player's starting spot before the first action."""
        self.xy[0, actor] = xy

    def reserve(self, actor, start, stop, xy, facing, jump=None, *, lock=True):
        """Write a route through stop, inclusive. A locked route has right of way over steering."""
        span = slice(start, stop+1)
        self.xy[span, actor] = xy
        self.facing[span, actor] = facing
        if jump is not None:
            self.jump[span, actor] = jump
        if lock:
            self.locked[actor] = stop

    def leap(self, actor, height):
        """Set one player's height above the floor from the first tick."""
        self.jump[:len(height), actor] = height

    def set_stance(self, start, stop, stance, actor=slice(None)):
        """Override how low players crouch up to, but not including, stop."""
        self.defend[start:stop, actor] = stance

    def set_defense(self, coverage):
        """Change the coverage from the next step on."""
        self.defense = coverage

    def hold_marks(self, until):
        """Suspend automatic switches until a tick."""
        self.next_switch_tick = until

    def trade_marks(self, one, two):
        a, b = one//2, two//2
        self.marks[[a, b]] = self.marks[[b, a]]
        return int(2*self.marks[a]), int(2*self.marks[b])

    def hoop(self, handler):
        return np.array(self.court.rim[:2])*(1-2*(handler%2))

    def _cover(self, targets, handler, offense, defense, hoop, driving=False):
        t = self.t
        now = self.xy[t]
        ball = now[handler]
        delayed = self.xy[np.maximum(0, t-self.delay), offense]
        predict = delayed + self.anticipation*self.velocity[offense]
        if self.defense == "switch" and t >= self.next_switch_tick:
            # Trade a pair of marks when a screen leaves both defenders closer
            # to the opposite player. Hysteresis avoids rapid assignment flips.
            costs = distance(now[defense, None], predict[None, self.marks])
            gain = costs.diagonal()[:, None]+costs.diagonal() - costs - costs.T
            i, j = np.unravel_index(gain.argmax(), gain.shape)
            if gain[i, j] > 1.1 and max(costs[i, j], costs[j, i]) < 3.6:
                self.marks[[i, j]] = self.marks[[j, i]]
                self.next_switch_tick = t+round(.75*HZ)
                self.switches.append(dict(type="switch", tick=t, actor=int(defense[i]),
                                          other=int(defense[j]), target=int(offense[self.marks[i]]),
                                          other_target=int(offense[self.marks[j]])))
        marked = predict[self.marks]
        depth = distance(marked, hoop)
        # Give the ball handler a longer stride in the backcourt.
        # Close the cushion as the drive approaches shooting range.
        cushion = .25*np.clip((distance(ball, hoop)-10.)/5., 0., 1.) if driving else 0.
        if driving and self.locked[handler] > self.t:
            # A committed cut cannot swerve around a defender's lead
            # foot. Retreat one short step as the driver accelerates.
            closing = self.velocity[handler] @ unit(hoop-ball)
            cushion += .38*np.clip(closing/2., 0., 1.)
        gap = np.where(offense[self.marks] == handler, self.onball_gap+cushion, self.offball_gap)
        if self.defense == "press":
            gap[:] = .84
        goals = marked + unit(hoop-marked)*np.minimum(.58*depth, gap)[:, None]
        far = distance(marked, ball) > 3.
        goals[far] += unit(ball-marked[far])*(.52 if self.tight_defense else .68)
        if self.defense.startswith("zone"):
            zone = ([[-5, -2], [-5, 2], [-2, -4], [-2, 4], [-1.7, 0]]
                    if self.defense == "zone_23" else
                    [[-5.7, 0], [-4.2, -3.7], [-4.2, 3.7], [-1.8, -2], [-1.8, 2]])
            anchor = hoop + np.array(zone)*np.sign(hoop[0])
            help_side = anchor + .23*(ball - anchor)
            nearest = distance(help_side, ball).argmin()
            help_side[nearest] = ball + unit(hoop-ball)*1.08
            # Sprint back to the paint before picking up the zone.
            w = np.clip((15.-distance(ball, hoop))/6, 0., 1.)
            goals = goals*(1.-w) + help_side*w
        if self.defense == "trap":
            pair = distance(now[defense], ball).argsort()[:2]
            goals[pair] = ball + .72*unit(hoop-ball) + [[0., .76], [0., -.76]]
        targets[defense] = goals

    def _closeout(self, targets, handler, defense):
        """Brake on approach and stay on one shoulder of a running shooter."""
        now = self.xy[self.t]
        gap = distance(now[defense], now[handler])
        guard = defense[gap.argmin()]
        if gap.min() > 2.6:
            return
        drive = self.velocity[handler]
        ahead = unit(drive)
        if np.linalg.norm(drive) > 1.35 and drive @ unit(self.hoop(handler)-now[handler]) > 1.:
            # Match the runner's velocity at the edge of the landing
            # lane. An airborne defender can no longer sidestep.
            side = right(ahead)
            if self.closeout is None or self.closeout[:2] != (handler, guard):
                self.closeout = (handler, guard, np.copysign(1., (now[guard]-now[handler]) @ side))
            lateral = self.closeout[2]*(CONTEST_GAP+.32)
            targets[guard] = now[handler] + .82*ahead + lateral*side + drive/3.35
        else:
            away = unit(now[guard]-now[handler])
            # Drive through open space and brake only on the last
            # approach. A skip-pass receiver can otherwise shoot before
            # the marker has even started to close the gap.
            brake = np.clip((1.90-gap.min())/.25, 0., 1.)
            targets[guard] += (.51*brake-.17)*away - .1*brake*self.velocity[guard]

    def _help(self, targets, handler, defense, hoop):
        """Pull one weak-side low defender into a penetrating drive."""
        now = self.xy[self.t]
        runner = now[handler]
        lane = unit(hoop-runner)
        depth = distance(hoop, runner)
        if depth > 5.5 or self.velocity[handler] @ lane < 1.35:
            return
        if self.helper is None or self.helper[0] != handler:
            weak = defense[(now[defense, 1]*runner[1] < 0.) & (distance(now[defense], runner) > 1.8)]
            if not len(weak):
                return
            guard = weak[distance(now[weak], hoop).argmin()]
            self.helper = (handler, guard, np.copysign(1.1, now[guard, 1]))
        _, guard, lateral = self.helper
        # Stay between the corner and the block. A helper who has
        # further to come sees the drive later than the primary marker.
        seen = self.xy[max(0, self.t-self.delay[guard//2]), handler]
        step = np.clip((5.5-distance(hoop, seen))/2.8, 0., 1.)
        block = hoop + [-np.sign(hoop[0])*.8, lateral]
        targets[guard] += step*(block-targets[guard])

    def _stance(self, handler, defense, action, focus):
        """Give help-side defenders room to stand taller and run."""
        now = self.xy[self.t]
        ball = now[handler] if focus is None else focus
        pressure = np.clip((4.9-distance(now[defense], ball))/3., 0., 1.)
        # A close denial stays more active even with the ball across court.
        marks = sides(handler)[0][self.marks]
        denial = np.clip((2.5-distance(now[defense], now[marks]))/1.7, 0., 1.)
        ready = .16 + .18*self.phase + .32*denial
        stance = np.zeros(13)
        stance[defense] = ready + pressure*(1.-ready)
        if action in ("retrieve", "inbound"):
            stance[defense] *= .27
        stance[defense[self.jump[self.t, defense] > 0.]] = 1.
        return stance

    def _watch_shot(self, handler, chase, shot_tick):
        """Finish the current stride, then take a step toward rebounding position."""
        # Airborne contesters brake from their committed landing, not
        # from the spot they passed over on the release frame.
        players = np.arange(10)
        tick = np.maximum(shot_tick, self.locked[:10])
        start = self.xy[tick, players]
        elapsed = np.minimum(4, tick)
        velocity = (start-self.xy[tick-elapsed, players])*HZ/np.maximum(1, elapsed[:, None])
        # A moving wing needs a longer braking step than a planted corner.
        speed = np.linalg.norm(velocity, axis=1)
        stop = start + velocity*np.maximum(.14, speed/(2*MAX_ACCELERATION))[:, None]
        hoop = self.hoop(handler)
        depth = distance(stop, hoop)
        # The low players step in first. Keep the weak-side corner spaced
        # for a long rebound, with a high guard available to get back.
        step = np.clip((7.7-depth)*.25, 0., 1.)*np.clip(depth-2., 0., 1.)
        lane = step[:, None]*unit(hoop-stop)
        attack, _ = sides(handler)
        high = attack[np.argmin(start[attack, 0]*np.sign(hoop[0]))]
        # A deep shooter already gets back after their landing in _retreat.
        if high != handler:
            lane[high, 0] -= np.sign(hoop[0])*np.clip((depth[high]-6.)*.9, 0., 2.)
        # Keep committed landings and active rebounders on their routes.
        watching = depth > 2.25
        watching[handler] = False
        if chase >= 0:
            watching[chase] = False
        watch = np.flatnonzero(watching)
        return watch, stop[watch], lane[watch]

    def _spacing(self, m):
        """Fill the wings and lanes around the ball. Everyone else starts from their own spot."""
        action, attack, now, hoop, ball = m.action, m.attack, m.now, m.hoop, m.ball
        sign = np.sign(m.hoop[0])
        # Fill the wings and run both lanes in transition. A weak-side player
        # dives through the lane while the opposite wing lifts into space.
        shape = np.array([[-7.9, 0], [-5.8, 5.1], [-1.25, -6.6],
                          [-5.5, -4.9], [-1.95, 4.6]])
        wave = 2*np.pi*(self.phase+self.t*self.pace/(HZ*6))
        shape[:, 0] += .77*np.cos(wave)
        shape[:, 1] += .65*np.sin(wave)
        shape[:, 0] -= max(0., distance(hoop, ball)-10.)*.75
        targets = now.copy()
        targets[attack] = hoop+sign*shape
        # Against a matched defender the corner can hold for a kick-out
        # while the other wing cuts. Keep relocating against zone pressure.
        if action in ("drive", "shoot", "hold") and self.defense in ("man", "switch"):
            spaced = attack[(abs(now[attack, 1]) > self.half[1]-1.6)
                            & (abs(now[attack, 0]-hoop[0]) < 2.8)]
            targets[spaced] = now[spaced] + .10*(targets[spaced]-now[spaced])
        return targets

    def _drive_cuts(self, targets, m):
        """Send a cutter to the weak side and bring the big up to screen the drive."""
        handler, attack, now, hoop, ball = m.handler, m.attack, m.now, m.hoop, m.ball
        sign = np.sign(m.hoop[0])
        off = attack[attack != handler]
        cutter = off[np.argmin(now[off, 1]*np.sign(ball[1]))]
        targets[cutter] = hoop + sign*np.array([-1.9, -1.8*np.sign(ball[1])])
        big = off[-1]
        if big != cutter and distance(ball, now[big]) < self.screen_reach:
            if self.offball_screen:
                u = unit(hoop - ball)
                perp = np.array([-u[1], u[0]])
                if perp[1] * sign < 0:
                    perp = -perp
                targets[big] = ball + self.screen_gap * u + self.screen_lat * perp
            else:
                targets[big] = ball + 1.75 * unit(hoop - ball) + [0, sign * .88]

    def _hold_screen(self, targets, m):
        """Free a wing around the big while the handler waits."""
        handler, attack, now, hoop, ball = m.handler, m.attack, m.now, m.hoop, m.ball
        sign = np.sign(m.hoop[0])
        # Off-ball pin-down / elbow screen action while the perimeter handler holds in triple-threat.
        # Latch (wing, big, side) once per hold to avoid per-tick role dithering, and place
        # the wing curling laterally around the screen so screener & defender don't share one point.
        if self.hold_screen is None or self.hold_screen[0] != handler:
            off = attack[attack != handler]
            wing = int(off[np.argmin(distance(now[off], ball))])
            big = int(off[-1])
            if big != wing and distance(now[big], now[wing]) < 6.5:
                side = float(np.sign(now[wing, 1]) or 1.0)
                self.hold_screen = (handler, wing, big, side)
            else:
                self.hold_screen = (handler, -1, -1, 1.0)
        _, wing, big, side = self.hold_screen
        if wing >= 0 and big >= 0:
            screen_pt = hoop + sign * np.array([-5.2, side * 2.8])
            to_hoop = unit(hoop - screen_pt)
            lat_out = np.array([-to_hoop[1], to_hoop[0]])
            if lat_out[1] * side < 0:
                lat_out = -lat_out
            targets[big] = screen_pt
            targets[wing] = screen_pt + 1.45 * lat_out - 0.35 * to_hoop

    def _crash(self, targets, m):
        """Send the closest player of each team to the rebound and box out around them."""
        focus, attack, defense, now = m.focus, m.attack, m.defense, m.now
        # Crash with one rebounder from each side. The others box out
        # around them or retreat to protect the transition.
        for team in (attack, defense):
            nearest = team[distance(now[team], focus).argmin()]
            targets[nearest] = focus - .29*unit(focus-now[nearest])
            outer = team[team != nearest]
            targets[outer] = .56*targets[outer]+.44*(focus+1.7*unit(now[outer]-focus))

    def _retreat(self, targets, m):
        """Clear the lane after a score, or get back on defense."""
        handler, focus, chase, shot_tick = m.handler, m.focus, m.chase, m.shot_tick
        watching, attack, defense, now, hoop = m.watching, m.attack, m.defense, m.now, m.hoop
        sign = np.sign(m.hoop[0])
        # Clear the lane after a score. The team conceding the basket
        # retrieves it unopposed, including behind the end line.
        if chase == handler:
            # After a whistle the shooter can collect the ball to
            # reset. Defenders peel away from its return corridor.
            lane = unit(hoop-focus)
            normal = np.array([-lane[1], lane[0]])
            nearby = defense[distance(now[defense], focus) < 2.8]
            lateral = (targets[nearby]-focus) @ normal
            side = np.copysign(1., (now[nearby]-focus) @ normal)
            targets[nearby] += (side*np.maximum(0., 1.4-side*lateral))[:, None]*normal
        else:
            # Perimeter players leak out first. Delay a scorer's
            # retreat through the landing and the first braking step.
            retreat = 1.
            if shot_tick is not None:
                depth = distance(self.xy[shot_tick, attack], hoop)
                wait = 12 + .25*HZ*self.phase + 4.*np.maximum(0., 6.-depth)
                wait[attack == handler] = .59*HZ
                retreat = np.clip((self.t-shot_tick-wait)/(.36*HZ), 0., 1.)
                targets[handler] = now[handler]
            targets[attack, 0] -= 5.5*sign*retreat
            if watching is not None:
                watch, spots, react = watching
                targets[watch] = spots + react*(targets[watch]-spots)

    def _chase(self, targets, m):
        """Approach the ball without running under it."""
        action, focus, chase, crossing, now = m.action, m.focus, m.chase, m.crossing, m.now
        # Leave room for the forward head lean and the horizontal travel
        # of the descending ball before the hands close at chest height.
        descending = crossing is not None or np.all(np.abs(focus) < self.half)
        reach = .56 if action == "retrieve" and descending else .38
        targets[chase] = focus - reach*unit(focus-now[chase])

    def _clear_catch(self, targets, m):
        """Keep everyone near the catch out from under the falling ball."""
        focus, chase, crossing, now = m.focus, m.chase, m.crossing, m.now
        # Come alongside the falling ball instead of running under its
        # path. Keep the ball within the rebounder's forward reach.
        nearby = np.flatnonzero(distance(now[:10], focus) < 1.6)
        radial = targets[nearby]-focus
        margin = np.maximum(0., .48-np.linalg.norm(radial, axis=1))
        margin *= np.clip((.42-distance(now[nearby], focus))/.18, 0., 1.)
        targets[nearby] += unit(radial)*margin[:, None]
        forward = unit(focus-now[nearby])
        gap = targets[nearby] + .14*forward - crossing
        radius = np.linalg.norm(gap, axis=1)
        correction = unit(gap)*np.maximum(0., .36-radius)[:, None]
        # If a radial correction would move the player through the
        # catch point, sidestep instead. The chaser can still plant
        # right beside the line to save a ball before it lands.
        too_far = distance(targets[nearby]+correction, focus) > .62
        sidestep = (radius < .36) & (too_far | ((gap*forward).sum(axis=1) >= 0.))
        perp = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
        offset = (perp*gap).sum(axis=1)
        side = np.copysign(1., offset)
        if np.all(np.abs(focus) < self.half):
            trial = targets[nearby] + perp*(side*.36-offset)[:, None]
            side[np.any(np.abs(trial) >= self.half, axis=1)] *= -1
        correction[sidestep] = perp[sidestep]*(side*.36-offset)[sidestep, None]
        targets[nearby] += correction
        others = nearby[nearby != chase]
        targets[others] = np.clip(targets[others], -self.half+.39, self.half-.39)

    def _clear_landing(self, targets, m):
        """Keep defenders out of the remaining flight corridor of an airborne shooter."""
        handler, defense, now, ball = m.handler, m.defense, m.now, m.ball
        # A grounded defender can still move during the follow-through.
        # Keep pursuit goals outside the remaining flight corridor.
        lane = self.xy[self.locked[handler], handler]-ball
        along = np.clip((targets[defense]-ball) @ lane / max(1e-6, lane @ lane), 0., 1.)
        closest = ball + along[:, None]*lane
        gap = distance(targets[defense], closest)
        blocked = gap < CONTEST_GAP
        offset = unit(now[defense]-closest)
        targets[defense[blocked]] = (closest+CONTEST_GAP*offset)[blocked]

    def _officiate(self, targets, m):
        """Place the lead, trail and center officials."""
        now, ball = m.now, m.ball
        sign = np.sign(m.hoop[0])
        x, y = self.half
        # End-line officials move along the baseline. During transition one
        # runs the sideline while the opposite baseline comes into coverage.
        lead = 10 if sign > 0 else 11
        trail = 21-lead
        targets[lead] = [sign*(x+.59), sign*3.3 + .19*ball[1]]
        targets[trail] = [ball[0]-sign*4.1, y+.62]
        targets[12] = [ball[0]+sign*2.4, -y-.51]
        targets[10:, 0] = np.clip(targets[10:, 0], -x-.59, x+.59)
        for i in (10, 11):
            if abs(now[i, 1]) < y and abs(now[i, 0]-targets[i, 0]) > 1:
                targets[i] = [np.sign(now[i, 0])*(x+.59), y+.6]
            elif i == lead and abs(now[i, 0]-targets[i, 0]) > .52:
                targets[i, 1] = y+.6

    def _goals(self, handler, goal, action, target, focus, chase, crossing=None, shot_tick=None,
               watching=None):
        """Where all 13 people head during this step, and which of them defend."""
        attack, defense = sides(handler)
        m = Moment(handler, goal, action, target, focus, chase, crossing, shot_tick, watching,
                   attack, defense, self.xy[self.t], self.hoop(handler))
        targets = self._spacing(m)
        targets[handler] = m.goal
        if action in ("pass", "throw_in"):
            targets[m.target] = m.now[m.target]+.22*self.velocity[m.target]
        if action == "drive" and distance(m.hoop, m.ball) < 10:
            self._drive_cuts(targets, m)
        elif action == "hold" and self.offball_screen and self.defense in ("man", "switch") and distance(m.hoop, m.ball) < 10:
            self._hold_screen(targets, m)
        self._cover(targets, handler, m.attack, m.defense, m.hoop, action == "drive")
        if action in ("drive", "shoot") and self.defense in ("man", "switch"):
            self._help(targets, handler, m.defense, m.hoop)
        if action == "shoot":
            self._closeout(targets, handler, m.defense)
        if action == "rebound":
            self._crash(targets, m)
        if action == "retrieve":
            self._retreat(targets, m)
        targets[:10] = np.clip(targets[:10], -self.half+.39, self.half-.39)
        if m.chase >= 0:
            self._chase(targets, m)
        if action == "rebound" and m.crossing is not None:
            self._clear_catch(targets, m)
        if action in ("rebound", "retrieve") and self.jump[self.t, handler] > 0.:
            self._clear_landing(targets, m)
        if action in ("inbound", "throw_in"):
            targets[handler] = m.goal
        self._officiate(targets, m)
        return targets, defense

    def _avoid(self, desired, fixed):
        now, v = self.xy[self.t], self.velocity
        gap = now[:, None]-now
        delta = v[:, None]-v
        approach = -np.sum(gap*delta, axis=2)/np.maximum(.01, np.sum(delta*delta, axis=2))
        future = gap + np.clip(approach, 0., .31)[:, :, None]*delta
        width = np.linalg.norm(future, axis=2)
        # A small tangential component lets two directly opposed paths pass.
        apart = unit(future+.19*gap+.12*np.stack([-gap[..., 1], gap[..., 0]], axis=2))
        weight = np.maximum(0., 1.13-width)
        push = apart * (weight*(2.8+1.8*fixed))[:, :, None]
        return desired + push.sum(axis=1)

    def _seal(self, handler, chase, focus):
        """Find an inside defender who can hold a cutter out of the paint."""
        if self.boxouts and self.t-self.boxouts[-1][1] < HZ:
            return None
        now = self.xy[self.t]
        hoop = self.hoop(handler)
        attack, guards = sides(handler)
        pairs = []
        for guard in guards:
            if guard == chase or self.locked[guard] > self.t:
                continue
            for attacker in attack:
                if attacker in (handler, chase) or self.locked[attacker] > self.t:
                    continue
                side = now[guard]-now[attacker]
                gap = np.linalg.norm(side)
                toward = hoop-now[guard]
                depth = np.linalg.norm(toward)
                if not (.85 < gap < 2.8 and 1.55 < depth < 5.3):
                    continue
                if distance(now[guard], focus) < 2.2:
                    continue
                inside = (toward @ side)/(depth*gap)
                if inside > .66:
                    pairs.append((gap+.22*depth-1.5*inside, int(guard), int(attacker)))
        return min(pairs)[1:] if pairs else None

    def _brace(self, start, end, guard, cutter, rim):
        """Close the cushion only for an opposed pair on the same rebound lane.

        The steering pass gives third parties priority and locates the lane.
        Resolve the pair together before scheduling either player's footfalls.
        Leave both ends of the route intact, including the catch and exit.
        """
        span = slice(start, end+1)
        pair = [guard, cutter]
        paths = self.xy[span, pair]
        t = np.arange(len(paths))
        if len(t) < 112:
            return
        center = paths.mean(1)
        lane = unit(rim-center)
        ahead = paths[:, 0]-paths[:, 1]
        gap = np.linalg.norm(ahead, axis=1)
        hit = min(83, len(t)-59)
        ease = min(43, len(t)-hit-24)
        contact = slice(hit, len(t)-ease)
        if (gap[contact].max() > 1.36 or
                (unit(ahead[contact])*lane[contact]).sum(1).min() < .55):
            return
        # The crashing player checks their stride against the defender's
        # back. Transfer the remaining momentum into a shared step, then
        # let the cutter test the outside hip as the ball comes off.
        weight = smooth((t-12)/(hit-12))*smooth((len(t)-1-t)/ease)
        drive = smooth((t-hit+8)/38)
        side = np.copysign(1., ahead[hit] @ right(lane[hit]))
        across = side*right(lane)
        center += (.15*drive)[:, None]*lane
        center += (.095*drive)[:, None]*across
        offset = (.46-.032*drive)[:, None]*lane + (.025+.09*drive)[:, None]*across
        pressed = center[:, None] + np.array([.5, -.5])[None, :, None]*offset[:, None]
        proposal = paths + weight[:, None, None]*(pressed-paths)
        others = self.xy[span][:, ~np.isin(np.arange(13), pair)]
        if (np.any(abs(proposal) > self.half-.25)
                or distance(proposal[:, :, None], others[:, None]).min() < .77
                or np.linalg.norm(np.diff(proposal, axis=0), axis=2).max()*HZ > 6.):
            return
        # Retain the ordinary route until both players' poses pass the
        # hand and obstacle checks, including the eventual rebounder.
        self.braces[start] = (paths, self.defend[span, cutter].copy(),
                              self.facing[span, guard].copy())
        self.xy[span, pair] = proposal
        # Both players get low. The defender turns one shoulder to find
        # the cutter before squaring up again for the rebound.
        self.defend[span, cutter] = .56*weight
        turn = .48*side*smooth((t-8)/29)*smooth((hit+5-t)/39)
        facing = self.facing[span, guard]
        facing[:] = np.cos(turn[:, None])*facing + np.sin(turn[:, None])*right(facing)

    def without_pressure(self, rejected):
        """Re-solve failed pairs from their open-floor routes on a private copy."""
        floor = copy(self)
        floor.xy = self.xy.copy()
        floor.facing = self.facing.copy()
        floor.defend = self.defend.copy()
        floor.braces = self.braces.copy()
        for start, end, guard, cutter in rejected:
            paths, stance, facing = floor.braces.pop(start)
            span = slice(start, end+1)
            floor.xy[span, [guard, cutter]] = paths
            floor.defend[span, cutter] = stance
            floor.facing[span, guard] = facing
        return floor

    def _clear_drop(self, targets, path, chase):
        """Step out from under a dropping or bouncing ball before it arrives.

        Everyone near the basket keeps the ball in front of them, including
        the player about to collect it, instead of letting it fall through.
        """
        ahead = path[:round(.75*HZ)]
        ticks = np.flatnonzero((ahead[:, 2] > .3) & (ahead[:, 2] < 2.25))
        if not len(ticks):
            return
        ahead = ahead[ticks, :2]
        now = self.xy[self.t, :10]
        # Follow the steering law to its goal. Trailing a ball that bounces
        # away is fine. Arriving at the same spot at the same time is not.
        settle = np.exp(-3.35*ticks/HZ)[:, None, None]
        route = targets[:10] + settle*(now-targets[:10])
        # The collector leans in over the ball. Others only need to let it by.
        space = np.where(np.arange(10) == chase, DROP_SPACE, .8*DROP_SPACE)
        meets = (distance(route, ahead[:, None]) < space).any(0)
        travel = unit(ahead[-1]-ahead[0])
        across = np.array([-travel[1], travel[0]])
        for i in np.flatnonzero(meets):
            point = ahead[distance(targets[i], ahead).argmin()]
            # Leave toward the side the player already stands on. Directly
            # beneath the ball, step across its line of travel.
            away = now[i]-ahead[distance(now[i], ahead).argmin()]
            if np.linalg.norm(away) < .08:
                away = np.copysign(1., away @ across)*across if np.any(across) else -self.facing[self.t, i]
            targets[i] = point + space[i]*unit(away)

    def move(self, stop, handler, goal, action, *, target=-1, focus=None, chase=-1,
             crossing=None, shot_tick=None, flight=None, loose=None):
        """Commit the next route through stop, leaving earlier ticks untouched.

        flight contains XY samples from shot_tick through the first result,
        inclusive. Only the initial live pursuit follows the shot. loose is
        the full XYZ path from shot_tick, for stepping out from under it.
        """
        stop = int(stop)
        if action != "shoot":
            self.closeout = None
        if action not in ("drive", "shoot"):
            self.helper = None
        if action != "hold":
            self.hold_screen = None
        pair = None
        if action == "rebound" and stop-self.t >= 90 and chase >= 0:
            pair = self._seal(handler, chase, focus)
        if pair:
            guard, threat = pair
            # A zone defender recovering across the lane turns at release.
            # A matched defender has a beat to find the cutter first.
            rotating = self.defense.startswith("zone")
            engage = self.t if rotating else self.t+12
            # Keep a contested lane through the result on a higher arc.
            hang = len(flight) if flight is not None else 0
            release = min(stop-12, engage+max(138, hang+18))
            rim = self.hoop(handler)
            seal_depth = distance(rim, self.xy[self.t, guard])+.29
            recovery = min(stop-4, release+12)
            self.boxouts.append((engage, recovery, guard, threat))
            self.pursuit_end[engage] = stop
        watching = None
        if flight is not None:
            watch, brake, stride = self._watch_shot(handler, chase, shot_tick)
            delay = self.delay[watch//2]
            delay += np.where(watch%2 == handler%2, 8, 0)
            # The perimeter can turn back as soon as the ball drops.
            # The inside players finish their rebounding step first.
            depth = distance(brake, self.hoop(handler))
            turn_delay = np.clip(delay + 5.*(4.-depth), 8, 36)
        while self.t < stop:
            t = self.t
            fixed = self.locked > t
            step = min(4, stop-t)
            if fixed.any():
                step = min(step, int(self.locked[fixed].min()-t))
            end, dt = t+step, step/HZ
            now, v = self.xy[t], self.velocity
            if flight is not None:
                # Defenders initiate the seal first. Attackers take another
                # beat to read it. Wait for the basket before leaking out.
                age = t-shot_tick
                react = np.clip((age-(len(flight)-1)-delay)/(.36*HZ), 0., 1.)[:, None]
                read = np.clip((age-delay)/(.65*HZ), 0., 1.)[:, None]
                turn = np.clip((age-(len(flight)-1)-turn_delay)/(.27*HZ), 0., 1.)[:, None]
                watching = (watch, brake+read*stride, turn**2)
            targets, defense = self._goals(handler, goal, action, target, focus, chase,
                                            crossing, shot_tick, watching)
            if loose is not None:
                self._clear_drop(targets, loose[t-shot_tick:stop-shot_tick+1], chase)
            seal = pair and engage <= t < release
            if seal:
                # The attacker crashes. The defender pivots to face the rim
                # and slides into the lane with their back to the attacker.
                lane = unit(rim-now[threat])
                anchor = rim-seal_depth*lane
                # Follow the rebound lane up to the edge of the live
                # retrieval path. The cutter may slip around either hip.
                targets[threat] = rim-1.35*lane
                if rotating:
                    # Read the rotating guard's next step. Running straight
                    # at the rim here would bypass the occupied lane.
                    targets[threat] = now[guard]+.18*v[guard]-.20*lane
                targets[guard] = anchor
            if fixed.any():
                v[fixed] = (self.xy[end, fixed]-now[fixed])/dt
            speed = self.speeds*(1.-.23*self.fatigue)*min(1.17, self.pace)
            # The normal running ceiling remains the safety cap. Braking
            # limits the desired velocity and still takes time to act.
            ceiling = speed+1.
            if seal:
                # Brake before contact, then resume the charge once the
                # defender is no longer between the cutter and the rim.
                ahead = now[guard]-now[threat]
                forward = ahead @ lane
                if 0. < forward < 1.9 and np.linalg.norm(ahead-forward*lane) < .86:
                    speed[threat] = min(speed[threat], .95+2.2*max(0., forward-.81))
            desired = cap(3.35*(targets-now), speed)
            desired = cap(self._avoid(desired, fixed), speed)
            acceleration = cap((desired-v)*6.2, MAX_ACCELERATION)
            air = self.jump[t] > 0
            acceleration[air] = 0.
            next_v = v + dt*acceleration
            next_v[fixed] = v[fixed]
            next_xy = now + dt*(v+next_v)/2
            # Enforce nonpenetration, splitting any residual correction across
            # the mobile participants. The locked route has right of way.
            free = ~(fixed | air)
            for _ in range(3):
                delta = next_xy[:, None]-next_xy
                gap = np.linalg.norm(delta, axis=-1)
                depth = np.maximum(0., .81-gap)
                np.fill_diagonal(depth, 0.)
                if not depth.any():
                    break
                correction = depth / np.maximum(1., free[:, None]*1.+free)
                next_xy[free] += (unit(delta)*correction[:, :, None]).sum(axis=1)[free]
            look = now[handler] if focus is None else focus
            carry = np.clip(np.linalg.norm(next_v, axis=1)/5., 0., 1.)[:, None]
            gaze = unit(look-now)
            gaze[defense] = unit(.8*gaze[defense] + .2*unit(now[handler]-now[defense]))
            if watching is not None:
                # Track the rising shot instead of pivoting straight to an
                # eventual catch point on the release frame.
                seen = flight[np.clip(age-delay, 0, len(flight)-1)]
                gaze[watch] = unit((1.-react)*unit(seen-now[watch]) + react*gaze[watch])
            travel = unit(next_v)
            if action in ("drive", "shoot"):
                # Slide and keep the chest on the ball through a short
                # closeout. Only turn fully into the run when beaten.
                near = distance(now[defense], now[handler])
                carry[defense, 0] *= np.clip((near-.9)/2., .44, 1.)
            gaze = unit((1.-.78*carry)*gaze + .78*carry*travel)
            gaze[handler] = unit((now[target] if action in ("pass", "throw_in") else self.hoop(handler))-now[handler])
            if action == "inbound":
                gaze[handler] = unit(-now[handler])
            if chase >= 0:
                gaze[chase] = unit(focus-now[chase])
            if seal:
                gaze[guard] = gaze[threat] = lane
            angle = np.arctan2(*self.facing[t].T[::-1])
            turn = (np.arctan2(*gaze.T[::-1])-angle+np.pi)%(2*np.pi)-np.pi
            delta_yaw = np.clip(turn*6., -5.8, 5.8)*dt
            u = np.arange(1, step+1)[:, None]/step
            nxt = slice(t+1, end+1)
            yaw = angle + u*delta_yaw
            self.facing[nxt, ~fixed] = np.stack((np.cos(yaw), np.sin(yaw)), -1)[:, ~fixed]
            self.xy[nxt, ~fixed] = (now + u[:, :, None]*(next_xy-now))[:, ~fixed]
            stance = self._stance(handler, defense, action, focus)
            if watching is not None and action == "retrieve":
                ready = self._stance(handler, defense, "rebound", flight[min(age, len(flight)-1)])
                stance[watch] += (1.-react[:, 0])*(ready[watch]-stance[watch])
            if seal:
                stance[guard] = 1.
            self.defend[t:end] = stance
            self.defend[end] = stance
            velocity = (next_xy-now)/dt
            self.velocity = cap(velocity+.5*dt*acceleration*(~fixed[:, None]), ceiling)
            self.fatigue = np.clip(self.fatigue + dt*(.0016*np.sum(velocity**2, axis=1)-.005), 0., 1.)
            self.t = end
        if pair:
            self._brace(engage, recovery, guard, threat, rim)
