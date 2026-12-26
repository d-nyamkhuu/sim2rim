"""Game simulation: possession coroutines, tactics, ball state machine, referees, and Director."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.court import CourtSpec
from ..core.geom import G, ang, quat_mul, unit as _u, wrap_angle as wrap
from ..core.skeleton import Body, J
from . import steering as _steering, tactics as _tactics
from .motion import A as ACTIONS, ActionState, Animator, DUNKS, LAYUPS, smooth
from .physics import BallPhysics, BallState, ShotArc, plan_shot
from .strategy import Strategy

ROLE_HEIGHT = {"PG": (1.83, 1.96), "SG": (1.91, 2.01), "SF": (1.98, 2.06), "PF": (2.01, 2.10), "C": (2.06, 2.18), "REF": (1.75, 1.92)}
SPIN_DURATION, DRIBBLE_IMPACT, DUNK_HIP_OFFSET = _steering.SPIN_DURATION, 0.42, 0.53
ROLES = ["PG", "SG", "SF", "PF", "C"]
LIVE_STANCES = {"defense", "deny", "box_out", "ready", "screen", "post_up", "call_for_ball"}
_PASS_ACTIONS = {"skip": "pass_skip", "chest": "pass_chest", "bounce": "pass_bounce", "overhead": "pass_overhead",
                 "onehand": "pass_onehand", "lob": "pass_overhead", "inbound": "inbound_pass", "outlet": "inbound_pass"}
_SHOT_KINDS = {"jump_shot": "jumper", "set_shot": "jumper", "free_throw": "free_throw",
               **dict.fromkeys(LAYUPS, "layup"), "finger_roll": "finger_roll",
               "floater": "floater", "hook_shot": "floater", "tip_in": "tip", "dunk": "layup"}
_HALFCOURT_LAYOUTS = [
    ["top", "wing_l", "wing_r", "corner_l", "block_r"], ["top", "wing_r", "corner_l", "corner_r", "elbow_l"],
    ["slot_l", "slot_r", "corner_l", "corner_r", "dunker_r"], ["top", "wing_l", "corner_r", "elbow_r", "block_l"],
]
OUTCOMES = {
    "make_jumper": 0.10, "miss_jumper": 0.12, "make_three": 0.08, "miss_three": 0.12, "make_layup": 0.08,
    "miss_layup": 0.05, "dunk": 0.05, "make_floater": 0.025, "miss_floater": 0.02, "make_hook": 0.015,
    "block": 0.06, "steal_pass": 0.05, "steal_dribble": 0.04, "deflection": 0.02, "tov_bad_pass_oob": 0.03,
    "tov_travel": 0.02, "tov_charge": 0.02, "tov_step_out": 0.015, "foul_shooting": 0.04, "foul_reach": 0.02,
    "and_one": 0.015, "putback": 0.015, "alley_oop": 0.01,
}
_Z = np.array([0.0, 0.0, 1.0])
# How far (fraction of the shooter's height) a move's release spot sits ahead of the spot the block choreography
# (blocker spot 0.78 m ahead, aim 0.70 m ahead) was tuned to: the layup reaches ~0.10 H further toward the rim since
# its keys follow Studio33 layups (motion.py).
BLOCK_LEAD = {"layup": 0.10}


def mirror_for(p: Person, target_xy) -> bool:
    """Whether `p` should mirror a right-handed action to reach `target_xy`."""
    return bool(((target_xy - p.pos) @ np.array([-math.sin(p.yaw), math.cos(p.yaw)]) > 0) != p.left_handed)


def dunk_ballistic(src: np.ndarray, rim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ballistic downward velocity + zero spin from hand `src` through `rim`."""
    tgt, T = rim + np.array([0.0, 0.0, -0.35]), 0.14
    v = (tgt - src) / T
    v[2] = (tgt[2] - src[2] + 0.5 * 9.81 * T * T) / T
    return v, np.zeros(3)


class Person:
    def __init__(self, pid, kind, team, number, role, body, rng, left_handed=False, *, procedural_only=False):
        self.pid, self.kind, self.team, self.number, self.role = pid, kind, team, number, role
        self.body, self.left_handed, self.anim = body, left_handed, Animator(body, rng, left_handed, procedural_only=procedural_only)
        self.pos, self.vel = np.zeros(2), np.zeros(2)
        self.yaw = self.turn_rate = self.spot_t = 0.0
        self.speed_cap, self.decel = 3.0, 8.0
        self.target = self.face = self.joints = self.last_floor_pose = self.ball_in_hands = self.spot = self.mark = None
        self.act, self.act_locked, self.move_locked = ActionState("idle"), False, False
        self.accel = 5.5 + rng.uniform(-0.5, 0.8)
        self.max_speed = 8.2 + rng.uniform(-0.6, 0.6) if kind == "player" else 6.5
        self.info, self.last_fake, self.loco, self.help_side = {}, -math.inf, "stand", False

    def set_action(self, name, t, aim=None, speed=1.0, lock=True, mirror=False):
        prev_tg = self.act.transfer_grip if (self.act.transfer_grip is not None and name not in DUNKS and ACTIONS[name].holds_ball[1] > 0) else None
        self.act = ActionState(name, t0=t, aim=None if aim is None else np.asarray(aim, float), speed=speed,
                               mirror=mirror, look_at=self.act.look_at, transfer_grip=prev_tg,
                               shot=self.anim.shot if name == "jump_shot" else None)
        self.act_locked = lock and not ACTIONS[name].loop

    airborne = property(lambda self: bool(self.info.get("airborne", False)))


@dataclass
class Event:
    t: float
    type: str
    team: int | None = None
    player: int | None = None
    other: int | None = None
    xy: tuple | None = None
    attrs: dict = field(default_factory=dict)
    step: int = 0


class Ball:
    HELD, DRIBBLE, FLIGHT, LOOSE, DEAD = "held", "dribble", "flight", "loose", "dead"

    def __init__(self, phys: BallPhysics):
        self.phys, self.st = phys, BallState(np.array([0, 0, 0.12]), np.zeros(3), np.zeros(3))
        self.state, self.dribble_hand = Ball.LOOSE, "r"
        self.holder = self.flight_kind = self.shooter = self.catch_by = self.last_touch = self.shot_info = None
        self.dribble_origin = self.dribble_floor = self.dribble_push = self.dribble_top = self.dribble_release_z = self.dribble_period = None
        self.dribble_phase = self.behind_pocket = self.dribble_load = self.protect_out = 0.0
        self.request_crossover = self.dribble_cross = self.made_flag = False
        self.quat, self.live = np.array([1.0, 0, 0, 0]), True

    @staticmethod
    def bounce_period(top, radius):
        return math.sqrt(2 * (top - radius) / G) / (1 - DRIBBLE_IMPACT)

    def dribble_height(self, phase, radius):
        if phase < DRIBBLE_IMPACT:
            return self.dribble_release_z + (radius - self.dribble_release_z) * (phase / DRIBBLE_IMPACT) ** 2
        return radius + (self.dribble_top - radius) * (1 - (1 - (phase - DRIBBLE_IMPACT) / (1 - DRIBBLE_IMPACT)) ** 2)


@dataclass
class PossessionPlan:
    outcome: str
    n_passes: int = 2
    pick_and_roll: bool = False
    rebound_team: str = "def"
    fast_break: bool = False
    vary_moves: bool = False


class Director:
    def __init__(self, rng, weights=None, forced=None, pace=1.0):
        self.rng, self.pace = rng, pace
        for what, names in (("weights", weights or {}), ("outcomes", forced or [])):
            if unknown := sorted(set(names) - set(OUTCOMES)):
                raise ValueError(f"Unknown possession outcome(s) in {what}: {', '.join(map(repr, unknown))}. "
                                 f"Valid outcomes: {', '.join(OUTCOMES)}")
        self.weights, self.forced = {**OUTCOMES, **(weights or {})}, list(forced or [])
        self.directed_sequence = bool(self.forced)

    def next_plan(self, fast_break=False) -> PossessionPlan:
        r, vary = self.rng, not self.forced
        if self.forced:
            out = self.forced.pop(0)
        else:
            names = list(self.weights)
            w = np.array([self.weights[n] for n in names], float)
            out = names[r.choice(len(names), p=w / w.sum())]
        n_pass = int(r.choice([0, 0, 1] if fast_break else ([0, 1, 1, 1, 2] if self.pace >= 1.4 else [0, 1, 1, 2, 2, 3, 4])))
        if out in ("steal_pass", "deflection", "tov_bad_pass_oob", "alley_oop"):
            n_pass = max(n_pass, 1)
        return PossessionPlan(outcome=out, n_passes=n_pass, pick_and_roll=bool(r.random() < 0.35 / self.pace),
                              rebound_team="off" if r.random() < 0.27 else "def", fast_break=fast_break, vary_moves=vary)


@dataclass
class GatherTracker:
    """Contact history for the single held ball. Count a step on replant, once per shoe."""
    holder: int | None = None
    start: int = -1
    pivot: int = -1
    steps: int = 0
    contact: tuple = ()

    def update(self, holder, contacts, sample):
        if holder != self.holder:
            self.holder, self.start, self.pivot, self.steps, self.contact = holder, (sample if holder is not None else -1), -1, 0, ()
        if holder is None:
            return
        if self.pivot < 0:
            self.pivot = next((i for i, grounded in enumerate(contacts) if grounded), -1)
        elif self.contact:
            self.steps += sum(now and not prev for now, prev in zip(contacts, self.contact))
        self.contact = tuple(contacts)


foot_contacts = lambda player: tuple(not player.airborne and not foot["swing"] for foot in player.anim.feet)


class Game:
    MIN_SEP = _steering.MIN_SEP

    def __init__(self, court: CourtSpec, rng: np.random.Generator, fps: float = 30.0, teams=None,
                 director: Director | None = None, start: str = "halfcourt", defense: str = "man",
                 n_refs: int = 3, attack_side0: int | None = None, environment=None, *, procedural_only=False, autonomous=False):
        self.c, self.rng, self.fps, self.start = court, rng, fps, start
        self.k = max(1, int(math.ceil(60.0 / fps)))
        self.dt, self.t, self.warmup, self.step_i, self.possession = 1.0 / (fps * self.k), 0.0, 0.0, 0, 0
        self.footwork, self.phys = GatherTracker(), BallPhysics(court)
        self.gym_apron = environment in ("gym", "practice")
        if self.gym_apron:
            self.phys.wall_x, self.phys.wall_y = court.half_length + 2.25, court.half_width + 1.60
        self.ball, self.events, self.director = Ball(self.phys), [], director or Director(rng)
        self.tactics_rng = np.random.Generator(rng.bit_generator.jumped())
        if defense is None:
            defense = str(self.tactics_rng.choice(("man", "zone_23", "zone_32", "press"), p=(0.55, 0.20, 0.12, 0.13)))
        self.defense_scheme = "zone_23" if defense == "zone" else defense
        if self.defense_scheme not in ("man", "zone_23", "zone_32", "press"):
            raise ValueError(f"Unknown defensive scheme {defense!r}. Valid schemes: man, zone, zone_23, zone_32, press")
        self.people: list[Person] = []
        self.score, self.shot_clock = [0, 0], court.shot_clock
        # shot clock: team in control, why it is stopped ("rim": loose after rim contact, "inbound": until the throw-in
        # is touched), and the shooting team at the rim contact
        self.shot_clock_team = self.shot_clock_hold = self.shot_clock_rim_team = None
        self.attack_side0 = attack_side0 if attack_side0 is not None else int(rng.choice([-1, 1]))
        self.dead_ball, self.cut_flag, self.oob_check = False, False, True
        self.whistle_t = self.screen_contact = self.script = self.last_pass = self.phase = None
        self._build_people(teams or [{}, {}], n_refs, procedural_only)
        self.strategy = Strategy(self.players, rng) if autonomous else None

    def strategy_report(self):
        return self.strategy.report() if self.strategy is not None else None

    def _build_people(self, teams, n_refs, procedural_only):
        rng, pid = self.rng, 0
        for team in (0, 1):
            nums = teams[team].get("numbers") or list(rng.choice(np.r_[0:56], 5, replace=False))
            for i, role in enumerate(ROLES):
                body = Body(float(rng.uniform(*ROLE_HEIGHT[role])), build=float(rng.uniform(0.95, 1.12)) + (0.04 if role in ("PF", "C") else 0))
                self.people.append(Person(pid, "player", team, int(nums[i]), role, body, rng,
                                          left_handed=bool(rng.random() < 0.12), procedural_only=procedural_only))
                pid += 1
        for _ in range(n_refs):
            p = Person(pid, "referee", None, -1, "REF", Body(float(rng.uniform(*ROLE_HEIGHT["REF"])),
                       build=float(rng.uniform(0.95, 1.15))), rng, procedural_only=procedural_only)
            p.max_speed = 6.0
            self.people.append(p)
            pid += 1

    players = property(lambda self: [p for p in self.people if p.kind == "player"])
    refs = property(lambda self: [p for p in self.people if p.kind == "referee"])
    team = lambda self, t: [p for p in self.people if p.kind == "player" and p.team == t]
    side = lambda self, team: self.attack_side0 if team == 0 else -self.attack_side0
    basket_xy = lambda self, team: np.array([self.c.basket_x(self.side(team)), 0.0])
    to_court = lambda self, team, u, v: np.array([self.side(team) * (self.c.half_length - u), v * self.side(team)])
    dist = lambda self, a, b: float(np.linalg.norm(a - b))

    def event(self, type_, team=None, player=None, other=None, xy=None, **attrs):
        xy = None if xy is None else (float(xy[0]), float(xy[1]))
        if getattr(self, "phase", None):
            attrs.setdefault("phase", self.phase)
        ev = Event(self.t, type_, team, player, other, xy, attrs, self.step_i)
        self.events.append(ev)
        return ev

    def spots(self, team):
        c, r3, bfb, lw2 = self.c, self.c.three_radius + 0.5, self.c.basket_from_baseline, self.c.lane_width / 2
        raw = {
            "top": (bfb + r3, 0.0), "wing_l": (bfb + r3 * 0.72, r3 * 0.72), "wing_r": (bfb + r3 * 0.72, -r3 * 0.72),
            "corner_l": (0.9, c.three_corner_dist + 0.6), "corner_r": (0.9, -c.three_corner_dist - 0.6),
            "slot_l": (bfb + r3 * 0.95, r3 * 0.35), "slot_r": (bfb + r3 * 0.95, -r3 * 0.35),
            "elbow_l": (c.ft_line_from_baseline, lw2 + 0.3), "elbow_r": (c.ft_line_from_baseline, -lw2 - 0.3),
            "block_l": (1.9, lw2 + 0.35), "block_r": (1.9, -lw2 - 0.35),
            "short_corner_l": (0.9, lw2 + 1.6), "short_corner_r": (0.9, -lw2 - 1.6),
            "dunker_l": (0.6, lw2 + 0.3), "dunker_r": (0.6, -lw2 - 0.3),
        }
        return {k: self.to_court(team, *v) for k, v in raw.items()}

    def nearest(self, xy, people, exclude=()):
        best, bd = None, 1e9
        for p in people:
            if p.pid not in exclude and (d := np.linalg.norm(p.pos - xy)) < bd:
                best, bd = p, d
        return best, bd

    def place_halfcourt(self, offense):
        rng, sp, off, defn, b = self.rng, self.spots(offense), self.team(offense), self.team(1 - offense), self.basket_xy(offense)
        for p, s in zip(off, rng.choice(_HALFCOURT_LAYOUTS)):
            p.pos, p.spot, p.spot_t = sp[s] + rng.normal(0, 0.3, 2), s, self.t + rng.uniform(1, 4)
        for d, o in zip(defn, off):
            d.mark, d.pos = o.pid, o.pos + _u(b - o.pos) * 1.3
        for p in off + defn:
            p.yaw = ang(b - p.pos) if p.team == offense else ang(off[0].pos - p.pos)
            p.turn_rate, p.vel, p.anim.feet = 0.0, np.zeros(2), None
        self.possession = offense
        self.place_refs()

    def ref_spots(self, spots):
        """`spots` for the first referees; each extra referee stands 1.8 m from the spot it repeats: along the baseline
        toward the lane or along the sideline toward midcourt when that spot is off the court, else out toward the
        nearer sideline."""
        spots, L, W = list(spots), self.c.half_length, self.c.half_width
        m = len(spots)
        for i in range(m, len(self.refs) if m else 0):
            base, k = np.asarray(spots[i % m], float), i // m
            along = (np.array([0.0, -(np.sign(base[1]) or 1.0)]) if abs(base[0]) > L
                     else np.array([-(np.sign(base[0]) or 1.0), 0.0]) if abs(base[1]) > W
                     else np.array([0.0, np.sign(base[1]) or -1.0]))
            spots.append(base + 1.8 * k * along)
        return spots

    def place_refs_at(self, spots, *, face=None, speed=None, teleport=True):
        for r, pt in zip(self.refs, self.ref_spots(spots)):
            f = -pt if face is None else face
            self.setup_person(r, pt, face=f, speed=speed) if teleport else self.move(r, pt, 1.6 if speed is None else speed, face=f)

    def place_refs(self):
        s, L, W = self.side(self.possession), self.c.half_length, self.c.half_width
        self.place_refs_at((np.array([s * (L + 0.6), -W * 0.45]), np.array([s * (L - 9.5), -(W + 0.6)]), np.array([s * (L - 5.8), W + 0.6])))

    def setup_person(self, p: Person, pos, *, yaw=None, face=None, speed=None, action=None, lock=False):
        p.pos, p.vel, p.turn_rate, p.anim.feet = np.asarray(pos, float).copy(), np.zeros(2), 0.0, None
        if yaw is not None or (face is not None and np.linalg.norm(np.asarray(face, float) - p.pos) > 1e-6):
            p.yaw = float(yaw) if yaw is not None else ang(np.asarray(face, float) - p.pos)
        if speed is not None:
            self.move(p, p.pos, speed, face=face)
        if action is not None:
            p.set_action(action, self.t, lock=lock)

    def _reset_dribble(self, p: Person, origin=None):
        b = self.ball
        b.dribble_origin, b.dribble_floor, b.dribble_cross, b.request_crossover = origin, None, False, False
        b.behind_pocket, b.dribble_load, b.dribble_phase, b.dribble_hand = 0.0, 0.0, 0.0, ("l" if p.left_handed else "r")
        b.protect_out = 0.0

    def give_ball(self, p: Person, mode="held", opening_return=0.0):
        b = self.ball
        b.state, b.holder, b.last_touch = (Ball.DRIBBLE if mode == "dribble" else Ball.HELD), p.pid, p.pid
        b.catch_by = b.flight_kind = b.dribble_origin = b.dribble_floor = None
        if mode == "dribble":
            self._reset_dribble(p)
            if opening_return > 0:
                b.dribble_phase = (1 - (opening_return - 0.5 * self.dt) / b.bounce_period(0.47 * p.body.height, self.c.ball_radius)) % 1

    def give_hold(self, p: Person, lock: bool = False):
        self.give_ball(p); p.set_action("hold", self.t, lock=lock)

    def give_dribble(self, p: Person, opening_return: float = 0.0):
        self.give_ball(p, "dribble", opening_return=opening_return); self.start_dribble(p)

    def set_ball_flight(self, kind: str, src, vel, *, spin=None, last_touch=None, shooter=None, reset_made: bool = False):
        b = self.ball
        b.state, b.flight_kind, b.holder = Ball.FLIGHT, kind, None
        b.st = self.pass_state(src, vel) if spin is None else BallState(src, np.asarray(vel, float), np.asarray(spin, float))
        b.last_touch = b.last_touch if last_touch is None else last_touch
        b.shooter = b.shooter if shooter is None else shooter
        if reset_made:
            b.made_flag = False

    def deflect_ball(self, pos, vel, actor: Person, spin=None):
        b = self.ball
        b.state, b.flight_kind, b.holder, b.last_touch = Ball.FLIGHT, "deflect", None, actor.pid
        b.st.pos, b.st.vel = np.asarray(pos, float).copy(), np.asarray(vel, float)
        if spin is not None:
            b.st.spin = np.asarray(spin, float)

    schedule_catch = lambda self, receiver, arrival, deadline=None: setattr(
        self.ball, "catch_by", (receiver.pid, max(self.t + self.dt, arrival - 0.08), arrival + 0.10 if deadline is None else deadline))
    action_lead = staticmethod(lambda name, attr="catch": ACTIONS[name].duration * getattr(ACTIONS[name], attr))

    def await_contact(self, actor: Person, deadline: float, *, keep=None, tick=None, accept=None):
        b, apex = self.ball, float(self.ball.st.pos[2])
        while self.t < deadline and (keep is None or keep()):
            if tick is not None:
                tick()
            start, pads = b.st.pos.copy(), self._hand_pads(actor.joints)
            yield
            apex = max(apex, float(start[2]))
            if keep is not None and not keep():
                return None, apex
            if (contact := self._catch_contact(start, pads, actor)) is not None and (accept is None or accept(contact)):
                return contact, apex
        return None, apex

    def plan_dunk_or_shot(self, src, side: int, kind: str, make: bool, *, miss_type=None, bank: bool = False, fallback_kind: str = "layup"):
        rim = self.c.rim_center(side)
        if kind in DUNKS and src[2] > rim[2] + 0.06 and np.linalg.norm(src[:2] - rim[:2]) < 0.30:
            v, sp = dunk_ballistic(src, rim)
            return kind, dict(vel=v, spin=sp, made=True, miss_type=None)
        eff = fallback_kind if kind in DUNKS else kind
        sk = _SHOT_KINDS[eff]
        res = (plan_shot(self.phys, src, side, make, self.rng, shot_kind=sk, miss_type=miss_type, bank=bank, frame_dt=self.dt)
               or plan_shot(self.phys, src, side, not make, self.rng, shot_kind=sk, frame_dt=self.dt)
               or dict(vel=np.array([0.0, 0.0, 1.0]), spin=np.zeros(3), made=False, miss_type="airball"))
        return eff, res

    def holder(self):
        b = self.ball
        return self.people[b.holder] if (b.state in (Ball.HELD, Ball.DRIBBLE) and b.holder is not None) else None

    def start_dribble(self, p, protect=False):
        b = self.ball
        if b.holder != p.pid:
            return
        if b.state != Ball.DRIBBLE:
            self._reset_dribble(p, origin=b.st.pos.copy())
            b.state = Ball.DRIBBLE
            self.event("dribble_start", p.team, p.pid, xy=p.pos)
        p.set_action("dribble_protect" if protect else "dribble", self.t, lock=False, mirror=(b.dribble_hand == "l") != p.left_handed)

    def stop_dribble(self, p, action="hold"):
        b = self.ball
        if b.state == Ball.DRIBBLE and b.holder == p.pid:
            b.state = Ball.HELD
            self.event("dribble_end", p.team, p.pid, xy=p.pos)
        p.set_action(action, self.t, lock=False)

    def signal_ref(self, focus_xy, sig: str, *, delay: float = 0.0, event_kind: str | None = None, hold_pos: bool = True):
        """Orient the nearest referee toward `focus_xy`, trigger `sig`, and emit `referee_signal`."""
        if not self.refs:
            return None
        ref = self.nearest(focus_xy, self.refs)[0]
        if hold_pos:
            self.move(ref, ref.pos.copy(), 0.5, face=np.asarray(focus_xy, float).copy())
        ref.set_action(sig, self.t + delay)
        self.event("referee_signal", None, ref.pid, xy=ref.pos, kind=event_kind or sig)
        return ref

    def dribble_ball_pos(self, p: Person, dt):
        b, rad, tb = self.ball, self.c.ball_radius, DRIBBLE_IMPACT
        b.dribble_load += (float(p.act.name in ("dribble_protect", "spin_move")) - b.dribble_load) * min(1.0, 9.0 * dt)
        top = (0.47 + 0.02 * min(np.linalg.norm(p.vel) / 6, 1) - 0.15 * b.dribble_load + (0.075 if p.act.name == "hesitation" else 0)) * p.body.height
        period, old, first = b.bounce_period(top, rad), b.dribble_phase, b.dribble_floor is None
        prev_period = period if first else b.dribble_period
        ph = old + dt / prev_period
        wrapped = ph >= 1
        if wrapped:
            ph, b.dribble_origin = ((ph - 1) * prev_period / period) % 1, None
            if b.dribble_cross:
                b.dribble_cross = False
                self.event("behind_back" if p.act.name == "behind_back" else "crossover", p.team, p.pid, xy=p.pos)
            elif b.request_crossover or (p.act.name in ("dribble", "dribble_protect") and self.rng.random() < 0.10):
                b.dribble_cross = True
            b.request_crossover = False
        b.dribble_phase = ph
        fwd = np.array([math.cos(p.yaw), math.sin(p.yaw)])
        left, hs = np.array([-fwd[1], fwd[0]]), (1 if b.dribble_hand == "l" else -1)
        b.behind_pocket += np.clip(float(p.act.name == "behind_back") - b.behind_pocket, -2.6 * dt, 2.6 * dt)
        b.protect_out += np.clip(float(p.act.name == "dribble_protect") - b.protect_out, -2.6 * dt, 2.6 * dt)
        pocket = 0.28 - 0.43 * smooth(b.behind_pocket)
        lat = 0.24 + 0.12 * smooth(b.protect_out)
        hand_off = fwd * pocket + left * hs * lat
        if first or wrapped:
            b.dribble_release_z = b.dribble_origin[2] if b.dribble_origin is not None else (b.dribble_top if wrapped and not first else top)
            b.dribble_top, b.dribble_period = top, period
            b.dribble_push = (p.pos - p.vel * (ph * period) + hand_off) if b.dribble_origin is None else b.dribble_origin[:2].copy()
        if first or wrapped or (dt > 0 and ph < 0.16):
            travel = p.vel
            if p.target is not None:
                delta = p.target - p.pos
                desired = delta * min(p.speed_cap / max(np.linalg.norm(delta), 1e-6), p.speed_cap / (1.2 + 0.15 * p.speed_cap))
                change = desired - travel
                travel = travel + change * min(1, p.accel * max(0, tb - ph) * b.dribble_period / max(np.linalg.norm(change), 1e-6))
            catch_off = hand_off - (2 * hs * lat * left if b.dribble_cross else 0) + (fwd * 0.12 if (b.dribble_cross and p.act.name == "dribble_protect") else 0)
            if p.act.name == "spin_move":
                age, sign = self.t - p.act.t0, (1 if p.act.mirror != p.left_handed else -1)
                turn = sign * 2 * math.pi * (smooth((age + (1 - ph) * b.dribble_period) / SPIN_DURATION) - smooth(age / SPIN_DURATION))
                cs, sn = math.cos(turn), math.sin(turn)
                catch_off = np.array([[cs, -sn], [sn, cs]]) @ catch_off
            pred_catch = (p.pos - p.vel * (ph * b.dribble_period)) + travel * b.dribble_period + catch_off
            if p.act.name == "spin_move":
                run = _u(travel)
                pred_catch += run * max(0., 0.86 * np.linalg.norm(travel) * b.dribble_period - (pred_catch - b.dribble_push) @ run)
            b.dribble_floor = b.dribble_push + tb * (pred_catch - b.dribble_push)
            if p.act.name == "spin_move":
                # Shift the spin bounce perpendicular to the push->catch chord (toward the outside of the turn) so the
                # ball clears the spinning thighs while preserving equal pre- and post-bounce horizontal speeds.
                turn_mid = sign * 2 * math.pi * (smooth((age + tb * b.dribble_period) / SPIN_DURATION) - smooth(age / SPIN_DURATION))
                cm, sm = math.cos(turn_mid), math.sin(turn_mid)
                arc_off = np.array([[cm, -sm], [sm, cm]]) @ hand_off
                chord = _u(pred_catch - b.dribble_push)
                perp = arc_off - chord * float(arc_off @ chord)
                if (pn := float(np.linalg.norm(perp))) > 1e-4:
                    b.dribble_floor = b.dribble_floor + (perp / pn) * 0.20
        if b.dribble_cross and old < tb <= ph:
            b.dribble_hand = "l" if b.dribble_hand == "r" else "r"
            p.act.mirror = (b.dribble_hand == "l") != p.left_handed
            hand_off = fwd * pocket - left * hs * lat
        if ph < tb:
            xy = b.dribble_push + (ph / tb) * (b.dribble_floor - b.dribble_push)
        else:
            s = (ph - tb) / (1 - tb)
            catch = p.pos + hand_off + p.vel * ((1 - ph) * b.dribble_period)
            orig = b.dribble_push + (b.dribble_floor - b.dribble_push) / tb
            xy = b.dribble_floor + s * (orig - b.dribble_floor) + max(0., (s - 0.12) / 0.88) * (catch - orig)
        return np.array([xy[0], xy[1], b.dribble_height(ph, rad)])

    @staticmethod
    def _hand_pads(joints):
        wrists, palms = joints[[J["l_wrist"], J["r_wrist"]]], joints[[J["l_hand"], J["r_hand"]]]
        return np.concatenate((wrists, (wrists + palms) * 0.5, palms))

    def _catch_contact(self, start, previous_pads, receiver):
        pads = self._hand_pads(receiver.joints)
        offset = start - previous_pads
        travel = (self.ball.st.pos - pads) - offset
        a, b_, c = (travel * travel).sum(1), (offset * travel).sum(1), (offset * offset).sum(1) - (self.c.ball_radius + 0.018) ** 2
        disc = b_ * b_ - a * c
        entry = (-b_ - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-12)
        hits = (c <= 0) | ((disc >= 0) & (a > 1e-12) & (entry >= 0) & (entry <= 1))
        if not hits.any():
            return None
        times = np.where(hits, np.where(c <= 0, 0, entry), np.inf)
        k = times.argmin()
        return pads[k] + offset[k] + times[k] * travel[k]

    # ------------------------------------------------------------------ script primitives
    def wait(self, sec):
        t_end = self.t + sec / max(self.director.pace, 0.5)
        while self.t < t_end:
            yield

    def wait_until(self, cond, timeout=5.0):
        t_end = self.t + timeout
        while self.t < t_end and not cond():
            yield

    def wait_until_t(self, t_target: float, timeout: float | None = None):
        yield from self.wait_until(lambda: self.t >= t_target, (max(0.0, t_target - self.t) + self.dt) if timeout is None else timeout)

    def move(self, p, xy, speed, face=None):
        p.target, p.speed_cap, p.move_locked = np.asarray(xy, float), speed, True
        p.face = None if face is None else np.asarray(face, float)

    def release(self, p):
        p.move_locked, p.face = False, None

    def release_all(self, people=None):
        for p in (self.players if people is None else people):
            self.release(p)

    def wait_arrive(self, p, tol=0.4, timeout=5.0):
        yield from self.wait_until(lambda: np.linalg.norm(p.pos - p.target) <= tol, timeout)

    def move_wait(self, p, xy, speed, *, face=None, tol=0.4, timeout=5.0):
        self.move(p, xy, speed, face=face)
        yield from self.wait_arrive(p, tol, timeout)

    def dribble_to(self, p, xy, speed, timeout=4.0, face=None):
        self.start_dribble(p)
        yield from self.move_wait(p, xy, speed, face=face, tol=0.6, timeout=timeout)

    def gather(self, p, action="hold"):
        b = self.ball
        if b.state == Ball.DRIBBLE and b.holder == p.pid:
            yield from self.wait_until(lambda: b.dribble_phase > 0.88 or b.dribble_phase < 0.05, 1.0)
            self.stop_dribble(p, action)

    def dribble_move(self, p, kind):
        b = self.ball
        if self.holder() is not p or b.state != Ball.DRIBBLE:
            return
        yield from self.wait_until(lambda: b.dribble_phase > 0.91 and not b.dribble_cross, 3.0)
        p.set_action(kind, self.t, mirror=(b.dribble_hand == "l") != p.left_handed)
        if kind == "behind_back":
            yield from self.wait_until(lambda: b.dribble_phase < 0.5, 0.4)
            yield from self.wait_until(lambda: b.dribble_phase > 0.9, 1.0)
            b.request_crossover = True
            yield from self.wait_until(lambda: b.dribble_cross, 1.0)
            yield from self.wait_until(lambda: not b.dribble_cross, 1.3)
        elif kind == "hesitation":
            self.event(kind, p.team, p.pid, xy=p.pos)
            yield from self.wait_until(lambda: 0.70 < b.dribble_phase < 0.80, 1.2)
            cap, p.speed_cap = p.speed_cap, 0.55
            yield from self.wait_until_t(self.t + 0.195, 0.23)
            p.speed_cap = max(cap, 4.8)
        elif kind == "spin_move":
            self.event(kind, p.team, p.pid, xy=p.pos)
            end, route = self.t + SPIN_DURATION, p.target
            if route is not None:
                drive, defender = _u(route - p.pos), self.nearest(p.pos, self.team(1 - p.team))[0]
                flank = np.array([-drive[1], drive[0]]) * (-1 if defender is not None and (defender.pos - p.pos) @ np.array([-drive[1], drive[0]]) > 0 else 1)
                p.target = p.pos + 2.4 * drive + 1.4 * flank
                yield from self.wait_until_t(end - 0.74, SPIN_DURATION)
                p.target = route
            yield from self.wait_until_t(end, SPIN_DURATION + self.dt)
        self.start_dribble(p)

    def pump_fake(self, p):
        if self.holder() is not p or self.ball.state != Ball.HELD:
            return
        was_locked = p.move_locked
        self.move(p, p.pos.copy(), 0, face=self.basket_xy(p.team))
        yield from self.wait_until(lambda: np.linalg.norm(p.vel) < 0.10 and not any(f["swing"] for f in p.anim.feet or ()), 1.2)
        p.set_action("pump_fake", self.t)
        self.event("pump_fake", p.team, p.pid, xy=p.pos)
        defender, gap = self.nearest(p.pos, [d for d in self.team(1 - p.team) if not d.act_locked])
        end = self.t + ACTIONS["pump_fake"].duration
        yield from self.wait_until(lambda: p.act.tn(self.t) >= 0.29, 0.4)
        if defender is not None and gap < 3.0:
            defender.set_action("contest", self.t)
            toward = _u(p.pos - defender.pos)
            defender.act.contest_target, defender.act.flyby_offset = p.pid, -0.85 * toward + 1.8 * np.array([-toward[1], toward[0]])
            self.event("contest", defender.team, defender.pid, p.pid, xy=defender.pos, kind="pump_fake")
        yield from self.wait_until_t(end, 1.0)
        p.set_action("triple_threat", self.t, lock=False)
        p.last_fake = self.t
        if not was_locked:
            self.release(p)

    # ---- passing
    def predict_pos(self, p, T):
        if p.target is not None and p.move_locked:
            d = p.target - p.pos
            return p.pos + _u(d) * min(np.linalg.norm(d), p.speed_cap * T * 0.8)
        return p.pos + p.vel * T * 0.6

    @staticmethod
    def pass_state(src, vel):
        return BallState(src.copy(), vel, np.cross(_Z, vel) * -0.5)

    def plan_pass_velocity(self, src, dst, kind, duration=None):
        offset = dst - src
        bounce = kind == "bounce"
        if duration is None:
            min_t, spd = {"bounce": (0.42, 10.0), "skip": (0.9, 8.6), "lob": (0.6, 8.0),
                          "overhead": (0.3, 11.0), "inbound": (0.3, 11.0)}.get(kind, (0.25, 12.5))
            duration = max(min_t, np.linalg.norm(offset[:2]) / spd)
        ticks = max(1, round(duration / self.dt))
        duration = ticks * self.dt
        vel, response = offset / duration, np.full(3, duration)
        vel[2] += 0.5 * 9.81 * duration
        if bounce:
            e = self.phys.e_floor
            vel[2] = -max(((src[2] - self.phys.r) + (dst[2] - self.phys.r) / e) / duration, 0.5 * 9.81 * duration / e)
            vel[:2] *= 1.25
            response[:2], response[2] = response[:2] * 0.80, response[2] * (-0.65 * e)
        best, best_error = vel.copy(), math.inf
        for _ in range(8):
            path, _, contacts, _ = self.phys.simulate(self.pass_state(src, vel), duration, self.dt)
            if bounce and sum(c.kind == "floor" for c in contacts) != 1:
                vel[2] -= 2.0
                continue
            error = dst - path[ticks]
            if (miss := np.linalg.norm(error)) < best_error:
                best, best_error = vel.copy(), miss
            if miss < 0.012:
                break
            vel += np.clip(error / response, -4.0, 4.0)
            if bounce:
                vel[2] = min(vel[2], -0.25)
        return best, duration

    def _running_pass(self, src, receiver, outlet):
        direction = _u(receiver.target - receiver.pos)
        speed, throw_speed = max(1.0, float(receiver.vel @ direction)), (17.0 if outlet else 12.5)
        duration = self.dist(src[:2], receiver.pos) / throw_speed
        for _ in range(4):
            pos, v = receiver.pos.copy(), speed
            for _ in range(max(1, round(duration / self.dt))):
                desired = receiver.speed_cap * min(1.0, max(0.0, (receiver.target - pos) @ direction) / (1.2 + 0.15 * receiver.speed_cap))
                v += np.clip(desired - v, -receiver.decel * self.dt, receiver.accel * self.dt)
                pos += direction * v * self.dt
            duration = float(np.clip(self.dist(src[:2], pos) / throw_speed, 0.30, 1.85))
        aim = np.r_[pos + direction * (0.47 if outlet else 0.24), receiver.body.height * (0.98 if outlet else 0.69)]
        vel, duration = self.plan_pass_velocity(src, aim, "outlet", max(1, round(duration / self.dt)) * self.dt)
        return vel, duration, aim

    def _handoff(self, passer, receiver):
        yield from self.gather(passer)
        lane = _u(receiver.pos - passer.pos)
        self.move(passer, passer.pos.copy(), 0., face=receiver.pos.copy())
        self.move(receiver, passer.pos + 0.84 * lane, 3.6, face=passer.pos.copy())
        yield from self.wait_until(lambda: self.dist(passer.pos, receiver.pos) < 1.05, 2.0)
        passer.set_action("pass_handoff", self.t)
        passer.act.pass_target = receiver.pid
        yield from self.wait_until(lambda: passer.act.tn(self.t) >= 0.29, 0.4)
        b = self.ball
        receiver.set_action("catch", self.t, aim=b.st.pos.copy())
        while self.holder() is passer and passer.act.name == "pass_handoff" and passer.act.tn(self.t) < 0.72:
            receiver.act.aim = b.st.pos.copy()
            pads = self._hand_pads(receiver.joints)
            gap = np.linalg.norm(pads - b.st.pos, axis=1)
            pad = int(gap.argmin())
            if gap[pad] <= self.c.ball_radius + 0.018:
                receiver.anim.catch_anchor, receiver.act.t0 = None, self.t - ACTIONS["catch"].duration * ACTIONS["catch"].catch
                self.give_ball(receiver)
                receiver.act.transfer_grip = (self.t, pad, receiver.yaw, b.st.pos - pads[pad])
                self.event("pass", passer.team, passer.pid, receiver.pid, xy=passer.pos, kind="handoff", intended_outcome="complete")
                self.event("catch", receiver.team, receiver.pid, passer.pid, xy=receiver.pos, kind="handoff")
                self.event("handoff", passer.team, passer.pid, receiver.pid, xy=b.st.pos[:2])
                self.move(receiver, receiver.pos + _u(self.basket_xy(receiver.team) - receiver.pos) * 2.2 + lane * 0.6, 4.0)
                self.release(passer)
                yield from self.wait_until(lambda: not receiver.act_locked, ACTIONS["catch"].duration)
                self.release(receiver)
                return "complete"
            yield
        self.release_all((receiver, passer))
        passer.set_action("hold", self.t, lock=False)
        return "failed"

    def do_pass(self, passer: Person, receiver: Person, kind=None, outcome="complete", thief=None):
        rng, b = self.rng, self.ball
        if kind is None:
            dist = self.dist(passer.pos, receiver.pos)
            kind = rng.choice(["chest", "chest", "bounce", "overhead", "onehand"] if dist < 9 else ["overhead", "onehand", "chest"])
            if outcome == "complete" and dist > 8 and abs(receiver.pos[1] - passer.pos[1]) > 6 and kind == "overhead":
                kind = "skip"
            elif outcome == "complete" and dist < 2.0:
                kind = "handoff"
        kind = kind.removeprefix("pass_")
        if kind == "handoff":
            return (yield from self._handoff(passer, receiver))
        contested = outcome in ("intercepted", "deflected") and thief is not None
        if contested:
            lane = passer.pos + 0.72 * (receiver.pos - passer.pos)
            self.move(thief, thief.pos + _u(lane - thief.pos) * min(1.2, self.dist(lane, thief.pos)), thief.max_speed, face=passer.pos.copy())
            kind = "chest" if kind == "bounce" else kind
        yield from self.gather(passer)
        overthrow = np.array([receiver.pos[0], -self.c.half_width - 0.8]) if outcome == "oob" else None
        passer.face, passer.target = (receiver.pos.copy() if overthrow is None else overthrow), passer.pos.copy()
        yield from self.wait_until(lambda: abs(wrap(ang((receiver.pos if overthrow is None else overthrow) - passer.pos) - passer.yaw)) < 0.35, 0.6)
        act = _PASS_ACTIONS[kind]
        passer.set_action(act, self.t)
        passer.act.pass_target = receiver.pid
        rel_t = self.t + self.action_lead(act, "release")
        moving_catch = (outcome == "complete" and receiver.target is not None and
                        (kind == "outlet" or (kind in ("overhead", "chest", "onehand") and self.dist(receiver.pos, passer.pos) > 9
                                              and np.linalg.norm(receiver.vel) > 3 and self.dist(receiver.target, receiver.pos) > 3)))
        if moving_catch:
            receiver.move_locked, receiver.face = True, None
        else:
            receiver.face = passer.pos.copy()
        yield from self.wait_until_t(rel_t - 1e-6, 2.0)
        src = b.st.pos.copy()
        if b.holder != passer.pid:
            if moving_catch:
                self.release(receiver)
            return "failed"
        rp = self.predict_pos(receiver, max(0.9, self.dist(passer.pos, receiver.pos) / 8.6) if kind == "skip" else max(0.3, self.dist(passer.pos, receiver.pos) / 11.0))
        dst = (np.r_[overthrow, 0.65] if overthrow is not None else np.array([rp[0], rp[1], self.c.rim_height + 0.3]) if kind == "lob"
               else np.array([rp[0], rp[1], 0.62 * receiver.body.height]) + np.r_[_u(passer.pos - rp) * 0.35, 0])
        if contested:
            pt = np.r_[thief.pos + _u(passer.pos - thief.pos) * 0.44, 0.67 * thief.body.height]
            self.move(thief, thief.pos.copy(), 1.0, face=passer.pos.copy())
            vel, T = self.plan_pass_velocity(src, pt, kind)
        elif moving_catch:
            vel, T, dst = self._running_pass(src, receiver, kind == "outlet")
        else:
            vel, T = self.plan_pass_velocity(src, dst, kind)
        self.set_ball_flight("pass", src, vel, last_touch=passer.pid)
        self.event("pass", passer.team, passer.pid, receiver.pid, xy=passer.pos, kind=kind, intended_outcome=outcome)
        passer.face = None
        if contested:
            t_i, act_t = self.t + T, ("catch" if outcome == "intercepted" else "deflect")
            yield from self.wait_until_t(t_i - self.action_lead(act_t), 2.0)
            thief.set_action(act_t, self.t, aim=pt)
            yield from self.wait_until_t(t_i, 1.0)
            if min(np.linalg.norm(thief.joints[J[h_]] - b.st.pos) for h_ in ("l_hand", "r_hand")) > self.c.ball_radius + 0.12:
                self.release(thief)
                return "failed"
            if outcome == "intercepted":
                self.give_ball(thief)
                self.event("steal", thief.team, thief.pid, passer.pid, xy=thief.pos, kind="interception")
                self.event("turnover", passer.team, passer.pid, thief.pid, xy=passer.pos, kind="bad_pass_stolen")
            else:
                nv = b.st.vel * rng.uniform(0.2, 0.4)
                nv[:2] += rng.normal(0, 3.0, 2)
                nv[2] = rng.uniform(-2, 2.5)
                out_xy = _u(b.st.pos[:2] - thief.pos)
                if (vn := float(np.dot(nv[:2], out_xy))) < 0.8:
                    nv[:2] += (0.8 - vn) * out_xy
                self.deflect_ball(b.st.pos, nv, thief)
                self.event("deflection", thief.team, thief.pid, passer.pid, xy=thief.pos)
            self.release(thief)
            return outcome
        if outcome == "oob":
            receiver.set_action("catch", self.t, aim=dst)
            return "oob"
        t_c = self.t + T
        if not moving_catch:
            self.move(receiver, dst[:2] - _u(passer.pos - dst[:2]) * 0.25, 4.0, face=passer.pos.copy())
        catch_act = "running_catch" if moving_catch and kind == "outlet" else "catch"
        self.schedule_catch(receiver, t_c)
        yield from self.wait_until_t(t_c - self.action_lead(catch_act), 3.0)
        receiver.set_action(catch_act, self.t, aim=dst)
        yield from self.wait_until(lambda: b.state == Ball.HELD and b.holder == receiver.pid, 1.5)
        self.release(receiver)
        if b.holder == receiver.pid:
            self.event("catch", receiver.team, receiver.pid, passer.pid, xy=receiver.pos)
            return "complete"
        return "failed"

    # ---- shooting
    shot_kind_points = lambda self, kind, p: 3 if self.c.is_three(p.pos, self.side(p.team)) else 2

    def record_shot(self, shooter, launch, **attrs):
        b, st, side = self.ball, self.ball.st, self.side(shooter.team)
        pose = shooter.last_floor_pose if shooter.last_floor_pose is not None else shooter.joints
        dists = [self.c.three_line_distance(pose[J[n], :2], side) for n in ("l_toe", "l_heel", "r_toe", "r_heel")]
        clearance = max((d for d in dists if d <= 0), default=min(dists))
        if attrs["points"] != 1:
            attrs["points"] = b.shot_info["points"] = 3 if clearance > 0 else 2
        defender, gap = self.nearest(shooter.pos, self.team(1 - shooter.team))
        hands = defender.joints[[J[k] for k in ("l_hand", "r_hand", "l_wrist", "r_wrist")]]
        fwd = _u(self.basket_xy(shooter.team) - st.pos[:2])
        if (arc := launch.get("arc")) is None:
            arc = ShotArc(float(st.pos[2]))
            self.phys.simulate(st, 4., self.dt, arc=arc, stop=lambda ball, cs, t: ball.pos[2] < self.c.rim_height and ball.vel[2] < 0)
        return self.event("shot", shooter.team, shooter.pid, xy=shooter.pos, **attrs,
                          entry_angle_deg=arc.entry_angle_deg, apex_m=arc.apex_m, release_speed_mps=float(np.linalg.norm(st.vel)),
                          backspin_rpm=float(st.spin[:2] @ np.array([fwd[1], -fwd[0]]) * 30 / math.pi),
                          shooter_speed_mps=float(np.linalg.norm(shooter.vel)), closest_defender_dist_m=float(gap),
                          contest_hand_to_ball_m=float(np.linalg.norm(hands - st.pos, axis=1).min()), foot_to_3pt_line_m=float(clearance))

    def launch_shot(self, p, src, vel, spin, kind, pts, planned_make, res=None, **extra):
        self.set_ball_flight("shot", src, vel, spin=spin, last_touch=p.pid, shooter=p.pid, reset_made=True)
        self.ball.shot_info = dict(shooter=p.pid, team=p.team, points=pts, kind=kind, side=self.side(p.team),
                                   t=self.t, planned_make=bool(planned_make), xy=p.pos.copy(), miss_type=extra.get("miss_type"))
        return self.record_shot(p, res or {}, kind=kind, points=pts, planned_make=bool(planned_make), **extra)

    def contest_dunk(self, shooter):
        rim = self.basket_xy(shooter.team)
        defender, gap = self.nearest(rim, [d for d in self.team(1 - shooter.team) if not (d.move_locked or d.act_locked or d.airborne)])
        if defender is None or gap > 2.8:
            return
        approach = _u(rim - shooter.pos)
        flank = np.array([-approach[1], approach[0]])
        defender.target = rim + (1.05 if (defender.pos - rim) @ flank >= 0 else -1.05) * flank
        mirror = mirror_for(defender, rim)
        defender.set_action("closeout", self.t, mirror=mirror)
        defender.act.contest_target = shooter.pid
        dunk, contest = ACTIONS[shooter.act.name], ACTIONS["contest"]
        release = shooter.act.t0 + dunk.duration * dunk.release / shooter.act.speed
        peak = contest.duration * contest.jump[0] + math.sqrt(2 * contest.jump[1] / 9.81)
        yield from self.wait_until_t(release - peak, dunk.duration)
        if defender.act.contest_target == shooter.pid and not self.dead_ball:
            defender.set_action("contest", self.t, mirror=mirror)
            defender.act.contest_target = shooter.pid

    def do_shot(self, p: Person, kind="jump_shot", make=True, miss_type=None, blocker=None, fouler=None, bank=False, fadeaway=False):
        rng, b, side = self.rng, self.ball, self.side(p.team)
        rim = self.c.rim_center(side)
        lead = BLOCK_LEAD.get(kind, 0.0) * p.body.height
        if blocker is not None:
            deadline = self.t + 1.4
            while True:
                toward = _u(rim[:2] - p.pos)
                spot = (p.pos + 0.20 * p.vel + (0.78 + lead) * toward
                        + 0.18 * np.array([-toward[1], toward[0]]) * (1 if p.left_handed else -1))
                self.move(blocker, spot, blocker.max_speed, face=p.pos.copy())
                if self.dist(blocker.pos, spot) < 0.40 or self.t >= deadline:
                    break
                yield
        yield from self.gather(p)
        p.face = rim[:2].copy()
        if kind == "hook_shot":
            # a hook goes up side-on, the off shoulder toward the rim (Studio33 hooks: hips 85-100 deg off the shot line)
            to_rim = _u(rim[:2] - p.pos)
            p.face = p.pos + 4.0 * (np.array([-to_rim[1], to_rim[0]]) if p.left_handed else np.array([to_rim[1], -to_rim[0]]))
        if kind not in (*LAYUPS, *DUNKS, "floater", "hook_shot"):
            p.target = p.pos.copy()
        if kind in ("jump_shot", "set_shot", "free_throw"):
            p.speed_cap = 0.5
            yield from self.wait_until(lambda: abs(wrap(ang(rim[:2] - p.pos) - p.yaw)) < 0.25, 0.8)
        aim, mirror = None, False
        if kind in DUNKS:
            aim = rim + np.array([0, 0, 0.15]) + np.r_[_u(p.pos - rim[:2]) * 0.06, 0]
            p.target, p.speed_cap = rim[:2] + _u(p.pos - rim[:2]) * DUNK_HIP_OFFSET, 3.5
        elif kind == "reverse_layup":
            if p.target is None or self.dist(p.target, p.pos) < 0.05:
                p.target = rim[:2] + [-1.08 * side, -1.65 * math.copysign(1., p.pos[1] - rim[1])]
            run = _u(p.target - p.pos)
            p.face, bank, mirror = p.pos + run * 4, True, ((rim[:2] - p.pos) @ [-run[1], run[0]] > 0) != p.left_handed
        p.set_action(kind, self.t, aim=aim, mirror=mirror)
        adef, p.act.fadeaway = p.act.definition, fadeaway
        pts = 1 if kind == "free_throw" else self.shot_kind_points(kind, p)
        self.event("shot_start", p.team, p.pid, xy=p.pos, kind=kind)
        rel_t = self.t + adef.duration * adef.release / p.act.speed
        if kind == "euro_step":
            drive = _u(rim[:2] - p.pos)
            across = np.array([-drive[1], drive[0]]) * (1 if p.left_handed else -1)
            plant = p.pos + 0.55 * drive + 1.1 * across
            self.move(p, plant, 5.4, face=rim[:2])
            yield from self.wait_until(lambda: p.act.tn(self.t) >= 0.23, 0.4)
            self.move(p, plant + 1.1 * drive - 2.3 * across, 6.4, face=rim[:2])
        if fouler is not None:
            self.move(fouler, p.pos + _u(rim[:2] - p.pos) * 0.75, fouler.max_speed, face=p.pos)
        if blocker is not None and self.dist(blocker.pos, p.pos + 0.20 * p.vel) > 1.55:
            self.release(blocker)
            blocker = None
        if blocker is not None or fouler is not None:
            blk = ACTIONS["block"]
            yield from self.wait_until_t(rel_t + (0.035 if blocker is not None else 0.10) - (blk.duration * blk.jump[0] + math.sqrt(2 * blk.jump[1] / 9.81)), 2.0)
            if blocker is not None:
                H, fwd = p.body.height, np.r_[_u(rim[:2] - p.pos), 0]
                b_aim = np.r_[p.pos, 1.22 * H + 0.35] + fwd * (0.70 + lead) + np.array([-fwd[1], fwd[0], 0.0]) * ((1 if p.left_handed else -1) * 0.09 * H)
                b_aim[2] = min(b_aim[2], blocker.body.reach + 0.6)
                blocker.set_action("block", self.t, aim=b_aim, mirror=mirror_for(blocker, b_aim[:2]))
            if fouler is not None:
                fouler.set_action("contest", self.t)
        elif kind in DUNKS:
            yield from self.contest_dunk(p)
        elif kind in ("jump_shot", "floater", *LAYUPS):
            defender, gap = self.nearest(p.pos + 0.20 * p.vel, [d for d in self.team(1 - p.team) if not (d.move_locked or d.act_locked)])
            if defender is not None and gap < 3.4:
                defender.set_action("closeout", self.t, mirror=mirror_for(defender, b.st.pos[:2]))
                defender.act.contest_target = p.pid
                approach = _u(p.pos - defender.pos)
                closing = defender.vel @ approach
                if closing > 2.5 and max(closing, 0) ** 2 / (2 * defender.decel) > self.dist(defender.pos, p.pos) - 0.95 and p.vel @ approach > 0.4:
                    run = _u(defender.vel)
                    flank = np.array([-run[1], run[0]])
                    defender.act.flyby_offset = 1.4 * run + (-1.45 if (defender.pos - p.pos) @ flank < 0 else 1.45) * flank
            yield from self.wait_until_t(rel_t - 0.31, 2.0)
            if defender is not None and defender.act.contest_target == p.pid and self.dist(defender.pos, p.pos) < 2.45:
                flyby = defender.act.flyby_offset
                defender.set_action("contest", self.t, mirror=defender.act.mirror)
                defender.act.contest_target, defender.act.flyby_offset = p.pid, flyby
        yield from self.wait_until_t(rel_t, 2.0)
        if b.holder != p.pid:
            return None
        src = b.st.pos.copy()
        kind, res = self.plan_dunk_or_shot(src, side, kind, make, miss_type=miss_type, bank=bank)
        shot = self.launch_shot(p, src, res["vel"], res["spin"], kind, pts, res["made"], res,
                                miss_type=res.get("miss_type"), distance=float(np.linalg.norm(p.pos - rim[:2])))
        if fadeaway:
            shot.attrs["fadeaway"] = True
        p.face = rim[:2].copy() if kind == "hook_shot" else None    # a hook squares up to the rim on the way down
        if blocker is not None:
            blocker.act.aim = src + b.st.vel * 0.035 + np.array([0, 0, -0.5 * 9.81 * 0.035 ** 2])
            contact, observed_apex = yield from self.await_contact(blocker, self.t + 0.22, keep=lambda: b.flight_kind == "shot" and not b.made_flag and b.state == Ball.FLIGHT)
            if contact is not None:
                gaps = np.linalg.norm(self._hand_pads(blocker.joints) - contact, axis=1)
                away = np.r_[_u(p.pos - rim[:2]), 0]
                vel = away * rng.uniform(1.5, 4.5) + np.array([-away[1], away[0], 0]) * rng.uniform(-2.5, 2.5) + np.array([0, 0, rng.uniform(-3.5, 1.5)])
                self.deflect_ball(contact, vel, blocker, spin=rng.normal(0, 8, 3))
                shot.attrs.update(entry_angle_deg=None, apex_m=max(observed_apex, float(contact[2])))
                b.shot_info["blocked"] = True
                self.event("block", blocker.team, blocker.pid, p.pid, xy=blocker.pos, hand_ball_distance=float(gaps.min()), hand=("l", "r")[gaps.argmin() % 2])
            self.release(blocker)
        if fouler is not None:
            yield from self.wait(0.1)
            self.release(fouler)
        return res

    # ---- rebounds and loose balls
    def _rebound_spacing(self, landing, kind):
        if kind == "recovery":
            return {p: (p.pos + _u(landing - p.pos) * (max(0., d - 1.3) if (d := np.linalg.norm(landing - p.pos)) < 4.5 else 0.), False) for p in self.players}
        offense = (self.ball.shot_info or {}).get("team", self.possession)
        rim = self.basket_xy(offense)
        spots = {p: (p.pos + _u(p.pos - landing) * max(0.0, 1.8 - np.linalg.norm(p.pos - landing)), False) for p in self.players}
        matched = [p for p in self.team(1 - offense) if p.mark is not None and self.dist(p.pos, rim) < 5.0]
        for p in sorted(matched, key=lambda d: self.dist(self.people[d.mark].pos, rim))[:2]:
            man = self.people[p.mark]
            if (gap := self.dist(man.pos, rim)) < 5.0:
                spots[p] = (man.pos + _u(rim - man.pos) * min(0.9, gap * 0.5), True)
        return spots

    def chase_loose_ball(self, prefer_team=None, timeout=6.0, kind="rebound", candidates=None):
        players = self.players if candidates is None else candidates
        before = [(p, p.move_locked, p.target, p.speed_cap, p.face) for p in players]
        try:
            return (yield from self._intercept_loose_ball(prefer_team, timeout, kind, candidates))
        finally:
            for p, locked, target, speed, face in before:
                p.move_locked, p.target, p.speed_cap, p.face = locked, target, speed, face
                if p.act.name == "box_out":
                    p.set_action("idle", self.t, lock=False)

    @staticmethod
    def _loose_ball_travel(p: Person, P: np.ndarray, tt: np.ndarray, *, delay: float = 0.0, rebound_air: bool = True) -> tuple[np.ndarray, np.ndarray]:
        delta = P[:, :2] - p.pos
        dist = np.linalg.norm(delta, axis=1)
        closing = (delta @ p.vel) / np.maximum(dist, 1e-9)
        air_t = np.where(P[:, 2] > 1.9, (ACTIONS["rebound"].catch - ACTIONS["rebound"].jump[0]) * ACTIONS["rebound"].duration, 0.0) if rebound_air else 0.0
        t_avail = np.maximum(tt - delay, 0.0)
        t_g = np.maximum(t_avail - air_t, 0.0)
        v_max = 0.90 * p.max_speed
        t_ramp = np.minimum(t_g, np.maximum((v_max - closing) / max(p.accel, 1e-3), 0.0))
        v_to = np.minimum(v_max, closing + p.accel * t_g)
        travel = (closing * t_ramp + 0.5 * p.accel * t_ramp ** 2
                  + v_max * np.maximum(t_g - t_ramp, 0.0)
                  + np.maximum(v_to, 0.0) * (t_avail - t_g))
        return dist, travel

    @staticmethod
    def _predict_intercept_pos(p: Person, target: np.ndarray, tau: float, act: str) -> np.ndarray:
        adef = ACTIONS[act]
        air_t = max(0.0, (adef.catch - adef.jump[0]) * adef.duration) if adef.jump is not None and adef.catch is not None else 0.0
        t_g = max(0.0, tau - air_t)
        pos, vel = p.pos.copy(), p.vel.copy()
        n_steps = max(1, int(math.ceil(t_g / 0.04))) if t_g > 0 else 0
        h = t_g / n_steps if n_steps else 0.0
        for _ in range(n_steps):
            d = target - pos
            dist = float(np.linalg.norm(d))
            desired = (d / dist) * (p.max_speed * min(1.0, dist / (1.2 + 0.15 * p.max_speed))) if dist > 0.05 else np.zeros(2)
            dv = desired - vel
            lim = (p.accel if float(np.dot(desired, vel)) >= float(np.dot(vel, vel)) * 0.9 else p.decel) * h
            if (n := float(np.linalg.norm(dv))) > lim:
                dv = dv * (lim / n)
            vel = vel + dv
            if (sp := float(np.linalg.norm(vel))) > p.max_speed:
                vel = vel * (p.max_speed / sp)
            pos = pos + vel * h
        return pos + vel * max(0.0, tau - t_g)

    def _pick_chaser(self, P, V, tt, prefer_team, kind, candidates):
        best, best_t = None, 1e9
        for p in (self.players if candidates is None else candidates):
            if kind == "recovery":
                delta = P[:, :2] - p.pos
                distance = np.linalg.norm(delta, axis=1)
                closing = (delta @ p.vel) / np.maximum(distance, 1e-9)
                delay = max(0., p.anim.flight.landing - self.t) if p.airborne else 0.
                travel = np.minimum(p.max_speed * tt, closing * tt + 0.5 * p.accel * np.maximum(tt - delay, 0.) ** 2)
                hits = np.flatnonzero((tt >= delay) & (distance <= travel + 0.5) & (P[:, 2] <= p.body.reach) & ((V[:, 2] <= 0) | (P[:, 2] <= 2.0)))
                if hits.size and (score := tt[hits[0]] + 0.001 * distance[hits[0]] - (0.20 if prefer_team is not None and p.team == prefer_team else 0.0)) < best_t:
                    best, best_t = p, score
                continue
            if p.airborne:
                continue
            distance, travel = self._loose_ball_travel(p, P, tt, rebound_air=True)
            for i in range(3, len(P), 2):
                if P[i, 2] <= p.body.reach + 0.55 and not (V[i, 2] > 0 and P[i, 2] > 2.0) and distance[i] <= travel[i] + 0.50:
                    if (score := tt[i] - (0.45 if prefer_team is not None and p.team == prefer_team else 0) + 0.12 * (p.role not in ("PF", "C"))) < best_t:
                        best, best_t = p, score
                    break
        return best

    def _intercept_loose_ball(self, prefer_team, timeout, kind, candidates):
        b, rng, t_end, chosen, spacing = self.ball, self.rng, self.t + timeout, None, None
        path_pos = path_vel = None
        assigned, horizon, path_start = set(), math.ceil(2.5 / self.dt) + 1, -1
        act_for = lambda z: "rebound" if z > 1.9 else ("catch" if z > 0.7 else "pickup")
        while self.t < t_end:
            if b.state in (Ball.HELD, Ball.DRIBBLE):
                return self.people[b.holder]
            if b.state == Ball.DEAD:
                return None
            k = self.step_i - path_start
            if path_pos is None or k + horizon > len(path_pos) or not np.array_equal(path_pos[k], b.st.pos) or not np.array_equal(path_vel[k], b.st.vel):
                path_pos, path_vel, _, _ = self.phys.simulate(b.st, 3.0, self.dt)
                path_start, k = self.step_i, 0
            P, V = path_pos[k:k + horizon], path_vel[k:k + horizon]
            tt = np.arange(len(P)) * self.dt
            if (chosen is None or rng.random() < _tactics.step_chance(0.02, self.dt)) and (best := self._pick_chaser(P, V, tt, prefer_team, kind, candidates)) is not None:
                chosen = best
            if spacing is None and candidates is None:
                landing = P[min(len(P) - 1, round(0.6 / self.dt)), :2]
                spacing = self._rebound_spacing(landing, kind)
            if spacing is not None:
                if chosen in assigned and chosen.act.name == "box_out":
                    chosen.set_action("idle", self.t, lock=False)
                assigned.discard(chosen)
                for p, (target, boxing) in spacing.items():
                    if p is not chosen and p not in assigned and not (p.act_locked and kind == "rebound"):
                        self.move(p, target, p.max_speed if kind == "recovery" else 3.5, face=landing)
                        if boxing:
                            p.set_action("box_out", self.t, lock=False, mirror=p.pos[1] < landing[1])
                        assigned.add(p)
            if chosen is not None:
                reach = chosen.body.reach + (0.55 if kind == "rebound" else 0.0)
                bounds = np.array([self.phys.wall_x, self.phys.wall_y]) - 0.45
                if kind == "rebound":
                    delay = max(0., chosen.anim.flight.landing - self.t) if chosen.airborne else 0.
                    distance, travel = self._loose_ball_travel(chosen, P, tt, delay=delay, rebound_air=True)
                    ci = None
                    for i in range(2, len(P)):
                        if P[i, 2] > reach or (V[i, 2] > 0 and P[i, 2] > 2.0):
                            continue
                        act_i = act_for(P[i, 2])
                        lead_i = self.action_lead(act_i)
                        if tt[i] < lead_i - self.dt * 0.5 or distance[i] > travel[i] + 0.50:
                            continue
                        if tt[i] <= lead_i + self.dt * 0.5:
                            off_i = P[i, :2] - chosen.pos
                            tgt_i = np.clip(P[i, :2] - _u(off_i) * 0.35 if np.linalg.norm(off_i) > 0.40 else chosen.pos, -bounds, bounds)
                            if np.linalg.norm(P[i, :2] - self._predict_intercept_pos(chosen, tgt_i, float(tt[i]), act_i)) > 0.62:
                                continue
                        ci = i
                        break
                else:
                    ci = next((i for i in range(2, len(P)) if P[i, 2] <= reach and not (V[i, 2] > 0 and P[i, 2] > 2.0)
                               and tt[i] >= self.action_lead(act_for(P[i, 2])) - self.dt * 0.5
                               and np.linalg.norm(P[i, :2] - chosen.pos) - 0.5 <= chosen.max_speed * 0.9 * max(tt[i] - 0.1, 0)), None)
                if ci is not None:
                    pt, chosen.move_locked = P[ci], True
                    off = pt[:2] - chosen.pos
                    if kind == "recovery" and candidates is None:
                        chosen.target = pt[:2] - _u(off) * 0.35 if np.linalg.norm(off) > 0.40 else chosen.pos
                        if chosen.act_locked and not chosen.airborne and ACTIONS[chosen.act.name].jump and self.t >= chosen.act.landing:
                            chosen.set_action("idle", self.t, lock=False)
                    else:
                        chosen.target = pt[:2] - _u(off) * 0.35 if np.linalg.norm(off) > 0.4 else chosen.pos
                    chosen.target, chosen.speed_cap, chosen.face, act = np.clip(chosen.target, -bounds, bounds), chosen.max_speed, pt[:2], act_for(pt[2])
                    if tt[ci] <= self.action_lead(act) + self.dt * 0.5 and not chosen.act_locked:
                        chosen.set_action(act, self.t, aim=pt)
                        self.schedule_catch(chosen, self.t + tt[ci])
                        pending = b.catch_by
                        try:
                            yield from self.wait_until(lambda: b.state in (Ball.HELD, Ball.DEAD) or b.catch_by is None, 1.5)
                        finally:
                            if b.catch_by is pending:
                                b.catch_by = None
                        if b.state == Ball.HELD and b.holder == chosen.pid:
                            ev_kw = dict(kind="offensive" if (b.shot_info or {}).get("team") == chosen.team else "defensive") if kind == "rebound" else {}
                            self.event("rebound" if kind == "rebound" else "recovery", chosen.team, chosen.pid, xy=chosen.pos, **ev_kw)
                            return chosen
                        chosen = None
            yield
        return None

    # ---- delegated tactics & movement
    tactics_update = lambda self: _tactics.update_tactics(self, self.possession, Ball.FLIGHT)
    _approach_face = staticmethod(_tactics.approach_face)
    _zone_spots = lambda self, def_team, ball_xy: _tactics.zone_spots(self, def_team, ball_xy)
    _refs_update = lambda self, off_team: _tactics.update_refs(self, off_team)
    move_people = lambda self: _steering.move_people(self, dribble_impact=DRIBBLE_IMPACT, ball_dribble=Ball.DRIBBLE, ball_held=Ball.HELD)
    _resolve_overlaps = lambda self: _steering.resolve_overlaps(self)

    # ------------------------------------------------------------------ main step
    def step(self):
        b, dt = self.ball, self.dt
        if self.script is not None:
            try:
                next(self.script)
            except StopIteration:
                self.script = None
        self.tactics_update()
        self.move_people()
        for p in self.people:
            hb = self.holder()
            if p.act_locked and p.act.done(self.t):
                p.act_locked = False
                p.set_action(("dribble" if b.state == Ball.DRIBBLE else "hold") if hb is p else "idle", self.t, lock=False,
                             mirror=(b.dribble_hand == "l") != p.left_handed if hb is p else False)
            if hb is not p and ACTIONS[p.act.name].holds_ball[1] > 0 and ACTIONS[p.act.name].loop:
                p.set_action("idle", self.t, lock=False)
            live_offball, sp_v = (p.kind == "player" and p is not hb and b.live and not self.dead_ball), np.linalg.norm(p.vel)
            if p.act.name == "idle" and live_offball and self.t > p.anim.fade_release_t + 1.42 and sp_v < 1.0:
                p.set_action("ready", self.t, lock=False)
            elif (p.act.name == "ready" and live_offball and sp_v > 1.6) or (
                    self.dead_ball and p is not hb and not p.airborne and p.act.name in LIVE_STANCES and not (p.act.name == "ready" and p.move_locked)) or (
                    (p.act.name == "hands_on_knees" or (self.dead_ball and p.act.name == "clap")) and sp_v > 0.45):
                p.set_action("idle", self.t, lock=False)
            ft_flight = b.flight_kind == "shot" and b.shooter == p.pid and b.shot_info["kind"] == "free_throw" and b.state == Ball.FLIGHT
            p.act.look_at = self.c.rim_center(self.side(p.team)) if p.act.name in ("free_throw", "pump_fake", "hesitation") or ft_flight else b.st.pos.copy()

        hb = self.holder()
        if b.state == Ball.DRIBBLE and hb is not None:
            newpos = self.dribble_ball_pos(hb, dt)
            b.st.vel, b.st.pos = (newpos - b.st.pos) / dt, newpos
        catch_pads = None
        if b.catch_by is not None and self.t + dt >= b.catch_by[1] - 1e-9:
            receiver = self.people[b.catch_by[0]]
            catch_pads, catch_start = self._hand_pads(receiver.joints), b.st.pos.copy()

        previous_poses = {p.pid: p.joints for p in self.people} if b.state in (Ball.FLIGHT, Ball.LOOSE, Ball.DEAD) else {}
        positions, velocities = np.array([p.pos for p in self.people]), np.array([p.vel for p in self.people])
        for p in self.people:
            bw = b.st.pos if (hb is p and b.state == Ball.DRIBBLE) else None
            nearby = (np.concatenate((np.delete(positions, p.pid, axis=0), np.delete(positions + 0.15 * (velocities - p.vel), p.pid, axis=0)))
                      if p.act.name in ("defense", "deny", "dribble") else None)
            cross = ((1 if (b.dribble_hand == "l") == (b.dribble_phase >= DRIBBLE_IMPACT) else -1) * math.sin(math.pi * b.dribble_phase) ** 2
                     if (bw is not None and b.dribble_cross) else 0.0)
            set_feet = (hb is p and p.kind == "player" and b.state == Ball.HELD and self.footwork.holder == p.pid
                        and self.footwork.steps >= 1 and self.footwork.steps + sum(f["swing"] for f in (p.anim.feet or ())) >= 2)
            p.anim._help_side = bool(p.help_side)
            p.anim._pivot = max(0, self.footwork.pivot) if set_feet else 0
            p.joints, p.ball_in_hands, p.info = p.anim.update(self.t, dt, p.pos, p.vel, p.yaw, p.act,
                                                              ball_world=bw, neighbors=nearby, crossover=cross, set_feet=set_feet)
            if not p.airborne:
                p.last_floor_pose = p.joints

        if b.state == Ball.HELD and hb is not None:
            newpos = (hb.ball_in_hands if hb.ball_in_hands is not None
                      else 0.5 * (hb.joints[J["l_hand"]] + hb.joints[J["r_hand"]]) + np.array([math.cos(hb.yaw), math.sin(hb.yaw), 0]) * 0.06)
            if hb.act.transfer_grip is not None:
                contact_t, pad, yaw, offset = hb.act.transfer_grip
                if (blend := smooth((self.t - contact_t) / 0.16)) < 1:
                    cs, sn = math.cos(hb.yaw - yaw), math.sin(hb.yaw - yaw)
                    anchored = self._hand_pads(hb.joints)[pad] + np.array([cs * offset[0] - sn * offset[1], sn * offset[0] + cs * offset[1], offset[2]])
                    newpos = anchored + blend * (newpos - anchored)
                else:
                    hb.act.transfer_grip = None
            palms = hb.joints[[J["l_hand"], J["r_hand"]]]
            if np.linalg.norm(palms - newpos, axis=1).min() > self.c.ball_radius + 0.09:
                palm = palms[np.argmin(np.linalg.norm(palms - b.st.pos, axis=1))]
                newpos = palm + _u(newpos - palm) * self.c.ball_radius
            b.st.vel, b.st.pos = (newpos - b.st.pos) / dt, newpos
        elif b.state in (Ball.FLIGHT, Ball.LOOSE, Ball.DEAD):
            start = b.st.pos.copy()
            for c in self.phys.step(b.st, dt, self.t):
                if c.kind == "made" and b.flight_kind == "shot" and not b.made_flag and b.live:
                    b.made_flag, si = True, b.shot_info
                    self.score[si["team"]] += si["points"]
                    self.event("made", si["team"], si["shooter"], xy=si["xy"], points=si["points"], kind=si["kind"])
                    if not self.dead_ball:
                        self.shot_clock_hold = "inbound"
                elif c.kind in ("rim", "backboard") and c.speed > 0.4:
                    if c.kind == "rim" and b.flight_kind == "shot":
                        if b.made_flag:
                            continue    # the made ball brushing the rim from inside / below on its way through the net
                        b.shot_info["rim_contact"] = True
                        if not self.dead_ball:
                            self.shot_clock_hold, self.shot_clock_rim_team = "rim", b.shot_info["team"]
                    self.event(f"{c.kind}_hit", None, None, xy=c.pos[:2], speed=float(c.speed))
                elif c.kind == "floor" and c.speed > 1.0:
                    self.event("floor_bounce", None, None, xy=c.pos[:2], speed=float(c.speed))
            if self.dead_ball or (b.state == Ball.FLIGHT and b.made_flag):
                receiver_id = b.catch_by[0] if b.catch_by is not None else None
                obstacles = (p for p in self.people if p.pid != receiver_id and p.act.name not in ("pickup", "catch", "rebound"))
                self.phys.player_contact(b.st, start, dt, obstacles, previous_poses)
            if catch_pads is not None:
                if (contact := self._catch_contact(catch_start, catch_pads, receiver)) is not None:
                    b.st.pos = contact
                    pads = self._hand_pads(receiver.joints)
                    pad = 4 + int(np.linalg.norm(pads[4:] - contact, axis=1).argmin())
                    if receiver.act.name in ("catch", "running_catch"):
                        receiver.act.aim = contact.copy()
                        receiver.anim.catch_anchor = None
                        adef = ACTIONS[receiver.act.name]
                        if adef.jump is None and adef.catch is not None and receiver.act.tn(self.t + dt) < adef.catch:
                            receiver.act.t0 = (self.t + dt) - adef.duration * adef.catch / receiver.act.speed
                    if receiver.act.name in ("catch", "running_catch", "rebound"):
                        incoming = b.st.vel - np.r_[receiver.vel, 0.0]
                        receiver.act.catch_impact = (self.t + dt, incoming * min(0.26, 2.2 / max(np.linalg.norm(incoming), 1e-6)))
                    self.give_ball(receiver)
                    if receiver.act.name not in DUNKS and receiver.act.name != "rebound":
                        receiver.act.transfer_grip = (self.t + dt, pad, receiver.yaw, contact - pads[pad])
                elif self.t + dt >= b.catch_by[2]:
                    b.catch_by = None
            if self.oob_check and b.live and b.state != Ball.DEAD and not self.c.in_bounds(b.st.pos[:2], margin=-0.02) and b.st.pos[2] < 0.5:
                self.whistle("out_of_bounds", team=None)

        w = (np.array([0., 0., self.holder().info["yaw_rate"] if self.holder() is not None and not self.cut_flag else 0.0]) if b.state == Ball.HELD
             else np.cross(_Z, b.st.vel) * (0.35 * smooth(min(b.dribble_phase, 1 - b.dribble_phase) / 0.20) / self.c.ball_radius) if b.state == Ball.DRIBBLE
             else b.st.spin)
        if (wn := np.linalg.norm(w)) > 1e-6:
            a = wn * dt
            b.quat = quat_mul(np.r_[math.cos(a / 2), w / wn * math.sin(a / 2)], b.quat)
            b.quat /= np.linalg.norm(b.quat)
        held = b.holder if b.state == Ball.HELD else None
        self.footwork.update(held, foot_contacts(self.people[held]) if held is not None else (), self.step_i)
        self._update_shot_clock()
        self.t += dt
        if self.start in ("buzzer_beater", "shot_clock_violation") and hasattr(self, "buzzer_deadline"):
            self.shot_clock = max(0., self.buzzer_deadline - self.t)
        self.step_i += 1

    # ------------------------------------------------------------------ shot clock
    def reset_shot_clock(self, seconds=None, team=None, hold=None):
        """Set the shot clock (full by default) for `team`; `hold` keeps it stopped (e.g. until a throw-in is touched)."""
        self.shot_clock = self.c.shot_clock if seconds is None else float(seconds)
        if team is not None:
            self.shot_clock_team = team
        self.shot_clock_hold, self.shot_clock_rim_team = hold, None

    def _update_shot_clock(self):
        """Reset on a change of control (full) or on regaining control after rim contact (the offensive-rebound reset
        for the shooting team, full for the other), then count down while the ball is live."""
        hb = self.holder()
        if hb is not None and hb.kind == "player":
            if self.shot_clock_hold == "rim":
                self.shot_clock = (self.c.offensive_rebound_clock(frontcourt=float(hb.pos[0]) * self.side(hb.team) > 0)
                                   if hb.team == self.shot_clock_rim_team else self.c.shot_clock)
                self.shot_clock_team, self.shot_clock_hold, self.shot_clock_rim_team = hb.team, None, None
            elif hb.team != self.shot_clock_team:
                self.shot_clock, self.shot_clock_team = self.c.shot_clock, hb.team
        if self.shot_clock_running():
            self.shot_clock = max(0.0, self.shot_clock - self.dt)

    def shot_clock_running(self):
        return (self.shot_clock_hold is None and self.shot_clock_team is not None and not self.dead_ball
                and self.ball.live and self.phase is None)

    def shot_clock_expired(self):
        """The clock ran out in live play with no shot in the air (the officiating showcases run their own buzzer)."""
        b = self.ball
        return (self.shot_clock <= 0.0 and self.shot_clock_running()
                and not (b.flight_kind == "shot" and b.state in (Ball.FLIGHT, Ball.LOOSE))
                and not (self.start in ("buzzer_beater", "shot_clock_violation") and hasattr(self, "buzzer_deadline")))

    def whistle(self, kind, team=None, player=None, keep_ball_live=False, **attrs):
        if self.dead_ball:
            return
        self.dead_ball, holder = True, self.holder()
        for p in self.players:
            if p is not holder and not p.airborne and p.act.name in LIVE_STANCES:
                p.set_action("idle", self.t, lock=False)
        if not keep_ball_live:
            self.ball.live, self.ball.catch_by = False, None
            if self.ball.state == Ball.FLIGHT:
                self.ball.state = Ball.DEAD
        self.whistle_t = self.t
        self.event("whistle", team, player, xy=self.ball.st.pos[:2], kind=kind, **attrs)
        if kind == "out_of_bounds":
            last = self.people[self.ball.last_touch] if self.ball.last_touch is not None else None
            self.event("out_of_bounds", last.team if last else None, last.pid if last else None, xy=self.ball.st.pos[:2])
            if holder is None:
                self.ball.state = Ball.DEAD

    def snapshot(self):
        b = self.ball
        return dict(
            t=self.t, joints=np.stack([p.joints for p in self.people]).astype(np.float32),
            pos=np.stack([p.pos for p in self.people]).astype(np.float32),
            vel=np.stack([p.vel for p in self.people]).astype(np.float32),
            yaw=np.array([p.yaw for p in self.people], np.float32),
            action=[p.act.name for p in self.people], loco=[p.loco for p in self.people],
            airborne=np.array([p.airborne for p in self.people]),
            foot_contact=np.array([foot_contacts(p) for p in self.people], dtype=bool),
            pass_target=self.people[b.holder].act.pass_target if b.state == Ball.HELD and b.holder is not None else None,
            held_footwork=(self.footwork.start, self.footwork.pivot, self.footwork.steps),
            contest_targets=[p.act.contest_target for p in self.people],
            guarding_pid=np.array([p.mark if p.team == 1 - self.possession and p.mark is not None else -1 for p in self.people], dtype=np.int32),
            ball_pos=b.st.pos.astype(np.float32).copy(), ball_vel=b.st.vel.astype(np.float32).copy(),
            ball_quat=b.quat.astype(np.float32).copy(), dribble_phase=b.dribble_phase if b.state == Ball.DRIBBLE else None,
            ball_state=b.state, ball_holder=-1 if b.holder is None or b.state not in (Ball.HELD, Ball.DRIBBLE) else int(b.holder),
            possession=int(self.possession), attack_side=self.side(self.possession), score=tuple(self.score),
            buzzer_remaining=max(0, self.buzzer_deadline - self.t) if hasattr(self, "buzzer_deadline") else None,
            shot_clock=float(self.shot_clock),
            dead=bool(self.dead_ball), cut=bool(self.cut_flag),
        )
