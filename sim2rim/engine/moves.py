"""In-play moves with explicit passing lanes, cuts, and changes of guard."""
import numpy as np

from .choreography import formation, route
from .routes import right, unit
from .strategy import pass_timing
from .timeline import HZ, rng

EVENTS = ("hesitation", "crossover", "backdoor_cut", "pass:skip", "double_team", "switch", "roll")


def _exchange(g, one, two):
    marks = g.floor.marks
    g.floor.next_switch_tick = g.t+round(.75*HZ)
    a, b = one//2, two//2
    marks[[a, b]] = marks[[b, a]]
    g.event("switch", actor=one, other=two, target=int(2*marks[a]),
            other_target=int(2*marks[b]))


def _pindown(g, exchange):
    """A big frees the wing. Swap the two off-ball assignments at the pick."""
    formation(g, p0=(4.5, .2), p1=(5.8, .2), p8=(7.4, 3.5), p2=(10.1, 4.8),
              p3=(9.1, 4.), p9=(8.25, 2.5))
    route(g, 8, 112, [7.4, 3.65], [10.1, 4.8])
    route(g, 2, 160, [5.65, 4.7], [4.5, .2])
    if exchange:
        g.floor.next_switch_tick = 77
        route(g, 3, 77, [8.32, 3.86], [7.4, 4.7])
        route(g, 9, 77, [7., 2.64], [7.4, 4.7])
    g.hold(77)
    g.event("screen", actor=8, target=2, kind="pindown")
    if exchange:
        _exchange(g, 3, 9)
        route(g, 3, 112, [9.42, 2.85], [9.46, 1.77])
        route(g, 9, 102, [6.12, 3.64], [5.65, 4.7])
    g.hold(35)
    route(g, 8, 99, [9.46, 1.77], [4.5, .2])
    g.pass_to(2)


def _horns(g):
    high = (8.15, 2.25)
    finish = (10.4, -.76)
    zone = g.floor.defense.startswith("zone")
    # Match the weak-side defenders to their zones from the start so
    # they don't have to cross the paint as the high post feeds the cut.
    weak, strong = (11.5, -4.8), (10.6, 3.9)
    if g.floor.defense == "zone_32":
        weak, strong = strong, weak
    formation(g, p0=(5., .1), p1=(6.75, -.1), p8=high, p6=(8.15, -2.25),
              p2=(6.5, 5.35), p3=(8.95, 3.45) if zone else (7.86, 4.8),
              p4=(11.3, -6.6), p5=weak, p7=strong if zone else (9.42, -2.85),
              p9=(11.4, .4) if zone else (9.36, 2.7))
    prep, flight, _ = pass_timing(g.xy[0], g.xy[8], g.pace)
    entry = prep + flight
    cut = 178
    route(g, 8, entry+cut, high, [6.6, -.58])
    route(g, 1, entry, [6.82, 0.], high)
    if zone:
        route(g, 3, entry+cut, [9.3, 2.66], high)
    elif g.floor.defense == "trap":
        route(g, 9, entry+cut, [9.17, 2.4], high)
    g.pass_to(8)
    # The guard bites on the entry pass and turns to chase late,
    # trailing the cutter instead of running through the bounce.
    route(g, 0, cut, finish, high)
    route(g, 1, 100, [6.4, 1.15], high)
    route(g, 6, 152, [6.75, -3.65], high)
    g.event("cut", actor=0, kind="horns_split")
    g.event("backdoor_cut", actor=0, other=1, target=8)
    # Time the feed to arrive on the last stride of the cut.
    prep, flight, _ = pass_timing(g.xy[8], finish, g.pace, bounce=True)
    g.hold(cut - prep - flight)
    g.pass_to(0, bounce=True)


def _post(g):
    formation(g, p0=(5.6, -4.1), p1=(6.6, -3.15), p8=(10.15, -3.25),
              p9=(11.44, -3.03), p4=(9.9, 6.43), p5=(9., 4.76),
              p3=(8.7, -.73), p2=(5.4, 4.2), p6=(4.5, -.65), p7=(5.7, -.6))
    # Keep the four participants in position through the actual catch,
    # dribble and release instead of counting down from a nominal pass.
    low_block = [10.15, -3.25]
    finish = np.array([10.42, -3.29])
    windup = round(42/g.pace)
    feed = windup + round(np.linalg.norm(g.xy[8]-g.xy[0])*HZ/12.8)
    dribble = 15 + round(47/np.sqrt(g.pace))
    join = feed+dribble+28
    route(g, 8, feed, low_block, g.xy[0])
    route(g, 9, join+windup, [11.45, -3.], finish)
    route(g, 3, join, [9.73, -2.26], finish)
    route(g, 4, join+windup+110, [9.9, 6.43], low_block)
    g.pass_to(8)
    g.event("post_up")
    route(g, 8, dribble, finish, g.xy[4])
    g.drive(finish, cycles=1)
    route(g, 8, 28, finish, g.xy[4])
    g.hold(28)
    route(g, 3, windup, g.xy[3], finish)
    g.event("double_team", actor=9, other=3, target=8)
    g.pass_to(4, skip=True)


def _screen_coverage(g):
    """How the screener's defender plays the pick. Zones have no such matchup."""
    if g.floor.defense == "man":
        return str(rng(g.seed, "pnr_coverage").choice(("drop", "switch", "hedge")))
    return g.floor.defense if g.floor.defense in ("switch", "trap") else None


def _roll(g):
    formation(g, p0=(5., 0.), p1=(6.1, .48), p8=(6.8, 1.55), p6=(7.7, -2.1),
              p2=(7., 5.), p3=(7.7, 4.1), p9=(7.94, 1.12))
    g.floor.next_switch_tick = 92
    route(g, 8, 92, [6.05, 1.42], [5., 0.])
    coverage = _screen_coverage(g)
    if coverage == "drop":
        # Give up the pull-up and stay between the roller and the rim.
        route(g, 9, 92, [9.5, .95], [5., 0.])
    elif coverage == "hedge":
        route(g, 9, 92, [7.2, 2.35], [5.4, .8])
    g.hold(92)
    g.event("screen", actor=8, target=0, kind="pnr", pnr_coverage=coverage)
    if coverage == "switch":
        _exchange(g, 1, 9)
    elif coverage == "hedge":
        # Show beside the pick, then chase the roller from behind.
        route(g, 9, 70, [6.85, 2.8], [5.4, 1.5])
    # Keep the roller moving to the receiving spot through the windup.
    duration = 2*(15+round(47/np.sqrt(g.pace))) + round(42/g.pace)
    route(g, 8, duration, [10., .86], [6.5, 2.5])
    if coverage == "drop":
        route(g, 9, duration, [11.4, .75], [6.5, 2.5])
    g.event("roll", actor=8, target=0)
    # A hedge takes away the corner and sends the dribbler wide of it.
    g.drive(np.array([5.6, 3.15] if coverage == "hedge" else [6.8, 2.72]), cycles=2)
    g.pass_to(8)


def _change_of_pace(g, move):
    actor = g.handler
    here = g.xy[actor].copy()
    f = unit(g.rim()[:2]-here)
    r = g.side*right(f)
    step = 15+round(47./np.sqrt(g.pace))
    if move == "hesitation":
        route(g, actor, step, here+1.12*f, g.rim()[:2])
        g.drive(here+1.12*f, cycles=1)
        g.event("hesitation", end=g.t+step)
        # Retain the dribble during a check step, then attack the gap.
        route(g, actor, step, here+1.13*f+.11*r, g.rim()[:2])
        g.drive(here+1.13*f, cycles=1)
        g.drive(here+4.4*f+1.6*r, cycles=2)
    else:
        route(g, actor, step, here+.78*f+.56*r, g.rim()[:2])
        g.drive(here+.78*f, cycles=1)
        route(g, actor, 2*step, here+3.14*f-1.6*r, g.rim()[:2])
        g.drive(here+3.14*f-1.6*r, cycles=2, crossover=True)


def opening(game, event):
    if event in ("hesitation", "crossover"):
        return _change_of_pace(game, event)
    if event == "switch":
        return _pindown(game, True)
    if event == "backdoor_cut":
        return _horns(game)
    if event in ("pass:skip", "double_team"):
        return _post(game)
    if event == "roll":
        return _roll(game)
    raise ValueError(f"Unknown in-play move {event}")


def _handoff(game):
    """Offer one side of the ball, then let the receiver close the free hand."""
    formation(game, p0=(6.0, 1.0), p2=(5.8, 4.1), p1=(7.1, -0.12))
    route(game, 2, 96, [6.0, 1.96], [6.0, 1.0])
    route(game, 0, 96, [6.0, 1.0], [6.0, 2.0])
    game.hold(78)
    # The handoff starts while the passer still controls the ball. Keep
    # the receiver in the native clock throughout that reach.
    game.advance(94, game.xy[0], "pass", target=2)
    game.carry(78)
    game.ball[78:95] += np.linspace(0.0, 1.0, 17)[:, None] * np.array(
        [0.0, 0.09, 0.0]
    )
    game.event("pass", kind="handoff", target=2)
    game.owner[94] = -1
    game.advance(95, game.xy[0], "pass", target=2)
    game.ball[95] = game.ball[94]
    game.give(2)
    game.event("catch")
    game.event("handoff", kind="dho")
    # The players face each other, so their right hands reach opposite
    # hemispheres. Withdraw the passer's guide hand before the receiver
    # arrives. Let the receiver secure the near side after the exchange.
    game.hands[68:95, 0, 0] = False
    game.hold(21)
    game.hands[95:116, 2, 0] = False


def set_play(game, start):
    if start == "pnr":
        _roll(game)
    elif start == "pindown":
        _pindown(game, game.floor.defense == "switch")
    elif start == "horns_split":
        _horns(game)
    elif start == "post_iso":
        _post(game)
    elif start == "dho":
        _handoff(game)
    elif start == "drive_kick":
        game.drive(np.array([8.4, 0.75]), cycles=3)
        game.pass_to(4, onehand=True)
    elif start == "zone_offense":
        game.floor.defense = "zone_23"
        game.pass_to(2)
        game.pass_to(6)
    elif start == "fullcourt_press":
        game.floor.defense = "press"
        game.set_start(
            game.floor.xy[0] - np.array([[15.0, 0.0]] * 10 + [[0.0, 0.0]] * 3), 0
        )
        game.pass_to(2)
        game.drive(np.array([-2.0, 3.0]), cycles=3)
