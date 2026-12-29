"""Reserved floor routes and formations. Every directed play is built from these."""

import numpy as np

from .routes import curve
from .timeline import HZ


def route(game, actor, ticks, to, look=None, *, velocity=(0, 0)):
    """Reserve one player's floor route during a choreographed interaction."""
    floor = game.floor
    t = floor.t
    sl = slice(t, t + ticks + 1)
    start = floor.xy[t, actor]
    xy = curve(
        np.arange(ticks + 1), [(0, start, floor.velocity[actor]), (ticks, to, velocity)]
    )
    floor.xy[sl, actor] = xy
    target = np.asarray(look) if look is not None else game.rim()[:2]
    # Author a starting direction at tick zero. Once the game has moved,
    # respect the committed heading and turn along the shortest angular path.
    view = target - xy
    desired = np.arctan2(view[:, 1], view[:, 0])
    valid = np.linalg.norm(view, axis=1) > 1e-8
    yaw = np.empty(ticks + 1)
    facing = floor.facing[t, actor]
    yaw[0] = desired[0] if not t and valid[0] else np.arctan2(facing[1], facing[0])
    for i in range(1, ticks + 1):
        delta = (desired[i] - yaw[i - 1] + np.pi) % (2 * np.pi) - np.pi
        yaw[i] = (
            yaw[i - 1] + max(-6.0 / HZ, min(6.0 / HZ, delta))
            if valid[i]
            else yaw[i - 1]
        )
    floor.facing[sl, actor] = np.column_stack((np.cos(yaw), np.sin(yaw)))
    floor.locked[actor] = t + ticks


def formation(game, **changes):
    xy = game.floor.xy[0].copy()
    for label, point in changes.items():
        xy[int(label[1:])] = point
    game.set_start(xy, 0)


def stopped_shot(game, kind, *, restart=True):
    """Shoot and recover a dead-clock ball without charging live time."""
    old_len = len(game.clocks)
    clock, shot = game.game_clock, game.shot_clock
    game.shot(kind, make=True, restart=restart)
    for entry in game.clocks[old_len:]:
        entry.update(game=clock, shot=shot, paused=True)
    game.game_clock = clock
    if not restart:
        game.shot_clock = shot
