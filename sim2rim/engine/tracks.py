"""Per-tick record of the ball and of the hands that touch it."""

import numpy as np

from . import shooting
from .physics import ballistic


class BallTrack:
    """Ball centers, owners and palm contacts for each tick, written ahead of the clock.

    Ranges run from start up to, but not including, stop.
    """

    def __init__(self, ticks):
        self.ball = np.zeros((ticks, 3))
        self.owner = np.full(ticks, -1, np.int16)
        self.hands = np.zeros((ticks, 13, 2), bool)
        self.targets = np.full((ticks, 13, 2, 3), np.nan)

    def place(self, start, path):
        """Put the ball at a point, or along a path that begins at start."""
        path = np.atleast_2d(path)
        self.ball[start:start+len(path)] = path

    def nudge(self, start, offsets):
        """Bend a path that is already planned."""
        self.ball[start:start+len(offsets)] += offsets

    def fly(self, point, velocity, start, stop):
        """Free flight without contacts, including the arrival at stop."""
        self.place(start, ballistic(point, velocity, np.arange(stop-start+1)))

    def push(self, actor, release, velocity):
        """Wind up the wrists toward the launch velocity of a shot."""
        shooting.push(self.ball, release, velocity, self.targets[:, actor])

    def possess(self, start, stop, actor=-1):
        """Record the owner. The ball is loose without one."""
        self.owner[start:stop] = actor

    def touch(self, tick, actor, hand, palm=None):
        """Put one hand on the ball, optionally at a palm position."""
        self.hands[tick, actor, hand] = True
        if palm is not None:
            self.targets[tick, actor, hand] = palm

    def press(self, ticks, actor, hand, offsets):
        """Aim a palm at an offset from the planned ball center."""
        self.targets[ticks, actor, hand] = self.ball[ticks] + offsets

    def withdraw(self, start, stop, actor=slice(None), hand=slice(None)):
        """Take hands off the ball. Applies to everyone by default."""
        self.hands[start:stop, actor, hand] = False
