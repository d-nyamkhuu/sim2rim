"""Ball lift and hand timing for a shot. Time is relative to last contact."""
import numpy as np

from .anatomy import UP, axes, smooth, unit, xyz
from .routes import curve


def lift(ball, hands, targets, xy, facing, jump, height, radius, primary, kind):
    """Write the gather-to-release interval (inclusive), in the moving body frame.

    Keep the incoming catch intact. Load near the hip, lift past the brow,
    then push forward through the last part of elbow extension. The moving
    origin includes the actual takeoff parabola, even on short approaches.
    """
    t = np.arange(1-len(ball), 1)
    f, left = axes(facing)
    outside = (1-2*primary)*left
    origin = xyz(xy) + jump[:, None]*UP
    start = (ball[0]-origin[0])/height
    initial = [start @ f[0], start @ outside[0], start[2]]
    running = kind in ("layup", "floater", "finger_roll", "reverse_layup")
    # Fractions of stature relative to the foot of the standing player.
    # Keep the set point in front of the face and over the driving arm.
    end = (.253, .098, 1.158)
    if running:
        end = (.211, .139, 1.180)
    if kind in ("finger_roll", "reverse_layup"):
        end = (.286, .144, 1.130)
    if kind == "hook":
        end = (.135, -.068, 1.165)
    if kind in ("set_shot", "free_throw"):
        end = (.246, .098, 1.148)
    if kind == "dunk":
        # Match the centre and elevation reserved at the rim.
        end = (.39/height, .28/height, 1.123)
    set_tick = max(-23, int(.58*t[0]))
    width = .102 if running else .071
    knots = [(t[0], initial, [0., 0., 0.])]
    if t[0] < -48:
        knots.append((-40, [.213, .062, .622], [0., 0., .32]))
    knots.extend([
        (set_tick, [.192, width, .842], [0., .22, 1.68]),
        (0, end, [.7, 0., .57]),
    ])
    ahead, across, z = curve(t, knots).T
    ball[:] = origin + height*(ahead[:, None]*f + across[:, None]*outside + z[:, None]*UP)
    hands[1:] = True
    separate = 15 if running or kind in ("hook", "dunk") else 7
    hands[-separate:, 1-primary] = False
    # Roll around the sphere into the loaded hand. The guide hand pushes
    # against the side only and leaves before the wrist starts to turn.
    u = smooth((t-set_tick+16)/19)[:, None]
    support = unit(outside-.58*f-.25*UP)
    under = unit(-.38*f-UP)
    radial = unit((1-u)*support + u*under)
    targets[1:, primary] = (ball + radius*radial)[1:]
    guide = unit(-outside-.32*f-.09*UP)
    targets[1:, 1-primary] = (ball + radius*guide)[1:]


def gather(game, start, release, kind):
    """Place the ball and establish both grips before aiming a live shot."""
    actor = game.handler
    span = slice(start, release+1)
    game.owner[start+1:release+1] = actor
    lift(game.ball[span], game.hands[span, actor], game.targets[span, actor],
         game.floor.xy[span, actor], game.floor.facing[span, actor],
         game.floor.jump[span, actor], game.actors[actor]["height"],
         game.court.ball_radius, game.primary, kind)
    return game.ball[release]
