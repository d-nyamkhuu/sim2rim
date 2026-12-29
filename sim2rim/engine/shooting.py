"""Ball lift and hand timing for a shot. Time is relative to last contact."""
import numpy as np

from .anatomy import UP, axes, smooth, unit, xyz
from .routes import curve
from .timeline import HZ


def lift(ball, hands, targets, xy, facing, jump, height, radius, primary, kind, compact=0.):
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
        end = (.39/height, .28/height, dunk_level(height, radius))
    set_tick = max(-23, int(.58*t[0]))
    width = .102 if running else .071
    knots = [(t[0], initial, [0., 0., 0.])]
    knots.extend([
        (set_tick, [.174, width, .842], [0., .22, 1.68]),
        (0, end, [.7, 0., .57]),
    ])
    path = curve(t, knots)
    if t[0] < -44:
        # Give the dip more time and depth on a longer gather.
        load = max(-40, t[0]//2-10)
        knots.insert(1, (load, [.213, .062, .622], [0., 0., .32]))
        path += smooth((-t[0]-44)/20)*(curve(t, knots)-path)
    ahead, across, z = path.T
    # Each fitting retry shortens the set and launch together. Retain
    # enough room to clear the face and extend the shooting elbow.
    ahead -= smooth((t-t[0])/12)*min(.018, compact/height)
    ball[:] = origin + height*(ahead[:, None]*f + across[:, None]*outside + z[:, None]*UP)
    hands[1:] = True
    separate = 18 if running or kind in ("hook", "dunk") else 9
    hands[-separate:, 1-primary] = False
    # Roll around the sphere into the loaded hand. The guide hand pushes
    # against the side only and leaves before the wrist starts to turn.
    u = smooth((t-set_tick+16)/19)[:, None]
    support = unit(outside-.58*f-.25*UP)
    under = unit(-.38*f-UP)
    radial = unit((1-u)*support + u*under)
    if kind == "dunk":
        radial = dunk_grip(radial, f, outside, t)
    guide = unit(-outside-.32*f-.09*UP)
    for hand, direction in ((primary, radial), (1-primary, guide)):
        if np.isfinite(targets[0, hand]).all() and hands[0, hand]:
            incoming = unit(targets[0, hand]-ball[0])
            mix = smooth((t-t[0])/12)[:, None]
            direction = unit((1-mix)*incoming+mix*direction)
        targets[1:, hand] = (ball + radius*direction)[1:]


def push(ball, release, velocity, targets=None):
    """Wind up the final wrist push toward the committed flight velocity.

    Add a Hermite tangent correction with zero displacement at both ends.
    At the last held tick the ball already travels most of the launch
    speed. Aiming and every free-flight sample remain unchanged.
    """
    steps = np.arange(-8, 0)
    ticks = release+steps
    speed = (ball[release]-ball[release-1])*HZ
    delta = .68*np.asarray(velocity)-speed
    offset = (steps*((steps+8)/7)**2)[:, None]*delta/HZ
    ball[ticks] += offset
    if targets is not None:
        targets[ticks] += offset[:, None]


def dunk_level(height, radius):
    """Preserve elbow room for a downward finish at a fixed hoop height."""
    ahead = (.39-.8*radius)/height - .025
    across = (.28+.6*radius)/height - .09
    return .825 + np.sqrt(.361**2-ahead**2-across**2)


def dunk_grip(radial, f, outside, t):
    # Rise under the ball, then palm the back and side of the sphere.
    u = smooth((t+19)/19)[:, None]
    return unit((1-u)*radial+u*(.6*outside-.8*f))


def gather(game, start, release, kind):
    """Place the ball and establish both grips before aiming a live shot."""
    actor = game.handler
    span = slice(start, release+1)
    game.possess(start+1, release+1, actor)
    lift(game.ball[span], game.hands[span, actor], game.targets[span, actor],
         game.floor.xy[span, actor], game.floor.facing[span, actor],
         game.floor.jump[span, actor], game.actors[actor]["height"],
         game.court.ball_radius, game.primary, kind)
    return game.ball[release]


def follow(shots, hand, h, palm, shoulder, f, outward, ball, active):
    """Shape the shooting arm and the independent guide arm around contact.

    Return wrist angle, blend and elbow tuck. Only free intervals are
    re-posed. The last push can roll along the surface of the held ball.
    """
    pose = np.zeros((3, len(palm)))
    for release, kind, primary in shots:
        if not 0 <= release < len(palm):
            continue
        strong = hand == primary
        raised = kind in ("jumper", "three", "set_shot", "free_throw")
        dunk = kind in ("dunk", "alley_oop")
        # A lob can be a one-hand catch. Do not invent a guide-hand touch.
        grips = np.flatnonzero(active[max(0, release-20):release+1][::-1])
        if not len(grips):
            continue
        last = release-grips[0]
        if strong and last != release:
            continue
        hold = 34 if raised else 19
        if kind in ("set_shot", "free_throw"):
            hold = 48
        if not strong or dunk:
            hold = 6
        # Stop before another touch. A short gap hands control smoothly
        # back to the existing catch approach, even on a putback.
        stop = min(len(palm), release+hold+52)
        upcoming = np.flatnonzero(active[last+1:stop])
        if len(upcoming):
            stop = last+1+upcoming[0]
        free = np.arange(last+1, stop)
        dt = free-last
        w = smooth((release+hold+52-free)/52)
        if len(upcoming):
            w *= smooth((stop-free)/min(32, stop-last))
        if strong and not dunk:
            # Intersect the ball with a nearly extended shoulder-to-palm
            # reach. Select the lower point on the shot plane, rolling the
            # hand underneath without moving the already aimed trajectory.
            ray = ball[last]-shoulder[last]
            r = np.linalg.norm(ball[last]-palm[last])
            d = np.linalg.norm(ray)
            axis = unit(ray)
            tangent = unit(axis[2]*axis-UP, f[last])
            cosine = np.clip((d*d+r*r-(.366*h)**2)/max(2*d*r, 1.e-8), .56, 1.)
            normal = -cosine*axis + np.sqrt(1-cosine**2)*tangent
            ix = np.arange(max(0, last-11), last+1)
            ix = ix[active[ix]]
            u = smooth((ix-last+11)/11)[:, None]
            roll = unit((1-u)*unit(palm[ix]-ball[ix])+u*normal)
            palm[ix] = ball[ix] + r*roll
        anchor = (palm[last]-shoulder[last])/h
        if strong:
            # Finish the elbow, then let the hand fold toward the rim.
            push = .065 if raised else -.032
            reach = unit(anchor+push*f[last] - (.24 if dunk else .0)*UP)
            end = .37*reach
            move = 11
        else:
            # Peel outwards instead of following the launch vector.
            end = .195*f[last]+.036*outward[last]+(.162 if raised else -.068)*UP
            move = 22 if raised else 18
        offset = anchor + smooth(dt[:, None]/move)*(end-anchor)
        # Recover in front of the chest instead of pulling the hand
        # directly down through the shoulder.
        offset += .27*(1-w[:, None])*f[free]
        palm[free] += w[:, None]*(shoulder[free]+h*offset-palm[free])

        ticks = np.arange(max(0, last-31), stop)
        age = ticks-last
        weight = smooth((age+31)/14)
        weight[age > 0] *= w
        snap = 48. if raised or dunk else 28.
        flex = -34.+(34.+snap)*smooth((age+8)/18) if strong else 4.
        pose[0, ticks] = flex
        pose[1, ticks] = weight
        if strong:
            pose[2, ticks] = weight
    return pose
