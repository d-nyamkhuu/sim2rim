"""Directed basketball possessions. Run with python -m sim2rim.engine.play."""
import argparse
import json
from pathlib import Path

import numpy as np

from .body import solve
from .dimensions import recorded_court
from .possession import propose
from .routes import SCENARIOS, proposals, request, routes
from .timeline import HZ, J, Replay


class Unsatisfied(ValueError):
    """The attempt budget was exhausted before a feasible motion was found."""

    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__(f"No feasible action in {len(attempts)} attempts")


def _minimum_gap(a, b):
    """Closest horizontal separation along all linearly swept tick intervals."""
    p = a - b
    delta = np.diff(p, axis=0)
    fraction = -np.sum(p[:-1]*delta, axis=1)/np.maximum(1e-12, np.sum(delta**2, axis=1))
    nearest = p[:-1]+delta*np.clip(fraction, 0, 1)[:, None]
    return np.linalg.norm(nearest, axis=1).min()


def _candidate(req, choice):
    group, events = routes(req, choice)
    xy = np.stack([a.xy for a in group], axis=1)
    speed = np.linalg.norm(np.diff(xy, axis=0)*HZ, axis=-1)
    if speed.max() > 8.5:
        raise ValueError("Route speed")
    gap = min(_minimum_gap(xy[:, i], xy[:, j])
              for i in range(len(group)) for j in range(i))
    if gap < .6:
        raise ValueError("Player clearance")
    side = 1 if req["hand"] == "right" else -1
    # Contract the grip in response to IK. Re-simulate the entire pending
    # flight so no correction ever pulls a ball off its free trajectory.
    choice["fits"] = []
    compact = 0.
    for _ in range(3):
        ball = propose(req, choice, group, compact)
        motions = []
        for i, a in enumerate(group):
            focus = ball.path.copy()
            shots = ()
            if i == 0 and "release" in choice["times"]:
                release = choice["times"]["release"]
                focus[release-45:] = req["rim"]
                kind = "layup" if req["scenario"] == "layup" else "three"
                shots = ((release, kind, int(side > 0)),)
            motion = solve(req["actors"][i]["height"], a.xy, a.facing, ball.path,
                           ball.hands[:, i], jump=a.jump, targets=ball.targets[:, i],
                           phase=choice["phase"] + .23*i + .5*(side < 0),
                           cadence=choice["cadence"], defender=i == 1, side=side, focus=focus,
                           shots=shots)
            motions.append(motion)
        reach = max(float(m.reach.max()) for m in motions)
        choice["fits"].append(dict(compact=compact, reach=reach))
        if reach < .008:
            break
        compact += min(.07, 1.4*reach+.01)
    else:
        raise ValueError("Grip out of reach")
    if max(m.stretch.max() for m in motions) > .015:
        raise ValueError("Foot plant out of reach")
    support = np.stack([m.support for m in motions])
    if support.max() > .68:
        raise ValueError("Unsupported stride")
    joints = np.stack([m.joints for m in motions], axis=1)
    body = joints[:, 1, [J["pelvis"], J["chest"], J["head"]]]
    clearance = np.linalg.norm(ball.path[:, None] - body, axis=-1).min()
    if clearance < .31:
        raise ValueError("Ball intercepted")
    # Compare accelerations, support, goal residual and distance to preferred
    # windows only after all hard requirements have passed.
    acceleration = np.diff(xy, n=2, axis=0)*HZ**2
    jumps = np.diff(joints, n=2, axis=0)*HZ
    timing = sum(((choice["times"][k] - .5*(a+b))/max(1, b-a))**2
                 for k, (a,b) in req["windows"].items())
    cost = (timing + reach*45 + compact + 5*support.mean() +
            .035*np.mean(acceleration**2) + 6*np.mean(jumps**2) + .15/gap)
    choice.update(cost=float(cost), compact=compact, separation=float(gap),
                  peak_support_error=float(support.max()), peak_reach_error=reach)
    facing = np.stack([a.facing for a in group], axis=1)
    court = recorded_court(req)
    meta = dict(court=court.name, board_shape=court.board_shape, environment=court.environment,
                ball_radius=court.ball_radius, scenario=req["scenario"], seed=req["seed"], pace=req["pace"],
                hand=req["hand"], rim=req["rim"], source="directed", request=req,
                xy=xy.tolist(), yaw=np.arctan2(facing[:, :, 1], facing[:, :, 0]).tolist())
    return Replay(joints, ball.path, ball.owner, np.stack([m.feet for m in motions], axis=1),
                  ball.hands, sorted(events+ball.events, key=lambda e: e["tick"]), req["actors"], meta)


def plan(req, attempts=9):
    """Rank a bounded set of complete critical contact windows, deterministic ties."""
    if attempts < 1:
        raise ValueError("Positive attempt count required")
    if req["owner"] != (0 if req["scenario"] == "stepback" else 2):
        raise ValueError("Initial owner inconsistent with request")
    history = []
    accepted = []
    for i, choice in enumerate(proposals(req, attempts)):
        history.append(choice)
        try:
            motion = _candidate(req, choice)
        except ValueError as reason:
            choice["rejected"] = str(reason)
        else:
            accepted.append((choice["cost"], i, motion))
    if not accepted:
        raise Unsatisfied(history)
    _, best, replay = min(accepted)
    history[best]["committed"] = True
    replay.meta["attempts"] = history
    return replay


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scenario", choices=SCENARIOS, default="layup")
    cli.add_argument("--pace", type=float, choices=[1., 1.5], default=1.)
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--hand", choices=["left", "right"], default="right")
    cli.add_argument("--attempts", type=int, default=9)
    cli.add_argument("--request", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        req = (json.loads(args.request.read_text()) if args.request else
               request(args.scenario, args.seed, args.pace, args.hand))
        replay = plan(req, args.attempts)
    except Unsatisfied as error:
        cli.error(f"{error}: {json.dumps(error.attempts)}")
    except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
        cli.error(str(error))
    replay.save(args.out)
    print(json.dumps(dict(out=str(args.out), ticks=len(replay), events=replay.events)))


if __name__ == "__main__":
    main()
