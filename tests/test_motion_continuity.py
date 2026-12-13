"""Continuity at exported frame rates, including events between video samples."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim2rim.core.court import get_court
from sim2rim.core.skeleton import Body, J, PoseParams, assemble
from sim2rim.sim.action_capture import HEAD_R, anchor_catches, clear_rims, clear_torso
from sim2rim.sim.events import event_selector, matching_event
from sim2rim.sim.game import Game
from sim2rim.sim.motion import ActionState, Animator
from sim2rim.sim.physics import BallPhysics, BallState
from sim2rim.sim.runner import simulate
from tools.realism.scorecard import BODY, flight_error, frame_metrics


def sample(action, fps, velocity, seconds, seed=43, turn_rate=0.):
    animator = Animator(Body(1.94), np.random.default_rng(seed))
    act = ActionState(action)
    k = math.ceil(60 / fps)
    dt = 1 / (fps * k)
    pos = np.zeros(2)
    frames = []
    for i in range(round(seconds * fps) * k):
        vel = np.array(velocity(i * dt), float)
        pos += vel * dt
        yaw = turn_rate * i * dt
        joints, _, info = animator.update(i * dt, dt, pos, vel, yaw, act)
        if (i + 1) % k == 0:
            frames.append({"joints": joints[None], "vel": vel[None], "action": [action], "yaw": [yaw],
                           "foot_contact": [[not f["swing"] for f in animator.feet]], "airborne": [info["airborne"]],
                           "ball_holder": -1, "ball_pos": np.array([5., 0., 1.]), "cut": False})
    return frames


class MotionContinuityTests(unittest.TestCase):
    def test_steal_retry_requires_an_observed_steal(self):
        plans = []

        def candidate(duration, fps, seed, court, start, outcomes, *args):
            plans.append(outcomes)
            event = "steal" if len(plans) == 3 else "deflection"
            return {"frames": [], "events": [{"type": event, "frame": 8}], "game": SimpleNamespace(people=[]), "t0": 0.}

        with patch("sim2rim.sim.runner._simulate_once", side_effect=candidate):
            result = simulate(required_event="steal", max_event_attempts=3)
            self.assertEqual(plans, [None, ["steal_pass"], ["steal_dribble"]])
            self.assertEqual(result["selection"]["attempts"], 3)
            plans.clear()
            simulate(required_event="steal", outcomes=["make_three"], max_event_attempts=3)
            self.assertEqual(plans, [["make_three"]] * 3)

    def test_charge_replay_preserves_event_and_labels(self):
        def run():
            return simulate(seed=0, start="tov_charge", required_event="tov_charge", duration=2.4,
                            fps=24, pace=1.5, environment="gym", defense=None, max_event_attempts=1)

        first, second = run(), run()
        self.assertEqual(first["selection"], second["selection"])
        self.assertEqual(first["events"], second["events"])
        for key in ("joints", "action", "ball_pos", "ball_holder", "foot_contact"):
            np.testing.assert_array_equal(*[np.stack([f[key] for f in result["frames"]]) for result in (first, second)])
        hit = matching_event(first["events"], event_selector("tov_charge"))
        t, driver, defender = hit["frame"], hit["player"], hit["other"]
        frames = first["frames"]
        self.assertEqual(frames[t + 1]["action"][defender], "charge_fall")
        normal = frames[t]["pos"][defender] - frames[t]["pos"][driver]
        normal /= np.linalg.norm(normal)
        # The defender starts moving at impact, then slows through the slide.
        self.assertGreater(frames[t + 1]["vel"][defender] @ normal, frames[t + 8]["vel"][defender] @ normal)

    def test_stride_does_not_pull_the_pelvis_down_or_drag_a_plant(self):
        for fps in (24, 30):
            for mocap in (False, True):
                for action, speed in (("idle", 3.8), ("ready", 4.6), ("idle", 5.5), ("defense", 3.6)):
                    with self.subTest(fps=fps, mocap=mocap, action=action, speed=speed), patch("sim2rim.sim.motion.USE_MOCAP", mocap):
                        def velocity(t, speed=speed, action=action):
                            v = min(speed, max(0., (1.7 - t) * 9.))
                            return (0., v) if action == "defense" else (v, 0.)

                        frames = sample(action, fps, velocity, 2.)
                        body, _, _ = frame_metrics(frames, fps)
                        for metric in ("hip_dip", "slip", "crossed"):
                            values = body[..., BODY.index(metric)]
                            self.assertTrue(np.isfinite(values).any())
                            self.assertEqual(np.nanmax(values), 0., metric)

    def test_turning_across_a_sprint_does_not_collapse_the_stance_leg(self):
        for speed in (5.3, 6.1):
            frames = sample("idle", 30, lambda t, v=speed: (v, 0.), 1.8, turn_rate=-3.6)
            body, _, _ = frame_metrics(frames, 30)
            for metric in ("hip_dip", "slip", "pop"):
                self.assertEqual(np.nanmax(body[..., BODY.index(metric)]), 0., metric)

    def test_push_off_extends_before_flight(self):
        for fps in (24, 30):
            for action in ("jump_shot", "dunk", "dunk_onehand"):
                with self.subTest(fps=fps, action=action):
                    # The last exported sample can precede toe-off by a full frame.
                    bends = []
                    for seed in (5, 17, 43):
                        frames = sample(action, fps, lambda t: (0., 0.), 1.3, seed)
                        body, _, _ = frame_metrics(frames, fps)
                        bend = body[..., BODY.index("takeoff")]
                        self.assertEqual(np.isfinite(bend).sum(), 1)
                        bends.append(np.nanmax(bend))
                    self.assertLess(np.median(bends), 30.)
                    self.assertLess(max(bends), 40.)

    def test_catch_reaches_ball_without_editing_flight_or_crossing_cut(self):
        body = Body()
        pose = assemble(body, PoseParams(np.array([0., 0., body.hip_h]), yaw=0.))
        ball = pose[J["r_hand"]] + np.array([0.2, 0., 0.])
        radius = get_court("nba").ball_radius
        frames = [{"joints": pose[None].copy(), "ball_pos": ball.copy(), "cut": i == 3} for i in range(7)]
        gap = lambda i: np.linalg.norm(Game._hand_pads(frames[i]["joints"][0]) - ball, axis=1).min() - radius
        self.assertGreater(gap(3), 0.06)
        anchor_catches(frames, [{"type": "catch", "frame": 3, "player": 0}], 30, radius)
        self.assertLess(gap(3), 0.03)
        self.assertLess(gap(3), gap(4))
        self.assertLess(gap(4), gap(5))
        np.testing.assert_array_equal(frames[2]["joints"][0], pose)
        for f in frames:
            np.testing.assert_array_equal(f["ball_pos"], ball)
            j = f["joints"][0]
            self.assertAlmostEqual(np.linalg.norm(j[J["r_elbow"]] - j[J["r_wrist"]]), body.forearm)

    def test_fully_extended_catch_settles_during_hold_and_keeps_velocity_in_sync(self):
        body = Body()
        pose = assemble(body, PoseParams(np.array([0., 0., body.hip_h]), yaw=0.))
        radius = get_court("nba").ball_radius
        ball = pose[J["r_hand"]] + np.array([0., 0., -radius - 0.08])
        frames = [{"joints": pose[None].copy(), "ball_pos": ball.copy(), "ball_vel": np.zeros(3),
                   "ball_holder": 0, "ball_state": "held", "cut": False} for _ in range(5)]
        anchor_catches(frames, [{"type": "catch", "player": 0, "frame": 0}], 30, radius)
        positions = np.stack([f["ball_pos"] for f in frames])
        self.assertGreater(np.linalg.norm(positions[0] - ball), 0.)
        self.assertLess(np.linalg.norm(positions[0] - frames[0]["joints"][0, J["r_hand"]]), radius + 0.04)
        np.testing.assert_array_equal(positions[3], ball)
        np.testing.assert_allclose([f["ball_vel"] for f in frames[1:]], np.diff(positions, axis=0) * 30)

    def test_post_score_deflection_uses_only_remaining_time(self):
        physics = BallPhysics(get_court("nba"))
        player = SimpleNamespace(pos=np.zeros(2), vel=np.array([1., 0.]), body=Body(2.))
        dt = 1 / 30
        radius = physics.r + 0.14 * player.body.height
        start = np.array([-radius - 4 * dt, 0., 1.])
        velocity = np.array([7., 0., 0.])
        state = BallState(start + velocity * dt, velocity.copy())
        physics.player_contact(state, start, dt, [player])
        self.assertAlmostEqual(state.vel[0], -0.5)
        self.assertAlmostEqual(state.pos[0], -radius - 0.75 * dt)
        self.assertAlmostEqual(flight_error(start, state.pos, velocity, state.vel, 30), 0.)
        self.assertGreater(flight_error(start, state.pos + [0., 0.3, 0.], velocity, state.vel, 30), 0.05)

    def test_airborne_head_sweeps_relative_to_a_falling_ball(self):
        physics = BallPhysics(get_court("nba"))
        for fps in (24, 30, 60):
            dt = 1 / fps
            old = assemble(Body(2.), PoseParams(np.array([0., 0., 1.85]), yaw=0.))
            pose = old + np.array([2., 0., -3.]) * dt
            player = SimpleNamespace(pid=0, pos=np.zeros(2), vel=np.zeros(2), body=Body(2.), joints=pose)
            start = old[J["head"]] + [physics.r + 0.136 + dt, 0., 0.]
            velocity = np.array([0., 0., -3.])
            state = BallState(start + velocity * dt, velocity.copy())
            physics.player_contact(state, start, dt, [player], {0: old})
            # The head catches up halfway through the step. Both are falling together.
            np.testing.assert_allclose(state.vel, [2.5, 0., -3.], atol=1e-7)
            self.assertAlmostEqual(state.pos[0], start[0] + 1.25 * dt)

    def test_held_ball_clears_either_head_without_moving_flight_or_release(self):
        radius = get_court("nba").ball_radius
        people = [SimpleNamespace(pid=i, body=Body(2.)) for i in range(2)]
        for obstacle in (0, 1):
            pose = assemble(Body(2.), PoseParams(np.array([0., 0., 1.]), yaw=0.))
            second = pose + [0.8, 0., 0.]
            joints = np.stack([pose, second])
            head = joints[obstacle, J["head"]]
            frames = []
            for i in range(19):
                pos = head + [0.16 if obstacle == 0 else -0.16, 0., 0.09 * (i - 9)]
                frames.append(dict(joints=joints.copy(), ball_pos=pos, ball_vel=np.array([0., 0., 2.7]),
                                   ball_holder=0 if i < 18 else -1, ball_state="held" if i < 18 else "flight"))
            before = np.stack([f["ball_pos"] for f in frames])
            clear_torso(frames, people, 30, ball_radius=radius)
            ball = np.stack([f["ball_pos"] for f in frames])
            np.testing.assert_array_equal(ball[-2:], before[-2:])
            self.assertGreaterEqual(np.min(np.linalg.norm(ball - head, axis=1)), radius + 2 * HEAD_R - 0.005)
            np.testing.assert_allclose([f["ball_vel"] for f in frames[1:18]], np.diff(ball[:18], axis=0) * 30, atol=1e-6)

    def assert_clears_rim(self, path, court, side):
        samples = np.linspace(path[:-1], path[1:], 65, axis=1).reshape(-1, 3) - court.rim_center(side)
        radial = np.linalg.norm(samples[:, :2], axis=1)
        distance = np.hypot(radial - court.rim_radius - court.rim_tube, samples[:, 2])
        self.assertGreater(distance.min(), court.ball_radius + court.rim_tube)
        rising = np.flatnonzero((samples[:-1, 2] < 0) & (samples[1:, 2] >= 0))
        self.assertEqual(len(rising), 1)
        self.assertGreater(radial[rising[0]], court.rim_radius + court.ball_radius)

    def test_carried_ball_rounds_either_lip_without_changing_release_or_flight(self):
        court = get_court("nba")
        for fps, side in ((24, -1), (30, 1)):
            rim = court.rim_center(side)
            frames = sample("idle", fps, lambda t: (0., 0.), 0.5)
            path = np.linspace(rim + [-side * 0.55, 0., -0.8], rim + [-side * 0.02, 0., 0.15], len(frames))
            for i, f in enumerate(frames):
                f.update(ball_pos=path[i], ball_state="held", ball_holder=0,
                         ball_vel=(path[1] - path[0]) * fps)
            frames[-1].update(ball_state="flight", ball_holder=-1)
            frames[1]["cut"] = True
            clear_rims(frames, court, fps)
            ball = np.stack([f["ball_pos"] for f in frames])
            self.assert_clears_rim(ball, court, side)
            np.testing.assert_array_equal(ball[[0, 1, -2, -1]], path[[0, 1, -2, -1]])
            np.testing.assert_allclose([f["ball_vel"] for f in frames[2:-1]], np.diff(ball[1:-1], axis=0) * fps, atol=1e-10)
            clear_rims(frames, court, fps)
            np.testing.assert_array_equal([f["ball_pos"] for f in frames], ball)

    def test_dunk_clears_rim_then_head_after_score(self):
        result = simulate(start="transition", duration=5, fps=30, seed=344214719, court="fiba", environment="arena",
                          defense=None, required_event="dunk", max_event_attempts=1)
        made = next(e for e in result["events"] if e["type"] == "made" and e["attrs"]["kind"] == "dunk")
        pid = made["player"]
        court = get_court("fiba")
        approach = np.stack([f["ball_pos"] for f in result["frames"][made["frame"] - 14:made["frame"] + 1]])
        self.assert_clears_rim(approach, court, 1)
        self.assertLess(approach[-1, 2], court.rim_height)
        self.assertLess(np.linalg.norm((approach[-1] - court.rim_center(1))[:2]), court.rim_radius - court.ball_radius)
        window = result["frames"][made["frame"]:made["frame"] + 16]
        radius = get_court("fiba").ball_radius + HEAD_R * result["game"].people[pid].body.height
        self.assertGreater(min(np.linalg.norm(f["ball_pos"] - f["joints"][pid, J["head"]]) for f in window), radius)

    def test_scorecard_detects_head_overlap_even_without_possession(self):
        frames = sample("idle", 30, lambda t: (0., 0.), 0.2)
        frames[2]["ball_pos"] = frames[2]["joints"][0, J["head"]].copy()
        body, _, _ = frame_metrics(frames, 30)
        np.testing.assert_array_equal(np.flatnonzero(body[:, 0, BODY.index("ball_in")]), [2])

    def test_head_contact_near_miss_and_separating_overlap(self):
        physics = BallPhysics(get_court("nba"))
        player = SimpleNamespace(pos=np.zeros(2), vel=np.zeros(2), body=Body(2.))
        dt = 1 / 60
        for height, speed in ((2.13, -6.), (1.2, 1.)):
            start = np.array([0.06, 0., height])
            state = BallState(start + [speed * dt, 0., 0.], np.array([speed, 0., 0.]))
            before = state.copy()
            physics.player_contact(state, start, dt, [player])
            np.testing.assert_array_equal(state.pos, before.pos)
            np.testing.assert_array_equal(state.vel, before.vel)
        start = np.array([0.05, 0., 2.13])
        state = BallState(start - [0., 0., 0.12], np.array([0., 0., -7.2]))
        physics.player_contact(state, start, dt, [player])
        self.assertGreater(state.vel[2], 0.)
        self.assertLess(abs(state.pos[0] - start[0]), 0.03)
