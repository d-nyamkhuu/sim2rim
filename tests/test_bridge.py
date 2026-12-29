"""Renderer labels must follow the same recorded motion at every output rate."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.core.skeleton import JOINTS as LABELS
from sim2rim.engine import rules
from sim2rim.engine.timeline import HZ, JOINTS
from sim2rim.sim.events import EventNotFound


class ProductionBridge(unittest.TestCase):
    def test_preserves_native_pose_and_contacts(self):
        source = rules.simulate("inbound", seed=2, duration=1.2, court="fiba")
        with patch.object(rules, "simulate", return_value=source):
            result = simulate(1.2, 25, seed=2, start="inbound", court="fiba", board_shape="fan")
        frames = result["frames"]
        self.assertEqual(tuple(LABELS), JOINTS)
        self.assertEqual(result["court"].board_shape, "fan")
        self.assertEqual([p["pid"] for p in result["people"]], list(range(13)))
        expected = source.sample(25)
        for key, raw in [
            ("joints", "joints"),
            ("ball_pos", "ball"),
            ("ball_holder", "owner"),
            ("hand_contact", "hands"),
            ("foot_contact", "feet"),
        ]:
            np.testing.assert_array_equal([f[key] for f in frames], expected[raw])
        self.assertEqual(frames[0]["game_clock"], 600)
        self.assertEqual(frames[0]["pass_target"], 2)
        self.assertTrue(frames[0]["paused"])
        self.assertEqual(frames[-1]["possession"], 0)
        self.assertLess(frames[-1]["game_clock"], 600)

    def test_three_and_shot_measurements(self):
        result = simulate(2.4, HZ, 1, required_event="make_three")
        shot = next(e for e in result["events"] if e["type"] == "shot")
        f = result["frames"][shot["tick"]]
        self.assertEqual(f["action"][shot["player"]], "jump_shot")
        np.testing.assert_allclose(f["ball_vel"], shot["attrs"]["velocity"])
        self.assertGreater(shot["attrs"]["apex_m"], 3.0)
        self.assertGreater(shot["attrs"]["closest_defender_dist_m"], 0.0)
        self.assertEqual(shot["attrs"]["points"], 3)
        self.assertEqual(result["selection"]["type"], "made")
        i = result["selection"]["frame"]
        self.assertEqual(result["frames"][i - 1]["score"], (0, 0))
        self.assertEqual(result["frames"][i]["score"], (3, 0))
        q = np.stack([row["ball_quat"] for row in result["frames"]])
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0)
        self.assertGreater(np.linalg.norm(q[shot["tick"]] - q[shot["tick"] + 1]), 0.0)

    def test_cache_reuses_ticks_and_repairs_corrupt_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            opts = {"duration": 1.2, "start": "transition", "seed": 2, "cache_dir": tmp}
            dense = simulate(fps=120, **opts)
            with patch.object(rules, "simulate", side_effect=AssertionError("expected cached replay")):
                slow = simulate(fps=24, **opts)
            for a, b in zip(dense["frames"][::5], slow["frames"], strict=True):
                for k in ("joints", "ball_vel", "ball_quat", "guarding_pid"):
                    np.testing.assert_array_equal(a[k], b[k])
                self.assertEqual(a["held_footwork"][1:], b["held_footwork"][1:])
            path = next(Path(tmp).rglob("*.npz"))
            path.write_bytes(b"corrupt")
            self.assertEqual(simulate(fps=24, **opts)["events"], slow["events"])

    def test_stoppages_and_unrealized_events(self):
        with self.assertRaises(EventNotFound) as exc:
            simulate(0.2, seed=3, required_event="make_three", max_event_attempts=2)
        self.assertEqual([a["seed"] for a in exc.exception.attempts], [3, rules.trial_seed(3, 1)])
        timeout = simulate(2.5, start="timeout")
        stop = next(e for e in timeout["events"] if e["type"] == "timeout")
        self.assertEqual(stop["attrs"]["phase"], "timeout")
        self.assertFalse(timeout["frames"][0]["paused"])
        self.assertTrue(timeout["frames"][stop["frame"]]["paused"])
        self.assertNotIn("phase", timeout["events"][0]["attrs"])
        self.assertIn("dead", [f["ball_state"] for f in timeout["frames"]])
        violation = simulate(1.8, required_event="shot_clock_violation")
        self.assertEqual(violation["selection"]["type"], "violation")
        self.assertEqual(violation["frames"][-1]["buzzer_remaining"], 0.0)

    def test_trailing_event_cannot_match_a_pre_shot_frame(self):
        r = simulate(0.6, 10, seed=1, outcomes=["make_three"])
        shot = next(e for e in r["events"] if e["type"] == "shot")
        self.assertFalse(shot["observed"])
        with self.assertRaises(EventNotFound):
            simulate(0.6, 10, seed=1, outcomes=["make_three"], required_event="shot", max_event_attempts=1)

    def test_sparse_switch_log_and_gather_reset(self):
        from sim2rim.bridge import sample

        source = rules.simulate("transition", seed=2, duration=0.2, defense="man")
        source.meta["clocks"] = [
            source.meta["clocks"][0],
            {"tick": 11, "game": 720.0, "shot": 24.0, "paused": False},
        ]
        source.events = [
            {"type": "switch", "actor": 1, "other": 3, "tick": 10},
            {"type": "gather", "actor": 0, "tick": 11},
            {"type": "pass", "actor": 0, "target": 2, "tick": 12},
            {"type": "release", "actor": 0, "tick": 17, "kind": "jumper", "velocity": [5.0, 0.0, 4.0]},
        ]
        slow = sample(source, 30)
        dense = sample(source, 120)
        self.assertEqual(slow["frames"][3]["guarding_pid"][1], 2)
        np.testing.assert_array_equal(
            slow["frames"][3]["guarding_pid"], dense["frames"][12]["guarding_pid"]
        )
        self.assertNotIn("shot_start", [e["type"] for e in slow["events"]])

    def test_legacy_positional_api_teams_and_refs(self):
        from sim2rim.sim import simulate as simulate_game

        calls = []
        teams = [{"numbers": [1, 2, 3, 4, 5]}, {"numbers": [6, 7, 8, 9, 10]}]
        r = simulate_game(
            1.0,
            30,
            5,
            "nba",
            "jump_ball",
            None,
            None,
            "man",
            0.0,
            teams,
            0,
            lambda i, n: calls.append((i, n)),
            fixed_clock=False,
        )
        self.assertEqual(calls, [(30, 30)])
        self.assertEqual([p["number"] for p in r["people"]], [1, 6, 2, 7, 3, 8, 4, 9, 5, 10])
        self.assertTrue(all(f["hand_contact"].shape == (10, 2) for f in r["frames"]))
        self.assertTrue(all(f["ball_holder"] < 10 for f in r["frames"]))
        self.assertTrue(all(e["player"] is None or e["player"] < 10 for e in r["events"]))

    def test_paused_clock_is_independent_of_ball_state(self):
        tip = simulate(1.7, 30, start="jump_ball")
        self.assertEqual(sum(e["type"] == "possession_start" for e in tip["events"]), 1)
        self.assertTrue(
            any(f["paused"] and f["ball_state"] == "flight" and not f["dead"] for f in tip["frames"])
        )
        free = simulate(2.6, 30, seed=1, start="free_throw")
        self.assertIs(next(e for e in free["events"] if e["type"] == "free_throw")["attrs"]["made"], True)
        self.assertTrue(all(f["paused"] for f in free["frames"] if f["ball_state"] == "flight"))
        miss = simulate(2.4, 30, seed=1, outcomes=["miss_jumper"])
        result = next(e for e in miss["events"] if e["type"] == "missed")
        self.assertIn("miss_type", result["attrs"])
        self.assertTrue(any(f["ball_state"] == "loose" for f in miss["frames"]))

    def test_delivery_to_shooter_and_assignment(self):
        oop = simulate(2.0, 30, seed=1, required_event="assist")
        assist = next(e for e in oop["events"] if e["type"] == "assist")
        shot = next(e for e in oop["events"] if e["type"] == "shot")
        self.assertEqual(assist["other"], shot["player"])
        self.assertEqual(assist["player"], 0)
        switch = simulate(1.2, HZ, seed=1, required_event="switch")
        event = next(e for e in switch["events"] if e["type"] == "switch" and "target" in e["attrs"])
        self.assertNotEqual(event["other"] % 2, event["attrs"]["target"] % 2)
        self.assertEqual(
            switch["frames"][event["tick"]]["guarding_pid"][event["player"]], event["attrs"]["target"]
        )

    def test_gestures_correspond_to_actors_in_the_scene(self):
        record = simulate(5.0, 24, seed=1, required_event="handshake")
        e = next(e for e in record["events"] if e["type"] == "handshake")
        self.assertLessEqual(e["attrs"]["distance_m"], 0.045)
        for actor in (e["player"], e["other"]):
            self.assertGreater(sum(f["action"][actor] == "handshake" for f in record["frames"]), 3)

    def test_team_direction_and_legacy_warmup(self):
        r = simulate(0.3, 30, 1, start="halfcourt", attack_sign=-1, warmup=0.35)
        self.assertEqual(r["replay_metadata"]["warmup_ticks"], 42)
        self.assertEqual(r["frames"][0]["attack_side"], -1)
        self.assertTrue(all(person["hand"] in ("right", "left") for person in r["people"]))

    def test_referee_signal_and_missed_free_throw(self):
        call = simulate(2.5, 25, seed=1, required_event="referee_signal:ref_charge", max_event_attempts=1)
        event = next(e for e in call["events"] if e["type"] == "referee_signal")
        ref = event["player"]
        self.assertEqual(call["people"][ref]["kind"], "referee")
        self.assertEqual(call["frames"][event["frame"]]["action"][ref], "ref_charge")
        self.assertGreater(sum(f["action"][ref] == "ref_charge" for f in call["frames"]), 3)
        free = simulate(3.0, 25, seed=1, required_event="missed:free_throw", max_event_attempts=1)
        attempt = next(e for e in free["events"] if e["type"] == "free_throw")
        self.assertIs(attempt["attrs"]["made"], False)
        self.assertEqual(free["frames"][free["selection"]["frame"]]["score"], (0, 0))

    def test_independent_cut_and_completed_pass_survive_later_strip(self):
        from sim2rim.bridge import sample

        source = rules.simulate("inbound", 1, duration=1.0)
        source.meta["cuts"] = [11]
        source.events = [
            {"type": "pass", "tick": 15, "actor": 0, "target": 2, "kind": "chest"},
            {"type": "catch", "tick": 38, "actor": 2},
            {"type": "steal", "tick": 45, "actor": 1, "from_actor": 2, "kind": "dribble"},
        ]
        result = sample(source, 25)
        cut, delivery, *_ = result["events"]
        self.assertEqual((cut["type"], cut["tick"], cut["frame"]), ("camera_cut", 11, 3))
        self.assertTrue(result["frames"][3]["cut"])
        self.assertEqual(delivery["attrs"]["intended_outcome"], "complete")

    def test_retreat_dribble_does_not_suppress_a_real_drive(self):
        from sim2rim.bridge import sample

        source = rules.simulate("transition", 1, duration=1.25, attack_sign=1)
        source.events = [{"type": "dribble", "actor": 0, "tick": k} for k in (0, 60)]
        source.joints[:, 0, 0, 0] = np.interp(np.arange(len(source)), [0, 60, 120], [1.0, 0.0, 2.0])
        result = sample(source, 24)
        self.assertEqual([e["tick"] for e in result["events"] if e["type"] == "drive"], [60])

    def test_requested_event_preserves_opening_and_explicit_plan(self):
        from sim2rim.sim.events import event_selector, matching_event

        for opening, selector in (
            ("transition", "dunk"),
            ("pnr", "alley_oop"),
            ("halfcourt", "steal"),
            (None, "shot:layup"),
            (None, "made:layup"),
            (None, "shot:hook_shot"),
            (None, "made:alley_oop_dunk"),
            (None, "rebound:offensive"),
            (None, "rebound:defensive"),
        ):
            with self.subTest(opening=opening, selector=selector):
                result = simulate(8, 24, 1, start=opening, required_event=selector, max_event_attempts=3)
                if opening:
                    self.assertEqual(result["replay_metadata"]["start"], opening)
                event = matching_event(result["events"], event_selector(selector))
                self.assertTrue(event["observed"])
                self.assertEqual(event["frame"], result["selection"]["frame"])
        with self.assertRaises(EventNotFound):
            simulate(3, 24, 1, start="halfcourt", outcomes=["make_three"], required_event="dunk", max_event_attempts=1)

    def test_single_game_and_batch_openings(self):
        self.assertEqual(simulate(0.2, seed=3)["replay_metadata"]["start"], "halfcourt")
        self.assertEqual(simulate(0.2, seed=3, start=None)["replay_metadata"]["start"], rules._random_start(3, 0.2))
        seed = next(i for i in range(50) if rules._random_start(i, 0) == "transition")
        for params in ({"weights": {"make_three": 0.33}}, {"outcomes": ["dunk"]}):
            game = simulate(0.2, seed=seed, start=None, scenario_share=1, **params)
            self.assertEqual(game["replay_metadata"]["start"], "transition")

    def test_dribble_handoff_retains_receiver_during_reach(self):
        result = simulate(7, 24, 15, start="dho", court="nba", environment="gym", defense="man")
        event = next(e for e in result["events"] if e["type"] == "pass")
        self.assertEqual((event["player"], event["other"], event["attrs"]["kind"]), (0, 2, "handoff"))
        windup = result["frames"][event["frame"] - 1]
        self.assertEqual((windup["ball_holder"], windup["pass_target"]), (0, 2))
        self.assertEqual(windup["action"][0], "pass_handoff")
        self.assertEqual(result["frames"][event["frame"]]["ball_holder"], 2)
        self.assertIsNone(result["frames"][0]["pass_target"])

    def test_handoff_grips_do_not_share_the_same_side_of_the_ball(self):
        result = simulate(1.2, HZ, seed=1, start="dho", environment="gym")
        send = next(e["tick"] for e in result["events"] if e["type"] == "pass")
        pad = [LABELS.index(name) for name in ("l_hand", "r_hand")]
        for frame in result["frames"][send - 15 : send + 15]:
            a, b = frame["joints"][[0, 2]][:, pad]
            separation = np.linalg.norm(a[:, None] - b[None], axis=2)
            self.assertGreater(separation.min(), .18)
        before, after = result["frames"][send : send + 2]
        for frame, player in ((before, 0), (after, 2)):
            self.assertEqual(frame["hand_contact"][player].sum(), 1)
            palm = frame["joints"][player, pad][frame["hand_contact"][player]][0]
            self.assertAlmostEqual(np.linalg.norm(palm - frame["ball_pos"]), result["court"].ball_radius, places=5)

    def test_lob_layup_rises_from_below_rim_and_missed_hook_hits_iron(self):
        result = simulate(3, HZ, 1, required_event="made:alley_oop_layup")
        catch = next(e for e in result["events"] if e["type"] == "catch")
        shot = next(e for e in result["events"] if e["type"] == "shot")
        player = shot["player"]
        self.assertEqual(catch["player"], player)
        self.assertEqual(catch["attrs"]["kind"], "lob")
        for frame in result["frames"][catch["tick"] : shot["tick"] + 1]:
            self.assertTrue(frame["airborne"][player])
            self.assertTrue(frame["hand_contact"][player].any())
        release = result["frames"][shot["tick"]]
        self.assertEqual(release["action"][player], "layup")
        self.assertLess(release["ball_pos"][2], result["court"].rim_height)
        self.assertGreater(release["ball_vel"][2], 0)
        result = simulate(3, HZ, 1, required_event="miss_hook")
        miss = next(e for e in result["events"] if e["type"] == "missed")
        self.assertEqual(miss["attrs"]["kind"], "hook_shot")
        self.assertIn(miss["tick"], [e["tick"] for e in result["events"] if e["type"] == "rim_hit"])

    def test_signals_need_a_visible_official(self):
        with self.assertRaises(EventNotFound):
            simulate(3, n_refs=0, required_event="referee_signal:ref_three")
        for signal in ("ref_count", "ref_three"):
            result = simulate(4, 24, 1, n_refs=1, required_event=f"referee_signal:{signal}")
            event = next(e for e in result["events"] if e["type"] == "referee_signal" and e["attrs"]["kind"] == signal)
            self.assertEqual(event["player"], 10)
            self.assertEqual(result["frames"][event["frame"]]["action"][10], signal)

    def test_timeout_hand_signal_is_distinct_from_whistle(self):
        result = simulate(6, 24, 1, required_event="referee_signal:timeout")
        event = next(e for e in result["events"] if e["type"] == "referee_signal" and e["attrs"]["kind"] == "timeout")
        self.assertEqual(result["frames"][event["frame"]]["action"][event["player"]], "ref_timeout")

    def test_game_snapshot_uses_final_visible_state(self):
        from sim2rim.sim.game import Game
        from sim2rim.sim.runner import simulate as run

        result = run(.1, warmup=0., defense="zone", start="halfcourt", outcomes=["dunk"], weights={"dunk": 2.})
        game = result["game"]
        self.assertIsInstance(game, Game)
        self.assertEqual(game.defense_scheme, "zone_23")
        for opening in ("shot_clock_violation", "pnr", "stepback_three", "tipoff"):
            self.assertEqual(len(run(.1, warmup=0., start=opening)["frames"]), 3)
        result = run(.7, 24, 15, start="dho", environment="gym", attack_sign=-1, n_refs=2)
        game, frame = result["game"], result["frames"][-1]
        self.assertIs(game.holder(), game.people[frame["ball_holder"]])
        self.assertEqual(len(game.players), 10)
        self.assertEqual(len(game.refs), 2)
        self.assertEqual(len(game.team(0)), 5)
        self.assertEqual(game.phys.wall_x, game.c.half_length + 2.25)
        np.testing.assert_allclose(game.to_court(0, game.c.basket_from_baseline, 0), game.basket_xy(0))
        self.assertEqual(game.side(1), 1)
        self.assertIs(game.nearest(game.players[4].pos, game.team(0))[0], game.players[4])
        for person in game.people:
            self.assertEqual(person.body.height, result["people"][person.pid]["height"])
            self.assertEqual(person.act.name, frame["action"][person.pid])
            np.testing.assert_array_equal(person.joints, frame["joints"][person.pid])
        np.testing.assert_array_equal(game.ball.st.spin, frame["ball_spin"])
        snapshot = game.snapshot()
        self.assertEqual(snapshot.keys(), frame.keys())
        self.assertEqual(snapshot["score"], tuple(game.score))
        self.assertTrue(all(e.t <= game.t for e in game.events))
        snapshot["ball_pos"][:] = 0
        np.testing.assert_array_equal(game.snapshot()["ball_pos"], frame["ball_pos"])
        self.assertTrue(frame["ball_pos"].any())

    def test_directed_search_never_injects_incompatible_retries(self):
        with self.assertRaises(EventNotFound) as exc:
            simulate(1.2, 24, 1, start="euro_step", required_event="steal", max_event_attempts=2)
        self.assertEqual(len(exc.exception.attempts), 2)
        result = simulate(3, 24, 1, outcomes=["dunk"], required_event="action")
        self.assertEqual(result["replay_metadata"]["start"], "halfcourt")
        self.assertIn("dunk", [e["attrs"].get("kind") for e in result["events"] if e["type"] == "made"])
        for selector in ("shot_start:alley_oop_layup", "shot_start:alley_oop_dunk", "alley_oop_layup"):
            result = simulate(3, 24, 1, outcomes=[], required_event=selector, max_event_attempts=1)
            if selector.startswith("shot_start"):
                catch = next(e for e in result["events"] if e["type"] == "catch")
                self.assertEqual(result["selection"]["tick"], catch["tick"])

    def test_cached_inspection_keeps_provisional_pivot_and_hides_future_catch(self):
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                game = simulate(.5, 24, 1, start="dho", cache_dir=tmp)["game"]
                self.assertEqual(game.footwork.contact, (True, True))
                self.assertTrue(game.footwork.two_foot)
            result = simulate(.8, 60, 1, start="dho", cache_dir=tmp)
        self.assertFalse(next(e for e in result["events"] if e["type"] == "catch")["observed"])
        self.assertNotIn("catch", [e.type for e in result["game"].events])
        delivery = next(e for e in result["game"].events if e.type == "pass")
        self.assertNotIn("intended_outcome", delivery.attrs)

    def test_pose_and_assignment_evidence_for_situational_actions(self):
        def examples(start, label):
            result = simulate(4, 24, 1, start=start)
            rows = [(f, i) for f in result["frames"] for i, action in enumerate(f["action"]) if action == label]
            self.assertTrue(rows, label)
            return rows

        for f, p in examples("halfcourt", "ready"):
            self.assertEqual(f["pass_target"], p)
            self.assertTrue(f["foot_contact"][p].all())
        for f, p in examples("halfcourt", "deny"):
            mark = f["guarding_pid"][p]
            self.assertNotEqual(mark, f["ball_holder"])
            self.assertLess(np.linalg.norm(f["pos"][mark] - f["pos"][p]), 1.7)
        for f, p in examples("post_iso", "closeout"):
            self.assertEqual(f["guarding_pid"][p], f["ball_holder"])
            to_handler = f["pos"][f["ball_holder"]] - f["pos"][p]
            self.assertGreater(f["vel"][p] @ to_handler, 2.2 * np.linalg.norm(to_handler))
        for f, p in examples("pnr", "triple_threat"):
            self.assertTrue(f["foot_contact"][p].all() and f["hand_contact"][p].all())
            self.assertEqual(f["ball_holder"], p)
        for f, p in examples("outlet_break", "dribble_protect"):
            self.assertEqual(f["ball_state"], "dribble")
            ball = f["ball_pos"][:2] - f["pos"][p]
            opponents = f["pos"][1 - p % 2 : 10 : 2] - f["pos"][p]
            self.assertTrue(any(v @ ball < 0 and np.linalg.norm(v) < 1.55 for v in opponents))
        self.assertTrue(any(np.linalg.norm(f["vel"][p]) >= 3.3 for f, p in examples("outlet", "running_catch")))

    def test_visible_release_technique_and_instantaneous_actions(self):
        from sim2rim.bridge import sample

        source = rules.simulate("outlet_break", 1, duration=1.5)
        delivery = next(e for e in source.events if e["type"] == "pass")
        delivery["kind"] = "onehand"
        source.events.append({"type": "action", "actor": 10, "tick": 7, "kind": "clap"})
        source.events.sort(key=lambda e: e["tick"])
        result = sample(source, 24)
        self.assertEqual(result["frames"][2]["action"][10], "clap")
        event = next(e for e in result["events"] if e["type"] == "pass")
        self.assertEqual(event["attrs"]["kind"], "outlet")
        self.assertEqual(result["frames"][event["frame"]]["action"][event["player"]], "pass_onehand")

    def test_opening_free_throw_keeps_requested_next_possession(self):
        result = simulate(7, 24, 1, start="free_throw", required_event="steal_pass", max_event_attempts=1)
        requests = result["replay_metadata"]["directed_requests"]
        self.assertEqual(requests[0]["start"], "free_throw")
        self.assertIsNone(requests[0]["outcome"])
        self.assertEqual(requests[1]["outcome"], "steal_pass")
        self.assertEqual(result["selection"]["type"], "steal")

    def test_unknown_inputs_report_valid_openings(self):
        for kw in ({"start": "halfcort"}, {"outcomes": ["make_tree"]}, {"weights": {"make_tree": 1.0}}, {"defense": "zones"}):
            with self.subTest(options=kw), self.assertRaises(ValueError):
                simulate(duration=.1, warmup=0., **kw)
        with self.assertRaisesRegex(ValueError, "halfcourt"):
            simulate(duration=.1, warmup=0., start="halfcort")

    def test_onehand_and_set_shot_follow_native_contacts(self):
        from sim2rim.sim.events import event_selector, matching_event

        result = simulate(3, HZ, 1, required_event="pass:onehand")
        delivery = matching_event(result["events"], event_selector("pass:onehand"))
        for frame in result["frames"][delivery["tick"] - 8 : delivery["tick"] + 1]:
            self.assertEqual(frame["action"][delivery["player"]], "pass_onehand")
            self.assertEqual(frame["hand_contact"][delivery["player"]].sum(), 1)
        for result_type in ("made", "missed"):
            result = simulate(6, 24, 1, required_event=f"{result_type}:set_shot", max_event_attempts=1)
            self.assertEqual(result["selection"]["type"], result_type)
            for when in ("shot_start", "shot"):
                shot = matching_event(result["events"], event_selector(f"{when}:set_shot"))
                frame = result["frames"][shot["frame"]]
                self.assertEqual(frame["action"][shot["player"]], "set_shot")
                self.assertTrue(frame["foot_contact"][shot["player"]].all())
            self.assertEqual(shot["attrs"]["points"], 2)
            self.assertIsNotNone(matching_event(result["events"], event_selector("shot:jump_shot")))

    def test_missed_long_set_shot_keeps_release_value(self):
        from sim2rim.bridge import sample
        from sim2rim.engine.game import simulate as play
        from sim2rim.engine.choreography import formation
        from sim2rim.sim.events import event_selector, matching_event

        def opening(game):
            if not game.t:
                formation(game, p0=(4.8, 0.))
                game.shot("set_shot", make=False)

        events = sample(play("live", seed=1, duration=3, opening=opening), 24)["events"]
        for selector in ("shot:set_shot", "missed:set_shot", "miss_three"):
            self.assertEqual(matching_event(events, event_selector(selector))["attrs"]["points"], 3)
        self.assertIsNone(matching_event(events, event_selector("miss_jumper")))
