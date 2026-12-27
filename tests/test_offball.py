import unittest
from unittest.mock import patch

import numpy as np

from sim2rim.engine.anatomy import Rig, norm
from sim2rim.engine.rules import simulate
from sim2rim.engine.timeline import J, HZ


class OffBallTests(unittest.TestCase):
    def action(self, kind, **kwargs):
        r = simulate(seed=1, duration=4., require_event="action:"+kind,
                     max_event_attempts=1, **kwargs)
        e = next(e for e in r.events if e["type"] == "action" and e["kind"] == kind)
        span = slice(e["tick"], e["end_tick"]+1)
        actor = e["actor"]
        self.assertFalse(r.hands[span, actor].any())
        self.assertFalse((r.owner[span] == actor).any())
        pose = r.joints[span, actor]
        indices = [J[s+"_"+j] for s in "lr" for j in ("elbow", "wrist", "hand")]
        arms = pose[:, indices]
        edges = r.joints[max(0, e["tick"]-1):e["end_tick"]+2, actor][:, indices]
        self.assertLess(norm(np.diff(edges, axis=0)).max()*HZ, 13.)
        self.assertGreater(norm(arms-r.ball[span, None]).min(), r.meta["ball_radius"]+.07)
        for side in ("l_", "r_"):
            bones = pose[:, [J[side+k] for k in ("shoulder", "elbow", "wrist", "hand")]]
            lengths = norm(np.diff(bones, axis=1))
            np.testing.assert_allclose(lengths, np.broadcast_to(Rig(r.actors[actor]["height"]).arm,
                                       lengths.shape), atol=3e-6)
        return r, e, pose

    def test_shows_free_hand_before_the_skip_pass(self):
        r, e, pose = self.action("call_for_ball")
        self.assertGreater(len(pose), 79)
        hand = pose[:, J[e["hand"][0]+"_hand"]]
        self.assertGreater((hand[:, 2]-pose[:, J["head_top"], 2]).max(), .12)
        self.assertLess(hand[-1, 2], hand[:, 2].max()-.35)
        self.assertTrue(any(ev["type"] == "catch" and ev["actor"] == e["actor"] and
                            ev["tick"] > e["end_tick"] for ev in r.events))

    def test_box_out_takes_inside_track_with_wide_stance(self):
        r, e, pose = self.action("box_out")
        self.assertNotEqual(e["actor"] % 2, e["target"] % 2)
        hips = pose[:, J["pelvis"], :2]
        opponent = r.joints[e["tick"]:e["end_tick"]+1, e["target"], J["pelvis"], :2]
        lateral = pose[:, J["l_hip"], :2]-pose[:, J["r_hip"], :2]
        front = lateral[:, ::-1]*[1., -1.]
        inside = ((hips-opponent)*front).sum(1) > 0.
        close = norm(hips-opponent) < 1.38
        wide = norm(pose[:, J["l_hand"]]-pose[:, J["r_hand"]]) > 1.30
        self.assertGreater((inside & close & wide).sum(), 24)
        miss = next(ev for ev in r.events if ev["type"] == "miss")
        self.assertLess(e["tick"], miss["tick"])
        self.assertGreater(e["end_tick"], miss["tick"])

    def test_box_out_holds_pressure_then_releases_both_players(self):
        for seed, plan in (
                (1, dict(require_event="action:box_out")),
                (9, dict(defense="man")),  # live shot chosen during play
                (12, dict(defense="zone_23", outcomes=["miss_jumper"]))):
            with self.subTest(seed=seed):
                r = simulate("halfcourt", seed, duration=4., warmup=.6, max_event_attempts=1, **plan)
                e = next(e for e in r.events if e.get("kind") == "box_out")
                i, j = e["actor"], e["target"]
                start, stop = e["tick"], e["end_tick"]+1
                a, b = e["contact_start_tick"], e["contact_end_tick"]+1
                self.assertEqual(e["contact_model"], "rib_capsules")
                self.assertGreaterEqual(b-a, 24)
                self.assertTrue(r.feet[a:b, [i, j]].any(axis=2).all())
                arms = r.joints[start-1:stop+1, [i, j], J["l_elbow"]:J["r_hand"]+1]
                self.assertLess(norm(np.diff(arms, axis=0)).max()*HZ, 13.)
                self.assertFalse(r.hands[start:stop, [i, j]].any())
                hips = r.joints[:, i, J["pelvis"], :2]-r.joints[:, j, J["pelvis"], :2]
                self.assertGreater(norm(hips[start]), .80)
                self.assertGreater(norm(hips[stop-1]), .70)
                self.assertGreater(norm(hips[a:b]).min(), .41)
                self.assertLess(norm(hips[a:b]).max(), .50)
                # The cutter leans forward against a wider, seated guard.
                chest = r.joints[a:b, i, J["chest"]]-r.joints[a:b, j, J["chest"]]
                self.assertLess(norm(chest).max(), .37)
                self.assertGreater(norm(chest).min(), .22)
                self.assertGreater((norm(hips[a:b])-norm(chest[:, :2])).mean(), .11)
                # A step transfers weight through a planted toe or heel.
                soles = [J[s+"_"+k] for s in "lr" for k in ("heel", "toe")]
                feet = r.joints[a:b, [i, j]][:, :, soles].reshape(b-a, 2, 2, 2, 3)
                support = r.feet[a:b, [i, j]]
                planted = support[:-1] & support[1:]
                travel = norm(np.diff(feet, axis=0)).min(axis=-1)
                self.assertLess(travel[planted].max(), 1.e-5)

    def test_box_out_crop_publishes_only_visible_pressure(self):
        def run(ticks):
            return simulate("halfcourt", 1, duration=ticks/HZ, defense="man",
                            outcomes=["miss_jumper"], warmup=.6, max_event_attempts=1)

        full = run(4*HZ)
        e = next(e for e in full.events if e.get("kind") == "box_out")
        pair = [e["actor"], e["target"]]
        for length in (e["tick"]+50, e["contact_start_tick"]+8, e["contact_end_tick"]-4):
            crop = run(length)
            np.testing.assert_array_equal(crop.feet[:, pair], full.feet[:length, pair])
            np.testing.assert_allclose(crop.joints[:, pair], full.joints[:length, pair], atol=1.e-5)
            label = next((ev for ev in crop.events if ev.get("kind") == "box_out"), None)
            if length < e["tick"]+66:
                self.assertIsNone(label)
            else:
                self.assertEqual(label["end_tick"], length-1)
                if length-e["contact_start_tick"] < 24:
                    self.assertNotIn("contact_start_tick", label)
                else:
                    self.assertEqual(label["contact_end_tick"], length-1)

    def test_rejected_pressure_replans_the_pair_before_planting(self):
        from sim2rim.engine import offball, staging
        from sim2rim.engine.game import Game

        game = Game("live", 1, 4., 1., "right", "man", "nba", warmup=.6)
        staging.opening(game, "halfcourt", "miss_layup")
        game.end = game.t
        box = game.floor.boxouts[0]
        start, end, guard, cutter = box
        self.assertIn(start, game.floor.braces)
        span = slice(start, end+1)
        pair = [guard, cutter]
        baseline = game.floor.without_pressure([box])
        original = offball._safe

        def reject_cutter(r, actor, *args):
            return actor != cutter and original(r, actor, *args)

        with patch.object(offball, "_safe", reject_cutter):
            result = game.replay()
        positional = next(e for e in result.events if e.get("kind") == "box_out")
        self.assertNotIn("paired", positional)
        self.assertNotIn("contact_start_tick", positional)
        np.testing.assert_allclose(result.joints[span, pair, J["pelvis"], :2],
                                   baseline.xy[span, pair], atol=1.e-6)
        # Replaying without the rejection still sees the original plan.
        self.assertTrue(any(e.get("paired") for e in game.replay().events))

        # The cutter wins the ball instead of the predicted chaser. Even
        # a crop ending mid-approach has to respect that commitment.
        stop = game.floor.pursuit_end[start]
        self.assertLessEqual(stop-end, 25)
        game.hands[stop] = False
        game.owner[stop] = cutter
        game.hands[stop, cutter, 0] = True
        game.end = stop
        full = game.replay()
        game.end = start+90
        short = game.replay()
        for recording in (full, short):
            self.assertFalse(any(e.get("paired") for e in recording.events))
            gap = recording.joints[span, guard, J["pelvis"]]-recording.joints[span, cutter, J["pelvis"]]
            self.assertGreater(norm(gap[:, :2]).min(), .70)
        np.testing.assert_allclose(short.joints[:, pair], full.joints[:len(short), pair], atol=1.e-5)
        # The preceding plant can already see the rejected path.
        game.end = start-1
        before = game.replay()
        self.assertFalse(any(e.get("kind") == "box_out" for e in before.events))
        np.testing.assert_allclose(before.joints[:, pair], full.joints[:start, pair], atol=1.e-5)

    def test_clap_joins_then_separates_both_palms_twice(self):
        r, e, pose = self.action("clap")
        distances = norm(pose[:, J["l_hand"]]-pose[:, J["r_hand"]])
        a, b = np.array(e["contacts"])-e["tick"]
        self.assertLess(max(distances[a], distances[b]), .073)
        self.assertGreater(distances[(a+b)//2], .38)
        self.assertFalse(r.hands[e["tick"]:e["end_tick"]+1, e["actor"]].any())

    def test_two_hand_celebration_follows_a_three(self):
        r, e, p = self.action("celebrate")
        scored = next(ev for ev in r.events if ev["type"] == "score")
        self.assertEqual(scored["points"], 3)
        self.assertGreater(e["tick"], scored["tick"])
        hands = p[:, [J["l_hand"], J["r_hand"]], 2]
        self.assertGreater((hands.min(axis=1) > p[:, J["head_top"], 2]).sum(), 20)
        self.assertTrue(r.feet[e["tick"], e["actor"]].any())

    def test_fist_pump_rises_and_drives_down(self):
        r, e, p = self.action("fist_pump", hand="left")
        hand = p[:, J["l_hand"], 2]
        self.assertGreater(hand.max(), p[hand.argmax(), J["head_top"], 2])
        self.assertLess(hand[int(len(hand)*.6)], hand.max()-.33)
        self.assertLess(p[:, J["r_hand"], 2].max(), hand.max()-.4)
        self.assertGreater(e["tick"], e["score_tick"])

    def test_dunk_celebration_waits_for_recovery(self):
        r = simulate("halfcourt", 1, outcomes=["dunk"], duration=5.)
        score = next(e for e in r.events if e["type"] == "score")
        landed = next(e for e in r.events if e["type"] == "land" and e["actor"] == score["actor"])
        cheer = next(e for e in r.events if e.get("kind") == "celebrate")
        self.assertEqual(cheer["actor"], score["actor"])
        self.assertGreater(cheer["tick"]-landed["tick"], 24)

    def test_no_celebration_after_miss(self):
        r = simulate("halfcourt", 1, outcomes=["miss_three"], duration=3.)
        self.assertFalse(any(e.get("kind") in ("clap", "fist_pump", "celebrate") for e in r.events))
