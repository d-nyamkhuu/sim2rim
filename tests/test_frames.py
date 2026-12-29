"""Every stage derives its frame keys from one definition, so check that definition against real frames."""
import unittest
from unittest.mock import patch

import numpy as np

from sim2rim.bridge import simulate
from sim2rim.core import frames as schema
from sim2rim.core.frames import FIELDS, Field, blend_frames, check_frame, frame_arrays, frame_labels, trim_people


class Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = simulate(duration=.2, seed=1, fps=30)["frames"]
        cls.people = len(cls.frames[0]["joints"])

    def test_every_roster_length_field_is_marked_per_person(self):
        # The roster is longer than any vector field, so its length identifies one.
        self.assertEqual(self.people, 13)
        for frame in self.frames:
            check_frame(frame, self.people)
            rows = {k for k, v in frame.items() if np.ndim(v) and len(v) == self.people}
            self.assertEqual(rows, {k for k, field in FIELDS.items() if field.per_person})

    def test_removing_officials_trims_every_per_person_field(self):
        for count in (10, 11):
            with self.subTest(count=count):
                for frame in simulate(duration=.2, seed=1, fps=30, n_refs=count-10)["frames"]:
                    check_frame(frame, count)

    def test_removing_the_official_holding_the_ball_releases_it(self):
        frame = dict(self.frames[0], ball_holder=12, ball_state="held", held_footwork=(3, 1, 2), held_two_foot=True)
        trim_people(frame, 10)
        self.assertEqual([frame[k] for k in ("ball_holder", "ball_state", "held_footwork", "held_two_foot")],
                         [-1, "dead", (-1, -1, 0), False])

    def test_a_field_missing_from_the_definition_is_rejected(self):
        frame = self.frames[0]
        with self.assertRaisesRegex(ValueError, "fatigue"):
            check_frame(dict(frame, fatigue=np.zeros(self.people)), self.people)
        with self.assertRaisesRegex(ValueError, "loco"):
            check_frame({k: v for k, v in frame.items() if k != "loco"}, self.people)
        with self.assertRaisesRegex(ValueError, "10 rows in joints"):
            check_frame(frame, 10)

    def test_a_new_field_reaches_every_derived_operation(self):
        fields = FIELDS | {"fatigue": Field(per_person=True, blend="linear", array="f4")}
        frames = [dict(f, fatigue=np.full(self.people, float(i))) for i, f in enumerate(self.frames)]
        with patch.object(schema, "FIELDS", fields), patch.object(schema, "ARRAY_NAMES", (*schema.ARRAY_NAMES, "fatigue")):
            stored = frame_arrays(frames)["fatigue"]
            self.assertEqual((stored.dtype, stored.shape), (np.float32, (len(frames), self.people)))
            first = dict(frames[0], **{k: v.copy() for k, v in frames[0].items() if isinstance(v, np.ndarray)})
            blend_frames(first, frames[1], .25, 120)
            np.testing.assert_allclose(first["fatigue"], .25)
            trim_people(first, 10)
            self.assertEqual(len(first["fatigue"]), 10)

    def test_missing_targets_are_stored_as_minus_one(self):
        frame = dict(self.frames[0], pass_target=None, contest_targets=[None, 4] + [None]*(self.people-2))
        arrays = frame_arrays([frame])
        self.assertEqual(arrays["pass_target"].tolist(), [-1])
        self.assertEqual(arrays["contest_targets"][0, :3].tolist(), [-1, 4, -1])

    def test_a_label_that_never_applies_is_left_out(self):
        frames = [dict(f, buzzer_remaining=None) for f in self.frames]
        self.assertNotIn("buzzer_remaining", frame_labels(frames))
        frames[1]["buzzer_remaining"] = 2.5
        self.assertEqual(frame_labels(frames)["buzzer_remaining"][:3], [None, 2.5, None])


if __name__ == "__main__":
    unittest.main()
