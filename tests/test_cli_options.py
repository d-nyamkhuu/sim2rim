"""The flag table, clip settings and simulation options must describe the same fields."""
import argparse
import unittest
from dataclasses import fields

from sim2rim import ClipConfig
from sim2rim.cli_options import BULK_CLIP_FLAGS, BULK_FLAGS, CLIP_FLAGS, clip_config
from sim2rim.export.bulk import BulkSpec
from sim2rim.options import BRIDGE_ONLY, SimulationOptions, SimulationRequest


def names(cls):
    return {f.name for f in fields(cls)}


class FlagTableTests(unittest.TestCase):
    def test_every_flag_changes_a_real_setting(self):
        for flags, cls in ((CLIP_FLAGS + BULK_CLIP_FLAGS, ClipConfig), (BULK_FLAGS, BulkSpec)):
            for flag in flags:
                settings = flag.sets if flag.sets is not None else [flag.setting] if flag.setting else []
                with self.subTest(flag=flag.name):
                    self.assertLessEqual(set(settings), names(cls) | {"phase"})

    def test_unset_flags_keep_the_clip_defaults(self):
        parser = argparse.ArgumentParser()
        for flag in CLIP_FLAGS:
            flag.add_to(parser)
        config, default = clip_config(parser.parse_args([])), ClipConfig()
        for name in names(ClipConfig) - {"formats"}:
            with self.subTest(setting=name):
                self.assertEqual(getattr(config, name), getattr(default, name))

    def test_options_reach_the_bridge_and_engine(self):
        self.assertLessEqual(names(SimulationOptions), names(ClipConfig))
        self.assertLessEqual(BRIDGE_ONLY, names(SimulationOptions))
        passed = ClipConfig(seed=7, outcome_weights={"make_three": 1.0}).simulation_kwargs(court="fiba")
        self.assertEqual((passed["seed"], passed["weights"], passed["court"]), (7, {"make_three": 1.0}, "fiba"))
        self.assertFalse(set(SimulationRequest().engine_options()) & BRIDGE_ONLY)


if __name__ == "__main__":
    unittest.main()
