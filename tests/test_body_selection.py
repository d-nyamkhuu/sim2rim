"""A seed picks the same players whatever the body library already holds."""

import json
import random
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sim2rim import ClipConfig
from sim2rim.assets import humans
from sim2rim.pipeline_people import _warn_substitute, human_variant, pick_extras, sample_kits, sample_people

EXTRAS = [dict(kind=kind, name=f"{kind}{i}") for kind, n in (("hair", 5), ("eyebrows", 2), ("eyelashes", 1), ("eyes", 1))
          for i in range(n)]
ROLES = ("PG", "SG", "SF", "PF", "C")


def bake(name, *, blender_cmd=None, **_):
    """Stand in for Blender: only MPFB bodies carry fitted parts."""
    extra = dict(extras=json.dumps(EXTRAS)) if blender_cmd else {}
    np.savez(Path(humans.LIB_DIR) / f"{name}.npz", **extra)


def cast(seed, bake_cmd=("blender",)):
    """Everyone in a women's game, and the next draw left for the venue."""
    people = [SimpleNamespace(pid=i, kind="player" if i < 10 else "referee", role=ROLES[i//2 % 5], team=i % 2,
                              number=i, build=1., hand="right", left_handed=False,
                              body=SimpleNamespace(height=1.9)) for i in range(13)]
    game = SimpleNamespace(c=SimpleNamespace(name="wnba"), people=people)
    rng = np.random.default_rng([seed, 994])
    chosen = sample_people(ClipConfig(seed=seed), game, rng, sample_kits(rng).uniforms,
                           bake_cmd=bake_cmd, variant=human_variant)
    for person in chosen:
        person["human_npz"] = Path(person["human_npz"]).name
    return repr(chosen), rng.random()


class BodySelection(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Path(folder.name)
        for target, value in (("LIB_DIR", folder.name), ("make_variant", bake), ("has_base_data", lambda: True)):
            patcher = patch.object(humans, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        _warn_substitute.cache_clear()

    def clear(self):
        for path in self.library.glob("*.npz"):
            path.unlink()

    def test_seed_decides_the_cast_when_bodies_can_be_baked(self):
        seeds = list(range(8))
        alone = {}
        for seed in seeds:
            self.clear()
            alone[seed] = cast(seed)
        self.clear()
        random.Random(1).shuffle(seeds)
        for seed in seeds:
            self.assertEqual(cast(seed), alone[seed])

    def test_missing_parts_leave_the_venue_and_other_choices_alone(self):
        full = cast(3)
        plain = cast(3, bake_cmd=None)
        self.assertEqual(plain[1], full[1])
        self.clear()
        self.assertEqual(cast(3, bake_cmd=None)[1], full[1])
        for hair in (True, False):
            bake("body", blender_cmd=("blender",))
            parts = pick_extras(np.random.default_rng(4), self.library/"body.npz", hair)
            self.assertEqual(parts["hair_style"] is None, not hair)
            self.assertEqual(parts["eyebrows"], pick_extras(np.random.default_rng(4), self.library/"body.npz", True)["eyebrows"])

    def test_a_worker_without_blender_reports_a_substitute_once(self):
        def pick(cmd=None, **options):
            return Path(human_variant(np.random.default_rng(2), role="SF", blender_cmd=cmd, prefer_mpfb=True, **options)).name

        wanted = pick(("blender",))
        other = wanted.replace("_w40_", "_w50_") if "_w40_" in wanted else wanted.replace("_w50_", "_w40_")
        self.assertNotEqual(wanted, other)
        (self.library/wanted).rename(self.library/other)
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual((pick(), pick()), (other, other))
        self.assertEqual(output.getvalue().count("not in the library"), 1)
        # With Blender at hand the requested body is baked instead.
        self.assertEqual(pick(("blender",)), wanted)
        self.assertEqual(pick(), wanted)


if __name__ == "__main__":
    unittest.main()
