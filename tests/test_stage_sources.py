"""Cached stages must notice every source file they run, and nothing unrelated."""
import ast
import unittest
from pathlib import Path

import sim2rim
from sim2rim import stage_sources as sources

PACKAGE = Path(sim2rim.__file__).parent
# Lazy conveniences that call back into orchestration. They cannot affect a stage's output.
ORCHESTRATION = {"__init__.py", "pipeline.py", "clip.py", "clip_cache.py", "stage_sources.py"}


def module_files(name):
    """The file for a dotted module path relative to the package, if there is one."""
    path = PACKAGE.joinpath(*name)
    if path.with_suffix(".py").is_file():
        return {path.with_suffix(".py").relative_to(PACKAGE).as_posix()}
    return set()


def imports(filename):
    """Package files that `filename` imports, including inside functions."""
    found, parent = set(), Path(filename).parent.parts
    for node in ast.walk(ast.parse((PACKAGE / filename).read_text())):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = (node.module or "").split(".") if node.module else []
        if node.level:
            base = [*parent[:len(parent) - node.level + 1], *module]
        elif module and module[0] == "sim2rim":
            base = module[1:]
        else:
            continue
        found |= module_files(base) if base else set()
        for alias in node.names:
            found |= module_files([*base, alias.name])
    return found


def closure(*entries):
    seen, queue = set(), list(entries)
    while queue:
        filename = queue.pop()
        if filename not in seen and filename not in ORCHESTRATION:
            seen.add(filename)
            queue += imports(filename)
    return seen


def keyed(*stages):
    return {p.relative_to(PACKAGE).as_posix() for stage in stages for p in sources.source_files(PACKAGE, stage)}


class StageSourceTests(unittest.TestCase):
    def test_every_pattern_matches(self):
        for stage in (sources.SIMULATION, sources.WORLD, sources.CAMERAS, sources.RENDER, sources.MASTER, sources.EXPORT):
            for pattern in stage:
                with self.subTest(pattern=pattern):
                    self.assertTrue(keyed((pattern,)))

    def test_stages_cover_their_imports(self):
        s = sources
        prepared = (s.SIMULATION, s.WORLD, s.CAMERAS)
        for name, entries, stages in (
            ("simulation", ("engine/rules.py", "sim/events.py", "sim/replay_events.py", "sim/replay_frames.py"), (s.SIMULATION,)),
            ("world", ("bridge.py", "pipeline_scene.py", "pipeline_people.py", "pipeline_config.py", "world.py", "broadcast.py"), prepared),
            ("render", ("render/blender_main.py", "export/post.py"), (*prepared, s.RENDER)),
            ("export", ("export/formats.py",), (*prepared, s.MASTER, s.EXPORT)),
        ):
            with self.subTest(stage=name):
                self.assertEqual(closure(*entries) - keyed(*stages), set())

    def test_unrelated_edits_keep_cached_work(self):
        upstream = keyed(sources.SIMULATION, sources.WORLD)
        for filename in ("native/render.py", "pipeline_blender.py", "pipeline_markers.py", "engine/diagnostics.py", "viewer.py"):
            with self.subTest(file=filename):
                self.assertTrue((PACKAGE / filename).is_file())
                self.assertNotIn(filename, upstream)


if __name__ == "__main__":
    unittest.main()
