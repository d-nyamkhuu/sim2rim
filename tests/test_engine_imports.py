import ast
import unittest
from pathlib import Path

ENGINE = Path(__file__).parents[1] / "sim2rim/engine"


def local_imports(tree):
    """Engine modules named by each relative import under a syntax node."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            yield from [node.module] if node.module else [alias.name for alias in node.names]


class EngineImportTests(unittest.TestCase):
    """Plays build on the game and shared routes, never the reverse."""

    def setUp(self):
        self.trees = {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in ENGINE.glob("*.py")}

    def test_imports_have_no_cycle(self):
        graph = {name: set(local_imports(tree)) for name, tree in self.trees.items()}

        def follow(name, path):
            self.assertNotIn(name, path, " -> ".join((*path, name)))
            for other in graph.get(name, ()):
                follow(other, (*path, name))

        for name in graph:
            follow(name, ())

    def test_no_import_is_hidden_in_a_function(self):
        for name, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertEqual(list(local_imports(node)), [], f"{name}.{node.name}")


if __name__ == "__main__":
    unittest.main()
