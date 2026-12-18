"""Importing one shared service must not start module discovery half-way through that import."""
import ast
from pathlib import Path

_MODULES = Path(__file__).resolve().parents[2] / "app" / "modules"


def _calls(node):
    return {
        c.func.id for c in ast.walk(node)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    }


def test_the_package_import_does_not_run_discovery():
    for path in (_MODULES / "__init__.py", _MODULES / "_core" / "__init__.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        eager = [n for n in tree.body if isinstance(n, (ast.Expr, ast.Assign)) and "discover_modules" in _calls(n)]
        assert not eager, f"{path.name} runs discover_modules() at import"


def test_every_registry_reader_discovers_first():
    tree = ast.parse((_MODULES / "_core" / "registry.py").read_text(encoding="utf-8"))
    readers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("list_registered_modules", "get_module"):
        assert "discover_modules" in _calls(readers[name]), name
