"""Error reports carry no local variables: one of them is regularly a whole PDF."""

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"


def test_every_sentry_init_turns_local_variables_off():
    inits = []
    for path in APP.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "sentry_sdk.init" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "sentry_sdk.init":
                options = {k.arg: ast.unparse(k.value) for k in node.keywords}
                inits.append((path.name, node.lineno, options.get("include_local_variables")))
    assert inits
    assert [i for i in inits if i[2] != "False"] == []
