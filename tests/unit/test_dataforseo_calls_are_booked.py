"""Guard: every DataForSEO request goes through the one client that books its cost.

The Google Shopping lookup posted and polled DataForSEO with its own httpx client: no
cost row and no debit. The mention, job and news callers each hand-rolled a request and
booked a flat estimate instead of the `cost` the response reports. Only
`DataForSEOUnifiedClient._call` talks to DataForSEO, and every exit after it writes a row.
"""

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
CLIENT = APP / "services" / "integrations" / "dataforseo_unified_client.py"
PROBE = APP / "services" / "integrations" / "llm_mention_probe_service.py"
SKIP_DIRS = {"__pycache__", ".venv", "venv"}

_spec = importlib.util.spec_from_file_location("comment_budget", ROOT / "scripts" / "comment_budget.py")
_budget = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_budget)


def _raw(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _code(path: Path) -> str:
    return _budget.blank_comments(_raw(path))


def _app_files():
    for path in sorted(APP.rglob("*.py")):
        if not SKIP_DIRS.intersection(path.parts):
            yield path


def _func_src(path: Path, name: str) -> str:
    """The function's code with comments blanked. Parsed from the raw file, because a
    blanked docstring can leave a body empty; offsets match, so the slice is the same."""
    lines = _code(path).splitlines()
    for node in ast.walk(ast.parse(_raw(path))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return "\n".join(lines[node.lineno - 1:node.end_lineno])
    raise AssertionError(f"{name} not found")


def test_only_the_unified_client_talks_to_dataforseo():
    offenders = [
        str(p.relative_to(ROOT)) for p in _app_files()
        if p != CLIENT and "dataforseo.com/v3" in _code(p)
    ]
    assert not offenders, (
        "These files call DataForSEO directly, so the call is booked at an estimate or not "
        "at all, and nobody is debited: " + ", ".join(offenders)
        + ". Use get_dataforseo_client().request(path, body, attribution=..., operation=...)."
    )


def test_the_http_request_lives_only_in_call():
    tree = ast.parse(_raw(CLIENT))
    senders = sorted({
        fn.name for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("post", "get")
        and isinstance(n.func.value, ast.Name) and n.func.value.id == "client"
    })
    assert senders == ["_call"], (
        f"DataForSEO requests are sent from {senders}; only `_call` books the cost row"
    )


def test_every_exit_after_the_request_books_a_cost_row():
    body = _func_src(CLIENT, "_call")
    first_send = min(body.index(m) for m in ("client.post(", "client.get(") if m in body)
    after = body[first_send:]
    segments = after.split("return DataForSEOResult(")[:-1]
    assert segments, "_call no longer returns after its request"
    for i, seg in enumerate(segments):
        assert "self._log_cost(" in seg, (
            f"return #{i + 1} after the DataForSEO request in `_call` writes no cost row - "
            "a paid call that ends there is invisible in ai_usage_logs"
        )


def test_callers_say_who_the_call_is_for():
    missing = []
    for path in _app_files():
        if path == CLIENT:
            continue
        if "get_dataforseo_client" not in _code(path):
            continue
        for node in ast.walk(ast.parse(_raw(path))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "request"
                    and not any(k.arg == "attribution" for k in node.keywords)):
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not missing, (
        "DataForSEO requests with no attribution land with workspace_id NULL: "
        + ", ".join(missing)
    )


def test_a_probe_through_dataforseo_is_booked_once():
    loop = _func_src(PROBE, "probe")
    at = loop.index("log_llm_probe_call(")
    guard = loop[max(0, at - 300):at]
    assert "DFS_PREFIX" in guard and "SCRAPE_PREFIX" in guard, (
        "an engine reached through DataForSEO is booked by the client at the reported cost; "
        "logging it again here doubles the spend"
    )
