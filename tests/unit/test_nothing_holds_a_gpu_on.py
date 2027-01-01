"""No Modal app stays up once its work is done: nothing pings one on a timer, and each has a short idle window."""

import ast
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_APPS = ("paddleocr_vl.py", "slig.py", "bob_build.py", "video_render.py")


def test_a_running_job_calls_no_model_app():
    tree = ast.parse((_ROOT / "app/services/tracking/job_heartbeat.py").read_text(encoding="utf-8"))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not {a for a in attrs if a.endswith("_modal_url")}
    assert not imports & {"requests", "httpx"}


def test_every_app_scales_to_zero_within_three_minutes():
    for name in _APPS:
        src = (_ROOT / "modal_app" / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) in ("app.function", "app.cls")]
        assert calls, name
        for c in calls:
            kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
            window = kw["scaledown_window"]
            if not window.isdigit():
                window = re.search(window + r'\s*=\s*int\(os\.environ\.get\("\w+", "(\d+)"\)', src).group(1)
            assert int(window) <= 180, (name, window)
            floor = kw.get("min_containers", "0")
            if not floor.isdigit():
                floor = re.search(floor + r'\s*=\s*int\(os\.environ\.get\("\w+", "(\d+)"\)', src).group(1)
            assert floor == "0", name
